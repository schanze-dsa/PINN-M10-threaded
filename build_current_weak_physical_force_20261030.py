"""Four-pair current weak PHYSICAL force maps, preserving every inventory row.

These maps take local nodal N multipliers. They are not Dg transposes. Full
coordinate derivatives are provided by the independently tested local kernel;
this batch assembles the multiplier-linear maps and preserves raw local blocks.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import json,time,hashlib,traceback,zipfile,multiprocessing as mp
import numpy as np
from scipy import sparse
import build_current_material_projection_20261030 as stars
from recorded_weak_traction import RecordedWeakTraction
from atomic_status import write_json_atomic
from increment_configuration import configuration_coordinates,increment_metadata,require_increment_identity

P=Path(__file__).resolve().parent;R=stars.R;RUN=stars.RUN
OUT=R/'current_weak_physical_force_20261030_01'
FORCE_MATRIX_BACKEND='AD_primal'
INCREMENT_CONTEXT=None
SOURCES=[Path(__file__).name,'recorded_weak_traction.py','build_current_material_projection_20261030.py',
    'recorded_material_projection.py','projected_contact_jacobian.py','projected_overlap.py','surface_projection_geometry.py','increment_configuration.py']


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def block(row):
    _,xs,xt,sn,tn,proxy,fixture=stars.local_problem(row)
    g=stars.G
    op=RecordedWeakTraction(xs,fixture['source_faces'],xt,fixture['target_faces'],fixture['pairs'],order=6,output_nodes=[fixture['query_local']])
    if g.get('force_matrix_backend','AD_primal')=='checked_numpy':
        from checked_force_matrix_replay import checked_numpy_force_matrix
        B,mass,basis=checked_numpy_force_matrix(op,xs,xt)
    else:B,mass,basis=op.force_matrix(xs,xt)
    if abs(mass[0]-g['reference_mass'][row])>1.e-9*proxy:raise ValueError('Physical force current mass inconsistent with independent geometry')
    balance=B.reshape(-1,3,3).sum(axis=0)
    if abs(balance).max()>1.e-11:raise ValueError('Raw weak physical force fails pair force balance')
    record=dict(row=row,mass=mass[0],basis=basis[0],source_node_id=int(g['ids'][g['nodes'][row]]),
        force_balance=balance,full_area_proxy=proxy,reference_mass=g['reference_mass'][row])
    for b,nodes,offset in [(g['source_body'],sn,0),(g['target_body'],tn,3*len(sn))]:
        dofs=(3*np.array([g['bi'][b][int(v)] for v in nodes])[:,None]+np.arange(3)).ravel()
        record['dofs%d'%b]=dofs;record['B%d'%b]=B[offset:offset+len(dofs)]
    return record


def main():
    OUT.mkdir(exist_ok=True);start=time.time();meta=increment_metadata(INCREMENT_CONTEXT)
    require_increment_identity(INCREMENT_CONTEXT,json.loads((RUN/'current_geometry_audit/summary.json').read_text()))
    if FORCE_MATRIX_BACKEND not in ['AD_primal','checked_numpy']:raise ValueError('Unknown physical force primal backend')
    if not json.loads((RUN/'current_geometry_audit/summary.json').read_text())['current_geometry_gates_passed']:
        raise ValueError('Current geometry prerequisite failed')
    inputs=[RUN/'candidate.npz',P/'model_inputs/nodes.npz']
    inputs += [RUN/('current_geometry_audit/pair%d_raw.npz'%a[0]) for a in stars.PAIRS]
    inputs += [P/('model_inputs/element_block_%02d.npy'%i) for i in range(4,12)]
    inputs += [R/('body_%d/mesh.npz'%b) for b in range(1,5)]
    contract=dict(source_sha256={f:digest(P/f) for f in SOURCES},input_sha256={str(f):digest(f) for f in inputs},
        **meta,FEM_field_labels=False,force_contract='current weak traction; local nodal N multipliers',
        normal_and_friction_native_patch_validated=True,native_KN_KT_path_verified=False,force_matrix_backend=FORCE_MATRIX_BACKEND)
    cp=OUT/'contract.json'
    if cp.exists():
        if json.loads(cp.read_text())!=contract:raise ValueError('Physical force cache source/input mismatch')
    else:
        write_json_atomic(cp,contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCES:z.write(P/f,f)
    if (OUT/'summary.json').exists():return
    nd=np.load(P/'model_inputs/nodes.npz');ids=nd['node_ids'];candidate=np.load(RUN/'candidate.npz')
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    X0,X=configuration_coordinates(ids,nd['coordinates_mm'],meshes,candidate,INCREMENT_CONTEXT)
    summaries=[]
    for cid,sb,tb,source_body,target_body in stars.PAIRS:
        folder=OUT/('pair%d'%cid);folder.mkdir(exist_ok=True);(folder/'rows').mkdir(exist_ok=True)
        sf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%sb))[:,5:9])
        tf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%tb))[:,5:9])
        raw=np.load(RUN/('current_geometry_audit/pair%d_raw.npz'%cid));inventory=np.unique(sf)
        np.testing.assert_array_equal(ids[inventory],raw['source_node_ids']);valid=raw['projected_area_mm2']>0
        nodes=inventory[valid];pieces={i:[] for i in range(len(sf))}
        for i,j,area in raw['overlap_pieces']:
            if area>0:pieces[int(i)].append(int(j))
        adj={int(v):[] for v in inventory}
        for i,face in enumerate(sf):
            for v in face:adj[int(v)].append(i)
        bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [source_body,target_body]}
        data=dict(X=X,X0=X0,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,bi=bi,
            source_body=source_body,target_body=target_body,reference_mass=raw['projected_area_mm2'][valid],force_matrix_backend=FORCE_MATRIX_BACKEND)
        stars.init(data)
        # Independent AD controls include the thinnest support; no small-area deletion.
        controls=[]
        for row in sorted(set([len(nodes)//2,int(np.argmin(data['reference_mass']))])):
            _,xs,xt,_,_,_,fixture=stars.local_problem(row)
            op=RecordedWeakTraction(xs,fixture['source_faces'],xt,fixture['target_faces'],fixture['pairs'],order=6,output_nodes=[fixture['query_local']])
            if FORCE_MATRIX_BACKEND=='checked_numpy':
                from checked_force_matrix_replay import checked_numpy_force_matrix
                B,_,_=checked_numpy_force_matrix(op,xs,xt)
            else:B,_,_=op.force_matrix(xs,xt)
            force,_,_,Jlam=op.linearize(xs,xt,np.array([[1.,.1,-.2]]))
            err=float(np.linalg.norm(B-Jlam)/max(np.linalg.norm(Jlam),1.e-20))
            if err>1.e-10:raise ValueError('Physical force multiplier matrix failed full AD control')
            controls.append(dict(row=row,multiplier_AD_relative_error=err))
        write_json_atomic(folder/'controls.json',controls)
        hp=folder/'row_hashes.json';hashes=json.loads(hp.read_text()) if hp.exists() else {};todo=[]
        for row in range(len(nodes)):
            path=folder/'rows'/('%05d.npz'%row)
            if path.exists():
                if hashes.get(str(row))!=digest(path):raise ValueError('Physical force raw row hash missing/modified')
            else:todo.append(row)
        done=len(nodes)-len(todo)
        write_json_atomic(OUT/'status.json',dict(stage='current_weak_physical_force',pid=os.getpid(),pair=cid,done=done,total=len(nodes),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        with mp.get_context('spawn').Pool(16,initializer=stars.init,initargs=(data,)) as pool:
            for record in pool.imap_unordered(block,todo,chunksize=1):
                row=int(record['row']);path=folder/'rows'/('%05d.npz'%row)
                with path.open('xb') as stream:np.savez_compressed(stream,**record)
                hashes[str(row)]=digest(path);write_json_atomic(hp,hashes);done+=1
                if done%32==0 or done==len(nodes):
                    if any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Physical force source changed during build')
                    write_json_atomic(OUT/'status.json',dict(stage='current_weak_physical_force',pid=os.getpid(),pair=cid,done=done,total=len(nodes),elapsed=time.time()-start,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
                    print(cid,done,'/',len(nodes),flush=True)
        rr={b:[] for b in bi};cc={b:[] for b in bi};vv={b:[] for b in bi};masses=[];basis=[];maxbalance=0.
        for row in range(len(nodes)):
            with np.load(folder/'rows'/('%05d.npz'%row)) as a:
                masses.append(float(a['mass']));basis.append(a['basis']);maxbalance=max(maxbalance,float(abs(a['force_balance']).max()))
                for b in bi:
                    dofs=a['dofs%d'%b];rr[b].append(np.repeat(dofs,3));cc[b].append(np.tile(3*row+np.arange(3),len(dofs)));vv[b].append(a['B%d'%b].ravel())
        for b in bi:
            B=sparse.coo_matrix((np.concatenate(vv[b]),(np.concatenate(rr[b]),np.concatenate(cc[b]))),
                shape=(3*len(meshes[b]['X']),3*len(nodes))).tocsr();sparse.save_npz(folder/('body%d_Bphysical.npz'%b),B)
        np.savez_compressed(folder/'physical_geometry.npz',node_ids=ids[nodes],current_area=masses,basis=basis,
            original_inventory_ids=ids[inventory],supported_mask=valid,newly_supported_node_ids=raw['newly_supported_node_ids'])
        summaries.append(dict(pair=cid,nodes=len(nodes),inventory=len(inventory),controls=controls,max_raw_pair_force_balance=maxbalance))
        write_json_atomic(OUT/'partial_summary.json',dict(pairs=summaries,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
    report=dict(stage='complete',pairs=summaries,elapsed=time.time()-start,**meta,history_committed=False,
        FEM_field_labels=False,native_KN_KT_path_verified=False,complete_force_coordinate_tangent_assembled=False)
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        write_json_atomic(OUT/'status.json',dict(stage='failed',accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
