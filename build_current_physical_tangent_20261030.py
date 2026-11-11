"""Current four-contact coordinate force Jacobians, without symmetry projection.

Waits for the existing physical force assembly rather than recomputing it.
Uses saved nodal N multipliers at a frozen diagnostic candidate; newly supported
nodes stay explicit zero-load diagnostic rows, never accepted history.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,time,hashlib,traceback,zipfile,multiprocessing as mp
import numpy as np
from scipy import sparse
import build_current_material_projection_20261030 as stars
from recorded_weak_traction import RecordedWeakTraction
from weak_traction_complex import checked_force_linearize,force_matrix_numpy
from physical_force_ad_control import independent_force_ad_control
from atomic_status import write_json_atomic
from candidate_contact_rows import pair_material_forces
from increment_configuration import configuration_coordinates,increment_metadata,require_increment_identity

P=Path(__file__).resolve().parent;R=stars.R;RUN=stars.RUN
PHYSICAL=R/'current_weak_physical_force_20261030_01';OUT=R/'current_physical_tangent_20261030_01'
INCREMENT_CONTEXT=None
SOURCES=[Path(__file__).name,'recorded_weak_traction.py','weak_traction_complex.py','physical_force_ad_control.py',
    'build_current_material_projection_20261030.py','recorded_material_projection.py','projected_contact_jacobian.py',
    'projected_contact_complex.py','projected_overlap.py','surface_projection_geometry.py','candidate_contact_rows.py','material_force_remap.py','increment_configuration.py']


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def local(row):
    _,xs,xt,sn,tn,proxy,fixture=stars.local_problem(row)
    op=RecordedWeakTraction(xs,fixture['source_faces'],xt,fixture['target_faces'],fixture['pairs'],order=6,output_nodes=[fixture['query_local']])
    return op,xs,xt,sn,tn,proxy


def block(row):
    g=stars.G;op,xs,xt,sn,tn,proxy=local(row);lam=g['lambda_N'][row:row+1]
    ratio=g['reference_mass'][row]/proxy
    if not np.any(lam):
        B,mass=force_matrix_numpy(op,xs,xt);force=np.zeros((len(xs)+len(xt),3));J=np.zeros((force.size,force.size))
        backend='exact_zero_fixed_multiplier';cov=0.
    else:
        result,check=checked_force_linearize(op,xs,xt,lam,force_AD=bool(ratio<1e-6),chunk=64)
        force,mass,J,B=result;backend=check['backend'];cov=check['final_rigid_covariance']
    if abs(mass[0]-g['reference_mass'][row])>1e-9*proxy:raise ValueError('Physical tangent mass differs from independent geometry')
    with np.load(g['physical_folder']/'rows'/('%05d.npz'%row)) as saved:
        expected=np.r_[saved['B%d'%g['source_body']],saved['B%d'%g['target_body']]]
    b_error=float(np.linalg.norm(B-expected)/max(np.linalg.norm(expected),1.e-20))
    if b_error>1e-8:raise ValueError('Independent force-map replay differs from saved physical B')
    balance=float(abs(J.reshape(-1,3,J.shape[1]).sum(0)).max())
    if balance>1e-8:raise ValueError('Coordinate derivative violates pair force balance')
    record=dict(row=row,force=force,Jcoordinate=J,mass=mass[0],lambda_N=lam[0],backend=backend,
        rigid_covariance=cov,force_derivative_balance=balance,physical_B_relative_error=b_error,source_nodes=len(xs))
    for b,nodes in [(g['source_body'],sn),(g['target_body'],tn)]:
        record['dofs%d'%b]=(3*np.array([g['bi'][b][int(v)] for v in nodes])[:,None]+np.arange(3)).ravel()
    return record


def main():
    OUT.mkdir(exist_ok=True);start=time.time();meta=increment_metadata(INCREMENT_CONTEXT)
    while not (PHYSICAL/'summary.json').exists():
        if (PHYSICAL/'failure.json').exists():raise ValueError('Physical force prerequisite failed')
        if time.time()-start>5400:raise TimeoutError('Physical force prerequisite timed out')
        write_json_atomic(OUT/'status.json',dict(stage='waiting_physical_force',pid=os.getpid(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));time.sleep(5)
    require_increment_identity(INCREMENT_CONTEXT,json.loads((PHYSICAL/'contract.json').read_text()))
    require_increment_identity(INCREMENT_CONTEXT,json.loads((RUN/'current_geometry_audit/summary.json').read_text()))
    inputs=[RUN/'candidate.npz',PHYSICAL/'contract.json',PHYSICAL/'summary.json',R/'nodal_bundle_initial_20261030/geometry.npz',P/'model_inputs/nodes.npz']
    inputs += [PHYSICAL/('pair%d/row_hashes.json'%a[0]) for a in stars.PAIRS]
    inputs += [RUN/('current_geometry_audit/pair%d_raw.npz'%a[0]) for a in stars.PAIRS]
    inputs += [R/('body_%d/mesh.npz'%b) for b in range(1,5)]
    inputs += [P/('model_inputs/element_block_%02d.npy'%i) for i in range(4,12)]
    contract=dict(source_sha256={f:digest(P/f) for f in SOURCES},input_sha256={str(f):digest(f) for f in inputs},
        **meta,FEM_field_labels=False,geometry_derivative='complete physical weak traction at fixed N multipliers',workers=8)
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=contract:raise ValueError('Physical tangent cache source/input mismatch')
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCES:z.write(P/f,f)
    if (OUT/'summary.json').exists():return
    nd=np.load(P/'model_inputs/nodes.npz');ids=nd['node_ids'];candidate=np.load(RUN/'candidate.npz');geom=np.load(R/'nodal_bundle_initial_20261030/geometry.npz')
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    X0,X=configuration_coordinates(ids,nd['coordinates_mm'],meshes,candidate,INCREMENT_CONTEXT)
    summaries=[]
    for cid,sb,tb,source_body,target_body in stars.PAIRS:
        folder=OUT/('pair%d'%cid);folder.mkdir(exist_ok=True);(folder/'rows').mkdir(exist_ok=True)
        physical_folder=PHYSICAL/('pair%d'%cid);pg=np.load(physical_folder/'physical_geometry.npz')
        sf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%sb))[:,5:9]);tf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%tb))[:,5:9])
        raw=np.load(RUN/('current_geometry_audit/pair%d_raw.npz'%cid));inventory=np.unique(sf);valid=raw['projected_area_mm2']>0;nodes=inventory[valid]
        np.testing.assert_array_equal(ids[nodes],pg['node_ids'])
        lam,event=pair_material_forces(candidate,cid,ids[nodes],ids[inventory],geom)
        write_json_atomic(folder/'material_force_mapping.json',event)
        pieces={i:[] for i in range(len(sf))}
        for i,j,area in raw['overlap_pieces']:
            if area>0:pieces[int(i)].append(int(j))
        adj={int(v):[] for v in inventory}
        for i,face in enumerate(sf):
            for v in face:adj[int(v)].append(i)
        bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [source_body,target_body]}
        data=dict(X=X,X0=X0,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,bi=bi,
            source_body=source_body,target_body=target_body,reference_mass=raw['projected_area_mm2'][valid],lambda_N=lam,physical_folder=physical_folder)
        stars.init(data);controls=[]
        write_json_atomic(OUT/'status.json',dict(stage='independent_AD_controls',pid=os.getpid(),pair=cid,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        for row in sorted(set([0,len(nodes)//2,int(np.argmin(data['reference_mass']))])):
            op,xs,xt,_,_,proxy=local(row);artificial=np.array([[1.,.1,-.2]])
            result,check=checked_force_linearize(op,xs,xt,artificial,force_AD=bool(data['reference_mass'][row]/proxy<1e-6),chunk=64)
            control=independent_force_ad_control(op,xs,xt,artificial,result,seed=cid*10000+row)
            controls.append(dict(row=row,**check,**control))
        write_json_atomic(folder/'controls.json',controls)
        hp=folder/'row_hashes.json';hashes=json.loads(hp.read_text()) if hp.exists() else {};todo=[]
        for row in range(len(nodes)):
            p=folder/'rows'/('%05d.npz'%row)
            if p.exists():
                if hashes.get(str(row))!=digest(p):raise ValueError('Physical tangent row hash mismatch')
            else:todo.append(row)
        done=len(nodes)-len(todo)
        with mp.get_context('spawn').Pool(8,initializer=stars.init,initargs=(data,)) as pool:
            for record in pool.imap_unordered(block,todo,chunksize=1):
                row=int(record['row']);p=folder/'rows'/('%05d.npz'%row)
                with p.open('xb') as stream:np.savez_compressed(stream,**record)
                hashes[str(row)]=digest(p);write_json_atomic(hp,hashes);done+=1
                if done%32==0 or done==len(nodes):
                    if any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Physical tangent source changed during build')
                    write_json_atomic(OUT/'status.json',dict(stage='physical_coordinate_tangent',pid=os.getpid(),pair=cid,done=done,total=len(nodes),elapsed=time.time()-start,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));print(cid,done,'/',len(nodes),flush=True)
        keys=[(a,b) for a in bi for b in bi];rr={k:[] for k in keys};cc={k:[] for k in keys};vv={k:[] for k in keys}
        forces={b:np.zeros(3*len(meshes[b]['X'])) for b in bi};backends={};maxcov=0.;maxB=0.
        for row in range(len(nodes)):
            with np.load(folder/'rows'/('%05d.npz'%row)) as a:
                backend=str(a['backend']);backends[backend]=backends.get(backend,0)+1;maxcov=max(maxcov,float(a['rigid_covariance']));maxB=max(maxB,float(a['physical_B_relative_error']))
                cuts={source_body:slice(0,3*int(a['source_nodes'])),target_body:slice(3*int(a['source_nodes']),None)}
                for b in bi:np.add.at(forces[b],a['dofs%d'%b],a['force'].ravel()[cuts[b]])
                for rb,cb in keys:
                    blockJ=a['Jcoordinate'][cuts[rb],cuts[cb]];i,j=np.nonzero(blockJ)
                    rr[(rb,cb)].append(a['dofs%d'%rb][i]);cc[(rb,cb)].append(a['dofs%d'%cb][j]);vv[(rb,cb)].append(blockJ[i,j])
        matrices={}
        for key in keys:
            rb,cb=key;J=sparse.coo_matrix((np.concatenate(vv[key]),(np.concatenate(rr[key]),np.concatenate(cc[key]))),shape=(forces[rb].size,forces[cb].size)).tocsr()
            sparse.save_npz(folder/('body%d_body%d_Jphysical.npz'%key),J);matrices[key]=J
        from scipy.sparse.linalg import norm
        denominator=np.sqrt(sum(norm(J)**2 for J in matrices.values()))
        skew=np.sqrt(sum(norm(matrices[(a,b)]-matrices[(b,a)].T)**2 for a,b in keys))/max(denominator,1.e-20)
        np.savez_compressed(folder/'raw_current_force.npz',node_ids=ids[nodes],lambda_N=lam,**{'body%d_force_N'%b:forces[b] for b in bi})
        for b in bi:
            B=sparse.load_npz(physical_folder/('body%d_Bphysical.npz'%b));expected=B@lam.ravel()
            if np.linalg.norm(forces[b]-expected)/max(np.linalg.norm(expected),1.e-20)>1e-8:raise ValueError('Summed force Jacobian rows do not reproduce saved physical forces')
        summaries.append(dict(pair=cid,nodes=len(nodes),controls=controls,backends=backends,max_rigid_covariance=maxcov,
            max_B_replay_relative_error=maxB,raw_coordinate_skew_relative=float(skew),nnz={str(k):v.nnz for k,v in matrices.items()}))
        write_json_atomic(OUT/'partial_summary.json',dict(pairs=summaries,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
    report=dict(stage='complete',pairs=summaries,elapsed=time.time()-start,**meta,history_committed=False,
        FEM_field_labels=False,native_KN_KT_path_verified=False,force_coordinate_derivatives_assembled=True)
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));write_json_atomic(OUT/'status.json',dict(stage='failed',accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
