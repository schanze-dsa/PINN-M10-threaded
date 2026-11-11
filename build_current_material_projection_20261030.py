"""All current material-slip blocks, including new positive-support rows.

Uses accepted initial coordinates in the first increment and current overlap
weights in BOTH old and new relative positions. Does not resolve/commit history.
Tiny supports are retained and routed to full AD for numerical conditioning.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import time,json,hashlib,traceback,zipfile,multiprocessing as mp
import numpy as np
from scipy import sparse
from recorded_material_projection import RecordedMaterialProjection
from recorded_material_complex import checked_material_linearize,complex_material_linearize
from checked_projected_derivative import rigid_derivative_residual
from atomic_status import write_json_atomic
from increment_configuration import configuration_coordinates,increment_metadata,require_increment_identity
from m10_release_paths import DATA_ROOT
P=Path(__file__).resolve().parent;R=DATA_ROOT
RUN=R/'finite_coupled_candidate_20261030_01';OUT=R/'current_material_projection_20261030_02'
PAIRS=[(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2),(11,10,11,4,3)]
SOURCES=[Path(__file__).name,'recorded_material_projection.py','recorded_material_complex.py','projected_contact_jacobian.py',
         'projected_contact_complex.py','projected_overlap.py','surface_projection_geometry.py','checked_projected_derivative.py','increment_configuration.py']
G=None
INCREMENT_CONTEXT=None


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init(data):
    global G;G=data


def local_problem(row):
    g=G;query=int(g['nodes'][row]);active=g['adj'][query];corners=np.unique(g['sf'][active])
    nf=np.array(sorted(set(i for node in corners for i in g['adj'][int(node)])));sn=np.unique(g['sf'][nf]);f=np.searchsorted(sn,g['sf'][nf])
    tr=sorted(set(j for i in active for j in g['pieces'][i]));tn=np.unique(g['tf'][tr]);t=np.searchsorted(tn,g['tf'][tr]);ti={v:i for i,v in enumerate(tr)}
    pairs=[(int(np.searchsorted(nf,i)),ti[j]) for i in active for j in g['pieces'][i]]
    xs=g['X'][sn];xt=g['X'][tn];q=int(np.searchsorted(sn,query));old_s=g['X0'][sn];old_t=g['X0'][tn]
    op=RecordedMaterialProjection(xs,f,xt,t,pairs,old_s,old_t,order=6,output_nodes=[q])
    S=g['X'][g['sf'][active]];full_proxy=np.sum(np.linalg.norm(np.cross(S[:,1]-S[:,0],S[:,2]-S[:,0])+np.cross(S[:,2]-S[:,0],S[:,3]-S[:,0]),axis=1))/8
    return op,xs,xt,sn,tn,full_proxy,dict(xs=xs,xt=xt,old_source=old_s,old_target=old_t,source_faces=f,target_faces=t,pairs=pairs,query_local=q)


def block(row,force_ad=False):
    op,xs,xt,sn,tn,proxy,fixture=local_problem(row);mass_ref=G['reference_mass'][row];ratio=mass_ref/proxy
    if force_ad or ratio<1e-6:
        result=op.linearize(xs,xt);backend='AD_control' if force_ad else 'AD_thin_support'
        residual=rigid_derivative_residual(xs,xt,result[2],result[3])
        if residual>1e-11:raise ValueError('Full AD current material rigid residual '+str(residual)+' at row '+str(row))
    else:
        result,check=checked_material_linearize(op,xs,xt,chunk=128);backend=check['backend'];residual=check['final_rigid_residual']
    slip,mass,J,M=result
    if abs(mass[0]-mass_ref)>1e-9*proxy:raise ValueError('Current material forward mass disagrees with independent geometry')
    record=dict(row=row,slip=slip[0],area=mass[0],reference_geometry_area=mass_ref,full_area_proxy=proxy,
        support_ratio_proxy=ratio,backend=backend,rigid_residual=residual,source_node_id=int(G['ids'][G['nodes'][row]]))
    for b,nodes,offset in [(G['source_body'],sn,0),(G['target_body'],tn,3*len(sn))]:
        cc=(3*np.array([G['bi'][b][int(v)] for v in nodes])[:,None]+np.arange(3)).ravel()
        record['col%d'%b]=cc;record['J%d'%b]=J[:,offset:offset+len(cc)];record['M%d'%b]=M[:,offset:offset+len(cc)]
    return record


def main():
    OUT.mkdir(exist_ok=True);start=time.time();report=json.loads((RUN/'current_geometry_audit/summary.json').read_text())
    meta=increment_metadata(INCREMENT_CONTEXT);require_increment_identity(INCREMENT_CONTEXT,report)
    if not report['current_geometry_gates_passed'] or report['candidate_sha256']!=digest(RUN/'candidate.npz'):raise ValueError('Current geometry prerequisite failed')
    inputs=[RUN/'candidate.npz',P/'model_inputs/nodes.npz']+[P/('model_inputs/element_block_%02d.npy'%i) for i in range(4,12)]
    inputs += [R/('body_%d/mesh.npz'%b) for b in range(1,5)]+[RUN/('current_geometry_audit/pair%d_raw.npz'%a[0]) for a in PAIRS]
    contract=dict(source_sha256={f:digest(P/f) for f in SOURCES},input_sha256={str(f):digest(f) for f in inputs},
        **meta,FEM_field_labels=False,old_configuration='actual accepted displacement configuration' if INCREMENT_CONTEXT is not None else 'original accepted initial coordinates',material_weights='current overlap in both states')
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=contract:raise ValueError('Current material cache source/input mismatch')
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCES:z.write(P/f,f)
    if (OUT/'summary.json').exists():return
    nd=np.load(P/'model_inputs/nodes.npz');ids=nd['node_ids'];candidate=np.load(RUN/'candidate.npz')
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    X0,X=configuration_coordinates(ids,nd['coordinates_mm'],meshes,candidate,INCREMENT_CONTEXT)
    summaries=[]
    for cid,sb,tb,source_body,target_body in PAIRS:
        folder=OUT/('pair%d'%cid);folder.mkdir(exist_ok=True);(folder/'rows').mkdir(exist_ok=True);(folder/'controls').mkdir(exist_ok=True)
        sf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%sb))[:,5:9]);tf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%tb))[:,5:9])
        raw=np.load(RUN/('current_geometry_audit/pair%d_raw.npz'%cid));inventory=np.unique(sf);np.testing.assert_array_equal(ids[inventory],raw['source_node_ids'])
        valid=raw['projected_area_mm2']>0;nodes=inventory[valid];pieces={i:[] for i in range(len(sf))}
        for i,j,area in raw['overlap_pieces']:
            if area>0:pieces[int(i)].append(int(j))
        adj={int(v):[] for v in inventory}
        for i,face in enumerate(sf):
            for v in face:adj[int(v)].append(i)
        bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [source_body,target_body]}
        data=dict(X=X,X0=X0,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,bi=bi,source_body=source_body,target_body=target_body,reference_mass=raw['projected_area_mm2'][valid])
        init(data);controls=sorted(set([0,len(nodes)//2,int(np.argmin(data['reference_mass']))]))
        if len(raw['newly_supported_node_ids']):controls.append(int(np.searchsorted(ids[nodes],raw['newly_supported_node_ids'][0])))
        control_report=[]
        for q in sorted(set(controls)):
            op,xs,xt,_,_,proxy,fixture=local_problem(q);ad=block(q,force_ad=True);result=op.linearize(xs,xt);fast=complex_material_linearize(op,xs,xt,chunk=128)
            error=float(np.linalg.norm(fast[2]-result[2])/max(np.linalg.norm(result[2]),1e-20));ratio=data['reference_mass'][q]/proxy
            np.savez_compressed(folder/'controls'/('%05d.npz'%q),**fixture,J_AD=result[2],J_complex=fast[2],slip_AD=result[0],slip_complex=fast[0])
            control_report.append(dict(row=q,relative_complex_AD_error=error,support_ratio_proxy=float(ratio),full_AD_backend_used=bool(ratio<1e-6)))
            if ratio>=1e-6 and error>1e-7:raise ValueError('Well-supported current material acceleration failed independent AD control')
        write_json_atomic(folder/'controls.json',control_report)
        hp=folder/'row_hashes.json';hashes=json.loads(hp.read_text()) if hp.exists() else {};todo=[]
        for q in range(len(nodes)):
            path=folder/'rows'/('%05d.npz'%q)
            if path.exists():
                if hashes.get(str(q))!=digest(path):raise ValueError('Raw current material row hash missing or modified')
            else:todo.append(q)
        done=len(nodes)-len(todo)
        write_json_atomic(OUT/'status.json',dict(stage='current_material_derivatives',pid=os.getpid(),pair=cid,done=done,total=len(nodes),workers=16,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        with mp.get_context('spawn').Pool(16,initializer=init,initargs=(data,)) as pool:
            for row in pool.imap_unordered(block,todo,chunksize=1):
                q=int(row['row']);path=folder/'rows'/('%05d.npz'%q)
                with path.open('xb') as stream:np.savez_compressed(stream,**row)
                hashes[str(q)]=digest(path);write_json_atomic(hp,hashes);done+=1
                if done%32==0 or done==len(nodes):
                    if any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Current material source changed during build')
                    write_json_atomic(OUT/'status.json',dict(stage='current_material_derivatives',pid=os.getpid(),pair=cid,done=done,total=len(nodes),elapsed=time.time()-start,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));print(cid,done,'/',len(nodes),flush=True)
        rr={b:[] for b in [source_body,target_body]};cc={b:[] for b in rr};vv={b:[] for b in rr};slips=[];masses=[];backends={}
        for q in range(len(nodes)):
            with np.load(folder/'rows'/('%05d.npz'%q)) as a:
                slips.append(a['slip']);masses.append(a['area']);backend=str(a['backend']);backends[backend]=backends.get(backend,0)+1
                for b in rr:
                    c=a['col%d'%b];rr[b].append(np.repeat([2*q,2*q+1],len(c)));cc[b].append(np.tile(c,2));vv[b].append(a['J%d'%b].ravel())
        rigid=np.zeros((2*len(nodes),6))
        for b in rr:
            J=sparse.coo_matrix((np.concatenate(vv[b]),(np.concatenate(rr[b]),np.concatenate(cc[b]))),shape=(2*len(nodes),3*len(meshes[b]['X']))).tocsr()
            pos=X[np.searchsorted(ids,meshes[b]['node_ids'])];modes=np.column_stack([np.tile(e,len(pos)) for e in np.eye(3)]+[np.cross(e,pos).ravel() for e in np.eye(3)])
            rigid+=J@modes;sparse.save_npz(folder/('body%d_Jtangent.npz'%b),J)
        if abs(rigid).max()>=1e-7:raise ValueError('Assembled current material rigid invariance failed')
        np.savez_compressed(folder/'material_slip.npz',node_ids=ids[nodes],slip=slips,current_area=masses,rigid_virtual_slip=rigid,
            original_inventory_ids=ids[inventory],supported_mask=valid,newly_supported_node_ids=raw['newly_supported_node_ids'])
        summaries.append(dict(pair=cid,nodes=len(nodes),inventory=len(inventory),backends=backends,max_rigid_virtual_slip=float(abs(rigid).max()),controls=control_report))
        write_json_atomic(OUT/'partial_summary.json',dict(pairs=summaries,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
    report=dict(stage='complete',pairs=summaries,elapsed=time.time()-start,candidate_sha256=digest(RUN/'candidate.npz'),**meta,FEM_field_labels=False,history_committed=False,native_M10_friction_stiffness_verified=False)
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));write_json_atomic(OUT/'status.json',dict(stage='failed',accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
