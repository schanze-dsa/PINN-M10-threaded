"""Assemble original four meshes, elastic constants and physical support data."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'12')
from pathlib import Path
import json,time,traceback,hashlib,zipfile
import numpy as np
from scipy import sparse
from interface_body_operator import assemble_stiffness,remote_constraint

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
O=DATA_ROOT
def state(v):
    q=O/'build_status.tmp';q.write_text(json.dumps(v,indent=2),encoding='utf-8');q.replace(O/'build_status.json')

def main():
    O.mkdir(exist_ok=False);start=time.time()
    with zipfile.ZipFile(O/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['build_interface_body_operators.py','interface_body_operator.py','test_interface_body_operator.py','INTERFACE_OPERATOR_PLAN_20261029.md']:
            z.write(P/name,name)
    nodes=np.load(P/'model_inputs/nodes.npz');global_ids=nodes['node_ids'];X=nodes['coordinates_mm']
    bc=dict(np.load(P/'model_inputs/boundary_inputs.npz'));reports=[]
    for body in range(1,5):
        original=np.load(P/'training_inputs'/('body_%d.npz'%body))
        gconn=original['connectivity'];gnodes=np.unique(gconn)
        xyz=X[gnodes];conn=np.searchsorted(gnodes,gconn).astype(np.int32);n=3*len(xyz)
        dest=O/('body_%d'%body);dest.mkdir()
        def progress(done,total):
            if done%4096==0 or done==total:
                v=dict(stage='assembling',body=body,elements_done=done,elements_total=total,pid=os.getpid(),elapsed=time.time()-start)
                state(v);print(json.dumps(v),flush=True)
        K=assemble_stiffness(xyz,conn,200000.,.3,progress=progress)
        sparse.save_npz(dest/'Ke.npz',K)
        def local(ids):
            g=np.searchsorted(global_ids,ids);loc=np.searchsorted(gnodes,g)
            if np.any(loc>=len(gnodes)) or np.any(gnodes[loc]!=g):raise ValueError('Boundary node not in expected body')
            return loc
        mask=bc['spring_body']==body;sn=local(bc['spring_node_ids'][mask]);r=bc['spring_points'][mask]-bc['spring_anchors'][mask]
        direction=r/np.linalg.norm(r,axis=1)[:,None];blocks=bc['spring_stiffness'][mask,None,None]*np.einsum('ni,nj->nij',direction,direction)
        dofs=3*sn[:,None]+np.arange(3);rows=np.repeat(dofs,3,axis=1).ravel();cols=np.tile(dofs,(1,3)).ravel()
        Ks=sparse.coo_matrix((blocks.ravel(),(rows,cols)),shape=(n,n)).tocsr();sparse.save_npz(dest/'Ks.npz',Ks)
        fixed_nodes=local(bc['fixed_node_ids'][bc['fixed_body']==body]);fixed=(3*fixed_nodes[:,None]+np.arange(3)).ravel()
        if body==int(bc['remote_body']):
            remote=local(bc['remote_node_ids']);c=remote_constraint(bc['remote_points'],bc['remote_weights'],bc['pilot_point'])
            cr,cc=np.nonzero(c);C=sparse.coo_matrix((c[cr,cc],(cr,(3*remote[:,None]+np.arange(3)).ravel()[cc])),shape=(5,n)).tocsr()
        else:C=sparse.csr_matrix((0,n))
        sparse.save_npz(dest/'C.npz',C)
        np.savez_compressed(dest/'mesh.npz',X=xyz,connectivity=conn,global_nodes=gnodes,node_ids=global_ids[gnodes],fixed_dofs=fixed)
        report=dict(body=body,nodes=len(xyz),elements=len(conn),dofs=n,nnz=K.nnz,physical_springs=len(sn),fixed_dofs=len(fixed),remote_constraints=C.shape[0],
            material_E_MPa=200000.,nu=.3,element='initial_tangent_Bbar_H8',FEM_field_labels=False,finite_rotation_equivalence=False)
        (dest/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8');reports.append(report)
        state(dict(stage='body_saved',body=body,pid=os.getpid(),elapsed=time.time()-start));print(json.dumps(report),flush=True)
        del K,Ks,C,original
    (O/'manifest.json').write_text(json.dumps(dict(bodies=reports,FEM_field_labels=False,
        input_hashes={name:hashlib.sha256((P/'model_inputs'/name).read_bytes()).hexdigest() for name in ['nodes.npz','boundary_inputs.npz']},
        contract='initial-configuration linear diagnostic; original weak springs and local remote map'),indent=2),encoding='utf-8')
    state(dict(stage='complete',elapsed=time.time()-start,pid=os.getpid(),FEM_field_labels=False))

if __name__=='__main__':
    try:main()
    except Exception:
        O.mkdir(exist_ok=True,parents=True);state(dict(stage='failed',error=traceback.format_exc()));raise
