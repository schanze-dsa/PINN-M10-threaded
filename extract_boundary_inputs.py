"""Create boundary batches only from original geometry, APDL and exported inputs."""
from pathlib import Path
import re,json,hashlib
import numpy as np
from boundary_constraints import decode_component,quad_nodal_areas

P=Path(__file__).resolve().parent;I=P/'model_inputs'
a=np.load(I/'nodes.npz');ids=a['node_ids'];X=a['coordinates_mm']
lines=(I/'boundary_and_load_original.apdl').read_text(encoding='utf-8').splitlines()
i=next(j for j,s in enumerate(lines) if s.upper().startswith('CMBLOCK,_FIXEDSU,'))
count=int(lines[i].split(',')[-1]);entries=[]
for line in lines[i+2:]:
    if not re.fullmatch(r'[\s\d+-]+',line):break
    entries.extend(map(int,line.split()))
fixed=decode_component(entries,count)
body=np.zeros(len(ids),np.int64)
for b in range(4):
    nn=np.unique(np.load(I/('element_block_%02d.npy'%b))[:,11:19])
    ix=np.searchsorted(ids,nn);assert np.array_equal(ids[ix],nn)
    assert np.all(body[ix]==0),'Body topology shares nodes; explicit treatment needed'
    body[ix]=b+1
def lookup(nn):
    ix=np.searchsorted(ids,nn)
    assert np.all(ix<len(ids)) and np.array_equal(ids[ix],nn)
    return ix
fi=lookup(fixed);assert np.all(body[fi]>0)
remote_faces=np.load(I/'element_block_12.npy')[:,5:9]
rn=np.unique(remote_faces);ri=lookup(rn);assert np.all(body[ri]==3)
conn=np.searchsorted(rn,remote_faces)
weights=quad_nodal_areas(X[ri],conn);assert np.all(weights>0)
pilot=972640;pi=lookup(np.array([pilot]))[0]
springs=np.loadtxt(P/'boundary_verification/weak_springs.csv')
assert springs.shape==(96,10)
sid=springs[:,1].astype(np.int64);si=lookup(sid)
np.testing.assert_allclose(X[si],springs[:,3:6],atol=1e-12)
assert np.all(body[si]>0)
assert np.all(springs[:,9]>0)
target=I/'boundary_inputs.npz'
np.savez_compressed(target,fixed_node_ids=fixed,fixed_points=X[fi],fixed_body=body[fi],
    remote_node_ids=rn,remote_points=X[ri],remote_faces=conn,remote_weights=weights,
    remote_body=np.array(3),pilot_point=X[pi],
    spring_element_ids=springs[:,0].astype(np.int64),spring_node_ids=sid,
    spring_anchor_ids=springs[:,2].astype(np.int64),spring_points=X[si],
    spring_anchors=springs[:,6:9],spring_stiffness=springs[:,9],spring_body=body[si])
report=dict(fixed_nodes=len(fixed),fixed_body_counts={str(b):int(sum(body[fi]==b)) for b in range(1,5)},
    remote_faces=len(conn),remote_nodes=len(rn),remote_reference_area_mm2=float(weights.sum()),
    pilot_node=pilot,pilot_point_mm=X[pi].tolist(),pilot_UZ_prescribed=False,
    remote_type='deformable force-distributed MPC, not pointwise rigid',
    weights='reference Q4 nodal-area integrals; native finite-rotation equivalence unverified',
    spring_count=len(springs),spring_counts={str(b):int(sum(body[si]==b)) for b in range(1,5)},
    spring_stiffness_range_N_per_mm=[float(min(springs[:,9])),float(max(springs[:,9]))],
    FEM_solution_labels_used=False,boundary_npz_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
(I/'boundary_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
