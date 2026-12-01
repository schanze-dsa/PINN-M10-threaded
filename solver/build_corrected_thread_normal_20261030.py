"""Current thread normal derivatives on the finite-rebalanced candidate.

Uses fresh current overlap pieces and actual current coordinates. Checked
complex acceleration falls back to full AD without projecting rows. Each raw
row is saved and verified; no history/load step is accepted by this builder.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json,time,hashlib,traceback,multiprocessing as mp,zipfile
import numpy as np
from scipy import sparse
import build_thread_projected_jacobian_parallel as base
from atomic_status import write_json_atomic
from increment_configuration import configuration_coordinates,increment_metadata,require_increment_identity
P=Path(__file__).resolve().parent;R=base.ROOT
RUN=R/'finite_coupled_candidate_20261030_01';GEOMETRY=RUN/'current_geometry_audit'
OUT=R/'thread_projected_normal_corrected_20261030_01'
INCREMENT_CONTEXT=None
SOURCES=[Path(__file__).name,'build_thread_projected_jacobian_parallel.py','projected_contact_jacobian.py',
         'projected_contact_complex.py','projected_overlap.py','surface_projection_geometry.py','checked_projected_derivative.py','increment_configuration.py']


def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def prepare():
    a=np.load(P/'model_inputs/nodes.npz');ids=a['node_ids'];candidate=np.load(RUN/'candidate.npz')
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    _,X=configuration_coordinates(ids,a['coordinates_mm'],meshes,candidate,INCREMENT_CONTEXT)
    source=np.load(P/'model_inputs/element_block_10.npy');target=np.load(P/'model_inputs/element_block_11.npy')
    sf=np.searchsorted(ids,source[:,5:9]);tf=np.searchsorted(ids,target[:,5:9]);nodes=np.unique(sf)
    raw=np.load(GEOMETRY/'pair11_raw.npz');np.testing.assert_array_equal(ids[nodes],raw['source_node_ids'])
    if np.any(raw['projected_area_mm2']<=0):raise ValueError('Thread normal inventory needs an explicit support/event branch')
    pieces={i:[] for i in range(len(sf))}
    for i,j,area in raw['overlap_pieces']:
        if area>0:pieces[int(i)].append(int(j))
    adj={int(n):[] for n in nodes}
    for i,f in enumerate(sf):
        for n in f:adj[int(n)].append(i)
    bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [3,4]}
    ref={int(k):v for k,v in zip(nodes,raw['gap_current_mm'])}
    return dict(X=X,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,body_index=bi,reference=ref),meshes


def main():
    OUT.mkdir(exist_ok=True);(OUT/'rows').mkdir(exist_ok=True);start=time.time()
    geom=json.loads((GEOMETRY/'summary.json').read_text());meta=increment_metadata(INCREMENT_CONTEXT)
    require_increment_identity(INCREMENT_CONTEXT,geom)
    if not geom['current_geometry_gates_passed'] or geom['candidate_sha256']!=digest(RUN/'candidate.npz'):
        raise ValueError('Wait for a successful current-geometry audit of this exact trial')
    contract=dict(candidate_sha256=digest(RUN/'candidate.npz'),geometry_sha256=digest(GEOMETRY/'pair11_raw.npz'),
        source_sha256={f:digest(P/f) for f in SOURCES},geometry='actual advancing increment' if INCREMENT_CONTEXT is not None else 'finite-rebalanced frozen first increment',**meta,FEM_field_labels=False)
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=contract:raise ValueError('Refuse stale rows from different geometry/source')
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCES:z.write(P/f,f)
    if (OUT/'summary.json').exists():print('Already complete; no duplicate build',flush=True);return
    data,meshes=prepare();n=len(data['nodes']);hashpath=OUT/'row_hashes.json'
    hashes=json.loads(hashpath.read_text()) if hashpath.exists() else {}
    todo=[]
    for i in range(n):
        f=OUT/'rows'/('%05d.npz'%i)
        if f.exists():
            if hashes.get(str(i))!=digest(f):raise ValueError('Saved current row missing its provenance hash')
        else:todo.append(i)
    workers=16;done=n-len(todo)
    write_json_atomic(OUT/'status.json',dict(stage='current_normal_derivatives',pid=os.getpid(),workers=workers,done=done,total=n,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
    with mp.get_context('spawn').Pool(workers,initializer=base.init,initargs=(data,)) as pool:
        for row in pool.imap_unordered(base.block,todo,chunksize=1):
            i=int(row['row']);f=OUT/'rows'/('%05d.npz'%i)
            with f.open('xb') as stream:np.savez_compressed(stream,**row)
            hashes[str(i)]=digest(f);write_json_atomic(hashpath,hashes);done+=1
            if done%16==0 or done==n:
                if any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Current derivative source changed during build')
                write_json_atomic(OUT/'status.json',dict(stage='current_normal_derivatives',pid=os.getpid(),workers=workers,done=done,total=n,elapsed=time.time()-start,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
                print(done,'/',n,flush=True)
    gap=np.empty(n);mass=np.empty(n);rows={3:[],4:[]};cols={3:[],4:[]};values={3:[],4:[]};areas={3:[],4:[]};backends={}
    for i in range(n):
        with np.load(OUT/'rows'/('%05d.npz'%i)) as row:
            gap[i]=row['gap'];mass[i]=row['area'];backend=str(row['derivative_backend']);backends[backend]=backends.get(backend,0)+1
            for b in [3,4]:
                c=row['col%d'%b];rows[b].append(np.full(len(c),i));cols[b].append(c);values[b].append(row['J%d'%b]);areas[b].append(row['M%d'%b])
    rigid=np.zeros((n,6));reports=[]
    for b in [3,4]:
        shape=(n,3*len(meshes[b]['X']));rc=(np.concatenate(rows[b]),np.concatenate(cols[b]))
        J=sparse.coo_matrix((np.concatenate(values[b]),rc),shape=shape).tocsr();A=sparse.coo_matrix((np.concatenate(areas[b]),rc),shape=shape).tocsr()
        pos=data['X'][np.searchsorted(data['ids'],meshes[b]['node_ids'])]
        modes=np.column_stack([np.tile(e,len(pos)) for e in np.eye(3)]+[np.cross(e,pos).ravel() for e in np.eye(3)])
        rigid+=J@modes;sparse.save_npz(OUT/('body%d_Jnormal.npz'%b),J);sparse.save_npz(OUT/('body%d_Jarea.npz'%b),A)
        reports.append(dict(body=b,entries=J.nnz))
    if abs(rigid).max()>=1e-7:raise ValueError('Current assembled normal derivative fails rigid invariance')
    np.savez_compressed(OUT/'node_gap_area.npz',node_ids=data['ids'][data['nodes']],gap=gap,area=mass,rigid_virtual_gap=rigid)
    report=dict(stage='complete',bodies=reports,nodes=n,backends=backends,max_rigid_virtual_gap=float(abs(rigid).max()),
        elapsed=time.time()-start,**meta,FEM_field_labels=False,normal_only=True,
        limits='Current thread normal derivative only; tangential/history/native force contract and coupled solve remain')
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        write_json_atomic(OUT/'status.json',dict(stage='failed',accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
