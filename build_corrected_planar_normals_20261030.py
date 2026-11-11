"""Rebuild current normal blocks for the three nominally planar pairs.

The same checked Q4 recording kernel is used even if a surface has warped.
Original inventories and zero support are retained; active equation rows are
positive-mass only. New support is NOT silently called a resolved contact event.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,hashlib,traceback,multiprocessing as mp,zipfile
import numpy as np
from scipy import sparse
import build_thread_projected_jacobian_parallel as base
from atomic_status import write_json_atomic
from increment_configuration import configuration_coordinates,increment_metadata,require_increment_identity
P=Path(__file__).resolve().parent;R=base.ROOT;RUN=R/'finite_coupled_candidate_20261030_01'
OUT=R/'planar_normal_corrected_20261030_01'
INCREMENT_CONTEXT=None
PAIRS=[(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2)]
SOURCE=[Path(__file__).name,'build_thread_projected_jacobian_parallel.py','projected_contact_jacobian.py',
        'projected_contact_complex.py','projected_overlap.py','surface_projection_geometry.py','checked_projected_derivative.py','increment_configuration.py']


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def block(row):
    # The existing star kernel names its source/target slots 4/3. These are
    # algebraic slots only; explicitly remap returned columns to actual bodies.
    result=base.block(row);source,target=base.G['actual_bodies'];out={k:v for k,v in result.items() if not any(k==p+str(b) for p in ['col','J','M'] for b in [3,4])}
    for slot,body in [(4,source),(3,target)]:
        for prefix in ['col','J','M']:out[prefix+str(body)]=result[prefix+str(slot)]
    return out


def main():
    OUT.mkdir(exist_ok=True);start=time.time();nodes=np.load(P/'model_inputs/nodes.npz');ids=nodes['node_ids']
    meta=increment_metadata(INCREMENT_CONTEXT)
    require_increment_identity(INCREMENT_CONTEXT,json.loads((RUN/'current_geometry_audit/summary.json').read_text()))
    candidate=np.load(RUN/'candidate.npz');meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    _,X=configuration_coordinates(ids,nodes['coordinates_mm'],meshes,candidate,INCREMENT_CONTEXT)
    inputs=[RUN/'candidate.npz',P/'model_inputs/nodes.npz']+[P/('model_inputs/element_block_%02d.npy'%i) for i in [4,5,6,7,8,9]]
    inputs += [R/('body_%d/mesh.npz'%b) for b in range(1,5)]
    inputs += [RUN/('current_geometry_audit/pair%d_raw.npz'%v[0]) for v in PAIRS]
    contract=dict(source_sha256={f:digest(P/f) for f in SOURCE},input_sha256={str(f):digest(f) for f in inputs},candidate_sha256=digest(RUN/'candidate.npz'),**meta)
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=contract:raise ValueError('Current plane cache input/source mismatch')
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCE:z.write(P/f,f)
    if (OUT/'summary.json').exists():return
    reports=[]
    for cid,sblock,tblock,sbody,tbody in PAIRS:
        folder=OUT/('pair%d'%cid);folder.mkdir(exist_ok=True);(folder/'rows').mkdir(exist_ok=True)
        sf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%sblock))[:,5:9]);tf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%tblock))[:,5:9])
        raw=np.load(RUN/('current_geometry_audit/pair%d_raw.npz'%cid));inventory=np.unique(sf);np.testing.assert_array_equal(ids[inventory],raw['source_node_ids'])
        supported=raw['projected_area_mm2']>0;active=inventory[supported];pieces={i:[] for i in range(len(sf))}
        for i,j,area in raw['overlap_pieces']:
            if area>0:pieces[int(i)].append(int(j))
        adj={int(n):[] for n in inventory}
        for i,f in enumerate(sf):
            for n in f:adj[int(n)].append(i)
        mapping={4:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[sbody]['node_ids']))},
                 3:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[tbody]['node_ids']))}}
        data=dict(X=X,ids=ids,sf=sf,tf=tf,nodes=active,pieces=pieces,adj=adj,body_index=mapping,actual_bodies=[sbody,tbody],
                  reference={int(n):g for n,g in zip(inventory,raw['gap_current_mm'])})
        hp=folder/'row_hashes.json';hashes=json.loads(hp.read_text()) if hp.exists() else {};todo=[]
        for q in range(len(active)):
            path=folder/'rows'/('%05d.npz'%q)
            if path.exists():
                if hashes.get(str(q))!=digest(path):raise ValueError('Plane current row lacks its provenance hash')
            else:todo.append(q)
        done=len(active)-len(todo)
        write_json_atomic(OUT/'status.json',dict(stage='current_plane_normals',pid=os.getpid(),pair=cid,done=done,total=len(active),workers=16,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        with mp.get_context('spawn').Pool(16,initializer=base.init,initargs=(data,)) as pool:
            for row in pool.imap_unordered(block,todo,chunksize=1):
                q=int(row['row']);path=folder/'rows'/('%05d.npz'%q)
                with path.open('xb') as stream:np.savez_compressed(stream,**row)
                hashes[str(q)]=digest(path);write_json_atomic(hp,hashes);done+=1
                if done%16==0 or done==len(active):
                    if any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Plane kernel source changed mid-build')
                    write_json_atomic(OUT/'status.json',dict(stage='current_plane_normals',pid=os.getpid(),pair=cid,done=done,total=len(active),elapsed=time.time()-start,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));print(cid,done,'/',len(active),flush=True)
        gaps=np.empty(len(active));area=np.empty(len(active));rr={b:[] for b in [sbody,tbody]};cc={b:[] for b in rr};vv={b:[] for b in rr};aa={b:[] for b in rr}
        for q in range(len(active)):
            with np.load(folder/'rows'/('%05d.npz'%q)) as a:
                gaps[q]=a['gap'];area[q]=a['area']
                for b in rr:
                    c=a['col%d'%b];rr[b].append(np.full(len(c),q));cc[b].append(c);vv[b].append(a['J%d'%b]);aa[b].append(a['M%d'%b])
        rigid=np.zeros((len(active),6))
        for b in rr:
            shape=(len(active),3*len(meshes[b]['X']));rc=(np.concatenate(rr[b]),np.concatenate(cc[b]));J=sparse.coo_matrix((np.concatenate(vv[b]),rc),shape=shape).tocsr();A=sparse.coo_matrix((np.concatenate(aa[b]),rc),shape=shape).tocsr()
            pos=X[np.searchsorted(ids,meshes[b]['node_ids'])];modes=np.column_stack([np.tile(e,len(pos)) for e in np.eye(3)]+[np.cross(e,pos).ravel() for e in np.eye(3)])
            rigid+=J@modes;sparse.save_npz(folder/('body%d_Jnormal.npz'%b),J);sparse.save_npz(folder/('body%d_Jarea.npz'%b),A)
        if abs(rigid).max()>=1e-7:raise ValueError('Current plane normal fails assembled rigid invariance')
        np.savez_compressed(folder/'node_gap_area.npz',node_ids=ids[active],gap=gaps,area=area,
                            original_inventory_ids=ids[inventory],supported_mask=supported,rigid_virtual_gap=rigid)
        reports.append(dict(pair=cid,rows=len(active),inventory=len(inventory),max_rigid_virtual_gap=float(abs(rigid).max())))
    report=dict(stage='complete',pairs=reports,elapsed=time.time()-start,**meta,support_events_resolved=False,FEM_field_labels=False,normal_only=True)
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        write_json_atomic(OUT/'status.json',dict(stage='failed',accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
