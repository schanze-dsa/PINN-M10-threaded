"""Read-only ANSYS model input extraction; FEM solution segregated from inputs."""
from pathlib import Path
import json,hashlib,os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ['M10_ANSYS_MECH_DIR']).expanduser().resolve()
O=HERE/'model_inputs';O.mkdir(exist_ok=True)
p=SRC/'ds.dat';lines=p.read_text(encoding='utf-8',errors='replace').splitlines();nodes={};blocks=[];i=0
while i<len(lines):
    s=lines[i].strip().lower()
    if s.startswith('nblock,'):
        i+=2
        while i<len(lines) and not lines[i].strip().startswith('-1'):
            line=lines[i]
            if line.strip():
                k=int(line[:9]);nodes[k]=[float(line[9+j*20:29+j*20]) for j in range(3)]
            i+=1
    elif s.startswith('eblock,'):
        header=lines[i];fmt=lines[i+1];i+=2;rows=[]
        while i<len(lines) and not lines[i].strip().startswith('-1'):
            line=lines[i]
            if line.strip():rows.append([int(line[j:j+9]) for j in range(0,len(line),9) if line[j:j+9].strip()])
            i+=1
        width=max(map(len,rows));arr=np.zeros((len(rows),width),np.int64)
        for j,row in enumerate(rows):arr[j,:len(row)]=row
        name='element_block_%02d'%len(blocks);np.save(O/(name+'.npy'),arr);blocks.append(dict(file=name+'.npy',header=header,format=fmt,rows=len(rows),width=width,solid='solid' in s))
    i+=1
ids=np.array(sorted(nodes));xyz=np.array([nodes[k] for k in ids]);np.savez_compressed(O/'nodes.npz',node_ids=ids,coordinates_mm=xyz)
bodies=[]
for block in blocks:
    if not block['solid']:continue
    a=np.load(O/block['file']);assert a.shape[1]==19
    n=np.unique(a[:,11:19]);ix=np.searchsorted(ids,n);assert np.array_equal(ids[ix],n)
    bodies.append(dict(element_block=block['file'],material=int(a[0,0]),element_type=int(a[0,1]),elements=len(a),unique_nodes=len(n),bounds_min_mm=xyz[ix].min(0).tolist(),bounds_max_mm=xyz[ix].max(0).tolist()))
contact=[dict(line=i+1,text=s) for i,s in enumerate(lines) if any(s.lower().startswith(k) for k in ['keyo,cid','rmod,cid','mp,mu,cid','*set,cid','*set,tid'])]
pos=next(i for i,s in enumerate(lines) if 'fixed supports' in s.lower());(O/'boundary_and_load_original.apdl').write_text('\n'.join(lines[pos:]),encoding='utf-8')
report=dict(source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),nodes=len(ids),bodies=bodies,element_blocks=blocks,contact_commands=contact,large_deformation=any(s.strip().lower().startswith('nlgeom,on') for s in lines),FEM_solution_values_in_model_inputs=False,thread_geometry_verified=False)
(O/'input_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(nodes=len(ids),bodies=bodies,stage='model_input_extraction_complete'),indent=2),flush=True)
