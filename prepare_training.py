"""Geometry/setup-only pools for first-increment diagnostic, never FEM fields."""
from pathlib import Path
import json,re,hashlib,os
import numpy as np
from training_core import hex_map
from contact_search import SurfaceSearch

P=Path(__file__).resolve().parent;I=P/'model_inputs';O=P/'training_inputs';O.mkdir(exist_ok=True)
a=np.load(I/'nodes.npz');ids=a['node_ids'];X=a['coordinates_mm']
L=np.array([[0,3,2,1],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]])
surfaces={};volumes={};body_conn={};rng=np.random.default_rng(20261028)
def area(T):return .5*(np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)+np.linalg.norm(np.cross(T[:,2]-T[:,0],T[:,3]-T[:,0]),axis=1))
def key(row):return tuple(sorted(set(map(int,row))))
for b in range(1,5):
    c=np.searchsorted(ids,np.load(I/('element_block_%02d.npy'%(b-1)))[:,11:19]);body_conn[b]=c
    T=X[c];v=np.zeros(len(c))
    for xi in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
        _,j=hex_map(T,np.tile(xi,(len(T),1)));v+=j
    volumes[b]=v
    faces=c[:,L].reshape(-1,4);owners=np.repeat(np.arange(len(c)),6)
    _,first,count=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    chosen=first[count==1];faces=faces[chosen];owners=owners[chosen]
    ar=area(X[faces]);good=ar>1e-12;faces=faces[good];owners=owners[good];ar=ar[good]
    normal=(np.cross(X[faces[:,1]]-X[faces[:,0]],X[faces[:,2]]-X[faces[:,0]])+
            np.cross(X[faces[:,2]]-X[faces[:,0]],X[faces[:,3]]-X[faces[:,0]]))
    bad=(normal*(X[faces].mean(1)-T[owners].mean(1))).sum(1)<0
    faces[bad]=faces[bad][:,[0,3,2,1]]
    surfaces[b]=(faces,ar)
    np.savez_compressed(O/('body_%d.npz'%b),vertices=X,connectivity=c,volume=v,
        surface=faces,surface_area=ar,bounds_min=T.min((0,1)),bounds_max=T.max((0,1)))
    print('Body',b,'volume',v.sum(),'boundary faces',len(faces),flush=True)

boundary=dict(np.load(I/'boundary_inputs.npz'));fixed=set(map(int,boundary['fixed_node_ids']))
excluded={b:set() for b in range(1,5)}
pairs=[(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2),(11,10,11,4,3)]
# Only scalar initialization/setup metadata, never pressure/stress/displacement.
log=(Path(os.environ['M10_ANSYS_MECH_DIR']).expanduser().resolve()/'solve.out').read_text(errors='replace')
slto={};pinball={}
for cid in [5,7,9,11]:
    m=re.search(r'real constant set\s+%d\s.*?The resulting elastic slip tolerance\s+([\d.Ee+-]+)'%cid,log,re.S)
    if m is None:raise ValueError('Missing initialization SLTO for pair %s'%cid)
    slto[cid]=float(m.group(1))
    m=re.search(r'real constant set\s+%d\s.*?The resulting pinball region\s+([\d.Ee+-]+)'%cid,log,re.S)
    if m is None:raise ValueError('Missing pinball initialization')
    pinball[cid]=float(m.group(1))
def oriented(block,b):
    raw=np.searchsorted(ids,np.load(I/('element_block_%02d.npy'%block))[:,5:9])
    lookup={key(f):f for f in surfaces[b][0]}
    out=[]
    for f in raw:
        if area(X[f][None])[0]<1e-12:continue
        if key(f) not in lookup:raise ValueError('Contact face is not an exterior solid face')
        out.append(lookup[key(f)])
    return np.array(out)
reports=[]
for cid,sblock,tblock,sbody,tbody in pairs:
    sf=oriented(sblock,sbody);tf=oriented(tblock,tbody)
    excluded[sbody].update(map(key,sf));excluded[tbody].update(map(key,tf))
    for direction,fa,fb,ba,bb in [(0,sf,tf,sbody,tbody),(1,tf,sf,tbody,sbody)]:
        weights=area(X[fa]);n=min(1024,len(fa));ix=rng.choice(len(fa),n,replace=False,p=weights/weights.sum())
        # Pool finite sampling; within-pool probabilities below retain area weights.
        q=X[fa[ix]].mean(1);tri=np.concatenate([fb[:,[0,1,2]],fb[:,[0,2,3]]])
        tv=X[tri];good=np.linalg.norm(np.cross(tv[:,1]-tv[:,0],tv[:,2]-tv[:,0]),axis=1)>1e-12;tri=tri[good]
        result=SurfaceSearch(X,tri).query(q)
        target=(X[tri[result['triangle']]]*result['barycentric'][:,:,None]).sum(1)
        T=X[fa[ix]]
        selfnormal=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])+np.cross(T[:,2]-T[:,0],T[:,3]-T[:,0])
        selfnormal/=np.linalg.norm(selfnormal,axis=1)[:,None]
        eligible=result['distance']<=pinball[cid]
        # The pool was drawn with probability proportional to area, so it is
        # sampled uniformly by the trainer; do not apply area a second time.
        np.savez_compressed(O/('pair_%d_%d.npz'%(cid,direction)),slave=q,target=target,
            normal=result['normal'],slave_body=ba,target_body=bb,slto=slto[cid],
            initial_gap=result['signed_gap'],distance=result['distance'],eligible=eligible,
            slave_normal=selfnormal,pinball=pinball[cid],mu=.15)
        reports.append(dict(pair=cid,direction=direction,samples=n,SLTO_mm=slto[cid],
            minimum_initial_signed_gap_mm=float(result['signed_gap'].min()),
            maximum_initial_signed_gap_mm=float(result['signed_gap'].max()),
            eligible_points=int(eligible.sum()),pinball_mm=pinball[cid]))
        print('Pair',cid,direction,n,'gap',result['signed_gap'].min(),result['signed_gap'].max(),flush=True)
remote=np.searchsorted(ids,np.load(I/'element_block_12.npy')[:,5:9]);excluded[3].update(map(key,remote))
for b in range(1,5):
    faces,ar=surfaces[b]
    keep=np.array([key(f) not in excluded[b] and not all(int(ids[k]) in fixed for k in f) for f in faces])
    np.savez_compressed(O/('free_%d.npz'%b),vertices=X,faces=faces[keep],area=ar[keep])
report=dict(contact_pools=reports,FEM_field_labels_used=False,seed=20261028,
    source_input_hash=json.loads((I/'input_audit.json').read_text())['source_sha256'],
    limitations=['triangle target geometry instead of native smoothed Q4 projection',
                 'fixed initial pairing; diagnostic first increment only',
                 'area-proportional finite contact pools, not sampling-convergence proof'])
(O/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
