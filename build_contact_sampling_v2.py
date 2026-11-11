"""Fresh area-correct independent contact pools; never imports reference fields."""
from pathlib import Path
import numpy as np,json,time,hashlib
from contact_sampling import q4_areas,sample_q4
from contact_search import SurfaceSearch
P=Path(__file__).resolve().parent;O=P/'contact_sampling_20261029_v2';I=P/'model_inputs'
def key(a):return tuple(sorted(set(map(int,a))))
def main():
    O.mkdir(exist_ok=False);start=time.time();n=np.load(I/'nodes.npz');ids=n['node_ids'];X=n['coordinates_mm'];body={b:dict(np.load(P/'training_inputs'/('body_%d.npz'%b))) for b in range(1,5)};report=[]
    for cid,sb,tb,ba,bb in [(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2),(11,10,11,4,3)]:
        def oriented(block,b):
            fa=np.searchsorted(ids,np.load(I/('element_block_%02d.npy'%block))[:,5:9]);lookup={key(v):v for v in body[b]['surface']};out=[]
            for face in fa:
                if len(set(map(int,face)))<3:continue
                if key(face) not in lookup:raise ValueError('Missing oriented boundary face')
                out.append(lookup[key(face)])
            faces=np.array(out);return faces[q4_areas(X,faces)>1e-12]
        sf=oriented(sb,ba);tf=oriented(tb,bb)
        for direction,fa,fb,slave_body,target_body in [(0,sf,tf,ba,bb),(1,tf,sf,bb,ba)]:
            tri=np.concatenate([fb[:,[0,1,2]],fb[:,[0,2,3]]]);T=X[tri];tri=tri[np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)>1e-12];search=SurfaceSearch(X,tri)
            old=dict(np.load(P/'training_inputs'/('pair_%d_%d.npz'%(cid,direction))));ar=q4_areas(X,fa)
            diag=dict(pair=cid,direction=direction,source_faces=len(fa),old_pool_size=len(old['slave']),face_area_min=float(ar.min()),face_area_max=float(ar.max()),face_area_CV=float(ar.std()/ar.mean()))
            for label,count,seed in [('train',4096,2026102901),('heldout',2048,2026102902)]:
                seed=seed+(100000 if label=='heldout' else 0)
                out=O/label;out.mkdir(exist_ok=True);d=sample_q4(X,fa,count,np.random.default_rng(seed+cid*10+direction));result=search.query(d['slave'])
                d.update(target=result['closest'],normal=result['normal'],slave_body=slave_body,target_body=target_body,slto=old['slto'],mu=old['mu'],pinball=old['pinball'],
                    initial_gap=result['signed_gap'],distance=result['distance'],eligible=result['distance']<=float(old['pinball']),target_triangle=result['triangle'],target_barycentric=result['barycentric'])
                np.savez_compressed(out/('pair_%d_%d.npz'%(cid,direction)),**d)
                diag[label]=dict(samples=count,seed=seed+cid*10+direction,unique_faces=int(len(np.unique(d['source_face']))),weight_mean=float(d['sampling_weight'].mean()),initial_gap_min=float(result['signed_gap'].min()),eligible_fraction=float(d['eligible'].mean()))
            report.append(diag);(O/'report.json').write_text(json.dumps(dict(pairs=report,elapsed=time.time()-start,no_FEM_fields=True),indent=2),encoding='utf-8');print(json.dumps(diag),flush=True)
    (O/'state.json').write_text(json.dumps(dict(stage='complete',elapsed=time.time()-start,heldout_independent=True)),encoding='utf-8')
if __name__=='__main__':main()

