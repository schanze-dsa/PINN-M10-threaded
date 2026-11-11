"""Four CPU workers resume the SAME saved normal-block batches."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json,time,hashlib,traceback,zipfile,multiprocessing as mp
import numpy as np
from scipy import sparse
from projected_contact_jacobian import RecordedProjection
from projected_contact_complex import complex_linearize
from atomic_status import write_json_atomic
from checked_projected_derivative import checked_linearize
from m10_release_paths import DATA_ROOT
P=Path(__file__).resolve().parent;ROOT=DATA_ROOT
CONFIG=os.environ.get('M10_NORMAL_CONFIG','frozen_candidate')
if CONFIG not in ['initial','frozen_candidate']:raise ValueError('Unknown normal reference geometry')
OUT=ROOT/('thread_projected_normal_initial_20261029' if CONFIG=='initial' else 'thread_projected_normal_20261029')
G=None

def state(value):
    write_json_atomic(OUT/'status.json',value)

def init(data):
    global G;G=data

def block(row):
    sf,tf=G['sf'],G['tf'];query=int(G['nodes'][row]);active=G['adj'][query];corners=np.unique(sf[active])
    nf=np.array(sorted(set(i for node in corners for i in G['adj'][int(node)])));sn=np.unique(sf[nf]);f=np.searchsorted(sn,sf[nf])
    tr=sorted(set(j for i in active for j in G['pieces'][i]));tn=np.unique(tf[tr]);t=np.searchsorted(tn,tf[tr]);ti={v:i for i,v in enumerate(tr)}
    pairs=[(int(np.searchsorted(nf,i)),ti[j]) for i in active for j in G['pieces'][i]]
    xs=G['X'][sn];xt=G['X'][tn];q=int(np.searchsorted(sn,query));op=RecordedProjection(xs,f,xt,t,pairs,order=6,output_nodes=[q])
    if os.environ.get('M10_NORMAL_DERIVATIVE')=='AD':
        g,m,j,a=op.linearize(xs,xt);backend='AD'
    else:
        (g,m,j,a),check=checked_linearize(op,xs,xt,chunk=128);backend=check['backend']
    if not np.isfinite(j).all() or not np.isfinite(a).all():raise ValueError('Nonfinite block at '+str(row))
    if abs(g[0]-G['reference'][query])>1e-8:raise ValueError('Recorded forward mismatch at '+str(row))
    result=dict(row=row,gap=g[0],area=m[0],derivative_backend=backend)
    for b,nn,offset in [(4,sn,0),(3,tn,xs.size)]:
        cc=(3*np.array([G['body_index'][b][int(v)] for v in nn])[:,None]+np.arange(3)).ravel()
        result['col%d'%b]=cc;result['J%d'%b]=j[0,offset:offset+len(cc)];result['M%d'%b]=a[0,offset:offset+len(cc)]
    return result

def prepare():
    nd=np.load(P/'model_inputs/nodes.npz');ids=nd['node_ids'];X=nd['coordinates_mm'].copy();file=ROOT/'training_03_native_EAS3/candidate.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((OUT/'contract.json').read_text())['candidate_sha256']
    candidate=np.load(file);meshes={}
    for b in range(1,5):
        mesh=dict(np.load(ROOT/('body_%d/mesh.npz'%b)));meshes[b]=mesh
        if CONFIG=='frozen_candidate':X[np.searchsorted(ids,mesh['node_ids'])]+=candidate['body%d_u'%b]
    source=np.load(P/'model_inputs/element_block_10.npy');target=np.load(P/'model_inputs/element_block_11.npy');sf=np.searchsorted(ids,source[:,5:9]);tf=np.searchsorted(ids,target[:,5:9]);nodes=np.unique(sf)
    audit_folder='m10_projection_full_initial_20261029_v2' if CONFIG=='initial' else 'm10_projection_full_frozen_20261029_v2'
    audit=json.loads((P/audit_folder/'results.json').read_text());assert not audit['failures'];fl={int(v):i for i,v in enumerate(source[:,0])};tl={int(v):i for i,v in enumerate(target[:,0])}
    pieces={fl[r['source']]:[tl[v['target']] for v in r['overlap_pieces']] for r in audit['faces']};adj={int(n):[] for n in nodes}
    for i,face in enumerate(sf):
        for node in face:adj[int(node)].append(i)
    bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [3,4]}
    ref={int(np.searchsorted(ids,r['node'])):r['predicted_gap_mm'] for r in audit['rows']}
    return dict(X=X,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,body_index=bi,reference=ref),meshes

def pack(data,meshes,start):
    files=sorted((OUT/'batches').glob('*.npz'));all_data=[dict(np.load(f)) for f in files];nodes=data['nodes'];ids=data['ids'];g=np.concatenate([v['gap'] for v in all_data]);m=np.concatenate([v['area'] for v in all_data]);reports=[];rigid=np.zeros((len(nodes),6));lam=np.random.default_rng(20).normal(size=len(nodes));F=np.zeros(3);T=np.zeros(3)
    for b in [3,4]:
        rr=np.concatenate([v['row%d'%b] for v in all_data]);cc=np.concatenate([v['col%d'%b] for v in all_data]);shape=(len(nodes),3*len(meshes[b]['X']))
        J=sparse.coo_matrix((np.concatenate([v['J%d'%b] for v in all_data]),(rr,cc)),shape=shape).tocsr();M=sparse.coo_matrix((np.concatenate([v['M%d'%b] for v in all_data]),(rr,cc)),shape=shape).tocsr()
        sparse.save_npz(OUT/('body%d_Jnormal.npz'%b),J);sparse.save_npz(OUT/('body%d_Jarea.npz'%b),M);pos=data['X'][np.searchsorted(ids,meshes[b]['node_ids'])]
        for k,e in enumerate(np.eye(3)):rigid[:,k]+=J@np.tile(e,len(pos));rigid[:,k+3]+=J@np.cross(e,pos).ravel()
        force=(J.T@lam).reshape(-1,3);F+=force.sum(0);T+=np.cross(pos,force).sum(0);reports.append(dict(body=b,shape=shape,stored_entries=J.nnz))
    assert max(abs(rigid).max(),np.linalg.norm(F),np.linalg.norm(T))<1e-7
    np.savez_compressed(OUT/'node_gap_area.npz',node_ids=ids[nodes],gap=g,area=m,rigid_virtual_gap=rigid)
    report=dict(stage='complete',normal_only=True,trained=False,accepted_steps=0,nodes=len(nodes),bodies=reports,max_rigid_virtual_gap=float(abs(rigid).max()),force_sum_N=F.tolist(),moment_sum_Nmm=T.tolist(),elapsed_parallel_run=time.time()-start,limits='Thread normal sparse block only; not tangential material history or native contact-force equivalence.')
    (OUT/'summary.json').write_text(json.dumps(report,indent=2));state(report);print(json.dumps(report),flush=True)

def main():
    start=time.time()
    OUT.mkdir(exist_ok=True);(OUT/'batches').mkdir(exist_ok=True)
    contract=OUT/'contract.json'
    if not contract.exists():
        contract.write_text(json.dumps(dict(candidate_sha256=hashlib.sha256((ROOT/'training_03_native_EAS3/candidate.npz').read_bytes()).hexdigest(),geometry=CONFIG,normal_only=True,trained=False,accepted_steps=0),indent=2))
    if (OUT/'summary.json').exists():print('Already complete');return
    data,meshes=prepare();begin=0
    for f in sorted((OUT/'batches').glob('*.npz')):
        with np.load(f) as a:assert int(a['start'])==begin;begin=int(a['stop'])
    files=['build_thread_projected_jacobian_parallel.py','projected_contact_complex.py','projected_contact_jacobian.py']
    with zipfile.ZipFile(OUT/'parallel_source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(P/name,name)
    workers=4;batch=[];batch_start=begin;total=len(data['nodes']);state(dict(stage='starting_workers',pid=os.getpid(),workers=workers,nodes_done=begin,nodes_total=total));print('Resume at',begin,'with',workers,'CPU workers',flush=True)
    with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(data,)) as pool:
        for r in pool.imap(block,range(begin,total),chunksize=4):
            batch.append(r);done=r['row']+1
            if len(batch)>=64 or done==total:
                raw=dict(start=batch_start,stop=done,node_ids=data['ids'][data['nodes'][batch_start:done]],gap=np.array([r['gap'] for r in batch]),area=np.array([r['area'] for r in batch]))
                for b in [3,4]:
                    raw['row%d'%b]=np.concatenate([np.full(len(v['col%d'%b]),v['row']) for v in batch])
                    for key in ['col','J','M']:raw[key+str(b)]=np.concatenate([v[key+str(b)] for v in batch])
                np.savez_compressed(OUT/'batches'/('%05d_%05d.npz'%(batch_start,done)),**raw)
                elapsed=time.time()-start;state(dict(stage='assembling',pid=os.getpid(),workers=workers,nodes_done=done,nodes_total=total,resumed_at=begin,elapsed_this_run=elapsed,estimated_remaining_seconds=(total-done)*elapsed/max(done-begin,1),normal_only=True))
                print(done,'/',total,'elapsed',round(elapsed,1),flush=True);batch=[];batch_start=done
    state(dict(stage='packing_sparse',nodes_done=total,nodes_total=total));pack(data,meshes,start)

if __name__=='__main__':
    try:main()
    except Exception:state(dict(stage='failed',error=traceback.format_exc(),trained=False));raise
