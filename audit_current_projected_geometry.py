"""Re-search and integrate actual X+u geometry of all four contact pairs.

No training, reference field comparison or old projection locations reused.
Unsupported/new support and every integration failure are preserved explicitly.
This evaluates geometry only and cannot certify finite constitutive/history.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
from scipy.spatial import cKDTree
from projected_overlap import integrate_quad_overlap
from surface_projection_geometry import nodal_contact_normals,_unit
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
ROOT=DATA_ROOT
RUN=ROOT/'training_projected_nodal_20261030_01'
OUT=RUN/'current_geometry_audit'


def evaluate_pair(xs,faces,xt,targets,pinball,progress=None):
    ns=nodal_contact_normals(xs,faces);ray=_unit(ns[faces].sum(1));T=xt[targets]
    tc=T.mean(1);tr=np.linalg.norm(T-tc[:,None],axis=2).max(1);tree=cKDTree(tc)
    nt=_unit(np.cross(T[:,1]-T[:,0],T[:,3]-T[:,0]))
    num=np.zeros(len(xs));mass=np.zeros(len(xs));failures=[];coverage=[];pieces=[]
    for i,f in enumerate(faces):
        S=xs[f];center=S.mean(0);sr=np.linalg.norm(S-center,axis=1).max()
        candidate=tree.query_ball_point(center,sr+float(tr.max())+pinball)
        candidate=[j for j in candidate if np.linalg.norm(tc[j]-center)-sr-tr[j]<=pinball and nt[j]@ray[i]<-1e-12]
        total=0.
        for j in candidate:
            try:
                a,m,meta=integrate_quad_overlap(S,T[j],ray[i],ns[f],order=6)
                if not meta['points']:continue
                lo=meta['ray_distance_min_mm'];hi=meta['ray_distance_max_mm']
                if lo>pinball or hi<-pinball:continue
                if lo<-pinball or hi>pinball:raise ValueError('Partial pinball depth cut requires explicit integration')
                np.add.at(num,f,a);np.add.at(mass,f,m);total+=meta['projected_area']
                pieces.append([i,int(j),meta['projected_area']])
            except ValueError as e:failures.append(dict(source_face=i,target_face=int(j),error=str(e)))
        source_area=sum(np.cross(S[k]-S[0],S[k+1]-S[0])@ray[i]/2 for k in [1,2])
        value=total/source_area;coverage.append(value)
        if value>1+1e-6:failures.append(dict(source_face=i,error='Multiple projected layers',coverage=value))
        if progress and (i+1)%128==0:progress(i+1,len(faces),len(failures))
    return num,mass,dict(failures=failures,face_coverage=np.array(coverage),overlap_pieces=np.asarray(pieces).reshape(-1,3))


def main():
    OUT.mkdir(exist_ok=False);start=time.time();state=json.loads((RUN/'status.json').read_text())
    assert state['stage']=='complete_diagnostic_unaccepted'
    data=dict(np.load(RUN/'candidate.npz'));a=np.load(P/'model_inputs/nodes.npz');ids=a['node_ids'];X=a['coordinates_mm'].copy()
    for b in range(1,5):
        mesh=np.load(ROOT/('body_%d/mesh.npz'%b));where=np.searchsorted(ids,mesh['node_ids'])
        np.testing.assert_array_equal(ids[where],mesh['node_ids']);X[where]+=data['body%d_u'%b]
    geom=np.load(ROOT/'nodal_bundle_initial_20261030/geometry.npz');reports=[]
    for cid,sb,tb in [(5,4,5),(7,6,7),(9,8,9),(11,10,11)]:
        source=np.load(P/'model_inputs'/('element_block_%02d.npy'%sb));target=np.load(P/'model_inputs'/('element_block_%02d.npy'%tb))
        sf=np.searchsorted(ids,source[:,5:9]);tf=np.searchsorted(ids,target[:,5:9]);sn,si=np.unique(sf,return_inverse=True);tn,ti=np.unique(tf,return_inverse=True)
        setup=np.load(P/'contact_sampling_20261029_v2/train'/('pair_%d_0.npz'%cid));pinball=float(setup['pinball'])
        def progress(done,total,failures):write_json_atomic(OUT/'status.json',dict(stage='integrating_current_geometry',pid=os.getpid(),pair=cid,faces_done=done,faces_total=total,failures=failures))
        num,mass,meta=evaluate_pair(X[sn],si.reshape(sf.shape),X[tn],ti.reshape(tf.shape),pinball,progress)
        valid=mass>0;g=np.full(len(sn),np.nan);g[valid]=num[valid]/mass[valid]
        mask=geom['pair']==cid;old_nodes=geom['source_node_ids'][mask];old_gap=data['gap_linear_mm'][mask]
        idx=np.searchsorted(ids[sn],old_nodes);np.testing.assert_array_equal(ids[sn][idx],old_nodes)
        comparable=valid[idx];difference=g[idx[comparable]]-old_gap[comparable]
        created=np.setdiff1d(ids[sn][valid],old_nodes);lost=old_nodes[~comparable]
        maxpen=float(np.maximum(-g[valid],0).max()) if valid.any() else None
        np.savez_compressed(OUT/('pair%d_raw.npz'%cid),source_node_ids=ids[sn],source_element_ids=source[:,0],
            gap_current_mm=g,numerator=num,projected_area_mm2=mass,face_coverage=meta['face_coverage'],
            overlap_pieces=meta['overlap_pieces'],old_supported_node_ids=old_nodes,old_linear_gap_mm=old_gap,
            newly_supported_node_ids=created,lost_support_node_ids=lost)
        report=dict(pair=cid,source_faces=len(sf),original_source_nodes=len(sn),current_supported_nodes=int(valid.sum()),
            unsupported_nodes=int((~valid).sum()),newly_supported_nodes=len(created),lost_support_nodes=len(lost),
            integration_failures=meta['failures'],nodal_area_lower_bound_only=bool(meta['failures']),pinball_mm=pinball,
            max_current_projected_penetration_mm=maxpen,
            max_linear_current_gap_difference_mm=float(abs(difference).max()) if len(difference) else None,
            current_geometry_gate_passed=not meta['failures'] and maxpen is not None and maxpen<=1e-4,
            support_transition_requires_resolution=bool(len(created) or len(lost)))
        reports.append(report)
    report=dict(stage='complete',pairs=reports,elapsed=time.time()-start,accepted=False,accepted_steps=0,
        current_geometry_gates_passed=all(r['current_geometry_gate_passed'] for r in reports),
        support_transitions_resolved=not any(r['support_transition_requires_resolution'] for r in reports),
        physical_acceptance_passed=False,native_pressure_equivalence_verified=False,
        candidate_sha256=hashlib.sha256((RUN/'candidate.npz').read_bytes()).hexdigest())
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(stage='failed',error=traceback.format_exc()));raise
