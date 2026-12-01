"""Full nonlinear re-search/reintegration after real NN updates.

Never turns a smaller frozen loss into an accepted step. All original points,
loaded support loss, raw force moments, and failed quadratures stay visible.
An optional actual accepted context supplies bulk/contact history and angle.
Without it only the explicit zero-reference first increment is supported.
No FEM response labels or acceptance certificates are generated here.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS']:os.environ[key]='16'
from pathlib import Path
import json,time,hashlib,zipfile,traceback,multiprocessing as mp
import numpy as np
from scipy import sparse
from material_force_remap import remap_material_forces
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata
from increment_remote_configuration import RemoteConstraintConfiguration

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
TRAIN=R/'joint_local_training_20261102_01';OUT=R/'joint_local_nonlinear_audit_20261102_01'
PAIRS=[(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2),(11,10,11,4,3)]
WORK=None
EXTRA_SOURCES=[]
ACCEPTED_STORE=None
TARGET_ANGLE_DEG=None
ALLOW_LEGACY_ZERO=False
INITIAL_SEED_FACTORY=None
ACCEPTED_STEPS=0
BULK_BATCH_SIZE=64


def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def state(stage,**more):write_json_atomic(OUT/'status.json',dict(stage=stage,pid=os.getpid(),accepted_steps=ACCEPTED_STEPS,**more))


def worker_init(data):
    global WORK
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS']:os.environ[key]='1'
    import build_current_material_projection_20261030 as stars
    stars.init(data);WORK=data


def point_value(row):
    import build_current_material_projection_20261030 as stars
    from recorded_material_complex import values as material_values
    from recorded_weak_traction import RecordedWeakTraction
    from weak_traction_complex import values as weak_values
    try:
        op,xs,xt,sn,tn,proxy,fixture=stars.local_problem(row)
        slip,mass,frames=material_values(op,xs[None],xt[None],return_frames=True);lam=WORK['multipliers'][row]
        traction=RecordedWeakTraction(xs,fixture['source_faces'],xt,fixture['target_faces'],fixture['pairs'],order=6,output_nodes=[fixture['query_local']])
        f,m=weak_values(traction,xs[None],xt[None],lam[None,None])
        if not np.isfinite(slip).all() or not np.isfinite(f).all() or not np.isfinite(mass).all() or mass[0,0]<=0:raise ValueError('Invalid raw current supported response')
        if abs(m[0,0]-mass[0,0])>1e-9*proxy:raise ValueError('Weak force/material current mass mismatch')
        result=dict(row=row,node_id=int(WORK['ids'][WORK['nodes'][row]]),slip=slip[0,0],area=float(mass[0,0]),force=f[0],
            old_tangent_frame=frames['old'][0],current_tangent_frame=frames['current'][0,0])
        for b,nodes,cut in [(WORK['source_body'],sn,slice(0,len(sn))),(WORK['target_body'],tn,slice(len(sn),None))]:
            dofs=(3*np.array([WORK['bi'][b][int(v)] for v in nodes])[:,None]+np.arange(3)).ravel();result['dofs%d'%b]=dofs;result['force%d'%b]=f[0,cut].ravel()
        return result
    except Exception:return dict(row=row,error=traceback.format_exc())


def main():
    global ACCEPTED_STEPS
    if not isinstance(BULK_BATCH_SIZE,int) or BULK_BATCH_SIZE<1:raise ValueError('Explicit positive bulk partition size required')
    OUT.mkdir(exist_ok=False);start=time.time();report=json.loads((TRAIN/'summary.json').read_text())
    if report['local_updates']<1:raise ValueError('No actual local NN update to audit')
    proposal=Path(report['proposal_path']);data=dict(np.load(proposal));sha=digest(proposal)
    training_contract=json.loads((TRAIN/'contract.json').read_text());angle_deg=training_contract['angle_deg'] if TARGET_ANGLE_DEG is None else TARGET_ANGLE_DEG
    context=None
    if ACCEPTED_STORE is not None:
        from increment_audit_context import IncrementAuditContext
        context=IncrementAuditContext(ACCEPTED_STORE,angle_deg,training_contract,allow_legacy_zero=ALLOW_LEGACY_ZERO)
        ACCEPTED_STEPS=context.accepted_steps
        if INITIAL_SEED_FACTORY is not None:
            for seed in INITIAL_SEED_FACTORY(ACCEPTED_STORE,data['contact_keys']):context.register_initial_seed(seed)
    elif angle_deg!=.03 or (isinstance(training_contract.get('history'),dict) and training_contract['history'].get('old_angle_deg',0.)!=0.):
        raise ValueError('Noninitial audit requires the actual accepted parent and material history')
    sources=[Path(__file__).name,'material_force_remap.py','finite_enhanced_batch.py','finite_bulk.py','recorded_weak_traction.py','weak_traction_complex.py',
        'recorded_material_projection.py','recorded_material_complex.py','audit_current_projected_geometry.py','build_current_material_projection_20261030.py',
        'finite_remote_constraints.py','finite_remote_increment.py','remote_reaction_hessian.py','native_contact_low_stress_bounds.py','increment_contact_replay.py','increment_audit_context.py','accepted_increment_context.py','increment_configuration.py','increment_remote_configuration.py']+EXTRA_SOURCES
    contract=dict(proposal_path=str(proposal),candidate_sha256=sha,training_contract_sha256=digest(TRAIN/'contract.json'),
        source_sha256={f:digest(P/f) for f in sources},accepted_steps=ACCEPTED_STEPS,FEM_field_labels=False,
        history=context.provenance if context is not None else 'explicit zero accepted initial F=I,strain=0,elastic slip=0',angle_deg=angle_deg,bulk_batch_size=BULK_BATCH_SIZE)
    if context is not None:contract['accepted_input_sha256']={p:digest(p) for p in context.provenance['input_paths']}
    increment_meta=increment_metadata(context);contract.update(increment_meta)
    write_json_atomic(OUT/'contract.json',contract)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sources:z.write(P/f,f)
    np.savez_compressed(OUT/'candidate.npz',**data)
    nodes=np.load(P/'model_inputs/nodes.npz');ids=nodes['node_ids'];Xreference=nodes['coordinates_mm'];X0=Xreference.copy();X=Xreference.copy();meshes={}
    for b in range(1,5):
        meshes[b]=dict(np.load(R/('body_%d/mesh.npz'%b)));ix=np.searchsorted(ids,meshes[b]['node_ids']);np.testing.assert_array_equal(ids[ix],meshes[b]['node_ids']);X[ix]+=data['body%d_u'%b]
        if context is not None:X0[ix]+=context.old_body_displacement(b)
    # Fresh overlap, no reuse of the frozen optimizer's geometry/weights.
    import audit_current_projected_geometry as geometry
    gfolder=OUT/'current_geometry_audit';gfolder.mkdir();geometry_reports=[];geometries={}
    for cid,sblock,tblock,sb,tb in PAIRS:
        sf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%sblock))[:,5:9]);tf=np.searchsorted(ids,np.load(P/('model_inputs/element_block_%02d.npy'%tblock))[:,5:9])
        sn,si=np.unique(sf,return_inverse=True);tn,ti=np.unique(tf,return_inverse=True);pinball=float(np.load(P/('contact_sampling_20261029_v2/train/pair_%d_0.npz'%cid))['pinball'])
        def progress(done,total,failures):state('fresh_contact_research',pair=cid,done=done,total=total,integration_failures=failures,elapsed=time.time()-start)
        num,mass,meta=geometry.evaluate_pair(X[sn],si.reshape(sf.shape),X[tn],ti.reshape(tf.shape),pinball,progress)
        supported=mass>0;gap=np.full(len(sn),np.nan);gap[supported]=num[supported]/mass[supported]
        current_keys=np.column_stack([np.full(supported.sum(),cid),ids[sn[supported]]])
        # Remap one pair at a time, so event reports do not count other pairs lost.
        old=data['contact_keys'][:,0]==cid;full=data['original_contact_keys'][:,0]==cid
        force,event=remap_material_forces(data['contact_keys'][old],data['multipliers_N'][old],current_keys,data['original_contact_keys'][full])
        file=gfolder/('pair%d_raw.npz'%cid);np.savez_compressed(file,source_node_ids=ids[sn],projected_area_mm2=mass,gap_current_mm=gap,
            numerator=num,overlap_pieces=meta['overlap_pieces'],face_coverage=meta['face_coverage'],current_keys=current_keys,multipliers_N=force)
        maxpen=float(np.maximum(-gap[supported],0).max()) if supported.any() else None
        row=dict(pair=cid,supported=int(supported.sum()),inventory=len(sn),integration_failures=meta['failures'],max_penetration_mm=maxpen,
            geometry_gate_passed=not meta['failures'] and maxpen is not None and maxpen<=1e-4,**event)
        geometry_reports.append(row);geometries[cid]=dict(sf=sf,tf=tf,inventory=sn,nodes=sn[supported],mass=mass[supported],gap=gap[supported],pieces=meta['overlap_pieces'],multipliers=force)
    write_json_atomic(gfolder/'summary.json',dict(pairs=geometry_reports,candidate_sha256=sha,**increment_meta,support_events_resolved=False))
    # Full material re-integration; no stress/force target is read.
    from finite_enhanced_batch import evaluate_batch
    internal={};bulk_reports=[];mean_stress={}
    for b,mesh in meshes.items():
        conn=mesh['connectivity'];u=data['body%d_u'%b];force=np.zeros_like(mesh['X']);stress=np.zeros((len(conn),3,3));deg=np.any(np.diff(np.sort(conn,axis=1),axis=1)==0,axis=1)
        folder=OUT/('body_%d'%b);folder.mkdir();maxres=0.;hashes={}
        for first in range(0,len(conn),BULK_BATCH_SIZE):
            last=min(first+BULK_BATCH_SIZE,len(conn))
            q=context.evaluate_bulk_chunk(b,mesh['X'],conn,u,first,last) if context is not None else evaluate_batch(mesh['X'][conn[first:last]],u[conn[first:last]],enhanced=~deg[first:last])
            np.add.at(force,conn[first:last].ravel(),q['force'].reshape(-1,3));stress[first:last]=q['stress'].mean(1)
            maxres=max(maxres,float(q['enhanced_residual_norm'].max()));file=folder/('chunk_%06d_%06d.npz'%(first,last))
            np.savez_compressed(file,element_force_N=q['force'],tangent=q['tangent'],stress_Cauchy_MPa=q['stress'],candidate_F=q['candidate_history']['F'],
                candidate_strain=q['candidate_history']['strain'],enhanced=~deg[first:last],max_enhanced_residual_N=float(q['enhanced_residual_norm'].max()))
            hashes[file.name]=digest(file)
            if last%512==0 or last==len(conn):
                state('nonlinear_bulk_reintegration',body=b,done=last,total=len(conn),elapsed=time.time()-start);write_json_atomic(folder/'chunk_hashes.json',hashes)
        internal[b]=force.ravel();mean_stress[b]=stress;np.savez_compressed(folder/'internal_force.npz',internal_force_N=force)
        bulk_reports.append(dict(body=b,elements=len(conn),max_enhanced_residual_N=maxres))
    controls=json.loads((P/'own_full_pair_controls_20261031_01/predictions_before_native_table_read.json').read_text());pair_controls={}
    from native_contact_low_stress_bounds import aggregate_source_stiffness_hypothesis
    for prediction in controls['predictions']:
        cid=prediction['pair'];sbody=prediction['source_body'];under=np.load(P/('own_full_pair_controls_20261031_01/pair%d_input_geometry.npz'%cid))['underlying_cell_indices']
        value=aggregate_source_stiffness_hypothesis(source_stresses=mean_stress[sbody][under],E=200000.,fkn=1.,ftol=.1,pair_depth=prediction['depth'],contact_length=prediction['length'],mu=.15,fkt=0.)
        pair_controls[cid]=dict(kn=value['normal_stiffness_hypothesis'],kt_lower=value['tangential_lower_bound'],slto=prediction['own_SLTO'])
    write_json_atomic(OUT/'current_controls.json',pair_controls)
    forces={b:np.zeros(mesh['X'].size) for b,mesh in meshes.items()};contact_reports=[]
    for cid,sblock,tblock,sb,tb in PAIRS:
        g=geometries[cid];pieces={i:[] for i in range(len(g['sf']))}
        for i,j,area in g['pieces']:
            if area>0:pieces[int(i)].append(int(j))
        adj={int(v):[] for v in g['inventory']}
        for i,f in enumerate(g['sf']):
            for v in f:adj[int(v)].append(i)
        bi={b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in [sb,tb]}
        work=dict(X=X,X0=X0,ids=ids,sf=g['sf'],tf=g['tf'],nodes=g['nodes'],pieces=pieces,adj=adj,bi=bi,source_body=sb,target_body=tb,
            reference_mass=g['mass'],multipliers=g['multipliers'])
        folder=OUT/('pair%d'%cid);folder.mkdir();slip=np.full((len(g['nodes']),2),np.nan);mass=np.full(len(g['nodes']),np.nan);errors=[];raw_hashes={}
        old_frames=np.full((len(g['nodes']),2,3),np.nan);current_frames=np.full_like(old_frames,np.nan)
        with mp.get_context('spawn').Pool(16,initializer=worker_init,initargs=(work,)) as pool:
            for done,result in enumerate(pool.imap_unordered(point_value,range(len(g['nodes'])),chunksize=1),1):
                row=result['row']
                if 'error' in result:errors.append(result)
                else:
                    file=folder/('row_%05d.npz'%row);np.savez_compressed(file,**result);raw_hashes[file.name]=digest(file);slip[row]=result['slip'];mass[row]=result['area']
                    old_frames[row]=result['old_tangent_frame'];current_frames[row]=result['current_tangent_frame']
                    for b in [sb,tb]:np.add.at(forces[b],result['dofs%d'%b],result['force%d'%b])
                if done%64==0 or done==len(g['nodes']):state('nonlinear_contact_force_material_replay',pair=cid,done=done,total=len(g['nodes']),failures=len(errors),elapsed=time.time()-start)
        write_json_atomic(folder/'row_hashes.json',raw_hashes);write_json_atomic(folder/'errors.json',errors)
        if errors:
            contact_reports.append(dict(pair=cid,failures=len(errors),physics_evaluation_complete=False));continue
        if not np.allclose(mass,g['mass'],rtol=1e-7,atol=1e-16):raise ValueError('Material/independent geometry current mass mismatch')
        q=g['multipliers']/mass[:,None];control=pair_controls[cid];keys=np.column_stack([np.full(len(mass),cid),ids[g['nodes']]])
        prior=dict(prior_elastic_local_mm=np.zeros_like(slip),normal_multiplier_history_MPa=np.zeros(len(mass)),events=[],events_resolved=False)
        if context is not None:prior=context.contact_prior(keys,old_frames,current_frames,q[:,0]>0,allow_trial_support_history=True)
        from increment_contact_replay import replay_contact
        replay=replay_contact(q,g['gap'],slip,prior['prior_elastic_local_mm'],mu=.15,kn=control['kn'],kt_floor=control['kt_lower'],slto=control['slto'],
            normal_multiplier_history=prior['normal_multiplier_history_MPa'])
        law=replay['law_MPa'];normal=replay['normal_ideal_residual_MPa'];history_normal=replay['normal_residual_MPa'];friction=replay['friction_residual_MPa'];w=mass/mass.sum()
        zero_aug=q[:,0]-np.maximum(-control['kn']*g['gap'],0)
        write_json_atomic(folder/'history_events.json',dict(events=prior['events'],events_resolved=False,parent_id=context.parent_id if context else None))
        contact_raw=dict(replay);contact_raw.update(node_ids=ids[g['nodes']],mass=mass,slip=slip,coefficient_MPa=q,normal_residual_MPa=normal,
            normal_history_residual_MPa=history_normal,normal_zero_augmentation_residual_MPa=zero_aug,friction_residual_MPa=friction,
            old_tangent_frame=old_frames,current_tangent_frame=current_frames,prior_elastic_local_mm=prior['prior_elastic_local_mm'],
            normal_multiplier_history_MPa=prior['normal_multiplier_history_MPa'],
            candidate_elastic_global_mm=np.einsum('nki,nk->ni',current_frames,replay['candidate_elastic_local_mm']))
        np.savez_compressed(folder/'contact_raw.npz',**contact_raw)
        contact_reports.append(dict(pair=cid,failures=0,physics_evaluation_complete=True,normal_residual_RMS_MPa=float(np.sqrt(w@(normal**2))),
            normal_zero_augmentation_RMS_MPa=float(np.sqrt(w@(zero_aug**2))),friction_residual_RMS_MPa=float(np.sqrt(w@np.sum(friction**2,1))),max_cone_excess_MPa=float(np.maximum(np.linalg.norm(q[:,1:],axis=1)-.15*q[:,0],0).max()),
            normal_history_RMS_MPa=float(np.sqrt(w@(history_normal**2))),unresolved_history_events=len(prior['events']),
            positive_work_area_mean_MPa_mm=float(w@np.maximum(replay['traction_increment_work_MPa_mm'],0)),positive_work_is_dissipation=False,
            physical_dissipation_area_mean_MPa_mm=float(w@replay['physical_dissipation_MPa_mm']),
            minimum_physical_dissipation_MPa_mm=float(replay['physical_dissipation_MPa_mm'].min()),
            return_map_dissipation_area_mean_MPa_mm=float(w@replay['return_map_dissipation_MPa_mm']),current_controls=control))
    from finite_remote_constraints import remote_jacobian,finite_remote_residual
    boundary=np.load(P/'model_inputs/boundary_inputs.npz');bodies=[];raw={};remote_error=None
    for b,mesh in meshes.items():
        u=data['body%d_u'%b];residual=internal[b]+sparse.load_npz(R/('body_%d/Ks.npz'%b))@u.ravel()-forces[b]
        C=sparse.csr_matrix((0,u.size))
        if b==3:
            ix=np.searchsorted(mesh['node_ids'],boundary['remote_node_ids']);x0=boundary['remote_points'];xr=x0+u[ix]
            remote=RemoteConstraintConfiguration(context,boundary,mesh)
            jac=remote.jacobian(xr);dof=(3*ix[:,None]+np.arange(3)).ravel();C=sparse.coo_matrix((jac.ravel(),(np.repeat(np.arange(5),len(dof)),np.tile(dof,5))),shape=(5,u.size)).tocsr()
            remote_error=remote.residual(xr).tolist()
            np.savez_compressed(OUT/'remote_state.npz',**remote.candidate_state(xr))
        # Only the original physical remote rows may remove reactions here.
        # No retained gauge/anchor projection is allowed in this independent audit.
        rho=-np.linalg.solve((C@C.T).toarray(),np.asarray(C@residual)) if C.shape[0] else np.empty(0)
        equation=residual+C.T@rho;equation[mesh['fixed_dofs']]=0.
        relative=float(np.linalg.norm(equation)/max(np.linalg.norm(forces[b]),1e-20))
        bodies.append(dict(body=b,nonlinear_equilibrium_relative=relative,equilibrium_gate_passed=relative<=.01))
        raw['body%d_contact_force_N'%b]=forces[b];raw['body%d_equation_N'%b]=equation
    np.savez_compressed(OUT/'raw_physical_audit.npz',**raw)
    if digest(proposal)!=sha or any(digest(P/f)!=h for f,h in contract['source_sha256'].items()):raise ValueError('Audit source/proposal changed during execution')
    if context is not None:
        context.verify_parent_unchanged()
        if any(digest(p)!=h for p,h in contract['accepted_input_sha256'].items()):raise ValueError('Immutable accepted history changed during execution')
    summary=dict(stage='complete_nonlinear_audit_unaccepted',bodies=bodies,contacts=contact_reports,geometry=geometry_reports,remote_constraint_error=remote_error,
        bulk=bulk_reports,elapsed=time.time()-start,candidate_sha256=sha,FEM_field_labels=False,physical_accepted=False,load_advancement_enabled=False,
        history_parent_id=context.parent_id if context else None,target_angle_deg=angle_deg,
        full15deg_ready=False,history_events_resolved=False,native_PRES_verified=False)
    summary.update(increment_meta)
    write_json_atomic(OUT/'summary.json',summary);write_json_atomic(OUT/'status.json',summary)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0));state('failed');raise
