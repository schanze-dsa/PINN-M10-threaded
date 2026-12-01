"""Locate pair-7 friction events, then preflight bounded same-load M10 directions."""
import argparse
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from audit_update66_pair7_transition_20261116 import evaluate_rows
from increment_configuration import configuration_coordinates
from projected_contact_complex import values as gap_values
from projected_contact_jacobian import RecordedProjection
from recorded_material_complex import values as material_values
from replay_update66_area_endpoint_20261112 import metrics_from_complete_trial
from run_update66_block_newton_20261113 import (PROJECT, ROOT, RUN, RADIUS, CurrentTrial,
    body_dofs, digest, enforce_remote_pose, inputs, local_source_closure, metrics, read_activity,
    read_chart, read_npz, remote_chart, rigid_wrench, trial_rule, write_independent, write_json_atomic)
from run_update66_zero_area_20261112 import geometry, star_work
from solve_update66_pair7_event_20261116 import Model, first_transition, friction
from update66_block_newton import require_trust_step
from update66_mixed_contact import pressure_traction
from update66_newton_rules import contact_branch_delta
from update66_pressure_relinearization import local_data, prepare_rows


def saved(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def trial_pose(engine,current,a,offsets,remote,remote_ids,q):
    theta=float(q[0]*a['theta_ref'])
    d=a['B'][:,1:]@q[1:]
    candidate=dict(current)
    subtract=[]
    for b,s in offsets.items():
        x=engine.meshes[b]['X']+current[f'body{b}_u']
        spin=np.zeros_like(x)
        if b in (1,2):
            arm=x-x.mean(0)
            spin=Rotation.from_rotvec([0.,0.,theta]).apply(arm)-arm
        candidate[f'body{b}_u']=current[f'body{b}_u']+d[s].reshape(-1,3)+spin
        subtract.append(spin.ravel())
    enforce_remote_pose(engine,candidate,remote,remote_ids)
    actual=np.concatenate([(candidate[f'body{b}_u']-current[f'body{b}_u']).ravel() for b in offsets])
    rest=actual-np.concatenate(subtract)
    require_trust_step(np.zeros_like(rest),rest,RADIUS)
    for b,s in offsets.items():
        np.testing.assert_allclose(actual[s][engine.meshes[b]['fixed_dofs']],0.,rtol=0.,atol=1e-13)
    return candidate,float(np.max(abs(rest)))


def event_anchor(engine,work,field,pose,q,theta_ref):
    p=field['q'][:,0]
    e=field['old']+field['slip']
    dp=field['dp']@q
    de=np.einsum('idk,d->ik',field['ds'],q)
    controls=tuple(float(field[k]) for k in ('mu','kt_floor','slto'))
    hint,rows=first_transition(p,dp,e,de,controls)
    if hint is None:
        return np.zeros_like(q),dict(stage='no_event_in_affine_path')
    prepare_rows(work,{})
    i=rows[0]
    material,_,xs,xt,sn,tn,_=local_data(i)
    proj=RecordedProjection(xs,material.faces,xt,material.targets,material.pairs,order=6,output_nodes=material.nodes)
    mu,kt,slto=controls

    def state(alpha):
        cand,_=pose(alpha*q)
        _,x=configuration_coordinates(engine.ids,engine.reference,engine.meshes,cand,engine.context)
        g,_=gap_values(proj,x[sn][None],x[tn][None])
        s,_,frames=material_values(material,x[sn][None],x[tn][None],return_frames=True)
        law_p=float(field['augmentation'][i]-field['kn']*g[0,0])
        if law_p<=0.:
            raise ValueError('Pair7 event path left the verified normal contact branch')
        old=engine.context.contact_prior(field['keys'][i:i+1],frames['old'],frames['current'][0],
                                         np.ones(1,bool),allow_trial_support_history=True)
        elast=s[0,0]+old['prior_elastic_local_mm'][0]
        return law_p,elast,float(max(kt,mu*law_p/slto)*np.linalg.norm(elast)-mu*law_p)

    lo=0.
    hi=min(1.,hint+.02)
    left=state(lo)[2]
    while (state(hi)[2]>0.)==(left>0.) and hi<1.:
        hi=min(1.,hi+.05)
    if (state(hi)[2]>0.)==(left>0.):
        raise ValueError('The fresh local event path did not verify the affine crossing')
    alpha=brentq(lambda s:state(s)[2],lo,hi,xtol=2e-10)
    delta=min(5e-5,.2*min(alpha,1.-alpha))
    if delta<=0.:
        raise ValueError('The friction root lacks a two-sided event witness')
    at=[]
    for frac in (alpha-delta,alpha+delta):
        press,elastic,margin=state(frac)
        _,dt,slide,_=friction(np.array([press]),elastic[None],field['dp'][i:i+1],
            field['ds'][i:i+1].transpose(0,2,1),controls)
        at.append(dict(alpha=frac,pressure_MPa=press,trial_cone_margin_MPa=margin,
                      sliding=bool(slide[0]),d_tau_MPa_per_coordinate=dt[0].tolist()))
    if at[0]['sliding']==at[1]['sliding']:
        raise ValueError('The original return had no two-sided branch change')
    return (alpha+delta)*q,dict(stage='verified_local_event',fraction=alpha,affine_fraction=hint,
        switching_node=int(field['keys'][i,1]),physical_common_angle_rad=float(alpha*q[0]*theta_ref),
        local_projection_topology='recorded from the current center and checked at the trial by re-search',
        sides=at)


def exact_pair7(engine,candidate,base,expected,offsets,dofs,total,status):
    _,x=configuration_coordinates(engine.ids,engine.reference,engine.meshes,candidate,engine.context)
    pair=next(v for v in engine.pairs if v[0]==7)
    g=geometry(engine,pair,x)
    mask=g['mass']>0.
    query=g['nodes'][mask]
    keys=np.c_[np.full(len(query),7),engine.ids[query]]
    np.testing.assert_array_equal(keys,expected['keys'])
    gap=g['numerator'][mask]/g['mass'][mask]
    prior_normal=engine.context.normal_history(keys)
    controls={key:float(expected[key]) for key in ('kn','mu','kt_floor','slto')}
    pressure=np.maximum(prior_normal-controls['kn']*gap,0.)
    active=pressure>0.
    if not np.array_equal(active,expected['law_active']):
        raise ValueError('Pair7 exact preflight changed the verified normal active set')
    ids=np.searchsorted(engine.ids,engine.meshes[1]['node_ids'])
    body1=np.zeros(len(engine.ids),bool)
    body1[ids]=True
    xc=x[ids].mean(0)
    work=star_work(engine,pair,x,g,query)
    rows=evaluate_rows(engine,work,dict(keys=keys,q=np.zeros((len(keys),3))),None,x-xc,body1,status)
    slip=np.array([r[2] for r in rows])
    old_frame=np.array([r[4] for r in rows])
    frame=np.array([r[5] for r in rows])
    prev=engine.context.contact_prior(keys,old_frame,frame,active,allow_trial_support_history=True)
    np.testing.assert_array_equal(prev['normal_multiplier_history_MPa'],expected['augmentation'])
    np.testing.assert_allclose(prev['prior_elastic_local_mm'],expected['old'],rtol=1e-10,atol=2e-14)
    q,law=pressure_traction(pressure,gap,slip,prev['prior_elastic_local_mm'],prior_normal,controls)
    f=np.zeros(total)
    moment=[]
    for coeff,r in zip(q,rows):
        nodes,columns=r[:2]
        f_nodes=np.einsum('k,kij->ij',coeff,columns)
        np.add.at(f,dofs[nodes].ravel(),f_nodes.ravel())
        on=body1[nodes]
        moment.append(np.cross(x[nodes[on]]-xc,f_nodes[on]).sum(0))
    wrench=rigid_wrench(x[ids],f[offsets[1]])
    np.testing.assert_allclose(np.sum(moment,axis=0),wrench[3:],rtol=1e-10,atol=2e-12)
    return dict(force_N=f, q=q, gap=gap, slip=slip,old_frame=old_frame,current_frame=frame,
                moments_N_mm=np.asarray(moment),wrench=wrench,plastic=law['plastic_increment_mm'],keys=keys)


def run(source,audit,out):
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def status(stage,**fields):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-start,accepted_steps=0,**fields))

    base=source/'attempt_02'
    chart=base/'trial'
    op=base/'current_operator'
    initial=base/'last_current_candidate.npz'
    ctx,*_=inputs()
    seed=read_npz(RUN/'last_current_candidate.npz')
    engine=CurrentTrial(PROJECT,ROOT,ctx,seed)
    dofs,offsets,_,total=body_dofs(engine)
    remote,ids,_=remote_chart(engine)
    current,items=read_chart(engine,chart,seed)
    baseline=saved(base/'independent_full_node_audit/summary.json')
    sha=digest(initial)
    if (any(v['candidate_sha256']!=sha for v in
             (saved(audit/'audit_summary.json'),baseline,saved(op/'assembly_summary.json')))
            or baseline['history_parent_id']!=ctx.parent_id or ctx.target_angle_deg!=.03):
        raise ValueError('Inconsistent pair7 replay starting configuration')
    archive_state=read_npz(initial)
    np.testing.assert_array_equal(seed['parameters'],archive_state['parameters'])
    for b in offsets:
        np.testing.assert_array_equal(current[f'body{b}_u'],archive_state[f'body{b}_u'])
    a=read_npz(op/'block_actions.npz')
    d=read_npz(audit/'pair7_02.npz')
    M=sparse.load_npz(audit/'pair7_current_map.npz')
    D=sparse.load_npz(op/'pair7_tangent.npz')
    previous=saved(source/'trials.json')['records'][-1]
    radius=float(previous['next_angle_limit_rad'])
    paths=[initial,base/'independent_full_node_audit/summary.json',op/'block_actions.npz',op/'pair7_tangent.npz',
           audit/'pair7_02.npz',audit/'pair7_current_map.npz',source/'trials.json',
           ROOT/'joint_increment_state_store_20261102_v2/HEAD.json']+[Path(f) for f in ctx.provenance['input_paths']]
    hashes={str(f):digest(f) for f in paths}
    sources={n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n in sources:
            z.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(candidate_sha256=sha,parent_id=ctx.parent_id,target_angle_deg=.03,
        angular_radius_rad=radius,nonspin_radius_mm=RADIUS,maximum_real_trials=2,source_sha256=sources,
        input_sha256=hashes,accepted_steps=0))
    r,J,B,F,force,w,W=(a[k] for k in ('residual','J','B','F','force','w','W'))
    s1=offsets[1]
    xyz=engine.meshes[1]['X']+current['body1_u']
    base_w=rigid_wrench(xyz,d['force_N'][s1])
    old7_j=np.vstack([np.tile(np.eye(3),(1,len(xyz)))@(D@B)[s1],d['moment_J'].sum(0).T])
    load7_j=D@B
    scale=np.concatenate([np.full(s.stop-s.start,v) for s,v in zip(offsets.values(),a['objective_scales'])])
    merit0=float(np.linalg.norm(r/scale)**2)
    before=metrics_from_complete_trial(chart,engine)
    old5=[np.linalg.norm(r[a[f'pair5_body{b}']]) for b in (1,2)]
    keys,active=read_activity(chart)
    supported={cid:field['keys'][:,1] for cid,_,field in items}
    work=next(v[1] for v in items if v[0]==7)
    pose=lambda q:trial_pose(engine,current,a,offsets,remote,ids,q)
    original_q=read_npz(source/'attempt_04/direction.npz')['coordinates']
    records=[]
    best=base
    reason='no_joint_verified_direction'
    for attempt in range(1,3):
        folder=out/f'attempt_{attempt:02d}'
        folder.mkdir()
        status('locating_pair7_event',attempt=attempt,radius_rad=radius)
        q_bound=original_q*min(1.,radius/abs(float(original_q[0]*a['theta_ref'])))
        start_q,event=event_anchor(engine,work,d,pose,q_bound,a['theta_ref'])
        write_json_atomic(folder/'pair7_event.json',event)
        model=Model(a,d,M,xyz,radius,extra_margin=.05*(attempt-1))
        q,pre=model.solve(start_q)
        write_json_atomic(folder/'reduced_model.json',pre)
        if not pre['feasible']:
            reason='reduced_branch_model_no_credible_direction'
            break
        candidate,nonspin=pose(q)
        status('pair7_only_nonlinear_preflight',attempt=attempt,radius_rad=radius)
        recheck=exact_pair7(engine,candidate,current,d,offsets,dofs,total,
            lambda n,t:status('pair7_only_nonlinear_preflight',attempt=attempt,done=n,total=t))
        correction=recheck['force_N']-d['force_N']-load7_j@q
        predicted=r+J@q-correction
        predicted_load=force+F@q+correction
        pred_body={b:float(np.linalg.norm(predicted[s])/np.linalg.norm(predicted_load[s])) for b,s in offsets.items()}
        linear_w=(w.ravel()+W@q).reshape(2,6)*a['wrench_scale']
        predicted_w=linear_w.copy()
        predicted_w[0]-=recheck['wrench']-base_w-old7_j@q
        affine= model.evaluate(q*model.scale)
        modeled_w=(w.ravel()+W@q+model.Wc@affine['correction']).reshape(2,6)*a['wrench_scale']
        discrepancy=float(np.linalg.norm(modeled_w[0,3:]-predicted_w[0,3:]))
        available=float(np.linalg.norm((w*a['wrench_scale'])[0,3:])-np.linalg.norm(predicted_w[0,3:]))
        pred=float(np.linalg.norm(predicted/scale)**2)
        ok,why=trial_rule(merit0,pred,w,predicted_w/a['wrench_scale'])
        if discrepancy>=.5*max(available,0.):
            why.append('pair7_reintegrated_moment_outside_half_descent_margin')
        if max(pred_body.values())>=max(before['body_relative'].values()):
            why.append('predicted_max_body_did_not_decrease')
        if any(np.linalg.norm(predicted[a[f'pair5_body{b}']])>=old5[b-1] for b in (1,2)):
            why.append('predicted_pair5_axial_did_not_decrease')
        old_slide=np.linalg.norm(d['plastic_increment_mm'],axis=1)>1e-14
        new_slide=np.linalg.norm(recheck['plastic'],axis=1)>1e-14
        write_json_atomic(folder/'preflight.json',dict(feasible=bool(ok and not why),reason=why,
            body2_1pct_model_objective=pre['body2_threshold'],body_relative=pred_body,
            angular_step_rad=float(q[0]*a['theta_ref']),nonspin_max_mm=nonspin,
            pair7_Mz_before_N_mm=float(base_w[5]),pair7_linear_Mz_N_mm=float(base_w[5]+old7_j[5]@q),
            pair7_exact_Mz_N_mm=float(recheck['wrench'][5]),body_wrench_linear=linear_w.tolist(),
            body_wrench_branch_model=modeled_w.tolist(),body_wrench_exact_pair7=predicted_w.tolist(),
            body1_moment_model_error_N_mm=discrepancy,body1_moment_descent_N_mm=available,
            newly_sticking=int(np.sum(old_slide&~new_slide)),newly_slipping=int(np.sum(~old_slide&new_slide))))
        np.savez_compressed(folder/'pair7_preflight.npz',**recheck,coordinates=q,corrected_r=predicted)
        if not ok or why:
            radius/=2.
            reason='pair7_preflight_inconsistent_or_jointly_infeasible'
            continue
        loc=folder/'trial'
        status('real_full_body_trial',attempt=attempt,folder=str(loc))
        value=engine.evaluate(candidate,np.zeros(len(keys)),loc,pressure_coordinates=True,input_keys=keys,
                              verified_support=supported,normal_from_gap=True,fast_bulk_residual=True)
        why=[]
        if value.get('requires_support_relinearization'):
            why=['geometric_support_event']
            record=dict(activity=value['event'],body_relative=None)
        else:
            value=metrics(loc,value)
            raw=read_npz(loc/'body_residuals.npz')
            rr=np.concatenate([raw[f'body{b}_equation_N'] for b in offsets])
            merit=float(np.linalg.norm(rr/scale)**2)
            ww=np.stack([rigid_wrench(engine.meshes[b]['X']+candidate[f'body{b}_u'],rr[offsets[b]]) for b in (1,2)])
            _,why=trial_rule(merit0,merit,w,ww/a['wrench_scale'])
            rho=(merit0-merit)/(merit0-pred) if pred<merit0 else None
            if rho is None or not np.isfinite(rho) or rho<.1:
                why.append('insufficient_prediction_agreement')
            if max(abs(np.asarray(value['remote_constraint_error'])))>1e-10:
                why.append('remote_pose')
            if max(value['body_relative'].values())>=max(before['body_relative'].values()):
                why.append('maximum_body_equilibrium_did_not_decrease')
            for b,relative in value['body_relative'].items():
                if before['body_relative'][b]<=.01 and relative>.01:
                    why.append(f'body{b}_crossed_its_existing_equilibrium_gate')
            for b in (1,2):
                if np.linalg.norm(rr[a[f'pair5_body{b}']])>=old5[b-1]:
                    why.append(f'pair5_body{b}_axial_nodes_did_not_decrease')
            if np.linalg.norm(rr[a['pair9_body2']])>=np.linalg.norm(r[a['pair9_body2']]):
                why.append('pair9_body2_axial_nodes_did_not_decrease')
            if any(not (k['cone']['passed'] and k['dissipation']['passed'] and
                        max(k['normal_rms_fixed_scale'],k['friction_rms_fixed_scale'])<=.02 and
                        k['native_penetration_ratio']<=1.) for k in value['contacts'].values()):
                why.append('contact_numerics')
            raw7=read_npz(loc/'pair7_field.npz')
            drift={v:float(raw7[v]-d[v]) for v in ('kn','kt_floor','slto')}
            slide=np.linalg.norm(raw7['plastic_increment_mm'],axis=1)>1e-14
            record=dict(body_relative=value['body_relative'],wrenches_actual=ww.tolist(),prediction_ratio=rho,
                activity=contact_branch_delta(keys,active,*read_activity(loc)),pair7_control_changes=drift,
                pair7_newly_sticking=int(np.sum(old_slide&~slide)),pair7_newly_slipping=int(np.sum(~old_slide&slide)),
                pair11_normal=value['contacts'][11]['normal_rms_fixed_scale'],
                pair7_friction=value['contacts'][7]['friction_rms_fixed_scale'],
                negative_dissipation_points=sum(k['dissipation']['failed_points'] for k in value['contacts'].values()),
                pair9_actual_N=float(np.linalg.norm(rr[a['pair9_body2']])))
        keep=not why
        record.update(attempt=attempt,folder=str(loc),retained=keep,reason=why,physical_accepted=False,
            angle_rad=float(q[0]*a['theta_ref']),radius_rad=radius,predicted_relative=pred_body)
        records.append(record)
        write_json_atomic(folder/'decision.json',record)
        write_json_atomic(out/'trials.json',dict(records=records))
        if keep:
            report=write_independent(engine,seed,loc,folder,lambda stage:status(stage,attempt=attempt))
            check=saved(report/'summary.json')
            np.testing.assert_allclose([b['nonlinear_equilibrium_relative'] for b in check['bodies']],
                                       list(record['body_relative'].values()),rtol=1e-10,atol=2e-12)
            np.testing.assert_array_equal(seed['parameters'],read_npz(folder/'last_current_candidate.npz')['parameters'])
            best=folder
            reason='retained_independent_candidate'
            break
        reason='real_trial_rejected'
        radius/=2.
    ctx.verify_parent_unchanged()
    if any(digest(Path(f))!=h for f,h in hashes.items()) or any(digest(PROJECT/n)!=h for n,h in sources.items()):
        raise ValueError('Frozen inputs or source changed')
    independent=saved(best/'independent_full_node_audit/summary.json')
    write_json_atomic(out/'summary.json',dict(reason=reason,trial_count=len(records),retained=sum(t['retained'] for t in records),
        best=str(best),candidate_sha256=independent['candidate_sha256'],parent_id=ctx.parent_id,
        independent_body_relative=[b['nonlinear_equilibrium_relative'] for b in independent['bodies']],
        elapsed_s=time.monotonic()-start,accepted_steps=0,physical_accepted=False,network_updates=0))
    status('complete',reason=reason)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('source','audit','out'):
        parser.add_argument(n,type=Path)
    args=parser.parse_args()
    try:
        with threadpool_limits(limits=4):
            run(args.source.resolve(),args.audit.resolve(),args.out.resolve())
    except Exception:
        if args.out.exists():
            write_json_atomic(args.out/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0))
        raise
