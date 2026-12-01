"""Same-load full four-body Newton, with current law pressure eliminated."""
import argparse
import csv
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse

from assemble_audited_bulk_tangent import assemble_element_chunks
from current_area_pressure import locate_support_event
from increment_configuration import configuration_coordinates
from increment_remote_configuration import RemoteConstraintConfiguration
from replay_update66_area_endpoint_20261112 import metrics, metrics_from_complete_trial
from run_update66_bounded_mixed_direction_20261112 import remove_physical_reactions
from run_update66_mixed_contact_20261112 import (
    AFTER, OUTPUT, PAIRS, PROJECT, ROOT, ConstrainedCorrection, CurrentTrial, PardisoFactor,
    digest, inputs, local_source_closure, read_npz, write_json_atomic,
)
from run_update66_zero_area_20261112 import geometry, measure_left, trial_candidate
from solve_update66_area_endpoint_20261112 import audit_independent_gates, body_dofs, read_chart
from update66_active_contact_tangent import assemble_active_contact
from update66_tangent_checkpoint import file_hash, matrix_info
from update66_newton_rules import admissible_fraction, armijo_decrease, contact_branch_delta


RADIUS = .0002


def remote_chart(engine):
    mesh = engine.meshes[3]
    remote = RemoteConstraintConfiguration(engine.context,engine.boundary,mesh)
    indices = np.searchsorted(mesh['node_ids'],remote.node_ids)
    dofs = (3*indices[:,None]+np.arange(3)).ravel()
    if np.intersect1d(mesh['fixed_dofs'],dofs).size:
        raise ValueError('Physical remote and fixed DOFs overlap')
    return remote,indices,dofs


def enforce_remote_pose(engine, candidate, remote, indices):
    """Solve the original nonlinear prescribed pose in the trial coordinates."""
    u = candidate['body3_u'].copy()
    initial = u[indices].copy()
    for _ in range(8):
        x = engine.boundary['remote_points']+u[indices]
        residual = remote.residual(x)
        if np.max(abs(residual))<=1e-11:
            candidate['body3_u'] = u
            return float(np.max(abs(u[indices]-initial)))
        J = remote.jacobian(x)
        u[indices] -= (J.T@np.linalg.solve(J@J.T,residual)).reshape(-1,3)
    raise ValueError('Original nonlinear remote pose did not solve at the trial')


def current_tangent(engine, candidate, items, trial, out, status, archived=None,
                    checkpoint=None, recovery=None, legacy=None):
    dofs,body,fixed,total = body_dofs(engine)
    raw = read_npz(trial/'body_residuals.npz')
    internal = read_npz(trial/'internal_forces.npz')
    remote,ids,local = remote_chart(engine)
    x = engine.boundary['remote_points']+candidate['body3_u'][ids]
    J = remote.jacobian(x)
    before = internal['body3_internal_force_N']+engine.springs[3]@candidate['body3_u'].ravel()
    before -= raw['body3_contact_force_N']
    rho = -np.linalg.solve(J@J.T,J@before[local])
    np.testing.assert_allclose(before[local]+J.T@rho,raw['body3_equation_N'][local],atol=1e-10,rtol=1e-8)
    C = sparse.coo_matrix((J.ravel(),(np.repeat(np.arange(5),len(local)),
        np.tile(local+body[3].start,5))),shape=(5,total)).tocsr()
    lift,small = remote.hessian(x,rho)
    H = lift.T@small@lift
    H = sparse.coo_matrix((H.ravel(),(np.repeat(local,len(local)),np.tile(local,len(local)))),
                          shape=(engine.meshes[3]['X'].size,)*2).tocsr()
    stiffness = []
    for b,mesh in engine.meshes.items():
        module = f'body{b}_bulk_tangent'
        file = trial/f'body{b}_bulk_tangent.npz'
        restored = recovery.load(module, (mesh['X'].size,)*2, 'csr') if recovery else None
        if restored is not None:
            K, record = restored
            checkpoint.save(module, K, recovered_from=str(recovery.folder))
        elif legacy and b in legacy:
            record = legacy[b]
            path = Path(record['path'])
            if file_hash(path) != record['sha256']:
                raise ValueError(f'Verified legacy body {b} matrix changed')
            K = sparse.load_npz(path)
            if K.shape != (mesh['X'].size,)*2 or matrix_info(K) != record['payload']:
                raise ValueError(f'Verified legacy body {b} matrix disagrees with current mesh')
            checkpoint.save(module, K, recovered_from=str(path), original_sha256=record['sha256'])
        elif checkpoint is None and file.exists():
            K = sparse.load_npz(file)
        else:
            conn,u = mesh['connectivity'],candidate[f'body{b}_u']
            started = time.monotonic()
            timing = {}
            if checkpoint:
                checkpoint.event('structural_tangent_start', module, body=b, done=0, total=len(conn))

            def chunks():
                for first in range(0,len(conn),128):
                    last = min(first+128,len(conn))
                    a = engine.context.evaluate_bulk_chunk(b,mesh['X'],conn,u,first,last)
                    if last%2048==0 or last==len(conn):
                        status('reintegrating_structural_tangent',body=b,done=last,total=len(conn))
                    yield first,last,dict(element_force_N=a['force'],tangent=a['tangent'])

            def conversion(stage, matrix):
                now = time.monotonic()
                timing[stage] = now
                info = matrix_info(matrix) if matrix is not None else {}
                checkpoint.event('structural_tangent_'+stage, module, body=b, done=len(conn),
                                 total=len(conn), **info)

            K,f = assemble_element_chunks(conn,len(u),chunks(),conversion if checkpoint else None)
            np.testing.assert_allclose(f.ravel(),internal[f'body{b}_internal_force_N'],atol=1e-8,rtol=1e-8)
            if checkpoint:
                checkpoint.save(module, K, elements=len(conn), assembly_s=time.monotonic()-started,
                                coo_construction_s=timing['csr_start']-timing['coo_start'],
                                csr_conversion_s=timing['csr_complete']-timing['csr_start'],
                                rebuilt_internal_force_verified=True)
            else:
                sparse.save_npz(out/f'body{b}_bulk_tangent.npz',K)
        stiffness.append(K+engine.springs[b]+(H if b==3 else 0.))
    if archived is None:
        D,inventory,checks = assemble_active_contact(items,dofs,total,engine.workers,status,
                                                     checkpoint, recovery)
        if checkpoint:
            checkpoint.save('active_contact_derivative', D)
        else:
            sparse.save_npz(out/'active_contact_derivative.npz',D)
    else:
        saved = json.loads((archived/'tangent.json').read_text())
        if Path(saved['source_trial']).resolve()!=trial.resolve():
            raise ValueError('Archived tangent is from a different current chart')
        D = sparse.load_npz(archived/'active_contact_derivative.npz')
        inventory,checks = saved['rows'],saved['checks']
        if D.shape!=(total,total) or D.nnz!=saved['contact_nnz']:
            raise ValueError('Archived follower tangent does not match its inventory')
    K = sparse.block_diag(stiffness,format='csr')-D
    if checkpoint:
        checkpoint.save('current_constraint_derivative', C)
    else:
        sparse.save_npz(out/'current_constraint_derivative.npz',C)
    write_json_atomic(out/'tangent.json',dict(rows=inventory,checks=checks,bulk_nnz=K.nnz,
        contact_nnz=D.nnz,source_trial=str(trial),full_body_DOFs=total,
        reused_active_tangent=str(archived) if archived is not None else None,
        current_controls_frozen_within_newton_linearization=True))
    residual = np.concatenate([raw[f'body{b}_equation_N'] for b in body])
    return K,C,fixed,residual,remote.residual(x),body


def read_activity(trial):
    fields = [read_npz(trial/f'pair{i}_field.npz') for i in PAIRS]
    return (np.concatenate([f['keys'] for f in fields]),np.concatenate([f['active_law'] for f in fields]))


def report_iterations(trial, result, event, stats, start):
    keys,active = read_activity(trial)
    return dict(path=str(trial),newton_update=stats,
        elapsed_s=time.monotonic()-start,
        body_relative=result['body_relative'],body_max=max(result['body_relative'].values()),
        pair11_normal=result['contacts'][11]['normal_rms_fixed_scale'],
        pair7_friction=result['contacts'][7]['friction_rms_fixed_scale'],
        negative_dissipation_points=sum(v['dissipation']['failed_points'] for v in result['contacts'].values()),
        active_points={str(cid):int(np.count_nonzero(active&(keys[:,0]==cid))) for cid in PAIRS},
        open_points={str(cid):int(np.count_nonzero(~active&(keys[:,0]==cid))) for cid in PAIRS},
        current_active_set_changes=event,physical_accepted=False)


def write_independent(engine, seed, trial, out, status):
    from architecture_candidate_input import load_architecture_candidate
    import increment_physical_replay as replay

    candidate,items = read_chart(engine,trial,seed)
    keys = np.concatenate([v['keys'] for _,_,v in items])
    multipliers = np.concatenate([v['multipliers_N'] for _,_,v in items])
    full = seed['original_contact_keys']
    lookup = set(map(tuple,keys))
    supported = np.array([tuple(k) in lookup for k in full])
    np.testing.assert_array_equal(full[supported],keys)
    force = np.zeros_like(seed['original_multipliers_N'])
    force[supported] = multipliers
    candidate.update(contact_keys=keys,multipliers_N=multipliers,original_supported_mask=supported,
                     original_multipliers_N=force,candidate_kind=np.array('same_load_full_newton'),
                     network_predicts_corrected_forces=np.array(False))
    candidate['frozen_kinematics'] = np.r_[
        np.concatenate([v['gap'] for _,_,v in items]),np.concatenate([v['slip'] for _,_,v in items]).ravel(),
        np.concatenate([v['area'] for _,_,v in items])]
    file = out/'last_current_candidate.npz'
    np.savez_compressed(file,**candidate)
    report = out/'independent_full_node_audit'
    status('independent_full_node_nonlinear_audit')
    reader = replay.load_increment_candidate
    try:
        replay.load_increment_candidate = load_architecture_candidate
        replay.audit_candidate(file,engine.context,report,workers=4,bulk_batch_size=128)
    finally:
        replay.load_increment_candidate = reader
    audit_independent_gates(report)
    return report


def main(out, initial, max_updates, resume_rejected_trial=None):
    import tensorflow as tf
    from threadpoolctl import threadpool_limits

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    ctx,*_ = inputs()
    seed = read_npz(AFTER/'candidate.npz')
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    remote,rids,_ = remote_chart(engine)
    start = time.monotonic()
    contract = json.loads((initial/'contract.json').read_text())
    if contract['parent_id']!=ctx.parent_id or contract['repaired_candidate_sha256']!=digest(AFTER/'candidate.npz'):
        raise ValueError('Law-consistent initial state changed')
    out.mkdir(exist_ok=False)
    source = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n in source:
            z.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(source_sha256=source,target_angle_deg=.03,
        original_radius_mm=RADIUS,parent_id=ctx.parent_id,repaired_candidate_sha256=digest(AFTER/'candidate.npz'),
        initial_summary_sha256=digest(initial/'summary.json'),network_updates=0,FEM_response_labels=False))

    def status(stage,**details):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-start,
            accepted_steps=0,physical_accepted=False,**details))

    pack = lambda v:np.concatenate([v[f'body{b}_u'].ravel() for b in ctx.body_ids])
    reference = pack(seed)
    original = pack(read_npz(OUTPUT/'update66_operator/prepared/anchor/candidate.npz'))
    refs = (reference,original)
    trial = initial/'initial'
    result = json.loads((initial/'summary.json').read_text())
    result['contacts'] = {int(k):v for k,v in result['contacts'].items()}
    raw = read_npz(trial/'body_residuals.npz')
    scales = np.concatenate([np.full(raw[f'body{b}_equation_N'].size,
        max(np.linalg.norm(raw[f'body{b}_contact_force_N']),1e-20)) for b in ctx.body_ids])

    def nonlinear_merit(directory,value):
        a = read_npz(directory/'body_residuals.npz')
        r = np.concatenate([a[f'body{b}_equation_N'] for b in ctx.body_ids])
        # Pose is solved independently in trial coordinates. Include it at its
        # original scale in the merit and keep all acceptance gates separate.
        terms = np.r_[r/scales,np.array(value['remote_constraint_error'])/1e-10]
        return float(terms@terms)

    body_updates = 0
    reason = 'newton_safety_budget'
    flip = {}
    logs = [report_iterations(trial,result,dict(),0,start)]
    write_json_atomic(out/'iterations.json',dict(updates=logs))
    for update in range(max_updates):
        if result['numerical_gates_pass']:
            reason = 'numerical_current_gates_passed'
            break
        state = out/f'newton_{update:03d}'
        state.mkdir()
        current,items = read_chart(engine,trial,seed)
        u = pack(current)
        old_keys,old_active = read_activity(trial)
        support = {cid:v['keys'][:,1] for cid,_,v in items}
        old_merit = nonlinear_merit(trial,result)
        status('refreshing_full_body_newton',newton_updates=body_updates)
        archived = resume_rejected_trial.parent if resume_rejected_trial is not None and update==0 else None
        K,C,fixed,r,c,_ = current_tangent(engine,current,items,trial,state,status,archived)
        scaled = np.r_[r/scales,c/1e-10]
        pressure = np.zeros(len(old_keys))
        accepted = False
        linear_trials = []
        base_damping = max(np.max(abs(r))/RADIUS,1.)
        if archived is not None:
            saved_run = archived.parent
            saved_contract = json.loads((saved_run/'contract.json').read_text())
            if any(saved_contract.get(k)!=v for k,v in dict(parent_id=ctx.parent_id,
                    repaired_candidate_sha256=digest(AFTER/'candidate.npz'),
                    initial_summary_sha256=digest(initial/'summary.json')).items()):
                raise ValueError('Recovery requires the original exact M10 input contract')
            saved_status = json.loads((saved_run/'status.json').read_text())
            if (resume_rejected_trial.name!='trial_01_00'
                    or Path(saved_status['folder']).resolve()!=resume_rejected_trial.resolve()
                    or saved_status['newton_updates']!=0):
                raise ValueError('Recovery requires the completed first damped trial')
            linear_trials = json.loads((archived/'linear_checks.json').read_text())['trials']
            saved_direction = read_npz(archived/'linear_direction_01.npz')
            np.testing.assert_array_equal(saved_direction['rhs_body_N'],-r)
            past_alpha = saved_status['alpha']
            previous = trial_candidate(engine,current,saved_direction['du'],past_alpha)
            enforce_remote_pose(engine,previous,remote,rids)
            np.testing.assert_array_equal(pack(previous),pack(read_npz(resume_rejected_trial/'trial_input.npz')))
            past = metrics_from_complete_trial(resume_rejected_trial,engine)
            past_value = nonlinear_merit(resume_rejected_trial,past)
            keys,active = read_activity(resume_rejected_trial)
            branch = contact_branch_delta(old_keys,old_active,keys,active)
            if armijo_decrease(old_merit,past_value,linear_trials[1]['predicted_slope'],past_alpha):
                raise ValueError('Recovered trial was not a rejection')
            write_json_atomic(state/'recovered_rejected_trial.json',dict(**past,
                source_trial=str(resume_rejected_trial),merit_before=old_merit,actual_newton_merit=past_value,
                branch_changes=branch,alpha=past_alpha,physical_accepted=False))
        for j,damping in enumerate((0.,.05*base_damping,base_damping,20*base_damping)):
            if archived is not None and j==0:
                continue
            status('solving_four_body_newton_KKT',newton_updates=body_updates,damping=float(damping))
            if archived is not None and j==1:
                du,dreaction = saved_direction['du'],saved_direction['remote_dual']
                slope,cap = (linear_trials[j][name] for name in ('predicted_slope','admissible_fraction'))
            else:
                factor = None
                try:
                    with threadpool_limits(limits=4):
                        A = K if damping==0 else K+sparse.eye(K.shape[0],format='csr')*damping
                        factor = ConstrainedCorrection(A,C,fixed,factor_factory=PardisoFactor)
                        du,dreaction = factor.solve(r,c)
                        linear_error = factor.linear_residual
                except (ValueError,RuntimeError) as error:
                    linear_trials.append(dict(damping=float(damping),failure=str(error)))
                    write_json_atomic(state/'linear_checks.json',dict(trials=linear_trials))
                    continue
                finally:
                    if factor is not None:
                        factor.close()
                residual_action = remove_physical_reactions(C,fixed,K@du)
                slope = 2*float(scaled@np.r_[residual_action/scales,(C@du)/1e-10])
                cap = admissible_fraction(u,du,refs,RADIUS)
                linear_trials.append(dict(damping=float(damping),relative_residual=linear_error,
                    proposed_max_mm=float(np.max(abs(du))),admissible_fraction=cap,predicted_slope=slope))
            write_json_atomic(state/'linear_checks.json',dict(trials=linear_trials))
            np.savez_compressed(state/f'linear_direction_{j:02}.npz',du=du,remote_dual=dreaction,rhs_body_N=-r)
            if slope>=0 or cap<.02:
                continue

            def at(alpha):
                p = trial_candidate(engine,current,du,alpha)
                pose_correction = enforce_remote_pose(engine,p,remote,rids)
                if max(np.max(abs(pack(p)-ref)) for ref in refs)>RADIUS:
                    raise ValueError('Trial exceeded the original displacement radius')
                return p,pose_correction

            # The saved actual trial crossed nearly all of the pair-5 branches.
            # Continue that same line search at a shorter step on the same direction.
            first_cut = 5 if archived is not None and j==1 else 0
            for cut in range(first_cut,first_cut+5):
                alpha = min(1.,.99*cap)*.5**cut
                p,pose = at(alpha)
                loc = state/f'trial_{j:02}_{cut:02}'
                status('evaluating_actual_current_newton_trial',newton_updates=body_updates,damping=float(damping),
                    alpha=alpha,folder=str(loc))
                x = engine.evaluate(p,pressure,loc,pressure_coordinates=True,input_keys=old_keys,
                    verified_support=support,normal_from_gap=True,fast_bulk_residual=True)
                if x.get('requires_support_relinearization'):
                    pair = next(v for v in engine.pairs if v[0]==x['pair'])
                    samples = {}

                    def search(a):
                        c0,_ = at(a)
                        _,xyz = configuration_coordinates(engine.ids,engine.reference,engine.meshes,c0,ctx)
                        samples[a] = geometry(engine,pair,xyz)
                        return samples[a]['mass']

                    event = locate_support_event(search,0.,alpha,probes=4,fraction_tolerance=1e-7)
                    if event is None:
                        raise ValueError('Trial support change did not reproduce on the nonlinear pose path')
                    lo,hi,ix = event
                    left,right = samples[lo],samples[hi]
                    lost = ix[left['mass'][ix]>0]
                    left_c,_ = at(lo)
                    _,lx = configuration_coordinates(engine.ids,engine.reference,engine.meshes,left_c,ctx)
                    fc = next(v for cid,_,v in items if cid==pair[0])
                    law = dict(mu=.15,kn=float(fc['kn']),kt_floor=float(fc['kt_floor']),slto=float(fc['slto']))
                    lkeys = np.column_stack([np.full(len(lost),pair[0]),engine.ids[left['nodes'][lost]]])
                    lp = np.maximum(ctx.normal_history(lkeys)-law['kn']*left['numerator'][lost]/left['mass'][lost],0.) if len(lost) else np.empty(0)
                    evidence = measure_left(engine,pair,lx,left,lost,lp,law) if len(lost) else []
                    p,pose = at(hi)
                    _,rx = configuration_coordinates(engine.ids,engine.reference,engine.meshes,p,ctx)
                    refreshed = {}
                    for item in engine.pairs:
                        gl,gr = geometry(engine,item,lx),geometry(engine,item,rx)
                        np.testing.assert_array_equal(engine.ids[gl['nodes'][gl['mass']>0]],support[item[0]])
                        refreshed[item[0]] = engine.ids[gr['nodes'][gr['mass']>0]]
                    write_json_atomic(loc/'zero_area_bracket.json',dict(lo=lo,hi=hi,pair=pair[0],left=evidence,
                        zero_right=engine.ids[right['nodes'][lost]].tolist(),physical_accepted=False))
                    alpha = hi
                    loc = state/f'event_{j:02}_{cut:02}'
                    x = engine.evaluate(p,pressure,loc,pressure_coordinates=True,input_keys=old_keys,
                        verified_support=refreshed,normal_from_gap=True,fast_bulk_residual=True)
                    if x.get('requires_support_relinearization'):
                        raise ValueError('Event current geometry disagrees with the independent bracket')
                x = metrics(loc,x)
                value = nonlinear_merit(loc,x)
                keys,active = read_activity(loc)
                branch = contact_branch_delta(old_keys,old_active,keys,active)
                good = armijo_decrease(old_merit,value,slope,alpha)
                write_json_atomic(loc/'decision.json',dict(**x,alpha=alpha,pose_correction_mm=pose,
                    trial_max_displacement_mm=float(np.max(abs(pack(p)-reference))),
                    merit_before=old_merit,actual_newton_merit=value,predicted_slope=slope,
                    retained_newton_update=good,branch_changes=branch,physical_accepted=False))
                if good:
                    for k in branch['newly_closed']+branch['reopened']:
                        v = tuple(k)
                        flip[v] = flip.get(v,0)+1
                    branch['repeated_activity_changes'] = [list(k) for k,count in flip.items() if count>1]
                    body_updates += 1
                    trial,result = loc,x
                    logs.append(report_iterations(trial,result,branch,body_updates,start))
                    write_json_atomic(out/'iterations.json',dict(updates=logs))
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            reason = 'no_verified_nonlinear_descent_in_original_radius'
            break
    if result['numerical_gates_pass']:
        reason = 'numerical_current_gates_passed'
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'solve_summary.json',dict(reason=reason,retained_newton_updates=body_updates,
        last_current_trial=str(trial),last_metrics=logs[-1],numerical_current_gates_pass=result['numerical_gates_pass'],
        physical_accepted=False,accepted_steps=0))
    audit = write_independent(engine,seed,trial,out,status)
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',dict(reason=reason,last_current_trial=str(trial),
        retained_newton_updates=body_updates,independent_gates=str(audit/'gates.json'),
        physical_accepted=False,accepted_steps=0))
    status('same_load_newton_and_independent_report_complete',newton_updates=body_updates)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('initial',type=Path)
    parser.add_argument('--max-updates',type=int,default=8)
    parser.add_argument('--resume-rejected-trial',type=Path)
    args = parser.parse_args()
    if args.max_updates<1:
        parser.error('Positive Newton safety budget required')
    try:
        main(args.output,args.initial,args.max_updates,args.resume_rejected_trial)
    except Exception:
        if args.output.is_dir():
            write_json_atomic(args.output/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
