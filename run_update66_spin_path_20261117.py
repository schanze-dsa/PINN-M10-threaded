"""Isolated first solve for the six-angle UPDATE66 rigid rotation audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[variable] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np

from audit_update66_pair9_target_kinematics_20261117 import fit_finite
from increment_audit_context import IncrementAuditContext
from increment_configuration import configuration_coordinates, increment_metadata
from increment_state_store import IncrementStateStore
from replay_update66_area_endpoint_20261112 import metrics, metrics_from_complete_trial
from run_update66_bounded_mixed_direction_20261112 import remove_physical_reactions
from run_update66_body_newton_20261112 import (
    ConstrainedCorrection, CurrentTrial, PardisoFactor, RADIUS, current_tangent,
    enforce_remote_pose, geometry, read_chart, remote_chart, trial_candidate,
    write_independent,
)
from run_update66_mixed_contact_20261112 import (
    PROJECT, ROOT, digest, local_source_closure, read_npz, write_json_atomic,
)
from update66_free_body import rigid_wrench
from update66_newton_rules import armijo_decrease
from update66_spin_batch_events import BatchRejected, bounded_ray, scaled_kkt_probe, trial_engine
from update66_spin_event_progress import EventProgress, remaining_step, trial_filter
from update66_spin_support_event import predictor_force_scale, resolve_trial_support, verify_incoming_history
from update66_tangent_checkpoint import TangentCheckpoint, file_hash, verify_legacy_recovery


ANGLES = (.003, .006, .0105, .01725, .024, .03)
STORE = ROOT / 'joint_increment_state_store_20261102_v2'
FROZEN = ROOT / 'update66_pair7_event_repair_20261116_01/attempt_01/last_current_candidate.npz'
FROZEN_SHA = '250fdc1222440a57c4af6d97baa1549833377f7f6eb16f696abbc49345bbb731'
PARENT_SHA = 'd29de71a2de1102c62f03ecd36a675d8bb5473bf495b6932c1a88cc89855ccb8'


def balanced_body_descent(old, current):
    """Protect passed body gates and require progress on the two free bodies."""
    return bool(all(np.isfinite(current[b]) and current[b] <= old[b] for b in (1, 2))
                and any(current[b] < old[b] for b in (1, 2))
                and all(np.isfinite(current[b]) and current[b] <= .01 for b in (3, 4)))


def first_seed(context, frozen):
    """Use the preserved NN vector, with displacement and force solely from HEAD."""
    a = context._arrays
    seed = dict(frozen)
    for b in context.body_ids:
        seed[f'body{b}_u'] = context.old_body_displacement(b).copy()
    full = a['contact_keys']
    supported = a['contact_supported']
    seed.update(original_contact_keys=full, original_supported_mask=supported,
                contact_keys=full[supported], multipliers_N=a['contact_multipliers_N'][supported],
                original_multipliers_N=a['contact_multipliers_N'])
    return seed


def contact_chart(engine, candidate, old_keys, old_support, folder, *, record_pair_forces=False):
    """Integrate the raw current chart with the original law and unchanged parent."""
    # The initial angle has no loaded predecessor chart. Establish the actual
    # support first. A Newton trial with existing support uses the verified chart
    # and rejects a changed support until an event has been located separately.
    if old_support is None:
        _, x = configuration_coordinates(
            engine.ids, engine.reference, engine.meshes, candidate, engine.context)
        old_support = {}
        for pair in engine.pairs:
            g = geometry(engine, pair, x)
            old_support[pair[0]] = engine.ids[g['nodes'][g['mass'] > 0]]
    value = engine.evaluate(candidate, np.zeros(len(old_keys)), folder,
        pressure_coordinates=True, input_keys=old_keys, verified_support=old_support,
        normal_from_gap=True, fast_bulk_residual=True, record_pair_forces=record_pair_forces)
    if value.get('requires_support_relinearization'):
        return value
    return metrics(folder, value)


def first_initial_pose(engine, candidate, remote, indices):
    """Initialize the driven body with its prescribed load and leave free bodies at HEAD."""
    from finite_kinematics import rotation_z

    X = engine.meshes[3]['X']
    pilot = engine.boundary['pilot_point']
    current = X + candidate['body3_u']
    predicted = (current - pilot) @ rotation_z(remote.angle).T + pilot - X
    fixed = engine.meshes[3]['fixed_dofs']
    np.testing.assert_allclose(predicted.ravel()[fixed], candidate['body3_u'].ravel()[fixed],
                               rtol=0, atol=1e-14)
    candidate['body3_u'] = predicted
    enforce_remote_pose(engine, candidate, remote, indices)
    return candidate


def run(out, max_updates, workers, resume=None, reevaluate=None, continue_from=None,
        interrupted=None, forensic_report=None, recover_tangent_from=None, event_segments=0,
        batch_events=False, replay_rejected=None):
    from scipy import sparse
    from threadpoolctl import threadpool_limits

    store = IncrementStateStore(STORE, json.loads((STORE/'contract.json').read_text()))
    parent = store.recover()
    target = ANGLES[0]
    context = IncrementAuditContext(store, target,
        dict(angle_deg=target, history=dict(parent_id=parent['id'])))
    parent_file = STORE/'states'/parent['id']/'state.npz'
    if context.angle_deg != 0 or context.accepted_steps != 0:
        raise ValueError('Actual zero-degree parent required')
    if digest(FROZEN) != FROZEN_SHA or digest(parent_file) != PARENT_SHA:
        raise ValueError('Frozen candidate or parent has changed')
    frozen = read_npz(FROZEN)
    if frozen['parameters'].shape != (5401,) or not np.isfinite(frozen['parameters']).all():
        raise ValueError('Frozen 5401 parameters required')
    seed = first_seed(context, frozen)
    engine = CurrentTrial(PROJECT, ROOT, context, seed, workers=workers)
    remote, indices, _ = remote_chart(engine)
    first_initial_pose(engine, seed, remote, indices)
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    sources = {name: digest(PROJECT/name) for name in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(PROJECT/name, name)
    inputs = [FROZEN, parent_file, STORE/'HEAD.json', PROJECT/'model_inputs/boundary_inputs.npz']
    inputs += [ROOT/f'body_{body}'/name for body in context.body_ids for name in ('mesh.npz', 'Ks.npz')]
    input_hashes = {str(path): digest(path) for path in inputs}
    resume_hashes = {}
    legacy = None
    if continue_from is not None:
        prior_contract = json.loads((continue_from/'contract.json').read_text())
        report_folder = continue_from/'independent_full_node_audit'
        prior_report = json.loads((report_folder/'summary.json').read_text())
        checkpoint = continue_from/'last_current_candidate.npz'
        if (prior_contract['input_sha256'] != input_hashes or prior_report['target_angle_deg'] != target
                or prior_report['history_parent_id'] != context.parent_id
                or prior_report['candidate_sha256'] != digest(checkpoint)
                or prior_report['physical_accepted'] is not False
                or not all(row['equilibrium_gate_passed'] for row in prior_report['bodies'][2:])):
            raise ValueError('Expected the audited uncommitted 0.003 degree checkpoint')
        prior_updates = json.loads((continue_from/'updates.json').read_text())['updates']
        prior_chart = Path(prior_updates[-1]['trial'])
        recovered_pose = read_npz(prior_chart/'trial_input.npz')
        saved_candidate = read_npz(checkpoint)
        np.testing.assert_array_equal(saved_candidate['parameters'], frozen['parameters'])
        for b in context.body_ids:
            np.testing.assert_array_equal(saved_candidate[f'body{b}_u'], recovered_pose[f'body{b}_u'])
        for path in [checkpoint, continue_from/'updates.json', report_folder/'summary.json',
                     report_folder/'raw_physical_audit.npz', *prior_chart.glob('*.npz')]:
            resume_hashes[str(path)] = digest(path)
        if event_segments:
            if (prior_updates[-1]['newton_update'] < 16
                    or prior_updates[-1]['retained_trial_sha256'] != {
                        p.name:file_hash(p) for p in prior_chart.glob('*.npz')}
                    or digest(report_folder/'candidate.npz') != digest(checkpoint)):
                raise ValueError('Event continuation requires the exact independently audited retained chart')
            for path in (report_folder/'candidate.npz', continue_from/'continuation_merit.json'):
                resume_hashes[str(path)] = file_hash(path)
        if interrupted is not None:
            legacy = verify_legacy_recovery(interrupted, forensic_report, continue_from, prior_chart,
                                            input_hashes, resume_hashes, sources)
            if sum(len(mesh['connectivity']) for mesh in engine.meshes.values()) != 147520:
                raise ValueError('Expected the original 147520-cell structure mesh')
            write_json_atomic(out/'recovery_preflight.json', dict(
                source_trial=str(prior_chart), legacy_bulk=legacy, parent_id=context.parent_id,
                candidate_sha256=resume_hashes[str(checkpoint)], frozen_parameters=5401,
                solid_elements=147520, checked_inputs=len(input_hashes),
                checked_candidate_and_history_files=len(resume_hashes)))
        if recover_tangent_from is not None:
            previous = json.loads((recover_tangent_from/'contract.json').read_text())
            if (previous['source_sha256'] != sources or previous['input_sha256'] != input_hashes
                    or previous['resumed_fields_and_directions_sha256'] != resume_hashes
                    or previous['continuation_checkpoint'] != str(continue_from)):
                raise ValueError('Tangent recovery requires the same frozen source and inputs')
            recovered_updates = json.loads((recover_tangent_from/'updates.json').read_text())['updates']
            recovered_chart = Path(recovered_updates[-1]['trial'])
            if recovered_updates[-1]['newton_update'] > prior_updates[-1]['newton_update']:
                decision = json.loads((recovered_chart/'decision.json').read_text())
                if (decision['retained'] is not True or decision['passed_body_descent_filter'] is not True
                        or recovered_updates[-1]['retained_trial_sha256'] != {
                            p.name:file_hash(p) for p in sorted(recovered_chart.glob('*.npz'))}):
                    raise ValueError('Recovered chart did not pass the original internal trial filter')
    if resume is not None:
        previous = json.loads((resume/'contract.json').read_text())
        terminal = json.loads((resume/'summary.json').read_text())
        if (previous['target_angle_deg'] != target or previous['input_sha256'] != input_hashes
                or terminal['reason'] != 'no_first_substep_descent_on_verified_support'):
            raise ValueError('Recovery requires the same failed fixed-support trial')
        with zipfile.ZipFile(resume/'source_snapshot.zip') as archive:
            for name, sha in previous['source_sha256'].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                    raise ValueError(f'Failed-run source archive changed at {name}')
        for folder, pattern in ((resume, 'predictor.npz'), (resume/'predictor_replay', '*.npz'),
                                (resume/'newton_00', 'direction_*.npz'), (resume/'newton_00', 'linear_*.json'),
                                (resume/'newton_00', 'current_constraint_derivative.npz')):
            resume_hashes.update({str(path): digest(path) for path in folder.glob(pattern)})
        prior_seed = read_npz(resume/'predictor.npz')
        for name, value in seed.items():
            np.testing.assert_array_equal(value, prior_seed[name])
    if reevaluate is not None:
        if resume is None:
            raise ValueError('The actual predictor and archived directions are required')
        event_contract = json.loads((reevaluate/'contract.json').read_text())
        if (event_contract['input_sha256'] != input_hashes
                or event_contract['resumed_fields_and_directions_sha256'] != {
                    p:h for p,h in resume_hashes.items() if not p.endswith('current_constraint_derivative.npz')}):
            raise ValueError('Recovered nonlinear trial contract or linear inputs differ')
        record = json.loads((reevaluate/'superseded.json').read_text())
        if record['stage'] != 'superseded_at_same_load' or record['production_step_committed'] is not False:
            raise ValueError('Expected the saved uncommitted event trial')
        for path, sha in record['completed_event_sha256'].items():
            if digest(Path(path)) != sha:
                raise ValueError('Recovered nonlinear event file changed')
        event_trial = reevaluate/'newton_00/event_0_0'
        for path in event_trial.glob('*.npz'):
            resume_hashes[str(path)] = digest(path)
        resume_hashes.update(record['completed_event_sha256'])
    write_json_atomic(out/'contract.json', dict(**increment_metadata(context),
        scheduled_angles_deg=ANGLES, source_sha256=sources, input_sha256=input_hashes,
        predictor='finite original remote pose on body3; bodies1,2,4 from zero parent',
        exact_frozen_parameter_count=5401, network_updates=0, fem_response_inputs=False,
        displacement_radius_mm=RADIUS, max_updates=max_updates, workers=workers,
        maximum_event_segments=event_segments,
        batch_support_rays=batch_events,
        resumed_fields_and_directions_sha256=resume_hashes,
        continuation_checkpoint=str(continue_from) if continue_from else None,
        legacy_tangent_run=str(interrupted) if interrupted else None,
        tangent_recovery_run=str(recover_tangent_from) if recover_tangent_from else None,
        same_load_full_nodal_merit_scale=('fixed per-body checkpoint contact-force norms'
            if continue_from else 'fixed largest initial contact-force norm, common to all bodies')))

    def status(stage, **details):
        write_json_atomic(out/'status.json', dict(stage=stage, angle_deg=target,
            pid=os.getpid(), elapsed_s=time.monotonic()-start, accepted_steps=0,
            physical_accepted=False, **details))

    with threadpool_limits(limits=workers):
        np.savez_compressed(out/'predictor.npz', **seed)
        if continue_from is not None:
            trial = prior_chart
            result = metrics_from_complete_trial(trial, engine)
        elif resume is None:
            status('evaluating_first_angle_predictor')
            trial = out/'predictor_replay'
            result = contact_chart(engine, seed, seed['contact_keys'], None, trial)
        else:
            status('recovering_verified_same_angle_predictor')
            trial = resume/'predictor_replay'
            result = metrics_from_complete_trial(trial, engine)
        if result.get('requires_support_relinearization'):
            raise ValueError('Predictor raw chart failed the independent support check')

        def residual(folder):
            raw = read_npz(folder/'body_residuals.npz')
            blocks = [raw[f'body{b}_equation_N'] for b in context.body_ids]
            return raw, np.concatenate(blocks)

        raw, _ = residual(trial)
        scale = predictor_force_scale([np.linalg.norm(raw[f'body{b}_contact_force_N'])
                                       for b in context.body_ids])
        merit_scale = scale
        if continue_from is not None:
            body_scales = {b:max(float(np.linalg.norm(raw[f'body{b}_contact_force_N'])),1e-20)
                           for b in context.body_ids}
            if event_segments:
                inherited = json.loads((continue_from/'continuation_merit.json').read_text())
                body_scales = {b:float(inherited['body_scales_N'][str(b)]) for b in context.body_ids}
                if not all(np.isfinite(v) and v > 0 for v in body_scales.values()):
                    raise ValueError('Invalid inherited fixed force scales')
            merit_scale = np.concatenate([np.full(raw[f'body{b}_equation_N'].size,body_scales[b])
                                          for b in context.body_ids])

        def assess(folder, value, **extra):
            raw, r = residual(folder)
            body2 = engine.meshes[2]
            motion = read_npz(folder/'trial_input.npz')['body2_u']
            current = body2['X'] + motion
            merit = np.r_[r/merit_scale, np.asarray(value['remote_constraint_error'])/1e-10]
            report = dict(**value, merit_fixed_scales=float(merit@merit),
                global_force_scale_N=scale, global_residual_L2_N=float(np.linalg.norm(r)),
                body_residual_L2_N={b:float(np.linalg.norm(raw[f'body{b}_equation_N'])) for b in context.body_ids},
                body2_motion=fit_finite(body2['X'], current),
                body2_residual_wrench_N_Nmm=rigid_wrench(current, raw['body2_equation_N']).tolist(),
                trial=str(folder), **extra)
            if event_segments:
                pose = read_npz(folder/'trial_input.npz')
                report['body_wrenches'] = {b:rigid_wrench(
                    m['X']+pose[f'body{b}_u'], raw[f'body{b}_equation_N']).tolist()
                    for b,m in engine.meshes.items()}
            return report

        def batch_physics_failed(value):
            return (max(abs(np.asarray(value['remote_constraint_error']))) > 1e-10
                or any(value['body_relative'][b]>.01 for b in (3,4))
                or any(not v['cone']['passed'] or not v['dissipation']['passed']
                       or v['native_penetration_ratio']>1 or v['normal_rms_fixed_scale']>.02
                       or v['friction_rms_fixed_scale']>.02 for v in value['contacts'].values()))

        def batch_intermediate_failed(previous, current):
            return (not balanced_body_descent(previous['body_relative'],current['body_relative'])
                    or bool(trial_filter(previous,current,previous['merit_fixed_scales'],
                                         current['merit_fixed_scales'])))

        accepted = [assess(trial, result, newton_update=0)]
        start_update = 0
        if continue_from is not None:
            start_update = prior_updates[-1]['newton_update']
            accepted = [*prior_updates[:-1],
                        dict(prior_updates[-1], **assess(trial,result,newton_update=start_update))]
            max_updates += start_update
            write_json_atomic(out/'continuation_merit.json',dict(body_scales_N=body_scales,
                maximum_protected_body_relative=.01, checkpoint_update=start_update))
            if recover_tangent_from is not None:
                start_update = recovered_updates[-1]['newton_update']
                trial = recovered_chart
                result = metrics_from_complete_trial(trial, engine)
                accepted = [*recovered_updates[:-1],
                            dict(recovered_updates[-1], **assess(trial,result,newton_update=start_update))]
        if reevaluate is not None:
            bracket_path = reevaluate/'newton_00/trial_0_0/support_bracket.json'
            event = json.loads(bracket_path.read_text())
            if event['material_history_parent'] != context.parent_id or event['loads_committed'] is not False:
                raise ValueError('Event trial parent or commit evidence changed')
            for pair in engine.pairs:
                ids = np.asarray(event['right_trial_gains'][str(pair[0])], dtype=np.int64)
                verify_incoming_history(engine,pair,np.column_stack([np.full(len(ids),pair[0]),ids]))
            info = metrics_from_complete_trial(event_trial, engine)
            prior_decision = json.loads((event_trial/'decision.json').read_text())
            reviewed = assess(event_trial, info, support_event=event, newton_update=1,
                              displacement_mm=prior_decision['displacement_mm'], alpha=prior_decision['alpha'])
            retained = bool(prior_decision['retained'] is False and reviewed['merit_fixed_scales'] < accepted[-1]['merit_fixed_scales']
                        and all(v['cone']['passed'] and v['dissipation']['passed'] and
                                v['native_penetration_ratio'] <= 1 for v in info['contacts'].values())
                        and max(abs(np.asarray(info['remote_constraint_error']))) <= 1e-10)
            write_json_atomic(out/'recovered_event_decision.json', dict(**reviewed, retained=retained,
                previous_per_body_merit=prior_decision['merit_fixed_scales'], parent_committed=False))
            if not retained or reviewed['displacement_mm'] > RADIUS:
                raise ValueError('Archived nonlinear right trial does not pass the repaired merit and original trial gates')
            accepted.append(reviewed)
            trial, result, start_update = event_trial, info, 1
        write_json_atomic(out/'updates.json', dict(updates=accepted))
        finish = 'bounded_first_substep_update_budget'
        progress = EventProgress(start_update,max_updates-start_update,event_segments) if event_segments else None
        batch_relinearized = False
        trust_origin = None
        segment_budget = (max_updates-start_update)*event_segments if progress else 0
        for update in range(start_update,max_updates+segment_budget):
            if result['numerical_gates_pass']:
                finish = 'first_substep_trial_numerical_gates_passed'
                break
            current, items = read_chart(engine, trial, seed)
            if progress and trust_origin is None:
                trust_origin = {b:current[f'body{b}_u'].copy() for b in context.body_ids}

            def group_motion(point):
                return np.concatenate([(point[f'body{b}_u']-trust_origin[b]).ravel()
                                       for b in context.body_ids])
            support = {cid: field['keys'][:,1] for cid, _, field in items}
            keys = np.concatenate([field['keys'] for _, _, field in items])
            step = out/f'newton_{update:02d}'
            step.mkdir()
            saved_step = resume/'newton_00' if resume is not None and update == 0 else None
            if replay_rejected is not None:
                saved_step = replay_rejected/f'newton_{update:02d}'
                identity = json.loads((saved_step/'tangent_identity.json').read_text())
                rejected = json.loads((saved_step/'batch_1_0/rejection.json').read_text())
                if (identity['newton_update'] != update or identity['history'] != context.parent_id
                        or identity['inputs'] != input_hashes or identity['chart'] !=
                        {p.name:file_hash(p) for p in trial.glob('*.npz')}
                        or rejected['reason'] != 'A support birth requires the separate history-verified event path'):
                    raise ValueError('Stored direction and rejected ray must match the retained center')
                for name in ('direction_1.npz','current_constraint_derivative.npz','linear_1.json'):
                    resume_hashes[str(saved_step/name)] = file_hash(saved_step/name)
                write_json_atomic(step/'replay_identity.json',dict(center=str(trial),hashes={
                    name:resume_hashes[str(saved_step/name)] for name in
                    ('direction_1.npz','current_constraint_derivative.npz','linear_1.json')}))
            if saved_step is None:
                status('assembling_first_substep_tangent', update=update, source_trial=str(trial))
                cache, recovery = None, None
                if continue_from is not None:
                    signature = dict(inputs=input_hashes, sources=sources, history=context.parent_id,
                                     newton_update=update, chart={p.name:file_hash(p) for p in sorted(trial.glob('*.npz'))})
                    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
                    write_json_atomic(step/'tangent_identity.json', dict(sha256=identity, **signature))

                    def tangent_status(stage, **details):
                        status(stage, update=update, proposed_newton=update+1, **details)

                    cache = TangentCheckpoint(step, identity, tangent_status)
                    if recover_tangent_from is not None and update == start_update:
                        recovery = TangentCheckpoint(recover_tangent_from/f'newton_{update:02d}',
                                                     identity, tangent_status)
                K, C, fixed, r, c, body = current_tangent(
                    engine, current, items, trial, step, tangent_status if cache else status,
                    checkpoint=cache, recovery=recovery, legacy=legacy if update == start_update else None)
                value = np.r_[r/merit_scale, c/1e-10]
            else:
                _, r = residual(trial)
            good = False
            damping_scale = max(np.max(abs(r))/RADIUS, 1.)
            for index, damping in enumerate((0., .05*damping_scale, damping_scale)):
                if replay_rejected is not None and index != 1:
                    continue
                if saved_step is not None:
                    path = saved_step/f'direction_{index}.npz'
                    old_direction = read_npz(path, resume_hashes[str(path)])
                    original = json.loads((saved_step/f'linear_{index}.json').read_text())
                    np.testing.assert_array_equal(old_direction['residual_N'], r)
                    if original['linear_residual'] >= 1e-8:
                        raise ValueError('Recovery needs the original verified linear direction')
                    du, cap = old_direction['du'], original['alpha']
                    matrix = sparse.load_npz(saved_step/'current_constraint_derivative.npz')
                    c = np.asarray(result['remote_constraint_error'])
                    slope = 2*float(np.r_[r/merit_scale,c/1e-10]@np.r_[old_direction['jacobian_action']/merit_scale,(matrix@du)/1e-10])
                    if replay_rejected is not None:
                        np.testing.assert_allclose(slope,original['slope'],rtol=1e-10,atol=1e-15)
                        if rejected['proposed_alpha'] != cap:
                            raise ValueError('Archived step fraction differs')
                    write_json_atomic(step/f'linear_{index}.json', dict(original,
                        global_scale_slope=slope, recovered_from=str(path)))
                else:
                    status('solving_first_substep_KKT', update=update, damping=float(damping))
                    factor = None
                    try:
                        matrix = K if damping == 0 else K + damping*sparse.eye(K.shape[0],format='csr')
                        factor = ConstrainedCorrection(matrix, C, fixed, factor_factory=PardisoFactor)
                        du, dual = factor.solve(r, c)
                        linear_residual = factor.linear_residual
                        condition_bound = scaled_kkt_probe(factor,du,dual) if batch_events else None
                    except (ValueError, RuntimeError) as error:
                        write_json_atomic(step/f'linear_failure_{index}.json', dict(error=str(error), damping=float(damping)))
                        continue
                    finally:
                        if factor is not None:
                            factor.close()
                    action = remove_physical_reactions(C, fixed, K@du)
                    slope = 2*float(value@np.r_[action/merit_scale, (C@du)/1e-10])
                    cap = min(1., .99*RADIUS/max(np.max(abs(du)), 1e-20))
                    if progress:
                        cap = min(cap, remaining_step(group_motion(current),du,RADIUS))
                    np.savez_compressed(step/f'direction_{index}.npz', du=du, remote_dual=dual,
                                        residual_N=r, jacobian_action=action)
                    write_json_atomic(step/f'linear_{index}.json', dict(damping=float(damping),
                        linear_residual=linear_residual, slope=slope, alpha=cap,
                        equilibrated_kkt_condition_lower_bound=condition_bound,
                        body2_predicted_wrench_action_N_Nmm=rigid_wrench(
                            engine.meshes[2]['X']+current['body2_u'], action[body[2]]).tolist()))
                if slope >= 0 or cap <= 0:
                    continue
                for cut in range(2 if batch_events else 7 if continue_from is not None else 4):
                    if replay_rejected is not None and cut:
                        break
                    alpha = cap*.5**cut
                    def at(fraction):
                        point = trial_candidate(engine, current, du, fraction)
                        enforce_remote_pose(engine, point, remote, indices)
                        return point

                    point = at(alpha)
                    largest = max(np.max(abs(point[f'body{b}_u']-current[f'body{b}_u']))
                                  for b in context.body_ids)
                    if largest > RADIUS:
                        continue
                    if progress and np.max(np.abs(group_motion(point))) > RADIUS:
                        continue
                    loc = step/f'trial_{index}_{cut}'
                    status('evaluating_first_substep_nonlinear_trial', update=update, alpha=alpha, trial=str(loc))
                    event = None
                    witnesses = []
                    if batch_events:
                        ray = step/f'batch_{index}_{cut}'
                        isolated = trial_engine(engine)
                        try:
                            point,candidate_result,_,loc,witnesses = bounded_ray(
                                isolated,at,alpha,keys,support,accepted[-1],ray,
                                lambda p,k,s,f: contact_chart(isolated,p,k,s,f,record_pair_forces=True),
                                assess,batch_physics_failed,batch_intermediate_failed,
                                lambda p: np.max(np.abs(group_motion(p)))<=RADIUS,
                                lambda stage,**kwargs: status(stage,update=update,**kwargs),
                                roundoff_force_N=64*np.finfo(float).eps*min(body_scales.values()),
                                max_witnesses=event_segments)
                        except BatchRejected as error:
                            write_json_atomic(ray/'rejection.json',dict(reason=str(error), proposed_alpha=alpha))
                            continue
                        if witnesses:
                            event = dict(ray_witnesses=str(ray/'event_witnesses.json'),
                                         number_of_distinct_brackets=len(witnesses))
                            if 'birth_history' in witnesses[-1]:
                                alpha = witnesses[-1]['right']
                                event['birth_endpoint'] = True
                                largest = max(np.max(abs(point[f'body{b}_u']-current[f'body{b}_u']))
                                              for b in context.body_ids)
                    else:
                        candidate_result = contact_chart(engine, point, keys, support, loc,
                                                         record_pair_forces=bool(progress))
                    if candidate_result.get('requires_support_relinearization'):
                        status('locating_support_event', update=update, pair=candidate_result['pair'],
                               proposed_alpha=alpha)
                        write_json_atomic(loc/'first_support_change.json', candidate_result)
                        point, verified, event_geometry, event = resolve_trial_support(
                            engine, candidate_result['pair'], support, at, alpha, all_pairs=bool(progress))
                        alpha = event['trial_alpha']
                        largest = max(np.max(abs(point[f'body{b}_u']-current[f'body{b}_u']))
                                      for b in context.body_ids)
                        if largest > RADIUS:
                            raise ValueError('Event pose exceeds the original Newton radius')
                        if progress and np.max(np.abs(group_motion(point))) > RADIUS:
                            continue
                        write_json_atomic(loc/'support_bracket.json', event)
                        old_loc = loc
                        loc = step/f'event_{index}_{cut}'
                        status('reintegrating_post_event_trial', update=update, alpha=alpha,
                               trial=str(loc), support_change=str(old_loc/'support_bracket.json'))
                        candidate_result = contact_chart(engine, point, keys, verified, loc,
                                                         record_pair_forces=bool(progress))
                        if candidate_result.get('requires_support_relinearization'):
                            raise ValueError('Independent new support differs from the event search')
                        from audit_update66_spin_support_nodes import audit_changed_nodes
                        audit_changed_nodes(engine, current, point, trial, loc, event, event_geometry)
                        if progress:
                            from update66_spin_event_progress import verify_loss_endpoint
                            near_left = at(event['left_alpha'])
                            left_folder = trial
                            if event['left_alpha'] > 0:
                                left_folder = step/f'event_left_{index}_{cut}'
                                status('reintegrating_event_left_limit', update=update, trial=str(left_folder))
                                left = contact_chart(engine, near_left, keys, support, left_folder)
                                if left.get('requires_support_relinearization'):
                                    raise ValueError('Global event bracket left pose changed support')
                            verify_loss_endpoint(engine, near_left, point, left_folder, loc, event, event_geometry)
                    info = assess(loc, candidate_result, alpha=alpha, displacement_mm=float(largest),
                                  support_event=event)
                    before, after = accepted[-1]['merit_fixed_scales'], info['merit_fixed_scales']
                    descent = (after < before if event is not None and not batch_events
                               else armijo_decrease(before, after, slope, alpha))
                    body_descent = (continue_from is None or
                        balanced_body_descent(result['body_relative'],candidate_result['body_relative']))
                    if continue_from is not None:
                        info['passed_body_descent_filter'] = body_descent
                    reasons = []
                    if progress:
                        from update66_spin_event_progress import balance_deltas
                        reasons = trial_filter(accepted[-1],info,before,after)
                        info['event_group_displacement_mm'] = float(np.max(np.abs(group_motion(point))))
                        info['focused_balance'] = balance_deltas(engine, trial, loc)
                        if batch_events:
                            info['untruncated_ray_endpoint'] = not bool(event and event.get('birth_endpoint'))
                            info['relinearized_after_batch'] = batch_relinearized
                            info['predicted_fixed_merit_decrease'] = -alpha*slope
                            info['actual_fixed_merit_decrease'] = before-after
                            if any(v['axial_after_N']>v['axial_before_N'] for v in info['focused_balance'].values()):
                                reasons.append('pair5_or_pair9_axial_residual_increased')
                        info['contact_constitutive_passed'] = all(
                            v['normal_rms_fixed_scale']<=.02 and v['friction_rms_fixed_scale']<=.02
                            for v in candidate_result['contacts'].values())
                        if not info['contact_constitutive_passed']:
                            reasons.append('contact_constitutive_gate_failed')
                        info['event_trial_rejection_reasons'] = reasons
                    good = bool(descent and body_descent and max(abs(np.asarray(candidate_result['remote_constraint_error']))) <= 1e-10
                            and not reasons
                            and all(v['cone']['passed'] and v['dissipation']['passed'] and
                                    v['native_penetration_ratio'] <= 1 for v in candidate_result['contacts'].values()))
                    info['retained'] = good
                    write_json_atomic(loc/'decision.json', info)
                    if good:
                        if batch_events:
                            context._seeded_keys.update(isolated.context._seeded_keys)
                        if continue_from is not None:
                            info['retained_trial_sha256'] = {p.name:file_hash(p) for p in sorted(loc.glob('*.npz'))}
                        accepted.append(dict(**info, newton_update=update+1))
                        write_json_atomic(out/'updates.json', dict(updates=accepted))
                        trial, result = loc, candidate_result
                        break
                if good:
                    break
            if not good:
                finish = 'no_first_substep_nonlinear_descent'
                break
            if replay_rejected is not None:
                finish = 'one_archived_direction_replay_complete'
                break
            if progress:
                intermediate_batch = batch_events and event is not None and (
                    event.get('birth_endpoint', False) or not batch_relinearized)
                support_only = intermediate_batch if batch_events else event is not None
                more = progress.next(True,support_only)
                batch_relinearized = intermediate_batch
                write_json_atomic(out/'event_progress.json',dict(update=progress.update,
                    completed_ordinary_updates=progress.completed, support_event_segments=progress.events,
                    last_trial=str(trial), last_was_event=event is not None,
                    relinearizing_at_batch_endpoint=batch_relinearized))
                if not support_only:
                    trust_origin = None
                if not more:
                    if support_only:
                        finish = 'bounded_support_event_segment_budget'
                    break

        status('replaying_first_substep_independently', source_trial=str(trial))
        report = write_independent(engine, seed, trial, out, status)
        from audit_update66_spin_wrench_20261117 import audit_wrench
        wrench = audit_wrench(engine, out/'last_current_candidate.npz', report, out/'body2_wrench.npz')
        context.verify_parent_unchanged()
        if any(digest(Path(name)) != sha for name, sha in input_hashes.items()):
            raise ValueError('Frozen inputs changed during the first substep')
        if any(digest(Path(name)) != sha for name, sha in resume_hashes.items()):
            raise ValueError('Recovered inputs changed during the first substep')
        np.testing.assert_array_equal(read_npz(out/'last_current_candidate.npz')['parameters'], frozen['parameters'])
        write_json_atomic(out/'summary.json', dict(reason=finish, last_update=accepted[-1],
            independent_gates_path=str(report/'gates.json'), body2_wrench=wrench,
            scheduled_angles_deg=ANGLES, independently_solved_path_steps=0,
            formal_accepted_steps=0, production_head_unchanged=True,
            next_substep_blocked_on_verified_history=True))
        status('first_substep_audit_complete_pending_history_gate')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--max-updates', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.max_updates < 1 or args.workers < 1:
        parser.error('Positive update and worker counts required')
    try:
        run(args.out.resolve(), args.max_updates, args.workers)
    except Exception:
        if args.out.is_dir():
            write_json_atomic(args.out/'failure.json', dict(error=traceback.format_exc(), accepted_steps=0))
        raise
