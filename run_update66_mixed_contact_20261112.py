"""Same-angle stage-2 pressure correction with true current residual trials."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS'):
    os.environ[name] = '4'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'

import numpy as np
from scipy.sparse.linalg import LinearOperator

from atomic_status import write_json_atomic
from build_accepted_configuration_operator_20261104 import local_source_closure
from coupled_contact_corrector import _global_h, _local_h, checked_gmres, contact_law, InnerContactSolveError
from diagnose_corrector_convergence_20261112 import Replay, read_npz, radius_cap
from diagnose_normal_friction_20261112 import AFTER, read_pair
from finite_constrained_correction import ConstrainedCorrection
from interface_body_operator import PardisoFactor
from run_update66_contact_corrector_20261111 import PROJECT, ROOT, OUTPUT, digest, inputs
from update66_mixed_contact import CurrentTrial, body_equations


PAIRS = (5, 7, 9, 11)
MAPPING = ROOT/'update66_pair7_mapping_audit_20261112_01'


def report_mapping_return(engine, seed, out, baseline):
    """At exactly the checked configuration, apply the full pair-7 return only."""
    forces = {b: baseline[f'body{b}_contact_force_N'].copy() for b in engine.meshes}
    fields = read_npz(MAPPING/'raw_virtual_work.npz')
    internal = {b: read_npz(AFTER/f'body_{b}/internal_force.npz')['internal_force_N'].ravel()
                for b in engine.meshes}
    base, _ = body_equations(engine.context, engine.boundary, engine.meshes,
                             engine.springs, seed, internal, forces)
    for b in engine.meshes:
        np.testing.assert_allclose(base[b], baseline[f'body{b}_equation_N'], rtol=1e-10, atol=1e-12)
    for b in (1, 4):
        forces[b] += fields[f'body{b}_return_N']-fields[f'body{b}_actual_N']
    updated, remote = body_equations(engine.context, engine.boundary, engine.meshes,
                                    engine.springs, seed, internal, forces)
    body = {b: float(np.linalg.norm(eq)/np.linalg.norm(forces[b])) for b, eq in updated.items()}
    np.savez_compressed(out/'pair7_full_return_same_configuration.npz',
                       **{f'body{b}_equation_N': v for b, v in updated.items()},
                       **{f'body{b}_contact_force_N': v for b, v in forces.items()})
    report = dict(body_relative=body, pair7_friction_RMS_MPa=0.,
        negative_dissipation_points=int(np.count_nonzero(fields['D_return'] < 0)), **remote,
        hypothetical_return_only=True, physical_accepted=False)
    write_json_atomic(out/'pair7_full_return_same_configuration.json', report)


def predictor(model, factor, value, state, norm_pairs, log):
    """Mixed Newton predictor with the linearized normal pressure block eliminated."""
    h, q, p_n, exact_equation, remote = [value[key] for key in ('h', 'q', 'p_n', 'body_eq', 'remote')]
    local = _local_h(h, model.n)
    area, gap, slip = local[:, 3], local[:, 0], local[:, 1:3]
    active = model.old-model.controls['kn']*gap > 0
    normal_rows = np.isin(model.base['contact_keys'][:, 0], norm_pairs)
    normal_law = np.maximum(model.old-model.controls['kn']*gap, 0.)
    p = np.where(active, np.where(normal_rows, normal_law, p_n/area), 0.)
    # Evaluate the original analytic return derivative at the prescribed trial
    # pressure. The synthetic gap in this derivative call is never used as geometry.
    effective = local.copy()
    effective[:, 0] = (model.old-p)/model.controls['kn']
    law = contact_law(_global_h(effective), model.prior, model.old, **model.controls)
    J = law['force_kinematic_jacobian']
    fixed_force = ~normal_rows
    J[fixed_force, 1:, 3] += J[fixed_force, 1:, 0] * (p[fixed_force]/area[fixed_force]/model.controls['kn'][fixed_force])[:, None]
    J[fixed_force, :, 0] = 0.
    J[fixed_force, 0, :] = 0.
    J[~active] = 0.
    applied = area[:, None]*q
    correction = law['multipliers_N']-applied
    ng = factor.m-5
    forcing = model.B @ correction.ravel()
    du0, rho0 = factor.solve(exact_equation-forcing, np.r_[remote, np.zeros(ng)])
    n = 3*model.n
    scale = model.force_scale

    def lin_force(du):
        return np.einsum('nij,nj->ni', J, _local_h(model.H@du, model.n))

    def direction(y):
        force = y[:n].reshape(-1, 3)*scale
        return factor.solve(-model.B@force.ravel(), -np.r_[np.zeros(5), y[n:]*model.gain])

    def matvec(y):
        du, rho = direction(y)
        return np.r_[y[:n]-(lin_force(du)/scale).ravel(), rho[5:]/model.reaction_scale]

    rhs = np.r_[(lin_force(du0)/scale).ravel(), -rho0[5:]/model.reaction_scale]
    try:
        state('solving_mixed_predictor', normal_pairs=norm_pairs)
        y = checked_gmres(LinearOperator((n+ng, n+ng), matvec=matvec, dtype=float), rhs,
                          report=lambda row: log(row))
        du, dr = direction(y)
        du += du0
        rho = dr+rho0
        state('mixed_predictor_linear_verified', max_du_mm=float(np.max(abs(du))),
              retained_reaction_N=float(np.max(abs(rho[5:]), initial=0.)))
        return du, 'mixed_semismooth'
    except InnerContactSolveError as error:
        # The finite body predictor supplies a distinct direction. Any retained
        # trial must improve the actual nonlinear merit and gauge-free equations.
        state('mixed_inner_rejected_testing_body_predictor', inner_error=str(error),
              max_du_mm=float(np.max(abs(du0))))
        return du0, 'body_only_fallback'


def baseline_state(seed, baseline):
    local, q, active = [], [], []
    for cid in PAIRS:
        raw, control = read_pair(AFTER, cid)
        np.testing.assert_array_equal(raw['node_ids'], seed['contact_keys'][seed['contact_keys'][:, 0] == cid, 1])
        local.append(np.column_stack([raw['gap'], raw['slip'], raw['mass']]))
        q.append(raw['coefficient_MPa'])
        active.append(raw['normal_multiplier_history_MPa']-control['kn']*raw['gap']>0)
    report = json.loads((AFTER/'summary.json').read_text())
    return dict(h=_global_h(np.concatenate(local)), q=np.concatenate(q), p_n=seed['multipliers_N'][:, 0],
                active=np.concatenate(active),
                body_eq=np.concatenate([baseline[f'body{b}_equation_N'] for b in range(1, 5)]),
                remote=np.array(report['remote_constraint_error']))


def status_from_trial(folder, report):
    fields = [read_npz(folder/f'pair{cid}_field.npz') for cid in PAIRS]
    bodies = read_npz(folder/'body_residuals.npz')
    local = [np.column_stack([v['gap'], v['slip'], v['area']]) for v in fields]
    return dict(h=_global_h(np.concatenate(local)), q=np.concatenate([v['q'] for v in fields]),
        p_n=np.concatenate([v['multipliers_N'][:, 0] for v in fields]),
        active=np.concatenate([v['active_law'] for v in fields]),
        body_eq=np.concatenate([bodies[f'body{b}_equation_N'] for b in range(1, 5)]),
        remote=np.array(report['remote_constraint_error']))


def score(body, normal, friction, remote):
    return max(max(body.values())/.01, max(normal)/.02, max(friction)/.02, np.max(np.abs(remote))/1e-10)


def main(out):
    import tensorflow as tf
    from threadpoolctl import threadpool_limits

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    out.mkdir(exist_ok=False)
    t0 = time.monotonic()

    def status(stage, **details):
        write_json_atomic(out/'status.json', dict(stage=stage, target_angle_deg=.03, accepted_steps=0,
            physical_accepted=False, neural_updates=0, load_advancement_enabled=False, elapsed_s=time.monotonic()-t0, **details))

    source = {name: digest(PROJECT/name) for name in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        for name in source:
            z.write(PROJECT/name, name)
    context, _, _, _, _ = inputs()
    original = AFTER/'candidate.npz'
    identity = json.loads((MAPPING/'summary.json').read_text())
    if (identity['untouched_candidate_sha256'] != digest(original) or identity['supports'] != 536
            or identity['maximum_virtual_work_normalized_error'] > 1e-10
            or identity['maximum_action_reaction_relative_error'] > 1e-10):
        raise ValueError('Repaired66 actual pair7 mapping check required before pressure solve')
    seed = read_npz(original)
    anchor = read_npz(AFTER/'raw_physical_audit.npz')
    write_json_atomic(out/'contract.json', dict(source_sha256=source, repaired_candidate_sha256=digest(original),
        checked_mapping_summary_sha256=digest(MAPPING/'summary.json'), parent_id=context.parent_id,
        FEM_response_labels=False, displacement_radius_mm=.0002, accepted_steps=0))
    engine = CurrentTrial(PROJECT, ROOT, context, seed)
    report_mapping_return(engine, seed, out, anchor)
    status('pair7_full_return_measured')
    model = Replay('updated_tangent_trial', OUTPUT/'update66_operator')
    np.testing.assert_array_equal(model.base['contact_keys'], seed['contact_keys'])
    value = baseline_state(seed, anchor)
    u = np.concatenate([seed[f'body{b}_u'].ravel() for b in range(1, 5)])
    reference = u.copy()
    baseline = json.loads((AFTER/'summary.json').read_text())
    base_body = {r['body']: r['nonlinear_equilibrium_relative'] for r in baseline['bodies']}
    normal_scale, friction_scale = {}, {}
    native = json.loads((PROJECT/'acceptance_contracts/m10_native_normal_v2_20261103.json').read_text())
    normal, friction = [], []
    for cid in PAIRS:
        raw, control = read_pair(AFTER, cid)
        ix = seed['contact_keys'][:, 0] == cid
        w = raw['mass']/raw['mass'].sum()
        target_normal = np.maximum(raw['normal_multiplier_history_MPa']-control['kn']*raw['gap'], 0.)
        if np.ptp(model.pscale[ix]) > 1e-12 or np.ptp(model.tscale[ix]) > 1e-12:
            raise ValueError('Frozen per-pair force scales are not uniform')
        normal_scale[cid] = float(model.pscale[ix][0])
        friction_scale[cid] = float(model.tscale[ix][0])
        normal.append(np.sqrt(w @ (raw['coefficient_MPa'][:, 0]-target_normal)**2)/normal_scale[cid])
        friction.append(np.sqrt(w @ np.sum((raw['coefficient_MPa'][:, 1:]-raw['law_MPa'])**2, axis=1))/friction_scale[cid])
    previous = score(base_body, [normal[-1]], friction, value['remote'])
    write_json_atomic(out/'baseline.json', dict(normal_scale_MPa=normal_scale, friction_scale_MPa=friction_scale,
        normal_relative=dict(zip(PAIRS, normal)), friction_relative=dict(zip(PAIRS, friction)), merit=previous))
    norm_pairs = [11]
    accepted_local, trial_count, last = 0, 0, None
    ready = None

    def inner(row):
        trial = sum(1 for _ in out.glob('inner_*.npz'))+1
        arrays = {k: v for k, v in row.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(out/f'inner_{trial:03d}.npz', **arrays)
        details = {k: v for k, v in row.items() if k not in arrays}
        write_json_atomic(out/f'inner_{trial:03d}.json', details)

    status('factorizing_existing_verified_tangent')
    with threadpool_limits(limits=4):
        factor = ConstrainedCorrection(model.K, model.C, model.fixed, factor_factory=PardisoFactor)
        try:
            for update in range(8):
                du, method = predictor(model, factor, value, status, norm_pairs, inner)
                cap = min(radius_cap(u-reference, du)[0], radius_cap(u-model.anchor_u, du)[0])
                if cap <= 0 or not np.any(du):
                    status('no_nonzero_in_radius_direction', updates=accepted_local)
                    break
                kept = False
                for cut in range(6):
                    alpha = min(1., .95*cap)*.5**cut
                    proposal = u+alpha*du
                    if (np.max(abs(proposal-reference)) > .0002
                            or np.max(abs(proposal-model.anchor_u)) > .0002):
                        raise ValueError('Trial outside original verified displacement radius')
                    k = _local_h(value['h']+model.H@(alpha*du), model.n)
                    pn = value['p_n'].copy()
                    mask = np.isin(seed['contact_keys'][:, 0], norm_pairs)
                    pn[mask] = k[mask, 3]*np.maximum(model.old[mask]-model.controls['kn'][mask]*k[mask, 0], 0.)
                    if np.any(pn < 0):
                        status('predicted_negative_contact_area', update=update, cutback=cut)
                        continue
                    trial_count += 1
                    folder = out/f'trial_{trial_count:03d}'
                    candidate = dict(seed)
                    for b, sl, *_ in model.bodies:
                        candidate[f'body{b}_u'] = proposal[sl].reshape(seed[f'body{b}_u'].shape)
                    status('evaluating_full_current_trial', trial=trial_count, alpha=alpha, method=method,
                           displacement_step_max_mm=float(np.max(abs(alpha*du))), normal_pairs=norm_pairs)
                    result = engine.evaluate(candidate, pn, folder)
                    if result.get('requires_support_relinearization'):
                        write_json_atomic(folder/'decision.json', dict(**result, retained=False))
                        status('support_event_requires_relinearization', trial=trial_count, pair=result['pair'])
                        last = 'support_event_requires_relinearization'
                        continue
                    raw_value = status_from_trial(folder, result)
                    for cid in PAIRS:
                        pair = result['contacts'][cid]
                        pair['normal_rms_fixed_scale'] = pair['normal_rms_MPa']/normal_scale[cid]
                        pair['friction_rms_fixed_scale'] = pair['friction_rms_MPa']/friction_scale[cid]
                        ix = seed['contact_keys'][:, 0] == cid
                        old = value['active'][ix]
                        new = raw_value['active'][ix]
                        pair['active_entered'] = int(np.count_nonzero(new&~old))
                        pair['active_left'] = int(np.count_nonzero(old&~new))
                        pair['native_penetration_ratio'] = pair['max_penetration_mm']/native['pairs'][str(cid)]['tolerance_mm']
                    merit = score(result['body_relative'],
                        [result['contacts'][cid]['normal_rms_fixed_scale'] for cid in norm_pairs],
                        [v['friction_rms_fixed_scale'] for v in result['contacts'].values()],
                        result['remote_constraint_error'])
                    merit = max(merit, *(result['contacts'][cid]['native_penetration_ratio'] for cid in norm_pairs))
                    gates = all(v['cone']['passed'] and v['dissipation']['passed'] for v in result['contacts'].values())
                    kept = gates and merit < previous
                    result.update(merit=merit, previous_merit=previous, retained=kept, alpha=alpha,
                                  method=method, physical_accepted=False)
                    write_json_atomic(folder/'decision.json', result)
                    last = result
                    if kept:
                        accepted_local += 1
                        value, u, previous = raw_value, proposal, merit
                        if merit <= 1 and norm_pairs == [11]:
                            norm_pairs = list(PAIRS)
                            previous = score(result['body_relative'],
                                [v['normal_rms_fixed_scale'] for v in result['contacts'].values()],
                                [v['friction_rms_fixed_scale'] for v in result['contacts'].values()],
                                result['remote_constraint_error'])
                            previous = max(previous, *(v['native_penetration_ratio'] for v in result['contacts'].values()))
                        elif merit <= 1:
                            ready = (candidate, folder, raw_value)
                            status('candidate_requires_separate_independent_audit', trial=trial_count)
                        break
                if not kept or ready is not None:
                    break
        finally:
            factor.close()
    if ready is not None:
        from architecture_candidate_input import load_architecture_candidate
        import increment_physical_replay as replay

        candidate, folder, fields = ready
        lam = np.concatenate([read_npz(folder/f'pair{cid}_field.npz')['multipliers_N'] for cid in PAIRS])
        candidate['multipliers_N'] = lam
        candidate['original_multipliers_N'] = seed['original_multipliers_N'].copy()
        candidate['original_multipliers_N'][seed['original_supported_mask']] = lam
        candidate.update(frozen_kinematics=fields['h'], candidate_kind=np.array('same_angle_mixed_diagnostic'),
                         network_predicts_corrected_forces=np.array(False))
        path = out/'audit_input.npz'
        np.savez_compressed(path, **candidate)
        status('separate_independent_nonlinear_audit', trial=trial_count)
        old_reader = replay.load_increment_candidate
        try:
            replay.load_increment_candidate = load_architecture_candidate
            replay.audit_candidate(path, context, out/'independent_audit', workers=4, bulk_batch_size=128)
        finally:
            replay.load_increment_candidate = old_reader
    context.verify_parent_unchanged()
    if any(digest(PROJECT/name) != sha for name, sha in source.items()):
        raise ValueError('Frozen same-load source changed')
    write_json_atomic(out/'summary.json', dict(trials=trial_count, retained_local=accepted_local,
        last=last, accepted_steps=0, physical_accepted=False, load_advancement_enabled=False))
    status('same_angle_mixed_trials_finished', trials=trial_count, retained_local=accepted_local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    try:
        main(out)
    except Exception:
        if out.is_dir():
            write_json_atomic(out/'failure.json', dict(error=traceback.format_exc(), physical_accepted=False))
        raise
