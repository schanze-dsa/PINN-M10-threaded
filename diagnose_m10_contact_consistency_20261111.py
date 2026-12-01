"""Read saved M10 fields and optionally replay the fixed update-66 checkpoint."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from m10_release_paths import DATA_ROOT
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS'):
    os.environ[key] = '4'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'

import numpy as np

from atomic_status import write_json_atomic
from increment_contact_replay import replay_contact

PROJECT = Path(__file__).resolve().parent
ROOT = DATA_ROOT
LIVE = ROOT / 'same_load_outer_continuation_20261110_01'
OUTER = LIVE / 'numerical/outer_000'
TRAIN = OUTER / 'train'
ARCHIVED = ROOT / 'best_multiscale_continuation40_20261107_01'
UPDATE = 66


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def records(path):
    # Training can append concurrently. Only read complete records.
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.split(b'\n')[:-1] if line.strip()]


def table(path, columns):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def quantiles(values):
    return np.quantile(values, [0, .01, .5, .99, 1]).tolist()


def normal_table(out, ids, gap, area, q, controls, aug, weights, scale, reference_area):
    kn = controls['kn']
    pressure = q[:, 0]
    target = np.maximum(aug - kn * gap, 0)
    residual = pressure - target
    energy = area * residual**2
    total = float(energy.sum())
    if not total > 0:
        raise ValueError('Expected nonzero normal residual in the diagnostic checkpoint')
    reference = weights / weights.sum()
    current = area / area.sum()
    shared = np.isfinite(reference_area)
    opening = gap > 0
    order = np.argsort(-energy)
    count_90 = int(np.searchsorted(np.cumsum(energy[order]), .9 * total) + 1)
    table(out / 'pair11_normal.csv', dict(node_id=ids, pressure_basis_MPa=pressure, gap_mm=gap,
          KN_MPa_per_mm=np.full(len(ids), kn), old_aug_MPa=aug, current_area_mm2=area,
          chart_reference_area_mm2=reference_area, training_weight_within_pair=reference,
          required_pressure_MPa=target, normal_residual_MPa=residual,
          current_weighted_squared_residual_share=energy / total))
    return dict(points=len(ids), KN_MPa_per_mm=kn, frozen_pressure_scale_MPa=scale,
                positive_gap_points=int(opening.sum()), nonzero_aug_points=int(np.count_nonzero(aug)),
                positive_gap_energy_fraction=float(energy[opening].sum() / total),
                positive_gap_gt_1e_6mm_energy_fraction=float(energy[gap > 1e-6].sum() / total),
                zero_required_pressure_energy_fraction=float(energy[target == 0].sum() / total),
                points_for_90_percent_energy=count_90, worst_node_id=int(ids[order[0]]),
                top_1_percent_energy_fraction=float(energy[order[:max(1, int(np.ceil(.01 * len(ids))))]].sum() / total),
                current_weight_relative_RMS=float(np.sqrt(current @ residual**2) / scale),
                training_weight_relative_RMS_same_fields=float(np.sqrt(reference @ residual**2) / scale),
                nodes_in_saved_weight_chart=int(shared.sum()),
                weight_total_variation=float(.5 * np.abs(current - reference).sum()),
                area_ratio_quantiles_0_1_50_99_100=quantiles(area[shared] / reference_area[shared]),
                pressure_quantiles_MPa=quantiles(pressure), gap_quantiles_mm=quantiles(gap))


def friction_table(out, ids, area, q, slip, old, law, elastic, plastic, tangent_scale, frames=None):
    physical = -np.einsum('ni,ni->n', q[:, 1:], plastic)
    returned = -np.einsum('ni,ni->n', law, plastic)
    cancellation = 128 * np.finfo(float).eps * sum(np.linalg.norm(v, axis=1) for v in (old, slip, elastic))
    bound = np.linalg.norm(q[:, 1:], axis=1) * (cancellation + 16 * np.finfo(float).eps * np.linalg.norm(plastic, axis=1))
    bad = physical < -bound
    columns = dict(node_id=ids, current_area_mm2=area, pressure_basis_MPa=q[:, 0],
                   D_physical_MPa_mm=physical, D_return_MPa_mm=returned, negative_dissipation=bad)
    for name, vector in [('predicted_traction_MPa', q[:, 1:]), ('return_traction_MPa', law),
                         ('old_elastic_mm', old), ('slip_increment_mm', slip),
                         ('plastic_increment_mm', plastic), ('new_elastic_mm', elastic)]:
        for component in range(2):
            columns[f'{name}_{component + 1}'] = vector[:, component]
    if frames is not None:
        for frame_name, frame in frames.items():
            for direction in range(2):
                for axis in range(3):
                    columns[f'{frame_name}_t{direction + 1}_{"xyz"[axis]}'] = frame[:, direction, axis]
    table(out / 'pair7_friction.csv', columns)
    table(out / 'pair7_negative_dissipation.csv', {name: values[bad] for name, values in columns.items()})
    norm = np.linalg.norm(q[:, 1:] - law, axis=1)
    energy = area * norm**2
    return dict(points=len(ids), relative_friction_RMS=float(np.sqrt(energy.sum() / area.sum()) / tangent_scale),
                negative_physical_dissipation_points=int(bad.sum()),
                negative_points_with_positive_return_dissipation=int(np.count_nonzero(bad & (returned > 0))),
                negative_points_opposing_return_traction=int(np.count_nonzero(bad & (np.einsum('ni,ni->n', q[:, 1:], law) < 0))),
                negative_points_residual_energy_fraction=float(energy[bad].sum() / energy.sum()),
                nonzero_old_elastic_points=int(np.count_nonzero(np.any(old != 0, axis=1))),
                minimum_physical_dissipation_MPa_mm=float(physical.min()),
                minimum_return_dissipation_on_negative_points_MPa_mm=float(returned[bad].min()) if bad.any() else None,
                negative_node_ids=ids[bad].tolist())


def analyze(out, candidate, chart_path, audit=None):
    out.mkdir(exist_ok=False)
    data, chart = arrays(candidate), arrays(chart_path)
    keys = data['contact_keys']
    n = len(keys)
    if audit is None:
        rows = json.loads((OUTER / 'operator/controls.json').read_text())['predictions']
        controls = {str(row['pair']): dict(kn=row['current_KN'], kt_lower=row['current_KT_lower'], slto=row['own_SLTO']) for row in rows}
        kin = data['frozen_kinematics']
        full_gap, full_slip, full_area = kin[:n], kin[n:3*n].reshape(n, 2), kin[3*n:]
    else:
        controls = json.loads((audit / 'current_controls.json').read_text())
        if digest(candidate) != digest(audit / 'candidate.npz'):
            raise ValueError('Independent audit refers to a different candidate')
    result = dict(scope='independent_physical_replay' if audit else 'saved_optimizer_kinematics',
                  candidate_sha256=digest(candidate), chart_sha256=digest(chart_path), accepted_steps=0, physical_accepted=False)
    for pair in (11, 7):
        mask = keys[:, 0] == pair
        ids = keys[mask, 1]
        control = controls[str(pair)]
        weight = chart['weight'][mask]
        reference_area = chart['base_reference_mass_mm2'][mask]
        if audit is None:
            gap, slip, area = full_gap[mask], full_slip[mask], full_area[mask]
            q = data['multipliers_N'][mask] / area[:, None]
            aug, old = chart['normal_multiplier_history_MPa'][mask], data['prior_elastic_slip_mm'][mask]
            raw = replay_contact(q, gap, slip, old, mu=.15, kn=control['kn'], kt_floor=control['kt_lower'],
                                 slto=control['slto'], normal_multiplier_history=aug)
            frames = None
        else:
            raw = arrays(audit / f'pair{pair}/contact_raw.npz')
            geo = arrays(audit / f'current_geometry_audit/pair{pair}_raw.npz')
            support = geo['projected_area_mm2'] > 0
            chart_ids, ids = ids, raw['node_ids']
            np.testing.assert_array_equal(ids, geo['source_node_ids'][support])
            area, gap, q = raw['mass'], geo['gap_current_mm'][support], raw['coefficient_MPa']
            np.testing.assert_allclose(area, geo['projected_area_mm2'][support], rtol=1e-7, atol=1e-16)
            np.testing.assert_allclose(q * area[:, None], geo['multipliers_N'], rtol=1e-12, atol=1e-12)
            lookup = {int(node): index for index, node in enumerate(chart_ids)}
            common = np.array([int(node) in lookup for node in ids])
            indices = [lookup[int(node)] for node in ids[common]]
            np.testing.assert_allclose(geo['multipliers_N'][common], data['multipliers_N'][mask][indices], rtol=1e-12, atol=1e-12)
            mapped_weight, mapped_area = np.zeros(len(ids)), np.full(len(ids), np.nan)
            mapped_weight[common], mapped_area[common] = weight[indices], reference_area[indices]
            weight, reference_area = mapped_weight, mapped_area
            result[f'pair{pair}_support_change'] = dict(gained=int((~common).sum()), lost=int(len(chart_ids) - common.sum()))
            aug, old, slip = raw['normal_multiplier_history_MPa'], raw['prior_elastic_local_mm'], raw['slip']
            np.testing.assert_allclose(q[:, 0] - np.maximum(aug - control['kn'] * gap, 0), raw['normal_history_residual_MPa'], rtol=1e-12, atol=1e-12)
            frames = {name: raw[name] for name in ['old_tangent_frame', 'current_tangent_frame']}
        if pair == 11:
            result['pair11'] = normal_table(out, ids, gap, area, q, control, aug, weight,
                                            float(chart['pressure_MPa'][mask][0]), reference_area)
        else:
            result['pair7'] = friction_table(out, ids, area, q, slip, old, raw['law_MPa'], raw['candidate_elastic_local_mm'],
                                               raw['plastic_increment_mm'], float(chart['tangent_MPa'][mask][0]), frames)
    write_json_atomic(out / 'summary.json', result)
    return result


def checkpoint():
    row = next(row for row in records(TRAIN / 'loss.jsonl') if row['local_update'] == UPDATE)
    path = Path(row['raw_path'])
    if digest(path) != row['raw_sha256']:
        raise ValueError('Checkpoint hash differs from the complete optimizer record')
    return path, row


def quick(out):
    out.mkdir(exist_ok=False)
    candidate, row = checkpoint()
    old = analyze(out / 'archived40', ARCHIVED / 'audit/candidate.npz', ARCHIVED / 'train/frozen_parameterization.npz', ARCHIVED / 'audit')
    current = analyze(out / 'update66_optimizer', candidate, TRAIN / 'frozen_parameterization.npz')
    inner = records(TRAIN / 'checked_inner_solves.jsonl')
    solves = records(TRAIN / 'linear_solves.jsonl')
    write_json_atomic(out / 'linear_solve_records.json', dict(attempts=inner, directions=solves,
        derivative_check=json.loads((TRAIN / 'gauss_newton_actual_derivative_check.json').read_text())))
    result = dict(checkpoint=row, archived40=old, update66_optimizer=current,
                  inner_attempts=len(inner), rejected_inner_attempts=sum(not row['passed'] for row in inner))
    write_json_atomic(out / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


def fresh(out):
    from architecture_physical_replay import audit_architecture_candidate
    from increment_audit_context import IncrementAuditContext
    from increment_state_store import IncrementStateStore

    out.mkdir(exist_ok=False)
    candidate, row = checkpoint()
    original = ROOT / 'joint_increment_state_store_20261102_v2'
    identity = json.loads((LIVE / 'contract.json').read_text())
    store = IncrementStateStore(original, json.loads((original / 'contract.json').read_text()))
    context = IncrementAuditContext(store, identity['target_angle_deg'],
        dict(angle_deg=identity['target_angle_deg'], history=dict(parent_id=identity['parent_id'])))
    chart = TRAIN / 'frozen_parameterization.npz'
    inputs = {str(path): digest(path) for path in (candidate, chart, original / 'HEAD.json', Path(__file__))}
    write_json_atomic(out / 'contract.json', dict(checkpoint=row, input_sha256=inputs, workers=4, training=False,
                      accepted_steps=0, physical_accepted=False))
    report = audit_architecture_candidate(candidate, context, out / 'audit', workers=4, bulk_threads=4, bulk_batch_size=128)
    result = analyze(out / 'contact_diagnostics', candidate, chart, out / 'audit')
    if any(digest(Path(name)) != expected for name, expected in inputs.items()):
        raise ValueError('Independent replay inputs changed')
    context.verify_parent_unchanged()
    result.update(stage='complete_independent_checkpoint_diagnostic', checkpoint=row['local_update'],
                  body_equilibrium=report['bodies'], replay_elapsed_seconds=report['elapsed'])
    write_json_atomic(out / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    try:
        (fresh if args.fresh else quick)(args.output)
    except Exception:
        if args.output.is_dir() and not (args.output / 'failure.json').exists():
            write_json_atomic(args.output / 'failure.json', dict(error=traceback.format_exc(), physical_accepted=False))
        raise
