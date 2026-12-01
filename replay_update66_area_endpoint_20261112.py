"""Reintegrate the zero-area endpoint with pressure and finite bulk tangents."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback
import zipfile

import numpy as np

from run_update66_mixed_contact_20261112 import (
    AFTER, PAIRS, PROJECT, ROOT, CurrentTrial, digest, inputs, local_source_closure,
    read_npz, score, write_json_atomic,
)
from run_update66_zero_area_20261112 import trial_candidate


def metrics(trial, result):
    from diagnose_normal_friction_20261112 import read_pair
    frozen = json.loads((ROOT/'update66_mixed_contact_20261112_02/baseline.json').read_text())
    native = json.loads((PROJECT/'acceptance_contracts/m10_native_normal_v2_20261103.json').read_text())
    for cid in PAIRS:
        row = result['contacts'][cid]
        row['normal_rms_fixed_scale'] = row['normal_rms_MPa']/frozen['normal_scale_MPa'][str(cid)]
        row['friction_rms_fixed_scale'] = row['friction_rms_MPa']/frozen['friction_scale_MPa'][str(cid)]
        row['native_penetration_ratio'] = row['max_penetration_mm']/native['pairs'][str(cid)]['tolerance_mm']
        prior, controls = read_pair(AFTER,cid)
        field = read_npz(trial/f'pair{cid}_field.npz')
        was_closed = prior['normal_multiplier_history_MPa']-controls['kn']*prior['gap']>0
        old = set(prior['node_ids'][was_closed])
        new = set(field['keys'][field['active_law'],1])
        row['active_entered'], row['active_left'] = len(new-old),len(old-new)
    rows = result['contacts'].values()
    result['merit'] = max(score(result['body_relative'],[v['normal_rms_fixed_scale'] for v in rows],
        [v['friction_rms_fixed_scale'] for v in rows],result['remote_constraint_error']),
        *(v['native_penetration_ratio'] for v in rows))
    result['numerical_gates_pass'] = result['merit']<=1 and all(
        v['cone']['passed'] and v['dissipation']['passed'] for v in rows)
    return result


def metrics_from_complete_trial(trial, engine):
    """Reconstruct metrics without reintegrating a completed candidate."""
    from increment_remote_configuration import RemoteConstraintConfiguration
    from m10_saved_field_physics import cone_inequality, dissipation_inequality

    raw = read_npz(trial/'body_residuals.npz')
    final = json.loads((trial/'status.json').read_text())
    if final['stage']!='material_and_weak_force' or final['pair']!=11 or final['done']!=final['total']:
        raise ValueError('Complete raw endpoint replay is required for recovery')
    ctx = engine.context
    data = read_npz(trial/'trial_input.npz')
    mesh = engine.meshes[3]
    ix = np.searchsorted(mesh['node_ids'],engine.boundary['remote_node_ids'])
    remote = RemoteConstraintConfiguration(ctx,engine.boundary,mesh)
    remote_error = remote.residual(engine.boundary['remote_points']+data['body3_u'][ix])
    body = {b:float(np.linalg.norm(raw[f'body{b}_equation_N'])/
        max(np.linalg.norm(raw[f'body{b}_contact_force_N']),1e-20)) for b in ctx.body_ids}
    contact = {}
    for cid in PAIRS:
        v = read_npz(trial/f'pair{cid}_field.npz')
        pressure = v['q']
        w = v['area']/v['area'].sum()
        np.testing.assert_array_equal(v['augmentation'],ctx.normal_history(v['keys']))
        contact[cid] = dict(normal_rms_MPa=float(np.sqrt(w@v['normal_residual_MPa']**2)),
            friction_rms_MPa=float(np.sqrt(w@np.sum(v['friction_residual_MPa']**2,axis=1))),
            max_penetration_mm=float(np.maximum(-v['gap'],0.).max()),
            active=int(np.count_nonzero(v['active_law']&(pressure[:,0]>0))),
            open_with_pressure=int(np.count_nonzero((v['gap']>0)&(pressure[:,0]>0))),
            cone=cone_inequality(pressure,mu=.15),
            dissipation=dissipation_inequality(pressure,v['slip'],v['old'],v['candidate_elastic_local_mm'],
                v['plastic_increment_mm'],v['physical_dissipation_MPa_mm']))
    result = metrics(trial,dict(contacts=contact,body_relative=body,
        remote_constraint_error=remote_error.tolist(),elapsed_s=final['elapsed_s']))
    ctx.verify_parent_unchanged()
    return result


def recover(out):
    """Recover reporting from completed exact raw fields after a report-only failure."""
    ctx,*_ = inputs()
    seed = read_npz(AFTER/'candidate.npz')
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    result = metrics_from_complete_trial(out/'endpoint',engine)
    write_json_atomic(out/'summary.json',dict(**result,physical_accepted=False,accepted_steps=0,
        support_event_committed=False,target_angle_deg=.03,recovered_from_complete_raw_fields=True))


def main(out):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    endpoint = ROOT/'update66_zero_area_endpoint_20261112_01'
    event = json.loads((endpoint/'summary.json').read_text())
    witness = json.loads((endpoint/'contract.json').read_text())
    direction_file = ROOT/'update66_closed_pressure_sqp_20261112_01/direction.npz'
    candidate_file = AFTER/'candidate.npz'
    if digest(direction_file)!=witness['direction_sha256'] or digest(candidate_file)!=witness['candidate_sha256']:
        raise ValueError('The exact bracket and repaired-66 inputs are required')
    with zipfile.ZipFile(endpoint/'source_snapshot.zip') as archive:
        if any(hashlib.sha256(archive.read(n)).hexdigest()!=h for n,h in witness['sources'].items()):
            raise ValueError('Endpoint original source evidence changed')
    ctx, *_ = inputs()
    seed = read_npz(candidate_file)
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    prior = read_npz(direction_file)
    alpha = event['right']
    candidate = trial_candidate(engine,seed,prior['du'],alpha)
    pressure = prior['p']+alpha*prior['dp']
    # Positivity was enforced by the SQP. Remove roundoff negatives only.
    if np.min(pressure)<-1e-10:
        raise ValueError('Endpoint pressure trial violates positivity')
    pressure = np.maximum(pressure,0.)
    verified = {}
    geometry_hashes = {}
    for cid in PAIRS:
        file = endpoint/f'right_pair{cid}.npz'
        g = read_npz(file)
        verified[cid] = engine.ids[g['nodes'][g['mass']>0]]
        geometry_hashes[str(file)] = digest(file)
        if cid!=7:
            np.testing.assert_array_equal(verified[cid],engine.keys[engine.keys[:,0]==cid,1])
    np.testing.assert_array_equal(np.setdiff1d(engine.keys[engine.keys[:,0]==7,1],verified[7]),event['lost'])
    out.mkdir(exist_ok=False)
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for n in sources:
            archive.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(sources=sources, geometry_hashes=geometry_hashes,
        original_candidate_sha256=digest(candidate_file), endpoint_witness_sha256=digest(endpoint/'summary.json'),
        parent_id=ctx.parent_id,alpha=alpha,accepted_steps=0,target_angle_deg=.03,
        current_pressure_MPa=True,FEM_response_labels=False))
    result = engine.evaluate(candidate,pressure,out/'endpoint',pressure_coordinates=True,
                             verified_support=verified,save_bulk_tangent=True)
    if result.get('requires_support_relinearization'):
        raise ValueError('Independent endpoint re-search disagrees with the bracket')
    ctx.verify_parent_unchanged()
    if any(digest(PROJECT/n)!=h for n,h in sources.items()):
        raise ValueError('Source changed during the endpoint replay')
    result = metrics(out/'endpoint',result)
    write_json_atomic(out/'summary.json',dict(**result,physical_accepted=False,
        accepted_steps=0,support_event_committed=False,target_angle_deg=.03))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--recover-report',action='store_true')
    args = parser.parse_args()
    out = args.output
    if args.recover_report:
        recover(out)
        raise SystemExit(0)
    try:
        main(out)
    except Exception:
        if out.is_dir():
            write_json_atomic(out/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
