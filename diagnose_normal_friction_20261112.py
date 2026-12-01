"""Freeze and audit the two independent M10 branches without changing either."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from m10_release_paths import DATA_ROOT
import shutil

import numpy as np

from increment_contact_replay import replay_contact, transport_old_elastic
from m10_saved_field_physics import dissipation_inequality


R = DATA_ROOT
BEFORE = R/'contact_consistency_update66_replay_20261111_01/audit'
AFTER = R/'update66_feasible_contact_repair_audit_20261112_01/audit'
TRAIN = R/'same_load_outer_continuation_20261110_01/numerical/outer_000/train'
HEAD = R/'joint_increment_state_store_20261102_v2/HEAD.json'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def snapshot(source, destination, expected=None):
    sha = digest(source)
    if expected is not None and sha!=expected:
        raise ValueError(f'Unexpected source hash for {source}')
    shutil.copyfile(source,destination)
    if digest(destination)!=sha or digest(source)!=sha:
        raise ValueError(f'Snapshot differs from the immutable input: {source}')
    return dict(source=str(source),file=str(destination),sha256=sha)


def read_pair(root, pair):
    with np.load(root/f'pair{pair}/contact_raw.npz') as raw:
        p = dict(raw)
    with np.load(root/f'current_geometry_audit/pair{pair}_raw.npz') as g:
        supported = g['projected_area_mm2']>0
        np.testing.assert_array_equal(p['node_ids'],g['source_node_ids'][supported])
        np.testing.assert_allclose(p['mass'],g['projected_area_mm2'][supported],rtol=1e-7,atol=1e-16)
        p['gap'] = g['gap_current_mm'][supported]
        np.testing.assert_allclose(p['coefficient_MPa']*p['mass'][:,None],g['multipliers_N'],rtol=1e-12,atol=1e-12)
    c = json.loads((root/'current_controls.json').read_text())[str(pair)]
    return p,dict(mu=.15,kn=c['kn'],kt_floor=c['kt_lower'],slto=c['slto'])


def normal_report(data,controls,pscale):
    p = data['coefficient_MPa'][:,0]
    g = data['gap']
    aug = data['normal_multiplier_history_MPa']
    area = data['mass']
    law = np.maximum(aug-controls['kn']*g,0.)
    residual = p-law
    ideal = p-np.maximum(p-controls['kn']*g,0.)
    np.testing.assert_allclose(residual,data['normal_history_residual_MPa'],atol=1e-12)
    np.testing.assert_allclose(ideal,data['normal_ideal_residual_MPa'],atol=1e-12)
    a = area.sum()
    energy = area*residual**2
    def part(mask):
        return dict(nodes=int(np.count_nonzero(mask)),area_fraction=float(area[mask].sum()/a),
            nonzero_pressure_nodes=int(np.count_nonzero(mask & (p>0))),
            RMS_MPa=float(np.sqrt(energy[mask].sum()/area[mask].sum())),
            RMS_percent_of_scale=float(100*np.sqrt(energy[mask].sum()/area[mask].sum())/pscale),
            fraction_of_total_residual_energy=float(energy[mask].sum()/energy.sum()),
            full_area_RMS_contribution_percent=float(100*np.sqrt(energy[mask].sum()/a)/pscale))
    opened = law==0.
    return dict(normal_scale_MPa=pscale, KN_MPa_per_mm=controls['kn'],
        points=len(p),positive_gap_points=int((g>0.).sum()),
        positive_gap_nonzero_pressure_points=int(((g>0.)&(p>0.)).sum()),
        positive_gap_active_augmented_points=int(((g>0.)&~opened).sum()),
        opening=part(opened),closing=part(~opened),
        full_augmented_RMS_percent=float(100*np.sqrt(energy.sum()/a)/pscale),
        ideal_complementarity_RMS_percent=float(100*np.sqrt(area@(ideal**2)/a)/pscale),
        pressure_times_gap_RMS_MPa_mm=float(np.sqrt(area@((p*g)**2)/a)),
        pressure_times_gap_max_abs_MPa_mm=float(np.max(abs(p*g))),
        maximum_penetration_mm=float(np.maximum(-g,0.).max()),
        zero_open_pressure_counterfactual_fixed_geometry_RMS_percent=float(100*np.sqrt(energy[~opened].sum()/a)/pscale),
        counterfactual_field_used_for_solve=False)


def friction_report(data, controls, tscale):
    q = data['coefficient_MPa']
    slip = data['slip']
    prior = data['prior_elastic_local_mm']
    elastic = data['candidate_elastic_local_mm']
    plastic = data['plastic_increment_mm']
    D = data['physical_dissipation_MPa_mm']
    returned = data['return_map_dissipation_MPa_mm']
    local = replay_contact(q,data['gap'],slip,prior,**controls,
        normal_multiplier_history=data['normal_multiplier_history_MPa'])
    for key in ('law_MPa','plastic_increment_mm','physical_dissipation_MPa_mm','return_map_dissipation_MPa_mm'):
        np.testing.assert_allclose(local[key],data[key],rtol=1e-12,atol=1e-14)
    gate = dissipation_inequality(q,slip,prior,elastic,plastic,D)
    eps = np.finfo(float).eps
    tnorm = np.linalg.norm(q[:,1:],axis=1)
    dnorm = np.linalg.norm(plastic,axis=1)
    error = tnorm*eps*(128*(np.linalg.norm(prior,axis=1)+np.linalg.norm(slip,axis=1)
        +np.linalg.norm(elastic,axis=1))+16*dnorm)
    bad = D < -error
    if int(bad.sum())!=gate['failed_points']:
        raise ValueError('Dissipation inventory disagrees with the original independent gate')
    old = data['old_tangent_frame']
    current = data['current_tangent_frame']
    old_global = np.einsum('ni,nij->nj',prior,old)
    frames = transport_old_elastic(old_global,old,current)
    np.testing.assert_allclose(frames['old_local_mm'],prior,rtol=1e-12,atol=1e-14)
    rotation = frames['rotation']
    angles = np.degrees(np.arccos(np.clip((np.trace(rotation,axis1=1,axis2=2)-1.)/2.,-1.,1.)))
    cos = np.divide(D,tnorm*dnorm,out=np.zeros_like(D),where=tnorm*dnorm>0)
    angle_to_resisting_direction = np.degrees(np.arccos(np.clip(cos,-1.,1.)))
    tangential_error = data['friction_residual_MPa']
    area = data['mass']
    energy = area*np.sum(tangential_error**2,axis=1)
    rows = []
    for i in np.flatnonzero(bad):
        row = dict(node=int(data['node_ids'][i]),area_mm2=float(area[i]),gap_mm=float(data['gap'][i]),
            pressure_MPa=float(q[i,0]),D_actual_MPa_mm=float(D[i]),D_return_MPa_mm=float(returned[i]),
            actual_to_resisting_direction_deg=float(angle_to_resisting_direction[i]),frame_rotation_deg=float(angles[i]))
        for name,vec in [('actual_traction_MPa',q[i,1:]),('returned_traction_MPa',local['law_MPa'][i]),
                ('plastic_slip_mm',plastic[i]),('actual_slip_mm',slip[i]),('old_elastic_mm',prior[i])]:
            for j,v in enumerate(vec,1):
                row[f'{name}_{j}'] = float(v)
        for name,mat in [('old_frame',old[i]),('current_frame',current[i]),('rotation',rotation[i])]:
            for (a,b),v in np.ndenumerate(mat):
                row[f'{name}_{a+1}{b+1}'] = float(v)
        rows.append(row)
    rows.sort(key=lambda row:row['D_actual_MPa_mm'])
    return dict(negative_dissipation_points=int(bad.sum()),positive_return_dissipation_on_bad=int((bad&(returned>0.)).sum()),
        opposite_to_return_traction_points=int((bad&(np.sum(q[:,1:]*local['law_MPa'],axis=1)<0.)).sum()),
        nonzero_old_elastic_points=int(np.count_nonzero(bad&(np.linalg.norm(prior,axis=1)>0.))),
        max_old_elastic_on_bad_mm=float(np.max(np.linalg.norm(prior[bad],axis=1),initial=0.)),
        min_max_rotation_bad_deg=[float(angles[bad].min()),float(angles[bad].max())],
        min_max_direction_error_bad_deg=[float(angle_to_resisting_direction[bad].min()),float(angle_to_resisting_direction[bad].max())],
        worst_D_actual_MPa_mm=float(D[bad].min()), negative_D_area_weighted_norm=float(np.sqrt(area[bad]@(D[bad]**2)/area.sum())),
        failed_nodes_fraction_of_friction_residual_energy=float(energy[bad].sum()/energy.sum()),
        total_friction_RMS_percent=float(100*np.sqrt(energy.sum()/area.sum())/tscale)),rows


def main(output):
    output.mkdir(exist_ok=False)
    repair = output/'repair66'; repair.mkdir()
    pinn = output/'pinn153'; pinn.mkdir()
    head = json.loads(HEAD.read_text())
    if head['angle_deg']!=0. or head['generation']!=0:
        raise ValueError('The accepted M10 history changed')
    audit = json.loads((AFTER/'summary.json').read_text())
    if audit['stage']!='complete_nonlinear_audit_unaccepted':
        raise ValueError('The corrected field lacks its full independent replay')
    records = [json.loads(line) for line in (TRAIN/'loss.jsonl').read_text().splitlines() if line.strip()]
    row = next(row for row in records if row['local_update']==153)
    files = [snapshot(Path(row['raw_path']),pinn/'iterate_00153.npz',row['raw_sha256']),
        snapshot(TRAIN/'frozen_parameterization.npz',pinn/'frozen_parameterization.npz'),
        snapshot(AFTER/'candidate.npz',repair/'diagnostic_candidate.npz',audit['candidate_sha256']),
        snapshot(AFTER/'summary.json',repair/'audit_summary.json'),
        snapshot(AFTER/'raw_physical_audit.npz',repair/'body_balance_fields.npz'),
        snapshot(HEAD,output/'accepted_HEAD.json')]
    for pair in (7,11):
        files.extend([snapshot(AFTER/f'pair{pair}/contact_raw.npz',repair/f'pair{pair}_contact.npz'),
            snapshot(AFTER/f'current_geometry_audit/pair{pair}_raw.npz',repair/f'pair{pair}_geometry.npz')])
    (pinn/'loss_record.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
    with np.load(repair/'diagnostic_candidate.npz') as f, np.load(pinn/'frozen_parameterization.npz') as chart:
        pair = f['contact_keys'][:,0]
        pscale = float(chart['pressure_MPa'][pair==11][0])
        tscale = float(chart['tangent_MPa'][pair==7][0])
    report = {}
    for tag,root in [('seed66',BEFORE),('repair66',AFTER)]:
        data,controls = read_pair(root,11)
        normal = normal_report(data,controls,pscale)
        data,controls = read_pair(root,7)
        friction,rows = friction_report(data,controls,tscale)
        with (output/f'{tag}_pair7_negative_points.csv').open('w',newline='',encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report[tag] = dict(pair11=normal,pair7=friction)
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    (output/'snapshot_manifest.json').write_text(json.dumps(dict(files=files,
        accepted_HEAD=head,accepted_history_inputs=json.loads((AFTER/'contract.json').read_text())['accepted_input_sha256'],
        audit_source=str(AFTER),FEM_field_labels=False,accepted_steps=0,target_angle_deg=.03,
        neural_optimizer_state_resumed=False),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
