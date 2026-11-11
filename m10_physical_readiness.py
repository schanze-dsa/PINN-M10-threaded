"""Independent own-field readiness metrics, with unknown scientific gates false.

This remains diagnostic-only while native PRES/KN/KT, history, finite MPC/EAS,
events or free-boundary/balance proofs are missing. Constitutive identities,
cone, dissipation and geometry can be checked from complete raw saved fields;
their successful checks cannot replace the missing path proofs.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from increment_configuration import increment_metadata,require_increment_identity
from increment_feature_candidate import load_feature_increment_candidate as load_increment_candidate
from m10_normal_acceptance import evaluate_normal_acceptance
from projected_path_state import REQUIRED_GATES
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT


def audit_m10_physical_readiness(context,numeric,staged,output):
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    candidate_path=Path(numeric['candidate_path']);audit=Path(numeric['audit_path']);chart_path=Path(numeric['force_chart_path'])
    candidate,sha=load_increment_candidate(candidate_path,context)
    report=json.loads((audit/'summary.json').read_text())
    from equivalent_reference_replay import validate_numeric_replay_reference
    reference_source,equivalence=validate_numeric_replay_reference(context,numeric,report)
    if sha!=numeric['candidate_sha256'] or report.get('candidate_sha256')!=sha or report.get('stage')!='complete_nonlinear_audit_unaccepted':raise ValueError('Complete independently replayed same candidate required')
    manifest=context.store.root/'states'/staged['trial_id']/'manifest.json';state=json.loads(manifest.read_text());state_path=manifest.parent/'state.npz'
    if state['parent_id']!=context.parent_id or state['metadata']['geometry_id']!=sha or state['metadata']['angle_deg']!=context.target_angle_deg or digest(state_path)!=state['state_sha256']:
        raise ValueError('Actual staged material/contact/NN state differs')
    with np.load(chart_path) as raw:chart={k:raw[k].copy() for k in raw.files}
    with np.load(state_path) as raw:
        for name,value in chart.items():
            if 'nn_'+name not in raw or not np.array_equal(raw['nn_'+name],value):raise ValueError('Frozen NN chart/scales changed after staging')
        for name,field in [('contact_keys','original_contact_keys'),('contact_multipliers_N','original_multipliers_N'),('network_parameters','parameters')]:
            np.testing.assert_array_equal(raw[name],candidate[field])
        for b in context.body_ids:np.testing.assert_array_equal(raw['body%d_u'%b],candidate['body%d_u'%b])
    config_path=P/'acceptance_contracts/m10_native_normal_v2_20261103.json';config=json.loads(config_path.read_text())
    definition=P/'docs/plans/2026-11-03-m10-native-normal-acceptance.md'
    if config['contract_version']!='m10-native-normal-v2-2026-11-03' or config['reference_fields_used'] is not False or digest(definition)!=config['definition_sha256']:
        raise ValueError('Original authorized frozen native-v2 definition required')
    inputs=[candidate_path,audit/'summary.json',chart_path,manifest,state_path,audit/'contract.json',audit/'current_controls.json',
        audit/'raw_physical_audit.npz',config_path,definition]+[Path(f) for f in context.provenance['input_paths']]
    controls=json.loads((audit/'current_controls.json').read_text());bodies=[]
    if sorted(v['body'] for v in report.get('bodies',[]))!=list(context.body_ids):raise ValueError('Complete independent body balance inventory required')
    with np.load(audit/'raw_physical_audit.npz') as raw:
        for row in report['bodies']:
            b=row['body'];equation=raw['body%d_equation_N'%b];force=raw['body%d_contact_force_N'%b]
            if equation.shape!=(candidate['body%d_u'%b].size,) or force.shape!=equation.shape or not np.isfinite(equation).all() or not np.isfinite(force).all():raise ValueError('Actual complete finite body balance fields required')
            relative=float(np.linalg.norm(equation)/max(np.linalg.norm(force),1.e-20))
            if not np.isclose(relative,row['nonlinear_equilibrium_relative'],rtol=1.e-12,atol=1.e-14):raise ValueError('Stored body metric differs from actual raw force residual')
            bodies.append(dict(body=b,independent_equilibrium_relative=relative,passed=relative<=.01))
    output=Path(output)/'physical_readiness';output.mkdir(parents=True,exist_ok=False)
    keys=candidate['contact_keys'];pairs=[]
    if len(set(v['pair'] for v in report['contacts']))!=len(report['contacts']):raise ValueError('Duplicate independently replayed contact pair')
    for entry in report['contacts']:
        cid=entry['pair'];mask=keys[:,0]==cid;n=int(mask.sum());raw_path=audit/('pair%d/contact_raw.npz'%cid);geom_path=audit/('current_geometry_audit/pair%d_raw.npz'%cid)
        inputs.extend([raw_path,geom_path])
        if entry.get('physics_evaluation_complete') is not True or entry.get('failures')!=0:raise ValueError('Incomplete independent contact replay')
        with np.load(raw_path) as raw,np.load(geom_path) as geom:
            mass=raw['mass'];q=raw['coefficient_MPa'];supported=geom['projected_area_mm2']>0
            np.testing.assert_array_equal(keys[mask,1],raw['node_ids']);np.testing.assert_array_equal(raw['node_ids'],geom['source_node_ids'][supported])
            if mass.shape!=(n,) or q.shape!=(n,3) or not np.isfinite(q).all() or not np.isfinite(mass).all() or np.any(mass<=0):raise ValueError('Finite unfiltered supported traction basis and current areas required')
            np.testing.assert_allclose(mass,geom['projected_area_mm2'][supported],rtol=1.e-7,atol=1.e-16)
            np.testing.assert_allclose(q*mass[:,None],candidate['multipliers_N'][mask],rtol=1.e-12,atol=1.e-12)
            np.testing.assert_array_equal(raw['normal_multiplier_history_MPa'],context.normal_history(keys[mask]))
            scales={name:np.asarray(chart[name])[mask] for name in ['pressure_MPa','tangent_MPa']}
            if any(v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0) or np.ptp(v)>1.e-12 for v in scales.values()):raise ValueError('Original fixed per-pair own scales required')
            geometry=next(v for v in report['geometry'] if v['pair']==cid);geom_ok=geometry.get('integration_failures')==[]
            normal=evaluate_normal_acceptance(pressure_MPa=q[:,0],gap_mm=geom['gap_current_mm'][supported],kn_MPa_per_mm=np.full(n,controls[str(cid)]['kn']),
                augmented_multiplier_MPa=raw['normal_multiplier_history_MPa'],native_tolerance_mm=np.full(n,config['pairs'][str(cid)]['tolerance_mm']),
                area_weights=mass,frozen_pressure_scale_MPa=float(scales['pressure_MPa'][0]),
                controls_verified=False,physical_pressure_verified=False,history_verified=False,geometry_verified=geom_ok)
            friction=raw['friction_residual_MPa']
            if friction.shape!=(n,2) or not np.isfinite(friction).all():raise ValueError('Actual finite independent friction-law residual required')
            rms=float(np.sqrt((mass/mass.sum())@np.sum(friction*friction,axis=1)));relative=rms/float(scales['tangent_MPa'][0])
            fields={name:normal.pop(name) for name in ['raw_normal_residual_MPa','raw_gap_mm']}
            np.savez_compressed(output/('pair%d_unmodified_basis_residuals.npz'%cid),**fields,friction_residual_MPa=friction,
                source_node_ids=raw['node_ids'],current_area_mm2=mass,traction_basis_MPa=q)
            pairs.append(dict(pair=cid,friction_RMS_MPa=rms,friction_relative_RMS=relative,numerical_friction_passed=relative<=.02,
                pressure_scope='N/current-area traction basis; native PRES certification pending',**normal))
    gates={name:False for name in REQUIRED_GATES};gates['equilibrium']=all(row['passed'] for row in bodies)
    evidence_by_gate={'equilibrium':[str(audit/'summary.json'),str(audit/'raw_physical_audit.npz')]}
    provided={'equilibrium'};extra_hashes={};saved_fields=None
    model_path=context.store.root/'contract.json';model=json.loads(model_path.read_text());inputs.append(model_path)
    if model.get('model')=='M10 original ANSYS geometry/material/boundary and15deg loading definition':
        from m10_balance_evidence import audit_balance
        gates['balance'],balance_hashes=audit_balance(context,candidate,audit,model,P,R,output)
        provided.add('balance');extra_hashes.update(balance_hashes)
        evidence_by_gate['balance']=list(balance_hashes)
    if {'E_MPa','nu','mu'}.issubset(model):
        from m10_saved_field_gate_producer import audit_saved_field_gates
        fields=audit_saved_field_gates(audit,candidate,report,model,
            {b:context._arrays['body%d_F'%b].shape for b in context.body_ids},output/'saved_field_evidence')
        gates.update(fields['gates']);provided.update(fields['gates']);extra_hashes.update(fields['input_sha256'])
        evidence_by_gate.update(fields['evidence_by_gate']);saved_fields=fields['metrics_path']
    # Successful body force balance cannot replace the other independent
    # scientific audits. In particular numeric p/KN fits never certify native.
    metrics=dict(stage='independent_m10_readiness_diagnostic_only',**increment_metadata(context),candidate_sha256=sha,
        bodies=bodies,pairs=pairs,unprovided_gate_producers=sorted(set(REQUIRED_GATES)-provided),
        provided_gate_results={k:gates[k] for k in sorted(provided)},saved_field_evidence_path=saved_fields,
        source_sha256={name:digest(P/name) for name in [Path(__file__).name,'m10_normal_acceptance.py']},
        physical_accepted=False,native_pressure_certified=False,FEM_field_labels=False)
    write_json_atomic(output/'metrics.json',metrics);inputs.append(output/'metrics.json')
    if equivalence is not None:
        witness=output/'reference_equivalence.json';write_json_atomic(witness,equivalence)
        inputs.extend([witness]+[Path(p) for p in equivalence['input_sha256']])
        reference_source.verify_parent_unchanged()
    hashes={str(f):digest(f) for f in inputs};hashes.update(extra_hashes);context.verify_parent_unchanged()
    result=dict(trial_id=staged['trial_id'],parent_id=context.parent_id,contract_sha256=context.store.contract_sha256,
        candidate_sha256=sha,staged_state_sha256=state['state_sha256'],diagnostic_only=True,gates=gates,input_sha256=hashes,
        evidence_by_gate=evidence_by_gate,
        readiness_metrics_path=str(output/'metrics.json'),physical_accepted=False,FEM_field_labels=False)
    write_json_atomic(output/'audit.json',result);return result
