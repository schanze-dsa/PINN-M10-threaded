"""Prepare current operators using the authorized native-v2 geometry allowance.

Keeps legacy geometry diagnostics unchanged. Allowing operator construction is
not contact-law, history, event or load acceptance. Loaded support loss blocks.
This separate entry leaves the in-flight first-only source snapshot untouched.
"""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from atomic_status import write_json_atomic
from audited_increment_identity import audited_increment_metadata
from candidate_contact_rows import adapt_current_geometry
P=Path(__file__).resolve().parent
DEFAULT_CONTRACT=P/'acceptance_contracts/m10_native_normal_v2_20261103.json'


def prepare_native_increment_anchor(audit,output,context,*,expected_candidate_sha256,normal_contract_path=DEFAULT_CONTRACT):
    audit,output,normal_contract_path=map(Path,(audit,output,normal_contract_path))
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    identity=json.loads((audit/'contract.json').read_text());report=json.loads((audit/'summary.json').read_text())
    normal=json.loads(normal_contract_path.read_text());meta=audited_increment_metadata(context,identity)
    if normal.get('contract_version')!='m10-native-normal-v2-2026-11-03' or normal.get('reference_fields_used') is not False or normal.get('original_model_modified') is not False:
        raise ValueError('Frozen authorized native-v2 allowance required')
    inputs=[normal_contract_path,audit/'contract.json',audit/'summary.json',audit/'candidate.npz',audit/'raw_physical_audit.npz']
    for name,path in [('definition_sha256',P/'docs/plans/2026-11-03-m10-native-normal-acceptance.md'),
                      ('original_model_input_sha256',P/'model_inputs/input_audit.json'),
                      ('evidence_sha256',Path(normal.get('evidence_path','__missing_evidence__')))]:
        if name in normal:
            if digest(path)!=normal[name]:raise ValueError('Native allowance provenance changed: '+name)
            inputs.append(path)
    # Production cannot replace the frozen original-model contract by an
    # unverified synthetic allowance. Manufactured tests have another model.
    store_contract=json.loads((context.store.root/'contract.json').read_text())
    if store_contract.get('model')=='M10 original ANSYS geometry/material/boundary and15deg loading definition':
        if normal_contract_path.resolve()!=DEFAULT_CONTRACT.resolve() or not {'definition_sha256','original_model_input_sha256','evidence_sha256'}.issubset(normal):
            raise ValueError('Original M10 requires its frozen independently verified allowance')
    sha=digest(audit/'candidate.npz')
    if sha!=expected_candidate_sha256 or sha!=identity.get('candidate_sha256') or sha!=report.get('candidate_sha256'):
        raise ValueError('Independent candidate identity differs')
    if report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False or report.get('accepted_steps')!=context.accepted_steps:
        raise ValueError('Complete unaccepted same-parent nonlinear replay required')
    pairs=report.get('geometry',[]);contacts=report.get('contacts',[]);pair_ids=[v['pair'] for v in pairs]
    if not pair_ids or len(set(pair_ids))!=len(pair_ids) or sorted(pair_ids)!=sorted(v['pair'] for v in contacts):raise ValueError('Geometry/contact inventory differs')
    if any(c.get('physics_evaluation_complete') is not True or c.get('failures')!=0 for c in contacts):raise ValueError('Incomplete independent physical contact replay')
    old=context.store.recover()['arrays'];prepared=[];checks=[]
    for row in pairs:
        cid=row['pair']
        if row.get('integration_failures')!=[] or row.get('loaded_lost_keys')!=[]:raise ValueError('Integration failure or loaded support loss requires repair/event endpoint')
        tolerance=float(normal['pairs'][str(cid)]['tolerance_mm'])
        if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Invalid frozen native allowance')
        file=audit/('current_geometry_audit/pair%d_raw.npz'%cid);inputs.append(file)
        with np.load(file) as raw:
            mask=(old['contact_keys'][:,0]==cid)&old['contact_supported']
            current=adapt_current_geometry(raw,old['contact_keys'][mask,1])
            for name in raw.files:np.testing.assert_array_equal(current[name],raw[name])
        mass=current['projected_area_mm2'];gap=current['gap_current_mm'];supported=mass>0
        if gap.shape!=mass.shape or not supported.any() or not np.isfinite(gap[supported]).all():raise ValueError('Finite current supported gaps required')
        maximum=float(np.maximum(-gap[supported],0).max())
        if maximum>tolerance:raise ValueError('Current penetration exceeds the frozen native allowance')
        checks.append(dict(pair=cid,max_penetration_mm=maximum,native_tolerance_mm=tolerance,
            native_tolerance_ratio=maximum/tolerance,legacy_geometry_gate_passed=row.get('geometry_gate_passed')))
        prepared.append((cid,current))
    hashes={str(file):digest(file) for file in inputs};context.verify_parent_unchanged()
    output.mkdir(exist_ok=False);anchor=output/'anchor';anchor.mkdir();geometry=anchor/'current_geometry_audit';geometry.mkdir()
    for name in ['candidate.npz','raw_physical_audit.npz']:shutil.copyfile(audit/name,anchor/name)
    for cid,raw in prepared:np.savez_compressed(geometry/('pair%d_raw.npz'%cid),**raw)
    write_json_atomic(geometry/'summary.json',dict(candidate_sha256=sha,pairs=pairs,
        geometry_preparation_contract=normal['contract_version'],native_geometry_preparation_checks_passed=True,
        current_geometry_gates_passed=True,
        native_geometry_checks=checks,history_events_resolved=False,native_contact_certified=False,
        source_audit_sha256=digest(audit/'summary.json'),**meta))
    result=dict(stage='prepared_actual_increment_anchor',candidate_sha256=sha,audited_source=str(audit),input_sha256=hashes,
        geometry_preparation_contract=normal['contract_version'],native_geometry_preparation_checks=checks,
        native_contact_certified=False,history_events_resolved=False,full15deg_ready=False,FEM_field_labels=False,**meta)
    write_json_atomic(output/'contract.json',result);context.verify_parent_unchanged()
    if any(digest(file)!=h for file,h in hashes.items()):raise ValueError('Immutable independent preparation inputs changed')
    return result
