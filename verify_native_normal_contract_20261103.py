"""Real M10 v2 loss migration and full derivative preflight, no load commit."""
from pathlib import Path
import json,hashlib,traceback
import numpy as np
import train_joint_current_increment_20261102 as train
from initialize_actual_zero_support_20261102 import initialize,STORE
from increment_state_store import IncrementStateStore
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent;R=train.R
BASE=R/'history_refreshed_solve_20261102_01'
OUT=R/'native_normal_contract_preflight_20261103_01'
CONFIG=P/'acceptance_contracts/m10_native_normal_v2_20261103.json'


def configuration():
    evidence=P/'native_tolerance_read_20261103_01/summary.json';value=json.loads(evidence.read_text())
    if value['stage']!='complete_stored_own_native_tolerance_check' or value['FEM_field_labels'] is not False:raise ValueError('Original own native tolerance evidence incomplete')
    pairs={}
    for row in value['pairs']:
        limits=row['native_positive_range_mm']
        if limits[0]!=limits[1] or limits[0]<=0 or row['relative_difference']>2e-4:raise ValueError('Original native allowance is not uniform/verified for this pair')
        pairs[str(row['pair'])]=dict(tolerance_mm=limits[0],unreported_zero_slots=row['unreported_zero_slots'])
    original=P/'model_inputs/input_audit.json';plan=P/'docs/plans/2026-11-03-m10-native-normal-acceptance.md'
    contract=dict(contract_version='m10-native-normal-v2-2026-11-03',authorization='User explicitly selected keep original ANSYS settings and reconfirm M10 native-compliance acceptance',
        pairs=pairs,reference_fields_used=False,original_model_modified=False,axis_hub_contract_unchanged=True,current_candidate_verified=False,
        original_model_input_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        definition_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        evidence_path=str(evidence),evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        native_primitive_candidate_sha256=value['native_primitive_candidate_sha256'],
        scope='Original program control allowance, not pressure/traction/displacement labels or a current native acceptance certificate')
    CONFIG.parent.mkdir(exist_ok=True)
    if CONFIG.exists():
        saved = json.loads(CONFIG.read_text())
        # The evidence hash and every physical field stay bound after relocation.
        saved['evidence_path'] = contract['evidence_path']
        if saved != contract:
            raise ValueError('Do not overwrite a frozen acceptance version')
    if not CONFIG.exists():write_json_atomic(CONFIG,contract)
    return contract,[str(CONFIG),str(evidence),str(original),str(plan)]


def main():
    contract,paths=configuration();store=IncrementStateStore(STORE,json.loads((STORE/'contract.json').read_text()));parent=store.recover()['id']
    train.BASE=BASE/'joint';train.GLOBAL=BASE/'global';train.HFILE=train.BASE/'Hcurrent.npz'
    train.CAND=BASE/'anchor/candidate.npz';train.CONTROLS=BASE/'controls.json';train.OUT=OUT
    train.FORCE_CHART=R/'joint_native_feasible_gn_20261102_01/frozen_parameterization.npz'
    train.INITIAL_HISTORY_PROVIDER=lambda keys:initialize(store,keys);train.PREFLIGHT_ONLY=True
    def provider(keys):
        try:tol=np.array([contract['pairs'][str(int(k[0]))]['tolerance_mm'] for k in keys])
        except KeyError as error:raise ValueError('No original tolerance for a current pair') from error
        return dict(contract_version=contract['contract_version'],tolerance_mm=tol,input_paths=paths,current_candidate_verified=False,
            scope=contract['scope'],native_primitive_candidate_sha256=contract['native_primitive_candidate_sha256'])
    train.NATIVE_NORMAL_INPUT_PROVIDER=provider
    train.EXTRA_SOURCES=[Path(__file__).name,'initialize_actual_zero_support_20261102.py','initial_support_history.py','accepted_increment_context.py','m10_normal_acceptance.py']
    train.OPERATOR_SCOPE='Approved M10 v2 loss preflight on actual saved response; original physical forces/history unchanged'
    reference=np.load(BASE/'train/checkpoint_final.npz')
    def verify(parameters,value,chart):
        differences={}
        for key,v in value['raw'].items():
            np.testing.assert_allclose(v,reference[key],rtol=1e-12,atol=1e-12,err_msg='Loss migration changed actual '+key)
            differences[key]=float(np.max(abs(v-reference[key]),initial=0.))
        if value['terms']['penetration']!=0.:raise ValueError('Current allowed penetration still receives an artificial zero-gap penalty')
        write_json_atomic(OUT/'native_loss_migration_check.json',dict(actual_raw_field_differences=differences,parent_id=parent,
            native_penetration_penalty=value['terms']['penetration'],FEM_field_labels=False,accepted_steps=0,physical_accepted=False))
    train.INITIAL_STATE_VERIFIER=verify
    train.main(1,constrained=True,resume=BASE/'train/iterates/iterate_00008.npz',equilibrium_reactions=True,native_first_normal=True,gauss_newton=True,feasible_trials=True)
    if store.recover()['id']!=parent:raise ValueError('New loss preflight changed accepted history')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0));raise
