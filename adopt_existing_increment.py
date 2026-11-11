"""Read-only adoption of an existing numerical attempt, never restart/accept it.

Caller supplies real live PIDs already matched to this attempt, not guessed
liveness from old status timestamps. A terminal audit supplies reusable raw
numerical inputs only; rejected trial IDs are never returned as committable.
"""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
from increment_configuration import increment_metadata,require_increment_identity
from increment_candidate_input import load_increment_candidate
from audited_increment_identity import audited_increment_metadata


def _last_complete_record(file):
    if not file.is_file():return None
    raw=file.read_bytes()
    # The writer can be between write() and flush/fsync. Never consume its
    # unfinished last JSONL record or mistake that tail for a new checkpoint.
    if b'\n' not in raw:return None
    lines=raw[:raw.rfind(b'\n')].splitlines()
    return json.loads(lines[-1]) if lines else None


def inspect_existing_attempt(context,run,project,*,active_process_ids):
    run,project=Path(run),Path(project)
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    live=list(active_process_ids)
    if any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in live):raise ValueError('Explicit actual attempt PID inventory required')
    context.verify_parent_unchanged();meta=increment_metadata(context)
    contract=run/'pipeline/contract.json';owner=json.loads(contract.read_text());require_increment_identity(context,owner)
    if owner.get('target_of_this_solve_deg')!=context.target_angle_deg:raise ValueError('Existing attempt targets another actual increment')
    changed=[];archive_verified=False
    for name,sha in owner['source_sha256'].items():
        file=(project/name).resolve()
        try:file.relative_to(project.resolve())
        except ValueError:raise ValueError('Numerical source is outside the actual project: '+name)
        if not file.is_file() or digest(file)!=sha:changed.append(name)
    if changed:
        if live:raise ValueError('Existing live immutable numerical source differs: '+repr(changed))
        with zipfile.ZipFile(run/'pipeline/source_snapshot.zip') as z:
            for name,sha in owner['source_sha256'].items():
                if z.namelist().count(name)!=1 or hashlib.sha256(z.read(name)).hexdigest()!=sha:
                    raise ValueError('Original failed/completed source snapshot does not match its contract')
        archive_verified=True
    status_path=run/'pipeline/status.json';status=json.loads(status_path.read_text())
    row=_last_complete_record(run/'train/loss.jsonl');recovery=None
    if row is not None:
        file=Path(row['raw_path']);data,sha=load_increment_candidate(file,context)
        if sha!=row['raw_sha256']:raise ValueError('Existing immutable optimizer checkpoint changed')
        recovery=dict(raw_path=str(file),raw_sha256=sha,local_update=row['local_update'])
    base=dict(**meta,existing_run=str(run),pipeline_contract_sha256=digest(contract),
        recovery_checkpoint=recovery,active_process_ids=live,usable_audited_candidate=False,
        optimizer_restarted=False,physical_accepted=False,load_advancement_enabled=False,
        rejected_trial_reused=False,full15deg_ready=False,postmortem_source_changes=changed,
        original_source_archive_verified=archive_verified)
    failures=sorted((run/'pipeline').glob('failure*.json'))+list((run/'train').glob('failure.json'))
    if live:
        return dict(stage='waiting_existing_increment',existing_phase=status.get('stage'),
            saved_failure_paths=[str(p) for p in failures],**base)
    if failures:
        return dict(stage='failed_existing_increment_repair_required',
            failure_inputs={str(p):digest(p) for p in failures},**base)
    if status.get('stage')!='complete_fixed_first_increment_solve_unaccepted':
        return dict(stage='orphaned_existing_increment_repair_required',existing_phase=status.get('stage'),**base)
    train_contract=run/'train/contract.json';training=json.loads(train_contract.read_text())
    if training.get('angle_deg')!=context.target_angle_deg or training.get('accepted_steps')!=context.accepted_steps or training.get('history',{}).get('parent_id')!=context.parent_id:
        raise ValueError('Existing neural solve used another accepted history/target')
    summary_path=run/'train/summary.json';trained=json.loads(summary_path.read_text())
    if trained.get('stage')!='complete_local_proposal_requires_nonlinear_audit' or not recovery or trained.get('local_updates')!=recovery['local_update']:
        raise ValueError('Completed actual optimizer checkpoint is missing or inconsistent')
    proposal=Path(trained['proposal_path'])
    if digest(proposal)!=recovery['raw_sha256']:raise ValueError('Completed proposal differs from its last immutable iterate')
    audit=run/'audit';identity_path=audit/'contract.json';audit_summary=audit/'summary.json'
    identity=json.loads(identity_path.read_text());audited_increment_metadata(context,identity)
    report=json.loads(audit_summary.read_text());candidate=audit/'candidate.npz';data,sha=load_increment_candidate(candidate,context)
    if sha!=recovery['raw_sha256'] or identity.get('candidate_sha256')!=sha or report.get('candidate_sha256')!=sha:
        raise ValueError('Completed physical replay differs from the actual optimized proposal')
    if report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False:
        raise ValueError('Complete unaccepted independent physical replay required')
    chart=run/'train/frozen_parameterization.npz'
    with np.load(chart,allow_pickle=False) as raw:
        required=dict(base_parameters=np.shape(data['parameters']),base_output=(len(data['contact_keys']),3),
            base_reference_mass_mm2=(len(data['contact_keys']),),pressure_root=(len(data['contact_keys']),),
            tangent_base=(len(data['contact_keys']),2),root_gain_sqrt_MPa=(len(data['contact_keys']),))
        if any(name not in raw or raw[name].shape!=shape or not np.isfinite(raw[name]).all() for name,shape in required.items()):raise ValueError('Complete matching immutable neural force chart required')
    context.verify_parent_unchanged()
    base['usable_audited_candidate']=True
    return dict(stage='existing_increment_numerical_result_adoptable_unaccepted',candidate_path=str(candidate),candidate_sha256=sha,
        force_chart_path=str(chart),audit_path=str(audit),
        input_sha256={str(f):digest(f) for f in [contract,status_path,train_contract,summary_path,proposal,identity_path,audit_summary,candidate,chart]},**base)
