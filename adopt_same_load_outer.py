"""Read the actual current outer-job schema; never restart or accept its work.

The caller supplies real command-matched process IDs, including descendants.
A completed own replay is usable for physical certification/repair, not proof
of convergence or a load step. Failed proposals remain separately identified.
"""
from pathlib import Path
import json,hashlib,zipfile
from increment_configuration import increment_metadata,require_increment_identity
from increment_feature_candidate import load_feature_increment_candidate


class ExistingOuterStillRunning(RuntimeError):pass


def inspect_same_load_outer(context,run,project,*,active_process_ids):
    context.verify_parent_unchanged();run,project=Path(run),Path(project).resolve();live=list(active_process_ids)
    if any(type(v) is not int or v<=0 for v in live) or len(set(live))!=len(live):raise ValueError('Actual unique command-matched owner/descendant PIDs required')
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();owner=json.loads((run/'contract.json').read_text())
    if owner.get('parent_id')!=context.parent_id or owner.get('target_angle_deg')!=context.target_angle_deg:raise ValueError('Existing outer job belongs to a different accepted parent/target')
    initial=owner.get('remaining_total_NN_updates')
    if type(initial) is not int or initial<1:raise ValueError('Original shared update budget required')
    changed=[]
    sources=owner.get('source_sha256',{})
    if not sources:raise ValueError('Frozen outer source inventory required')
    with zipfile.ZipFile(run/'source_snapshot.zip') as z:
        for name,h in sources.items():
            file=(project/name).resolve()
            try:file.relative_to(project)
            except ValueError:raise ValueError('Frozen numerical source outside project')
            if z.namelist().count(name)!=1 or hashlib.sha256(z.read(name)).hexdigest()!=h:raise ValueError('Frozen original outer source archive changed')
            if not file.is_file() or digest(file)!=h:changed.append(name)
    if changed and live:raise ValueError('Live frozen outer source changed: '+repr(changed))
    for f,h in owner.get('input_sha256',{}).items():
        if digest(f)!=h:raise ValueError('Original outer input changed')
    base=dict(**increment_metadata(context),existing_run=str(run),active_process_ids=live,original_shared_updates=initial,
        source_archive_verified=True,postmortem_source_changes=changed,usable_audited_candidate=False,
        physical_accepted=False,load_advancement_enabled=False,full15deg_ready=False,optimizer_restarted=False)
    if live:return dict(stage='waiting_existing_outer_job',**base)
    failures=sorted(run.glob('failure*.json'))
    if failures or not (run/'summary.json').is_file():
        return dict(stage='existing_outer_requires_repair',failure_inputs={str(f):digest(f) for f in failures},**base)
    summary=json.loads((run/'summary.json').read_text());status=json.loads((run/'status.json').read_text())
    terminal={'numeric_contact_target_requires_full_certification','original_optimizer_budget_exhausted',
        'solver_failure_saved_and_independently_replayed','no_optimizer_progress_requires_repair',
        'no_independent_contact_improvement','outer_refresh_safety_ceiling_no_load_acceptance'}
    if summary.get('stage') not in terminal or status.get('stage')!=summary['stage']:raise ValueError('Actual outer owner has not published a matching terminal state')
    remaining,used=summary.get('remaining_updates'),summary.get('actual_optimizer_updates')
    if type(remaining) is not int or type(used) is not int or min(remaining,used)<0 or remaining+used!=initial:raise ValueError('Actual original shared optimizer budget is inconsistent')
    seed=summary.get('retained_seed',{});candidate=Path(seed['candidate_path']);audit=Path(seed['audit_path']);chart=Path(seed['force_chart_path'])
    _,sha=load_feature_increment_candidate(candidate,context)
    if digest(audit/'candidate.npz')!=sha:raise ValueError('Retained seed differs from independently replayed candidate')
    for name in ['summary.json','contract.json']:
        value=json.loads((audit/name).read_text());require_increment_identity(context,value)
        if value.get('candidate_sha256')!=sha:raise ValueError('Independent retained-seed identity mismatch')
        if name=='summary.json' and (value.get('stage')!='complete_nonlinear_audit_unaccepted' or value.get('physical_accepted') is not False):raise ValueError('Complete unaccepted independent retained replay required')
    context.verify_parent_unchanged()
    result=dict(base);result.update(stage='completed_outer_replay_available_unaccepted',usable_audited_candidate=True,
        numerical=dict(stage='complete_m10_increment_numerics_unaccepted',**increment_metadata(context),candidate_path=str(candidate),candidate_sha256=sha,
            audit_path=str(audit),force_chart_path=str(chart),force_chart_sha256=digest(chart),actual_optimizer_updates=used,
            physical_accepted=False,load_advancement_enabled=False,full15deg_ready=False,production_numerical_path=True),
        remaining_original_updates=remaining,outer_terminal_stage=summary['stage'],latest_unretained_proposal=summary.get('latest_rejected_proposal'),
        damping=seed.get('damping'),optimizer_state_matches_final=seed.get('optimizer_parameters_match_saved_final_candidate',False),
        exact_optimizer_trajectory_resumed=False,input_sha256={str(f):digest(f) for f in [run/'contract.json',run/'summary.json',candidate,chart,audit/'summary.json',audit/'contract.json']})
    return result


def completed_outer_provider(context,run,project,*,active_process_ids):
    value=inspect_same_load_outer(context,run,project,active_process_ids=active_process_ids)
    if value['stage']=='waiting_existing_outer_job':raise ExistingOuterStillRunning('Existing numerical owner/audit still running; never start a second solver')
    if not value['usable_audited_candidate']:raise ValueError('Actual outer failure requires same-step repair; no automatic reset')
    return value['numerical']
