"""Audited load controller over the existing complete-state store.

The backend supplies actual solve/research/history/audit, not booleans generated
by this controller. A backend exception stops; only an evaluated rejected trial
causes cutback. No unaccepted material state is passed to the next increment.
The numerical M10 cross-step backend is separately required.
"""
from pathlib import Path
from contextlib import contextmanager
import json,os,time,math,hashlib
from atomic_status import write_json_atomic
from projected_path_state import REQUIRED_GATES,TransitionRequired

PATH_GATES=frozenset(['history_transport','native_contact_contract','finite_MPC','EAS_stress_recovery'])


@contextmanager
def _exclusive(path):
    with path.open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def run_increment_loop(store,solve_and_audit,output,*,target_angle,initial_increment,min_increment,max_attempts):
    if not all(math.isfinite(v) for v in [target_angle,initial_increment,min_increment]) or not 0<target_angle<=15 or not 0<min_increment<=initial_increment or isinstance(max_attempts,bool) or not isinstance(max_attempts,int) or max_attempts<1:
        raise ValueError('Invalid increment-loop controls')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);start=time.time()
    def state(stage,**more):
        current=store.recover()
        result=dict(stage=stage,accepted_steps=current['metadata']['accepted_steps'],angle_deg=current['metadata']['angle_deg'],
            accepted_state_id=current['id'],target_angle_deg=target_angle,elapsed=time.time()-start,**more)
        write_json_atomic(output/'status.json',result);return result
    def record(row):
        with (output/'attempts.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    with _exclusive(output/'run.lock'):
        increment=initial_increment
        try:
            for attempt in range(1,max_attempts+1):
                parent=store.recover();angle=parent['metadata']['angle_deg']
                if angle>=target_angle:return state('complete',attempts=attempt-1)
                target=min(target_angle,angle+increment)
                if not target>angle:raise ValueError('Increment cannot advance floating-point angle')
                state('solving',attempt=attempt,trial_angle_deg=target,parent_id=parent['id'])
                trial=solve_and_audit(parent,target,attempt)
                if store.recover()['id']!=parent['id']:raise ValueError('Backend mutated accepted HEAD during trial solve')
                trial_id=trial['trial_id'];bundle=store._load_bundle(trial_id)
                if bundle['parent_id']!=parent['id'] or bundle['metadata']['angle_deg']!=target:
                    raise ValueError('Backend returned wrong parent or load angle')
                state('independent_acceptance',attempt=attempt,trial_id=trial_id)
                audit=json.loads(Path(trial['audit_path']).read_text())
                gates=audit.get('gates',{})
                missing=sorted(g for g in REQUIRED_GATES if g not in gates)
                path_failed=sorted(g for g in PATH_GATES if gates.get(g) is not True)
                if missing or path_failed or audit.get('diagnostic_only') is not False:
                    reason='missing_or_uncertified_path_evidence'
                    store.reject(trial_id,reason)
                    record(dict(attempt=attempt,parent_id=parent['id'],trial_id=trial_id,angle_deg=target,accepted=False,reason=reason,
                        missing_gates=missing,path_failed=path_failed))
                    return state('blocked',attempts=attempt,reason=reason,missing_gates=missing,path_failed=path_failed)
                # Commit itself validates exact audit identity, every original
                # gate, event endpoints and complete material/NN state.
                try:store.commit(trial_id,trial['audit_path'])
                except TransitionRequired as error:
                    store.reject(trial_id,str(error))
                    record(dict(attempt=attempt,parent_id=parent['id'],trial_id=trial_id,angle_deg=target,accepted=False,reason='event_endpoint_required',events=error.events))
                    resolver=getattr(solve_and_audit,'resolve_event',None)
                    if not callable(resolver):return state('blocked',attempts=attempt,reason='event_endpoint_required',events=error.events)
                    state('solving_event_endpoint',attempt=attempt,events=error.events,requested_angle_deg=target)
                    resolved=resolver(parent,target,trial,error.events)
                    if store.recover()['id']!=parent['id']:raise ValueError('Event solver mutated accepted HEAD')
                    certificate_path=Path(resolved['certificate_path']);cert=json.loads(certificate_path.read_text())
                    endpoint_angle=resolved['angle_deg'];fraction=cert.get('fraction')
                    if cert.get('stage')!='numerical_endpoint_audited' or cert.get('parent_id')!=parent['id'] or cert.get('normal_state_solved') is not True:
                        raise ValueError('Missing independent numerical event endpoint certificate')
                    if not isinstance(fraction,(float,int)) or isinstance(fraction,bool) or not math.isfinite(fraction) or not 0<=fraction<=1:raise ValueError('Invalid event fraction')
                    expected=angle+fraction*(target-angle)
                    if not math.isfinite(endpoint_angle) or abs(endpoint_angle-expected)>1e-10:raise ValueError('Endpoint angle differs from solved root')
                    raw_file=certificate_path.parent/'raw_endpoint.npz'
                    if hashlib.sha256(raw_file.read_bytes()).hexdigest()!=cert['state_sha256']:raise ValueError('Solved endpoint raw fields changed')
                    canonical=lambda events:sorted((int(v['pair']),int(v['node']),v['kind']) for v in events)
                    if canonical(cert['events'])!=canonical(error.events):raise ValueError('Endpoint does not resolve exactly the detected events')
                    if not endpoint_angle>angle:return state('blocked',attempts=attempt,reason='zero_angle_event_requires_branch_initialization',certificate_path=str(certificate_path))
                    if endpoint_angle>target:raise ValueError('Endpoint overshoots requested load')
                    trial_id=resolved['trial_id'];bundle=store._load_bundle(trial_id)
                    endpoint_audit=json.loads(Path(resolved['audit_path']).read_text())
                    if bundle['parent_id']!=parent['id'] or bundle['metadata']['angle_deg']!=endpoint_angle or endpoint_audit.get('endpoint_state_sha256')!=cert['state_sha256']:
                        raise ValueError('Complete-state event audit not tied to the solved endpoint')
                    store.commit(trial_id,resolved['audit_path']);target=endpoint_angle
                except ValueError as error:
                    store.reject(trial_id,str(error))
                    if store.recover()['id']!=parent['id']:raise RuntimeError('Rejected increment changed HEAD')
                    record(dict(attempt=attempt,parent_id=parent['id'],trial_id=trial_id,angle_deg=target,accepted=False,reason=str(error)))
                    if increment/2<min_increment:return state('stopped',attempts=attempt,reason='minimum_increment_after_failed_audit',last_rejection=str(error))
                    increment/=2
                    continue
                record(dict(attempt=attempt,parent_id=parent['id'],trial_id=trial_id,angle_deg=target,accepted=True))
                if store.recover()['metadata']['angle_deg']>=target_angle:return state('complete',attempts=attempt)
            return state('stopped',attempts=max_attempts,reason='finite_attempt_budget')
        except Exception as error:
            state('failed',error=repr(error));raise
