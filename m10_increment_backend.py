"""M10 numerical-result -> complete-state -> independent-audit adapter.

The supplied independent auditor must actually evaluate every frozen gate;
there is deliberately no default that invents native/history certification.
The separate numerical event solver is also mandatory before resolving events.
Only nonlinear_increment_loop/IncrementStateStore may accept a load.
"""
from pathlib import Path
import hashlib,json,itertools,traceback
import numpy as np
from increment_audit_context import IncrementAuditContext
from increment_configuration import increment_metadata,require_increment_identity
from increment_feature_candidate import load_feature_increment_candidate as load_increment_candidate
from projected_path_state import REQUIRED_GATES
from stage_increment_replay import stage_increment_replay
from m10_increment_numerics import solve_increment_numerics
from m10_compute_ownership import assert_m10_compute_available
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent


class M10IncrementBackend:
    def __init__(self,store,output,settings,selected_area_keys,*,independent_auditor,
                 existing_result_provider=None,event_solver=None,max_optimizer_updates=1000,
                 numerical_solver=solve_increment_numerics,compute_guard=assert_m10_compute_available):
        if not callable(independent_auditor):raise ValueError('Real independent physical/path auditor required; no automatic native gates')
        if existing_result_provider is not None and not callable(existing_result_provider):raise ValueError('Explicit completed-result provider required')
        if event_solver is not None and not callable(event_solver):raise ValueError('Actual numerical event solver required')
        if isinstance(max_optimizer_updates,bool) or not isinstance(max_optimizer_updates,int) or max_optimizer_updates<1:raise ValueError('Original positive numerical safety ceiling required')
        self.store=store;self.root=Path(output);self.root.mkdir(parents=True,exist_ok=True)
        self.settings=settings;self.keys=np.asarray(selected_area_keys);self.auditor=independent_auditor
        self.existing=existing_result_provider;self.event_solver=event_solver;self.max_updates=max_optimizer_updates
        self.numerical=numerical_solver;self.compute_guard=compute_guard

    def _folder(self):
        for index in itertools.count(1):
            folder=self.root/('attempt_%06d'%index)
            try:folder.mkdir()
            except FileExistsError:continue
            return folder

    def _context(self,parent,target):
        if self.store.recover()['id']!=parent['id']:raise ValueError('Actual accepted parent changed before backend solve')
        return IncrementAuditContext(self.store,target,dict(angle_deg=target,history=dict(parent_id=parent['id'])))

    def __call__(self,parent,target,attempt):return self.solve_and_audit(parent,target,attempt)

    def solve_and_audit(self,parent,target,attempt):
        self.compute_guard(P);context=self._context(parent,target);meta=increment_metadata(context)
        folder=self._folder();staged=None
        write_json_atomic(folder/'contract.json',dict(**meta,caller_attempt=attempt,store_contract_sha256=self.store.contract_sha256,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),FEM_field_labels=False,physical_acceptance_enabled=False))
        try:
            numeric=None if self.existing is None else self.existing(context)
            if numeric is None:
                numeric=self.numerical(context,folder/'numerical',self.settings,self.keys,max_updates=self.max_updates)
            # A completed own audit can be adopted without launching another
            # optimizer. Its arrays/history are still independently checked.
            require_increment_identity(context,numeric)
            candidate=Path(numeric['candidate_path']);audit=Path(numeric['audit_path']);chart=Path(numeric['force_chart_path'])
            _,sha=load_increment_candidate(candidate,context)
            if sha!=numeric.get('candidate_sha256') or hashlib.sha256((audit/'candidate.npz').read_bytes()).hexdigest()!=sha:
                raise ValueError('Numerical result and independent raw audit differ')
            report=json.loads((audit/'summary.json').read_text())
            from equivalent_reference_replay import validate_numeric_replay_reference
            reference_source,_=validate_numeric_replay_reference(context,numeric,report)
            if report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('candidate_sha256')!=sha or report.get('physical_accepted') is not False:
                raise ValueError('Completed same-parent independent raw audit required for staging')
            staged=stage_increment_replay(audit,chart,context,folder/'complete_state',require_remote_state=3 in context.body_ids,
                reference_source_context=reference_source)
            manifest=self.store.root/'states'/staged['trial_id']/'manifest.json';state=json.loads(manifest.read_text())
            value=self.auditor(context,numeric,staged,folder)
            # Serialize a private finite snapshot; the auditor cannot mutate
            # its returned object after it was checked and before it is saved.
            value=json.loads(json.dumps(value,allow_nan=False))
            expected=dict(trial_id=staged['trial_id'],parent_id=context.parent_id,contract_sha256=self.store.contract_sha256,
                candidate_sha256=sha,staged_state_sha256=state['state_sha256'])
            if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Independent acceptance audit identity/history differs')
            gates=value.get('gates',{})
            if set(gates)!=set(REQUIRED_GATES) or any(type(v) is not bool for v in gates.values()) or type(value.get('diagnostic_only')) is not bool:
                raise ValueError('Every frozen gate must have an explicit independently evaluated boolean')
            inputs=value.get('input_sha256',{})
            mandatory=[candidate,audit/'summary.json',chart,manifest]
            if any(str(f) not in inputs for f in mandatory):raise ValueError('Audit must bind raw candidate/replay/NN chart and staged material state')
            for f,h in inputs.items():
                if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError('Independent audit evidence changed')
            for gate,passed in gates.items():
                evidence=value.get('evidence_by_gate',{}).get(gate,[])
                if passed and (not evidence or any(f not in inputs for f in evidence)):
                    raise ValueError('Passed gate requires its actual hashed evidence: '+gate)
            context.verify_parent_unchanged();path=folder/'independent_acceptance.json';write_json_atomic(path,value)
            result=dict(stage='m10_numerical_trial_staged_and_audited_unaccepted',trial_id=staged['trial_id'],audit_path=str(path),
                numerical_audit_path=str(audit),**meta,physical_accepted=False,load_advancement_enabled=False,
                all_gates_passed=all(gates.values()) and value['diagnostic_only'] is False)
            write_json_atomic(folder/'summary.json',result);return result
        except Exception:
            error=traceback.format_exc()
            if staged is not None:self.store.reject(staged['trial_id'],'Backend/audit failed; raw state retained, no load advancement')
            write_json_atomic(folder/'failure.json',dict(error=error,**meta,physical_accepted=False,load_advancement_enabled=False));raise

    def resolve_event(self,parent,target,trial,events):
        if self.event_solver is None:raise ValueError('Actual M10 normal/support event solver and initial-branch evidence remain required')
        self.compute_guard(P);context=self._context(parent,target);meta=increment_metadata(context);folder=self._folder()
        try:
            result=self.event_solver(parent,target,trial,events,folder)
            context.verify_parent_unchanged()
            certificate=json.loads(Path(result['certificate_path']).read_text())
            if certificate.get('stage')!='numerical_endpoint_audited' or certificate.get('parent_id')!=parent['id'] or certificate.get('normal_state_solved') is not True:
                raise ValueError('Numerical event solver did not produce an independent solved certificate')
            # The strict controller also verifies root fraction, raw endpoint
            # SHA, exact events, target angle and complete-state physical gates.
            return result
        except Exception:
            write_json_atomic(folder/'failure.json',dict(error=traceback.format_exc(),**meta,physical_accepted=False,load_advancement_enabled=False));raise
