import unittest,tempfile,json
from pathlib import Path
import numpy as np
from increment_state_store import IncrementStateStore
from projected_path_state import REQUIRED_GATES
from nonlinear_increment_loop import run_increment_loop


def arrays(value=0.):
    return dict(body1_u=np.full((2,3),value),body1_F=np.eye(3)[None,None],body1_strain=np.zeros((1,1,3,3)),
        contact_keys=np.array([[7,1],[7,2]]),contact_supported=np.array([True,False]),contact_active=np.array([True,False]),
        contact_elastic_slip=np.zeros((2,3)),contact_multipliers_N=np.array([[1.,0,0],[0,0,0]]),network_parameters=np.array([value]))


class IncrementLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.store=IncrementStateStore(self.root/'store',dict(model='manufactured'))
        self.initial=self.store.initialize(arrays(),body_ids=[1],geometry_id='g0');self.calls=[]
    def tearDown(self):self.tmp.cleanup()
    def backend(self,parent,target,attempt):
        self.calls.append((parent['id'],target,attempt))
        trial=self.store.stage(arrays(target),angle_deg=target,body_ids=[1],geometry_id=str(target))
        audit=dict(trial_id=trial,parent_id=parent['id'],contract_sha256=self.store.contract_sha256,diagnostic_only=False,
            gates={g:True for g in REQUIRED_GATES},resolved_events=[],endpoint_geometry_id=str(target))
        path=self.root/('audit%d.json'%len(self.calls));path.write_text(json.dumps(audit))
        return dict(trial_id=trial,audit_path=path)

    def run_loop(self,backend,**kw):
        return run_increment_loop(self.store,backend,self.root/'loop',target_angle=.06,initial_increment=.03,min_increment=.0075,max_attempts=6,**kw)

    def test_commit_uses_new_parent_for_next_real_solve_and_stops_at_target(self):
        r=self.run_loop(self.backend)
        self.assertEqual(r['stage'],'complete');self.assertEqual(self.store.recover()['metadata']['accepted_steps'],2)
        self.assertEqual([v[1] for v in self.calls],[.03,.06]);self.assertNotEqual(self.calls[1][0],self.initial)

    def test_failed_audit_retries_smaller_angle_from_unchanged_parent(self):
        def solve(parent,target,attempt):
            v=self.backend(parent,target,attempt)
            if attempt==1:
                p=v['audit_path'];a=json.loads(p.read_text());a['gates']['equilibrium']=False;p.write_text(json.dumps(a))
            return v
        self.run_loop(solve)
        self.assertEqual(self.calls[1][0],self.initial);self.assertEqual(self.calls[1][1],.015)
        self.assertTrue(list((self.store.root/'rejections').glob('*.json')))

    def test_missing_gate_or_event_evidence_never_commits(self):
        def solve(parent,target,attempt):
            v=self.backend(parent,target,attempt);p=v['audit_path'];a=json.loads(p.read_text());a['gates'].pop('history_transport');p.write_text(json.dumps(a));return v
        r=self.run_loop(solve)
        self.assertEqual(r['stage'],'blocked');self.assertEqual(self.store.recover()['id'],self.initial)
        self.assertEqual(len(self.calls),1)

    def test_unresolved_support_event_requires_endpoint_solve_not_blind_cutback(self):
        def solve(parent,target,attempt):
            self.calls.append((parent['id'],target,attempt));a=arrays(target);a['contact_supported'][1]=True
            trial=self.store.stage(a,angle_deg=target,body_ids=[1],geometry_id=str(target))
            path=self.root/'event_audit.json';path.write_text(json.dumps(dict(trial_id=trial,parent_id=parent['id'],
                contract_sha256=self.store.contract_sha256,diagnostic_only=False,gates={g:True for g in REQUIRED_GATES})))
            return dict(trial_id=trial,audit_path=path)
        r=self.run_loop(solve)
        self.assertEqual(r['stage'],'blocked');self.assertEqual(r['reason'],'event_endpoint_required')
        self.assertEqual(len(self.calls),1);self.assertEqual(self.store.recover()['id'],self.initial)

    def test_backend_event_resolver_commits_actual_smaller_endpoint_then_continues(self):
        from contact_event_endpoint import solve_event_endpoint
        owner=self
        class Backend:
            def __call__(self,parent,target,attempt):
                owner.calls.append((parent['id'],target,attempt));a=arrays(target);a['contact_active'][0]=False;a['contact_multipliers_N'][0]=0
                trial=owner.store.stage(a,angle_deg=target,body_ids=[1],geometry_id=str(target))
                path=owner.root/('eventpath%d.json'%attempt);path.write_text(json.dumps(dict(trial_id=trial,parent_id=parent['id'],
                    contract_sha256=owner.store.contract_sha256,diagnostic_only=False,gates={g:True for g in REQUIRED_GATES})))
                return dict(trial_id=trial,audit_path=path)
            def resolve_event(self,parent,target,trial,events):
                def solver(f):return dict(fraction=f,raw=dict(gap=np.array([0.]),pressure=np.array([0.]),equation=np.array([0.])))
                def auditor(s):return dict(parent_id=parent['id'],state_sha256=s['state_sha256'],gates={g:True for g in REQUIRED_GATES})
                folder=owner.root/'resolved'
                cert=solve_event_endpoint(lambda a:(np.array([0.]),np.array([.5-a])),[True],solver,auditor,folder,
                    parent_id=parent['id'],material_keys=np.array([[7,1]]),gap_tolerance_mm=1e-8,pressure_tolerance_MPa=1e-8)
                endpoint=parent['metadata']['angle_deg']+cert['fraction']*(target-parent['metadata']['angle_deg'])
                a=arrays(endpoint);a['contact_active'][0]=False;a['contact_multipliers_N'][0]=0
                tid=owner.store.stage(a,angle_deg=endpoint,body_ids=[1],geometry_id='resolved-geometry')
                path=folder/'store_audit.json';path.write_text(json.dumps(dict(trial_id=tid,parent_id=parent['id'],contract_sha256=owner.store.contract_sha256,
                    diagnostic_only=False,gates={g:True for g in REQUIRED_GATES},resolved_events=events,endpoint_geometry_id='resolved-geometry',endpoint_state_sha256=cert['state_sha256'])))
                return dict(trial_id=tid,audit_path=path,angle_deg=endpoint,certificate_path=folder/'summary.json')
        result=self.run_loop(Backend())
        self.assertEqual(result['stage'],'complete')
        lines=[json.loads(s) for s in (self.root/'loop/attempts.jsonl').read_text().splitlines()]
        self.assertAlmostEqual(next(v['angle_deg'] for v in lines if v['accepted']),.015,places=9)
        self.assertEqual(self.store.recover()['metadata']['angle_deg'],.06)

    def test_unknown_backend_exception_stops_and_does_not_guess_cutback(self):
        def solve(parent,target,attempt):raise RuntimeError('material history not implemented')
        with self.assertRaisesRegex(RuntimeError,'material history'):self.run_loop(solve)
        self.assertEqual(self.store.recover()['id'],self.initial)
        self.assertEqual(json.loads((self.root/'loop/status.json').read_text())['stage'],'failed')

    def test_restart_reads_committed_head_and_does_not_replay_first_step(self):
        first=self.backend(self.store.recover(),.03,1);self.store.commit(first['trial_id'],first['audit_path']);self.calls=[]
        self.run_loop(self.backend)
        self.assertEqual([v[1] for v in self.calls],[.06]);self.assertEqual(self.store.recover()['metadata']['accepted_steps'],2)

if __name__=='__main__':unittest.main()
