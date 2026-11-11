import hashlib,json,unittest
import numpy as np
from test_stage_increment_replay import StageIncrementReplayTest
from increment_state_store import IncrementStateStore
from increment_audit_context import IncrementAuditContext
from increment_configuration import increment_metadata


class EquivalentReferenceReplayTests(unittest.TestCase):
    def setUp(self):
        StageIncrementReplayTest.setUp(self)
        from feature_reference_store import prepare_feature_reference_store
        a=self.store.recover()['arrays']
        a['network_parameters']=np.zeros(18);a['nn_base_parameters']=np.zeros(18)
        self.store=IncrementStateStore(self.root/'raw18',dict(model='manufactured'))
        self.parent=self.store.initialize(a,body_ids=[1],geometry_id='g0')
        self.source=IncrementAuditContext(self.store,.03,dict(angle_deg=.03,history=dict(parent_id=self.parent)))
        prepare_feature_reference_store(self.store,self.root/'features42',frequencies=(1,2),hidden=(2,),gauge_count=1,pair_ids=(5,))
        self.target_store=IncrementStateStore(self.root/'features42',dict(model='manufactured'))
        self.target=IncrementAuditContext(self.target_store,.03,dict(angle_deg=.03,history=dict(parent_id=self.target_store.recover()['id'])))
        self.c.update(parameters=np.zeros(42),network_feature_frequencies=np.array([1.,2.]),network_hidden_widths=np.array([2]),network_gauge_count=np.array(1),network_pair_ids=np.array([5]))
        self.nn.update(base_parameters=np.zeros(42),feature_frequencies=np.array([1.,2.]))
        np.savez(self.audit/'candidate.npz',**self.c);np.savez(self.root/'chart.npz',**self.nn)
        sha=hashlib.sha256((self.audit/'candidate.npz').read_bytes()).hexdigest()
        for name in ['contract.json','summary.json']:
            p=self.audit/name;q=json.loads(p.read_text());q.update(increment_metadata(self.source),candidate_sha256=sha);p.write_text(json.dumps(q))
        self.ctx=self.source

    tearDown=StageIncrementReplayTest.tearDown

    def test_proof_checks_actual_arrays_and_exact_zero_feature_lift(self):
        from equivalent_reference_replay import verify_equivalent_reference
        proof=verify_equivalent_reference(self.source,self.target)
        self.assertTrue(proof['all_physical_arrays_identical']);self.assertFalse(proof['physical_accepted'])
        self.replace_target('contact_elastic_slip',(0,0),1.e-9)
        with self.assertRaises(ValueError):verify_equivalent_reference(self.source,self.target)

    def test_same_physics_with_altered_reference_network_is_not_equivalent(self):
        from equivalent_reference_replay import verify_equivalent_reference
        self.replace_target('network_parameters',6,.001)
        with self.assertRaises(ValueError):verify_equivalent_reference(self.source,self.target)

    def replace_target(self,name,index,value):
        old=self.target_store.recover();a={k:v.copy() for k,v in old['arrays'].items()};a[name][index]=value
        cert=json.loads((self.target_store.root/'reference_lift_certificate.json').read_text())
        self.target_store=IncrementStateStore(self.root/'tampered_feature_reference',dict(model='manufactured'))
        parent=self.target_store.initialize(a,body_ids=[1],geometry_id='g0')
        cert.update(feature_reference_id=parent,feature_store=str(self.target_store.root))
        (self.target_store.root/'reference_lift_certificate.json').write_text(json.dumps(cert))
        self.target=IncrementAuditContext(self.target_store,.03,dict(angle_deg=.03,history=dict(parent_id=parent)))

    def test_changed_target_or_certificate_cannot_rebind(self):
        from equivalent_reference_replay import verify_equivalent_reference
        self.target.target_angle_deg=.06
        with self.assertRaises(ValueError):verify_equivalent_reference(self.source,self.target)
        self.target.target_angle_deg=.03
        cert=self.target_store.root/'reference_lift_certificate.json';q=json.loads(cert.read_text());q['source_reference_id']='wrong';cert.write_text(json.dumps(q))
        with self.assertRaises(ValueError):verify_equivalent_reference(self.source,self.target)

    def test_stage_uses_equivalence_proof_without_rewriting_audit_or_accepting(self):
        from stage_increment_replay import stage_increment_replay
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.audit.iterdir() if p.is_file()}
        result=stage_increment_replay(self.audit,self.root/'chart.npz',self.target,self.root/'feature_saved',require_remote_state=False,reference_source_context=self.source)
        trial=self.target_store._load_bundle(result['trial_id'])
        self.assertEqual(trial['parent_id'],self.target.parent_id)
        self.assertEqual(trial['arrays']['network_parameters'].size,42)
        np.testing.assert_array_equal(trial['arrays']['normal_augmented_multiplier_MPa'],[7.,8.,0.])
        self.assertFalse(result['physical_accepted']);self.assertFalse(result['native_history_certified'])
        proof=json.loads((self.root/'feature_saved/source_contract.json').read_text())['reference_equivalence']
        self.assertEqual(proof['source_reference_id'],self.source.parent_id)
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.audit.iterdir() if p.is_file()})
        self.assertEqual(self.store.recover()['id'],self.source.parent_id)
        self.assertEqual(self.target_store.recover()['id'],self.target.parent_id)

    def bound_numeric(self):
        from equivalent_reference_replay import bind_equivalent_reference_result
        numeric=dict(**increment_metadata(self.source),candidate_path=str(self.audit/'candidate.npz'),
            candidate_sha256=hashlib.sha256((self.audit/'candidate.npz').read_bytes()).hexdigest(),
            audit_path=str(self.audit),force_chart_path=str(self.root/'chart.npz'))
        return bind_equivalent_reference_result(self.source,self.target,numeric)

    def test_bound_numeric_cannot_hide_wrong_original_audit_identity(self):
        from equivalent_reference_replay import validate_numeric_replay_reference
        numeric=self.bound_numeric();report=json.loads((self.audit/'summary.json').read_text())
        source,proof=validate_numeric_replay_reference(self.target,numeric,report)
        self.assertEqual(source.parent_id,self.source.parent_id)
        self.assertFalse(proof['physical_accepted'])
        report['history_parent_id']='other'
        with self.assertRaises(ValueError):validate_numeric_replay_reference(self.target,numeric,report)

    def test_real_backend_accepts_only_proved_reference_reuse_and_keeps_failed_gates(self):
        from m10_increment_backend import M10IncrementBackend
        from projected_path_state import REQUIRED_GATES
        numeric=self.bound_numeric()
        def no_training(*a,**k):raise AssertionError('No second numerical solve allowed')
        def independent(ctx,numeric,staged,folder):
            manifest=self.target_store.root/'states'/staged['trial_id']/'manifest.json'
            raw=json.loads(manifest.read_text())
            files=[self.audit/'candidate.npz',self.audit/'summary.json',self.root/'chart.npz',manifest]
            return dict(trial_id=staged['trial_id'],parent_id=ctx.parent_id,contract_sha256=self.target_store.contract_sha256,
                candidate_sha256=numeric['candidate_sha256'],staged_state_sha256=raw['state_sha256'],diagnostic_only=True,
                gates={g:False for g in REQUIRED_GATES},input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        backend=M10IncrementBackend(self.target_store,self.root/'backend',{},np.array([[5,1]]),independent_auditor=independent,
            existing_result_provider=lambda ctx:numeric,numerical_solver=no_training,compute_guard=lambda p:None)
        result=backend(self.target_store.recover(),.03,1)
        self.assertFalse(result['all_gates_passed']);self.assertFalse(result['physical_accepted'])
        self.assertEqual(self.target_store.recover()['id'],self.target.parent_id)


if __name__=='__main__':
    import unittest
    unittest.main()
