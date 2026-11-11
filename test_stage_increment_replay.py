import unittest,tempfile,json,hashlib
from pathlib import Path
import numpy as np
import test_complete_state_bundle as bundle_fixtures
from complete_state_bundle import complete_increment_arrays
from increment_state_store import IncrementStateStore
from increment_audit_context import IncrementAuditContext
from increment_configuration import increment_metadata
from stage_increment_replay import stage_increment_replay


class StageIncrementReplayTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.c,self.h,self.nn=bundle_fixtures.CompleteStateBundleTests().data()
        self.c['multipliers_N']=self.c['original_multipliers_N'][self.c['original_supported_mask']].copy()
        a=complete_increment_arrays(self.c,self.h,np.zeros((3,3)),self.nn);a['normal_augmented_multiplier_MPa']=np.array([7.,8.,0.])
        self.store=IncrementStateStore(self.root/'store',dict(model='manufactured'));self.parent=self.store.initialize(a,body_ids=[1],geometry_id='g0')
        self.ctx=IncrementAuditContext(self.store,.03,dict(angle_deg=.03,history=dict(parent_id=self.parent)))
        self.audit=self.root/'audit';self.audit.mkdir();(self.audit/'body_1').mkdir();(self.audit/'pair5').mkdir()
        np.savez(self.audit/'candidate.npz',**self.c);np.savez(self.root/'chart.npz',**self.nn)
        sha=hashlib.sha256((self.audit/'candidate.npz').read_bytes()).hexdigest();meta=increment_metadata(self.ctx)
        (self.audit/'contract.json').write_text(json.dumps(dict(candidate_sha256=sha,**meta)))
        (self.audit/'summary.json').write_text(json.dumps(dict(stage='complete_nonlinear_audit_unaccepted',candidate_sha256=sha,
            physical_accepted=False,contacts=[dict(pair=5,physics_evaluation_complete=True,failures=0)],**meta)))
        file=self.audit/'body_1/chunk_000000_000001.npz';self.F=np.eye(3)[None,None].copy();self.F[0,0,0,0]=1.001
        np.savez(file,candidate_F=self.F,candidate_strain=np.ones_like(self.F)*.001)
        (file.parent/'chunk_hashes.json').write_text(json.dumps({file.name:hashlib.sha256(file.read_bytes()).hexdigest()}))
        np.savez(self.audit/'pair5/contact_raw.npz',node_ids=np.array([1,2]),mass=np.ones(2),coefficient_MPa=self.c['original_multipliers_N'][:2],
            candidate_elastic_global_mm=np.array([[.001,0,0],[0,.002,0]]),normal_multiplier_history_MPa=np.array([7.,8.]))
    def tearDown(self):self.tmp.cleanup()
    def stage(self):return stage_increment_replay(self.audit,self.root/'chart.npz',self.ctx,self.root/'saved',require_remote_state=False)
    def test_complete_trial_retains_actual_memory_without_advancing_head(self):
        result=self.stage();trial=self.store._load_bundle(result['trial_id'])
        self.assertEqual(trial['parent_id'],self.parent);self.assertEqual(trial['metadata']['angle_deg'],.03)
        np.testing.assert_array_equal(trial['arrays']['normal_augmented_multiplier_MPa'],[7,8,0])
        np.testing.assert_array_equal(trial['arrays']['body1_F'],self.F)
        np.testing.assert_array_equal(trial['arrays']['contact_elastic_slip'],[[.001,0,0],[0,.002,0],[0,0,0]])
        self.assertEqual(self.store.recover()['id'],self.parent);self.assertFalse(result['native_history_certified'])
    def test_modified_bulk_chunk_cannot_be_saved_as_audited_history(self):
        with (self.audit/'body_1/chunk_000000_000001.npz').open('ab') as f:f.write(b'changed')
        with self.assertRaises(ValueError):self.stage()
        self.assertEqual(self.store.recover()['id'],self.parent)
    def test_missing_remote_or_changed_normal_input_is_rejected(self):
        with self.assertRaises(ValueError):stage_increment_replay(self.audit,self.root/'chart.npz',self.ctx,self.root/'remote_missing')
        raw=dict(np.load(self.audit/'pair5/contact_raw.npz'));raw['normal_multiplier_history_MPa'][0]=0.
        np.savez(self.audit/'pair5/contact_raw.npz',**raw)
        with self.assertRaises(ValueError):self.stage()


if __name__=='__main__':unittest.main()
