import unittest,json,hashlib
from pathlib import Path
import numpy as np
import test_stage_increment_replay as fixtures
from increment_configuration import increment_metadata
from stage_increment_replay import stage_increment_replay


class M10PhysicalReadinessTest(unittest.TestCase):
    def setUp(self):
        fixtures.StageIncrementReplayTest.setUp(self)
        report=json.loads((self.audit/'summary.json').read_text());report['bodies']=[dict(body=1,nonlinear_equilibrium_relative=.001)]
        report['geometry']=[dict(pair=5,integration_failures=[])];(self.audit/'summary.json').write_text(json.dumps(report))
        (self.audit/'current_geometry_audit').mkdir()
        np.savez(self.audit/'current_geometry_audit/pair5_raw.npz',source_node_ids=np.array([1,2]),projected_area_mm2=np.ones(2),gap_current_mm=np.zeros(2))
        force=np.array([1.,0,0,2.,0,0]);np.savez(self.audit/'raw_physical_audit.npz',body1_contact_force_N=force,body1_equation_N=.001*force)
        raw=dict(np.load(self.audit/'pair5/contact_raw.npz'));raw['friction_residual_MPa']=np.array([[.1,0],[0,.2]])
        np.savez(self.audit/'pair5/contact_raw.npz',**raw)
        (self.audit/'current_controls.json').write_text(json.dumps({'5':dict(kn=1000.,kt_lower=100.,slto=.01)}))
        self.nn.update(pressure_MPa=np.ones(2)*10.,tangent_MPa=np.ones(2));np.savez(self.root/'chart.npz',**self.nn)
        self.numeric=dict(**increment_metadata(self.ctx),candidate_path=str(self.audit/'candidate.npz'),audit_path=str(self.audit),
            force_chart_path=str(self.root/'chart.npz'),candidate_sha256=hashlib.sha256((self.audit/'candidate.npz').read_bytes()).hexdigest())
        self.staged=stage_increment_replay(self.audit,self.root/'chart.npz',self.ctx,self.root/'staged',require_remote_state=False)
    tearDown=fixtures.StageIncrementReplayTest.tearDown
    def audit(self):pass
    def read(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec('m10_physical_readiness'),'Evaluate actual independent fields without inventing native gates')
        from m10_physical_readiness import audit_m10_physical_readiness
        return audit_m10_physical_readiness(self.ctx,self.numeric,self.staged,self.root/'assessment')
    def test_actual_rms_uses_staged_frozen_scales_and_does_not_certify_unknown_native_state(self):
        value=self.read();metrics=json.loads((self.root/'assessment/physical_readiness/metrics.json').read_text())
        self.assertAlmostEqual(metrics['pairs'][0]['normal_relative_RMS'],.6)
        self.assertAlmostEqual(metrics['pairs'][0]['friction_relative_RMS'],np.sqrt(.025))
        self.assertTrue(value['gates']['equilibrium']);self.assertFalse(value['gates']['interface_traction'])
        self.assertFalse(value['gates']['native_contact_contract']);self.assertTrue(value['diagnostic_only'])
        self.assertEqual(self.store.recover()['id'],self.parent)
    def test_scale_cannot_be_enlarged_after_the_actual_state_was_staged(self):
        self.nn['pressure_MPa']*=1000.;np.savez(self.root/'chart.npz',**self.nn)
        with self.assertRaises(ValueError):self.read()
        self.assertEqual(self.store.recover()['id'],self.parent)


if __name__=='__main__':unittest.main()
