import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import unittest,numpy as np
from scipy import sparse
from finite_constrained_correction import ConstrainedCorrection
from frozen_joint_response import FrozenJointResponse
from joint_interface_problem import JointInterfaceProblem,InfeasibleJointTrial,monotone_descent


class JointInterfaceProblemTests(unittest.TestCase):
    def setUp(self):
        K=np.diag([10.,12.,14.,16.,18.]);K[1,2]=.4;K[2,1]=-.1
        C=np.array([[0.,0,0,1,0],[0.,0,0,0,1.]])
        self.op=ConstrainedCorrection(K,C)
        B=np.zeros((5,6));B[0,0]=1;B[1,3]=1;B[2,1]=1;B[2,4]=-.5
        H=np.zeros((8,5));H[0,0]=.01;H[1,1]=.01;H[2,2]=.001;H[4,2]=-.002;H[6,0]=.1;H[7,1]=-.1
        self.response=FrozenJointResponse(self.op,B,H,[2.,-.01,.02,3.,-.02,.01],np.zeros(5),
            [-1e-5,-2e-5,.00001,0.,-.00001,.00002,1.,1.],[100.,.2],physical_constraints=1)
        self.params=np.random.default_rng(6).normal(size=18)*.02;self.params[-1]=0.
        self.controls=dict(mu=.15,kn=np.array([1e4,1e4]),kt_floor=np.array([100.,100.]),slto=np.array([.01,.01]))
    def tearDown(self):self.op.close()
    def problem(self):
        return JointInterfaceProblem(self.response,[np.array([[0.,0,0],[1.,0,0]])],self.params,
            [5,5],self.controls,np.zeros((2,2)),hidden=(2,),displacement_radius_mm=.1)

    def native_problem(self,tolerance=None):
        return JointInterfaceProblem(self.response,[np.array([[0.,0,0],[1.,0,0]])],self.params,
            [5,5],self.controls,np.zeros((2,2)),hidden=(2,),displacement_radius_mm=.1,
            normal_model='augmented_lagrange',normal_multiplier_history=np.zeros(2),native_penetration_tolerance_mm=tolerance)

    def test_native_allowance_penalizes_only_excess_and_keeps_actual_fields(self):
        legacy=self.native_problem();native=self.native_problem([1e-4,2e-4]);a=legacy.evaluate(self.params);b=native.evaluate(self.params)
        self.assertGreater(a['terms']['penetration'],0.);self.assertEqual(b['terms']['penetration'],0.)
        for key in a['raw']:np.testing.assert_array_equal(a['raw'][key],b['raw'][key])
        for term in ['normal','friction','retained_reaction']:self.assertAlmostEqual(a['terms'][term],b['terms'][term],places=14)

    def test_native_allowance_gradient_keeps_both_gap_and_body_chain(self):
        p=self.native_problem([5e-6,5e-6]);x=self.params+np.random.default_rng(7).normal(size=18)*1e-5
        v=p.evaluate(x);d=np.random.default_rng(8).normal(size=18);d/=np.linalg.norm(d);eps=1e-7
        fd=(p.evaluate(x+eps*d)['loss']-p.evaluate(x-eps*d)['loss'])/(2*eps)
        self.assertAlmostEqual(fd,float(v['gradient']@d),places=5)

    def test_loss_contract_migration_must_be_explicit_and_preserves_original_force_chart(self):
        legacy=self.native_problem();chart=legacy.force_chart();native=self.native_problem([1e-4,2e-4])
        with self.assertRaises(ValueError):native.restore_force_chart(chart,gauge_origin=np.zeros(1))
        native.restore_force_chart(chart,gauge_origin=np.zeros(1),allow_loss_contract_migration=True)
        np.testing.assert_array_equal(native.force_chart()['native_penetration_tolerance_mm'],[1e-4,2e-4])
        np.testing.assert_allclose(native.evaluate(self.params)['raw']['multipliers_N'],legacy.evaluate(self.params)['raw']['multipliers_N'],atol=1e-14)
        wrong=native.force_chart();wrong['native_penetration_tolerance_mm']=np.array([.1,.1])
        with self.assertRaises(ValueError):native.restore_force_chart(wrong,gauge_origin=np.zeros(1))

    def test_native_allowance_rejects_guessed_nonpositive_or_wrong_size(self):
        for tolerance in [[0.,1.],[-1.,1.],[1e-4],[np.nan,1.]]:
            with self.assertRaises(ValueError):self.native_problem(tolerance)

    def test_warm_start_preserves_all_forces_and_constitutive_variables(self):
        p=self.problem();v=p.evaluate(self.params)
        np.testing.assert_allclose(v['raw']['multipliers_N'].ravel(),self.response.lam0,atol=1e-13)
        np.testing.assert_allclose(v['raw']['kinematics'],self.response.h0,atol=1e-14)
        self.assertGreater(v['terms']['retained_reaction'],0.)
        self.assertEqual(v['raw']['reactions'][0],100.)

    def test_actual_loss_gradient_with_mass_and_retained_reactions(self):
        p=self.problem();x=self.params+np.random.default_rng(7).normal(size=18)*1e-5
        v=p.evaluate(x);d=np.random.default_rng(8).normal(size=18);d/=np.linalg.norm(d);eps=1e-7
        fd=(p.evaluate(x+eps*d)['loss']-p.evaluate(x-eps*d)['loss'])/(2*eps)
        self.assertAlmostEqual(fd,float(v['gradient']@d),places=5)

    def test_no_penalty_on_original_physical_reaction(self):
        p=self.problem();a=p.evaluate(self.params)['loss'];self.response.r0[0]*=1000
        self.assertAlmostEqual(a,p.evaluate(self.params)['loss'],places=12)

    def test_component_gradients_sum_to_the_unchanged_full_objective(self):
        p=self.problem();x=self.params+np.random.default_rng(91).normal(size=18)*1e-5
        full=p.evaluate(x);parts=[]
        names=['normal','friction','penetration','retained_reaction']
        for name in names:
            part=p.evaluate(x,term_weights={k:float(k==name) for k in names})
            self.assertAlmostEqual(part['loss'],full['terms'][name],places=12);parts.append(part['gradient'])
        np.testing.assert_allclose(np.sum(parts,axis=0),full['gradient'],rtol=1e-10,atol=1e-10)
        self.assertAlmostEqual(p.evaluate(x)['loss'],full['loss'],places=12)

    def test_diagnostic_weights_must_be_explicit_complete_finite_and_nonnegative(self):
        p=self.problem()
        for weights in [{'normal':1.},dict(normal=1.,friction=-1.,penetration=1.,retained_reaction=1.),
                        dict(normal=1.,friction=np.nan,penetration=1.,retained_reaction=1.)]:
            with self.assertRaises(ValueError):p.evaluate(self.params,term_weights=weights)

    def test_local_parameter_updates_decrease_objective_without_commit(self):
        p=self.problem();result=monotone_descent(p.evaluate,self.params,max_updates=5,parameter_radius=.02)
        self.assertGreater(result['updates'],0)
        self.assertLess(result['evaluation']['loss'],p.evaluate(self.params)['loss'])
        self.assertFalse(result['physical_accepted']);self.assertEqual(result['accepted_load_steps'],0)

    def test_invalid_mass_and_large_displacement_are_raw_rejected(self):
        p=self.problem();self.response.h0[-1]=-1
        with self.assertRaises(InfeasibleJointTrial) as ctx:p.evaluate(self.params)
        self.assertEqual(ctx.exception.raw['kinematics'][-1],-1)
        self.response.h0[-1]=1;p.displacement_radius_mm=1e-12
        x=self.params.copy();x[-1]=1.
        with self.assertRaises(InfeasibleJointTrial):p.evaluate(x)

    def test_outer_nn_trial_checks_body_radius_before_fragile_selected_search(self):
        from nonlinear_kinematic_rows import NonlinearKinematicRowsResponse
        p=self.problem();calls=[]
        def search(u):
            calls.append(1);raise ValueError('must not reach out-of-radius geometry')
        p.response=NonlinearKinematicRowsResponse(p.response,[6],search);p.displacement_radius_mm=1e-12
        x=self.params.copy();x[-1]=1.
        with self.assertRaises(InfeasibleJointTrial) as caught:p.evaluate(x)
        self.assertEqual(str(caught.exception),'outer_displacement_trust_region')
        self.assertEqual(calls,[])

    def test_outer_nn_typed_support_event_is_rejected_but_not_hidden(self):
        from nonlinear_kinematic_rows import NonlinearKinematicRowsResponse
        from current_selected_area import SelectedAreaSupportEvent
        p=self.problem()
        def search(u):raise SelectedAreaSupportEvent('unresolved support')
        p.response=NonlinearKinematicRowsResponse(p.response,[6],search)
        with self.assertRaises(InfeasibleJointTrial) as caught:p.evaluate(self.params)
        self.assertIn('support_event_requires_research',str(caught.exception))
        np.testing.assert_allclose(caught.exception.raw['multipliers_N'].ravel(),self.response.lam0)

    def test_refreshed_anchor_preserves_original_force_chart_and_recenters_gauge(self):
        original=self.problem();x=self.params.copy();x[0]+=.0001;x[-1]=.02
        current=original.evaluate(x)['raw']
        response=FrozenJointResponse(self.op,self.response.B,self.response.H,current['multipliers_N'].ravel(),
            current['displacement'],current['kinematics'],current['reactions'],physical_constraints=1)
        refreshed=JointInterfaceProblem(response,[np.array([[0.,0,0],[1.,0,0]])],x,[5,5],self.controls,np.zeros((2,2)),hidden=(2,),displacement_radius_mm=.1)
        refreshed.restore_force_chart(original.force_chart(),gauge_origin=x[-1:])
        v=refreshed.evaluate(x)
        np.testing.assert_allclose(v['raw']['multipliers_N'],current['multipliers_N'],atol=1e-13)
        np.testing.assert_allclose(v['raw']['displacement'],current['displacement'],atol=1e-14)
        np.testing.assert_allclose(v['raw']['kinematics'],current['kinematics'],atol=1e-14)
        np.testing.assert_allclose(v['raw']['gauge_increment'],0.,atol=1e-15)
        for key in original.scales:np.testing.assert_array_equal(refreshed.scales[key],original.scales[key])
        probe=x.copy();probe[1]+=.0003
        np.testing.assert_allclose(original.evaluate(probe)['raw']['multipliers_N'],refreshed.evaluate(probe)['raw']['multipliers_N'],atol=1e-13)
        direction=np.random.default_rng(73).normal(size=len(x));direction/=np.linalg.norm(direction);eps=1e-7
        vp=refreshed.evaluate(probe);fd=(refreshed.evaluate(probe+eps*direction)['loss']-refreshed.evaluate(probe-eps*direction)['loss'])/(2*eps)
        self.assertAlmostEqual(fd,float(vp['gradient']@direction),places=5)

    def test_force_chart_restore_rejects_missing_basis_or_changed_normal_history(self):
        p=self.problem();chart=p.force_chart();del chart['pressure_root']
        with self.assertRaises(ValueError):p.restore_force_chart(chart,gauge_origin=np.zeros(1))
        chart=p.force_chart();chart['normal_mode_code']=np.array(1)
        with self.assertRaises(ValueError):p.restore_force_chart(chart,gauge_origin=np.zeros(1))


class LocalBacktrackingTests(unittest.TestCase):
    def test_invalid_trials_are_reported_and_do_not_replace_best_iterate(self):
        attempted=[]
        def evaluate(x):
            if x[0]<.2:raise InfeasibleJointTrial('support changed',dict(kinematics=x.copy()))
            return dict(loss=float(x@x),gradient=2*x,terms={},raw={})
        result=monotone_descent(evaluate,np.array([1.]),max_updates=4,parameter_radius=1.,on_trial=lambda *v:attempted.append(v))
        self.assertTrue(any(v[1] is None for v in attempted));self.assertGreaterEqual(result['parameters'][0],.2)
        self.assertFalse(result['physical_accepted'])


if __name__=='__main__':unittest.main()
