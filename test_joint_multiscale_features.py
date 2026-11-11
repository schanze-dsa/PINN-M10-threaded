import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import unittest
import numpy as np
from test_joint_interface_problem import JointInterfaceProblemTests as Fixture
from joint_interface_problem import JointInterfaceProblem


class MultiscaleFeaturesTests(unittest.TestCase):
    setUp=Fixture.setUp
    tearDown=Fixture.tearDown

    def lift(self,x):
        from joint_multiscale_features import lift_raw_parameters
        return lift_raw_parameters(x,pair_count=1,hidden=(2,),gauge_count=1,frequencies=(1,2,4,8))

    def problem(self,x):
        return JointInterfaceProblem(self.response,[np.array([[0.,0,0],[1.,0,0]])],x,
            [5,5],self.controls,np.zeros((2,2)),hidden=(2,),displacement_radius_mm=.1,feature_frequencies=(1,2,4,8))

    def test_lift_preserves_learned_and_reference_fields_without_reset(self):
        raw=Fixture.problem(self);x=self.params+np.random.default_rng(19).normal(size=18)*1e-5
        lifted=self.lift(x);p=self.problem(lifted)
        chart=raw.force_chart();chart['base_parameters']=self.lift(chart['base_parameters'])
        chart['feature_frequencies']=np.array([1.,2.,4.,8.])
        p.restore_force_chart(chart,gauge_origin=np.zeros(1))
        a=raw.evaluate(x);b=p.evaluate(lifted)
        self.assertAlmostEqual(a['loss'],b['loss'],places=12)
        for key in a['raw']:
            if key!='parameters':np.testing.assert_allclose(a['raw'][key],b['raw'][key],rtol=1e-12,atol=1e-12)
        self.assertEqual(lifted[-1],x[-1])

    def test_new_fourier_weights_have_actual_physical_loss_gradient(self):
        lifted=self.lift(self.params);p=self.problem(lifted)
        value=p.evaluate(lifted);d=np.zeros_like(lifted)
        d[6:54]=np.random.default_rng(39).normal(size=48);d/=np.linalg.norm(d)
        eps=1e-7
        fd=(p.evaluate(lifted+eps*d)['loss']-p.evaluate(lifted-eps*d)['loss'])/(2*eps)
        self.assertGreater(abs(value['gradient']@d),1e-7)
        self.assertAlmostEqual(fd,float(value['gradient']@d),places=5)

    def test_same_shape_different_frequencies_cannot_restore_a_chart(self):
        p=self.problem(self.lift(self.params));chart=p.force_chart()
        self.assertEqual(chart['feature_frequencies'].tolist(),[1.,2.,4.,8.])
        chart['feature_frequencies']=np.array([1.,2.,4.,9.])
        with self.assertRaises(ValueError):p.restore_force_chart(chart,gauge_origin=np.zeros(1))

    def test_raw_chart_cannot_silently_be_treated_as_feature_chart(self):
        p=self.problem(self.lift(self.params));chart=p.force_chart();del chart['feature_frequencies']
        with self.assertRaises(ValueError):p.restore_force_chart(chart,gauge_origin=np.zeros(1))

    def test_multiple_pair_layout_keeps_every_output_and_gauge(self):
        from joint_multiscale_features import lift_raw_parameters
        import tensorflow as tf
        coords=np.random.default_rng(4).uniform(-1,1,size=(9,3))
        raw=np.random.default_rng(5).normal(size=17*2+3)
        lifted=lift_raw_parameters(raw,pair_count=2,hidden=(2,),gauge_count=3,frequencies=(1,2,4,8))
        def output(x,width,feature=False):
            y=tf.constant(coords,tf.float64)
            if feature:y=tf.concat([y]+[v for f in [1,2,4,8] for v in (tf.sin(np.pi*f*y),tf.cos(np.pi*f*y))],axis=1)
            w=x[:width*2].reshape(width,2);b=x[width*2:width*2+2]
            return (tf.tanh(y@w+b)@x[width*2+2:width*2+8].reshape(2,3)+x[width*2+8:width*2+11]).numpy()
        for i in range(2):np.testing.assert_allclose(output(raw[i*17:(i+1)*17],3),output(lifted[i*65:(i+1)*65],27,True),rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(lifted[-3:],raw[-3:])

    def test_invalid_frequencies_or_partial_vector_rejected(self):
        from joint_multiscale_features import lift_raw_parameters
        for freq in [(0,),(-1,),(1,1),(np.nan,)]:
            with self.assertRaises(ValueError):lift_raw_parameters(self.params,pair_count=1,hidden=(2,),gauge_count=1,frequencies=freq)
        with self.assertRaises(ValueError):self.lift(self.params[:-1])

    def test_explicit_map_does_not_double_lift_or_change_frequencies(self):
        from joint_multiscale_features import parameters_for_features
        kw=dict(pair_count=1,hidden=(2,),gauge_count=1,frequencies=(1,2,4,8))
        lifted=parameters_for_features(self.params,source_frequencies=(),**kw)
        np.testing.assert_array_equal(lifted,self.lift(self.params))
        np.testing.assert_array_equal(parameters_for_features(lifted,source_frequencies=(1,2,4,8),**kw),lifted)
        with self.assertRaises(ValueError):parameters_for_features(lifted,source_frequencies=(1,2,4,9),**kw)
        with self.assertRaises(ValueError):parameters_for_features(lifted,source_frequencies=(),**kw)

    def test_chart_lift_changes_only_parameters_and_explicit_feature_metadata(self):
        from joint_multiscale_features import force_chart_for_features
        chart=Fixture.problem(self).force_chart();before={k:v.copy() for k,v in chart.items()}
        lifted=force_chart_for_features(chart,pair_count=1,hidden=(2,),gauge_count=1,frequencies=(1,2,4,8))
        for key in before:
            np.testing.assert_array_equal(chart[key],before[key])
            if key!='base_parameters':np.testing.assert_array_equal(lifted[key],before[key])
        p=self.problem(self.lift(self.params));p.restore_force_chart(lifted,gauge_origin=np.zeros(1))
        np.testing.assert_allclose(p.evaluate(self.lift(self.params))['raw']['multipliers_N'],self.response.lam0.reshape(2,3),rtol=1e-12,atol=1e-12)

if __name__=='__main__':unittest.main()
