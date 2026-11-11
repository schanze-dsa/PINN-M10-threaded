import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import unittest,numpy as np,tensorflow as tf
from joint_contact_residual import current_contact_residual


class JointContactResidualTests(unittest.TestCase):
    def call(self,lam,h,old=None):
        return current_contact_residual(lam,h,tf.zeros((2,2),tf.float64) if old is None else old,
            mu=.15,kn=[1e5,1e5],kt_floor=[1000.,1000.],slto=[.001,.001])

    def test_stick_floor_and_sliding_pressure_branch(self):
        lam=np.array([[20.,-2.,0],[20.,-3.,0.]])
        h=np.r_[[0.,0.],np.array([[.001,0],[.01,0.]]).ravel(),[2.,2.]]
        r=self.call(lam,h)
        np.testing.assert_allclose(r['kt'],[1500.,1500.])
        np.testing.assert_allclose(r['friction'][1],[0.,0.],atol=1e-12)
        np.testing.assert_allclose(r['normal'],0.)
        # Lower pressure makes the native KT lower bound dominate.
        r=self.call(lam/10,h);np.testing.assert_allclose(r['kt'],[1000.,1000.])

    def test_full_mass_pressure_slip_gradient_matches_difference(self):
        lam=tf.Variable([[20.,-.4,.1],[24.,-.7,-.2]],dtype=tf.float64)
        h=tf.Variable(np.r_[[1e-5,-2e-5],np.array([[.0001,.0002],[.0002,-.0001]]).ravel(),[2.,3.]],dtype=tf.float64)
        def value():
            r=self.call(lam,h);return tf.reduce_sum(r['friction']**2)+tf.reduce_sum(r['normal']**2)
        with tf.GradientTape() as tape:v=value()
        gradients=tape.gradient(v,[lam,h]);rng=np.random.default_rng(8);d=rng.normal(size=8);d[:6]*=1e-5
        base=h.numpy();eps=1e-5;h.assign(base+eps*d);vp=float(value());h.assign(base-eps*d);vm=float(value());h.assign(base)
        self.assertAlmostEqual((vp-vm)/(2*eps),float(gradients[1].numpy()@d),places=6)
        self.assertTrue(np.isfinite(gradients[0]).all());self.assertGreater(abs(gradients[1].numpy()[-1]),0.)

    def test_nonpositive_current_area_fails_instead_of_clipping(self):
        with self.assertRaises(tf.errors.InvalidArgumentError):self.call(np.ones((2,3)),np.r_[np.zeros(6),[0.,1.]])

    def test_old_elastic_state_is_explicit_and_contributes(self):
        lam=np.array([[20.,-2.,0],[20.,-2.,0.]])
        h=np.r_[np.zeros(6),[2.,2.]];old=tf.constant([[.001,0],[.001,0]],tf.float64)
        r=self.call(lam,h,old);np.testing.assert_allclose(r['friction'],[[.5,0],[.5,0]],atol=1e-12)

    def test_native_augmented_branch_requires_explicit_multiplier_and_keeps_ideal_metric(self):
        h=np.r_[[-1e-4,-2e-4],np.zeros(4),[1.,1.]];lam=np.array([[10.,0,0],[20.,0,0.]])
        settings=dict(mu=.15,kn=[1e5,1e5],kt_floor=[1000.,1000.],slto=[.001,.001],normal_model='augmented_lagrange')
        with self.assertRaises(ValueError):current_contact_residual(lam,h,np.zeros((2,2)),**settings)
        r=current_contact_residual(lam,h,np.zeros((2,2)),normal_multiplier_history=[0.,0.],**settings)
        np.testing.assert_allclose(r['normal'],0.,atol=1e-12)
        np.testing.assert_allclose(r['normal_ideal'],[-10.,-20.],atol=1e-12)

    def test_augmented_history_is_not_replaced_by_current_pressure(self):
        h=np.r_[[-1e-4,1e-4],np.zeros(4),[1.,1.]];lam=np.array([[12.,0,0],[0.,0,0.]])
        r=current_contact_residual(lam,h,np.zeros((2,2)),mu=.15,kn=[1e5,1e5],kt_floor=[1000.,1000.],slto=[.001,.001],
            normal_model='augmented_lagrange',normal_multiplier_history=[2.,5.])
        np.testing.assert_allclose(r['normal'],0.,atol=1e-12)


if __name__=='__main__':unittest.main()
