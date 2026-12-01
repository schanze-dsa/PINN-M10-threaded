"""Exact matrix-free Jv/J^T v of the current NN/body/contact residual.

The primal uses the unchanged current unsymmetric KKT. Its transpose is the
existing complete pullback, including mass, both slip components and reactions.
No normal equation matrix, field labels, initial Ke or physical projection.
"""
import numpy as np
import tensorflow as tf


class JointResidualLinearization:
    def __init__(self,problem,parameters):
        self.problem=problem;self.x=tf.constant(np.asarray(parameters,float).copy(),tf.float64)
        value=problem.evaluate(self.x.numpy());raw=value['raw']
        self.current_H=problem.response.kinematic_jacobian(raw['displacement']) if hasattr(problem.response,'kinematic_jacobian') else None
        self.lam=tf.constant(raw['multipliers_N'],tf.float64);self.h=tf.constant(raw['kinematics'],tf.float64);self.reactions=tf.constant(raw['reactions'],tf.float64)
        self.r=problem.residual_vector(self.lam,self.h,self.reactions).numpy();self.jvp_calls=0;self.vjp_calls=0
        np.testing.assert_allclose(self.r@self.r,value['loss'],rtol=1e-12,atol=1e-12)

    def jvp(self,direction):
        p=self.problem;d=tf.constant(np.asarray(direction,float),tf.float64)
        if d.shape!=self.x.shape:raise ValueError('Invalid residual JVP parameter direction')
        with tf.autodiff.ForwardAccumulator(self.x,d) as acc:
            lam=p._multipliers_at(self.x)
        dl=acc.jvp(lam).numpy();gc=p.response.gauge_count;da=p.gauge_gain*d.numpy()[-gc:] if gc else np.empty(0)
        du,dr=p.response.linear_direction(dl.ravel(),da);dh=(p.response.H if self.current_H is None else self.current_H)@du
        with tf.autodiff.ForwardAccumulator([self.lam,self.h,self.reactions],
                [tf.constant(dl),tf.constant(dh),tf.constant(dr)]) as acc:
            r=p.residual_vector(self.lam,self.h,self.reactions)
        result=acc.jvp(r).numpy();self.jvp_calls+=1
        if not np.isfinite(result).all():raise ValueError('Nonfinite current residual JVP')
        return result

    def vjp(self,cotangent):
        p=self.problem;w=tf.constant(np.asarray(cotangent,float),tf.float64)
        if w.shape!=self.r.shape:raise ValueError('Invalid residual VJP cotangent')
        with tf.GradientTape() as tape:
            tape.watch([self.lam,self.h,self.reactions]);r=p.residual_vector(self.lam,self.h,self.reactions)
        gl,gh,gr=tape.gradient(r,[self.lam,self.h,self.reactions],output_gradients=w,unconnected_gradients=tf.UnconnectedGradients.ZERO)
        if self.current_H is None:indirect,ga=p.response.pullback(gh.numpy(),gr.numpy())
        else:indirect,ga=p.response.pullback(np.zeros_like(gh.numpy()),gr.numpy(),self.current_H.T@gh.numpy())
        gl=gl+tf.reshape(tf.constant(indirect),self.lam.shape)
        with tf.GradientTape() as tape:
            tape.watch(self.x);lam=p._multipliers_at(self.x)
        grad=tape.gradient(lam,self.x,output_gradients=gl).numpy();gc=p.response.gauge_count
        if gc:grad[-gc:]+=p.gauge_gain*ga
        self.vjp_calls+=1
        if not np.isfinite(grad).all():raise ValueError('Nonfinite current residual VJP')
        return grad
