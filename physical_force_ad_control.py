"""Independent full reverse-AD directions for an accelerated physical Jacobian.

This checks every input component of a deterministic random force functional.
It supplements rigid covariance and manufactured complete-AD matrix tests.
"""
import numpy as np
import tensorflow as tf


def independent_force_ad_control(op,xs,xt,multipliers,result,*,seed=19,tolerance=1e-8):
    if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Invalid AD control tolerance')
    force,mass,Jx,Jlam=result
    w=np.random.default_rng(seed).normal(size=force.shape)
    a=tf.constant(xs,tf.float64);b=tf.constant(xt,tf.float64);lam=tf.constant(multipliers,tf.float64)
    with tf.GradientTape() as tape:
        tape.watch([a,b,lam]);f,m=op.values(a,b,lam)
        objective=tf.reduce_sum(f*tf.constant(w,tf.float64))
    ga,gb,gl=tape.gradient(objective,[a,b,lam],unconnected_gradients=tf.UnconnectedGradients.ZERO)
    refx=np.r_[tf.convert_to_tensor(ga).numpy().ravel(),tf.convert_to_tensor(gb).numpy().ravel()]
    refl=tf.convert_to_tensor(gl).numpy().ravel()
    rel=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-20))
    report=dict(coordinate_VJP_relative_error=rel(Jx.T@w.ravel(),refx),
        multiplier_VJP_relative_error=rel(Jlam.T@w.ravel(),refl),
        primal_force_relative_error=rel(force,f.numpy()),primal_mass_relative_error=rel(mass,m.numpy()),seed=seed)
    if not all(np.isfinite(v) for v in report.values()) or max(v for k,v in report.items() if k!='seed')>tolerance:
        raise ValueError('Independent physical force AD control failed: '+str(report))
    return report
