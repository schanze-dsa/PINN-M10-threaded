"""Exact normal-contact gradient channels on an existing coupled NN response."""
import numpy as np
import tensorflow as tf


def normal_activity(gap,old_multiplier,kn):
    g=np.asarray(gap,float);old=np.asarray(old_multiplier,float);k=np.asarray(kn,float)
    if g.ndim!=1 or g.shape!=old.shape or g.shape!=k.shape or not all(np.isfinite(v).all() for v in [g,old,k]) or np.any(old<0) or np.any(k<=0):
        raise ValueError('Complete finite gap/accepted augmentation/positive KN required')
    return old-k*g>0


def normal_gradient_channels(problem,parameters):
    x=tf.constant(np.asarray(parameters,float),tf.float64);n=problem.n;out={}
    for channel in ['pressure','mass','gap','total']:
        with tf.GradientTape() as tape:
            tape.watch(x);lam=problem._multipliers_at(x)
            h,r,_=problem.response.tensorflow_map(tf.reshape(lam,[-1]),problem.gauge_coordinates(x))
            if channel=='pressure':kin=tf.stop_gradient(h);force=lam
            elif channel=='mass':
                kin=tf.concat([tf.stop_gradient(h[:3*n]),h[3*n:]],axis=0);force=tf.stop_gradient(lam)
            elif channel=='gap':
                kin=tf.concat([h[:n],tf.stop_gradient(h[n:])],axis=0);force=tf.stop_gradient(lam)
            else:kin=h;force=lam
            residual=problem.residual_components(force,kin,tf.stop_gradient(r))['normal']
            energy=tf.reduce_sum(residual*residual)
        grad=tape.gradient(energy,x,unconnected_gradients=tf.UnconnectedGradients.ZERO).numpy()
        if not np.isfinite(grad).all():raise ValueError('Nonfinite normal gradient channel')
        out[channel]=grad
    return out
