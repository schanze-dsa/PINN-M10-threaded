"""Differentiable persistent-contact Coulomb update, physical global vectors.

Reuses the legacy elastic-predictor/radial-return concept, with objective
rotation instead of projection of the old vector. Caller supplies ANSYS-matched
tangential stiffness; this module does not invent a .005mm tolerance.
Not a complete surface-contact solver or ANSYS equivalence certificate.
"""
import tensorflow as tf

def active_friction_update(old_elastic_slip,slip_increment,pressure,mu,stiffness,normal,rotation):
    dt=tf.float64
    def tensor(v):return tf.convert_to_tensor(v,dtype=dt)
    e,ds,p,n,R=map(tensor,[old_elastic_slip,slip_increment,pressure,normal,rotation]);mu=tensor(mu);k=tensor(stiffness)
    p=tf.reshape(p,[-1]);mu=tf.broadcast_to(mu,tf.shape(p));k=tf.broadcast_to(k,tf.shape(p))
    tf.debugging.assert_shapes([(e,('N',3)),(ds,('N',3)),(p,('N',)),(n,('N',3)),(R,('N',3,3))])
    for v in [e,ds,p,n,R,mu,k]:tf.debugging.assert_all_finite(v,'Nonfinite contact input')
    tf.debugging.assert_positive(p,message='Open/recontact event branch required')
    tf.debugging.assert_positive(k);tf.debugging.assert_greater_equal(mu,tf.zeros_like(mu))
    tf.debugging.assert_near(tf.reduce_sum(n*n,axis=1),tf.ones_like(p),atol=1e-12)
    tf.debugging.assert_near(tf.matmul(R,R,transpose_a=True),tf.broadcast_to(tf.eye(3,dtype=dt),tf.shape(R)),atol=1e-12)
    tf.debugging.assert_near(tf.linalg.det(R),tf.ones_like(p),atol=1e-12)
    rotated=tf.einsum('nij,nj->ni',R,e)
    for v in [rotated,ds]:tf.debugging.assert_near(tf.reduce_sum(v*n,axis=1),tf.zeros_like(p),atol=1e-10,message='Contact frame/slip inconsistent with tangent plane')
    trial=rotated+ds;trial_traction=-k[:,None]*trial;norm=tf.linalg.norm(trial_traction,axis=1);radius=mu*p
    scale=tf.where(norm>radius,radius/tf.maximum(norm,tf.constant(1e-30,dt)),tf.ones_like(norm))
    tau=trial_traction*scale[:,None];elastic=-tau/k[:,None];plastic=trial-elastic;dissipation=-tf.reduce_sum(tau*plastic,axis=1)
    tf.debugging.assert_greater_equal(dissipation,tf.fill(tf.shape(p),tf.constant(-1e-12,dt)))
    return dict(traction=tau,elastic_slip=elastic,plastic_increment=plastic,dissipation=dissipation,sliding=norm>radius,pressure=p,stiffness=k)
