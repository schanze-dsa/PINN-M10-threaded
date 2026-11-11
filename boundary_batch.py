"""Boundary adapter for four independent displacement/stress fields.

Input data comes from boundary_inputs.npz, not comparison_reference. The remote
constraint returned here is INCREMENTAL/LINEARIZED, not a total-angle finite MPC.
Weak spring energy is an actual physical potential for a variational assembler;
do not square it or minimize it independently of the elastic/external work.
Strong-form solvers instead need a consistent point-force weak contribution.
"""
import numpy as np
import tensorflow as tf
from boundary_constraints import distributed_increment,remote_prescribed_residual,spring_response


def evaluate_boundary(fields,data,old_remote_displacement,old_pilot_position,rotation_increment_z):
    fixed=[];energies=[];spring_forces=[];count=0
    for body in range(1,5):
        if body not in fields:raise ValueError('Four body fields required')
        ix=np.where(data['fixed_body']==body)[0]
        if len(ix):
            X=tf.constant(data['fixed_points'][ix],tf.float64)
            u,_=fields[body](X);fixed.append(u)
        ix=np.where(data['spring_body']==body)[0]
        if len(ix):
            X=tf.constant(data['spring_points'][ix],tf.float64)
            u,_=fields[body](X)
            response=spring_response(X,data['spring_anchors'][ix],u,data['spring_stiffness'][ix])
            energies.append(tf.reduce_sum(response['energy']))
            spring_forces.append(dict(body=body,indices=ix,force=response['force']))
            count+=len(ix)
    X=tf.constant(data['remote_points'],tf.float64)
    old=tf.convert_to_tensor(old_remote_displacement,dtype=tf.float64)
    tf.debugging.assert_equal(tf.shape(old),tf.shape(X))
    u,_=fields[int(data['remote_body'])](X)
    remote=distributed_increment(X+old,u-old,data['remote_weights'],old_pilot_position)
    prescribed=remote_prescribed_residual(remote['pilot_increment'],rotation_increment_z)
    return dict(fixed_displacement=tf.concat(fixed,axis=0) if fixed else tf.zeros((0,3),tf.float64),
        remote_prescribed=prescribed,remote_pilot_increment=remote['pilot_increment'],
        weak_spring_energy=tf.add_n(energies) if energies else tf.constant(0.,tf.float64),
        weak_spring_forces=spring_forces,spring_count=count,
        finite_remote_equivalence_verified=False,history_committed=False)
