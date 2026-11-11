"""Differentiable supported-contact law in the current material tangent frame.

MPa basis coefficients = nodal N multipliers/current mm2 mass; native PRES
equivalence is a separate required audit. No force/mass clipping or acceptance.
Caller must transport prior accepted elastic state and resolve topology events.
"""
import tensorflow as tf


def current_contact_residual(multipliers_N,kinematics,prior_elastic_slip,*,mu,kn,kt_floor,slto,normal_model='ideal_complementarity',normal_multiplier_history=None):
    lam=tf.convert_to_tensor(multipliers_N,tf.float64);h=tf.convert_to_tensor(kinematics,tf.float64)
    old=tf.convert_to_tensor(prior_elastic_slip,tf.float64);n=tf.shape(lam)[0]
    tf.debugging.assert_equal(tf.shape(lam),[n,3]);tf.debugging.assert_equal(tf.shape(h),[4*n]);tf.debugging.assert_equal(tf.shape(old),[n,2])
    g=h[:n];slip=tf.reshape(h[n:3*n],[n,2]);mass=h[3*n:]
    tf.debugging.assert_all_finite(lam,'Nonfinite physical multipliers');tf.debugging.assert_all_finite(h,'Nonfinite current kinematics')
    tf.debugging.assert_all_finite(old,'Nonfinite committed material memory');tf.debugging.assert_positive(mass,'Support changed: re-search/re-equilibrate; never clip mass')
    q=lam/mass[:,None];p=q[:,0];mu=tf.convert_to_tensor(mu,tf.float64)
    kn=tf.convert_to_tensor(kn,tf.float64);floor=tf.convert_to_tensor(kt_floor,tf.float64);slto=tf.convert_to_tensor(slto,tf.float64)
    for a in [mu,kn,floor,slto]:
        tf.debugging.assert_all_finite(a,'Invalid contact control');tf.debugging.assert_positive(a)
    tf.debugging.assert_non_negative(p,'Tensile pressure requires a feasible parameterization/event solve')
    kt=tf.maximum(floor,mu*p/slto)
    trial=-kt[:,None]*(old+slip);limit=mu*p
    norm=tf.sqrt(tf.reduce_sum(trial*trial,axis=1)+tf.constant(1e-60,tf.float64))
    law=trial*tf.minimum(tf.ones_like(limit),limit/norm)[:,None]
    ideal=p-tf.nn.relu(p-kn*g)
    if normal_model=='ideal_complementarity':normal=ideal
    elif normal_model=='augmented_lagrange':
        if normal_multiplier_history is None:raise ValueError('Explicit old augmented normal multiplier required; never substitute current pressure')
        augmented=tf.convert_to_tensor(normal_multiplier_history,tf.float64);tf.debugging.assert_equal(tf.shape(augmented),[n])
        tf.debugging.assert_all_finite(augmented,'Nonfinite old augmented multiplier');tf.debugging.assert_non_negative(augmented)
        normal=p-tf.nn.relu(augmented-kn*g)
    else:raise ValueError('Unknown normal contact model')
    return dict(normal=normal,normal_ideal=ideal,friction=q[:,1:]-law,coefficient_MPa=q,kt=kt,law_MPa=law,
        gap_mm=g,current_mass_mm2=mass,elastic_trial_mm=old+slip)
