"""Differentiable, fixed-facet contact residuals (MPa, mm).

The target normal points OUT of the target body, toward the slave. Thus the
slave contact traction is +p*n+tau and the target traction its negative.
Stresses are Cauchy stresses in the current configuration. No FEM labels enter.

Facet choice/barycentric coordinates and history rotation are supplied by an
outer geometry iteration. Derivatives are conditional on those choices; this
is not a consistent derivative of the closest-point search or surface polar
rotation. Refresh geometry and check its validity outside each inner solve.
Only persistent positive-pressure contact is assembled here. Event endpoint
equilibrium, open branches and history commit remain the caller's job.
"""
import tensorflow as tf
from friction_kernel import active_friction_update


def _tensor(x):
    return tf.convert_to_tensor(x, dtype=tf.float64)


def normal_projection_residual(gap, pressure, normal_scale):
    """p - max(0,p-rho*g); zero iff g>=0,p>=0,p*g=0, rho>0.

    rho has units MPa/mm and is a residual scale, not an ANSYS penalty stiffness.
    At a converged zero it imposes hard complementarity regardless of rho.
    The unprojected p-rho*g can also be inspected, but is NOT by itself an
    equilibrated pressure predictor for the event locator.
    """
    g, p, rho = map(_tensor, (gap, pressure, normal_scale))
    tf.debugging.assert_equal(tf.shape(g), tf.shape(p))
    for v in (g, p, rho):
        tf.debugging.assert_all_finite(v, 'Nonfinite normal residual input')
    tf.debugging.assert_positive(rho)
    return p - tf.maximum(tf.zeros_like(p), p-rho*g)


def facet_geometry(slave_position, target_triangle, barycentric):
    """Current oriented facet normal and gap at fixed projection coordinates."""
    x, tri, b = map(_tensor, (slave_position, target_triangle, barycentric))
    tf.debugging.assert_shapes([(x, ('N', 3)), (tri, ('N', 3, 3)), (b, ('N', 3))])
    for v in (x, tri, b):
        tf.debugging.assert_all_finite(v, 'Nonfinite geometry')
    tf.debugging.assert_near(tf.reduce_sum(b, axis=1), tf.ones(tf.shape(b)[0], tf.float64), atol=1e-12)
    tf.debugging.assert_greater_equal(b, tf.zeros_like(b))
    cross = tf.linalg.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    length = tf.linalg.norm(cross, axis=1)
    tf.debugging.assert_positive(length, message='Degenerate contact facet')
    n = cross/length[:, None]
    y = tf.einsum('ni,nij->nj', b, tri)
    gap = tf.reduce_sum((x-y)*n, axis=1)
    return dict(normal=n, target_position=y, gap=gap)


def paired_active_residual(slave_position, target_triangle, barycentric,
                           old_relative, old_elastic_slip, rotation, pressure,
                           slave_stress, target_stress, mu, stiffness, normal_scale,
                           old_material_target_current=None):
    """Assemble current normal law, friction and BOTH body traction residuals.

    old_relative is the previous slave-minus-target material-point separation.
    If the closest facet/material point changed, old_material_target_current
    MUST be the deformed position of that PREVIOUS target material point.
    Default is appropriate only when the same material coordinate persists.
    No acceptance decision, history mutation or loss weighting is performed.
    """
    geom = facet_geometry(slave_position, target_triangle, barycentric)
    n, g = geom['normal'], geom['gap']
    x, rel, e, R, p, ss, st = map(_tensor, (
        slave_position, old_relative, old_elastic_slip, rotation, pressure,
        slave_stress, target_stress))
    p = tf.reshape(p, [-1])
    tf.debugging.assert_shapes([(rel, ('N', 3)), (ss, ('N', 3, 3)), (st, ('N', 3, 3))])
    for s in (ss, st):
        tf.debugging.assert_all_finite(s, 'Nonfinite body stress')
        tf.debugging.assert_near(s, tf.linalg.matrix_transpose(s), atol=1e-10,
                                 message='Cauchy stress must be symmetric')
    y_old = geom['target_position'] if old_material_target_current is None else _tensor(old_material_target_current)
    tf.debugging.assert_shapes([(y_old, ('N', 3))])
    relative_increment = x-y_old-tf.einsum('nij,nj->ni', R, rel)
    ds = relative_increment-tf.reduce_sum(relative_increment*n, axis=1)[:, None]*n
    friction = active_friction_update(e, ds, p, mu, stiffness, n, R)
    ts = p[:, None]*n + friction['traction']
    tt = -ts
    return dict(gap=g, normal=n, slip_increment=ds, friction=friction,
                normal_residual=normal_projection_residual(g, p, normal_scale),
                normal_unprojected=p-_tensor(normal_scale)*g,
                slave_contact_traction=ts, target_contact_traction=tt,
                slave_residual=-tf.einsum('nij,nj->ni', ss, n)-ts,
                target_residual=tf.einsum('nij,nj->ni', st, n)-tt,
                history_committed=False)
