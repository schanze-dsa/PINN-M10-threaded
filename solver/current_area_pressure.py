"""Integrate the established projected Q4 weak form in pressure coordinates."""
import numpy as np

from projected_overlap import integrate_quad_overlap
from surface_projection_geometry import SIGNS, _unit, nodal_contact_normals


def pressure_matrices(op, xs, xt, *, order=6):
    """Return unnormalized current-area maps, including exactly zero rows."""
    normal = nodal_contact_normals(xs, op.faces)
    rays = _unit(normal[op.faces].sum(1))
    source = np.zeros((op.ns, op.ns))
    target = np.zeros((op.ns, op.nt))
    for i, j in op.pairs:
        sn, tn = op.faces[i], op.targets[j]
        _, _, rule = integrate_quad_overlap(xs[sn], xt[tn], rays[i], normal[sn], order=order,
                                             material_matrices=True)
        if rule['points']:
            source[np.ix_(sn, sn)] += rule['source_material_matrix']
            target[np.ix_(sn, tn)] += rule['target_material_matrix']
    basis = []
    for node, (face, corner) in zip(op.nodes, op.anchors):
        _, v = SIGNS[corner]
        du = .25*SIGNS[:, 0]*(1.+v*SIGNS[:, 1])
        n = normal[node]
        t = du@xs[op.faces[face]]
        t = _unit(t-(n@t)*n)
        basis.append([n, t, np.cross(n, t)])
    a, b = source[op.nodes], target[op.nodes]
    return a, b, a.sum(1), np.asarray(basis)


def integrate_pressure(op, xs, xt, coefficient, *, order=6):
    """Current projected area times MPa, without a nodal-area division."""
    q = np.asarray(coefficient, float)
    if q.shape != (len(op.nodes), 3) or not np.isfinite(q).all():
        raise ValueError('Finite current traction coefficients required')
    a, b, mass, frame = pressure_matrices(op, xs, xt, order=order)
    traction = np.einsum('qk,qkj->qj', q, frame)
    return np.concatenate([-a.T@traction, b.T@traction]), mass


def pressure_tangent(op, xs, xt, coefficient, dxs, dxt, dcoefficient=None):
    """Differentiate current integration on a freshly recorded positive branch."""
    import tensorflow as tf

    if not op.topology_matches(xs, xt):
        raise ValueError('Pressure derivative requires a current recorded branch')
    q = np.asarray(coefficient, float)
    dq = np.zeros_like(q) if dcoefficient is None else dcoefficient
    values = tuple(tf.convert_to_tensor(v, tf.float64) for v in (xs, xt, q))
    directions = tuple(tf.convert_to_tensor(v, tf.float64) for v in (dxs, dxt, dq))
    dual_force = tf.zeros((len(xs)+len(xt), 3), tf.float64)
    dual_mass = tf.zeros((len(op.nodes),), tf.float64)
    with tf.GradientTape() as outer:
        outer.watch((dual_force, dual_mass))
        with tf.GradientTape() as inner:
            inner.watch(values)
            a, b, mass, frame = op.matrices_and_basis(*values[:2])
            traction = tf.einsum('qk,qkj->qj', values[2], frame)
            force = tf.concat([-tf.matmul(a, traction, transpose_a=True),
                               tf.matmul(b, traction, transpose_a=True)], axis=0)
        pullback = inner.gradient((force, mass), values, output_gradients=(dual_force, dual_mass),
                                  unconnected_gradients=tf.UnconnectedGradients.ZERO)
        directional = tf.add_n([tf.reduce_sum(tf.convert_to_tensor(a)*b)
                                for a, b in zip(pullback, directions)])
    df, dm = outer.gradient(directional, (dual_force, dual_mass),
                            unconnected_gradients=tf.UnconnectedGradients.ZERO)
    return df.numpy(), dm.numpy()


def locate_support_event(sample, start, end, *, probes=8, fraction_tolerance=1e-8):
    """Bracket the first observed support change on a freshly searched path."""
    if not 0 <= start < end <= 1 or probes < 1 or not 0 < fraction_tolerance < end-start:
        raise ValueError('Invalid support event interval')

    def area(alpha):
        v = np.asarray(sample(float(alpha)), float)
        if v.ndim != 1 or not len(v) or np.any(v < 0) or not np.isfinite(v).all():
            raise ValueError('Finite nonnegative areas for the complete inventory required')
        return v

    initial = area(start)>0
    lo = start
    for hi in np.linspace(start, end, probes+1)[1:]:
        changed = (area(hi)>0) != initial
        if changed.any():
            break
        lo = hi
    else:
        return None
    while hi-lo > fraction_tolerance:
        mid = lo+(hi-lo)/2
        switch = (area(mid)>0) != initial
        if switch.any():
            hi, changed = mid, switch
        else:
            lo = mid
    return float(lo), float(hi), np.flatnonzero(changed)
