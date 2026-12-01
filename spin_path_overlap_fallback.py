"""Use existing real/AD quadrature when an isolated fast replay is nonfinite."""
import functools
import os

import numpy as np


def guarded(fast, fallback):
    def valid(result):
        return all(np.isfinite(field).all() for field in result[:2]) and np.all(result[1].real > 0)

    @functools.wraps(fast)
    def evaluate(op, xs, xt, *fields, **kwargs):
        with np.errstate(invalid='ignore', divide='ignore'):
            # A purely imaginary perturbation can hide a real 0/0 while
            # giving a finite but invalid derivative for the same chart.
            is_complex = any(np.iscomplexobj(a) for a in (xs, xt, *fields))
            center_ok = not is_complex or valid(
                fast(op, xs[:1].real, xt[:1].real, *(a[:1].real for a in fields), **kwargs))
            if center_ok:
                result = fast(op, xs, xt, *fields, **kwargs)
                if valid(result):
                    return result
        result = fallback(op, xs, xt, *fields, **kwargs)
        if not valid(result):
            raise ValueError('Recorded overlap failed both fast and original AD replays')
        return result
    return evaluate


def geometry_at_center(xs, xt):
    x, y = xs[0].real, xt[0].real
    if not np.all(xs.real == x) or not np.all(xt.real == y):
        raise ValueError('AD overlap fallback requires one exact current geometry')
    return x, y


def projected_ad(op, xs, xt):
    import tensorflow as tf

    x, y = geometry_at_center(xs, xt)
    offsets = np.column_stack([xs.imag.reshape(len(xs), -1), xt.imag.reshape(len(xt), -1)])
    if np.any(offsets):
        value, mass, d_value, d_mass = op.linearize(x, y)
        return (value + 1j*(offsets@d_value.T).reshape((len(xs), *value.shape)),
                mass + 1j*(offsets@d_mass.T).reshape((len(xs), *mass.shape)))
    a, b = op.values(tf.constant(x, tf.float64), tf.constant(y, tf.float64))
    return np.broadcast_to(a.numpy(), (len(xs), *a.shape)), np.broadcast_to(b.numpy(), (len(xs), *b.shape))


def material_ad(op, xs, xt, *, return_frames=False):
    from surface_projection_geometry import SIGNS, nodal_contact_normals

    slip, mass = projected_ad(op, xs, xt)
    if not return_frames:
        return slip, mass
    if np.any(xs.imag) or np.any(xt.imag):
        raise ValueError('Current frame output in fallback requires physical coordinates')
    x, _ = geometry_at_center(xs, xt)
    normals = nodal_contact_normals(x, op.faces)
    frames = []
    for node, (face, corner) in zip(op.nodes, op.anchors):
        v = SIGNS[corner, 1]
        weights = .25*SIGNS[:, 0]*(1+v*SIGNS[:, 1])
        normal = normals[node]
        tangent = weights@x[op.faces[face]]
        tangent -= (tangent@normal)*normal
        tangent /= np.linalg.norm(tangent)
        frames.append([tangent, np.cross(normal, tangent)])
    current = np.broadcast_to(frames, (len(xs), len(frames), 2, 3))
    return slip, mass, dict(old=op.old_basis.numpy(), current=current)


def pressure_ad(op, xs, xt, coefficient):
    import tensorflow as tf
    from current_area_pressure import pressure_tangent

    x, y = geometry_at_center(xs, xt)
    if not op.topology_matches(x, y):
        raise ValueError('Fallback overlap chart topology changed')
    a, b, m, frame = (t.numpy() for t in op.matrices_and_basis(
        tf.constant(x, tf.float64), tf.constant(y, tf.float64)))
    t = np.einsum('bqk,qkj->bqj', coefficient.real, frame)
    forces = np.concatenate([-a.T@t, b.T@t], axis=1)
    masses = np.broadcast_to(m, (len(xs), len(m)))
    if not (np.any(xs.imag) or np.any(xt.imag) or np.any(coefficient.imag)):
        return forces, masses
    d_force = np.zeros_like(forces)
    d_mass = np.zeros_like(masses)
    for i, (dx, dy, dq) in enumerate(zip(xs.imag, xt.imag, coefficient.imag)):
        factor = max(np.max(abs(dx)), np.max(abs(dy)), np.max(abs(dq)))
        if factor:
            df, dm = pressure_tangent(op, x, y, coefficient[i].real, dx/factor, dy/factor, dq/factor)
            d_force[i], d_mass[i] = df*factor, dm*factor
    return forces+1j*d_force, masses+1j*d_mass


def weak_ad(op, xs, xt, multiplier):
    x, y = geometry_at_center(xs, xt)
    if np.any(xs.imag) or np.any(xt.imag) or np.any(multiplier.imag):
        raise ValueError('Independent raw replay needs exact real force and geometry')
    matrix, mass, _ = op.force_matrix(x, y)
    force = (multiplier.real.reshape(len(xs), -1)@matrix.T).reshape(len(xs), len(x)+len(y), 3)
    return force, np.broadcast_to(mass, (len(xs), len(mass)))


def install():
    import current_pressure_complex as pressure
    import projected_contact_complex as projected
    import recorded_material_complex as material
    import update66_active_contact_tangent as contact_tangent
    import update66_pressure_relinearization as relinearization
    import weak_traction_complex as weak

    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
        os.environ[key] = '1'
    material.values = guarded(material.values, material_ad)
    projected.values = guarded(projected.values, projected_ad)
    pressure.pressure_action = guarded(pressure.pressure_action, pressure_ad)
    relinearization.pressure_action = contact_tangent.pressure_action = pressure.pressure_action
    weak.values = guarded(weak.values, weak_ad)
