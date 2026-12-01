"""Current free-body force and moment equations for the M10 correction."""
import numpy as np
from scipy import linalg, sparse


def rigid_wrench(x, residual):
    f = np.asarray(residual).reshape(-1,3)
    return np.r_[f.sum(axis=0),np.cross(x-x.mean(axis=0),f).sum(axis=0)]


def rigid_rows(x, residual, tangent, scales, *, body_columns=None):
    """Derivative of R(u) projected on current translations and rotations."""
    n = len(x)
    axis = np.eye(3)
    xrel = x-x.mean(axis=0)
    f = np.asarray(residual).reshape(n,3)
    modes = np.vstack([np.tile(axis,(1,n)), np.cross(axis[:,None,:],xrel).reshape(3,-1)])
    # d(r x f) includes motion of both the node and the current centroid.
    lever = np.cross(f-f.mean(axis=0),axis[:,None,:]).reshape(3,-1)
    moving = sparse.csr_matrix(np.vstack([np.zeros((3,3*n)),lever]))
    if body_columns is not None:
        moving = sparse.hstack((sparse.csr_matrix((6,body_columns.start)),moving,
            sparse.csr_matrix((6,tangent.shape[1]-body_columns.stop))),format='csr')
    return sparse.diags(1/np.asarray(scales))@(sparse.csr_matrix(modes)@tangent+moving)


def projected_step(basis, residual_actions, residual, constrained_actions, constrained):
    """Minimize the modeled residual in the basis with explicit wrench rows."""
    norm = np.linalg.norm(basis,axis=0)
    if np.any(norm<=0):
        raise ValueError('Each correction basis column must be nonzero')
    B = basis/norm
    J = residual_actions/norm
    G = constrained_actions/norm
    rhs = -np.asarray(constrained)
    particular = np.linalg.lstsq(G,rhs,rcond=1e-12)[0]
    np.testing.assert_allclose(G@particular,rhs,atol=1e-9,rtol=1e-8)
    null = linalg.null_space(G,rcond=1e-12)
    if null.shape[1]:
        z = np.linalg.lstsq(J@null,-residual-J@particular,rcond=1e-12)[0]
        particular += null@z
    np.testing.assert_allclose(G@particular,rhs,atol=1e-8,rtol=1e-8)
    return B@particular


def trial_rule(old_merit,new_merit,old_wrench,new_wrench):
    """Each body's force norm, moment norm and axial force must decrease."""
    old = np.asarray(old_wrench).reshape(2,6)
    new = np.asarray(new_wrench).reshape(2,6)
    if not all(np.isfinite(a).all() for a in (old,new,[old_merit,new_merit])):
        return False,['nonfinite_trial']
    reasons = []
    for b,(previous,current) in enumerate(zip(old,new),1):
        for label,sel in (('force',slice(0,3)),('moment',slice(3,6)),('axial_force',slice(2,3))):
            before = np.linalg.norm(previous[sel])
            after = np.linalg.norm(current[sel])
            if after>=before and after>1e-10:
                reasons.append(f'body{b}_{label}_did_not_decrease')
    if new_merit>=old_merit:
        reasons.append('node_merit_did_not_decrease')
    return not reasons,reasons
