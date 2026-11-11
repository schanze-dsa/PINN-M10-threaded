"""Guard the accelerated recorded-branch derivative with rigid invariance.

This is a necessary numerical check, not a proof of the entire Jacobian.
No row is projected, normalized or otherwise corrected to pass the check.
Topology changes still require a new geometry record. Multipliers are forces.
"""
import numpy as np
from projected_contact_complex import complex_linearize


def rigid_derivative_residual(xs,xt,J,M):
    X=np.concatenate([xs,xt],axis=0)
    R=np.column_stack([np.tile(e,len(X)) for e in np.eye(3)]+
                      [np.cross(e,X).ravel() for e in np.eye(3)])
    if not np.isfinite(J).all() or not np.isfinite(M).all():return float('inf')
    return float(max(np.abs(J@R).max(),np.abs(M@R).max()))


def checked_linearize(op,xs,xt,chunk=128,rigid_tolerance=1e-11):
    if not np.isfinite(rigid_tolerance) or rigid_tolerance<=0:
        raise ValueError('Invalid derivative numerical check tolerance')
    result=complex_linearize(op,xs,xt,chunk=chunk)
    residual=rigid_derivative_residual(xs,xt,result[2],result[3])
    backend='complex'
    if residual>rigid_tolerance:
        # Re-evaluate the actual recorded program by independent reverse AD.
        result=op.linearize(xs,xt);backend='AD'
    final=rigid_derivative_residual(xs,xt,result[2],result[3])
    if not all(np.isfinite(v).all() for v in result) or final>rigid_tolerance:
        raise ValueError('Recorded derivative failed rigid invariance after '+backend)
    return result,dict(backend=backend,acceleration_rigid_residual=residual,
                       final_rigid_residual=final,rigid_tolerance=rigid_tolerance)
