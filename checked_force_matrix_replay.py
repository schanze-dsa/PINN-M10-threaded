"""Checked NumPy primal of the original weak physical traction map.

Current overlap and both material sides are unchanged. The displayed frame is
obtained by contracting the source matrix's partition of unity, not by editing
or projecting force entries. Builders must still use independent full AD
controls including the thinnest support. No coordinate derivative is replaced.
"""
import numpy as np
from weak_traction_complex import force_matrix_numpy


def checked_numpy_force_matrix(op,xs,xt):
    B,mass=force_matrix_numpy(op,xs,xt);q=len(op.nodes)
    if B.shape!=(3*(op.ns+op.nt),3*q) or mass.shape!=(q,) or not np.isfinite(B).all() or not np.isfinite(mass).all() or np.any(mass<=0):
        raise ValueError('Invalid raw physical map/support; never clip or drop rows')
    source=B[:3*op.ns].reshape(op.ns,3,q,3)
    basis=-source.sum(axis=0).transpose(1,2,0)
    if not np.allclose(basis@basis.swapaxes(-1,-2),np.eye(3),rtol=1e-10,atol=1e-10):raise ValueError('Raw force map has inconsistent material frame')
    if np.max(abs(B.reshape(op.ns+op.nt,3,-1).sum(0)),initial=0.)>1e-11:raise ValueError('Raw force map violates source/target force balance')
    return B,mass,basis
