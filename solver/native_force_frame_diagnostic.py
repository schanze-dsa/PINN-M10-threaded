"""Explicit alternative force-frame hypothesis, DISCONNECTED from production.

This is not a verified general native frame/history algorithm. Its purpose is
to falsify a particular cause of the own-prescribed native verification error.
Never use the diagnostic converted coefficients as trained or accepted fields.
"""
import numpy as np


def _basis(a):
    a=np.asarray(a,float)
    if a.ndim!=3 or a.shape[1:]!=(3,3) or not np.isfinite(a).all() or not np.allclose(a@a.swapaxes(1,2),np.eye(3),rtol=1.e-12,atol=1.e-12):
        raise ValueError('Finite orthonormal complete frame inventory required')
    if np.any(np.linalg.det(a)<0):raise ValueError('Right-handed physical frame required')
    return a


def reference_tangent_current_normal(reference_basis,current_normal):
    old=_basis(reference_basis);n=np.asarray(current_normal,float)
    if n.shape!=(len(old),3) or not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n,axis=1),1.,atol=1.e-12,rtol=1.e-12):
        raise ValueError('Complete unit current normals required')
    t=old[:,1]-np.sum(old[:,1]*n,axis=1)[:,None]*n;length=np.linalg.norm(t,axis=1)
    if np.any(length<=1.e-12):raise ValueError('Reference force tangent is singular; no arbitrary replacement')
    t=t/length[:,None]
    return np.stack([n,t,np.cross(n,t)],axis=1)


def convert_force_coefficients(coefficient,from_basis,to_basis):
    a,b=_basis(from_basis),_basis(to_basis);q=np.asarray(coefficient,float)
    if a.shape!=b.shape or q.shape!=(len(a),3) or not np.isfinite(q).all():raise ValueError('Matching finite unmodified coefficient/frame inventories required')
    return np.einsum('nk,nkj,nlj->nl',q,a,b)
