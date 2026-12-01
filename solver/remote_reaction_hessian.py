"""Reaction-weighted finite remote Hessian through nine covariance variables.

This differentiates the existing weighted remote frame, not a proof of native
MPC equivalence. No symmetric projection is applied to the raw Hessian.
"""
import numpy as np
from finite_remote_constraints import finite_remote_map,_vex
from finite_kinematics import rotation_z


def _hat(omega):
    a,b,c=omega
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]],dtype=omega.dtype)


def _rotation_direction(R,C,dC):
    H=R.T@C;system=np.trace(H)*np.eye(3)-H
    omega=np.linalg.solve(system,_vex(R.T@dC-dC.T@R))
    return R@_hat(omega)


def _weighted_covariance_gradient(R,C,lever,target,eta):
    result=[]
    for dC in np.eye(9).reshape(9,3,3):
        dR=_rotation_direction(R,C,dC)
        dp=dR@lever
        dr=.5*_vex(target.T@dR-dR.T@target)
        result.append(eta[:2]@dp[:2]+eta[2:]@dr)
    return np.asarray(result)


def weighted_remote_hessian_factors(reference,current,weights,pilot,angle_z,reaction):
    eta=np.asarray(reaction,float)
    if eta.shape!=(5,) or not np.isfinite(eta).all():raise ValueError('Expected five finite remote reactions')
    q=finite_remote_map(reference,current,weights,pilot)
    R=q['rotation'];C=q['covariance'];lever=np.asarray(pilot)-q['reference_center']
    target=rotation_z(float(angle_z))
    if np.trace(target.T@R)<=1.:raise ValueError('Remote Hessian outside the local rotation branch')
    Hc=np.empty((9,9));step=1e-30
    for k,dC in enumerate(np.eye(9).reshape(9,3,3)):
        dR=_rotation_direction(R,C,dC)
        # The first-order exact polar direction suffices for a complex-step
        # derivative of the analytic gradient; no SVD is taken at complex C.
        Hc[:,k]=_weighted_covariance_gradient(R+1j*step*dR,C+1j*step*dC,lever,target,eta).imag/step
    if not np.isfinite(Hc).all() or np.linalg.norm(Hc-Hc.T)>1e-9*max(np.linalg.norm(Hc),1.e-20):
        raise ValueError('Raw finite remote Hessian failed symmetry/finite verification')
    L=np.einsum('i,ik,jl->jkil',q['weights'],q['reference_offsets'],np.eye(3)).reshape(9,-1)
    return L,Hc


def weighted_remote_hessian(reference,current,weights,pilot,angle_z,reaction):
    L,Hc=weighted_remote_hessian_factors(reference,current,weights,pilot,angle_z,reaction)
    return L.T@Hc@L
