"""Finite remote-frame increment from fixed accepted geometry and pose.

Weights are an explicit caller input from the accepted surface, not silently
updated inside a current Newton iteration. Native agreement remains a separate
audit. This module never commits pose, changes nodal fields or certifies MPC.
"""
import numpy as np
from finite_remote_constraints import finite_remote_map,_vex
from finite_kinematics import rotation_z


def _pose(old_pose):
    if not isinstance(old_pose,dict) or not {'rotation','pilot_position'}.issubset(old_pose):raise ValueError('Explicit accepted remote pose required')
    R=np.asarray(old_pose['rotation'],float);p=np.asarray(old_pose['pilot_position'],float)
    if R.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(p).all() or not np.allclose(R.T@R,np.eye(3),rtol=1e-12,atol=1e-12) or not np.isclose(np.linalg.det(R),1.,rtol=1e-12,atol=1e-12):
        raise ValueError('Accepted proper rotation and finite pilot required')
    return R,p


def remote_increment_map(accepted_positions,current_positions,accepted_weights,old_pose):
    Rold,pold=_pose(old_pose);q=finite_remote_map(accepted_positions,current_positions,accepted_weights,pold)
    return dict(rotation=q['rotation']@Rold,pilot_position=q['pilot_position'],increment_rotation=q['rotation'],
        old_rotation=Rold.copy(),old_pilot_position=pold.copy(),increment_frame=q)


def remote_increment_residual(accepted_positions,current_positions,accepted_weights,old_pose,reference_pilot,angle_z):
    q=remote_increment_map(accepted_positions,current_positions,accepted_weights,old_pose);p=np.asarray(reference_pilot,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Explicit original pilot location required')
    relative=rotation_z(float(angle_z)).T@q['rotation']
    if np.trace(relative)<=1:raise ValueError('Remote trial outside unambiguous rotation branch')
    return np.r_[(q['pilot_position']-p)[:2],.5*_vex(relative-relative.T)]


def remote_increment_jacobian(accepted_positions,current_positions,accepted_weights,old_pose,reference_pilot,angle_z):
    q=remote_increment_map(accepted_positions,current_positions,accepted_weights,old_pose);frame=q['increment_frame']
    p=np.asarray(reference_pilot,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Explicit original pilot location required')
    Rinc=q['increment_rotation'];Rold=q['old_rotation'];target=rotation_z(float(angle_z));r=frame['reference_offsets'];w=frame['weights']
    lever=q['old_pilot_position']-frame['reference_center'];J=np.zeros((5,3*len(r)))
    for i in range(len(r)):
        for j,e in enumerate(np.eye(3)):
            dC=w[i]*np.outer(e,r[i]);B=Rinc.T@dC-dC.T@Rinc
            a,b,c=np.linalg.solve(frame['rotation_system'],_vex(B));Omega=np.array([[0,-c,b],[c,0,-a],[-b,a,0.]])
            dRinc=Rinc@Omega;dR=dRinc@Rold
            J[:,3*i+j]=np.r_[(w[i]*e+dRinc@lever)[:2],.5*_vex(target.T@dR-dR.T@target)]
    return J


def remote_increment_hessian_factors(accepted_positions,current_positions,accepted_weights,old_pose,reference_pilot,angle_z,reaction):
    from remote_reaction_hessian import _rotation_direction,_weighted_covariance_gradient
    eta=np.asarray(reaction,float);p=np.asarray(reference_pilot,float)
    if eta.shape!=(5,) or not np.isfinite(eta).all() or p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Five finite original-constraint reactions and pilot required')
    q=remote_increment_map(accepted_positions,current_positions,accepted_weights,old_pose);frame=q['increment_frame']
    R=q['increment_rotation'];C=frame['covariance'];Rold=q['old_rotation'];target=rotation_z(float(angle_z))@Rold.T
    if np.trace(target.T@R)<=1:raise ValueError('Remote Hessian outside unambiguous branch')
    # vex(Rold.T S Rold)=Rold.T vex(S), so the angular dual must
    # rotate as well. Omitting it differentiates a different constraint.
    dual=np.r_[eta[:2],Rold@eta[2:]];lever=q['old_pilot_position']-frame['reference_center'];H=np.empty((9,9));h=1e-30
    for k,dC in enumerate(np.eye(9).reshape(9,3,3)):
        dR=_rotation_direction(R,C,dC)
        H[:,k]=_weighted_covariance_gradient(R+1j*h*dR,C+1j*h*dC,lever,target,dual).imag/h
    if not np.isfinite(H).all() or np.linalg.norm(H-H.T)>1e-9*max(np.linalg.norm(H),1e-20):raise ValueError('Raw remote increment Hessian failed independent symmetry/finite check')
    L=np.einsum('i,ik,jl->jkil',frame['weights'],frame['reference_offsets'],np.eye(3)).reshape(9,-1)
    return L,H
