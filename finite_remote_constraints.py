"""Finite weighted deformable remote frame, with analytic rotation derivative.

This standard rigid-frame fit constrains only five collective DOFs and leaves
surface fluctuations/axial motion free. Native MPC equivalence must be checked
on deformed surfaces; rigid-rotation agreement alone is not a certificate.
"""
import numpy as np
from finite_kinematics import rotation_z


def finite_remote_map(reference,current,weights,pilot):
    X=np.asarray(reference,float);x=np.asarray(current,float);w=np.asarray(weights,float);p=np.asarray(pilot,float)
    if X.ndim!=2 or X.shape[1]!=3 or x.shape!=X.shape or w.shape!=(len(X),) or p.shape!=(3,):raise ValueError('Invalid remote geometry')
    if not all(np.isfinite(v).all() for v in [X,x,w,p]) or np.any(w<=0):raise ValueError('Nonfinite or nonpositive remote input')
    w=w/w.sum();c0=w@X;c1=w@x;r0=X-c0;r1=x-c1
    C=(r1*w[:,None]).T@r0;U,s,Vt=np.linalg.svd(C)
    R=U@np.diag([1.,1.,np.linalg.det(U@Vt)])@Vt
    H=R.T@C;L=np.trace(H)*np.eye(3)-H
    if np.linalg.eigvalsh(L)[0]<=1e-12*np.linalg.eigvalsh(L)[-1]:raise ValueError('Unobservable finite remote rotation')
    if not np.allclose(H,H.T,atol=1e-12,rtol=1e-12):raise ValueError('Remote polar stationarity failed')
    return dict(rotation=R,pilot_position=c1+R@(p-c0),reference_center=c0,current_center=c1,
                covariance=C,stretch=H,rotation_system=L,weights=w,reference_offsets=r0)


def _vex(skew):return np.array([skew[2,1],skew[0,2],skew[1,0]])


def finite_remote_residual(reference,current,weights,pilot,angle_z):
    q=finite_remote_map(reference,current,weights,pilot);R=q['rotation'];target=rotation_z(float(angle_z))
    relative=target.T@R
    if np.trace(relative)<=1.:raise ValueError('Remote rotation trial outside unambiguous local branch')
    rotation_error=.5*_vex(relative-relative.T)
    return np.r_[(q['pilot_position']-np.asarray(pilot))[:2],rotation_error]


def remote_jacobian(reference,current,weights,pilot,angle_z):
    q=finite_remote_map(reference,current,weights,pilot);R=q['rotation'];target=rotation_z(float(angle_z));r0=q['reference_offsets'];w=q['weights']
    J=np.zeros((5,3*len(r0)));lever=np.asarray(pilot)-q['reference_center']
    for i in range(len(r0)):
        for j,e in enumerate(np.eye(3)):
            dC=w[i]*np.outer(e,r0[i]);B=R.T@dC-dC.T@R
            omega=np.linalg.solve(q['rotation_system'],_vex(B));a,b,c=omega
            Omega=np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
            dR=R@Omega;translation=w[i]*e+dR@lever
            angular=.5*_vex(target.T@dR-dR.T@target)
            J[:,3*i+j]=np.r_[translation[:2],angular]
    return J
