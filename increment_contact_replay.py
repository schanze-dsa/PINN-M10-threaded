"""Independent incremental law audit; never changes forces or accepts a step.

The material-frame rotation is an explicit convected-frame choice, not a claim
that native ANSYS history transport is already verified on every loading path.
Signed physical dissipation uses actual traction and return-map plastic slip;
the algorithmic return-map dissipation is retained separately.
"""
import numpy as np


def transport_old_elastic(old_global,old_frame,current_frame):
    e=np.asarray(old_global,float);To=np.asarray(old_frame,float);Tn=np.asarray(current_frame,float)
    n=len(e)
    if e.shape!=(n,3) or To.shape!=(n,2,3) or Tn.shape!=(n,2,3) or not all(np.isfinite(v).all() for v in [e,To,Tn]):
        raise ValueError('Finite complete old memory and two material frames required')
    for T in [To,Tn]:
        if not np.allclose(T@T.swapaxes(-1,-2),np.eye(2),rtol=1e-12,atol=1e-12):raise ValueError('Orthonormal material frames required')
    no=np.cross(To[:,0],To[:,1]);nn=np.cross(Tn[:,0],Tn[:,1])
    if np.any(abs(np.einsum('ni,ni->n',no,e))>1e-10*np.maximum(np.linalg.norm(e,axis=1),1e-12)):
        raise ValueError('Old memory has a normal component; never project it away')
    R=Tn.swapaxes(-1,-2)@To+nn[:,:,None]*no[:,None,:]
    local=np.einsum('nij,nj->ni',To,e)
    return dict(old_local_mm=local,transported_global_mm=np.einsum('nij,nj->ni',R,e),rotation=R)


def replay_contact(coefficient,gap,slip,old_elastic,*,mu,kn,kt_floor,slto,normal_multiplier_history):
    q=np.asarray(coefficient,float);g=np.asarray(gap,float);ds=np.asarray(slip,float);old=np.asarray(old_elastic,float)
    n=len(q);aug=np.asarray(normal_multiplier_history,float)
    if q.shape!=(n,3) or g.shape!=(n,) or ds.shape!=(n,2) or old.shape!=(n,2) or aug.shape!=(n,):raise ValueError('Contact arrays must share complete material inventory')
    if not all(np.isfinite(v).all() for v in [q,g,ds,old,aug]) or np.any(q[:,0]<0) or np.any(aug<0):raise ValueError('Finite nonnegative pressure/augmentation and finite old history required')
    controls=[]
    for value in [mu,kn,kt_floor,slto]:
        try:a=np.broadcast_to(np.asarray(value,float),(n,))
        except ValueError as error:raise ValueError('Contact control inventory mismatch') from error
        if not np.isfinite(a).all() or np.any(a<=0):raise ValueError('Strictly positive finite controls required')
        controls.append(a)
    mu,kn,floor,slto=controls;p=q[:,0];kt=np.maximum(floor,mu*p/slto)
    trial_elastic=old+ds;trial=-kt[:,None]*trial_elastic;norm=np.linalg.norm(trial,axis=1);limit=mu*p
    factor=np.ones(n);np.divide(limit,norm,out=factor,where=norm>0);factor=np.minimum(factor,1.)
    law=trial*factor[:,None];elastic=-law/kt[:,None];plastic=trial_elastic-elastic
    return dict(kt_MPa_per_mm=kt,law_MPa=law,candidate_elastic_local_mm=elastic,plastic_increment_mm=plastic,
        normal_residual_MPa=p-np.maximum(aug-kn*g,0),normal_ideal_residual_MPa=p-np.maximum(p-kn*g,0),
        friction_residual_MPa=q[:,1:]-law,traction_increment_work_MPa_mm=np.einsum('ni,ni->n',q[:,1:],ds),
        physical_dissipation_MPa_mm=-np.einsum('ni,ni->n',q[:,1:],plastic),
        return_map_dissipation_MPa_mm=-np.einsum('ni,ni->n',law,plastic))
