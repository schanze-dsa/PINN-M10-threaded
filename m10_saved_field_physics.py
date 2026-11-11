"""Independent algebraic checks of saved raw own fields; no native certificate.

The tolerances below bound floating-point arithmetic in identities/inequalities,
not a physical error allowance. No residual, pressure or history is modified.
Material-history integration, native controls and finite-MPC/EAS equivalence
are separate mandatory checks which these identities cannot establish.
"""
import numpy as np
EPS=np.finfo(np.float64).eps


def _finite(value,shape=None):
    a=np.asarray(value,float)
    if not np.isfinite(a).all() or (shape is not None and a.shape!=shape):raise ValueError('Matching complete finite saved fields required')
    return a


def constitutive_identity(F,strain,stress,*,E,nu):
    F,e,s=map(_finite,[F,strain,stress])
    if F.ndim<3 or F.shape[-2:]!=(3,3) or F.shape!=e.shape or F.shape!=s.shape or not F.size or not np.isscalar(E) or not np.isscalar(nu) or not np.isfinite([E,nu]).all() or E<=0 or not -1<nu<.5:
        raise ValueError('Original isotropic material and complete Gauss tensors required')
    if np.any(np.linalg.det(F)<=0):raise ValueError('Inverted deformation gradient cannot be certified')
    U,_,Vt=np.linalg.svd(F);R=U@Vt
    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));stress_local=2*mu*e+lam*np.trace(e,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)
    predicted=R@stress_local@R.swapaxes(-1,-2);delta=s-predicted
    scale=np.maximum(np.linalg.norm(s,axis=(-2,-1)),np.linalg.norm(predicted,axis=(-2,-1)))
    # Includes polar SVD/rotation contractions; zero tensors must remain zero.
    bound=1024*EPS*scale;error=np.linalg.norm(delta,axis=(-2,-1))
    symmetric=np.linalg.norm(e-e.swapaxes(-1,-2),axis=(-2,-1))<=64*EPS*np.linalg.norm(e,axis=(-2,-1))
    return dict(passed=bool(np.all(error<=bound) and np.all(symmetric)),Gauss_points=int(error.size),
        max_absolute_residual_MPa=float(error.max()),max_roundoff_bound_MPa=float(bound.max()),
        relative_residual=float(np.linalg.norm(delta)/max(np.linalg.norm(predicted),np.finfo(float).tiny)),
        failed_points=int(np.count_nonzero((error>bound)|~symmetric)),scope='saved Cauchy stress versus original isotropic relation in total-polar corotated frame only')


def cone_inequality(coefficient,*,mu):
    q=_finite(coefficient)
    if q.ndim!=2 or q.shape[1]!=3 or not len(q) or not np.isscalar(mu) or not np.isfinite(mu) or mu<=0:raise ValueError('Complete nodal traction basis and original friction coefficient required')
    tangent=np.linalg.norm(q[:,1:],axis=1);limit=mu*q[:,0];excess=tangent-limit;bound=16*EPS*np.maximum(tangent,abs(limit))
    failed=(q[:,0]<0)|(excess>bound)
    return dict(passed=bool(not failed.any()),material_points=len(q),failed_points=int(failed.sum()),
        maximum_raw_cone_excess_MPa=float(excess.max()),max_roundoff_bound_MPa=float(bound.max()))


def dissipation_inequality(coefficient,slip,old_elastic,elastic,plastic,stored_dissipation):
    q=_finite(coefficient)
    if q.ndim!=2 or q.shape[1]!=3 or not len(q):raise ValueError('Complete finite original traction basis required')
    n=len(q);ds,old,e,dp=[_finite(a,(n,2)) for a in [slip,old_elastic,elastic,plastic]];saved=_finite(stored_dissipation,(n,))
    scale=np.linalg.norm(old,axis=1)+np.linalg.norm(ds,axis=1)+np.linalg.norm(e,axis=1)
    cancellation=128*EPS*scale
    consistency=np.linalg.norm(old+ds-e-dp,axis=1)
    if np.any(consistency>cancellation):raise ValueError('Saved plastic increment is not the original return-map split')
    raw=-np.einsum('ni,ni->n',q[:,1:],dp);qn=np.linalg.norm(q[:,1:],axis=1)
    dot_bound=16*EPS*qn*np.linalg.norm(dp,axis=1)
    if np.any(abs(saved-raw)>dot_bound):raise ValueError('Saved physical dissipation differs from its actual raw traction/plastic work')
    bound=qn*cancellation+dot_bound;failed=raw < -bound
    return dict(passed=bool(not failed.any()),material_points=n,failed_points=int(failed.sum()),
        minimum_raw_dissipation_MPa_mm=float(raw.min()),max_roundoff_bound_MPa_mm=float(bound.max()),
        scope='physical -traction dot plastic increment; positive total contact work is not treated as dissipation')
