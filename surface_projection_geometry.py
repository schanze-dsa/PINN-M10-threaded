"""Geometric weak projection on a full-coverage planar target.

Flat/folded Q4 strips have native KEYOPT4=3 checks. This is not yet a
general curved-target overlap clipper or a differentiable M10 contact map.
"""
import numpy as np
SIGNS=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])

def _shape(u,v):
    return (.25*(1+u*SIGNS[:,0])*(1+v*SIGNS[:,1]),
            .25*SIGNS[:,0]*(1+v*SIGNS[:,1]),.25*SIGNS[:,1]*(1+u*SIGNS[:,0]))

def _unit(v):
    size=np.linalg.norm(v,axis=-1)
    if np.any(size<=1e-14):raise ValueError('Degenerate or cancelling surface normals')
    return v/size[...,None]

def nodal_contact_normals(vertices,faces):
    X=np.asarray(vertices,float);faces=np.asarray(faces,int)
    if X.ndim!=2 or X.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=4:raise ValueError('Expected oriented Q4 surface')
    if not np.isfinite(X).all() or np.any(faces<0) or np.any(faces>=len(X)):raise ValueError('Invalid surface')
    T=X[faces];n=np.zeros_like(X);active=np.zeros(len(X),bool)
    for k,(u,v) in enumerate(SIGNS):
        _,du,dv=_shape(u,v);normal=_unit(np.cross(np.einsum('k,nkj->nj',du,T),np.einsum('k,nkj->nj',dv,T)))
        np.add.at(n,faces[:,k],normal);active[faces[:,k]]=True
    if not active.all():raise ValueError('Surface must be compact: uncovered nodes require separate handling')
    return _unit(n)

def full_overlap_plane_gap(vertices,faces,target_point,target_normal,order=4):
    X=np.asarray(vertices,float);faces=np.asarray(faces,int);point=np.asarray(target_point,float);nt=_unit(np.asarray(target_normal,float))
    n=nodal_contact_normals(X,faces);rays=_unit(n[faces].sum(1));den=rays@nt
    if np.any(den<=1e-12):raise ValueError('Parallel or backward target projection')
    q,w=np.polynomial.legendre.leggauss(order);numerator=np.zeros(len(X));area=np.zeros(len(X));T=X[faces]
    for u,wu in zip(q,w):
        for v,wv in zip(q,w):
            N,du,dv=_shape(u,v);x=np.einsum('k,nkj->nj',N,T)
            cross=np.cross(np.einsum('k,nkj->nj',du,T),np.einsum('k,nkj->nj',dv,T))
            # The integration domain is the auxiliary projection plane.
            jac=np.sum(cross*rays,axis=1)
            if np.any(jac<=0):raise ValueError('Folded or reversed auxiliary projection')
            lam=((point-x)@nt)/den;relative=lam[:,None]*rays
            g=np.einsum('nkj,nj->nk',n[faces],relative)
            a=wu*wv*jac
            for k in range(4):
                np.add.at(numerator,faces[:,k],a*N[k]*g[:,k]);np.add.at(area,faces[:,k],a*N[k])
    if np.any(area<=0):raise ValueError('Uncovered weak constraint')
    return numerator/area,area
