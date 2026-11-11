"""Reference-surface Q4 importance sampling, geometry only, no solution labels."""
import numpy as np
SIGNS=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)
def q4_areas(vertices,faces,order=4):
    T=np.asarray(vertices)[np.asarray(faces)];q,w=np.polynomial.legendre.leggauss(order);area=np.zeros(len(T))
    for i,xi in enumerate(q):
        for j,eta in enumerate(q):
            dx=.25*SIGNS[:,0]*(1+SIGNS[:,1]*eta);dy=.25*SIGNS[:,1]*(1+SIGNS[:,0]*xi)
            cross=np.cross(np.einsum('k,nkj->nj',dx,T),np.einsum('k,nkj->nj',dy,T));area+=w[i]*w[j]*np.linalg.norm(cross,axis=1)
    return area

def sample_q4(vertices,faces,count,rng):
    vertices=np.asarray(vertices);faces=np.asarray(faces);area=q4_areas(vertices,faces)
    if np.any(area<=1e-14):raise ValueError('Degenerate source face')
    ix=rng.choice(len(faces),count,replace=True,p=area/area.sum());T=vertices[faces[ix]];uv=rng.uniform(-1,1,(count,2))
    N=.25*(1+uv[:,0,None]*SIGNS[:,0])*(1+uv[:,1,None]*SIGNS[:,1]);dx=.25*SIGNS[:,0]*(1+uv[:,1,None]*SIGNS[:,1]);dy=.25*SIGNS[:,1]*(1+uv[:,0,None]*SIGNS[:,0])
    cross=np.cross(np.einsum('nk,nkj->nj',dx,T),np.einsum('nk,nkj->nj',dy,T));J=np.linalg.norm(cross,axis=1)
    if np.any(J<=1e-14):raise ValueError('Degenerate sampled surface point')
    return dict(slave=np.einsum('nk,nkj->nj',N,T),slave_normal=cross/J[:,None],sampling_weight=4*J/area[ix],source_face=ix,source_uv=uv)
