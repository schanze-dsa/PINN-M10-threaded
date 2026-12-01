"""Convex projected-Q4 pair integration; pairing/visibility are caller duties.

No target search, multilayer visibility resolution, pinball, history, moving
active set or gradient is implemented here. Never sum overlapping target layers.
"""
import numpy as np
from surface_projection_geometry import _unit,SIGNS

def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def _polygon(v):
    v=np.asarray(v,float);signed=np.sum(cross2(v,np.roll(v,-1,axis=0)))/2
    if abs(signed)<1e-14:return np.empty((0,2))
    if signed<0:v=v[::-1]
    if np.any(cross2(np.roll(v,-1,axis=0)-v,np.roll(v,-2,axis=0)-np.roll(v,-1,axis=0))< -1e-12):
        raise ValueError('Nonconvex auxiliary-plane polygon')
    return v

def clip_polygon(subject,boundary):
    poly=_polygon(subject);clip=_polygon(boundary)
    if len(poly)==0 or len(clip)==0:return np.empty((0,2))
    for a,b in zip(clip,np.roll(clip,-1,axis=0)):
        result=[];edge=b-a
        for start,end in zip(poly,np.roll(poly,-1,axis=0)):
            # The intersection below solves signed distance == 0. Classify
            # against that same plane: a tolerance-expanded inside test can
            # mark two negative distances as straddling and extrapolate t<0.
            ds=cross2(edge,start-a);de=cross2(edge,end-a);inside_s=ds>=0.;inside_e=de>=0.
            if inside_s!=inside_e:
                if abs(ds-de)<1e-20:raise ValueError('Unresolved clipping intersection')
                result.append(start+(end-start)*ds/(ds-de))
            if inside_e:result.append(end)
        poly=np.array(result).reshape(-1,2)
        if len(poly)<3:return np.empty((0,2))
    return poly

def inverse_shape(vertices,points):
    uv=np.zeros((len(points),2))
    for _ in range(20):
        u=uv[:,0,None];v=uv[:,1,None]
        N=.25*(1+u*SIGNS[:,0])*(1+v*SIGNS[:,1])
        du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);dv=.25*SIGNS[:,1]*(1+u*SIGNS[:,0])
        residual=N@vertices-points
        if np.max(abs(residual))<1e-12:break
        J=np.stack([du@vertices,dv@vertices],axis=2)
        if np.any(abs(np.linalg.det(J))<1e-14):raise ValueError('Singular projected Q4')
        uv-=np.linalg.solve(J,residual)
    else:raise ValueError('Projected Q4 inverse did not converge')
    if np.any(abs(uv)>1+1e-8):raise ValueError('Overlap quadrature outside Q4')
    return N

def front_overlap_possible(target,source,max_depth=14):
    """Conservative Q4 parameter-box rejection of purely backfacing overlap.

    A bilinear image lies in its corner convex hull. Its signed Jacobian is
    affine in (u,v), so corner bounds retain every potentially frontfacing box.
    An unresolved box returns True; this never licenses dropping a real layer.
    """
    from scipy.spatial import ConvexHull
    from scipy.spatial.qhull import QhullError
    stack=[(-1.,1.,-1.,1.,0)]
    while stack:
        lo,hi,bottom,top,depth=stack.pop()
        u=np.array([lo,hi,hi,lo])[:,None];v=np.array([bottom,bottom,top,top])[:,None]
        N=.25*(1+u*SIGNS[:,0])*(1+v*SIGNS[:,1])
        du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);dv=.25*SIGNS[:,1]*(1+u*SIGNS[:,0])
        image=N@target;jac=cross2(du@target,dv@target)
        if jac.min()>1e-14:continue  # entirely backfacing
        if np.any(image.max(0)<source.min(0)-1e-13) or np.any(source.max(0)<image.min(0)-1e-13):continue
        try:hull=image[ConvexHull(image).vertices]
        except QhullError:return True  # conservative on unresolved degeneracy
        possible=clip_polygon(source,hull)
        if len(possible)<3 or abs(np.sum(cross2(possible,np.roll(possible,-1,axis=0))))<2e-14:continue
        if jac.max()< -1e-14 or depth>=max_depth:return True
        mid=(lo+hi)/2;center=(bottom+top)/2
        stack.extend([(lo,mid,bottom,center,depth+1),(mid,hi,bottom,center,depth+1),
                      (mid,hi,center,top,depth+1),(lo,mid,center,top,depth+1)])
    return False

def integrate_quad_overlap(source,target,ray,nodal_normals,order=6,material_matrices=False):
    S=np.asarray(source,float);T=np.asarray(target,float);q=_unit(np.asarray(ray,float));n=np.asarray(nodal_normals,float)
    if S.shape!=(4,3) or T.shape!=(4,3) or n.shape!=(4,3):raise ValueError('Expected two Q4s and four nodal normals')
    axis=np.eye(3)[np.argmin(abs(q))];e1=_unit(np.cross(axis,q));e2=np.cross(q,e1);B=np.stack([e1,e2],axis=1);origin=S.mean(0)
    numerator=np.zeros(4);area=np.zeros(4);total=0.;count=0;ray_min=np.inf;ray_max=-np.inf
    Wss=np.zeros((4,4));Wst=np.zeros((4,4))
    s=(S-origin)@B;t=(T-origin)@B
    # Bilinear patches stay inside the convex hull of their projected corners.
    # Disjoint bounding boxes therefore certify zero overlap even when an
    # unrelated target's own projection is nonconvex or folded.
    if np.any(s.max(0)<t.min(0)-1e-13) or np.any(t.max(0)<s.min(0)-1e-13):
        return numerator,area,dict(projected_area=0.,points=0)
    _polygon(s)  # A folded SOURCE projection cannot be bypassed.
    try:polygon=clip_polygon(s,t)
    except ValueError:
        from scipy.spatial import ConvexHull
        hull=t[ConvexHull(t).vertices];possible=clip_polygon(s,hull)
        if len(possible)<3 or abs(np.sum(cross2(possible,np.roll(possible,-1,axis=0))))<2e-14:
            return numerator,area,dict(projected_area=0.,points=0)
        if not front_overlap_possible(t,s):return numerator,area,dict(projected_area=0.,points=0)
        raise  # Nonconvex target with a possible physical overlap remains unsupported.
    if len(polygon)<3:return numerator,area,dict(projected_area=0.,points=0)
    points,weights=np.polynomial.legendre.leggauss(order);points=(points+1)/2;weights=weights/2
    r,v=np.meshgrid(points,points,indexing='ij');wr,wv=np.meshgrid(weights,weights,indexing='ij');r=r.ravel();v=v.ravel();w0=(wr*wv).ravel()
    for i in range(1,len(polygon)-1):
        a,b,c=polygon[[0,i,i+1]];det=abs(cross2(b-a,c-a))
        if det<1e-15:continue
        z=a+r[:,None]*(b-a)+(1-r)[:,None]*v[:,None]*(c-a);w=w0*(1-r)*det
        Ns=inverse_shape(s,z);Nt=inverse_shape(t,z);rel=Nt@T-Ns@S
        if np.max(abs(rel@B))>1e-9:raise ValueError('Projection ray mismatch')
        g=rel@n.T;numerator+=np.sum(w[:,None]*Ns*g,axis=0);area+=np.sum(w[:,None]*Ns,axis=0)
        if material_matrices:
            Wss+=Ns.T@(w[:,None]*Ns);Wst+=Ns.T@(w[:,None]*Nt)
        distance=rel@q;ray_min=min(ray_min,float(distance.min()));ray_max=max(ray_max,float(distance.max()))
        total+=float(w.sum());count+=len(w)
    result=dict(projected_area=total,points=count,ray_distance_min_mm=ray_min,ray_distance_max_mm=ray_max)
    if material_matrices:result.update(source_material_matrix=Wss,target_material_matrix=Wst)
    return numerator,area,result
