"""Exact Euclidean closest point on oriented triangles; geometry-only CPU module.

Not yet ANSYS-equivalent projection or a differentiable PINN residual. History
is anchored to slave material IDs and previous target barycentric coordinates,
never copied from the new nearest spatial point.
"""
import numpy as np
from scipy.spatial import cKDTree

def _closest(q,T):
    a=T[:,0];u=T[:,1]-a;v=T[:,2]-a;n=np.cross(u,v);nn=np.sum(n*n,axis=1)
    proj=q-(np.sum((q-a)*n,axis=1)/nn)[:,None]*n
    uu=np.sum(u*u,1);uv=np.sum(u*v,1);vv=np.sum(v*v,1);w=proj-a;wu=np.sum(w*u,1);wv=np.sum(w*v,1);det=uu*vv-uv*uv
    b1=(wu*vv-wv*uv)/det;b2=(wv*uu-wu*uv)/det
    bary=np.c_[1-b1-b2,b1,b2];inside=(bary>=0).all(1)
    candidates=[];weights=[]
    for i,j in [(0,1),(1,2),(2,0)]:
        edge=T[:,j]-T[:,i];s=np.clip(np.sum((q-T[:,i])*edge,1)/np.sum(edge*edge,1),0,1)
        candidates.append(T[:,i]+s[:,None]*edge);b=np.zeros((len(T),3));b[:,i]=1-s;b[:,j]=s;weights.append(b)
    cand=np.stack(candidates,1);ib=np.argmin(np.sum((cand-q)**2,2),axis=1)
    closest=cand[np.arange(len(T)),ib];bw=np.stack(weights,1)[np.arange(len(T)),ib]
    closest[inside]=proj[inside];bw[inside]=bary[inside]
    return closest,bw,n/np.sqrt(nn)[:,None]

class SurfaceSearch:
    def __init__(self,vertices,triangles):
        self.vertices=np.asarray(vertices,float);self.faces=np.asarray(triangles,int);self.T=self.vertices[self.faces]
        area2=np.linalg.norm(np.cross(self.T[:,1]-self.T[:,0],self.T[:,2]-self.T[:,0]),axis=1)
        if not len(area2) or np.any(area2<1e-14):raise ValueError('Degenerate/empty triangle surface')
        self.center=self.T.mean(1);self.radius=np.linalg.norm(self.T-self.center[:,None],axis=2).max(1);self.maxradius=float(self.radius.max());self.tree=cKDTree(self.center)
    def query(self,points,exhaustive=False):
        q=np.asarray(points,float).reshape(-1,3);rows=[]
        for point in q:
            if exhaustive:ids=np.arange(len(self.T))
            else:
                _,j=self.tree.query(point);near,_,_=_closest(point,self.T[j:j+1]);upper=np.linalg.norm(near[0]-point)
                # Any triangle closer than upper must have its centroid within
                # upper+its bounding radius, hence this is globally certified.
                ids=np.asarray(self.tree.query_ball_point(point,upper+self.maxradius+1e-12),int)
                lb=np.maximum(0,np.linalg.norm(self.center[ids]-point,axis=1)-self.radius[ids]);ids=ids[lb<=upper+1e-12]
            c,b,n=_closest(point,self.T[ids]);ds=np.linalg.norm(c-point,axis=1);j=int(np.argmin(ds));rows.append((int(ids[j]),c[j],b[j],n[j],ds[j]))
        return dict(query=q,triangle=np.array([r[0] for r in rows]),closest=np.array([r[1] for r in rows]),barycentric=np.array([r[2] for r in rows]),normal=np.array([r[3] for r in rows]),distance=np.array([r[4] for r in rows]),signed_gap=np.array([(p-r[1])@r[3] for p,r in zip(q,rows)]))

def objective_slip_increment(slave_old,slave_new,target_old,target_new,faces,old_triangle,old_barycentric,frame_rotation,normal_new):
    """Increment vs the SAME previous target material location.

    Caller supplies objective rotation from target deformation, and must handle
    contact activation/recontact events separately. Does not reset history.
    """
    R=np.asarray(frame_rotation,float)
    if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-12) or np.linalg.det(R)<0:raise ValueError('Proper contact-frame rotation required')
    conn=np.asarray(faces)[old_triangle];b=np.asarray(old_barycentric)
    if np.any(b< -1e-12) or not np.allclose(b.sum(1),1,atol=1e-12):raise ValueError('Invalid material coordinates')
    y0=np.einsum('ni,nij->nj',b,np.asarray(target_old)[conn]);y1=np.einsum('ni,nij->nj',b,np.asarray(target_new)[conn])
    n=np.asarray(normal_new);np.testing.assert_allclose(np.sum(n*n,1),1,atol=1e-12)
    relative=(np.asarray(slave_new)-y1)-(np.asarray(slave_old)-y0)@R.T
    return relative-np.sum(relative*n,1)[:,None]*n
