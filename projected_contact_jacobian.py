"""AD of one recorded convex overlap branch, including every geometric factor.

Discrete target search/visibility and branch changes are not differentiated.
They must be checked/re-recorded. Multipliers conjugate to g are nodal forces.
"""
import numpy as np
import tensorflow as tf
from surface_projection_geometry import nodal_contact_normals,_unit,SIGNS
from projected_overlap import cross2,_polygon

def _frame(S,T,q,axis):
    a=np.eye(3)[axis];e=_unit(np.cross(a,q));B=np.stack([e,np.cross(q,e)],axis=1);origin=S.mean(0)
    return (S-origin)@B,(T-origin)@B

def _record(s,t):
    _polygon(s);_polygon(t)
    if np.sum(cross2(s,np.roll(s,-1,axis=0)))<=0:raise ValueError('Reversed source')
    order=list(range(4)) if np.sum(cross2(t,np.roll(t,-1,axis=0)))>0 else list(range(3,-1,-1))
    poly=[(('S',i),s[i]) for i in range(4)]
    for j,k in zip(order,order[1:]+order[:1]):
        result=[];a=t[j];edge=t[k]-a
        for (es,start),(ee,end) in zip(poly,poly[1:]+poly[:1]):
            # Match clip_polygon and the exact-zero AD/complex replay
            # intersection. A shifted inside tolerance causes extrapolation.
            ds=cross2(edge,start-a);de=cross2(edge,end-a);ins=ds>=0.;ine=de>=0.
            if ins!=ine:result.append((('I',es,ee,j,k),start+(end-start)*ds/(ds-de)))
            if ine:result.append((ee,end))
        poly=result
        if len(poly)<3:return (),()
    expr=tuple(e for e,_ in poly);v=np.array([x for _,x in poly]);triangles=[]
    for i in range(1,len(v)-1):
        if cross2(v[i]-v[0],v[i+1]-v[0])>1e-15:triangles.append((0,i,i+1))
    return expr,tuple(triangles)

def _unit_tf(x):return x/tf.sqrt(tf.reduce_sum(x*x,axis=-1,keepdims=True))
def _cross2_tf(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def _shape_tf(uv):
    signs=tf.constant(SIGNS,tf.float64);u=uv[:,0,None];v=uv[:,1,None]
    return (.25*(1+u*signs[:,0])*(1+v*signs[:,1]),
            .25*signs[:,0]*(1+v*signs[:,1]),.25*signs[:,1]*(1+u*signs[:,0]))

def _inverse_tf(vertices,points):
    uv=tf.zeros_like(points)
    for _ in range(8):
        N,du,dv=_shape_tf(uv);r=tf.matmul(N,vertices)-points;a=tf.matmul(du,vertices);b=tf.matmul(dv,vertices)
        det=_cross2_tf(a,b);step=tf.stack([_cross2_tf(r,b)/det,_cross2_tf(a,r)/det],axis=1);uv=uv-step
    N,_,_=_shape_tf(uv)
    tf.debugging.assert_less(tf.reduce_max(tf.abs(tf.matmul(N,vertices)-points)),tf.constant(1e-10,tf.float64))
    return N

class RecordedProjection:
    def __init__(self,xs,source_faces,xt,target_faces,pairs,order=4,output_nodes=None):
        self.faces=np.asarray(source_faces,int);self.targets=np.asarray(target_faces,int);self.pairs=list(pairs)
        self.ns=len(xs);self.nt=len(xt);self.nodes=np.unique(self.faces[[s for s,_ in pairs]])
        if output_nodes is not None:
            selected=np.asarray(output_nodes,int)
            if not np.isin(selected,self.nodes).all():raise ValueError('Requested node has no overlap support')
            self.nodes=selected
        n=nodal_contact_normals(xs,self.faces);rays=_unit(n[self.faces].sum(1));self.records=[]
        for s,t in self.pairs:
            axis=int(np.argmin(abs(rays[s])));a,b=_frame(np.asarray(xs)[self.faces[s]],np.asarray(xt)[self.targets[t]],rays[s],axis)
            program,triangles=_record(a,b);self.records.append((axis,program,triangles))
        q,w=np.polynomial.legendre.leggauss(order);q=(q+1)/2;w=w/2
        r,v=np.meshgrid(q,q,indexing='ij');a,b=np.meshgrid(w,w,indexing='ij')
        self.r=tf.constant(r.ravel()[:,None],tf.float64);self.v=tf.constant(v.ravel()[:,None],tf.float64)
        self.w=tf.constant((a*b).ravel(),tf.float64)

    def topology_matches(self,xs,xt):
        try:
            n=nodal_contact_normals(xs,self.faces);rays=_unit(n[self.faces].sum(1))
            for (s,t),(axis,program,triangles) in zip(self.pairs,self.records):
                a,b=_frame(np.asarray(xs)[self.faces[s]],np.asarray(xt)[self.targets[t]],rays[s],axis)
                if _record(a,b)!=(program,triangles):return False
            return True
        except ValueError:return False

    def values(self,xs,xt):
        T=tf.gather(xs,self.faces);norm=tf.zeros_like(xs)
        for k,(u,v) in enumerate(SIGNS):
            du=tf.constant(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]),tf.float64)
            dv=tf.constant(.25*SIGNS[:,1]*(1+u*SIGNS[:,0]),tf.float64)
            a=tf.einsum('k,nkj->nj',du,T);b=tf.einsum('k,nkj->nj',dv,T);n=_unit_tf(tf.linalg.cross(a,b))
            norm+=tf.math.unsorted_segment_sum(n,self.faces[:,k],self.ns)
        norm=_unit_tf(norm);rays=_unit_tf(tf.reduce_sum(tf.gather(norm,self.faces),axis=1))
        numerator=tf.zeros([self.ns],tf.float64);area=tf.zeros([self.ns],tf.float64)
        for (si,ti),(axis,program,triangles) in zip(self.pairs,self.records):
            if not triangles:continue
            face=self.faces[si];S=tf.gather(xs,face);T=tf.gather(xt,self.targets[ti]);q=rays[si]
            e1=_unit_tf(tf.linalg.cross(tf.constant(np.eye(3)[axis],tf.float64),q));e2=tf.linalg.cross(q,e1)
            B=tf.stack([e1,e2],axis=1);origin=tf.reduce_mean(S,axis=0);s=tf.matmul(S-origin,B);t=tf.matmul(T-origin,B)
            memo={}
            def point(expr):
                if expr in memo:return memo[expr]
                if expr[0]=='S':value=s[expr[1]]
                else:
                    start=point(expr[1]);end=point(expr[2]);a=t[expr[3]];edge=t[expr[4]]-a
                    ds=_cross2_tf(edge,start-a);de=_cross2_tf(edge,end-a);value=start+(end-start)*ds/(ds-de)
                memo[expr]=value;return value
            polygon=[point(e) for e in program];n=tf.gather(norm,face);num=tf.zeros([4],tf.float64);mass=tf.zeros([4],tf.float64)
            for ia,ib,ic in triangles:
                a,b,c=polygon[ia],polygon[ib],polygon[ic];det=_cross2_tf(b-a,c-a)
                tf.debugging.assert_greater(det,tf.constant(0.,tf.float64))
                z=a+self.r*(b-a)+(1-self.r)*self.v*(c-a);w=self.w*(1-self.r[:,0])*det
                Ns=_inverse_tf(s,z);Nt=_inverse_tf(t,z);rel=tf.matmul(Nt,T)-tf.matmul(Ns,S);g=tf.matmul(rel,n,transpose_b=True)
                num+=tf.reduce_sum(w[:,None]*Ns*g,axis=0);mass+=tf.reduce_sum(w[:,None]*Ns,axis=0)
            numerator+=tf.math.unsorted_segment_sum(num,face,self.ns);area+=tf.math.unsorted_segment_sum(mass,face,self.ns)
        m=tf.gather(area,self.nodes);tf.debugging.assert_greater(tf.reduce_min(m),tf.constant(0.,tf.float64))
        return tf.gather(numerator,self.nodes)/m,m

    def linearize(self,xs,xt):
        if len(self.nodes)*3*(self.ns+self.nt)>2000000:
            raise ValueError('Dense local Jacobian limit exceeded; assemble sparse neighborhood blocks instead')
        if not self.topology_matches(xs,xt):raise ValueError('Projection topology changed; re-record the geometry branch')
        with tf.device('/CPU:0'):
            a=tf.convert_to_tensor(xs,tf.float64);b=tf.convert_to_tensor(xt,tf.float64)
            with tf.GradientTape(persistent=True) as tape:
                tape.watch([a,b]);g,m=self.values(a,b)
            J=tape.jacobian(g,[a,b],experimental_use_pfor=False,unconnected_gradients=tf.UnconnectedGradients.ZERO)
            M=tape.jacobian(m,[a,b],experimental_use_pfor=False,unconnected_gradients=tf.UnconnectedGradients.ZERO)
            nc=len(self.nodes);pack=lambda v:np.concatenate([x.numpy().reshape(nc,-1) for x in v],axis=1)
            result=g.numpy(),m.numpy(),pack(J),pack(M);del tape;return result
