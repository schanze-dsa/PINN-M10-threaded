"""Objective incremental material motion averaged on the CURRENT overlap.

Old accepted coordinates are immutable inputs. Current clipping, inverse maps,
material weights, projected area and source tangent frames are differentiated.
This is a local recorded branch, not a contact/history acceptance certificate.
"""
import numpy as np
import tensorflow as tf
from projected_contact_jacobian import RecordedProjection,_unit_tf,_cross2_tf,_inverse_tf
from surface_projection_geometry import SIGNS,nodal_contact_normals,_unit


def _normals_tf(xs,faces):
    T=tf.gather(xs,faces);norm=tf.zeros_like(xs)
    for k,(u,v) in enumerate(SIGNS):
        du=tf.constant(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]),tf.float64)
        dv=tf.constant(.25*SIGNS[:,1]*(1+u*SIGNS[:,0]),tf.float64)
        normal=_unit_tf(tf.linalg.cross(tf.einsum('k,nkj->nj',du,T),tf.einsum('k,nkj->nj',dv,T)))
        norm+=tf.math.unsorted_segment_sum(normal,faces[:,k],tf.shape(xs)[0])
    return _unit_tf(norm)


class RecordedMaterialProjection(RecordedProjection):
    def __init__(self,xs,source_faces,xt,target_faces,pairs,old_source,old_target,order=6,output_nodes=None):
        super().__init__(xs,source_faces,xt,target_faces,pairs,order=order,output_nodes=output_nodes)
        old_source=np.asarray(old_source,float);old_target=np.asarray(old_target,float)
        if old_source.shape!=(self.ns,3) or old_target.shape!=(self.nt,3) or not np.isfinite(old_source).all() or not np.isfinite(old_target).all():
            raise ValueError('Old accepted material coordinates must match current topology')
        self.old_source=tf.constant(old_source,tf.float64);self.old_target=tf.constant(old_target,tf.float64)
        self.anchors=[tuple(map(int,np.argwhere(self.faces==node)[0])) for node in self.nodes]
        n=nodal_contact_normals(old_source,self.faces);basis=[]
        for node,(f,k) in zip(self.nodes,self.anchors):
            _,v=SIGNS[k];du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);d=du@old_source[self.faces[f]]
            t1=_unit(d-n[node]*(d@n[node]));basis.append([t1,np.cross(n[node],t1)])
        self.old_basis=tf.constant(np.array(basis),tf.float64)

    def values(self,xs,xt):
        norm=_normals_tf(xs,self.faces);rays=_unit_tf(tf.reduce_sum(tf.gather(norm,self.faces),axis=1))
        numerator=tf.zeros([self.ns,3],tf.float64);old_numerator=tf.zeros_like(numerator);area=tf.zeros([self.ns],tf.float64)
        for (si,ti),(axis,program,triangles) in zip(self.pairs,self.records):
            if not triangles:continue
            face=self.faces[si];target=self.targets[ti];S=tf.gather(xs,face);T=tf.gather(xt,target);q=rays[si]
            So=tf.gather(self.old_source,face);To=tf.gather(self.old_target,target);old_origin=tf.reduce_mean(So,0)
            e1=_unit_tf(tf.linalg.cross(tf.constant(np.eye(3)[axis],tf.float64),q));e2=tf.linalg.cross(q,e1)
            B=tf.stack([e1,e2],axis=1);origin=tf.reduce_mean(S,0);s=tf.matmul(S-origin,B);t=tf.matmul(T-origin,B);memo={}
            def point(expr):
                if expr in memo:return memo[expr]
                if expr[0]=='S':value=s[expr[1]]
                else:
                    start=point(expr[1]);end=point(expr[2]);a=t[expr[3]];edge=t[expr[4]]-a
                    ds=_cross2_tf(edge,start-a);de=_cross2_tf(edge,end-a);value=start+(end-start)*ds/(ds-de)
                memo[expr]=value;return value
            polygon=[point(e) for e in program];num=tf.zeros([4,3],tf.float64);oldnum=tf.zeros_like(num);mass=tf.zeros([4],tf.float64)
            for ia,ib,ic in triangles:
                a,b,c=polygon[ia],polygon[ib],polygon[ic];det=_cross2_tf(b-a,c-a)
                tf.debugging.assert_positive(det,message='Recorded material overlap triangle reversed')
                z=a+self.r*(b-a)+(1-self.r)*self.v*(c-a);w=self.w*(1-self.r[:,0])*det
                Ns=_inverse_tf(s,z);Nt=_inverse_tf(t,z)
                # Partition of unity permits recentering the old relative
                # vector. Accumulate displacement increments before dividing
                # by a possibly tiny support mass; no large-coordinate
                # subtraction of two averaged positions is needed.
                delta=tf.matmul(Nt,T-To)-tf.matmul(Ns,S-So)
                oldrel=tf.matmul(Nt,To-old_origin)-tf.matmul(Ns,So-old_origin);weights=w[:,None]*Ns
                num+=tf.einsum('qi,qj->ij',weights,delta);oldnum+=tf.einsum('qi,qj->ij',weights,oldrel)
                mass+=tf.reduce_sum(weights,0)
            numerator+=tf.math.unsorted_segment_sum(num,face,self.ns)
            old_numerator+=tf.math.unsorted_segment_sum(oldnum,face,self.ns)
            area+=tf.math.unsorted_segment_sum(mass,face,self.ns)
        m=tf.gather(area,self.nodes);tf.debugging.assert_positive(m,message='Material query has no current support')
        relative=tf.gather(numerator,self.nodes)/m[:,None];oldrelative=tf.gather(old_numerator,self.nodes)/m[:,None]
        basis=[]
        for node,(f,k) in zip(self.nodes,self.anchors):
            _,v=SIGNS[k];du=tf.constant(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]),tf.float64)
            d=tf.einsum('i,ij->j',du,tf.gather(xs,self.faces[f]));n=norm[node]
            t1=_unit_tf(d-n*tf.reduce_sum(d*n));basis.append(tf.stack([t1,tf.linalg.cross(n,t1)],0))
        current_basis=tf.stack(basis,0)
        slip=tf.einsum('nkj,nj->nk',current_basis,relative)+tf.einsum('nkj,nj->nk',current_basis-self.old_basis,oldrelative)
        return slip,m

    def evaluate(self,xs,xt):
        if not self.topology_matches(xs,xt):raise ValueError('Material overlap topology changed; re-record')
        s,m=self.values(tf.constant(xs,tf.float64),tf.constant(xt,tf.float64))
        return s.numpy(),m.numpy()

    def linearize(self,xs,xt):
        if 6*len(self.nodes)*(self.ns+self.nt)>2000000:raise ValueError('Dense material Jacobian limit; use local stars')
        if not self.topology_matches(xs,xt):raise ValueError('Material overlap topology changed; re-record')
        with tf.device('/CPU:0'):
            a=tf.constant(xs,tf.float64);b=tf.constant(xt,tf.float64)
            with tf.GradientTape(persistent=True) as tape:
                tape.watch([a,b]);s,m=self.values(a,b)
            J=tape.jacobian(s,[a,b],experimental_use_pfor=False,unconnected_gradients=tf.UnconnectedGradients.ZERO)
            M=tape.jacobian(m,[a,b],experimental_use_pfor=False,unconnected_gradients=tf.UnconnectedGradients.ZERO)
            n=len(self.nodes);pack=lambda values,rows:np.concatenate([v.numpy().reshape(rows,-1) for v in values],axis=1)
            result=s.numpy(),m.numpy(),pack(J,2*n),pack(M,n);del tape;return result
