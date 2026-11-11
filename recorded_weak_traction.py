"""Current Q4 weak physical traction, distinct from a gap Jacobian transpose.

Local input multipliers are N, ordered normal/tangent1/tangent2. The moving
material frame matches RecordedMaterialProjection. Geometry, current overlap,
normalization and frame are all differentiated; no force/moment projection.
"""
import numpy as np
import tensorflow as tf
from projected_contact_jacobian import RecordedProjection,_unit_tf,_cross2_tf,_inverse_tf
from recorded_material_projection import _normals_tf
from surface_projection_geometry import SIGNS


class RecordedWeakTraction(RecordedProjection):
    def __init__(self,xs,source_faces,xt,target_faces,pairs,order=6,output_nodes=None):
        super().__init__(xs,source_faces,xt,target_faces,pairs,order=order,output_nodes=output_nodes)
        self.anchors=[tuple(map(int,np.argwhere(self.faces==node)[0])) for node in self.nodes]

    def matrices_and_basis(self,xs,xt):
        normal=_normals_tf(xs,self.faces);rays=_unit_tf(tf.reduce_sum(tf.gather(normal,self.faces),axis=1))
        As=tf.zeros([self.ns,self.ns],tf.float64);At=tf.zeros([self.ns,self.nt],tf.float64)
        for (si,ti),(axis,program,triangles) in zip(self.pairs,self.records):
            if not triangles:continue
            face=self.faces[si];target=self.targets[ti];S=tf.gather(xs,face);T=tf.gather(xt,target);q=rays[si]
            e1=_unit_tf(tf.linalg.cross(tf.constant(np.eye(3)[axis],tf.float64),q));e2=tf.linalg.cross(q,e1)
            B=tf.stack([e1,e2],axis=1);origin=tf.reduce_mean(S,axis=0)
            s=tf.matmul(S-origin,B);t=tf.matmul(T-origin,B);memo={}
            def point(expr):
                if expr in memo:return memo[expr]
                if expr[0]=='S':value=s[expr[1]]
                else:
                    start=point(expr[1]);end=point(expr[2]);a=t[expr[3]];edge=t[expr[4]]-a
                    ds=_cross2_tf(edge,start-a);de=_cross2_tf(edge,end-a);value=start+(end-start)*ds/(ds-de)
                memo[expr]=value;return value
            polygon=[point(e) for e in program]
            Wss=tf.zeros([4,4],tf.float64);Wst=tf.zeros([4,4],tf.float64)
            for ia,ib,ic in triangles:
                a,b,c=polygon[ia],polygon[ib],polygon[ic];det=_cross2_tf(b-a,c-a)
                tf.debugging.assert_positive(det)
                z=a+self.r*(b-a)+(1-self.r)*self.v*(c-a);w=self.w*(1-self.r[:,0])*det
                Ns=_inverse_tf(s,z);Nt=_inverse_tf(t,z)
                Wss+=tf.matmul(Ns,w[:,None]*Ns,transpose_a=True)
                Wst+=tf.matmul(Ns,w[:,None]*Nt,transpose_a=True)
            ii,jj=np.meshgrid(face,face,indexing='ij')
            As+=tf.scatter_nd(np.stack([ii.ravel(),jj.ravel()],axis=1),tf.reshape(Wss,[-1]),[self.ns,self.ns])
            ii,jj=np.meshgrid(face,target,indexing='ij')
            At+=tf.scatter_nd(np.stack([ii.ravel(),jj.ravel()],axis=1),tf.reshape(Wst,[-1]),[self.ns,self.nt])
        As=tf.gather(As,self.nodes);At=tf.gather(At,self.nodes)
        mass=tf.reduce_sum(As,axis=1);tf.debugging.assert_positive(mass,message='No current weak traction support')
        basis=[]
        for node,(f,k) in zip(self.nodes,self.anchors):
            _,v=SIGNS[k];du=tf.constant(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]),tf.float64)
            d=tf.einsum('i,ij->j',du,tf.gather(xs,self.faces[f]));n=normal[node]
            t1=_unit_tf(d-n*tf.reduce_sum(d*n));basis.append(tf.stack([n,t1,tf.linalg.cross(n,t1)],axis=0))
        return As,At,mass,tf.stack(basis,axis=0)

    def values(self,xs,xt,multipliers_N):
        As,At,mass,basis=self.matrices_and_basis(xs,xt)
        h=tf.einsum('qk,qkj->qj',multipliers_N/mass[:,None],basis)
        fs=-tf.matmul(As,h,transpose_a=True);ft=tf.matmul(At,h,transpose_a=True)
        return tf.concat([fs,ft],axis=0),mass

    def _validate(self,xs,xt,multipliers):
        if np.shape(multipliers)!=(len(self.nodes),3) or not np.isfinite(multipliers).all():
            raise ValueError('Expected finite normal/double-tangent nodal N multipliers')
        if not self.topology_matches(xs,xt):raise ValueError('Physical force topology changed; re-record')

    def evaluate(self,xs,xt,multipliers_N):
        self._validate(xs,xt,multipliers_N)
        force,mass=self.values(tf.constant(xs,tf.float64),tf.constant(xt,tf.float64),tf.constant(multipliers_N,tf.float64))
        return force.numpy(),mass.numpy()

    def force_matrix(self,xs,xt):
        if not self.topology_matches(xs,xt):raise ValueError('Physical force topology changed; re-record')
        if 9*(self.ns+self.nt)*len(self.nodes)>2000000:raise ValueError('Dense physical force matrix limit; use local stars')
        As,At,mass,basis=self.matrices_and_basis(tf.constant(xs,tf.float64),tf.constant(xt,tf.float64))
        As,At,mass,basis=[x.numpy() for x in [As,At,mass,basis]]
        bs=-np.einsum('qi,qkj->ijqk',As/mass[:,None],basis).reshape(3*self.ns,-1)
        bt=np.einsum('qi,qkj->ijqk',At/mass[:,None],basis).reshape(3*self.nt,-1)
        return np.r_[bs,bt],mass,basis

    def linearize(self,xs,xt,multipliers_N):
        self._validate(xs,xt,multipliers_N)
        rows=3*(self.ns+self.nt)
        if rows*(rows+3*len(self.nodes))>2000000:raise ValueError('Dense physical tangent limit; use local stars')
        with tf.device('/CPU:0'):
            a=tf.constant(xs,tf.float64);b=tf.constant(xt,tf.float64);lam=tf.constant(multipliers_N,tf.float64)
            with tf.GradientTape(persistent=True) as tape:
                tape.watch([a,b,lam]);force,mass=self.values(a,b,lam)
            jac=tape.jacobian(force,[a,b,lam],experimental_use_pfor=False,unconnected_gradients=tf.UnconnectedGradients.ZERO)
            Jx=np.c_[jac[0].numpy().reshape(rows,-1),jac[1].numpy().reshape(rows,-1)]
            Jlam=jac[2].numpy().reshape(rows,-1);del tape
        return force.numpy(),mass.numpy(),Jx,Jlam
