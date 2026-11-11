"""Current physical force -> body/contact response with true KKT pullback.

One matched frozen nonlinear iterate only. Caller must re-search/reintegrate
and audit changed geometry before accepting an update or committing a load.
Gauges stay separate from original physical constraints and reactions.
"""
import numpy as np
from scipy import sparse


class FrozenJointResponse:
    def __init__(self,operator,B,H,base_multipliers,base_displacement,base_kinematics,base_reactions,*,physical_constraints):
        self.operator=operator;self.B=sparse.csr_matrix(B);self.H=sparse.csr_matrix(H)
        self.lam0=np.asarray(base_multipliers,float).copy();self.u0=np.asarray(base_displacement,float).copy()
        self.h0=np.asarray(base_kinematics,float).copy();self.r0=np.asarray(base_reactions,float).copy()
        if not isinstance(physical_constraints,(int,np.integer)) or not 0<=physical_constraints<=operator.m:raise ValueError('Invalid original physical constraint count')
        self.physical_constraints=int(physical_constraints);self.gauge_count=operator.m-self.physical_constraints
        if self.B.shape!=(operator.n,len(self.lam0)) or self.H.shape!=(len(self.h0),operator.n) or self.u0.shape!=(operator.n,) or self.r0.shape!=(operator.m,):
            raise ValueError('Current force/body/kinematic/constraint dimensions mismatch')
        for v in [self.B.data,self.H.data,self.lam0,self.u0,self.h0,self.r0]:
            if not np.isfinite(v).all():raise ValueError('Nonfinite frozen response input')

    def forward(self,multipliers,gauge_increment):
        lam=np.asarray(multipliers,float);alpha=np.asarray(gauge_increment,float)
        if lam.shape!=self.lam0.shape or alpha.shape!=(self.gauge_count,) or not np.isfinite(lam).all() or not np.isfinite(alpha).all():
            raise ValueError('Invalid current NN force/gauge input')
        constraint=np.r_[np.zeros(self.physical_constraints),alpha]
        du,dreaction=self.operator.solve(-self.B@(lam-self.lam0),-constraint)
        return dict(displacement=self.u0+du,kinematics=self.h0+self.H@du,reactions=self.r0+dreaction,
            linear_residual=self.operator.linear_residual,nonlinear_acceptance=False)

    def pullback(self,kinematic_gradient,reaction_gradient,displacement_gradient=None):
        h=np.asarray(kinematic_gradient,float);r=np.asarray(reaction_gradient,float)
        g=np.zeros_like(self.u0) if displacement_gradient is None else np.asarray(displacement_gradient,float)
        if h.shape!=self.h0.shape or r.shape!=self.r0.shape or g.shape!=self.u0.shape or any(not np.isfinite(v).all() for v in [h,r,g]):
            raise ValueError('Invalid complete response objective gradient')
        zu,zc=self.operator.adjoint(self.H.T@h+g,r)
        return np.asarray(self.B.T@zu),np.asarray(zc[self.physical_constraints:])

    def linear_direction(self,multiplier_direction,gauge_direction):
        dl=np.asarray(multiplier_direction,float);da=np.asarray(gauge_direction,float)
        if dl.shape!=self.lam0.shape or da.shape!=(self.gauge_count,):raise ValueError('Complete force/collective directional inputs required')
        return self.operator.solve(-self.B@dl,-np.r_[np.zeros(self.physical_constraints),da])

    def tensorflow_map(self,multipliers,gauge_increment):
        import tensorflow as tf
        @tf.custom_gradient
        def response(lam,alpha):
            def value(q,a):
                result=self.forward(q,a)
                return result['kinematics'],result['reactions'],result['displacement']
            kin,react,u=tf.numpy_function(value,[lam,alpha],[tf.float64,tf.float64,tf.float64])
            kin.set_shape(self.h0.shape);react.set_shape(self.r0.shape);u.set_shape(self.u0.shape)
            def grad(gh,gr,gu):
                if gh is None:gh=tf.zeros(self.h0.shape,tf.float64)
                if gr is None:gr=tf.zeros(self.r0.shape,tf.float64)
                if gu is None:gu=tf.zeros(self.u0.shape,tf.float64)
                gl,ga=tf.numpy_function(self.pullback,[gh,gr,gu],[tf.float64,tf.float64])
                gl.set_shape(self.lam0.shape);ga.set_shape((self.gauge_count,));return gl,ga
            return (kin,react,u),grad
        return response(tf.convert_to_tensor(multipliers,tf.float64),tf.convert_to_tensor(gauge_increment,tf.float64))
