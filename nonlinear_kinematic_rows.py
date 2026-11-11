"""Current exact selected geometry rows over an explicitly frozen body model.

No body field/reaction projection, pressure labels or mass regularization.
The supplied evaluator must re-search/validate its own physical geometry.
"""
import numpy as np
from scipy import sparse


class NonlinearKinematicRowsResponse:
    def __init__(self,base,rows,evaluator):
        rows=np.asarray(rows)
        if rows.ndim!=1 or rows.dtype.kind not in 'iu' or not len(rows) or len(np.unique(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(base.h0)):
            raise ValueError('Unique explicit supported-kinematic rows required')
        self.base=base;self.rows=rows.copy();self.evaluator=evaluator
        self._cache_u=None;self._cache_values=None;self._cache_H=None;self._last_u=None

    def __getattr__(self,name):return getattr(self.base,name)

    def _current(self,displacement):
        u=np.asarray(displacement,float)
        if u.shape!=self.u0.shape or not np.isfinite(u).all():raise ValueError('Complete finite body displacement required')
        if self._cache_u is None or not np.array_equal(u,self._cache_u):
            value,jac=self.evaluator(u.copy());value=np.asarray(value,float);jac=sparse.csr_matrix(jac)
            if value.shape!=(len(self.rows),) or jac.shape!=(len(self.rows),len(u)) or not np.isfinite(value).all() or not np.isfinite(jac.data).all():
                raise ValueError('Nonlinear geometry value/Jacobian inventory mismatch')
            H=self.base.H.tolil(copy=True);H[self.rows,:]=jac
            self._cache_u=u.copy();self._cache_values=value.copy();self._cache_H=H.tocsr()
        return self._cache_values,self._cache_H

    def kinematic_jacobian(self,displacement):
        return self._current(displacement)[1].copy()

    def forward(self,multipliers,gauge_increment):
        result=self.base.forward(multipliers,gauge_increment)
        values,_=self._current(result['displacement']);h=result['kinematics'].copy();h[self.rows]=values
        self._last_u=result['displacement'].copy()
        return dict(result,kinematics=h)

    def _pullback_at(self,u,kinematic_gradient,reaction_gradient,displacement_gradient=None):
        gh=np.asarray(kinematic_gradient,float);gr=np.asarray(reaction_gradient,float)
        gu=np.zeros_like(self.u0) if displacement_gradient is None else np.asarray(displacement_gradient,float)
        if gh.shape!=self.h0.shape or gr.shape!=self.r0.shape or gu.shape!=self.u0.shape:
            raise ValueError('Complete geometry/reaction/displacement cotangents required')
        if np.any(gh):gu=gu+self._current(u)[1].T@gh
        return self.base.pullback(np.zeros_like(gh),gr,gu)

    def pullback(self,kinematic_gradient,reaction_gradient,displacement_gradient=None):
        if np.any(kinematic_gradient) and self._last_u is None:raise ValueError('Nonlinear pullback requires its actual primal evaluation')
        return self._pullback_at(self._last_u,kinematic_gradient,reaction_gradient,displacement_gradient)

    def tensorflow_map(self,multipliers,gauge_increment):
        import tensorflow as tf
        @tf.custom_gradient
        def response(lam,alpha):
            def value(q,a):
                result=self.forward(q,a)
                return result['kinematics'],result['reactions'],result['displacement']
            h,r,u=tf.numpy_function(value,[lam,alpha],[tf.float64]*3)
            h.set_shape(self.h0.shape);r.set_shape(self.r0.shape);u.set_shape(self.u0.shape)
            def gradient(gh,gr,gu):
                if gh is None:gh=tf.zeros_like(h)
                if gr is None:gr=tf.zeros_like(r)
                if gu is None:gu=tf.zeros_like(u)
                # Capture this evaluation's displacement, independent of any
                # later line-search/probe calls mutating the cache.
                gl,ga=tf.numpy_function(self._pullback_at,[u,gh,gr,gu],[tf.float64,tf.float64])
                gl.set_shape(self.lam0.shape);ga.set_shape((self.gauge_count,));return gl,ga
            return (h,r,u),gradient
        return response(tf.convert_to_tensor(multipliers,tf.float64),tf.convert_to_tensor(gauge_increment,tf.float64))
