"""Nonsymmetric constrained Newton linear solve, without reciprocity projection.

Rigid gauges, when supplied by the caller, retain their separate reaction and
must not be interpreted as physical supports. No loading/history is committed.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class _LU:
    def __init__(self,A):self.factor=splu(A.tocsc())
    def solve(self,b):return self.factor.solve(b)
    def solve_transpose(self,b):return self.factor.solve(b,trans='T')
    def close(self):pass


class ConstrainedCorrection:
    def __init__(self,K,C=None,fixed=None,*,factor_factory=_LU):
        K=sparse.csr_matrix(K);n=K.shape[0]
        if K.shape!=(n,n) or not np.isfinite(K.data).all():raise ValueError('Invalid current tangent')
        self.fixed=np.asarray([] if fixed is None else fixed,int)
        if np.any(self.fixed<0) or np.any(self.fixed>=n):raise ValueError('Invalid fixed DOF')
        self.free=np.setdiff1d(np.arange(n),self.fixed);self.n=n
        C=sparse.csr_matrix((0,n)) if C is None else sparse.csr_matrix(C)
        if C.shape[1]!=n or not np.isfinite(C.data).all():raise ValueError('Invalid constraint derivative')
        Cf=C[:,self.free];m=C.shape[0];self.m=m
        if m and np.linalg.matrix_rank((Cf@Cf.T).toarray())!=m:raise ValueError('Redundant/unobservable constraints')
        A=sparse.bmat([[K[self.free][:,self.free],Cf.T],[Cf,sparse.csr_matrix((m,m))]],format='csr')
        self.A=A;self.scale=np.ones(A.shape[0]);scaled=A.copy()
        # Two-sided diagonal equilibration preserves the unsymmetric matrix.
        for _ in range(6):
            row=np.asarray(abs(scaled).max(axis=1).toarray()).ravel();col=np.asarray(abs(scaled).max(axis=0).toarray()).ravel()
            maximum=np.maximum(row,col)
            if np.any(maximum==0):raise ValueError('Unconstrained zero equation')
            s=1/np.sqrt(maximum);D=sparse.diags(s);scaled=(D@scaled@D).tocsr();self.scale*=s
        self.factor=factor_factory(scaled);self.linear_residual=None

    def solve(self,residual,constraint_error=None):
        r=np.asarray(residual,float);c=np.zeros(self.m) if constraint_error is None else np.asarray(constraint_error,float)
        if r.shape!=(self.n,) or c.shape!=(self.m,) or not np.isfinite(r).all() or not np.isfinite(c).all():raise ValueError('Invalid Newton right hand side')
        rhs=-np.r_[r[self.free],c];x=self.scale*self.factor.solve(self.scale*rhs)
        for _ in range(3):
            error=rhs-self.A@x
            if np.linalg.norm(error)/max(np.linalg.norm(rhs),1.)<1e-8:break
            x+=self.scale*self.factor.solve(self.scale*error)
        self.linear_residual=float(np.linalg.norm(rhs-self.A@x)/max(np.linalg.norm(rhs),1.))
        if self.linear_residual>=1e-8:raise ValueError('Nonsymmetric linear correction failed residual verification')
        du=np.zeros(self.n);du[self.free]=x[:len(self.free)]
        return du,x[len(self.free):]

    def close(self):self.factor.close()

    def adjoint(self,displacement_gradient,constraint_multiplier_gradient=None):
        """Solve the actual transposed KKT system, including dual objectives."""
        g=np.asarray(displacement_gradient,float)
        h=np.zeros(self.m) if constraint_multiplier_gradient is None else np.asarray(constraint_multiplier_gradient,float)
        if g.shape!=(self.n,) or h.shape!=(self.m,) or not np.isfinite(g).all() or not np.isfinite(h).all():
            raise ValueError('Invalid constrained adjoint right hand side')
        if not hasattr(self.factor,'solve_transpose'):raise ValueError('Factor backend has no verified transpose solve')
        rhs=np.r_[g[self.free],h]
        z=self.scale*self.factor.solve_transpose(self.scale*rhs)
        for _ in range(3):
            error=rhs-self.A.T@z
            if np.linalg.norm(error)/max(np.linalg.norm(rhs),1.)<1e-8:break
            z+=self.scale*self.factor.solve_transpose(self.scale*error)
        self.adjoint_residual=float(np.linalg.norm(rhs-self.A.T@z)/max(np.linalg.norm(rhs),1.))
        if not np.isfinite(z).all() or self.adjoint_residual>=1e-8:raise ValueError('Nonsymmetric adjoint failed residual verification')
        full=np.zeros(self.n);full[self.free]=z[:len(self.free)]
        return full,z[len(self.free):]
