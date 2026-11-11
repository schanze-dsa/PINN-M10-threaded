"""Exact affine frozen retained-reaction map and its NN equality Jacobian.

Eliminates no physical force or reaction; supplies explicit zero-fictitious-
reaction constraints to the optimizer. Original physical remote rows remain
unconstrained response outputs. No initial Ke, reference response labels, or
postprocessed force/field projection.
"""
import numpy as np
import tensorflow as tf
from scipy import sparse,linalg


class RetainedReactionMap:
    def __init__(self,response):
        self.r0=response.r0[response.physical_constraints:].copy();m=len(self.r0);force=[];gauge=[]
        for i in range(m):
            gr=np.zeros_like(response.r0);gr[response.physical_constraints+i]=1.
            gl,ga=response.pullback(np.zeros_like(response.h0),gr);force.append(gl);gauge.append(ga)
        self.force_matrix=np.asarray(force).reshape(m,len(response.lam0));self.gauge_matrix=np.asarray(gauge).reshape(m,m)
        self.base_multipliers=response.lam0.copy()

    @classmethod
    def from_equilibrium_identity(cls,response,lift):
        """Recover dual sensitivities from unchanged primal KKT equilibrium.

        K du + P.T d_eta + G.T d_rho = B d_lambda; P T=0.
        W=-(T.T G.T)^-1 T.T gives d_rho=W K du-W B d_lambda.
        This avoids a unit dual RHS whose displacement-sized adjoint suffered
        stiffness cancellation. Every primal adjoint retains its1e-8 gate.
        """
        op=response.operator;nf=len(op.free);m=response.gauge_count;p=response.physical_constraints
        T=sparse.csr_matrix(lift)
        if T.shape!=(op.n,m) or not np.isfinite(T.data).all() or (len(op.fixed) and np.any(T[op.fixed].toarray()!=0)):raise ValueError('Invalid physical-nullspace lift')
        Tf=T[op.free];P=op.A[nf:nf+p,:nf];G=op.A[nf+p:,:nf]
        if abs((P@Tf).toarray()).max(initial=0)>1e-10:raise ValueError('Lift changes original physical constraints')
        M=(Tf.T@G.T).toarray()
        if np.linalg.cond(M)>1e8:raise ValueError('Unobservable retained reaction lift')
        W=-np.linalg.solve(M,Tf.T.toarray());K=op.A[:nf,:nf]
        WK=(K.T@W.T).T;direct=-(response.B[op.free].T@W.T).T
        obj=cls.__new__(cls);obj.r0=response.r0[p:].copy();obj.base_multipliers=response.lam0.copy();force=[];gauge=[];errors=[]
        for i in range(m):
            gu=np.zeros(op.n);gu[op.free]=WK[i]
            gl,ga=response.pullback(np.zeros_like(response.h0),np.zeros_like(response.r0),gu)
            force.append(gl+direct[i]);gauge.append(ga);errors.append(op.adjoint_residual)
        obj.force_matrix=np.asarray(force);obj.gauge_matrix=np.asarray(gauge);obj.primal_adjoint_residuals=errors
        return obj
    def evaluate(self,multipliers,gauge_increment):
        return self.r0+self.force_matrix@(np.asarray(multipliers)-self.base_multipliers)+self.gauge_matrix@np.asarray(gauge_increment)


def physical_null_lift(response,body_references):
    """Rigid basis null to actual physical rows and fixed DOFs, body by body."""
    from interface_body_operator import rigid_modes
    op=response.operator;nf=len(op.free);physical=op.A[nf:nf+response.physical_constraints,:nf]
    # Restore original physical rows only; fixed columns are irrelevant since
    # the resulting lift is identically zero there.
    coo=physical.tocoo();P=sparse.coo_matrix((coo.data,(coo.row,op.free[coo.col])),shape=(physical.shape[0],op.n)).tocsr()
    blocks=[];offset=0
    for b,X in body_references.items():
        R=rigid_modes(X);n=R.shape[0];fixed=op.fixed[(op.fixed>=offset)&(op.fixed<offset+n)]-offset
        constraints=np.vstack([np.asarray(P[:,offset:offset+n]@R),R[fixed]])
        N=linalg.null_space(constraints) if constraints.shape[0] else np.eye(6);Z=R@N
        if Z.shape[1]:
            rr,cc=np.indices(Z.shape);blocks.append(sparse.coo_matrix((Z.ravel(),(rr.ravel()+offset,cc.ravel())),shape=(op.n,Z.shape[1])).tocsr())
        offset+=n
    if offset!=op.n:raise ValueError('Actual physical lift body ordering mismatch')
    T=sparse.hstack(blocks,format='csr')
    # Null-space SVD leaves harmless tiny values at fixed coordinates; their
    # exact prescribed derivative is zero. This is a coordinate basis, not a
    # modified physical field or a force projection.
    if len(op.fixed):
        T=T.tolil();T[op.fixed,:]=0.;T=T.tocsr()
    if T.shape[1]!=response.gauge_count:raise ValueError('Actual physical/gauge nullity mismatch')
    return T


class NeuralReactionConstraints:
    def __init__(self,problem,reaction_map):
        self.problem=problem;self.map=reaction_map;E=tf.constant(reaction_map.force_matrix,tf.float64);A=tf.constant(reaction_map.gauge_matrix,tf.float64)
        lam0=tf.constant(reaction_map.base_multipliers,tf.float64);r0=tf.constant(reaction_map.r0,tf.float64);gc=problem.response.gauge_count
        @tf.function(reduce_retracing=True)
        def value_jacobian():
            with tf.GradientTape(persistent=True) as tape:
                lam=tf.reshape(problem.multipliers(),[-1]);gauge=problem.gauge_coordinates(problem.x)
                c=(r0+tf.linalg.matvec(E,lam-lam0)+tf.linalg.matvec(A,gauge))/problem.reaction_scale
            J=tape.jacobian(c,problem.x,experimental_use_pfor=False);del tape
            return c,J
        self._compiled=value_jacobian
    def value_jacobian(self,parameters):
        self.problem.x.assign(parameters);c,J=self._compiled();return c.numpy(),J.numpy()
