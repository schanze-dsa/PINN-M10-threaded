"""Batched finite physical element residuals and exact condensed derivatives.

Mixed meshes explicitly select enhanced hexes versus conventional degenerations.
No body solve, contact law, reference solution input or history commit occurs here.
The independently measured finite native-equivalence limits still apply.
"""
import numpy as np
import tensorflow as tf
from interface_body_operator import GAUSS,hex_shape
from finite_bulk import midpoint_elastic_update,polar_rotation,inverse3,determinant3

_,_d=hex_shape(GAUSS);_,_d0=hex_shape([[0,0,0]])
D=tf.constant(_d,tf.float64);D0=tf.constant(_d0[0],tf.float64);XI=tf.constant(GAUSS,tf.float64)


@tf.function(reduce_retracing=True)
def _kernel(X,q,Fo,eo,E,nu,enhanced):
    Jr=tf.einsum('nia,qib->nqab',X,D);grad0=tf.einsum('qij,nqjk->nqik',D,inverse3(Jr))
    tf.debugging.assert_positive(determinant3(Jr),message='Inverted reference element')
    with tf.GradientTape() as tape:
        tape.watch(q);u=tf.reshape(q[:,:24],(-1,8,3));x=X+u
        J=tf.einsum('nia,qib->nqab',x,D);det=determinant3(J)
        tf.debugging.assert_positive(det,message='Inverted current element')
        grad=tf.einsum('qij,nqjk->nqik',D,inverse3(J))
        F=tf.eye(3,dtype=tf.float64)+tf.einsum('nia,nqib->nqab',u,grad0)
        update=midpoint_elastic_update(tf.reshape(Fo,(-1,3,3)),tf.reshape(F,(-1,3,3)),
                                     tf.reshape(eo,(-1,3,3)),E,nu)
        e=tf.reshape(update['corotated_strain'],tf.shape(F))
        if enhanced:
            a=tf.reshape(q[:,24:],(-1,3,3));J0=tf.einsum('nia,ib->nab',x,D0)
            modes=tf.einsum('qi,nij->nqij',XI,inverse3(J0))*(determinant3(J0)[:,None]/det)[:,:,None,None]
            Rmid=tf.reshape(polar_rotation(tf.reshape((Fo+F)/2,(-1,3,3))),tf.shape(F))
            L=tf.einsum('nia,nqib->nqab',a,modes);de=(L+tf.linalg.matrix_transpose(L))/2
            e=e+tf.matmul(tf.matmul(Rmid,de,transpose_a=True),Rmid)
        G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
        s=2*G*e+lam*tf.linalg.trace(e)[:,:,None,None]*tf.eye(3,dtype=tf.float64)
        R=tf.reshape(update['rotation'],tf.shape(F));stress=tf.matmul(tf.matmul(R,s),R,transpose_b=True)
        f=tf.einsum('nqab,nqib,nq->nia',stress,grad,det);residual=tf.reshape(f,(-1,24))
        if enhanced:
            internal=tf.einsum('nqab,nqib,nq->nia',stress,modes,det)
            residual=tf.concat([residual,tf.reshape(internal,(-1,9))],1)
    jacobian=tape.batch_jacobian(residual,q)
    return residual,jacobian,F,e,stress


def evaluate_batch(X,u,history=None,*,enhanced=None,E=200000.,nu=.3,max_iterations=15):
    X=np.asarray(X,float);u=np.asarray(u,float);n=len(X)
    if X.shape!=(n,8,3) or u.shape!=X.shape or not np.isfinite(X).all() or not np.isfinite(u).all() or not n:
        raise ValueError('Nonempty matching finite element kinematics required')
    if E<=0 or not -1<nu<.5:raise ValueError('Invalid material')
    flags=np.ones(n,bool) if enhanced is None else np.asarray(enhanced)
    if flags.shape!=(n,) or flags.dtype.kind!='b':raise ValueError('Explicit binary enhanced formulation inventory required')
    h=dict(F=np.tile(np.eye(3),(n,8,1,1)),strain=np.zeros((n,8,3,3))) if history is None else history
    Fo=np.asarray(h['F'],float);eo=np.asarray(h['strain'],float)
    if Fo.shape!=(n,8,3,3) or eo.shape!=Fo.shape or not np.isfinite(Fo).all() or not np.isfinite(eo).all():raise ValueError('Invalid material history')
    force=np.empty_like(u);tangent=np.empty((n,24,24));F=np.empty_like(Fo);strain=np.empty_like(eo);stress=np.empty_like(eo)
    local_residual=np.zeros(n);iterations=np.zeros(n,int)
    for enhanced_flag in [True,False]:
        ids=np.flatnonzero(flags==enhanced_flag)
        if not len(ids):continue
        a=np.zeros((len(ids),9 if enhanced_flag else 0));xf=tf.constant(X[ids],tf.float64)
        oldf=tf.constant(Fo[ids],tf.float64);olde=tf.constant(eo[ids],tf.float64)
        for it in range(max_iterations):
            q=tf.constant(np.concatenate([u[ids].reshape(-1,24),a],1),tf.float64)
            r,j,f,e,s=_kernel(xf,q,oldf,olde,tf.constant(E,tf.float64),tf.constant(nu,tf.float64),enhanced_flag)
            r=r.numpy();j=j.numpy();rn=np.linalg.norm(r[:,24:],axis=1)
            if not enhanced_flag or np.max(rn)<1e-9:break
            a-=np.linalg.solve(j[:,24:,24:],r[:,24:])
        else:raise ValueError('A batched enhanced element failed local equilibrium')
        K=j[:,:24,:24]
        if enhanced_flag:K=K-j[:,:24,24:]@np.linalg.solve(j[:,24:,24:],j[:,24:,:24])
        force[ids]=r[:,:24].reshape(-1,8,3);tangent[ids]=K;F[ids]=f.numpy();strain[ids]=e.numpy();stress[ids]=s.numpy()
        local_residual[ids]=rn;iterations[ids]=it+1
    return dict(force=force,tangent=tangent,stress=stress,enhanced_residual_norm=local_residual,iterations=iterations,
                candidate_history=dict(F=F,strain=strain),history_committed=False,native_M10_certified=False)
