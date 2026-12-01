"""Exact condensed EAS residual for line search at fixed trial displacement."""
import numpy as np
import tensorflow as tf

from finite_bulk import determinant3, inverse3, midpoint_elastic_update, polar_rotation
from finite_enhanced_batch import D, D0, XI


@tf.function(reduce_retracing=True)
def _forces(X, u, Fo, eo, E, nu, enhanced):
    reference = tf.einsum('nia,qib->nqab',X,D)
    gradient = tf.einsum('qij,nqjk->nqik',D,inverse3(reference))
    x = X+u
    J = tf.einsum('nia,qib->nqab',x,D)
    det = determinant3(J)
    tf.debugging.assert_positive(determinant3(reference))
    tf.debugging.assert_positive(det)
    current_gradient = tf.einsum('qij,nqjk->nqik',D,inverse3(J))
    F = tf.eye(3,dtype=tf.float64)+tf.einsum('nia,nqib->nqab',u,gradient)
    update = midpoint_elastic_update(tf.reshape(Fo,(-1,3,3)),tf.reshape(F,(-1,3,3)),
                                    tf.reshape(eo,(-1,3,3)),E,nu)
    stress = tf.reshape(update['stress'],tf.shape(F))
    if enhanced:
        J0 = tf.einsum('nia,ib->nab',x,D0)
        modes = tf.einsum('qi,nij->nqij',XI,inverse3(J0))*(determinant3(J0)[:,None]/det)[:,:,None,None]
        linear = tf.einsum('kai,nqib->nqkab',tf.reshape(tf.eye(9,dtype=tf.float64),(9,3,3)),modes)
        sym = .5*(linear+tf.linalg.matrix_transpose(linear))
        mu = E/(2*(1+nu))
        lam = E*nu/((1+nu)*(1-2*nu))
        elastic = 2*mu*sym+lam*tf.linalg.trace(sym)[...,None,None]*tf.eye(3,dtype=tf.float64)
        Rmid = polar_rotation(tf.reshape((Fo+F)/2,(-1,3,3)))
        Q = tf.reshape(tf.matmul(update['rotation'],Rmid,transpose_b=True),tf.shape(F))
        derivative = tf.matmul(tf.matmul(Q[:,:,None],elastic),Q[:,:,None],transpose_b=True)
        residual = tf.reshape(tf.einsum('nqab,nqib,nq->nia',stress,modes,det),(-1,9,1))
        jacobian = tf.reshape(tf.einsum('nqkab,nqib,nq->niak',derivative,modes,det),(-1,9,9))
        a = tf.linalg.solve(jacobian,-residual)[...,0]
        stress += tf.einsum('nk,nqkab->nqab',a,derivative)
        remaining = tf.einsum('nqab,nqib,nq->nia',stress,modes,det)
        tf.debugging.assert_less_equal(tf.reduce_max(tf.linalg.norm(tf.reshape(remaining,(-1,9)),axis=1)),
                                       tf.constant(1e-9,tf.float64))
    return tf.einsum('nqab,nqib,nq->nia',stress,current_gradient,det), stress


def evaluate_force(X,u,history,enhanced,*,E=200000.,nu=.3):
    """Same midpoint material and internal EAS equilibrium as the full kernel."""
    f = np.empty_like(u)
    s = np.empty_like(history['strain'])
    for flag in (True,False):
        selected = np.flatnonzero(enhanced==flag)
        if selected.size:
            x = (X[selected],u[selected],history['F'][selected],history['strain'][selected],E,nu)
            raw = _forces(*(tf.convert_to_tensor(v,tf.float64) for v in x),flag)
            f[selected],s[selected] = (v.numpy() for v in raw)
    return dict(force=f,stress=s)


def evaluate_context_chunk(context, body, X, connectivity, u, first, last):
    cells = connectivity[first:last]
    history = context.body_history(body,first,last)
    enhanced = ~np.any(np.diff(np.sort(cells,axis=1),axis=1)==0,axis=1)
    return evaluate_force(X[cells],u[cells],history,enhanced)
