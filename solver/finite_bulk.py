"""Incremental isotropic elastic bulk residual, finite rotation, small elastic strain.

ANSYS 2024R2 Theory 3.2.2 equations 3-12..18 motivate midpoint strain integration.
This is NOT a total-log-strain hyperelastic model. Native homogeneous patch
comparisons live in material_probe and are validation only, never loss labels.
No thermal/plastic strains, material anisotropy or history commit here.
"""
import tensorflow as tf


def _tensor(x):
    return tf.convert_to_tensor(x, dtype=tf.float64)


def determinant3(A):
    """Three-dimensional determinant without a cuSolver factorization."""
    A=_tensor(A)
    return tf.reduce_sum(A[...,0,:]*tf.linalg.cross(A[...,1,:],A[...,2,:]),axis=-1)


def inverse3(A):
    """Adjugate inverse for small-strain 3x3 matrices; singular input rejected.

    This replaces a library factorization, not the mathematical constitutive
    model. It is not intended for ill-conditioned extreme deformations.
    """
    A=_tensor(A);d=determinant3(A)
    tf.debugging.assert_greater(tf.abs(d),tf.constant(1e-20,tf.float64))
    columns=[tf.linalg.cross(A[...,1,:],A[...,2,:]),
             tf.linalg.cross(A[...,2,:],A[...,0,:]),
             tf.linalg.cross(A[...,0,:],A[...,1,:])]
    return tf.stack(columns,axis=-1)/d[...,None,None]


def _valid_F(F):
    tf.debugging.assert_shapes([(F, ('N', 3, 3))])
    tf.debugging.assert_all_finite(F, 'Nonfinite deformation gradient')
    tf.debugging.assert_positive(determinant3(F), message='Inverted/singular deformation; reject step')


def polar_rotation(F):
    """Newton polar factor, avoiding eigenvector/SVD gradients at repeated stretch.

    Fixed 12 iterations, checked afterwards. Not suitable for extreme strains;
    failed orthogonality means reject/reduce the increment, never return a fake R.
    """
    F = _tensor(F)
    _valid_F(F)
    Q = F
    for _ in range(12):
        Q = .5*(Q+tf.linalg.matrix_transpose(inverse3(Q)))
    tf.debugging.assert_near(tf.matmul(Q,Q,transpose_a=True),
        tf.eye(3,batch_shape=tf.shape(F)[:1],dtype=tf.float64), atol=1e-11, rtol=1e-11,
        message='Polar iteration unresolved; deformation outside tested range')
    return Q


def midpoint_elastic_update(old_F, current_F, old_corotated_strain, young, poisson):
    """Candidate Cauchy stress and strain in the total-polar corotated frame.

    eps_new=eps_old+Rmid^T sym((Fnew-Fold) Fmid^-1) Rmid.
    sigma_new=Rnew C:eps_new Rnew^T. Old history remains unchanged.
    Strain history must correspond to old_F at identical material points.
    """
    Fo,F,e,E,nu = map(_tensor,(old_F,current_F,old_corotated_strain,young,poisson))
    _valid_F(Fo);_valid_F(F)
    tf.debugging.assert_equal(tf.shape(Fo),tf.shape(F))
    tf.debugging.assert_equal(tf.shape(e),tf.shape(F))
    for v in (e,E,nu): tf.debugging.assert_all_finite(v,'Nonfinite material/history')
    tf.debugging.assert_near(e,tf.linalg.matrix_transpose(e),atol=1e-12)
    tf.debugging.assert_positive(E)
    tf.debugging.assert_greater(nu,tf.constant(-1.,tf.float64))
    tf.debugging.assert_less(nu,tf.constant(.5,tf.float64))
    mid=.5*(Fo+F)
    Rmid=polar_rotation(mid);R=polar_rotation(F)
    L=tf.matmul(F-Fo,inverse3(mid))
    d=.5*(L+tf.linalg.matrix_transpose(L))
    de=tf.matmul(tf.matmul(Rmid,d,transpose_a=True),Rmid)
    candidate=e+de
    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    # E and nu are uniform scalar material constants for one body.
    tf.debugging.assert_rank(E,0);tf.debugging.assert_rank(nu,0)
    s=2*mu*candidate+lam*tf.linalg.trace(candidate)[:,None,None]*tf.eye(3,dtype=tf.float64)
    sigma=tf.matmul(tf.matmul(R,s),R,transpose_b=True)
    return dict(stress=sigma,corotated_strain=candidate,strain_increment=de,
                rotation=R,history_committed=False)


def first_piola(F,cauchy):
    """P=det(F)*sigma*F^-T, reference area/volume convention."""
    F,s=map(_tensor,(F,cauchy));_valid_F(F)
    tf.debugging.assert_equal(tf.shape(F),tf.shape(s))
    tf.debugging.assert_all_finite(s,'Nonfinite stress')
    return determinant3(F)[:,None,None]*tf.matmul(s,inverse3(F),transpose_b=True)


def mixed_bulk_residual(field,reference_points,old_F,old_corotated_strain,
                        young,poisson,body_force_reference=None):
    """field(X)->(u[N,3], symmetric Cauchy stress[N,3,3]).

    Returns Div_X P+B0 and sigma-sigma_constitutive in physical units. B0 is
    force per REFERENCE volume, not acceleration. All batch samples must be
    independent (no batch normalization/cross-point attention). History is
    fixed at those material points and must not be fitted from FEM labels.
    Geometry, constitutive update and divergence remain in the training graph.
    """
    X=_tensor(reference_points)
    tf.debugging.assert_shapes([(X,('N',3))])
    with tf.GradientTape(persistent=True,watch_accessed_variables=False) as outer:
        outer.watch(X)
        with tf.GradientTape(watch_accessed_variables=False) as inner:
            inner.watch(X)
            u,s=field(X)
        grad_u=inner.batch_jacobian(u,X)
        F=grad_u+tf.eye(3,dtype=tf.float64)
        tf.debugging.assert_near(s,tf.linalg.matrix_transpose(s),atol=1e-10)
        P=first_piola(F,s)
    jac=outer.batch_jacobian(P,X)
    del outer
    div=tf.einsum('nijj->ni',jac)
    B=tf.zeros_like(X) if body_force_reference is None else _tensor(body_force_reference)
    tf.debugging.assert_equal(tf.shape(B),tf.shape(X))
    tf.debugging.assert_all_finite(B,'Nonfinite reference body force')
    update=midpoint_elastic_update(old_F,F,old_corotated_strain,young,poisson)
    return dict(equilibrium=div+B,constitutive=s-update['stress'],
                deformation_gradient=F,piola=P,material_candidate=update,
                history_committed=False)
