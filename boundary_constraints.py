"""Boundary primitives; remote map is a LOCAL incremental linearization.

Do NOT apply it to total 15-degree nodal displacement and call that a finite
rotation constraint. The outer solver must update geometry and integrate pilot
motion. No assumption of pointwise-rigid remote surface is made.
"""
import numpy as np
import tensorflow as tf


def decode_component(entries,expected_count):
    """Decode ANSYS CMBLOCK negative range-end syntax, preserving unique IDs."""
    values=[]
    for entry in entries:
        v=int(entry)
        if v>0:values.append(v)
        elif v<0 and values and -v>values[-1]:values.extend(range(values[-1]+1,-v+1))
        else:raise ValueError('Invalid component range')
    if len(values)!=expected_count or len(set(values))!=len(values):
        raise ValueError('Component count/uniqueness mismatch')
    return np.asarray(values,np.int64)


def _t(x):return tf.convert_to_tensor(x,dtype=tf.float64)


def quad_nodal_areas(position,faces):
    """Reference Q4 integral of each shape function, using 2x2 Gauss points.

    Repeated corners accumulate to the same node. This supplies a geometric
    candidate for default contact-nodal-area weights, not internal MPC weights
    exported by ANSYS. Do not confuse reference weights with updated weights.
    """
    x=np.asarray(position,float);faces=np.asarray(faces,np.int64)
    if x.ndim!=2 or x.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=4:
        raise ValueError('Expected 3D nodes and Q4 faces')
    if not np.isfinite(x).all() or np.any(faces<0) or np.any(faces>=len(x)):
        raise ValueError('Invalid surface geometry')
    T=x[faces];weights=np.zeros(len(x));signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    for xi in (-1/np.sqrt(3),1/np.sqrt(3)):
        for eta in (-1/np.sqrt(3),1/np.sqrt(3)):
            N=.25*(1+signs[:,0]*xi)*(1+signs[:,1]*eta)
            dxi=.25*signs[:,0]*(1+signs[:,1]*eta)
            deta=.25*signs[:,1]*(1+signs[:,0]*xi)
            J=np.linalg.norm(np.cross(np.einsum('i,nij->nj',dxi,T),np.einsum('i,nij->nj',deta,T)),axis=1)
            if np.any(J<=0):raise ValueError('Degenerate Q4 area mapping')
            np.add.at(weights,faces.ravel(),(J[:,None]*N).ravel())
    return weights


def distributed_increment(position,displacement_increment,weights,pilot_position):
    """Area-weighted least-squares rigid modes at current geometry, small du.

    Returns six pilot increments [tx,ty,tz,rx,ry,rz]. Only these averages are
    constrained: surface fluctuations in their null space remain permissible.
    Rotation is radians in the current global frame. Weights are positive nodal
    areas; this is not a finite-rotation ANSYS MPC equivalence certificate.
    """
    x,u,w,p=map(_t,(position,displacement_increment,weights,pilot_position))
    tf.debugging.assert_shapes([(x,('N',3)),(u,('N',3)),(w,('N',)),(p,(3,))])
    for v in (x,u,w,p):tf.debugging.assert_all_finite(v,'Nonfinite remote input')
    tf.debugging.assert_positive(w)
    w=w/tf.reduce_sum(w)
    center=tf.reduce_sum(w[:,None]*x,axis=0)
    mean=tf.reduce_sum(w[:,None]*u,axis=0)
    r=x-center
    J=tf.reduce_sum(w[:,None,None]*(tf.reduce_sum(r*r,axis=1)[:,None,None]*tf.eye(3,dtype=tf.float64)-tf.einsum('ni,nj->nij',r,r)),axis=0)
    # Collinearity leaves an unobservable rotation. Never hide it with a ridge.
    # Only this tiny rank/conditioning check needs an eigensolver. Keep it on
    # CPU because the installed CUDA solver cannot initialize on this host.
    with tf.device('/CPU:0'):
        eig=tf.linalg.eigvalsh(J)
    tf.debugging.assert_greater(eig[0],tf.constant(1e-12,tf.float64)*eig[-1],message='Unobservable remote rotation')
    rhs=tf.reduce_sum(w[:,None]*tf.linalg.cross(r,u-mean),axis=0)
    from finite_bulk import inverse3
    rot=tf.linalg.matvec(inverse3(J),rhs)
    translation=mean+tf.linalg.cross(rot,p-center)
    return dict(pilot_increment=tf.concat([translation,rot],axis=0),
                centroid=center,inertia=J)


def remote_prescribed_residual(pilot_increment,rotation_increment_z):
    """Five prescribed incremental DOFs; UZ is deliberately absent.

    Caller must apply this to the increment from the accepted pilot state.
    Physical mm and rad components are returned without loss normalization.
    """
    q,rz=map(_t,(pilot_increment,rotation_increment_z))
    tf.debugging.assert_shapes([(q,(6,)),(rz,())])
    return tf.gather(q,[0,1,3,4,5])-tf.stack([0.*rz,0.*rz,0.*rz,0.*rz,rz])


def spring_response(reference_position,anchor_position,displacement,stiffness):
    """3-DOF longitudinal grounded spring in current geometry (N,mm).

    Fixed anchor; extension is current length minus original length. Force is
    on the deformable body. Each physical spring is evaluated once, without
    multiplying by surface quadrature weights or dividing by node count.
    """
    X,a,u,k=map(_t,(reference_position,anchor_position,displacement,stiffness))
    tf.debugging.assert_shapes([(X,('N',3)),(a,('N',3)),(u,('N',3))])
    for v in (X,a,u,k):tf.debugging.assert_all_finite(v,'Nonfinite spring input')
    tf.debugging.assert_positive(k)
    r=X+u-a;l0=tf.linalg.norm(X-a,axis=1);l=tf.linalg.norm(r,axis=1)
    tf.debugging.assert_positive(l0);tf.debugging.assert_positive(l)
    extension=l-l0
    return dict(force=-(k*extension)[:,None]*r/l[:,None],
                energy=.5*k*extension**2,extension=extension)
