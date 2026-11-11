"""Finite-rotation primitives, NOT a complete ANSYS constitutive/contact model.

The caller must obtain a physically justified objective contact-frame rotation.
Surface closest-point search, sliding-history remap and constitutive integration
remain separate required components. No FEM displacement labels are consumed.
"""
import numpy as np
def rotation_z(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
def _rotation(R):
    R=np.asarray(R,dtype=float)
    if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-12) or not np.isclose(np.linalg.det(R),1.,atol=1e-12):
        raise ValueError('A proper orthogonal 3D frame rotation is required')
    return R
def transport_tangent(elastic_slip,frame_rotation,current_normal):
    R=_rotation(frame_rotation);e=R@np.asarray(elastic_slip,dtype=float);n=np.asarray(current_normal,dtype=float)
    if n.shape!=(3,) or not np.isclose(n@n,1.,atol=1e-12):raise ValueError('Unit current normal required')
    if abs(e@n)>1e-10*max(1.,np.linalg.norm(e)):
        raise ValueError('Frame is inconsistent with tangent plane; contact remapping is required')
    return e-(e@n)*n
def transport_stress(stress,frame_rotation):
    R=_rotation(frame_rotation);S=np.asarray(stress,dtype=float)
    if S.shape!=(3,3) or not np.allclose(S,S.T,atol=1e-12):raise ValueError('Symmetric Cauchy stress required')
    return R@S@R.T
