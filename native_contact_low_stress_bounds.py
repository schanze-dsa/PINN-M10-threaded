"""Restricted native-compatible zero-stress bounds; not a full KN/KT update.

Manufactured evidence: default KEYOPT6/10/13, positive FKN and FTOLN,
uniform elastic rectangular hex/source against rigid target, scalar pair depth
and RMS edge length. Five independent held-out geometries match within 7e-8.
Do not infer pair geometry for arbitrary M10 curved/mixed two-body meshes here.
Do not substitute these floors for stress/history-dependent current stiffness.
"""
import math
import numpy as np


def positive_fkn_zero_stress_bounds(*,E,fkn,ftol,pair_depth,contact_length,mu,fkt=1.):
    values=[E,fkn,ftol,pair_depth,contact_length,mu,fkt]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Finite material, geometry and control scalars required')
    if min(E,fkn,ftol,pair_depth,contact_length)<=0 or min(mu,fkt)<0:
        raise ValueError('Only positive FKN/FTOL and nonnegative friction/factor supported')
    fkt=1. if fkt==0 else fkt
    ratio=pair_depth/contact_length
    shape_factor=min(1.,max(.1,ratio**3))
    normal=.2*E*fkn*shape_factor/(ftol*pair_depth)
    tangent=.75*fkt*mu*normal*ftol*pair_depth/contact_length
    return dict(normal_floor=normal,tangential_floor=tangent,shape_factor=shape_factor,
        native_controller_certified=False,scope='manufactured uniform zero-stress positive-FKN branch only')


def uniform_source_stress_hypothesis(*,source_stress,E,fkn,ftol,pair_depth,contact_length,mu,fkt=1.):
    """Manufactured uniform-source stress rule; never a mesh-wide controller.

Both mean stress and VM enter a clipped stress scale. Counterexamples reject
VM-only and averaging source/target stress. Multi-element averaging, curve/EAS
nonuniform fields, history and native near-zero-VM branching remain unverified.
Nonzero exactly hydrostatic states are intentionally rejected, since a native
tenfold transition was observed but its branch threshold is not established.
No gradients are provided by this diagnostic NumPy helper.
"""
    bounds=positive_fkn_zero_stress_bounds(E=E,fkn=fkn,ftol=ftol,pair_depth=pair_depth,
        contact_length=contact_length,mu=mu,fkt=fkt)
    S=np.asarray(source_stress,float)
    if S.shape!=(3,3) or not np.isfinite(S).all() or not np.allclose(S,S.T,atol=1e-12,rtol=1e-12):
        raise ValueError('One finite symmetric uniform source stress tensor required')
    mean=float(np.trace(S)/3);absolute_mean=abs(mean);deviator=S-mean*np.eye(3)
    vm=float(np.sqrt(1.5*np.sum(deviator*deviator)))
    stress_shape_factor=min(1.,max(.1,(pair_depth/contact_length)**2))
    coefficient=10*fkn*stress_shape_factor/(ftol*pair_depth)
    hydrostatic_bounded=False
    if absolute_mean>0 and vm<=E*1e-12:
        if coefficient*absolute_mean>bounds['normal_floor']:
            raise NotImplementedError('Native nonzero-hydrostatic branch transition not certified')
        # Either observed native hydrostatic branch lies below the same floor.
        # This bound avoids choosing an unverified transition threshold.
        effective=absolute_mean;hydrostatic_bounded=True
    else:effective=float(np.clip(vm,.1*absolute_mean,absolute_mean))
    normal=max(bounds['normal_floor'],coefficient*effective)
    fkt=1. if fkt==0 else fkt
    tangent=.75*fkt*mu*normal*ftol*pair_depth/contact_length
    return dict(normal_stiffness_hypothesis=normal,tangential_lower_bound=tangent,
        normal_floor=bounds['normal_floor'],effective_stress=effective,absolute_mean=absolute_mean,von_mises=vm,
        stress_shape_factor=stress_shape_factor,hydrostatic_branch_bounded_by_floor=hydrostatic_bounded,
        native_controller_certified=False,scope='uniform-source manufactured positive-FKN hypothesis; not M10 training')


def aggregate_source_stiffness_hypothesis(*,source_stresses,**controls):
    """Count-average *after* per-source stiffness clamp, explicit face inventory.

    Each supplied tensor is one uniform source contact-element stress, including
    repeated underlying cells if multiple source faces are present. Verified
    for disjoint manufactured source faces; nonuniform Gauss stress reduction,
    far-field participation and native path history remain separate gates.
    Area weights for physical forces or field-error integrals are unaffected.
    """
    S=np.asarray(source_stresses,float)
    if S.ndim!=3 or S.shape[1:]!=(3,3) or not len(S):
        raise ValueError('Nonempty explicit source contact-element stress inventory required')
    values=[uniform_source_stress_hypothesis(source_stress=s,**controls) for s in S]
    return dict(normal_stiffness_hypothesis=float(np.mean([v['normal_stiffness_hypothesis'] for v in values])),
        tangential_lower_bound=float(np.mean([v['tangential_lower_bound'] for v in values])),
        per_source_clamped_KN=np.array([v['normal_stiffness_hypothesis'] for v in values]),
        sources=len(values),native_controller_certified=False,scope='count-average after source-wise clamping; manufactured uniform-cell fields only')
