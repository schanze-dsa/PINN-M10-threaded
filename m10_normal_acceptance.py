"""M10 native-compliance normal subgate, authorized2026-11-03.

This is not a complete load acceptance certificate. Caller must supply the
original current native controls, verified physical pressure and explicit old
augmentation. No reference FEM fields, inferred tolerance or clipped gap.
"""
import numpy as np


def evaluate_normal_acceptance(*,pressure_MPa,gap_mm,kn_MPa_per_mm,augmented_multiplier_MPa,
        native_tolerance_mm,area_weights,frozen_pressure_scale_MPa,controls_verified,
        physical_pressure_verified,history_verified,geometry_verified):
    p=np.asarray(pressure_MPa,float);g=np.asarray(gap_mm,float);kn=np.asarray(kn_MPa_per_mm,float)
    aug=np.asarray(augmented_multiplier_MPa,float);tol=np.asarray(native_tolerance_mm,float);w=np.asarray(area_weights,float)
    if p.ndim!=1 or not len(p) or any(a.shape!=p.shape for a in [g,kn,aug,tol,w]):raise ValueError('Explicit matching supported material inventory required')
    if not all(np.isfinite(a).all() for a in [p,g,kn,aug,tol,w]) or np.any(kn<=0) or np.any(tol<=0) or np.any(w<=0) or np.any(aug<0):
        raise ValueError('Finite original controls, positive masses/tolerances and nonnegative old augmentation required')
    scale=frozen_pressure_scale_MPa
    if np.ndim(scale)!=0 or not np.isfinite(scale) or scale<=0:raise ValueError('Explicit frozen positive own pressure scale required')
    verified=dict(controls=controls_verified,physical_pressure=physical_pressure_verified,history=history_verified,geometry=geometry_verified)
    if any(not isinstance(v,(bool,np.bool_)) for v in verified.values()):raise ValueError('Independent verification flags must be explicit booleans')
    w=w/w.sum();residual=p-np.maximum(aug-kn*g,0.);penetration=np.maximum(-g,0.)
    rms=float(np.sqrt(w@(residual*residual)));relative=rms/float(scale);ratio=float(np.max(penetration/tol))
    nonnegative=bool(np.all(p>=0));numeric=nonnegative and relative<=.02 and ratio<=1.
    return dict(contract_version='m10-native-normal-v2-2026-11-03',normal_gate_passed=bool(numeric and all(verified.values())),
        numerical_normal_checks_passed=bool(numeric),independent_verifications=verified,pressure_nonnegative=nonnegative,
        normal_RMS_MPa=rms,normal_relative_RMS=relative,frozen_pressure_scale_MPa=float(scale),
        max_penetration_mm=float(penetration.max()),penetration_RMS_mm=float(np.sqrt(w@(penetration*penetration))),
        max_native_tolerance_ratio=ratio,legacy_1e4_exceed_count=int(np.sum(penetration>1e-4)),
        raw_normal_residual_MPa=residual,raw_gap_mm=g.copy(),load_accepted=False)
