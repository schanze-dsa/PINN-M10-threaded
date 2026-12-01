"""Read-only decomposition of the unchanged training-model contact residual.

RMS uses the frozen training reference-area weights, not a new independent
geometry integration. These diagnostics never alter weights, gradients or gates.
"""
import numpy as np


def summarize_pair_residuals(components,pair_ids,*,pressure_scale,tangent_scale):
    pairs=np.asarray(pair_ids);n=len(pairs)
    normal=np.asarray(components['normal'],float);friction=np.asarray(components['friction'],float)
    penetration=np.asarray(components['penetration'],float)
    ps=np.asarray(pressure_scale,float);ts=np.asarray(tangent_scale,float)
    if pairs.shape!=(n,) or pairs.dtype.kind not in 'iu' or normal.shape!=(n,) or friction.shape!=(2*n,) or penetration.shape!=(n,) or ps.shape!=(n,) or ts.shape!=(n,):
        raise ValueError('Exact per-material training residual and scale inventory required')
    if not all(np.isfinite(a).all() for a in [normal,friction,penetration,ps,ts]) or np.any(ps<=0) or np.any(ts<=0):
        raise ValueError('Finite residuals and positive original scales required')
    friction=friction.reshape(n,2);result={}
    for cid in np.unique(pairs):
        mask=pairs==cid
        result[str(int(cid))]=dict(normal_energy=float(np.sum(normal[mask]**2)),friction_energy=float(np.sum(friction[mask]**2)),
            penetration_energy=float(np.sum(penetration[mask]**2)),
            fixed_reference_weight_normal_RMS_MPa=float(np.linalg.norm(normal[mask]*ps[mask])),
            fixed_reference_weight_friction_RMS_MPa=float(np.linalg.norm(friction[mask]*ts[mask,None])))
    return result
