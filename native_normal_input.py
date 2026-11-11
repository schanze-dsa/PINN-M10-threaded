"""Explicit original-control allowance input, distinct from gate certification."""
import numpy as np

def resolve_native_normal_input(keys,provider):
    if provider is None:return None,None
    keys=np.asarray(keys)
    if keys.ndim!=2 or keys.shape[1]!=2 or keys.dtype.kind not in 'iu':raise ValueError('Original contact material keys required')
    value=provider(keys.copy());tol=np.array(value['tolerance_mm'],float,copy=True)
    if value.get('contract_version')!='m10-native-normal-v2-2026-11-03' or not value.get('input_paths') or value.get('current_candidate_verified') is not False:
        raise ValueError('Versioned original-control provenance required; this input bridge is not a current native certificate')
    if tol.shape!=(len(keys),) or not np.isfinite(tol).all() or np.any(tol<=0):raise ValueError('Positive original per-material TOLN required; no guessed or clipped tolerance')
    report={k:v for k,v in value.items() if k!='tolerance_mm'};tol.setflags(write=False);return tol,report
