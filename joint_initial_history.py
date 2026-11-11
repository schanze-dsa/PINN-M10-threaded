"""Explicit initial-only history input for the existing first-increment entry."""
import numpy as np,re
from projected_path_state import _keys


def resolve_initial_history(keys,provider=None):
    keys=_keys(keys)
    if keys.ndim!=2 or keys.shape[1]!=2 or not len(keys) or len(np.unique(keys,axis=0))!=len(keys):raise ValueError('Unique current material keys required')
    n=len(keys)
    if provider is None:
        prior=np.zeros((n,2));normal=np.zeros(n)
        report=dict(parent_id=None,accepted_steps=0,old_angle_deg=0.,history='explicit initial zero reference assumption; no accepted-parent certificate')
    else:
        value=provider(keys.copy());prior=np.array(value['prior_elastic_slip'],float,copy=True);normal=np.array(value['normal_multiplier_history'],float,copy=True)
        if not isinstance(value.get('parent_id'),str) or not re.fullmatch('[0-9a-f]{64}',value['parent_id']):raise ValueError('Actual accepted parent identity required')
        if value.get('accepted_steps')!=0 or value.get('old_angle_deg')!=0. or isinstance(value.get('accepted_steps'),bool):raise ValueError('This entry is first increment only; later accepted history needs the full numerical backend')
        report={k:v for k,v in value.items() if k not in ['prior_elastic_slip','normal_multiplier_history','incoming_keys']}
    if prior.shape!=(n,2) or normal.shape!=(n,) or not np.isfinite(prior).all() or not np.isfinite(normal).all() or np.any(normal<0):raise ValueError('Explicit finite old slip/normal history with matching inventory required')
    prior.setflags(write=False);normal.setflags(write=False);return prior,normal,report
