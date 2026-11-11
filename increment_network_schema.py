"""Explicit numeric learned-family metadata for complete increment checkpoints.

Validation does not approve an architecture migration or publish a state.
Legacy checkpoints without any declared metadata remain legacy; a feature map
is never inferred from parameter-vector length alone.
"""
import numpy as np
from joint_multiscale_features import checked_frequencies,parameter_count

SCHEMA_KEYS=('network_feature_frequencies','network_hidden_widths','network_gauge_count','network_pair_ids')


def candidate_network_schema(candidate,chart=None):
    present=set(SCHEMA_KEYS)&set(candidate)
    chart_features=checked_frequencies(() if chart is None else chart.get('feature_frequencies',()))
    if not present:
        if chart_features:raise ValueError('Feature chart requires explicit candidate network metadata')
        return {}
    if present!=set(SCHEMA_KEYS):raise ValueError('Complete explicit learned-family metadata required')
    frequencies=checked_frequencies(candidate['network_feature_frequencies'])
    if chart is not None and frequencies!=chart_features:raise ValueError('Candidate and saved force chart feature maps differ')
    widths=np.asarray(candidate['network_hidden_widths']);gc=np.asarray(candidate['network_gauge_count']);ids=np.asarray(candidate['network_pair_ids'])
    if widths.ndim!=1 or not len(widths) or widths.dtype.kind not in 'iu' or np.any(widths<1):raise ValueError('Explicit integer hidden widths required')
    if gc.shape!=() or gc.dtype.kind not in 'iu' or gc<0:raise ValueError('Explicit integer gauge count required')
    if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or np.any(np.diff(ids)<=0):raise ValueError('Explicit ordered unique pair identities required')
    keys=np.asarray(candidate['contact_keys'])
    if keys.ndim!=2 or keys.shape[1]!=2 or not np.array_equal(np.unique(keys[:,0]),ids):raise ValueError('Network pair family differs from material keys')
    expected=parameter_count(len(ids),tuple(map(int,widths)),int(gc),frequencies)
    if np.shape(candidate['parameters'])!=(expected,) or not np.isfinite(candidate['parameters']).all():raise ValueError('Network weights differ from explicit schema')
    if chart is not None and np.shape(chart.get('base_parameters'))!=(expected,):raise ValueError('Chart reference weights differ from explicit schema')
    return {name:np.array(candidate[name],copy=True) for name in SCHEMA_KEYS}


def accepted_network_schema(arrays):
    candidate={name:arrays[name] for name in SCHEMA_KEYS if name in arrays}
    candidate.update(parameters=arrays['network_parameters'],contact_keys=arrays['nn_supported_keys'])
    chart={name[3:]:value for name,value in arrays.items() if name.startswith('nn_') and name!='nn_supported_keys'}
    return candidate_network_schema(candidate,chart)
