"""Explicit material-key force rows for both original and refreshed candidates."""
import numpy as np
from material_force_remap import remap_material_forces


def pair_material_forces(candidate,pair,target_ids,inventory_ids,legacy_geometry=None):
    force=np.asarray(candidate['multipliers_N'],float)
    if 'contact_keys' in candidate:keys=np.asarray(candidate['contact_keys'])
    else:
        if legacy_geometry is None:raise ValueError('Explicit material keys required without a verified legacy inventory')
        keys=np.column_stack([legacy_geometry['pair'],legacy_geometry['source_node_ids']])
    if keys.ndim!=2 or keys.shape[1]!=2 or force.shape!=(len(keys),3):raise ValueError('Candidate material-key/force row count mismatch')
    mask=keys[:,0]==pair
    current=np.column_stack([np.full(len(target_ids),pair,dtype=np.int64),target_ids])
    inventory=np.column_stack([np.full(len(inventory_ids),pair,dtype=np.int64),inventory_ids])
    mapped,event=remap_material_forces(keys[mask],force[mask],current,inventory)
    if event['loaded_lost_keys']:raise ValueError('Loaded support loss requires an explicit event endpoint, not zero force')
    return mapped,event


def adapt_current_geometry(raw,initial_supported_ids):
    result={k:np.array(v,copy=True) for k,v in raw.items()}
    ids=result['source_node_ids'];mass=result['projected_area_mm2']
    if ids.ndim!=1 or mass.shape!=ids.shape or np.any(mass<0) or not np.isfinite(mass).all():raise ValueError('Invalid audited projected inventory')
    supported=ids[mass>0]
    result['newly_supported_node_ids']=np.setdiff1d(supported,np.asarray(initial_supported_ids))
    result['support_events_resolved']=np.array(False)
    return result
