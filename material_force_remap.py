"""Material-key remap retaining loaded support loss and original inventory."""
import numpy as np


def _keys(a):
    a=np.asarray(a)
    if a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in 'iu' or np.any(a<0) or len(np.unique(a,axis=0))!=len(a):raise ValueError('Unique explicit integer pair/material keys required')
    return a


def remap_material_forces(old_keys,forces,current_keys,original_inventory):
    old=_keys(old_keys);new=_keys(current_keys);inventory=_keys(original_inventory);force=np.asarray(forces,float)
    if force.shape!=(len(old),3) or not np.isfinite(force).all():raise ValueError('Finite explicit nodal N forces required')
    allowed=set(map(tuple,inventory));lookup={tuple(k):i for i,k in enumerate(old)};newset=set(map(tuple,new))
    if not set(lookup).issubset(allowed) or not newset.issubset(allowed):raise ValueError('Material point outside original contact inventory')
    mapped=np.array([force[lookup[tuple(k)]] if tuple(k) in lookup else np.zeros(3) for k in new]).reshape(-1,3)
    lost=[k.tolist() for k in old if tuple(k) not in newset];loaded=[k.tolist() for k in old if tuple(k) not in newset and np.any(force[lookup[tuple(k)]]!=0)]
    return mapped,dict(lost_supported_keys=lost,loaded_lost_keys=loaded,new_supported_keys=[k.tolist() for k in new if tuple(k) not in lookup],
        original_inventory=len(inventory),events_resolved=False)
