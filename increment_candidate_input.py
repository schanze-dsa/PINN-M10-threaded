"""Read a real same-parent numerical trial without inventing training steps."""
from pathlib import Path
import hashlib
import numpy as np


def load_increment_candidate(file,context):
    context.verify_parent_unchanged();file=Path(file);sha=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False) as a:data={k:a[k].copy() for k in a.files}
    keys=data.get('original_contact_keys');mask=data.get('original_supported_mask');current=data.get('contact_keys')
    full=data.get('original_multipliers_N');force=data.get('multipliers_N');parameters=data.get('parameters')
    old=context.store.recover()['arrays'];n=len(old['contact_keys'])
    if not np.array_equal(keys,old['contact_keys']) or np.shape(mask)!=(n,) or np.asarray(mask).dtype.kind!='b' or not np.array_equal(keys[mask],current):
        raise ValueError('Exact accepted original/current material inventories required')
    if np.shape(full)!=(n,3) or np.shape(force)!=(np.count_nonzero(mask),3) or not np.isfinite(full).all() or not np.isfinite(force).all() or np.any(full[~mask]!=0) or not np.array_equal(full[mask],force) or np.any(force[:,0]<0):
        raise ValueError('Complete raw nodal force inventory differs')
    if np.shape(parameters)!=old['network_parameters'].shape or not np.isfinite(parameters).all():raise ValueError('Matching actual neural parameter vector required')
    for body in context.body_ids:
        u=data.get('body%d_u'%body)
        if np.shape(u)!=context.old_body_displacement(body).shape or not np.isfinite(u).all():raise ValueError('Complete actual body displacement required')
    if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:raise ValueError('Numerical candidate changed while reading')
    context.verify_parent_unchanged();return data,sha
