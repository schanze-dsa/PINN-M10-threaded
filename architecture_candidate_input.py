"""Explicit architecture-aware *trial* reader; no accepted-state migration.

Kept separate while the old raw reader is a frozen dependency of operator
construction. This preserves the original physical inventory checks verbatim
and additionally validates a declared exact raw-to-Fourier architecture lift.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from increment_candidate_input import load_increment_candidate
from joint_multiscale_features import checked_frequencies,parameter_count


def load_architecture_candidate(file,context):
    context.verify_parent_unchanged();file=Path(file);sha=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False) as a:data={k:a[k].copy() for k in a.files}
    features=checked_frequencies(data.get('network_feature_frequencies',()))
    if not features:return load_increment_candidate(file,context)
    widths=data.get('network_hidden_widths');gauges=data.get('network_gauge_count');pair_ids=data.get('network_pair_ids')
    if np.ndim(widths)!=1 or np.asarray(widths).dtype.kind not in 'iu' or not len(widths):raise ValueError('Explicit integer hidden widths required')
    if np.shape(gauges)!=() or np.asarray(gauges).dtype.kind not in 'iu':raise ValueError('Explicit integer gauge count required')
    if np.ndim(pair_ids)!=1 or np.asarray(pair_ids).dtype.kind not in 'iu' or not len(pair_ids) or np.any(np.diff(pair_ids)<=0):
        raise ValueError('Explicit ordered unique pair IDs required')
    old=context.store.recover()['arrays'];n=len(old['contact_keys']);hidden=tuple(int(v) for v in widths);gc=int(gauges)
    contract=json.loads((context.store.root/'contract.json').read_text())
    if contract.get('model')=='M10 original ANSYS geometry/material/boundary and15deg loading definition':
        if hidden!=(24,24) or gc!=13 or not np.array_equal(pair_ids,[5,7,9,11]):
            raise ValueError('Actual M10 trials must preserve the declared original24x24/four-pair/gauge family')
    if parameter_count(len(pair_ids),hidden,gc)!=old['network_parameters'].size:
        raise ValueError('Feature model must be an explicit lift of the actual accepted raw family')
    parameters=data.get('parameters')
    if np.shape(parameters)!=(parameter_count(len(pair_ids),hidden,gc,features),) or not np.isfinite(parameters).all():
        raise ValueError('Actual feature parameter vector differs from declared architecture')
    keys=data.get('original_contact_keys');mask=data.get('original_supported_mask');current=data.get('contact_keys')
    full=data.get('original_multipliers_N');force=data.get('multipliers_N')
    if not np.array_equal(keys,old['contact_keys']) or np.shape(mask)!=(n,) or np.asarray(mask).dtype.kind!='b' or not np.array_equal(keys[mask],current):
        raise ValueError('Exact accepted original/current material inventories required')
    if not np.array_equal(np.unique(current[:,0]),pair_ids) or not np.array_equal(np.repeat(pair_ids,[np.count_nonzero(current[:,0]==v) for v in pair_ids]),current[:,0]):
        raise ValueError('Actual ordered pair blocks differ from the declared networks')
    if np.shape(full)!=(n,3) or np.shape(force)!=(np.count_nonzero(mask),3) or not np.isfinite(full).all() or not np.isfinite(force).all() or np.any(full[~mask]!=0) or not np.array_equal(full[mask],force) or np.any(force[:,0]<0):
        raise ValueError('Complete raw nodal force inventory differs')
    for body in context.body_ids:
        u=data.get('body%d_u'%body)
        if np.shape(u)!=context.old_body_displacement(body).shape or not np.isfinite(u).all():raise ValueError('Complete actual body displacement required')
    if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:raise ValueError('Numerical candidate changed while reading')
    context.verify_parent_unchanged();return data,sha
