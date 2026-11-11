"""Same-family candidate reader after an explicit feature-state checkpoint.

The legacy architecture reader remains unchanged for the running numerical
owner. This version handles a reference-raw trial and subsequent feature-parent
increments without dropping metadata or guessing a feature map from length.
"""
from pathlib import Path
import numpy as np
from increment_network_schema import accepted_network_schema,candidate_network_schema,SCHEMA_KEYS
from architecture_candidate_input import load_architecture_candidate
from increment_candidate_input import load_increment_candidate


def load_feature_increment_candidate(file,context):
    context.verify_parent_unchanged();old=accepted_network_schema(context._arrays)
    if not old or not len(old['network_feature_frequencies']):return load_architecture_candidate(file,context)
    with np.load(Path(file),allow_pickle=False) as q:metadata={name:q[name].copy() for name in SCHEMA_KEYS if name in q}
    if set(metadata)!=set(SCHEMA_KEYS) or any(not np.array_equal(metadata[name],old[name]) for name in SCHEMA_KEYS):
        raise ValueError('Accepted feature family may not change or disappear between increments')
    data,sha=load_increment_candidate(file,context)
    candidate_network_schema(data)
    context.verify_parent_unchanged();return data,sha
