"""Exact own NN replay validation for same-load current-operator refresh."""
from pathlib import Path
import json,hashlib
import numpy as np
from architecture_candidate_input import load_architecture_candidate
from increment_configuration import require_increment_identity


def validate_outer_replay(context,candidate,audit):
    candidate=Path(candidate);audit=Path(audit);data,sha=load_architecture_candidate(candidate,context)
    if 'candidate_kind' in data or ('network_predicts_corrected_forces' in data and not bool(data['network_predicts_corrected_forces'])):
        raise ValueError('Only saved own neural-force fields may seed this NN outer continuation')
    report=json.loads((audit/'summary.json').read_text());require_increment_identity(context,report)
    if report.get('candidate_sha256')!=sha or report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False:
        raise ValueError('Complete independent same-candidate replay required')
    if hashlib.sha256((audit/'candidate.npz').read_bytes()).hexdigest()!=sha:raise ValueError('Independent replay bytes differ')
    current=[]
    for row in report['geometry']:
        if row.get('loaded_lost_keys')!=[] or row.get('integration_failures')!=[]:raise ValueError('Unresolved loaded support/integration event; cannot refresh past it')
        with np.load(audit/('current_geometry_audit/pair%d_raw.npz'%row['pair'])) as raw:current.append(raw['current_keys'].copy())
    if not current or not np.array_equal(np.concatenate(current),data['contact_keys']):raise ValueError('Fresh support chart transition requires a real event solve')
    signature=hashlib.sha256()
    for key in ['parameters','contact_keys','multipliers_N']+['body%d_u'%b for b in context.body_ids]:
        signature.update(key.encode('utf-8'));signature.update(np.asarray(data[key].shape,dtype=np.int64).tobytes());signature.update(data[key].tobytes())
    context.verify_parent_unchanged();return data,report,signature.hexdigest()
