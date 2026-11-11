"""Prove a raw/zero-feature reference lift before reusing audited fields.

This is a representation equivalence, not a new physical replay, event solve,
native-history certificate or accepted increment. Both source audits and HEADs
stay unchanged. Only the separately prepared unaccepted reference is eligible.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from increment_configuration import increment_metadata,require_increment_identity
from increment_network_schema import accepted_network_schema,SCHEMA_KEYS
from joint_multiscale_features import lift_raw_parameters


def verify_equivalent_reference(source,target):
    source_meta=increment_metadata(source);target_meta=increment_metadata(target)
    old=source.store.recover();new=target.store.recover()
    for ctx,state in [(source,old),(target,new)]:
        if not state['head']['reference_only'] or ctx.angle_deg!=0 or ctx.accepted_steps!=0:
            raise ValueError('Only unchanged unaccepted zero-angle references may be equivalent')
        # Context snapshots must themselves still be the immutable store data.
        if set(ctx._arrays)!=set(state['arrays']) or any(not np.array_equal(v,state['arrays'][k]) for k,v in ctx._arrays.items()):
            raise ValueError('Reference context differs from its persisted HEAD')
    if source.store.contract_sha256!=target.store.contract_sha256 or source.target_angle_deg!=target.target_angle_deg:
        raise ValueError('Equivalent reference must have identical physical contract and target')
    if any(old['metadata'][k]!=new['metadata'][k] for k in ['body_ids','geometry_id','angle_deg','accepted_steps']):
        raise ValueError('Reference physical identity differs')
    certfile=target.store.root/'reference_lift_certificate.json';cert=json.loads(certfile.read_text())
    if (cert.get('source_reference_id')!=source.parent_id or cert.get('feature_reference_id')!=target.parent_id
        or Path(cert.get('source_store','')).resolve()!=source.store.root.resolve()
        or Path(cert.get('feature_store','')).resolve()!=target.store.root.resolve()
        or cert.get('contract_sha256')!=source.store.contract_sha256):
        raise ValueError('Reference-lift certificate belongs to different stores or model')
    paths=[source.store.root/'contract.json']+[Path(p) for p in source.provenance['input_paths']]
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    if cert.get('input_sha256')!={str(p):digest(p) for p in paths}:
        raise ValueError('Certified source reference inputs changed')
    a,b=old['arrays'],new['arrays'];schema=accepted_network_schema(b)
    if not schema or not len(schema['network_feature_frequencies']):raise ValueError('Explicit feature reference family required')
    additions=set(SCHEMA_KEYS)|{'nn_feature_frequencies'}
    if set(b)!=set(a)|additions or additions&set(a):raise ValueError('Unexpected reference schema or added physical data')
    freq=tuple(schema['network_feature_frequencies']);hidden=tuple(map(int,schema['network_hidden_widths']))
    gc=int(schema['network_gauge_count']);ids=schema['network_pair_ids']
    if (list(freq)!=cert.get('frequencies') or list(hidden)!=cert.get('hidden_widths') or gc!=cert.get('gauge_count')
        or ids.tolist()!=cert.get('pair_ids') or not np.array_equal(b['nn_feature_frequencies'],freq)):
        raise ValueError('Feature reference family differs from its lift certificate')
    for name in ['network_parameters','nn_base_parameters']:
        expected=lift_raw_parameters(a[name],pair_count=len(ids),hidden=hidden,gauge_count=gc,frequencies=freq)
        if not np.array_equal(expected,b[name]):raise ValueError('Reference neural function changed instead of exact zero-feature embedding')
    for name in set(a)-{'network_parameters','nn_base_parameters'}:
        if a[name].dtype!=b[name].dtype or a[name].shape!=b[name].shape or not np.array_equal(a[name],b[name]):
            raise ValueError('Physical/material/chart reference field differs: '+name)
    inputs=paths+[Path(p) for p in target.provenance['input_paths']]+[target.store.root/'contract.json',certfile]
    result=dict(source_reference_id=source.parent_id,feature_reference_id=target.parent_id,
        source_store=str(source.store.root),feature_store=str(target.store.root),
        source_increment_identity=source_meta,target_increment_identity=target_meta,
        all_physical_arrays_identical=True,exact_zero_feature_embedding=True,
        input_sha256={str(p):digest(p) for p in inputs},physical_replay_recomputed=False,
        physical_accepted=False,history_events_resolved=False,native_history_certified=False,full15deg_ready=False)
    source.verify_parent_unchanged();target.verify_parent_unchanged()
    return result


def bind_equivalent_reference_result(source,target,numeric):
    """Bind a completed original result without changing its raw audit files."""
    if 'replay_reference_equivalence' in numeric:raise ValueError('No chained or implicit reference migration')
    require_increment_identity(source,numeric)
    proof=verify_equivalent_reference(source,target)
    report=json.loads((Path(numeric['audit_path'])/'summary.json').read_text())
    require_increment_identity(source,report)
    return dict(numeric,**{**increment_metadata(target),
        'original_increment_identity':increment_metadata(source),'replay_reference_equivalence':proof})


def validate_numeric_replay_reference(context,numeric,report):
    """Return an explicit old context only after independently reproving its lift."""
    require_increment_identity(context,numeric)
    proof=numeric.get('replay_reference_equivalence')
    if proof is None:
        require_increment_identity(context,report);return None,None
    from increment_state_store import IncrementStateStore
    from increment_audit_context import IncrementAuditContext
    root=Path(proof['source_store']);store=IncrementStateStore(root,json.loads((root/'contract.json').read_text()))
    source=IncrementAuditContext(store,context.target_angle_deg,dict(angle_deg=context.target_angle_deg,history=dict(parent_id=proof['source_reference_id'])))
    actual=verify_equivalent_reference(source,context)
    if proof!=actual or numeric.get('original_increment_identity')!=increment_metadata(source):
        raise ValueError('Result reference-equivalence evidence differs from immutable stores')
    require_increment_identity(source,report)
    return source,actual
