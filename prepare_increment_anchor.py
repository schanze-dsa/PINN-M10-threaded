"""Bind an already independent raw replay to the exact accepted increment.

Only the documented initial-zero bridge may reuse legacy audit metadata.
Raw fields and tiny supports survive unchanged; this never accepts a state.
"""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from atomic_status import write_json_atomic
from audited_increment_identity import audited_increment_metadata
from candidate_contact_rows import adapt_current_geometry


def prepare_increment_anchor(audit,output,context,*,expected_candidate_sha256):
    audit,output=Path(audit),Path(output)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    contract=json.loads((audit/'contract.json').read_text())
    report=json.loads((audit/'summary.json').read_text())
    meta=audited_increment_metadata(context,contract)
    sha=digest(audit/'candidate.npz')
    if sha!=expected_candidate_sha256 or sha!=contract.get('candidate_sha256') or sha!=report.get('candidate_sha256'):
        raise ValueError('Independently audited candidate identity differs')
    if report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False or report.get('accepted_steps')!=context.accepted_steps:
        raise ValueError('Complete unaccepted same-parent nonlinear replay required')
    pairs=report.get('geometry',[]);contacts=report.get('contacts',[])
    pair_ids=[v['pair'] for v in pairs]
    if not pair_ids or len(set(pair_ids))!=len(pair_ids) or set(pair_ids)!={v['pair'] for v in contacts}:
        raise ValueError('Independent geometry/contact inventory differs')
    if any(v.get('geometry_gate_passed') is not True or v.get('loaded_lost_keys')!=[] for v in pairs):
        raise ValueError('Failed geometry or loaded support loss requires its numerical event endpoint')
    if any(v.get('physics_evaluation_complete') is not True or v.get('failures')!=0 for v in contacts):
        raise ValueError('Incomplete independent contact physics')
    old=context.store.recover()['arrays'];prepared=[];inputs=[audit/'candidate.npz',audit/'contract.json',audit/'summary.json',audit/'raw_physical_audit.npz']
    for cid in pair_ids:
        f=audit/('current_geometry_audit/pair%d_raw.npz'%cid);inputs.append(f)
        with np.load(f) as raw:
            mask=(old['contact_keys'][:,0]==cid)&old['contact_supported']
            adapted=adapt_current_geometry(raw,old['contact_keys'][mask,1])
            # No display interpolation, clipping or removal of original rows.
            for name in raw.files:np.testing.assert_array_equal(adapted[name],raw[name])
        prepared.append((cid,adapted))
    hashes={str(p):digest(p) for p in inputs};context.verify_parent_unchanged()
    output.mkdir(exist_ok=False);anchor=output/'anchor';anchor.mkdir();geometry=anchor/'current_geometry_audit';geometry.mkdir()
    for name in ['candidate.npz','raw_physical_audit.npz']:shutil.copyfile(audit/name,anchor/name)
    events=[]
    for cid,raw in prepared:
        np.savez_compressed(geometry/('pair%d_raw.npz'%cid),**raw)
        events.append(dict(pair=cid,newly_supported_node_ids=raw['newly_supported_node_ids'].tolist()))
    write_json_atomic(geometry/'summary.json',dict(candidate_sha256=sha,current_geometry_gates_passed=True,pairs=pairs,
        accepted_support_events=events,history_events_resolved=False,source_audit_sha256=digest(audit/'summary.json'),**meta))
    result=dict(stage='prepared_actual_increment_anchor',candidate_sha256=sha,audited_source=str(audit),
        input_sha256=hashes,**meta,FEM_field_labels=False,history_events_resolved=False,full15deg_ready=False)
    write_json_atomic(output/'contract.json',result)
    context.verify_parent_unchanged()
    if any(digest(p)!=h for p,h in hashes.items()):raise ValueError('Independent replay changed during preparation')
    return result
