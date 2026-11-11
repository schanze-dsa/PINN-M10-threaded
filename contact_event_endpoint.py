"""Locate, numerically solve and independently audit a normal-event endpoint.

This is a backend connection, not an M10/native acceptance oracle. It does not
interpolate solved fields, create gate booleans, commit history or skip a root0
event. Predictor must re-evaluate the old branch, without clipped release p.
"""
from pathlib import Path
import numpy as np
import hashlib,traceback
from contact_events import locate_first_event
from projected_path_state import REQUIRED_GATES,_keys,_mask
from atomic_status import write_json_atomic


def solve_event_endpoint(predictor,old_active,solver,auditor,output,*,parent_id,material_keys,
                         gap_tolerance_mm,pressure_tolerance_MPa,probes=16,fraction_tolerance=1e-10):
    keys=_keys(material_keys);active=_mask(old_active)
    if keys.ndim!=2 or keys.shape[1]!=2 or len(np.unique(keys,axis=0))!=len(keys) or active.shape!=(len(keys),):raise ValueError('Complete unique normal branch inventory required')
    if not isinstance(parent_id,str) or not parent_id or not all(np.isfinite(v) and v>0 for v in [gap_tolerance_mm,pressure_tolerance_MPa]):raise ValueError('Explicit parent and physical root tolerances required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    try:
        bracket=locate_first_event(predictor,active,probes=probes,fraction_tolerance=fraction_tolerance)
        if bracket is None:
            result=dict(stage='no_detected_event',normal_state_solved=False,history_committed=False,load_advanced=False,
                limitation='finite branch probing does not certify absence of arbitrarily short hidden events')
            write_json_atomic(output/'summary.json',result);return result
        write_json_atomic(output/'bracket.json',bracket)
        solved=solver(bracket['fraction'])
        if not np.isfinite(solved['fraction']) or abs(solved['fraction']-bracket['fraction'])>fraction_tolerance:raise ValueError('Numerical solve belongs to a different path fraction')
        raw={k:np.array(v,copy=True) for k,v in solved['raw'].items()}
        if any(v.dtype.kind not in 'biuf' for v in raw.values()):raise ValueError('Real numerical endpoint fields required')
        raw_file=output/'raw_endpoint.npz';np.savez_compressed(raw_file,**raw)
        state_sha=hashlib.sha256(raw_file.read_bytes()).hexdigest()
        if not {'gap','pressure'}.issubset(raw) or any(not np.isfinite(v).all() for v in raw.values()):raise ValueError('Actual finite numerical endpoint fields required; failed raw fields retained')
        if raw['gap'].shape!=(len(keys),) or raw['pressure'].shape!=(len(keys),):raise ValueError('Endpoint normal field inventory mismatch')
        for a in raw.values():a.setflags(write=False)
        errors=[];events=[]
        for event in bracket['events']:
            i=event['point'];value=float(raw['gap'][i] if event['kind']=='closure' else raw['pressure'][i])
            limit=gap_tolerance_mm if event['kind']=='closure' else pressure_tolerance_MPa
            errors.append(dict(point=i,kind=event['kind'],value=value,tolerance=limit))
            events.append(dict(pair=int(keys[i,0]),node=int(keys[i,1]),kind=event['kind']))
        write_json_atomic(output/'root_checks.json',dict(checks=errors))
        if any(abs(v['value'])>v['tolerance'] for v in errors):raise ValueError('Numerical endpoint does not satisfy the located event root')
        audit=auditor(dict(fraction=solved['fraction'],raw=raw,state_sha256=state_sha,parent_id=parent_id))
        write_json_atomic(output/'audit.json',audit)
        if audit.get('parent_id')!=parent_id or audit.get('state_sha256')!=state_sha:raise ValueError('Independent endpoint audit identity mismatch')
        if any(audit.get('gates',{}).get(name) is not True for name in REQUIRED_GATES):raise ValueError('Endpoint independent physical/path audit incomplete or failed')
        if hashlib.sha256(raw_file.read_bytes()).hexdigest()!=state_sha:raise ValueError('Endpoint raw fields changed during audit')
        result=dict(stage='numerical_endpoint_audited',parent_id=parent_id,fraction=solved['fraction'],events=events,state_sha256=state_sha,
            audit=audit,normal_state_solved=True,history_committed=False,load_advanced=False,
            zero_fraction=solved['fraction']==0.,scope='Caller numerical backend endpoint; not a full native M10 path certificate')
        write_json_atomic(output/'summary.json',result);return result
    except Exception:
        write_json_atomic(output/'failure.json',dict(error=traceback.format_exc(),history_committed=False,load_advanced=False));raise
