"""Joint NN history from the actual accepted parent, including later steps.

Persistent branches only. Genuine changes still require an equilibrated event
endpoint; this adapter neither resets memory nor certifies the native path.
"""
from pathlib import Path
import numpy as np
from joint_initial_history import resolve_initial_history
from increment_audit_context import IncrementAuditContext
from projected_path_state import _keys,TransitionRequired


def verify_increment_response_identity(context,joint_identity,global_identity):
    if context is None:return
    if not isinstance(context,IncrementAuditContext):raise ValueError('Actual advancing accepted-state audit context required')
    context.verify_parent_unchanged()
    for identity in [joint_identity,global_identity]:
        if identity.get('history_parent_id')!=context.parent_id or identity.get('target_angle_deg')!=context.target_angle_deg:
            raise ValueError('Current body/contact differential cache must identify the actual accepted parent and advancing target angle')


def accepted_history_force_chart(chart,keys,context):
    updated={k:np.array(v,copy=True) for k,v in chart.items()}
    if context is None:return updated,None
    context.verify_parent_unchanged()
    normal=context.normal_history(keys)
    if int(updated['normal_mode_code'])!=1 or updated['normal_multiplier_history_MPa'].shape!=normal.shape:
        raise ValueError('Original augmented law and matching material inventory required for history transfer')
    previous=updated['normal_multiplier_history_MPa'].copy()
    updated['normal_multiplier_history_MPa']=normal.copy()
    return updated,dict(parent_id=context.parent_id,accepted_steps=context.accepted_steps,
        old_history_metadata_MPa=previous.tolist(),accepted_history_metadata_MPa=normal.tolist(),
        force_chart_coefficients_changed=False,normal_law_changed=False)


def resolve_joint_history(keys,initial_provider=None,*,context=None,frame_provider=None,allow_trial_events=False):
    if context is None:
        if frame_provider is not None:raise ValueError('Material frame provider requires an actual accepted context')
        return resolve_initial_history(keys,initial_provider)
    if initial_provider is not None:raise ValueError('Cannot mix initial-zero initialization with accepted incremental history')
    if not isinstance(context,IncrementAuditContext) or not callable(frame_provider):
        raise ValueError('Actual accepted context and explicit current/old material frames required')
    context.verify_parent_unchanged();keys=_keys(keys)
    if keys.ndim!=2 or keys.shape[1]!=2 or not len(keys) or len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError('Unique complete current material keys required')
    frames=frame_provider(keys.copy())
    if frames.get('parent_id')!=context.parent_id or frames.get('target_angle_deg')!=context.target_angle_deg or not np.array_equal(frames.get('keys'),keys):
        raise ValueError('Material frame identity/order does not match the actual increment')
    paths=frames.get('input_paths')
    if not isinstance(paths,list) or not paths or any(not isinstance(p,str) or not Path(p).is_file() for p in paths):
        raise ValueError('Recorded current material frame input provenance required')
    value=context.contact_prior(keys,frames['old_frame'],frames['current_frame'],frames['active'],allow_trial_support_history=allow_trial_events)
    if value['events'] and not allow_trial_events:raise TransitionRequired(value['events'])
    slip=np.array(value['prior_elastic_local_mm'],copy=True);normal=np.array(value['normal_multiplier_history_MPa'],copy=True)
    if slip.shape!=(len(keys),2) or normal.shape!=(len(keys),) or not np.isfinite(slip).all() or not np.isfinite(normal).all() or np.any(normal<0):
        raise ValueError('Invalid complete accepted contact history')
    context.verify_parent_unchanged();slip.setflags(write=False);normal.setflags(write=False)
    report=dict(context.provenance,history='actual accepted persistent-branch material memory; native path certification remains independent',
        input_paths=list(dict.fromkeys(context.provenance['input_paths']+paths)),trial_events=value['events'],events_resolved=False)
    return slip,normal,report
