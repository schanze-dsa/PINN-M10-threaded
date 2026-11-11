"""Actual accepted/current configurations and load identity for M10 builders."""
from pathlib import Path
import hashlib
import numpy as np
from increment_audit_context import IncrementAuditContext


def load_angle_deg(context=None):
    if context is None:return .03
    if not isinstance(context,IncrementAuditContext):raise ValueError('Actual advancing accepted-state context required')
    context.verify_parent_unchanged()
    return context.target_angle_deg


def increment_metadata(context=None):
    angle=load_angle_deg(context)
    if context is None:return dict(accepted_steps=0,target_angle_deg=angle)
    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in context.provenance['input_paths']}
    context.verify_parent_unchanged()
    return dict(accepted_steps=context.accepted_steps,history_parent_id=context.parent_id,
        old_angle_deg=context.angle_deg,target_angle_deg=angle,accepted_input_sha256=hashes)


def require_increment_identity(context,identity):
    if context is None:return
    expected=increment_metadata(context)
    for key,value in expected.items():
        if identity.get(key)!=value:raise ValueError('Increment cache identity differs: '+key)


def configuration_coordinates(ids,reference,meshes,candidate,context=None):
    ids=np.asarray(ids);X=np.asarray(reference,float)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(np.diff(ids)<=0) or X.shape!=(len(ids),3) or not np.isfinite(X).all():
        raise ValueError('Sorted unique original node identities and finite coordinates required')
    if context is not None:
        load_angle_deg(context)
        if tuple(sorted(meshes))!=tuple(context.body_ids):raise ValueError('Accepted body inventory differs')
    old=X.copy();current=X.copy();seen=np.zeros(len(ids),bool)
    for body,mesh in meshes.items():
        nodes=np.asarray(mesh['node_ids']);ix=np.searchsorted(ids,nodes)
        if np.any(ix>=len(ids)) or not np.array_equal(ids[ix],nodes) or np.any(seen[ix]):
            raise ValueError('Original body nodes are absent, reordered or shared across bodies')
        if not np.array_equal(X[ix],mesh['X']):raise ValueError('Original body/reference coordinates differ')
        seen[ix]=True;u=np.asarray(candidate['body%d_u'%body],float)
        if u.shape!=X[ix].shape or not np.isfinite(u).all():raise ValueError('Finite matching current body displacement required')
        current[ix]+=u
        if context is not None:
            previous=np.asarray(context.old_body_displacement(body),float)
            if previous.shape!=u.shape or not np.isfinite(previous).all():raise ValueError('Accepted body displacement topology differs')
            old[ix]+=previous
    if context is not None:context.verify_parent_unchanged()
    return old,current
