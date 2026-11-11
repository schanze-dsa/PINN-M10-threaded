"""Reuse old raw audit chunks only with identical actual history and target.

The narrowly checked legacy bridge is for the unchanged initial unloaded
reference only; later increments require explicit new metadata.
"""
import numpy as np
from increment_configuration import increment_metadata,require_increment_identity


def audited_increment_metadata(context,identity):
    meta=increment_metadata(context)
    if context is None:return meta
    if identity.get('history_parent_id') is not None:
        require_increment_identity(context,identity);return meta
    old=context.store.recover();history=identity.get('history',{})
    if not isinstance(history,dict) or context.accepted_steps!=0 or context.angle_deg!=0. or old['head']['reference_only'] is not True:
        raise ValueError('Legacy audit reuse is restricted to the actual initial zero reference')
    if old['id']!=context.parent_id or history.get('parent_id')!=context.parent_id or history.get('old_angle_deg')!=0. or identity.get('angle_deg')!=context.target_angle_deg or history.get('target_angle_deg')!=context.target_angle_deg:
        raise ValueError('Original audited history/target identity differs')
    if identity.get('accepted_input_sha256')!=meta['accepted_input_sha256']:raise ValueError('Audited accepted-history input hashes differ')
    a=old['arrays'];zero=['contact_multipliers_N','contact_elastic_slip','normal_augmented_multiplier_MPa']
    zero += ['body%d_%s'%(b,k) for b in context.body_ids for k in ['u','strain']]
    if any(np.any(a[k]!=0) for k in zero) or any(not np.array_equal(a['body%d_F'%b],np.broadcast_to(np.eye(3),a['body%d_F'%b].shape)) for b in context.body_ids):
        raise ValueError('A legacy initial audit cannot replace a preloaded/nonzero accepted history')
    return dict(meta,legacy_initial_audit_context=True)
