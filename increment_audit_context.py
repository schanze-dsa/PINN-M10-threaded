"""Bind an independent nonlinear replay to its actual immutable old HEAD.

No event is solved here. Raw branch differences remain reportable, and a newly
supported point needs a separately checked initial-zero witness or event solve.
"""
import numpy as np
from accepted_increment_context import AcceptedIncrementContext
from increment_contact_replay import transport_old_elastic
from projected_path_state import _keys,_mask


class IncrementAuditContext(AcceptedIncrementContext):
    def __init__(self,store,target_angle_deg,training_contract,*,allow_legacy_zero=False):
        super().__init__(store);self.store=store
        if isinstance(target_angle_deg,bool) or not np.isfinite(target_angle_deg) or not self.angle_deg<target_angle_deg<=15:
            raise ValueError('Actual advancing target angle required')
        if training_contract.get('angle_deg')!=target_angle_deg:raise ValueError('Training/audit target angles differ')
        history=training_contract.get('history',{})
        if not isinstance(history,(dict,str)):raise ValueError('Invalid training history provenance')
        parent=history.get('parent_id') if isinstance(history,dict) else None
        if parent!=self.parent_id:
            if not allow_legacy_zero or parent is not None or self.angle_deg!=0 or self.accepted_steps!=0 or store.recover()['head']['reference_only'] is not True:
                raise ValueError('Training and audit must share the actual accepted parent')
            a=self._arrays;zero=['contact_multipliers_N','contact_elastic_slip','normal_augmented_multiplier_MPa']
            zero += ['body%d_%s'%(b,k) for b in self.body_ids for k in ['u','strain']]
            if any(np.any(a[k]!=0) for k in zero) or any(not np.array_equal(a['body%d_F'%b],np.broadcast_to(np.eye(3),a['body%d_F'%b].shape)) for b in self.body_ids):
                raise ValueError('Legacy candidate may only be replayed from the actual unloaded zero reference')
        self.target_angle_deg=float(target_angle_deg);self._seeded_keys=set()
        self.provenance=dict(parent_id=self.parent_id,old_angle_deg=self.angle_deg,target_angle_deg=self.target_angle_deg,
            accepted_steps=self.accepted_steps,legacy_zero_candidate=parent is None,
            input_paths=[str(store.root/'states'/self.parent_id/name) for name in ['manifest.json','state.npz']],
            transport='explicit convected source material frame; native full-path transport gate pending')

    def register_initial_seed(self,seed):
        self.initial_support_prior(seed,self.store,seed._keys)
        self._seeded_keys.update(map(tuple,seed._keys))

    def old_body_displacement(self,body):
        if body not in self.body_ids:raise ValueError('Unknown accepted body')
        return self._arrays['body%d_u'%body]

    def contact_prior(self,keys,old_frame,current_frame,active,*,allow_trial_support_history=False):
        keys=_keys(keys);ix=self._indices(keys);active=_mask(active)
        if active.shape!=(len(keys),):raise ValueError('Current branch inventory mismatch')
        events=[]
        for j in range(len(keys)):
            key=tuple(keys[j]);pair,node=map(int,key)
            if not self._arrays['contact_supported'][ix[j]]:
                if key not in self._seeded_keys:
                    if not allow_trial_support_history:raise ValueError('New support has no accepted old-history endpoint/initial witness')
                    # Read the existing accepted zero values, never invent or
                    # reset memory. The support event stays unresolved and
                    # cannot be committed without its separate endpoint audit.
                    if (self._arrays['contact_active'][ix[j]] or np.any(self._arrays['contact_elastic_slip'][ix[j]]!=0)
                        or np.any(self._arrays['contact_multipliers_N'][ix[j]]!=0) or self._arrays['normal_augmented_multiplier_MPa'][ix[j]]!=0):
                        raise ValueError('Unsupported accepted material point has nonzero history')
                events.append(dict(pair=pair,node=node,kind='support_gain'))
            previous=bool(self._arrays['contact_active'][ix[j]])
            if previous!=bool(active[j]):events.append(dict(pair=pair,node=node,kind='closure' if active[j] else 'release'))
        result=transport_old_elastic(self._arrays['contact_elastic_slip'][ix],old_frame,current_frame)
        return dict(prior_elastic_local_mm=result['old_local_mm'],normal_multiplier_history_MPa=self.normal_history(keys),
            transported_old_elastic_global_mm=result['transported_global_mm'],transport_rotation=result['rotation'],
            events=events,events_resolved=False)

    def verify_parent_unchanged(self):
        if self.store.recover()['id']!=self.parent_id:raise ValueError('Accepted parent changed during independent replay')
