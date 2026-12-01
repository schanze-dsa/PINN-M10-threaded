"""Trust box, bounded continuation and physical trial filters for support events."""
from dataclasses import dataclass

import numpy as np

from atomic_status import write_json_atomic
from update66_free_body import trial_rule


@dataclass
class EventProgress:
    update: int
    ordinary_limit: int
    event_limit: int
    completed: int = 0
    events: int = 0

    def next(self, retained, support_event):
        if retained:
            self.update += 1
            if support_event:
                self.events += 1
            else:
                self.completed += 1
                self.events = 0
        return self.events < self.event_limit and self.completed < self.ordinary_limit


def remaining_step(displacement, direction, radius):
    """Largest forward fraction inside the entire current trust box, up to one."""
    displacement, direction = np.asarray(displacement), np.asarray(direction)
    if not np.isfinite(displacement).all() or not np.isfinite(direction).all():
        raise ValueError('Nonfinite trust-box motion')
    if np.max(np.abs(displacement)) > radius:
        raise ValueError('Event anchor already lies outside the original trust box')
    used = direction != 0
    room = radius - np.sign(direction[used]) * displacement[used]
    return min(1., float(np.min(room / np.abs(direction[used]), initial=1.)))


def trial_filter(old, new, before, after):
    """Apply fixed-scale body descent and the existing force/moment norms."""
    reasons = []
    previous, candidate = old['body_residual_L2_N'], new['body_residual_L2_N']
    if not (all(np.isfinite(candidate[b]) and candidate[b] <= previous[b] for b in (1,2))
            and any(candidate[b] < previous[b] for b in (1,2))):
        reasons.append('fixed_scale_body1_body2_descent_failed')
    if not all(new['body_relative'][b] <= .01 for b in (3,4)):
        reasons.append('body3_body4_physical_gate_failed')
    for group in ((1,2),(3,4)):
        _, why = trial_rule(before, after, [old['body_wrenches'][b] for b in group],
                           [new['body_wrenches'][b] for b in group])
        for item in why:
            if item.startswith('body') and group[0] == 3:
                item = f'body{int(item[4])+2}{item[5:]}'
            if item not in reasons:
                reasons.append(item)
    return reasons


def verify_loss_endpoint(engine, left, right, left_folder, right_folder, event, geometries):
    """Record actual bracket fields and verify the area × finite traction bound."""
    from audit_update66_spin_support_nodes import node_ledger
    from diagnose_update66_fixed_contact_20261113 import read_npz

    limits = []
    for pair in engine.pairs:
        cid = pair[0]
        lost = event['right_trial_losses'][str(cid)]
        if not lost:
            continue
        g = read_npz(left_folder/f'pair{cid}_geometry.npz')
        before, quadrature = node_ledger(engine,pair,left,dict(mass=g['area'],pieces=g['pieces']),
                                         read_npz(left_folder/f'pair{cid}_field.npz'),lost)
        after, _ = node_ledger(engine,pair,right,geometries[cid],
                              read_npz(right_folder/f'pair{cid}_field.npz'),lost)
        for a,b in zip(before,after):
            if a['area_mm2']<=0 or b['area_mm2']!=0:
                raise ValueError('Support loss must end at exact zero area')
            traction = float(np.linalg.norm(a['traction_global_MPa']))
            bound = a['weak_weight_mm2']*traction
            key = f"node{a['node']}_"
            left_norms = [np.linalg.norm(quadrature[key+name],axis=-1).sum()
                          for name in ('source_force_N','target_force_N')]
            if not np.isfinite(traction) or any(v > bound*(1+1e-12) for v in left_norms):
                raise ValueError('Loss endpoint does not obey the exact area-traction force bound')
            if any(b['source_force_N']+b['target_force_N']):
                raise ValueError('Zero-area support has nonzero force')
            limits.append(dict(pair=cid, before=a, after=b, area_traction_bound_N=bound,
                               left_integration_L1_by_side_N=left_norms))
    write_json_atomic(right_folder/'event_force_limit.json',dict(
        left_alpha=event['left_alpha'], post_event_alpha=event['trial_alpha'],
        material_history_parent=engine.context.parent_id, disappearing=limits))


def balance_deltas(engine, center, trial):
    from diagnose_update66_fixed_contact_20261113 import read_npz

    old, new = (read_npz(path/'body_residuals.npz') for path in (center,trial))
    old_internal, new_internal = (read_npz(p/'internal_forces.npz') for p in (center,trial))
    old_pose, new_pose = (read_npz(p/'trial_input.npz') for p in (center,trial))
    new_pairs = read_npz(trial/'pair_nodal_forces.npz')
    prior_path = center/'pair_nodal_forces.npz'
    old_pairs = read_npz(prior_path) if prior_path.is_file() else None
    arrays, rows = {}, {}
    for body,cid in ((1,5),(2,9)):
        mesh = engine.meshes[body]
        if len(mesh['fixed_dofs']) or body == int(engine.boundary['remote_body']):
            raise ValueError('Free-body ledger needs explicit reactions for constrained bodies')
        pair = next(p for p in engine.pairs if p[0] == cid)
        nodes = mesh['node_ids']
        mask = np.isin(nodes,engine.ids[np.unique(pair[4])])
        key = f'body{body}_pair{cid}_N'
        contact = f'body{body}_contact_force_N'
        equation = f'body{body}_equation_N'
        internal = f'body{body}_internal_force_N'
        old_contact, new_contact = old[contact].reshape(-1,3)[mask], new[contact].reshape(-1,3)[mask]
        new_focus = new_pairs[key].reshape(-1,3)[mask]
        if old_pairs is not None:
            old_focus = old_pairs[key].reshape(-1,3)[mask]
        else:
            for other,source,target,sf,tf,*_ in engine.pairs:
                if other != cid and body in (source,target):
                    if np.intersect1d(nodes[mask],engine.ids[sf if source==body else tf]).size:
                        raise ValueError('The checkpoint needs resolved per-pair nodal forces on overlapping regions')
            old_focus = old_contact
        d_int = (new_internal[internal]-old_internal[internal]).reshape(-1,3)[mask]
        d_contact = new_contact-old_contact
        d_spring = (engine.springs[body]@(new_pose[f'body{body}_u']-old_pose[f'body{body}_u']).ravel()).reshape(-1,3)[mask]
        before = old[equation].reshape(-1,3)[mask]
        after = new[equation].reshape(-1,3)[mask]
        np.testing.assert_allclose(after-before,d_int-d_contact+d_spring,atol=1e-10,rtol=1e-8)
        prior = read_npz(center/f'pair{cid}_field.npz')
        current = read_npz(trial/f'pair{cid}_field.npz')
        support = lambda f: set(f['keys'][:,1].tolist())
        active = lambda f: set(f['keys'][f['active_law'],1].tolist())
        rows[body] = dict(pair=cid, support_gained=sorted(support(current)-support(prior)),
                          support_lost=sorted(support(prior)-support(current)),
                          active_entered=sorted(active(current)-active(prior)),
                          active_left=sorted(active(prior)-active(current)),
                          axial_before_N=float(np.linalg.norm(before[:,2])),
                          axial_after_N=float(np.linalg.norm(after[:,2])))
        arrays.update({f'body{body}_{k}': v for k,v in dict(node_ids=nodes[mask], old_residual_N=before,
            new_residual_N=after, delta_internal_N=d_int, delta_contact_N=d_contact, delta_spring_N=d_spring,
            delta_focus_pair_contact_N=new_focus-old_focus).items()})
    np.savez_compressed(trial/'focused_balance.npz',**arrays)
    return rows
