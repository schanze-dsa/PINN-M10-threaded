"""Bracket and verify consecutive support changes on a single predictor ray."""
import json
from copy import copy

import numpy as np

from atomic_status import write_json_atomic
from current_area_pressure import locate_support_event
from update66_spin_event_progress import verify_loss_endpoint
from update66_spin_support_event import actual_geometry, geometry, verify_incoming_history


def trial_engine(engine):
    """Share immutable mesh and parent arrays, isolate trial witness registration."""
    isolated = copy(engine)
    isolated.context = copy(engine.context)
    isolated.context._seeded_keys = engine.context._seeded_keys.copy()
    return isolated


def bracket_path(sample, cap):
    """Keep distinct observed brackets separate at the existing 1/4096 resolution."""
    previous = 0.
    tolerance = cap/4096.
    for end in np.linspace(0.,cap,9)[1:]:
        while np.any((sample(previous)>0) != (sample(end)>0)):
            if end-previous <= tolerance:
                left, right = previous, end
                changed = np.flatnonzero((sample(left)>0) != (sample(right)>0))
            else:
                left,right,changed = locate_support_event(sample,previous,end,probes=1,
                                                          fraction_tolerance=tolerance)
            yield dict(left=left,right=right,changed=changed.tolist())
            previous = right
        previous = end


class BatchRejected(ValueError):
    """A sampled support transition or endpoint did not satisfy this experiment."""


def bounded_ray(engine, at, cap, keys, support, base_info, folder, evaluate, assess, reject,
                intermediate, inside, status, *, roundoff_force_N, max_witnesses=4):
    """Validate true left/right constitutive fields and then the predictor endpoint."""
    cache, materials = {}, []
    folder.mkdir()

    def scan(alpha):
        if alpha not in cache:
            x = actual_geometry(engine,at(alpha))
            cache[alpha] = {pair[0]:geometry(engine,pair,x) for pair in engine.pairs}
            status('sampling_batch_geometry', alpha=float(alpha), samples=len(cache))
        return cache[alpha]

    def areas(alpha):
        return np.concatenate([g['mass'] for g in scan(alpha).values()])

    def support_at(alpha):
        return {cid:engine.ids[g['nodes'][g['mass']>0]] for cid,g in scan(alpha).items()}

    for cid,g in scan(0.).items():
        ids = engine.ids[g['nodes']]
        np.testing.assert_array_equal(ids[g['mass']>0],support[cid])
        materials.extend((cid,int(node)) for node in ids)

    def true_state(alpha, path, stage):
        point = at(alpha)
        if not inside(point):
            raise BatchRejected('A sampled pose exceeded the original trust box')
        status(stage,alpha=float(alpha),trial=str(path))
        field = evaluate(point,keys,support_at(alpha),path)
        if field.get('requires_support_relinearization'):
            raise ValueError('Independent support search disagrees with the ray witness')
        return point,field,assess(path,field,alpha=alpha)

    events, last_info, last_state = [], base_info, None
    for event in bracket_path(areas,cap):
        if len(events) == max_witnesses:
            raise BatchRejected('Predictor ray exceeded the bounded witness budget')
        lo,hi = event['left'],event['right']
        left_support,right_support = support_at(lo),support_at(hi)
        losses = {str(c):np.setdiff1d(left_support[c],right_support[c]).tolist() for c in support}
        gains = {str(c):np.setdiff1d(right_support[c],left_support[c]).tolist() for c in support}
        event.update(left_alpha=lo,trial_alpha=hi,
                     material_keys=[materials[i] for i in event['changed']],
                     right_trial_losses=losses,right_trial_gains=gains)
        event_dir = folder/f'bracket_{len(events):02d}'
        event_dir.mkdir()
        write_json_atomic(event_dir/'bracket.json',event)
        left_dir,right_dir = event_dir/'left',event_dir/'right'
        left, left_field, left_info = true_state(lo,left_dir,'reintegrating_batch_event_left')
        birth = any(gains.values())
        if birth:
            event['history_parent'] = engine.context.parent_id
            event['birth_history'] = []
            for pair in engine.pairs:
                cid = pair[0]
                for node in gains[str(cid)]:
                    try:
                        proof = verify_incoming_history(engine,pair,np.array([[cid,node]],dtype=np.int64))
                    except (ValueError, KeyError) as error:
                        raise BatchRejected(f'Pair {cid}, node {node}: {error}') from error
                    event['birth_history'].append(dict(pair=cid,node=node,
                        source='verified_initial_seed' if proof else 'committed_supported_material',
                        witness=proof))
            write_json_atomic(event_dir/'bracket.json',event)
        right, right_field, right_info = true_state(hi,right_dir,'reintegrating_batch_event_right')
        if birth:
            from audit_update66_spin_support_nodes import audit_changed_nodes
            audit_changed_nodes(engine,left,right,left_dir,right_dir,event,scan(hi))
            write_json_atomic(event_dir/'witness_metrics.json',dict(left=left_info,right=right_info))
        if reject(left_field) or reject(right_field):
            raise BatchRejected('An event bracket failed a physical trial gate')
        if (lo > 0 and intermediate(base_info,left_info)) or intermediate(last_info,right_info):
            raise BatchRejected('An event witness worsened the balance or wrench filters')
        if len(event['changed']) > 1:
            _,middle,_ = true_state((lo+hi)/2.,event_dir/'middle','checking_overlapping_event_brackets')
            if reject(middle):
                raise BatchRejected('A shared bracket has an inadmissible intermediate state')
        verify_loss_endpoint(engine,left,right,left_dir,right_dir,event,scan(hi))
        limit = json.loads((right_dir/'event_force_limit.json').read_text())
        if any(v['area_traction_bound_N'] > roundoff_force_N for v in limit['disappearing']):
            raise BatchRejected('Resolved support loss is outside the near-zero force experiment')
        events.append(event)
        last_info = right_info
        last_state = (right,right_field,right_info,right_dir)
        write_json_atomic(folder/'event_witnesses.json',dict(events=events, samples=sorted(cache)))
        if birth:
            # A newly coupled DOF requires a fresh tangent before leaving this bracket.
            return (*last_state, events)
    if last_state is not None and events[-1]['right'] == cap:
        return (*last_state, events)
    endpoint = folder/'endpoint'
    point,field,info = true_state(cap,endpoint,'reintegrating_batch_ray_endpoint')
    return point,field,info,endpoint,events


def scaled_kkt_probe(factor, direction, dual):
    """One-direction lower bound for the equilibrated KKT infinity condition."""
    x = np.r_[direction[factor.free],dual] / factor.scale
    ax = factor.scale * (factor.A @ (factor.scale*x))
    maximum = 0.
    for first in range(0,len(x),4096):
        last = min(first+4096,len(x))
        rows = factor.A[first:last]
        maximum = max(maximum,float(np.max(factor.scale[first:last]*(abs(rows)@factor.scale))))
    denom = np.linalg.norm(ax,ord=np.inf)
    return None if denom == 0 else float(maximum*np.linalg.norm(x,ord=np.inf)/denom)
