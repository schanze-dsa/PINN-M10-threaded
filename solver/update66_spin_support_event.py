"""Numerical support transitions within a trial at the same physical load."""
import numpy as np

from current_area_pressure import locate_support_event
from increment_configuration import configuration_coordinates
from initial_support_history import CoplanarZeroHistorySeed
from run_update66_zero_area_20261112 import geometry


def predictor_force_scale(contact_force_norms_N):
    """Fix one physical scale for all body nodes through the first-angle solve."""
    norms = np.asarray(contact_force_norms_N, dtype=float)
    if norms.shape != (4,) or not np.isfinite(norms).all() or np.any(norms < 0):
        raise ValueError('Expected four physical predictor contact-force norms')
    largest = float(norms.max())
    return largest if largest > 0 else 1.


def event_endpoint(sample, proposed_alpha, *, allow_origin_birth_jump=True):
    """Bracket the observed event and choose a right-sided evaluation point."""
    bracket = locate_support_event(sample, 0., proposed_alpha, probes=4,
                                   fraction_tolerance=proposed_alpha/4096.)
    if bracket is None:
        raise ValueError('Support change did not reproduce on the actual pose path')
    left, right, indices = bracket
    old, new = sample(left)[indices], sample(right)[indices]
    gains = indices[(old == 0) & (new > 0)]
    losses = indices[(old > 0) & (new == 0)]
    # An origin birth has zero left area. Evaluate the supplied finite right
    # side using fresh integration and an actual merit check. The old tangent
    # only proposes that point. For an interior event use the bracket endpoint.
    origin_birth = left == 0 and len(losses) == 0
    return dict(left_alpha=left, right_alpha=right,
                trial_alpha=proposed_alpha if origin_birth and allow_origin_birth_jump else right,
                origin_birth=origin_birth, gains_only=not len(losses),
                gained=gains.tolist(), lost=losses.tolist(),
                left_area_mm2=old.tolist(), right_area_mm2=new.tolist())


def actual_geometry(engine, point):
    _, x = configuration_coordinates(engine.ids, engine.reference, engine.meshes,
                                     point, engine.context)
    return x


def verify_incoming_history(engine, pair, keys):
    """Register eligible zero-reference material; retain all existing memory."""
    if not len(keys):
        return None
    ctx = engine.context
    indexes = ctx._indices(keys)
    incoming = keys[~ctx._arrays['contact_supported'][indexes]]
    if not len(incoming):
        return None
    cid, _, _, sf, tf, *_ = pair
    sn, faces = np.unique(sf, return_inverse=True)
    tn, targets = np.unique(tf, return_inverse=True)
    seed = CoplanarZeroHistorySeed(ctx.store, cid, incoming, engine.old[sn],
        faces.reshape(sf.shape), engine.old[tn], targets.reshape(tf.shape))
    ctx.register_initial_seed(seed)
    return seed.report


def resolve_trial_support(engine, first_pair, support, at, alpha, *, all_pairs=False):
    """Record the support event and re-search every pair in the selected pose."""
    pair = next(item for item in engine.pairs if item[0] == first_pair)
    cache = {}
    scanned = engine.pairs if all_pairs else [pair]

    def sample(fraction):
        if fraction not in cache:
            x = actual_geometry(engine, at(fraction))
            cache[fraction] = {item[0]:geometry(engine, item, x) for item in scanned}
        return np.concatenate([g['mass'] for g in cache[fraction].values()])

    event = event_endpoint(sample, alpha, allow_origin_birth_jump=not all_pairs)
    sample(event['trial_alpha'])
    ids, cids = [], []
    for cid, g0 in cache[0.].items():
        nodes = engine.ids[g0['nodes']]
        np.testing.assert_array_equal(nodes[g0['mass'] > 0], support[cid])
        ids.extend(nodes.tolist())
        cids.extend([cid]*len(nodes))
    changes = {}
    for name in ('gained', 'lost'):
        changes[name] = [[cids[i],ids[i]] for i in event[name]]
        event[name] = [node for _,node in changes[name]]
    if all_pairs:
        event['bracket_material_keys'] = changes
        event['observed_event_pairs'] = sorted({p for v in changes.values() for p,_ in v})
    point = at(event['trial_alpha'])
    x = actual_geometry(engine, point)
    verified, histories, geometries = {}, [], {}
    for item in engine.pairs:
        cid = item[0]
        data = cache[event['trial_alpha']].get(cid)
        if data is None:
            data = geometry(engine, item, x)
        ids = engine.ids[data['nodes'][data['mass'] > 0]]
        incoming = np.setdiff1d(ids, support[cid])
        keys = np.column_stack([np.full(len(incoming), cid, dtype=np.int64), incoming])
        proof = verify_incoming_history(engine, item, keys)
        if proof is not None:
            histories.append(proof)
        verified[cid], geometries[cid] = ids, data
    if all(np.array_equal(verified[cid], ids) for cid, ids in support.items()):
        raise ValueError('The selected right side does not have changed support')
    event.update(pair=first_pair, history_witnesses=histories,
        right_trial_gains={str(p): np.setdiff1d(v, support[p]).tolist() for p,v in verified.items()},
        right_trial_losses={str(p): np.setdiff1d(support[p], v).tolist() for p,v in verified.items()},
        material_history_parent=engine.context.parent_id, loads_committed=False)
    return point, verified, geometries, event
