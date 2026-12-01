"""Locate and audit the real pair-7 zero-area endpoint on the repaired-66 path."""
import argparse
import json
from pathlib import Path
import time
import traceback
import zipfile

from run_update66_mixed_contact_20261112 import (
    AFTER, PROJECT, ROOT, CurrentTrial, digest, inputs, local_source_closure,
    read_npz, write_json_atomic,
)

import numpy as np

from audit_current_projected_geometry import evaluate_pair
from current_area_pressure import integrate_pressure, locate_support_event
from increment_configuration import configuration_coordinates


def geometry(engine, pair, x):
    _, _, _, sf, tf, pinball, *_ = pair
    sn, si = np.unique(sf, return_inverse=True)
    tn, ti = np.unique(tf, return_inverse=True)
    num, mass, meta = evaluate_pair(x[sn], si.reshape(sf.shape), x[tn], ti.reshape(tf.shape), pinball)
    if meta['failures'] or np.any(mass < 0):
        raise ValueError(f'Current pair {pair[0]} projection failed')
    return dict(nodes=sn, numerator=num, mass=mass, pieces=meta['overlap_pieces'])


def trial_candidate(engine, seed, du, alpha):
    offset = 0
    candidate = dict(seed)
    for b in engine.context.body_ids:
        name = f'body{b}_u'
        count = seed[name].size
        candidate[name] = seed[name]+alpha*du[offset:offset+count].reshape(seed[name].shape)
        offset += count
    if offset != len(du):
        raise ValueError('Expected complete four-body direction')
    return candidate


def star_work(engine, pair, x, g, query):
    cid, sb, tb, sf, tf, *_ = pair
    pieces = {i: [] for i in range(len(sf))}
    for i, j, measure in g['pieces']:
        if measure > 0:
            pieces[int(i)].append(int(j))
    adj = {int(node): [] for node in g['nodes']}
    for i, f in enumerate(sf):
        for node in f:
            adj[int(node)].append(i)
    return dict(X=x, X0=engine.old, ids=engine.ids, sf=sf, tf=tf, nodes=np.asarray(query),
                pieces=pieces, adj=adj, source_body=sb, target_body=tb)


def measure_left(engine, pair, x, g, indexes, pressure, controls):
    import build_current_material_projection_20261030 as stars
    from audit_pair7_virtual_work_20261112 import local_virtual_work
    from increment_contact_replay import replay_contact
    from recorded_material_complex import values as material_values
    from recorded_weak_traction import RecordedWeakTraction

    query = g['nodes'][indexes]
    stars.init(star_work(engine, pair, x, g, query))
    keys = np.column_stack([np.full(len(query), pair[0]), engine.ids[query]])
    aug = engine.context.normal_history(keys)
    out = []
    for k, i in enumerate(indexes):
        material, xs, xt, sn, tn, _, _ = stars.local_problem(k)
        slip, mass, frames = material_values(material, xs[None], xt[None], return_frames=True)
        np.testing.assert_allclose(mass[0,0], g['mass'][i], rtol=1e-6, atol=1e-24)
        gap = g['numerator'][i]/g['mass'][i]
        old = engine.context.contact_prior(keys[k:k+1], frames['old'], frames['current'][0],
            np.array([pressure[k]>0]), allow_trial_support_history=True)['prior_elastic_local_mm']
        q = np.array([[pressure[k],0.,0.]])
        replay = replay_contact(q, np.array([gap]), slip[0], old, **controls,
                                normal_multiplier_history=aug[k:k+1])
        q[:,1:] = replay['law_MPa']
        op = RecordedWeakTraction(xs, material.faces, xt, material.targets, material.pairs,
                                    order=6, output_nodes=material.nodes)
        force, area = integrate_pressure(op, xs, xt, q)
        reference, _ = op.evaluate(xs, xt, mass[0,:,None]*q)
        rng = np.random.default_rng(int(keys[k,1]))
        vs, vt = rng.normal(size=xs.shape), rng.normal(size=xt.shape)
        _, _, _, w_t, _ = local_virtual_work(material, xs, xt,
            mass[0,:,None]*np.column_stack([np.zeros(1),q[:,1:]]), vs, vt, frames['current'][0])
        tangential, _ = integrate_pressure(op,xs,xt,np.column_stack([np.zeros(1),q[:,1:]]))
        nodal_work = np.sum(tangential[:len(xs)]*vs)+np.sum(tangential[len(xs):]*vt)
        out.append(dict(node=int(keys[k,1]), gap_mm=float(gap), area_mm2=float(area[0]),
            pressure_MPa=float(q[0,0]), current_force_N=float(np.linalg.norm(force)),
            actual_source_force_N=force[:len(xs)].sum(0).tolist(),
            actual_target_force_N=force[len(xs):].sum(0).tolist(),
            virtual_work_absolute_error=float(abs(nodal_work-w_t)),
            force_relative_error=float(np.linalg.norm(force-reference)/max(np.linalg.norm(reference),1e-300)),
            force_imbalance_N=float(np.linalg.norm(force.sum(0)))))
    return out


def main(out):
    start = time.monotonic()
    previous = ROOT/'update66_closed_pressure_sqp_20261112_01'
    record = json.loads((previous/'contract.json').read_text())
    candidate_file = AFTER/'candidate.npz'
    if digest(candidate_file) != record['candidate_sha256']:
        raise ValueError('Repaired-66 identity changed')
    ctx, *_ = inputs()
    seed = read_npz(candidate_file)
    engine = CurrentTrial(PROJECT, ROOT, ctx, seed)
    path = read_npz(previous/'direction.npz')
    np.testing.assert_array_equal(path['u'], np.concatenate([seed[f'body{b}_u'].ravel() for b in ctx.body_ids]))
    if np.max(abs(path['du']))>.0002:
        raise ValueError('Original radius exceeded')
    pair = next(p for p in engine.pairs if p[0]==7)
    out.mkdir(exist_ok=False)
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for n in sources:
            archive.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(sources=sources,candidate_sha256=digest(candidate_file),
        direction_sha256=digest(previous/'direction.npz'), original_radius_mm=.0002,
        target_angle_deg=.03,parent_id=ctx.parent_id,physical_accepted=False))
    cache = {}

    def read_geometry(alpha):
        if alpha not in cache:
            candidate = trial_candidate(engine,seed,path['du'],alpha)
            _, x = configuration_coordinates(engine.ids,engine.reference,engine.meshes,candidate,ctx)
            g = geometry(engine,pair,x)
            cache[alpha] = g
            np.savez_compressed(out/f'geometry_{len(cache):03d}.npz',alpha=alpha,**g)
            write_json_atomic(out/'status.json',dict(stage='locating_pair7_support_event', alpha=alpha,
                evaluations=len(cache), elapsed_s=time.monotonic()-start,accepted_steps=0))
        return cache[alpha]['mass']

    bracket = locate_support_event(read_geometry,0.,.25,probes=4,fraction_tolerance=1e-7)
    if bracket is None:
        raise ValueError('The previously observed support change did not reproduce')
    lo, hi, ix = bracket
    coords = {}
    for name, alpha in (('left',lo),('right',hi)):
        c = trial_candidate(engine,seed,path['du'],alpha)
        _, coords[name] = configuration_coordinates(engine.ids,engine.reference,engine.meshes,c,ctx)
        for p in engine.pairs:
            g = cache[alpha] if p[0]==7 else geometry(engine,p,coords[name])
            np.savez_compressed(out/f'{name}_pair{p[0]}.npz',alpha=alpha,**g)
    left, right = cache[lo], cache[hi]
    lost = ix[left['mass'][ix]>0]
    gained = ix[right['mass'][ix]>0]
    if not len(lost):
        raise ValueError('First event is not the archived disappearing support case')
    pressure_map = dict(zip(engine.keys[engine.keys[:,0]==7,1],
                            (path['p']+lo*path['dp'])[engine.keys[:,0]==7]))
    pressures = np.array([pressure_map[int(engine.ids[left['nodes'][i]])] for i in lost])
    controls = json.loads((AFTER/'current_controls.json').read_text())['7']
    options = dict(mu=.15,kn=controls['kn'],kt_floor=controls['kt_lower'],slto=controls['slto'])
    rows = measure_left(engine,pair,coords['left'],left,lost,pressures,options)
    for i, row in zip(lost, rows):
        assert right['mass'][i]==0.
        row.update(right_area_mm2=0.,right_weak_force_N=0.)
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',dict(left=lo,right=hi,detected_pair=7,
        lost=engine.ids[left['nodes'][lost]].tolist(),gained=engine.ids[right['nodes'][gained]].tolist(),
        geometry_evaluations=len(cache),endpoint_is_geometry_bracket=True,
        support_rows=rows, physical_accepted=False,history_committed=False,
        coupled_endpoint_solved=False,accepted_steps=0,elapsed_s=time.monotonic()-start))
    write_json_atomic(out/'status.json',dict(stage='geometry_endpoint_and_force_limit_complete',accepted_steps=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    out = parser.parse_args().output
    try:
        main(out)
    except Exception:
        if out.is_dir():
            write_json_atomic(out/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
