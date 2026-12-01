"""Bounded free-body Newton correction from the eighth retained UPDATE66 state."""
import argparse
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from architecture_candidate_input import load_architecture_candidate
from current_area_pressure import locate_support_event
from diagnose_update66_fixed_contact_20261113 import accumulated_body, AUDIT, RUN
from increment_configuration import configuration_coordinates
from replay_update66_area_endpoint_20261112 import metrics
from run_update66_body_newton_20261112 import (
    AFTER, OUTPUT, PAIRS, PROJECT, RADIUS, ConstrainedCorrection, CurrentTrial, PardisoFactor, ROOT,
    assemble_active_contact, body_dofs, digest, enforce_remote_pose, geometry, inputs, local_source_closure,
    measure_left, read_activity, read_chart, read_npz, remote_chart, remove_physical_reactions, trial_candidate,
    write_independent, write_json_atomic,
)
from update66_free_body import projected_step, rigid_rows, rigid_wrench, trial_rule
from update66_newton_rules import admissible_fraction, contact_branch_delta


def run(out, max_updates, max_trials, minutes, assembled=None):
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    ctx,*_ = inputs()
    basefile = RUN/'last_current_candidate.npz'
    seed,sha = load_architecture_candidate(basefile,ctx)
    old = json.loads((RUN/'solve_summary.json').read_text())
    chart = Path(old['last_current_trial'])
    if old['retained_newton_updates']!=8 or sha!=digest(AUDIT/'candidate.npz'):
        raise ValueError('Exact eighth Newton candidate and independent audit required')
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    remote,rids,local = remote_chart(engine)
    dofs,offsets,fixed,total = body_dofs(engine)
    pack = lambda value:np.concatenate([value[f'body{b}_u'].ravel() for b in offsets])
    original_refs = tuple(pack(read_npz(f)) for f in
        (AFTER/'candidate.npz',OUTPUT/'update66_operator/prepared/anchor/candidate.npz'))
    refs = (pack(seed),*original_refs)
    base_raw = read_npz(chart/'body_residuals.npz')
    checked = read_npz(AUDIT/'raw_physical_audit.npz')
    den = {b:max(np.linalg.norm(base_raw[f'body{b}_contact_force_N']),1e-20) for b in offsets}
    node_scale = np.concatenate([np.full(offsets[b].stop-offsets[b].start,den[b]) for b in offsets])
    free_scales = {}
    for b in (1,2):
        mesh = engine.meshes[b]
        if len(mesh['fixed_dofs']) or b==int(engine.boundary['remote_body']):
            raise ValueError('Expected two physically free bodies')
        f = base_raw[f'body{b}_contact_force_N'].reshape(-1,3)
        x = mesh['X']+seed[f'body{b}_u']
        length = np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1)))
        scale = np.sum(np.linalg.norm(f,axis=1))
        free_scales[b] = np.r_[np.full(3,scale),np.full(3,scale*length)]
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n in sources:
            z.write(PROJECT/n,n)
    frozen_inputs = [basefile,chart/'body_residuals.npz',chart/'internal_forces.npz',AUDIT/'contract.json',
        AUDIT/'raw_physical_audit.npz',RUN/'solve_summary.json']
    frozen_inputs += [chart/f'pair{p}_{part}.npz' for p in PAIRS for part in ('field','geometry')]
    frozen_inputs += [ROOT/f'body_{b}'/name for b in offsets for name in ('mesh.npz','Ks.npz')]
    hashes = {str(f):digest(f) for f in frozen_inputs}
    if assembled is not None:
        prior = json.loads((assembled/'contract.json').read_text())
        if prior['base_candidate_sha256']!=sha or prior['input_sha256']!=hashes:
            raise ValueError('Archived contact blocks are from a different frozen candidate')
        if prior['source_sha256']['update66_active_contact_tangent.py']!=sources['update66_active_contact_tangent.py']:
            raise ValueError('Archived contact derivative source changed')
    write_json_atomic(out/'contract.json',dict(source_sha256=sources,input_sha256=hashes,
        base_candidate_sha256=sha,original_radius_mm=RADIUS,target_angle_deg=ctx.target_angle_deg,
        parent_id=ctx.parent_id,max_updates=max_updates,max_real_trials=max_trials,
        solve_wall_seconds=minutes*60,network_updates=0,fem_response_labels=False,
        archived_contact_blocks=str(assembled) if assembled is not None else None,
        node_residual_scales_N=den,free_body_scales={b:v.tolist() for b,v in free_scales.items()}))

    def status(stage,**fields):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-start,
            accepted_steps=0,physical_accepted=False,**fields))

    def budget_left():
        return time.monotonic()-start<minutes*60

    def body_residual(raw):
        return np.concatenate([raw[f'body{b}_equation_N'] for b in offsets])

    def wrench(value,r):
        return np.stack([rigid_wrench(engine.meshes[b]['X']+value[f'body{b}_u'],r[offsets[b]])
                         for b in (1,2)])

    scale = np.stack(list(free_scales.values()))
    r = body_residual(base_raw)
    np.testing.assert_allclose(r,body_residual(checked),atol=1e-10,rtol=1e-8)
    for b in offsets:
        np.testing.assert_array_equal(read_npz(chart/'trial_input.npz')[f'body{b}_u'],seed[f'body{b}_u'])
    origin = wrench(seed,r)
    np.savez_compressed(out/'baseline_wrench.npz',wrench_N_and_Nmm=origin,scales=scale)
    bulk = []
    for b,mesh in engine.meshes.items():
        progress = lambda done,total: status('assembling_archived_eighth_bulk',body=b,done=done,total=total)
        K,F = accumulated_body(engine,b,seed[f'body{b}_u'],progress,archive=True)
        np.testing.assert_allclose(F.ravel(),read_npz(chart/'internal_forces.npz')[f'body{b}_internal_force_N'],
                                   atol=1e-9,rtol=1e-8)
        bulk.append(K+engine.springs[b])
    elastic = sparse.block_diag(bulk,format='csr')
    cache = {}
    updates = []
    count = 0
    reason = 'iteration_budget'
    result = None
    try:
        for iteration in range(max_updates):
            if not budget_left() or count>=max_trials:
                reason = 'solve_budget'
                break
            state = out/f'newton_{iteration:02}'
            state.mkdir()
            current,items = read_chart(engine,chart,seed)
            old_keys,old_active = read_activity(chart)
            support = {cid:v['keys'][:,1] for cid,_,v in items}
            changes = []
            for cid,work,field in items:
                signature = (field['keys'].tobytes(),field['active_law'].tobytes(),
                    np.asarray(read_npz(chart/f'pair{cid}_geometry.npz')['pieces'])[:,:2].tobytes(),
                    float(field['kn']),float(field['kt_floor']),float(field['slto']))
                if cid not in cache or cache[cid][0]!=signature:
                    if not budget_left():
                        break
                    old_block = assembled/'newton_00'/f'pair{cid}_contact_tangent.npz' if assembled and iteration==0 else None
                    if old_block is not None and old_block.is_file():
                        d = sparse.load_npz(old_block)
                        raw_block = json.loads(old_block.with_suffix('.json').read_text())
                        rows,checks = raw_block['rows'],raw_block['checks']
                        np.testing.assert_array_equal([v['node'] for v in rows],field['keys'][field['active_law'],1])
                        if d.shape!=(total,total) or not np.isfinite(d.data).all():
                            raise ValueError('Archived contact block shape or values invalid')
                    else:
                        d,rows,checks = assemble_active_contact([(cid,work,field)],dofs,total,engine.workers,status)
                    cache[cid] = signature,d,str(chart)
                    sparse.save_npz(state/f'pair{cid}_contact_tangent.npz',d)
                    write_json_atomic(state/f'pair{cid}_contact_tangent.json',dict(rows=rows,checks=checks))
                    changes.append(cid)
            else:
                if budget_left():
                    r = body_residual(read_npz(chart/'body_residuals.npz'))
                    raw = read_npz(chart/'body_residuals.npz')
                    internal = read_npz(chart/'internal_forces.npz')
                    x = engine.boundary['remote_points']+current['body3_u'][rids]
                    J = remote.jacobian(x)
                    pose = remote.residual(x)
                    before = internal['body3_internal_force_N']+engine.springs[3]@current['body3_u'].ravel()
                    before -= raw['body3_contact_force_N']
                    rho = -np.linalg.solve(J@J.T,J@before[local])
                    ind = local+offsets[3].start
                    C = sparse.coo_matrix((J.ravel(),(np.repeat(np.arange(len(J)),len(ind)),
                         np.tile(ind,len(J)))),shape=(len(J),total)).tocsr()
                    lift,small = remote.hessian(x,rho)
                    H = sparse.coo_matrix(((lift.T@small@lift).ravel(),
                        (np.repeat(ind,len(ind)),np.tile(ind,len(ind)))),shape=(total,total)).tocsr()
                    K = elastic+H-sum(cache[c][1] for c in PAIRS)
                    w = wrench(current,r)/scale
                    G = sparse.vstack([rigid_rows(engine.meshes[b]['X']+current[f'body{b}_u'],r[offsets[b]],
                         K[offsets[b],:],free_scales[b],body_columns=offsets[b]) for b in (1,2)],format='csr')
                    write_json_atomic(state/'tangent_policy.json',dict(updated_pairs=changes,
                        pair_origins={c:cache[c][2] for c in PAIRS},bulk_origin='independent exact eighth candidate',
                        lagged_structural_tangent=iteration>0))
                    selected = False
                    for damping in (0.,30.,150.):
                        if count>=max_trials or not budget_left():
                            break
                        try:
                            with threadpool_limits(limits=4):
                                status('solving_free_body_constrained_direction',iteration=iteration,damping=damping)
                                # All basis right-hand sides reuse one numerical factorization.
                                A = K if damping==0. else K+damping*sparse.eye(total,format='csr')
                                solver = ConstrainedCorrection(A,C,fixed,factor_factory=PardisoFactor)
                                try:
                                    basis = [solver.solve(r,pose)[0]]
                                    linear_errors = [solver.linear_residual]
                                    for row in G:
                                        load = np.asarray(row.toarray()).ravel()
                                        load /= np.linalg.norm(load)
                                        direction,_ = solver.solve(load)
                                        basis.append(direction)
                                        linear_errors.append(solver.linear_residual)
                                finally:
                                    solver.close()
                                B = np.column_stack(basis)
                                KB = np.column_stack([remove_physical_reactions(C,fixed,K@d) for d in B.T])
                                d = projected_step(B,KB/node_scale[:,None],r/node_scale,G@B,w.ravel())
                        except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError) as error:
                            write_json_atomic(state/f'linear_failure_{damping:g}.json',dict(error=str(error)))
                            continue
                        dr = remove_physical_reactions(C,fixed,K@d)
                        dw = (G@d).reshape(2,6)
                        np.testing.assert_allclose(dw,-w,atol=1e-8,rtol=1e-8)
                        cap = admissible_fraction(pack(current),d,refs,RADIUS)
                        np.savez_compressed(state/f'direction_{damping:g}.npz',du_mm=d,wrench_scaled=w,
                            wrench_derivative_scaled=dw,nodal_action_N=dr)
                        write_json_atomic(state/f'direction_{damping:g}.json',dict(
                            linear_errors=linear_errors,cap=cap,direction_linf_mm=float(np.max(abs(d))),
                            exact_linear_wrench_relative=float(np.linalg.norm(w+dw)/np.linalg.norm(w))))
                        merit0 = float(np.linalg.norm(r/node_scale)**2)

                        def at(alpha):
                            candidate = trial_candidate(engine,current,d,alpha)
                            enforce_remote_pose(engine,candidate,remote,rids)
                            if max(np.max(abs(pack(candidate)-ref)) for ref in refs)>RADIUS:
                                raise ValueError('Original radius exceeded after finite pose solve')
                            return candidate

                        for fraction in (.5,.25,.125):
                            if cap<=0 or count>=max_trials or not budget_left():
                                break
                            alpha = fraction*cap
                            pred = float(np.linalg.norm((r+alpha*dr)/node_scale)**2)
                            if pred>=merit0:
                                continue
                            count += 1
                            candidate = at(alpha)
                            loc = state/f'trial_{count:02}'
                            status('real_nonlinear_wrench_trial',iteration=iteration,trial=count,alpha=alpha)
                            value = engine.evaluate(candidate,np.zeros(len(old_keys)),loc,pressure_coordinates=True,
                                input_keys=old_keys,verified_support=support,normal_from_gap=True,fast_bulk_residual=True)
                            if value.get('requires_support_relinearization'):
                                alpha, refreshed, bracket = support_endpoint(engine,ctx,at,alpha,value['pair'],items,support)
                                write_json_atomic(loc/'zero_area_bracket.json',bracket)
                                candidate = at(alpha)
                                loc = state/f'event_{count:02}'
                                value = engine.evaluate(candidate,np.zeros(len(old_keys)),loc,pressure_coordinates=True,
                                    input_keys=old_keys,verified_support=refreshed,normal_from_gap=True,fast_bulk_residual=True)
                                if value.get('requires_support_relinearization'):
                                    raise ValueError('Zero-area bracket and current support disagree')
                            value = metrics(loc,value)
                            rr = body_residual(read_npz(loc/'body_residuals.npz'))
                            ww = wrench(candidate,rr)
                            actual = float(np.linalg.norm(rr/node_scale)**2)
                            good,rejected = trial_rule(merit0,actual,w,ww/scale)
                            if max(abs(np.asarray(value['remote_constraint_error'])))>1e-10:
                                good = False
                                rejected.append('original_remote_pose')
                            keys,active = read_activity(loc)
                            branch = contact_branch_delta(old_keys,old_active,keys,active)
                            record = dict(path=str(loc),alpha=alpha,elapsed_s=time.monotonic()-start,
                                wrench_before=(w*scale).tolist(),wrench_actual=ww.tolist(),
                                wrench_predicted=((w+alpha*dw)*scale).tolist(),
                                node_merit_before=merit0,node_merit_actual=actual,
                                node_merit_predicted=float(np.linalg.norm((r+alpha*dr)/node_scale)**2),
                                body_max=max(value['body_relative'].values()),body_relative=value['body_relative'],
                                pair11_normal=value['contacts'][11]['normal_rms_fixed_scale'],
                                pair7_friction=value['contacts'][7]['friction_rms_fixed_scale'],
                                negative_dissipation_points=sum(v['dissipation']['failed_points'] for v in value['contacts'].values()),
                                displacement_linf_mm=float(np.max(abs(pack(candidate)-refs[0]))),
                                retained=bool(good),reject_reasons=rejected,activity=branch,physical_accepted=False)
                            write_json_atomic(loc/'decision.json',record)
                            if good:
                                chart,result = loc,value
                                updates.append(record)
                                write_json_atomic(out/'retained_updates.json',dict(updates=updates))
                                selected = True
                                break
                        if selected:
                            break
                    if not selected:
                        reason = 'no_verified_wrench_and_node_descent'
                        break
                    if result['numerical_gates_pass']:
                        reason = 'current_numerical_gates_pass'
                        break
                    continue
            reason = 'solve_wall_budget'
            break
    finally:
        ctx.verify_parent_unchanged()
    if any(digest(Path(f))!=h for f,h in hashes.items()):
        raise ValueError('Frozen source candidate or input changed')
    ctx.verify_parent_unchanged()
    summary = dict(reason=reason,retained_updates=len(updates),actual_trials=count,
        last_current_chart=str(chart),physical_accepted=False,accepted_steps=0,
        independent_report=str(AUDIT/'gates.json') if not updates else None,
        independent_native_candidate_verified=False,elapsed_s=time.monotonic()-start)
    write_json_atomic(out/'solve_summary.json',summary)
    if updates:
        report = write_independent(engine,seed,chart,out,status)
        summary['independent_report'] = str(report/'gates.json')
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',summary)
    status('complete_same_load_free_body_diagnostic',retained=len(updates),actual_trials=count)


def support_endpoint(engine,ctx,at,alpha,pair_id,items,support):
    pair = next(v for v in engine.pairs if v[0]==pair_id)
    data = {}
    def search(a):
        _,x = configuration_coordinates(engine.ids,engine.reference,engine.meshes,at(a),ctx)
        data[a] = x,geometry(engine,pair,x)
        return data[a][1]['mass']
    event = locate_support_event(search,0.,alpha,probes=4,fraction_tolerance=1e-7)
    if event is None:
        raise ValueError('Actual support event failed to reproduce')
    lo,hi,indices = event
    lx,left = data[lo]
    rx,right = data[hi]
    lost = indices[left['mass'][indices]>0.]
    field = next(v for cid,_,v in items if cid==pair_id)
    law = dict(mu=.15,kn=float(field['kn']),kt_floor=float(field['kt_floor']),slto=float(field['slto']))
    keys = np.column_stack([np.full(len(lost),pair_id),engine.ids[left['nodes'][lost]]])
    p = np.maximum(ctx.normal_history(keys)-law['kn']*left['numerator'][lost]/left['mass'][lost],0.) if len(lost) else []
    evidence = measure_left(engine,pair,lx,left,lost,p,law) if len(lost) else []
    refreshed = {}
    for item in engine.pairs:
        gl,gr = geometry(engine,item,lx),geometry(engine,item,rx)
        np.testing.assert_array_equal(engine.ids[gl['nodes'][gl['mass']>0]],support[item[0]])
        refreshed[item[0]] = engine.ids[gr['nodes'][gr['mass']>0]]
    return hi,refreshed,dict(lo=lo,hi=hi,pair=pair_id,left=evidence,physical_accepted=False,
        zero_right=engine.ids[right['nodes'][lost]].tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--max-updates',type=int,default=2)
    parser.add_argument('--max-trials',type=int,default=6)
    parser.add_argument('--minutes',type=float,default=32.)
    parser.add_argument('--assembled',type=Path)
    args = parser.parse_args()
    if min(args.max_updates,args.max_trials,args.minutes)<=0 or not np.isfinite(args.minutes):
        parser.error('Positive finite diagnostic budgets required')
    try:
        run(args.out,args.max_updates,args.max_trials,args.minutes,args.assembled)
    except Exception:
        if args.out.exists():
            write_json_atomic(args.out/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
