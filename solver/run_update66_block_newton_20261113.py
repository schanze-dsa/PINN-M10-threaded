"""Same-load block Newton continuation from the first split support endpoint."""
import argparse
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from diagnose_update66_fixed_contact_20261113 import accumulated_body
from increment_configuration import configuration_coordinates
from replay_update66_area_endpoint_20261112 import metrics_from_complete_trial
from run_update66_free_body_20261113 import (
    AFTER, OUTPUT, PAIRS, PROJECT, RADIUS, ROOT, RUN, ConstrainedCorrection, CurrentTrial,
    PardisoFactor, assemble_active_contact, body_dofs, digest, enforce_remote_pose, inputs,
    local_source_closure, metrics, read_activity, read_chart, read_npz, remote_chart,
    remove_physical_reactions, rigid_rows, rigid_wrench, support_endpoint, trial_rule,
    write_independent, write_json_atomic,
)
from run_update66_zero_area_20261112 import geometry
from update66_block_newton import bounded_step, require_trust_step, split_spin, trust_offsets
from update66_newton_rules import contact_branch_delta


ENDPOINT = ROOT/'update66_split_step_diagnostic_20261113_01'
SAVED = ROOT/'update66_free_body_wrench_20261113_02'


def pair_signature(chart, pair, field):
    geom = read_npz(chart/f'pair{pair}_geometry.npz')
    return (field['keys'].tobytes(),field['active_law'].tobytes(),
            tuple(float(field[n]) for n in ('kn','kt_floor','slto')),
            np.ascontiguousarray(geom['pieces'][:,:2]).tobytes())


def mpc_blocks(engine, remote, ids, local, offsets, total, current, raw, internal):
    x = engine.boundary['remote_points']+current['body3_u'][ids]
    J = remote.jacobian(x)
    before = internal['body3_internal_force_N']+engine.springs[3]@current['body3_u'].ravel()
    before -= raw['body3_contact_force_N']
    rho = -np.linalg.solve(J@J.T,J@before[local])
    np.testing.assert_allclose(before[local]+J.T@rho,raw['body3_equation_N'][local],atol=1e-10,rtol=1e-8)
    cols = local+offsets[3].start
    C = sparse.coo_matrix((J.ravel(),(np.repeat(np.arange(len(J)),len(cols)),
        np.tile(cols,len(J)))),shape=(len(J),total)).tocsr()
    lift,small = remote.hessian(x,rho)
    H = sparse.coo_matrix(((lift.T@small@lift).ravel(),(np.repeat(cols,len(cols)),
        np.tile(cols,len(cols)))),shape=(total,total)).tocsr()
    return C,H


def basis_for(K,C,fixed,r,G,spin,damping):
    A = K+damping*sparse.eye(K.shape[0],format='csr') if damping else K
    with threadpool_limits(limits=4):
        solver = ConstrainedCorrection(A,C,fixed,factor_factory=PardisoFactor)
        try:
            columns = [solver.solve(r)[0]]
            errors = [solver.linear_residual]
            for row in G:
                v = row.toarray().ravel()
                columns.append(solver.solve(v/np.linalg.norm(v))[0])
                errors.append(solver.linear_residual)
        finally:
            solver.close()
    perpendicular = np.column_stack([split_spin(spin,d)[1] for d in columns])
    Q,s,_ = np.linalg.svd(perpendicular,full_matrices=False)
    Q = Q[:,s>s[0]*1e-10]
    Q *= RADIUS/np.max(abs(Q),axis=0)
    return Q,errors


def replay_retained_steps(previous, chart, offsets, meshes, positions, reference_offsets):
    """Recover the original nonspin box in the exact finite-rotation convention."""
    summary = json.loads((previous/'solve_summary.json').read_text())
    witnesses = json.loads((previous/'trust_box_verification.json').read_text())
    records = [v for v in json.loads((previous/'trials.json').read_text())['records'] if v['retained']]
    if not records or len(records)!=summary['retained'] or len(witnesses)!=len(records):
        raise ValueError('Incomplete prior retained step history')
    hashes = [previous/n for n in ('solve_summary.json','trials.json','trust_box_verification.json')]
    for record,witness in zip(records,witnesses):
        next_chart = Path(record['folder']).resolve()
        if previous not in next_chart.parents or record['trial']!=witness['trial']:
            raise ValueError('Inconsistent prior chart path or trust witness')
        hashes.append(next_chart/'trial_input.npz')
        next_positions = read_npz(hashes[-1])
        increment = np.concatenate([(next_positions[f'body{b}_u']-positions[f'body{b}_u']).ravel()
                                    for b in offsets])
        rot = Rotation.from_rotvec([0.,0.,record['angle_rad']])
        for b in (1,2):
            x = meshes[b]['X'] + positions[f'body{b}_u']
            x = x-x.mean(axis=0)
            increment[offsets[b]] -= (rot.apply(x)-x).ravel()
        reference_offsets = reference_offsets+increment
        np.testing.assert_allclose(np.max(abs(reference_offsets),axis=1),
            witness['accumulated_nonspin_box_linf_mm'],atol=2e-14,rtol=1e-9)
        chart,positions = next_chart,next_positions
    if chart.resolve()!=Path(summary['last_chart']).resolve() or summary['physical_accepted']:
        raise ValueError('Prior result is not the last retained unaccepted chart')
    return chart,reference_offsets,records[-1]['next_angle_limit_rad'],hashes


def resume_chain(resume):
    """Read predecessor batches without restarting their accumulated constraints."""
    chain = []
    root = resume.parent
    while resume is not None:
        if resume in chain or resume.parent!=root:
            raise ValueError('Invalid or cyclic block Newton resume chain')
        chain.append(resume)
        parent = json.loads((resume/'contract.json').read_text()).get('resume')
        resume = Path(parent).resolve() if parent else None
    return chain[::-1]


def check_same_state(engine, chart, candidate, archive, out, replay_path=None):
    keys,_ = read_activity(chart)
    support = {c:keys[keys[:,0]==c,1] for c in PAIRS}
    target = out/'same_state' if replay_path is None else replay_path
    result = (engine.evaluate(candidate,np.zeros(len(keys)),target,pressure_coordinates=True,
        input_keys=keys,verified_support=support,normal_from_gap=True,bulk_archive=archive)
        if replay_path is None else metrics_from_complete_trial(target,engine))
    if result.get('requires_support_relinearization'):
        raise ValueError('Zero step changed contact support')
    checks = {}
    base = read_npz(chart/'body_residuals.npz')
    independent = read_npz(archive/'raw_physical_audit.npz')
    for key,value in read_npz(target/'body_residuals.npz').items():
        for name,reference in (('archived_trial',base[key]),('independent',independent[key])):
            np.testing.assert_allclose(value,reference,atol=2e-11,rtol=1e-8)
            checks[f'{key}_{name}_max_abs'] = float(np.max(abs(value-reference)))
    for c in PAIRS:
        for suffix,fields in (('geometry',('keys','all_source_nodes','area','numerator','pieces')),
                ('field',('keys','q','multipliers_N','active_law','old','augmentation','gap','slip',
                          'candidate_elastic_local_mm','plastic_increment_mm'))):
            name = f'pair{c}_{suffix}.npz'
            a,b = (read_npz(folder/name) for folder in (chart,target))
            for key in fields:
                if key in ('keys','all_source_nodes','active_law','old','augmentation'):
                    np.testing.assert_array_equal(a[key],b[key])
                else:
                    np.testing.assert_allclose(a[key],b[key],rtol=1e-8,atol=2e-11)
                checks[f'pair{c}_{key}_max_abs'] = float(np.max(abs(
                    a[key].astype(float)-b[key].astype(float)),initial=0.))
        archived = read_npz(archive/f'pair{c}/contact_raw.npz')
        np.testing.assert_array_equal(archived['node_ids'],b['keys'][:,1])
        np.testing.assert_allclose(archived['coefficient_MPa'],b['q'],atol=2e-11,rtol=1e-8)
    same = read_npz(target/'trial_input.npz')
    for b in engine.meshes:
        np.testing.assert_array_equal(same[f'body{b}_u'],candidate[f'body{b}_u'])
    engine.context.verify_parent_unchanged()
    write_json_atomic(out/'same_state_verification.json',dict(max_abs_differences=checks,
        body_relative=result['body_relative'],parent_id=engine.context.parent_id,
        absolute_displacements_equal=True,activity_equal=True,history_input_equal=True))


def axial_trial_margin(axial, records):
    alphas = np.array([record['alpha'] for record in records], dtype=float)
    differences = np.array([record['wrenches_actual'][1][2]-record['wrenches_predicted'][1][2]
                            for record in records], dtype=float)
    if (not len(records) or not np.isfinite(axial) or not np.isfinite(alphas).all()
            or np.any(alphas<=0.) or not np.isfinite(differences).all()):
        raise ValueError('Axial margin requires finite, nonzero-step nonlinear trial evidence')
    errors = abs(differences)/alphas
    return errors.tolist(), max(8*max(errors), 1e-4*abs(axial))


def run(out,max_updates,max_trials,minutes,audit,resume=None,focus_pair5=False,refresh_pairs=(),
        local_trust=False,axial_repair=None,axial_continuation=False):
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    ctx,*_ = inputs()
    baseline = RUN/'last_current_candidate.npz'
    seed = read_npz(baseline)
    endpoint = json.loads((ENDPOINT/'summary.json').read_text())
    frozen = json.loads((ENDPOINT/'contract.json').read_text())
    if digest(baseline)!=frozen['base_candidate_sha256'] or ctx.parent_id!=frozen['parent_id']:
        raise ValueError('Saved eighth candidate or endpoint parent changed')
    chart = Path(endpoint['folder'])
    if chart.resolve()!=(ENDPOINT/'event').resolve() or endpoint['physical_accepted']:
        raise ValueError('Expected the unaccepted first zero-area endpoint')
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    remote,ids,local = remote_chart(engine)
    dofs,offsets,fixed,total = body_dofs(engine)
    pack = lambda c: np.concatenate([c[f'body{b}_u'].ravel() for b in offsets])
    current,_ = read_chart(engine,chart,seed)
    old = Path(json.loads((RUN/'solve_summary.json').read_text())['last_current_trial'])
    raw = read_npz(chart/'body_residuals.npz')
    den = {b:np.linalg.norm(raw[f'body{b}_contact_force_N']) for b in offsets}
    node_scale = np.concatenate([np.full(offsets[b].stop-offsets[b].start,den[b]) for b in offsets])
    scale = read_npz(SAVED/'baseline_wrench.npz')['scales']
    base_refs = [pack(current),pack(seed),pack(read_npz(AFTER/'candidate.npz')),
        pack(read_npz(OUTPUT/'update66_operator/prepared/anchor/candidate.npz'))]
    origin_spin = np.zeros(total)
    for b in (1,2):
        x = engine.meshes[b]['X']+current[f'body{b}_u']
        origin_spin[offsets[b]] = np.cross([0.,0.,1.],x-x.mean(axis=0)).ravel()
    offsets_from_refs = np.stack([split_spin(origin_spin,base_refs[0]-ref)[1] for ref in base_refs])
    # Radius established by the accepted descent of the previous 2x probe.
    theta_ref = 1.21e-5
    theta_limit = theta_ref
    theta_min,theta_max = theta_ref/16,4*theta_ref
    cached = {}
    inputs_to_hash = [baseline,ENDPOINT/'summary.json',ENDPOINT/'contract.json',
        AFTER/'candidate.npz',OUTPUT/'update66_operator/prepared/anchor/candidate.npz']
    inputs_to_hash += [chart/n for n in ('trial_input.npz','internal_forces.npz','body_residuals.npz')]
    prior_contact = {}
    bulk_archive = None
    bulk_origin = old
    newest_tangents = {}
    if resume is not None:
        chain = resume_chain(resume)
        for batch in chain:
            contract = json.loads((batch/'contract.json').read_text())
            if (contract['parent']!=ctx.parent_id or contract['target_angle_deg']!=ctx.target_angle_deg
                or contract['nonspin_radius_mm']!=RADIUS or Path(contract['endpoint']).resolve()!=chart.resolve()):
                raise ValueError('Resume chain changed the original load, parent, or trust box')
            if 'starting_nonspin_box_linf_mm' in contract:
                np.testing.assert_allclose(np.max(abs(offsets_from_refs),axis=1),
                    contract['starting_nonspin_box_linf_mm'],rtol=1e-9,atol=2e-14)
            elif batch!=chain[0]:
                raise ValueError('Missing starting displacement witness for a continuation batch')
            chart,offsets_from_refs,theta_limit,extra = replay_retained_steps(
                batch,chart,offsets,engine.meshes,current,offsets_from_refs)
            current = read_npz(chart/'trial_input.npz')
            inputs_to_hash += extra+[batch/'contract.json']
        candidate_file = resume/'last_current_candidate.npz'
        bulk_archive = resume/'independent_full_node_audit'
        proof = json.loads((bulk_archive/'contract.json').read_text())
        if (proof['candidate_sha256']!=digest(candidate_file)
            or proof['candidate_sha256']!=digest(bulk_archive/'candidate.npz')
            or json.loads((resume/'contract.json').read_text())['parent']!=ctx.parent_id):
            raise ValueError('Frozen, independently replayed candidate and original parent required')
        archived_candidate = read_npz(candidate_file)
        chart_input = read_npz(chart/'trial_input.npz')
        for b in offsets:
            np.testing.assert_array_equal(archived_candidate[f'body{b}_u'],chart_input[f'body{b}_u'])
        np.testing.assert_array_equal(archived_candidate['parameters'],seed['parameters'])
        inputs_to_hash += [candidate_file,bulk_archive/'contract.json']
        inputs_to_hash += [chart/n for n in ('trial_input.npz','internal_forces.npz','body_residuals.npz')]
        inputs_to_hash += [bulk_archive/f'body_{b}/chunk_hashes.json' for b in offsets]
        newest_tangents = json.loads((sorted(resume.glob('newton_*'))[-1]/'tangent.json').read_text())['contact_origins']
        for prior in (folder for batch in reversed(chain)
                      for folder in sorted(batch.glob('newton_*'),reverse=True)):
            if not (prior/'tangent.json').is_file():
                continue
            origins = json.loads((prior/'tangent.json').read_text())['contact_origins']
            for cid in PAIRS:
                tag = f'pair{cid}_contact_tangent'
                if (prior/(tag+'.npz')).is_file():
                    prior_contact.setdefault(cid,(prior,tag,Path(origins[str(cid)])))
            inputs_to_hash.append(prior/'tangent.json')
        bulk_origin = chart
    current,items = read_chart(engine,chart,seed)
    initial = current
    current_result = metrics_from_complete_trial(chart,engine) if resume else endpoint
    axial_trial_paths = []
    if axial_repair:
        prior = json.loads((axial_repair/'contract.json').read_text())
        summary = json.loads((axial_repair/'summary.json').read_text())
        tangent_folder = axial_repair/'newton_00'
        tangent_info = json.loads((tangent_folder/'tangent.json').read_text())
        if (prior['numerical_center_candidate_sha256']!=digest(candidate_file)
            or prior['parent']!=ctx.parent_id or prior['target_angle_deg']!=ctx.target_angle_deg
            or prior['nonspin_radius_mm']!=RADIUS or summary['retained'] or float(summary['best_body_max'])!=max(current_result['body_relative'].values())
            or Path(tangent_info['lagged_bulk_origin']).resolve()!=chart.resolve()
            or any(Path(tangent_info['contact_origins'][str(c)]).resolve()!=chart.resolve() for c in PAIRS)
            or any(digest(Path(f))!=h for f,h in prior['frozen_inputs'].items())):
            raise ValueError('Axial repair requires the verified rejected direction and same-state tangents')
        for name in ('update66_active_contact_tangent.py','update66_pressure_relinearization.py',
                     'actual_pressure_contact_derivative.py','current_pressure_complex.py',
                     'finite_enhanced_batch.py','increment_remote_configuration.py'):
            if digest(PROJECT/name)!=prior['source_sha256'][name]:
                raise ValueError(f'Same-state tangent kernel changed: {name}')
        for c in PAIRS:
            prior_contact[c] = (tangent_folder,f'pair{c}_contact_tangent',chart)
        inputs_to_hash += [axial_repair/n for n in ('contract.json','summary.json','trials.json',
            'same_state_verification.json','newton_00/tangent.json','newton_00/direction.npz')]
        inputs_to_hash += list((axial_repair/'same_state').glob('*.npz'))
        axial_trial_paths.append(axial_repair/'trials.json')
    elif axial_continuation:
        parent_run = json.loads((resume/'contract.json').read_text())
        prior_paths = [Path(f) for f in parent_run.get('axial_trial_sources', [])]
        if not prior_paths and parent_run.get('axial_repair'):
            prior_paths = [Path(parent_run['axial_repair'])/'trials.json']
        if not prior_paths or any(parent_run['frozen_inputs'].get(str(path))!=digest(path) for path in prior_paths):
            raise ValueError('Axial continuation requires unchanged earlier axial trial evidence')
        axial_trial_paths = [*prior_paths, resume/'trials.json']
        inputs_to_hash += axial_trial_paths
    for b in offsets:
        inputs_to_hash += [ROOT/f'body_{b}'/n for n in ('mesh.npz','Ks.npz')]
    if focus_pair5:
        inputs_to_hash += [PROJECT/f'model_inputs/element_block_{b:02d}.npy' for b in (4,5)]
    for cid,_,field in items:
        loc = Path(endpoint['folder']) if cid==7 else SAVED/'newton_00'
        tag = f'pair{cid}_refreshed_contact_tangent' if cid==7 else f'pair{cid}_contact_tangent'
        origin = loc if cid==7 else old
        loc,tag,origin = prior_contact.get(cid,(loc,tag,origin))
        path = loc/(tag+'.npz')
        meta = json.loads((loc/(tag+'.json')).read_text())
        old_field = read_npz(origin/f'pair{cid}_field.npz')
        np.testing.assert_array_equal([v['node'] for v in meta['rows']],old_field['keys'][old_field['active_law'],1])
        D = sparse.load_npz(path)
        if D.shape!=(total,total) or not np.isfinite(D.data).all():
            raise ValueError('Invalid saved contact block')
        # Other contact blocks are a modified Newton approximation. Refresh
        # if the supported or active node inventory or the law controls change.
        current_signature = pair_signature(chart,cid,field)
        old_signature = pair_signature(origin,cid,old_field)
        archived_lag = newest_tangents.get(str(cid)) == str(origin)
        can_lag = not local_trust and (not resume or archived_lag)
        signature = current_signature if can_lag and current_signature[:3]==old_signature[:3] else old_signature
        cached[cid] = signature,D,str(origin)
        inputs_to_hash += [path,loc/(tag+'.json'),origin/f'pair{cid}_field.npz',
                           origin/f'pair{cid}_geometry.npz',chart/f'pair{cid}_field.npz',
                           chart/f'pair{cid}_geometry.npz']
    hashes = {str(f):digest(f) for f in inputs_to_hash}
    if local_trust:
        for f in [PROJECT/'model_inputs/nodes.npz',PROJECT/'model_inputs/boundary_inputs.npz',
                  ROOT/'joint_increment_state_store_20261102_v2/HEAD.json',
                  *(Path(n) for n in ctx.provenance['input_paths'])]:
            hashes[str(f)] = digest(f)
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n in sources:
            z.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(parent=ctx.parent_id,target_angle_deg=ctx.target_angle_deg,
        endpoint=str(chart),frozen_inputs=hashes,source_sha256=sources,max_updates=max_updates,
        max_trials=max_trials,minutes=minutes,nonspin_radius_mm=RADIUS,initial_angle_radius_rad=theta_ref,
        maximum_angle_radius_rad=theta_max,starting_angle_radius_rad=theta_limit,
        starting_nonspin_box_linf_mm=np.max(abs(offsets_from_refs),axis=1).tolist(),
        resume=str(resume) if resume else None,focus_pair5=focus_pair5,
        trust_center='current_linearization' if local_trust else 'fixed_historical_boxes',
        current_linearization_chart=str(chart), numerical_center_candidate_sha256=digest(candidate_file) if local_trust else None,
        initial_forced_contact_refresh=list(refresh_pairs),
        axial_repair=str(axial_repair) if axial_repair else None,
        axial_trial_sources=[str(f) for f in axial_trial_paths],
        reused_contact_origins={c:cached[c][2] for c in PAIRS},physical_accepted=False,network_updates=0))

    def status(stage,**kwargs):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-start,
            physical_accepted=False,accepted_steps=0,**kwargs))

    def residual(path):
        raw = read_npz(path/'body_residuals.npz')
        return np.concatenate([raw[f'body{b}_equation_N'] for b in offsets])

    def wrench(candidate,r):
        return np.stack([rigid_wrench(engine.meshes[b]['X']+candidate[f'body{b}_u'],r[offsets[b]])
            for b in (1,2)])

    if local_trust:
        status('verifying_zero_displacement_state')
        check_same_state(engine,chart,current,bulk_archive,out,axial_repair/'same_state' if axial_repair else None)

    pair5_z = {}
    pair5_nodes = {}
    if focus_pair5:
        for b,block in ((1,5),(2,4)):
            inventory = PROJECT/f'model_inputs/element_block_{block:02d}.npy'
            faces = np.load(inventory)[:,5:9]
            node_ids = engine.meshes[b]['node_ids']
            ids_on_pair = np.flatnonzero(np.isin(node_ids,faces))
            pair5_z[b] = offsets[b].start+3*ids_on_pair+2
            pair5_nodes[b] = node_ids[ids_on_pair]

    bulk = []
    for b in offsets:
        progress = lambda done,total: status('assembling_saved_bulk',body=b,done=done,total=total)
        if bulk_archive is None:
            K,_ = accumulated_body(engine,b,seed[f'body{b}_u'],progress,archive=True)
        else:
            K,internal = accumulated_body(engine,b,current[f'body{b}_u'],progress,
                                         archive=True,archive_root=bulk_archive)
            exact = read_npz(bulk_archive/f'body_{b}/internal_force.npz')['internal_force_N']
            np.testing.assert_allclose(internal,exact,atol=2e-10,rtol=1e-8)
        bulk.append(K+engine.springs[b])
    elastic = sparse.block_diag(bulk,format='csr')
    records,retained = [],[]
    reason = 'retained_update_budget'
    event_requires_refresh = set(refresh_pairs)
    trust_records = []
    for iteration in range(max_updates):
        if len(records)>=max_trials or time.monotonic()-start>minutes*60:
            reason = 'trial_or_time_budget'
            break
        sub = out/f'newton_{iteration:02}'
        sub.mkdir()
        current,items = read_chart(engine,chart,seed)
        raw = read_npz(chart/'body_residuals.npz')
        keys,active = read_activity(chart)
        support = {cid:v['keys'][:,1] for cid,_,v in items}
        refreshed = []
        for cid,work,field in items:
            signature = pair_signature(chart,cid,field)
            if (signature!=cached[cid][0] or cid in event_requires_refresh
                or (local_trust and Path(cached[cid][2]).resolve()!=chart.resolve())):
                D,rows,checks = assemble_active_contact([(cid,work,field)],dofs,total,engine.workers,status)
                cached[cid] = signature,D,str(chart)
                sparse.save_npz(sub/f'pair{cid}_contact_tangent.npz',D)
                write_json_atomic(sub/f'pair{cid}_contact_tangent.json',dict(rows=rows,checks=checks))
                refreshed.append(cid)
        event_requires_refresh.clear()
        write_json_atomic(sub/'tangent.json',dict(contact_origins={c:cached[c][2] for c in PAIRS},
            lagged_bulk_origin=str(bulk_origin),rebuilt_pairs=refreshed))
        r = residual(chart)
        w = wrench(current,r)/scale
        merit0 = float(np.linalg.norm(r/node_scale)**2)
        C,H = mpc_blocks(engine,remote,ids,local,offsets,total,current,raw,read_npz(chart/'internal_forces.npz'))
        K = elastic+H-sum(cached[c][1] for c in PAIRS)
        centroids = {}
        spin = np.zeros(total)
        for b in (1,2):
            x = engine.meshes[b]['X']+current[f'body{b}_u']
            centroids[b] = x-x.mean(axis=0)
            spin[offsets[b]] = np.cross([0.,0.,1.],centroids[b]).ravel()
        G = sparse.vstack([rigid_rows(engine.meshes[b]['X']+current[f'body{b}_u'],r[offsets[b]],
            K[offsets[b],:],scale[i],body_columns=offsets[b]) for i,b in enumerate((1,2))],format='csr')
        status('coupled_block_direction',iteration=iteration)
        for damping in (0.,30.):
            try:
                Q,errors = basis_for(K,C,fixed,r,G,spin,damping)
                B = np.column_stack([theta_ref*spin,Q])
                J = np.column_stack([remove_physical_reactions(C,fixed,K@d) for d in B.T])
                W = G@B
                break
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
                write_json_atomic(sub/f'factor_failure_{damping:g}.json',dict(error=str(error)))
        else:
            reason = 'linear_factor_failed'
            break
        n = Q.shape[1]
        rows = [(w[b,sl],W[6*b+sl.start:6*b+sl.stop]) for b in (0,1)
            for sl in (slice(0,3),slice(3,6),slice(2,3))]
        flat = w.ravel()
        model_r = np.r_[r/node_scale,flat,flat[[2,8]]]
        model_J = np.vstack((J/node_scale[:,None],W,W[[2,8]]))
        write_json_atomic(sub/'sensitivity.json',dict(linear_residuals=errors,
            basis_rank=n,common_angle_radian_scale=theta_ref,normalized_wrench_actions=W.tolist(),
            axial_common_N_per_rad=(W[[2,8],0]*scale[:,2]/theta_ref).tolist(),
            axial_nonspin_N_per_basis_coordinate=(W[[2,8],1:]*scale[:,2,None]).tolist()))
        selected = False
        rest0 = offsets_from_refs
        box = trust_offsets(rest0,local=local_trust)
        trial_fraction = 1. if local_trust else .8
        q_local = None
        while len(records)<max_trials and time.monotonic()-start<minutes*60:
            try:
                q = q_local if q_local is not None else bounded_step(
                    Q,box,RADIUS,theta_limit/theta_ref,model_r,model_J,rows)
                if axial_trial_paths and q_local is None:
                    recomputed = B@q
                    old_trials = [record for path in axial_trial_paths
                                  for record in json.loads(path.read_text())['records']
                                  if 'wrenches_actual' in record]
                    axial = w[1,2]*scale[1,2]
                    action = W[8]*scale[1,2]
                    errors_per_full_step,margin = axial_trial_margin(axial,old_trials)
                    sign = -np.sign(axial)
                    axial_dofs = np.arange(offsets[2].start+2,offsets[2].stop,3)
                    pair_actions = {c:np.asarray(cached[c][1][axial_dofs].sum(axis=0)).ravel()@B for c in (5,9)}
                    structural = np.asarray((elastic+H)[axial_dofs].sum(axis=0)).ravel()@B
                    np.testing.assert_allclose(action,structural-pair_actions[5]-pair_actions[9],rtol=1e-8,atol=1e-10)
                    original,saved = q,recomputed
                    if axial_repair:
                        saved = read_npz(axial_repair/'newton_00/direction.npz')['predicted_full_direction_mm']
                        column_scale = np.linalg.norm(B,axis=0)
                        original = np.linalg.lstsq(B/column_scale,saved,rcond=None)[0]/column_scale
                        np.testing.assert_allclose(B@original,saved,rtol=2e-6,atol=2e-10)
                    metric = B.T@B
                    metric /= np.max(np.diag(metric))
                    groups = rows+[(r[s],J[s]) for s in offsets.values()]
                    groups += [(r[index],J[index]) for index in pair5_z.values()]
                    axial_report = dict(required_full_descent_N=margin,current_axial_N=float(axial),
                        observed_errors_per_unit_alpha_N=errors_per_full_step,
                        original_direction_origin='archived_same_center' if axial_repair else 'current_linearization',
                        original_span_reconstruction_linf_mm=float(np.max(abs(B@original-saved))),
                        recomputed_unconstrained_direction_difference_linf_mm=float(np.max(abs(recomputed-saved))),
                        axial_actions_N_per_coordinate=action.tolist(),
                        pair5_axial_actions_N_per_coordinate=pair_actions[5].tolist(),
                        pair9_axial_actions_N_per_coordinate=pair_actions[9].tolist(),
                        structural_and_spring_axial_actions_N_per_coordinate=structural.tolist())
                    write_json_atomic(sub/'axial_feasibility.json',axial_report)
                    q = bounded_step(Q,box,RADIUS,theta_limit/theta_ref,model_r,model_J,groups,
                        closest=original,required_descent=(sign*action,margin),metric=metric)
                    delta = B@(q-original)
                    np.savez_compressed(sub/'axial_directions.npz',basis_mm=B,original_q=original,corrected_q=q,
                        original_mm=B@original,corrected_mm=B@q,axial_actions_N=action)
                    for label,v in (('original',original),('corrected',q)):
                        pred = r+J@v
                        axial_report[label] = dict(predicted_axial_decrease_N=float(abs(axial)-abs(axial+action@v)),
                            predicted_pair5_and_9_axial_load_delta_N={c:float(row@v) for c,row in pair_actions.items()},
                            predicted_max_body_relative=max(float(np.linalg.norm(pred[s]))/
                                np.linalg.norm(raw[f'body{b}_contact_force_N']) for b,s in offsets.items()),
                            node_merit=float(np.linalg.norm(pred/node_scale)**2))
                    axial_report['correction_linf_mm'] = float(np.max(abs(delta)))
                    axial_report['correction_relative_l2'] = float(np.linalg.norm(delta)/np.linalg.norm(B@original))
                    write_json_atomic(sub/'axial_feasibility.json',axial_report)
            except ValueError as error:
                reason = 'bounded_subproblem_failed'
                write_json_atomic(sub/'bounded_failure.json',dict(error=str(error)))
                break
            d_rest = Q@q[1:]
            angle = float(q[0]*theta_ref)
            if local_trust:
                q_local = q
            number = len(records)+1

            def make_trial(alpha):
                a = alpha*d_rest
                c = {**current,**{f'body{b}_u':current[f'body{b}_u']+a[s].reshape(-1,3)
                    for b,s in offsets.items()}}
                rot = Rotation.from_rotvec([0.,0.,alpha*angle])
                for b,y in centroids.items():
                    c[f'body{b}_u'] += rot.apply(y)-y
                enforce_remote_pose(engine,c,remote,ids)
                nonspin = pack(c)-pack(current)
                for b,y in centroids.items():
                    nonspin[offsets[b]] -= (rot.apply(y)-y).ravel()
                return c,nonspin

            def at(alpha):
                c,nonspin = make_trial(alpha)
                require_trust_step(box,nonspin,RADIUS)
                return c

            if local_trust and number==1:
                _,nonspin_full = make_trial(1.)
                if np.max(abs(nonspin_full))>RADIUS*(1+1e-8):
                    lo,hi = 0.,1.
                    for _ in range(35):
                        middle = (lo+hi)/2
                        if np.max(abs(make_trial(middle)[1]))<=RADIUS:
                            lo = middle
                        else:
                            hi = middle
                    trial_fraction = lo
                full,full_nonspin = make_trial(trial_fraction)
                _,x_trial = configuration_coordinates(engine.ids,engine.reference,engine.meshes,full,ctx)
                projection = {}
                for pair in (p for p in engine.pairs if p[0] in (7,9)):
                    cid = pair[0]
                    geom = geometry(engine,pair,x_trial)
                    field = next(v for c,_,v in items if c==cid)
                    mask = geom['mass']>0
                    labels = engine.ids[geom['nodes'][mask]]
                    normal = ctx.normal_history(np.column_stack([np.full(len(labels),cid),labels]))
                    active_geom = normal-float(field['kn'])*geom['numerator'][mask]/geom['mass'][mask]>0.
                    old_active = set(field['keys'][field['active_law'],1])
                    new_active = set(labels[active_geom])
                    projection[cid] = dict(new_closed=sorted(map(int,new_active-old_active)),
                        new_open=sorted(map(int,old_active-new_active)),
                        support_gained=sorted(map(int,set(labels)-set(support[cid]))),
                        support_lost=sorted(map(int,set(support[cid])-set(labels))))
                compare = {}
                for mode,limits in (('local',box),('historical',rest0)):
                    try:
                        v = q if mode=='local' else bounded_step(Q,limits,RADIUS,theta_limit/theta_ref,model_r,model_J,rows)
                        rd = Q@v[1:]
                        pred = r+J@v
                        compare[mode] = dict(nonspin_max_mm=float(np.max(abs(rd))),
                            normalized_node_merit=float(np.linalg.norm(pred/node_scale)**2),
                            body_predicted_relative={b:float(np.linalg.norm(pred[s])/np.linalg.norm(
                                raw[f'body{b}_contact_force_N'])) for b,s in offsets.items()},
                            wrenches_after=(((flat+W@v).reshape(2,6))*scale).tolist(),
                            pair5_Z_predicted_N={b:float(np.linalg.norm(pred[index])) for b,index in pair5_z.items()})
                    except ValueError as exc:
                        compare[mode] = dict(error=str(exc))
                peak = int(np.argmax(abs(full_nonspin)))
                body = next(b for b,s in offsets.items() if s.start<=peak<s.stop)
                i = peak-offsets[body].start
                np.savez_compressed(sub/'direction.npz',q=q,angle_rad=angle,
                    predicted_full_direction_mm=B@q,nonspin_direction_mm=d_rest,
                    feasible_pose_change_mm=pack(full)-pack(current),feasible_nonspin_mm=full_nonspin,
                    projected_residual_derivative_N=J@q)
                write_json_atomic(sub/'direction.json',dict(full_feasible_alpha=trial_fraction,
                    current_body_relative=current_result['body_relative'],normalised_merit_before=merit0,
                    wrenches_before=(w*scale).tolist(),
                    pair5_Z_before_N={b:float(np.linalg.norm(r[index])) for b,index in pair5_z.items()},
                    by_body_finite_step_linf_mm={b:float(np.max(abs((pack(full)-pack(current))[s])))
                                                 for b,s in offsets.items()},
                    tightest=dict(body=body,node=int(engine.meshes[body]['node_ids'][i//3]),axis='XYZ'[i%3],
                                  nonspin_mm=float(full_nonspin[peak])),
                    pair7_and_9_geometry_prediction=projection,comparison=compare))

            alpha = trial_fraction
            candidate = at(alpha)
            loc = sub/f'trial_{number:02}'
            status('nonlinear_block_trial',iteration=iteration,trial=number,folder=str(loc))
            value = engine.evaluate(candidate,np.zeros(len(keys)),loc,pressure_coordinates=True,
                input_keys=keys,verified_support=support,normal_from_gap=True,fast_bulk_residual=True)
            if value.get('requires_support_relinearization'):
                alpha,updated,bracket = support_endpoint(engine,ctx,at,alpha,value['pair'],items,support)
                write_json_atomic(loc/'zero_area_bracket.json',bracket)
                candidate = at(alpha)
                loc = sub/f'event_{number:02}'
                status('nonlinear_support_endpoint',iteration=iteration,trial=number,folder=str(loc))
                value = engine.evaluate(candidate,np.zeros(len(keys)),loc,pressure_coordinates=True,
                    input_keys=keys,verified_support=updated,normal_from_gap=True,fast_bulk_residual=True)
                if value.get('requires_support_relinearization'):
                    raise ValueError('Replayed support endpoint disagrees with the bracket')
            value = metrics(loc,value)
            rr = residual(loc)
            ww = wrench(candidate,rr)
            merit = float(np.linalg.norm(rr/node_scale)**2)
            pred = float(np.linalg.norm((r+alpha*(J@q))/node_scale)**2)
            rho = (merit0-merit)/(merit0-pred) if pred<merit0 else None
            keep,why = trial_rule(merit0,merit,w,ww/scale)
            if max(abs(np.asarray(value['remote_constraint_error'])))>1e-10:
                keep = False
                why.append('remote_pose')
            if rho is None or rho<.1:
                keep = False
                why.append('insufficient_prediction_agreement')
            if local_trust and max(value['body_relative'].values())>=max(current_result['body_relative'].values()):
                keep = False
                why.append('maximum_body_equilibrium_did_not_decrease')
            local_prediction = {}
            predicted_r = r+alpha*(J@q)
            if focus_pair5:
                pair5_action = cached[5][1]@(alpha*(B@q))
                np.savez_compressed(loc/'pair5_direction.npz',alpha=alpha,
                    **{f'body{b}_{name}': data for b,index in pair5_z.items()
                       for name,data in (('node_ids',pair5_nodes[b]),('residual_before_N',r[index]),
                           ('residual_predicted_N',predicted_r[index]),('residual_actual_N',rr[index]),
                           ('node_force_tangent_action_N',pair5_action[index]))})
            for b,index in pair5_z.items():
                before = np.linalg.norm(r[index])
                actual = np.linalg.norm(rr[index])
                predicted = np.linalg.norm(predicted_r[index])
                local_prediction[b] = dict(before_N=float(before),actual_N=float(actual),
                    predicted_N=float(predicted),linearization_error_N=float(np.linalg.norm(
                        rr[index]-predicted_r[index])))
                if actual>=before:
                    keep = False
                    why.append(f'pair5_body{b}_axial_nodes_did_not_decrease')
            if focus_pair5 and any(not (v['cone']['passed'] and v['dissipation']['passed']
                and v['normal_rms_fixed_scale']<=.02 and v['friction_rms_fixed_scale']<=.02
                and v['native_penetration_ratio']<=1.) for v in value['contacts'].values()):
                keep = False
                why.append('contact_numerics')
            updated_keys,updated_active = read_activity(loc)
            branch = contact_branch_delta(keys,active,updated_keys,updated_active)
            new_theta = theta_limit
            if not keep or rho<.25:
                new_theta = max(theta_min,theta_limit/2)
            elif rho>.75 and abs(angle)>.9*theta_limit and not branch['requires_new_tangent']:
                new_theta = min(theta_max,theta_limit*1.5)
            record = dict(folder=str(loc),iteration=iteration,trial=number,alpha=alpha,retained=bool(keep),
                reason=why,angle_rad=alpha*angle,angle_limit_rad=theta_limit,next_angle_limit_rad=new_theta,
                nonspin_increment_linf_mm=float(np.max(abs(alpha*d_rest))),
                total_displacement_change_linf_mm=float(np.max(abs(pack(candidate)-pack(initial)))),
                body_relative=value['body_relative'],body_max=max(value['body_relative'].values()),
                wrenches_before=(w*scale).tolist(),wrenches_actual=ww.tolist(),
                wrenches_predicted=((flat+alpha*(W@q)).reshape(2,6)*scale).tolist(),
                node_merit_before=merit0,node_merit=merit,node_merit_predicted=pred,prediction_ratio=rho,
                pair11_normal=value['contacts'][11]['normal_rms_fixed_scale'],
                pair7_friction=value['contacts'][7]['friction_rms_fixed_scale'],
                negative_dissipation_points=sum(v['dissipation']['failed_points'] for v in value['contacts'].values()),
                activity=branch,pair5_axial_nodes=local_prediction,
                elapsed_s=time.monotonic()-start,physical_accepted=False)
            write_json_atomic(loc/'decision.json',record)
            records.append(record)
            write_json_atomic(out/'trials.json',dict(records=records))
            if keep:
                actual_nonspin = make_trial(alpha)[1]
                offsets_from_refs = rest0+actual_nonspin
                trust_records.append(dict(trial=number,angle_rad=record['angle_rad'],angle_limit_rad=theta_limit,
                    actual_nonspin_increment_linf_mm=float(np.max(abs(actual_nonspin))),
                    accumulated_nonspin_box_linf_mm=np.max(abs(offsets_from_refs),axis=1).tolist()))
                write_json_atomic(out/'trust_box_verification.json',trust_records)
                retained.append(record)
                chart,current_result = loc,value
                event_requires_refresh = {k[0] for field in ('lost_support','gained_support') for k in branch[field]}
                theta_limit = new_theta
                selected = True
                break
            if not local_trust:
                theta_limit = new_theta
            trial_fraction *= .5
        if not selected:
            if reason=='bounded_subproblem_failed':
                break
            if len(records)>=max_trials or time.monotonic()-start>=minutes*60:
                reason = 'trial_or_time_budget'
            else:
                reason = 'no_verified_block_descent'
            break
        if current_result['numerical_gates_pass']:
            reason = 'current_numerical_gates_pass'
            break
    ctx.verify_parent_unchanged()
    if any(digest(Path(f))!=v for f,v in hashes.items()):
        raise ValueError('Saved continuation input changed')
    result = dict(reason=reason,last_chart=str(chart),best_body_max=current_result.get('body_max',
        max(current_result['body_relative'].values())),trials=len(records),retained=len(retained),
        pending_support_refresh=sorted(event_requires_refresh),accepted_steps=0,physical_accepted=False,
        native_gate_passed=False,network_updates=0,elapsed_s=time.monotonic()-start)
    write_json_atomic(out/'solve_summary.json',result)
    if audit and (not local_trust or retained):
        report = write_independent(engine,seed,chart,out,status)
        result['independent_audit'] = str(report/'gates.json')
    elif local_trust:
        result['independent_audit'] = str(bulk_archive/'gates.json')
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',result)
    status('complete_unaccepted_block_newton',retained=len(retained),trials=len(records))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--max-updates',type=int,default=2)
    parser.add_argument('--max-trials',type=int,default=4)
    parser.add_argument('--minutes',type=float,default=45.)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--resume',type=lambda v:Path(v).resolve())
    parser.add_argument('--focus-pair5',action='store_true')
    parser.add_argument('--refresh-pair',action='append',type=int,choices=PAIRS,default=[])
    parser.add_argument('--local-trust',action='store_true')
    parser.add_argument('--axial-repair',type=lambda v:Path(v).resolve())
    parser.add_argument('--axial-continuation',action='store_true')
    args = parser.parse_args()
    if min(args.max_updates,args.max_trials,args.minutes)<=0 or not np.isfinite(args.minutes):
        parser.error('Positive finite budgets required')
    if args.local_trust and (args.resume is None or args.max_updates!=1 or not args.audit or not args.focus_pair5):
        parser.error('Local trust verification needs a saved, independently replayed center and one audited update')
    if args.axial_repair and (not args.local_trust or args.refresh_pair):
        parser.error('Axial repair requires the verified local center and cached same-state tangents')
    if args.axial_continuation and (not args.local_trust or args.axial_repair):
        parser.error('Axial continuation requires the current independently replayed local center')
    try:
        run(args.out,args.max_updates,args.max_trials,args.minutes,args.audit,args.resume,args.focus_pair5,
            args.refresh_pair,args.local_trust,args.axial_repair,args.axial_continuation)
    except Exception:
        if args.out.exists():
            write_json_atomic(args.out/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
