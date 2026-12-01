"""Solve four original structures independently with frozen global contact loads."""
import argparse
import csv
import json
from pathlib import Path
import re
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse

from architecture_candidate_input import load_architecture_candidate
from assemble_audited_bulk_tangent import assemble_element_chunks
from run_update66_body_newton_20261112 import (
    AFTER, OUTPUT, PROJECT, ROOT, ConstrainedCorrection, CurrentTrial, PardisoFactor,
    digest, enforce_remote_pose, inputs, local_source_closure, read_npz, remote_chart,
    write_json_atomic,
)
from update66_bulk_force import evaluate_context_chunk
from update66_newton_rules import admissible_fraction


RUN = ROOT/'update66_full_body_newton_20261112_02'
AUDIT = RUN/'independent_full_node_audit'
RADIUS = .0002
PAIRS = (5, 7, 9, 11)


def vectors(engine, body, candidate, internal, loads, remote_data):
    mesh = engine.meshes[body]
    u = candidate[f'body{body}_u']
    spring = -(engine.springs[body]@u.ravel())
    # Original external loading is the prescribed remote pose. No nodal force.
    applied = np.zeros(u.size)
    contact = loads[body]
    before = internal-applied-spring-contact
    mpc = np.zeros_like(before)
    reaction = np.zeros_like(before)
    fixed = mesh['fixed_dofs']
    C = sparse.csr_matrix((0, u.size))
    H = sparse.csr_matrix((u.size, u.size))
    pose = np.empty(0)
    if body == int(engine.boundary['remote_body']):
        remote, ids, dofs = remote_data
        current = engine.boundary['remote_points']+u[ids]
        J = remote.jacobian(current)
        dual = np.linalg.solve(J@J.T,J@before[dofs])
        mpc[dofs] = J.T@dual
        C = sparse.coo_matrix((J.ravel(),(np.repeat(np.arange(len(J)),len(dofs)),
            np.tile(dofs,len(J)))),shape=(len(J),u.size)).tocsr()
        lift, small = remote.hessian(current,-dual)
        H = sparse.coo_matrix(((lift.T@small@lift).ravel(),
            (np.repeat(dofs,len(dofs)),np.tile(dofs,len(dofs)))),shape=(u.size,u.size)).tocsr()
        pose = remote.residual(current)
    reaction[fixed] = before[fixed]
    v = dict(internal_N=internal, applied_N=applied, weak_spring_N=spring, fixed_contact_N=contact,
             fixed_reaction_N=reaction, remote_reaction_N=mpc,
             total_external_N=applied+spring+contact+reaction+mpc,
             residual_N=before-reaction-mpc)
    return v,C,H,pose


def diagnostics(mesh, u, state, pose):
    center = mesh['X'].mean(axis=0)
    xyz = mesh['X']+u-center
    r = state['residual_N'].reshape(-1,3)
    f = state['fixed_contact_N']
    abs_r = np.linalg.norm(r)
    den = np.linalg.norm(f)
    return dict(absolute_residual_N=float(abs_r), contact_norm_denominator_N=float(den),
        relative_residual=float(abs_r/max(den,1e-20)), pose_max=float(np.max(abs(pose),initial=0.)),
        resultant_residual_N=r.sum(0).tolist(), moment_residual_N_mm=np.cross(xyz,r).sum(0).tolist(),
        resultant_contact_N=f.reshape(-1,3).sum(0).tolist(),
        moment_contact_N_mm=np.cross(xyz,f.reshape(-1,3)).sum(0).tolist(),
        resultant_spring_N=state['weak_spring_N'].reshape(-1,3).sum(0).tolist(),
        resultant_internal_N=state['internal_N'].reshape(-1,3).sum(0).tolist())


def accumulated_body(engine, body, u, progress, *, archive=False, tangent=False, original=False,
                     archive_root=AUDIT):
    mesh = engine.meshes[body]
    X, conn = mesh['X'], mesh['connectivity']
    folder = archive_root/f'body_{body}'
    if archive:
        manifest = json.loads((folder/'chunk_hashes.json').read_text())
        def chunks():
            for file, expected in sorted(manifest.items()):
                first,last = map(int,re.fullmatch(r'chunk_(\d+)_(\d+)\.npz',file).groups())
                if digest(folder/file)!=expected:
                    raise ValueError('Frozen initial element file changed')
                with np.load(folder/file) as a:
                    yield first,last,dict(tangent=a['tangent'],element_force_N=a['element_force_N'])
                progress(last,len(conn))
        return assemble_element_chunks(conn,len(X),chunks())
    def chunks():
        batch = 128 if tangent or original else 512
        for first in range(0,len(conn),batch):
            last = min(first+batch,len(conn))
            if tangent or original:
                raw = engine.context.evaluate_bulk_chunk(body,X,conn,u,first,last)
            else:
                raw = evaluate_context_chunk(engine.context,body,X,conn,u,first,last)
            value = dict(element_force_N=raw['force'])
            if tangent:
                value['tangent'] = raw['tangent']
            yield first,last,value
            if last%2048==0 or last==len(conn):
                progress(last,len(conn))
    if tangent:
        return assemble_element_chunks(conn,len(X),chunks())
    force = np.zeros_like(X)
    for first,last,data in chunks():
        np.add.at(force,conn[first:last].ravel(),data['element_force_N'].reshape(-1,3))
    return force.ravel()


def top_rows(path, meshes, initial, final, per_pair):
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        names = ['phase','body','rank','node','direction','local_dof_0based','global_dof_0based']
        quantities = list(initial[1]) + ['total_constraint_reaction_N'] + [f'pair{cid}_N' for cid in PAIRS]
        writer = csv.DictWriter(stream,fieldnames=names+quantities)
        writer.writeheader()
        for phase, states in (('initial',initial),('final',final)):
            offset = 0
            for b, mesh in meshes.items():
                if b in (1,2):
                    state = states[b]
                    for rank,j in enumerate(np.argsort(-abs(state['residual_N']),kind='stable')[:20],1):
                        writer.writerow(dict(phase=phase,body=b,rank=rank,node=int(mesh['node_ids'][j//3]),
                            direction='XYZ'[j%3],local_dof_0based=j,global_dof_0based=offset+j,
                            **{k:v[j] for k,v in state.items()},
                            total_constraint_reaction_N=state['fixed_reaction_N'][j]+state['remote_reaction_N'][j],
                            **{f'pair{cid}_N':per_pair[b,cid][j] for cid in PAIRS}))
                offset += mesh['X'].size


def main(out):
    out.mkdir(exist_ok=False)
    t0 = time.monotonic()

    def status(stage,**fields):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-t0,
            physical_accepted=False,accepted_steps=0,**fields))

    ctx,*_ = inputs()
    final_file = RUN/'last_current_candidate.npz'
    seed, sha = load_architecture_candidate(final_file,ctx)
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    remote_data = remote_chart(engine)
    archived = json.loads((RUN/'solve_summary.json').read_text())
    if archived['retained_newton_updates']!=8 or sha!=digest(AUDIT/'candidate.npz'):
        raise ValueError('Require exact eighth retained Newton candidate and audit')
    old = Path(archived['last_current_trial'])
    previous_refs = (read_npz(AFTER/'candidate.npz'),read_npz(OUTPUT/'update66_operator/prepared/anchor/candidate.npz'))
    fixed_load_inputs = [old/'body_residuals.npz',old/'internal_forces.npz',AUDIT/'contract.json',
        AUDIT/'raw_physical_audit.npz',final_file,RUN/'solve_summary.json',
        PROJECT/'model_inputs/boundary_inputs.npz',PROJECT/'model_inputs/boundary_and_load_original.apdl']
    fixed_load_inputs += [ROOT/f'body_{b}'/name for b in engine.meshes for name in ('mesh.npz','Ks.npz')]
    fixed_load_inputs += [AUDIT/f'pair{cid}'/name for cid in PAIRS for name in ('contact_raw.npz','row_hashes.json','history_events.json')]
    hashes = {str(f):digest(f) for f in fixed_load_inputs}
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for n in sources:
            z.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(candidate_sha256=sha,source_sha256=sources,input_sha256=hashes,
        target_angle_deg=ctx.target_angle_deg,parent_id=ctx.parent_id,displacement_radius_mm=RADIUS,
        contact_fixed_in_global_XYZ=True,original_springs_preserved=True,no_added_constraints=True,
        fem_response_labels=False,network_updates=0))
    current = read_npz(old/'body_residuals.npz')
    replay = read_npz(AUDIT/'raw_physical_audit.npz')
    loads = {b:current[f'body{b}_contact_force_N'].copy() for b in engine.meshes}
    per_pair = {(b,c):np.zeros_like(loads[b]) for b in engine.meshes for c in PAIRS}
    pair_checks = []
    for cid,sb,tb,*_ in engine.pairs:
        folder = AUDIT/f'pair{cid}'
        rows = json.loads((folder/'row_hashes.json').read_text())
        for file, expected in rows.items():
            row = read_npz(folder/file,expected)
            for b in (sb,tb):
                np.add.at(per_pair[b,cid],row[f'dofs{b}'],row[f'force{b}'])
        pair_checks.append(dict(pair=cid,rows=len(rows),source=sb,target=tb))
    for b in engine.meshes:
        np.testing.assert_allclose(loads[b],replay[f'body{b}_contact_force_N'],atol=1e-10,rtol=1e-8)
        np.testing.assert_allclose(loads[b],sum(per_pair[b,cid] for cid in PAIRS),atol=1e-10,rtol=1e-8)
        loads[b].flags.writeable=False
    write_json_atomic(out/'frozen_contact_reassembly.json',dict(pairs=pair_checks,
        max_abs_component_difference_N={b:float(np.max(abs(loads[b]-sum(per_pair[b,c] for c in PAIRS)))) for b in engine.meshes}))

    initial, final, bodies = {}, {}, []
    solved = dict(seed)
    for b,mesh in engine.meshes.items():
        name = f'body{b}_u'
        folder = out/f'body_{b}'
        folder.mkdir()
        refs = tuple(v[name].ravel() for v in previous_refs)+(seed[name].ravel(),)
        status('assembling_same_candidate_bulk',body=b)
        progress = lambda done,total: status('assembling_same_candidate_bulk',body=b,done=done,total=total)
        K, f = accumulated_body(engine,b,seed[name],progress,archive=True)
        state,C,H,pose = vectors(engine,b,solved,f.ravel(),loads,remote_data)
        np.testing.assert_allclose(state['residual_N'],replay[f'body{b}_equation_N'],atol=1e-10,rtol=1e-8)
        initial[b] = state
        info = diagnostics(mesh,solved[name],state,pose)
        logs = [dict(iteration=0,**info)]
        spring = engine.springs[b]
        # The force resultant of any internal self-equilibrated body is zero.
        # For bodies without fixed/MPC support the maximum available spring
        # resultant bounds the equilibrium attainable anywhere in the box.
        limit = None
        if not len(mesh['fixed_dofs']) and not C.shape[0]:
            axis_sum = sparse.coo_matrix((np.ones(mesh['X'].size),
                (np.arange(mesh['X'].size)%3,np.arange(mesh['X'].size))),
                shape=(3,mesh['X'].size)).tocsr()
            spring_box = RADIUS*np.asarray(abs(axis_sum@spring).sum(axis=1)).ravel()
            resultant = np.asarray(info['resultant_residual_N'])
            force_to_balance = info['resultant_contact_N']+np.asarray(info['resultant_spring_N'])
            linf_lower = np.maximum(abs(force_to_balance)-spring_box,0.)
            # Cauchy-Schwarz converts the resultant into a lower bound on the
            # norm of all nodal residuals in the unchanged displacement box.
            lower = np.linalg.norm(linf_lower)/np.sqrt(len(mesh['X']))
            limit = dict(spring_resultant_change_bound_N=spring_box.tolist(),
                resultant_residual_lower_bound_N=linf_lower.tolist(),
                initial_residual_resultant_N=resultant.tolist(),
                relative_residual_lower_bound=float(lower/info['contact_norm_denominator_N']))
        reason = 'diagnostic_iteration_budget'
        changed = 0
        for iteration in range(1,5):
            if info['relative_residual']<=.01 and info['pose_max']<=1e-10:
                reason = 'fixed_force_equilibrium_converged'
                break
            status('solving_original_fixed_force_tangent',body=b,iteration=iteration)
            linear_attempts = []
            base = max(np.max(abs(state['residual_N']))/RADIUS,1.)
            for damping in (0., .01*base, .1*base):
                factor = None
                try:
                    A = K+spring+H
                    if damping:
                        A = A+damping*sparse.eye(A.shape[0],format='csr')
                    factor = ConstrainedCorrection(A,C,mesh['fixed_dofs'],factor_factory=PardisoFactor)
                    du,_ = factor.solve(state['residual_N'],pose)
                    linear = factor.linear_residual
                    linear_attempts.append(dict(damping_N_per_mm=damping,linear_residual=linear))
                    break
                except (RuntimeError,ValueError) as error:
                    linear_attempts.append(dict(damping_N_per_mm=damping,error=str(error),
                        linear_residual=getattr(factor,'linear_residual',None)))
                finally:
                    if factor is not None:
                        factor.close()
            else:
                reason = 'no_verified_linear_direction'
                logs.append(dict(iteration=iteration,linear_attempts=linear_attempts))
                break
            np.savez_compressed(folder/f'direction_{iteration}.npz',du_mm=du,rhs_N=-state['residual_N'])
            u = solved[name]
            cap = admissible_fraction(u.ravel(),du,refs,RADIUS)
            step = dict(iteration=iteration,linear_relative_residual=linear,trust_fraction=cap,
                        unrestricted_direction_max_mm=float(np.max(abs(du))),trials=[],linear_attempts=linear_attempts)
            logs.append(step)
            if cap<=0:
                reason = 'no_direction_inside_original_radius'
                break
            retained = False
            for cut in range(4):
                alpha = min(1.,.98*cap)*.5**cut
                trial = dict(solved)
                trial[name] = u+alpha*du.reshape(u.shape)
                if C.shape[0]:
                    enforce_remote_pose(engine,trial,*remote_data[:2])
                if max(np.max(abs(trial[name].ravel()-ref)) for ref in refs)>RADIUS:
                    continue
                progress = lambda done,total: status('reintegrating_actual_fixed_force_trial',body=b,
                    iteration=iteration,cut=cut,done=done,total=total)
                internal = accumulated_body(engine,b,trial[name],progress)
                v,tc,th,tp = vectors(engine,b,trial,internal,loads,remote_data)
                m = diagnostics(mesh,trial[name],v,tp)
                retained = m['absolute_residual_N']<info['absolute_residual_N'] and m['pose_max']<=1e-10
                step['trials'].append(dict(alpha=alpha,retained=bool(retained),**m))
                np.savez_compressed(folder/f'trial_{iteration}_{cut}.npz',u_mm=trial[name],**v)
                if retained:
                    solved[name] = trial[name]
                    state,C,H,pose,info = v,tc,th,tp,m
                    changed += 1
                    break
            write_json_atomic(folder/'iterations.json',dict(rows=logs))
            if not retained:
                reason = 'no_verified_decrease_inside_original_radius'
                break
            if limit is not None and limit['relative_residual_lower_bound']>.01:
                reason = 'force_resultant_incompatible_inside_original_radius'
                break
            if info['relative_residual']<=.01:
                reason = 'fixed_force_equilibrium_converged'
                break
            if iteration<4:
                progress = lambda done,total: status('relinearizing_actual_fixed_force_body',body=b,
                    iteration=iteration,done=done,total=total)
                K,check = accumulated_body(engine,b,solved[name],progress,tangent=True)
                np.testing.assert_allclose(check.ravel(),state['internal_N'],atol=1e-8,rtol=1e-8)
        if changed:
            progress = lambda done,total: status('independent_original_structural_reintegration',body=b,
                done=done,total=total)
            internal = accumulated_body(engine,b,solved[name],progress,original=True)
            np.testing.assert_allclose(internal,state['internal_N'],atol=1e-8,rtol=1e-8)
            state,_,_,pose = vectors(engine,b,solved,internal,loads,remote_data)
            info = diagnostics(mesh,solved[name],state,pose)
        final[b] = state
        record = dict(body=b,reason=reason,retained_updates=changed,
            converged=bool(info['relative_residual']<=.01 and info['pose_max']<=1e-10),
            maximum_displacement_change_mm=float(np.max(abs(solved[name]-seed[name]))),
            initial=logs[0],final=info,rigid_translation_lower_bound=limit)
        bodies.append(record)
        np.savez_compressed(folder/'force_vectors.npz',node_ids=mesh['node_ids'],initial_u_mm=seed[name],
            final_u_mm=solved[name],**{f'initial_{k}':v for k,v in initial[b].items()},
            **{f'final_{k}':v for k,v in state.items()},**{f'pair{cid}_N':per_pair[b,cid] for cid in PAIRS})
        write_json_atomic(folder/'iterations.json',dict(rows=logs,report=record))
        write_json_atomic(out/'bodies_completed.json',dict(bodies=bodies))
    top_rows(out/'top20_body1_body2.csv',engine.meshes,initial,final,per_pair)
    if any(digest(Path(file))!=h for file,h in hashes.items()):
        raise ValueError('Frozen input changed during diagnostic')
    ctx.verify_parent_unchanged()
    result = dict(bodies=bodies,all_fixed_force_bodies_converged=all(b['converged'] for b in bodies),
        candidate_sha256=sha,accepted_steps=0,physical_accepted=False,elapsed_s=time.monotonic()-t0)
    write_json_atomic(out/'summary.json',result)
    status('fixed_contact_structural_diagnostic_complete')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    try:
        main(args.output)
    except Exception:
        if args.output.exists():
            write_json_atomic(args.output/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
