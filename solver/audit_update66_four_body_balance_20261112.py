"""Read-only audit of the archived repaired-66 and bounded-SQP trial equations."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse

from increment_configuration import configuration_coordinates
from increment_remote_configuration import RemoteConstraintConfiguration
from run_update66_bounded_mixed_direction_20261112 import mixed_law_model, remove_physical_reactions
from run_update66_mixed_contact_20261112 import (
    AFTER, OUTPUT, PROJECT, ROOT, ConstrainedCorrection, CurrentTrial, PardisoFactor,
    Replay, _local_h, baseline_state, digest, inputs, local_source_closure, read_npz,
    write_json_atomic,
)
from run_update66_zero_area_20261112 import star_work
from update66_pressure_relinearization import force_columns, prepare_rows


TRIAL = ROOT/'update66_bounded_mixed_trial_20261112_01/trial_001'
DIRECTION = ROOT/'update66_bounded_mixed_direction_20261112_01'
PAIRS = (5, 7, 9, 11)


def verify_inputs(engine, baseline):
    trial_folder = TRIAL.parent
    trial_contract = json.loads((trial_folder/'contract.json').read_text())
    direction_contract = json.loads((DIRECTION/'contract.json').read_text())
    for folder, hashes in ((trial_folder, trial_contract['source_sha256']),
                            (DIRECTION, direction_contract['sources'])):
        with zipfile.ZipFile(folder/'source_snapshot.zip') as source:
            if any(hashlib.sha256(source.read(f)).hexdigest()!=h for f,h in hashes.items()):
                raise ValueError(f'Original source snapshot changed at {folder}')
    if trial_contract['candidate_sha256']!=digest(AFTER/'candidate.npz') or (
            trial_contract['direction_sha256']!=digest(DIRECTION/'bounded_direction.npz')):
        raise ValueError('Archived trial inputs changed')
    decomp = json.loads((trial_folder/'equilibrium_residual_decomposition.json').read_text())
    if any(digest(Path(f))!=h for f,h in decomp['files'].items()):
        raise ValueError('Archived raw residual changed')
    store = json.loads((engine.context.store.root/'contract.json').read_text())
    files = [PROJECT/'model_inputs'/f for f in ('boundary_inputs.npz','nodes.npz','boundary_and_load_original.apdl')]
    for path in files:
        key = str(path.relative_to(PROJECT)).replace('/','\\')
        if key in store['model_input_sha256'] and digest(path)!=store['model_input_sha256'][key]:
            raise ValueError(f'Original input changed: {path}')
    deck = files[-1].read_text(encoding='utf-8-sig')
    commands = re.findall(r'(?im)^\s*(?:f|fk|sf|sfa|sfe|sfl|sbf|bfe|bf|bfa|acel|omega|domega|cgomega|coriolis|inistate|ic|lsread)\s*,[^!\r\n]*',deck)
    if commands:
        raise ValueError('The original load deck contains additional force commands requiring explicit accounting')
    trial = dict(baseline)
    data = read_npz(TRIAL/'trial_input.npz')
    for b in engine.meshes:
        trial[f'body{b}_u'] = data[f'body{b}_u']
    checked = read_npz(DIRECTION/'bounded_direction.npz')
    initial = np.concatenate([baseline[f'body{b}_u'].ravel() for b in engine.meshes])
    final = np.concatenate([trial[f'body{b}_u'].ravel() for b in engine.meshes])
    np.testing.assert_array_equal(initial,checked['original_displacement_mm'])
    decision = json.loads((TRIAL/'decision.json').read_text())
    np.testing.assert_array_equal(final,initial+decision['alpha']*checked['displacement_direction_mm'])
    if np.max(abs(final-initial))>.0002:
        raise ValueError('Original trial exceeded the unchanged radius')
    return trial,files


def pair_vectors(engine, candidate, label, out, status):
    """Scatter the independently reintegrated current-area row into global XYZ DOFs."""
    _, x = configuration_coordinates(engine.ids,engine.reference,engine.meshes,candidate,engine.context)
    result, trace = {}, []
    for pair in engine.pairs:
        cid, sb, tb, sf, tf, *_ = pair
        nodes = np.unique(sf)
        if label=='base':
            geometry = read_npz(AFTER/'current_geometry_audit'/f'pair{cid}_raw.npz')
            area, pieces = geometry['projected_area_mm2'],geometry['overlap_pieces']
            fields = read_npz(AFTER/f'pair{cid}/contact_raw.npz')
            q, ids = fields['coefficient_MPa'],fields['node_ids']
            saved_area = fields['mass']
            raw_rows = AFTER/f'pair{cid}'
            hashes = json.loads((raw_rows/'row_hashes.json').read_text())
        else:
            geometry = read_npz(TRIAL/f'pair{cid}_geometry.npz')
            area,pieces = geometry['area'],geometry['pieces']
            fields = read_npz(TRIAL/f'pair{cid}_field.npz')
            q,ids,saved_area = fields['q'],fields['keys'][:,1],fields['area']
        np.testing.assert_array_equal(engine.ids[nodes],geometry['source_node_ids' if label=='base' else 'all_source_nodes'])
        query = nodes[area>0]
        np.testing.assert_array_equal(engine.ids[query],ids)
        work = star_work(engine,pair,x,dict(nodes=nodes,pieces=pieces),query)
        forces = {b:np.zeros(engine.meshes[b]['X'].size) for b in (sb,tb)}
        archived_max = 0.
        with mp.get_context('spawn').Pool(4,initializer=prepare_rows,initargs=(work,{})) as pool:
            for i,(s,t,fs,ft,a) in enumerate(pool.imap(force_columns,range(len(q)),chunksize=8)):
                np.testing.assert_allclose(a,saved_area[i],atol=1e-21,rtol=1e-6)
                old = read_npz(raw_rows/f'row_{i:05}.npz',hashes[f'row_{i:05}.npz']) if label=='base' else None
                for b,indices,columns in ((sb,s,fs),(tb,t,ft)):
                    local = np.array([engine.maps[b][int(j)] for j in indices])
                    np.testing.assert_array_equal(engine.meshes[b]['node_ids'][local],engine.ids[indices])
                    dof = (3*local[:,None]+np.arange(3)).ravel()
                    values = np.einsum('k,kij->ij',q[i],columns).ravel()
                    if old is not None:
                        np.testing.assert_array_equal(old[f'dofs{b}'],dof)
                        archived_max = max(archived_max,float(np.max(abs(old[f'force{b}']-values))))
                    np.add.at(forces[b],dof,values)
                if (i+1)%256==0 or i+1==len(q):
                    status('independent_per_pair_assembly',field=label,pair=cid,done=i+1,total=len(q))
        for b in engine.meshes:
            result[b,cid] = forces.get(b,np.zeros(engine.meshes[b]['X'].size))
        trace.append(dict(pair=cid,source_body=sb,target_body=tb,supports=len(q),
            source_resultant_N=forces[sb].reshape(-1,3).sum(0).tolist(),
            target_resultant_N=forces[tb].reshape(-1,3).sum(0).tolist(),
            max_saved_baseline_component_error_N=archived_max if label=='base' else None))
    np.savez_compressed(out/f'{label}_contact_vectors.npz',
        **{f'body{b}_pair{cid}_N':value for (b,cid),value in result.items()})
    write_json_atomic(out/f'{label}_contact_trace.json',dict(pairs=trace))
    return result


def trial_internal(engine, trial, out, status):
    """Independent element reintegration of the archived displacement, with no solve."""
    values = {}
    folder = out/'trial_internal'
    folder.mkdir(exist_ok=False)
    for b,mesh in engine.meshes.items():
        conn,u = mesh['connectivity'],trial[f'body{b}_u']
        force = np.zeros_like(u)
        for first in range(0,len(conn),128):
            last = min(first+128,len(conn))
            raw = engine.context.evaluate_bulk_chunk(b,mesh['X'],conn,u,first,last)
            np.add.at(force,conn[first:last].ravel(),raw['force'].reshape(-1,3))
            if last%2048==0 or last==len(conn):
                status('independent_element_internal_force',body=b,done=last,total=len(conn))
        values[b] = force.ravel()
        np.savez_compressed(folder/f'body{b}.npz',internal_N=values[b])
    return values


def force_budget(engine, candidate, per_pair, internal, archived):
    values = {}
    for b,mesh in engine.meshes.items():
        u = candidate[f'body{b}_u']
        spring = -(engine.springs[b]@u.ravel())
        contact = np.sum([per_pair[b,cid] for cid in PAIRS],axis=0)
        np.testing.assert_allclose(contact,archived[f'body{b}_contact_force_N'],atol=1e-10,rtol=1e-8)
        applied = np.zeros(u.size)
        before = internal[b]-applied-spring-contact
        fixed = mesh['fixed_dofs']
        fix,mpc = np.zeros_like(before),np.zeros_like(before)
        remote_dof = np.empty(0,dtype=np.int64)
        dual = np.empty(0)
        orthogonality = None
        if b==int(engine.boundary['remote_body']):
            remote = RemoteConstraintConfiguration(engine.context,engine.boundary,mesh)
            ix = np.searchsorted(mesh['node_ids'],remote.node_ids)
            np.testing.assert_array_equal(mesh['node_ids'][ix],remote.node_ids)
            remote_dof = (3*ix[:,None]+np.arange(3)).ravel()
            if np.intersect1d(remote_dof,fixed).size:
                raise ValueError('Fixed and MPC reaction inventories overlap')
            J = remote.jacobian(engine.boundary['remote_points']+u[ix])
            dual = np.linalg.solve(J@J.T,J@before[remote_dof])
            mpc[remote_dof] = J.T@dual
            orthogonality = float(np.linalg.norm(J@(before[remote_dof]-mpc[remote_dof])))
        fix[fixed] = before[fixed]
        residual = before-mpc-fix
        np.testing.assert_allclose(residual,archived[f'body{b}_equation_N'],atol=1e-9,rtol=1e-8)
        stored = dict(internal_N=internal[b],applied_N=applied,weak_spring_N=spring,contact_N=contact,
            remote_reaction_N=mpc,fixed_reaction_N=fix,total_external_N=applied+spring+contact+mpc+fix,
            before_constraints_N=before,residual_N=residual,remote_generalized_reaction=dual,
            fixed_local_dof=fixed,remote_local_dof=remote_dof)
        stored.update({f'pair{cid}_N':per_pair[b,cid] for cid in PAIRS})
        values[b] = stored,orthogonality
    return values


def rhs_audit(engine, base, trial, baseline, status, out):
    """Recreate the archived reduced predictor, without changing any field."""
    from threadpoolctl import threadpool_limits

    model = Replay('updated_tangent_trial',OUTPUT/'update66_operator')
    field = baseline_state(base,baseline)
    law,_ = mixed_law_model(model,field)
    h = _local_h(field['h'],model.n)
    dl0 = (law['multipliers_N']-h[:,3,None]*field['q']).ravel()
    r0 = field['body_eq']-model.B@dl0
    du = np.concatenate([(trial[f'body{b}_u']-base[f'body{b}_u']).ravel() for b in engine.meshes])
    dlf = np.einsum('nij,nj->ni',law['force_kinematic_jacobian'],_local_h(model.H@du,model.n)).ravel()
    predicted = remove_physical_reactions(model.C[:5],model.fixed,r0+model.K@du-model.B@dlf)
    archived = read_npz(TRIAL/'body_residuals.npz')
    rows = []
    for b,sl,*_ in model.bodies:
        old = baseline[f'body{b}_contact_force_N']
        actual = archived[f'body{b}_contact_force_N']-old
        predicted_change = (model.B@(dl0+dlf))[sl]
        rows.append(dict(body=b,old_linear_rhs_norm_N=float(np.linalg.norm(r0[sl])),
            actual_residual_N=float(np.linalg.norm(archived[f'body{b}_equation_N'])),
            archived_linear_prediction_residual_N=float(np.linalg.norm(predicted[sl])),
            linear_prediction_to_actual_residual_N=float(np.linalg.norm(predicted[sl]-archived[f'body{b}_equation_N'])),
            actual_contact_change_N=float(np.linalg.norm(actual)),
            frozen_map_contact_change_N=float(np.linalg.norm(predicted_change)),
            frozen_map_to_current_contact_change_difference_N=float(np.linalg.norm(predicted_change-actual))))
    np.savez_compressed(out/'archived_rhs_and_prediction.npz',baseline_equation_N=field['body_eq'],
        predicted_contact_multiplier_change_N=dl0+dlf,model_residual_at_start_N=r0,
        predicted_trial_equation_N=predicted,trial_displacement_direction_mm=du)
    status('auditing_archived_KKT_rhs_reproducibility')
    checks, columns = [], []
    with threadpool_limits(limits=4):
        factor = ConstrainedCorrection(model.K,model.C,model.fixed,factor_factory=PardisoFactor)
        try:
            ng = factor.m-5
            for b,sl,*_ in model.bodies:
                r = np.zeros_like(r0)
                r[sl] = r0[sl]
                c = np.r_[field['remote'] if b==3 else np.zeros(5),np.zeros(ng)]
                col,eta = factor.solve(r,c)
                columns.append(col)
                rhs = -np.r_[r[factor.free],c]
                checks.append(dict(body=b,rhs_norm_N=float(np.linalg.norm(r)),rhs_sha256=hashlib.sha256(rhs.tobytes()).hexdigest(),
                    reproduced_KKT_residual_relative=float(np.linalg.norm(factor.A@np.r_[col[factor.free],eta]-rhs)/
                    max(np.linalg.norm(rhs),1.))))
            for j in range(ng):
                c = np.zeros(factor.m)
                c[5+j] = -model.gain
                columns.append(factor.solve(np.zeros_like(r0),c)[0])
        finally:
            factor.close()
    U = np.column_stack(columns)
    U *= .0002/np.maximum(np.max(abs(U),axis=0),np.finfo(float).tiny)
    coefficients = np.linalg.lstsq(U,du,rcond=None)[0]
    span_error = float(np.linalg.norm(U@coefficients-du)/np.linalg.norm(du))
    write_json_atomic(out/'archived_rhs_audit.json',dict(bodies=rows,reproduced_body_rhs=checks,
        archived_displacement_span_relative_error=span_error,
        archived_direction_is_a_reduced_SQP_candidate=True,actual_nonlinear_KKT_solve_at_trial=False,
        original_body_rhs_bytes_were_not_logged=True,reconstructed_from_source_snapshot_and_raw_fields=True,
        frozen_map_contact_prediction_excludes_follower_term=True))


def write_results(engine, base, trial, out, budget, start):
    arrays, summaries = {}, []
    top = []
    offset = 0
    vector_keys = ('internal_N','applied_N','weak_spring_N','contact_N','remote_reaction_N',
        'fixed_reaction_N','total_external_N','before_constraints_N','residual_N')+tuple(f'pair{cid}_N' for cid in PAIRS)
    for b,mesh in engine.meshes.items():
        old,orth_old = budget['base'][b]
        new,orth_new = budget['trial'][b]
        change = {k:new[k]-old[k] for k in vector_keys}
        np.testing.assert_allclose(change['residual_N'],change['internal_N']-change['total_external_N'],atol=1e-12)
        arrays.update({f'body{b}_{k}':v for k,v in dict(node_ids=mesh['node_ids'],
            global_dof_0based=np.arange(offset,offset+mesh['X'].size).reshape(-1,3),
            reference_xyz_mm=mesh['X'],base_displacement_mm=base[f'body{b}_u'],
            trial_displacement_mm=trial[f'body{b}_u']).items()})
        for tag,collection in (('base',old),('trial',new),('delta',change)):
            arrays.update({f'{tag}_body{b}_{k}':v for k,v in collection.items()})
        dominant = np.argsort(abs(change['residual_N']))[-30:][::-1]
        energy = float(change['residual_N']@change['residual_N'])
        for j in dominant:
            top.append(dict(body=b,node_id=int(mesh['node_ids'][j//3]),component='XYZ'[j%3],
                global_dof_0based=int(offset+j),base_residual_N=float(old['residual_N'][j]),
                trial_residual_N=float(new['residual_N'][j]),
                remote=bool(j in new['remote_local_dof']),fixed=bool(j in new['fixed_local_dof']),
                **{f'delta_{k}':float(change[k][j]) for k in vector_keys}))
        term_projection = {}
        for k,sign in [(k,-1) for k in ('applied_N','weak_spring_N','remote_reaction_N','fixed_reaction_N')+
                        tuple(f'pair{cid}_N' for cid in PAIRS)]+[('internal_N',1)]:
            term_projection[k] = float(sign*change[k]@change['residual_N']/max(energy,1e-30))
        summaries.append(dict(body=b,base_norm_N={k:float(np.linalg.norm(old[k])) for k in vector_keys},
            trial_norm_N={k:float(np.linalg.norm(new[k])) for k in vector_keys},
            delta_norm_N={k:float(np.linalg.norm(change[k])) for k in vector_keys},
            delta_body_and_constraints_N=float(np.linalg.norm(change['internal_N']-change['weak_spring_N']-
                change['fixed_reaction_N']-change['remote_reaction_N'])),
            projection_fraction_into_residual_change=term_projection,
            residual_change_component_norm_N=np.linalg.norm(change['residual_N'].reshape(-1,3),axis=0).tolist(),
            residual_change_on_contact_force_dofs_fraction=float(np.sum(change['residual_N'][change['contact_N']!=0]**2)/max(energy,1e-30)),
            remote_constraint_residual_orthogonality=[orth_old,orth_new],fixed_dofs=len(new['fixed_local_dof']),
            remote_dofs=len(new['remote_local_dof']),top30_delta_residual_energy_fraction=float(
                np.sum(change['residual_N'][dominant]**2)/max(energy,1e-30))))
        offset += mesh['X'].size
    np.savez_compressed(out/'full_force_vectors.npz',**arrays)
    with (out/'largest_residual_dof_changes.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        csv_writer = csv.DictWriter(stream,fieldnames=list(top[0]))
        csv_writer.writeheader()
        csv_writer.writerows(top)
    write_json_atomic(out/'summary.json',dict(bodies=summaries,dofs=offset,seconds=time.monotonic()-start,
        sign_convention='Global XYZ N; internal minus applied, springs, contact, remote and fixed reaction',
        standalone_force_loads_N=0,remote_prescribed_rotation_is_a_constraint=True,physical_accepted=False,
        accepted_steps=0,target_angle_deg=.03,nonlinear_joint_solve_started=False))


def main(out):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    start = time.monotonic()
    ctx,*_ = inputs()
    base = read_npz(AFTER/'candidate.npz')
    engine = CurrentTrial(PROJECT,ROOT,ctx,base)
    trial,files = verify_inputs(engine,base)
    out.mkdir(exist_ok=False)
    files += [AFTER/'candidate.npz',AFTER/'raw_physical_audit.npz',TRIAL/'trial_input.npz',
              TRIAL/'body_residuals.npz',DIRECTION/'bounded_direction.npz']
    for cid in PAIRS:
        files.extend((AFTER/'current_geometry_audit'/f'pair{cid}_raw.npz',AFTER/f'pair{cid}/contact_raw.npz',
            AFTER/f'pair{cid}/row_hashes.json',TRIAL/f'pair{cid}_geometry.npz',TRIAL/f'pair{cid}_field.npz'))
    for b in engine.meshes:
        files.extend((ROOT/f'body_{b}/mesh.npz',ROOT/f'body_{b}/Ks.npz',AFTER/f'body_{b}/internal_force.npz'))
    source = {f:digest(PROJECT/f) for f in local_source_closure(Path(__file__).name)}
    hashes = {str(f):digest(f) for f in files}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for f in source:
            archive.write(PROJECT/f,f)
    write_json_atomic(out/'contract.json',dict(source_sha256=source,input_sha256=hashes,parent_id=ctx.parent_id,
        trial_folder=str(TRIAL),baseline_folder=str(AFTER),target_angle_deg=.03,accepted_steps=0))

    def status(stage,**fields):
        write_json_atomic(out/'status.json',dict(stage=stage,seconds=time.monotonic()-start,
            accepted_steps=0,**fields))

    raw = dict(base=read_npz(AFTER/'raw_physical_audit.npz'),trial=read_npz(TRIAL/'body_residuals.npz'))
    pair = {tag:pair_vectors(engine,candidate,tag,out,status) for tag,candidate in (('base',base),('trial',trial))}
    rhs_audit(engine,base,trial,raw['base'],status,out)
    old_internal = {b:read_npz(AFTER/f'body_{b}/internal_force.npz')['internal_force_N'].ravel()
                    for b in engine.meshes}
    new_internal = trial_internal(engine,trial,out,status)
    budget = dict(base=force_budget(engine,base,pair['base'],old_internal,raw['base']),
                  trial=force_budget(engine,trial,pair['trial'],new_internal,raw['trial']))
    ctx.verify_parent_unchanged()
    if any(digest(Path(f))!=h for f,h in hashes.items()) or any(digest(PROJECT/f)!=h for f,h in source.items()):
        raise ValueError('An input or source changed during this read-only audit')
    write_results(engine,base,trial,out,budget,start)
    status('complete_four_body_force_audit')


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
