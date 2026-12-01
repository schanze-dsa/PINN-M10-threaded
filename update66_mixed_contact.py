"""Evaluate an M10 mixed pressure/displacement trial at its actual configuration."""
import multiprocessing as mp
import time

import numpy as np
from scipy import sparse

from atomic_status import write_json_atomic
from increment_configuration import configuration_coordinates
from increment_contact_replay import replay_contact
from increment_remote_configuration import RemoteConstraintConfiguration
from material_force_remap import remap_material_forces
from m10_saved_field_physics import cone_inequality, dissipation_inequality
from native_contact_low_stress_bounds import aggregate_source_stiffness_hypothesis


def current_traction(pressure_N, area, gap, slip, old, augmentation, controls):
    """Eliminate friction using trial pressure and the original accepted history."""
    return pressure_traction(pressure_N / area, gap, slip, old, augmentation, controls)


def pressure_traction(pressure_MPa, gap, slip, old, augmentation, controls):
    """Use the current traction coefficient directly before weak integration."""
    open_contact = augmentation - controls['kn'] * gap <= 0
    q = np.column_stack([np.where(open_contact, 0., pressure_MPa), np.zeros_like(slip)])
    if np.any(q[:, 0] < 0):
        raise ValueError('tensile closed trial')
    initial = replay_contact(q, gap, slip, old, **controls, normal_multiplier_history=augmentation)
    q[:, 1:] = initial['law_MPa']
    final = replay_contact(q, gap, slip, old, **controls, normal_multiplier_history=augmentation)
    return q, final


def row_map(row, *, pressure_coordinates=False):
    """Compute three current load columns with the unmodified weak integration."""
    import build_current_material_projection_20261030 as stars
    from recorded_material_complex import values as material_values
    from recorded_weak_traction import RecordedWeakTraction
    from weak_traction_complex import values as weak_values

    op, xs, xt, sn, tn, _, _ = stars.local_problem(row)
    slip, area, frames = material_values(op, xs[None], xt[None], return_frames=True)
    traction = RecordedWeakTraction(xs, op.faces, xt, op.targets, op.pairs,
                                    order=6, output_nodes=op.nodes)
    if pressure_coordinates:
        from current_pressure_complex import pressure_action
        weak_values = pressure_action
    columns, force_area = weak_values(traction, np.broadcast_to(xs, (3, *xs.shape)),
                                     np.broadcast_to(xt, (3, *xt.shape)), np.eye(3)[:, None, :])
    np.testing.assert_allclose(force_area[:, 0], area[0, 0], rtol=1e-9, atol=1e-18)
    return row, sn, tn, slip[0, 0], area[0, 0], frames['old'][0], frames['current'][0, 0], columns


def pressure_row_map(row):
    return row_map(row, pressure_coordinates=True)


def body_equations(context, boundary, meshes, springs, candidate, internal, forces):
    equations = {}
    report = {}
    for b, mesh in meshes.items():
        u = candidate[f'body{b}_u']
        residual = internal[b] + springs[b] @ u.ravel() - forces[b]
        if b == 3:
            ix = np.searchsorted(mesh['node_ids'], boundary['remote_node_ids'])
            xr = boundary['remote_points'] + u[ix]
            remote = RemoteConstraintConfiguration(context, boundary, mesh)
            dofs = (3 * ix[:, None] + np.arange(3)).ravel()
            J = remote.jacobian(xr)
            rho = -np.linalg.solve(J @ J.T, J @ residual[dofs])
            residual[dofs] += J.T @ rho
            report['remote_constraint_error'] = remote.residual(xr).tolist()
        residual[mesh['fixed_dofs']] = 0.
        equations[b] = residual
    return equations, report


class CurrentTrial:
    """Re-search, reintegrate and evaluate one same-load residual from raw fields."""
    def __init__(self, project, root, context, candidate, *, workers=4):
        import json
        from audit_joint_local_proposal_20261102 import PAIRS

        self.project, self.root, self.context, self.workers = project, root, context, workers
        with np.load(project/'model_inputs/nodes.npz') as nodes:
            self.ids, self.reference = nodes['node_ids'], nodes['coordinates_mm']
        self.meshes, self.springs, self.maps = {}, {}, {}
        for b in context.body_ids:
            with np.load(root/f'body_{b}/mesh.npz') as data:
                self.meshes[b] = dict(data)
            self.springs[b] = sparse.load_npz(root/f'body_{b}/Ks.npz')
            self.maps[b] = {int(v): i for i, v in enumerate(
                np.searchsorted(self.ids, self.meshes[b]['node_ids']))}
        with np.load(project/'model_inputs/boundary_inputs.npz') as raw:
            self.boundary = dict(raw)
        self.pairs = []
        controls = json.loads((project/'own_full_pair_controls_20261031_01/predictions_before_native_table_read.json').read_text())
        for cid, sblock, tblock, sb, tb in PAIRS:
            sf, tf = [np.searchsorted(self.ids, np.load(project/'model_inputs'/f'element_block_{n:02}.npy')[:, 5:9])
                      for n in (sblock, tblock)]
            with np.load(project/'contact_sampling_20261029_v2/train'/f'pair_{cid}_0.npz') as raw:
                pinball = float(raw['pinball'])
            with np.load(project/'own_full_pair_controls_20261031_01'/f'pair{cid}_input_geometry.npz') as raw:
                under = raw['underlying_cell_indices']
            prediction = next(v for v in controls['predictions'] if v['pair'] == cid)
            self.pairs.append((cid, sb, tb, sf, tf, pinball, under, prediction))
        self.old, _ = configuration_coordinates(self.ids, self.reference, self.meshes, candidate, context)
        self.keys, self.inventory = candidate['contact_keys'], candidate['original_contact_keys']

    def evaluate(self, candidate, pressure_N, folder, *, pressure_coordinates=False,
                 input_keys=None, verified_support=None, save_bulk_tangent=False,
                 normal_from_gap=False, bulk_archive=None, fast_bulk_residual=False,
                 record_pair_forces=False):
        from audit_current_projected_geometry import evaluate_pair
        from audit_joint_local_proposal_20261102 import worker_init

        t0 = time.monotonic()
        self.context.verify_parent_unchanged()
        folder.mkdir(exist_ok=False)
        if normal_from_gap and not pressure_coordinates:
            raise ValueError('Law pressure requires current pressure coordinates')
        if bulk_archive is not None:
            from increment_configuration import require_increment_identity
            from pathlib import Path
            import hashlib
            import json
            bulk_archive = Path(bulk_archive)
            manifest = json.loads((bulk_archive/'contract.json').read_text())
            require_increment_identity(self.context,manifest)
            if hashlib.sha256((bulk_archive/'candidate.npz').read_bytes()).hexdigest()!=manifest['candidate_sha256']:
                raise ValueError('Cached bulk candidate changed')
            with np.load(bulk_archive/'candidate.npz') as ref:
                for b in self.meshes:
                    np.testing.assert_array_equal(ref[f'body{b}_u'],candidate[f'body{b}_u'])
        _, x = configuration_coordinates(self.ids, self.reference, self.meshes, candidate, self.context)
        input_keys = self.keys if input_keys is None else np.asarray(input_keys)
        if np.shape(pressure_N) != (len(input_keys),) or not np.isfinite(pressure_N).all():
            raise ValueError('Finite pressure data for the supplied material keys required')
        label = 'pressure_MPa' if pressure_coordinates else 'pressure_N'
        np.savez_compressed(folder/'trial_input.npz', **{label:pressure_N}, keys=input_keys,
                           **{f'body{b}_u': candidate[f'body{b}_u'] for b in self.meshes})

        def status(stage, **details):
            write_json_atomic(folder/'status.json', dict(stage=stage, elapsed_s=time.monotonic()-t0, **details))

        geometries = {}
        for cid, sb, tb, sf, tf, pinball, _, _ in self.pairs:
            sn, si = np.unique(sf, return_inverse=True)
            tn, ti = np.unique(tf, return_inverse=True)
            num, area, meta = evaluate_pair(x[sn], si.reshape(sf.shape), x[tn], ti.reshape(tf.shape), pinball,
                                           lambda n, total, fails: status('research', pair=cid, done=n,
                                                                         total=total, failures=fails))
            nodes = sn[area > 0]
            keys = np.column_stack([np.full(len(nodes), cid), self.ids[nodes]])
            use = input_keys[:, 0] == cid
            mapped, event = remap_material_forces(input_keys[use], np.column_stack(
                [pressure_N[use], np.zeros((use.sum(), 2))]), keys, self.inventory[self.inventory[:, 0] == cid])
            np.savez_compressed(folder/f'pair{cid}_geometry.npz', keys=keys, all_source_nodes=self.ids[sn],
                               area=area, numerator=num, pieces=meta['overlap_pieces'])
            status('research_checked', pair=cid, **event)
            if meta['failures']:
                raise ValueError(f'Current quadrature failed for pair {cid}')
            changed = event['lost_supported_keys'] or event['new_supported_keys']
            if verified_support is not None:
                if not pressure_coordinates or not np.array_equal(keys[:,1], verified_support[cid]):
                    return dict(requires_support_relinearization=True, pair=cid, event=event,
                                elapsed_s=time.monotonic()-t0)
            elif changed:
                return dict(requires_support_relinearization=True, pair=cid, event=event,
                            elapsed_s=time.monotonic()-t0)
            if changed:
                event['lost_nonzero_input_pressure_keys'] = event.pop('loaded_lost_keys')
                event['new_chart_weak_load_from_lost_keys_N'] = 0.
                write_json_atomic(folder/f'pair{cid}_support_event.json',event)
            else:
                np.testing.assert_array_equal(keys, input_keys[use])
            if event['new_supported_keys']:
                new = set(map(tuple,event['new_supported_keys']))
                mapped[[tuple(k) in new for k in keys],0] = np.nan
            geometries[cid] = sn, nodes, keys, num[area > 0]/area[area > 0], area[area > 0], mapped[:, 0], meta
        internal, stress = {}, {}
        for b, mesh in self.meshes.items():
            conn = mesh['connectivity']
            u = candidate[f'body{b}_u']
            force = np.zeros_like(u)
            stress[b] = np.empty((len(conn), 3, 3))
            if bulk_archive is not None:
                hashes = json.loads((bulk_archive/f'body_{b}/chunk_hashes.json').read_text())
            def chunks():
                batch = 512 if fast_bulk_residual and not save_bulk_tangent and bulk_archive is None else 128
                for first in range(0, len(conn), batch):
                    last = min(first+batch, len(conn))
                    if bulk_archive is not None:
                        name = f'chunk_{first:06d}_{last:06d}.npz'
                        file = bulk_archive/f'body_{b}'/name
                        if hashlib.sha256(file.read_bytes()).hexdigest()!=hashes[name]:
                            raise ValueError('Cached same-state element record changed')
                        with np.load(file) as cache:
                            field = dict(force=cache['element_force_N'],stress=cache['stress_Cauchy_MPa'],
                                         tangent=cache['tangent'])
                    elif fast_bulk_residual and not save_bulk_tangent:
                        from update66_bulk_force import evaluate_context_chunk
                        field = evaluate_context_chunk(self.context,b,mesh['X'],conn,u,first,last)
                    else:
                        field = self.context.evaluate_bulk_chunk(b, mesh['X'], conn, u, first, last)
                    stress[b][first:last] = field['stress'].mean(1)
                    if last % 2048 == 0 or last == len(conn):
                        status('bulk', body=b, done=last, total=len(conn))
                    yield first,last,dict(element_force_N=field['force'],tangent=field.get('tangent'))
            if save_bulk_tangent:
                from assemble_audited_bulk_tangent import assemble_element_chunks
                tangent, force = assemble_element_chunks(conn,len(u),chunks())
                sparse.save_npz(folder/f'body{b}_bulk_tangent.npz',tangent)
            else:
                for first,last,field in chunks():
                    np.add.at(force,conn[first:last].ravel(),field['element_force_N'].reshape(-1,3))
            internal[b] = force.ravel()
        if normal_from_gap:
            np.savez_compressed(folder/'internal_forces.npz',**{f'body{b}_internal_force_N':v for b,v in internal.items()})
        forces = {b: np.zeros(m['X'].size) for b, m in self.meshes.items()}
        contacts = {}
        pair_forces = {}
        for cid, sb, tb, sf, tf, _, under, prediction in self.pairs:
            if record_pair_forces:
                for b in (sb,tb):
                    pair_forces[f'body{b}_pair{cid}_N'] = np.zeros_like(forces[b])
            sn, nodes, keys, gap, area, p_n, meta = geometries[cid]
            pieces = {i: [] for i in range(len(sf))}
            for i, j, coverage in meta['overlap_pieces']:
                if coverage > 0:
                    pieces[int(i)].append(int(j))
            adj = {int(node): [] for node in sn}
            for i, face in enumerate(sf):
                for node in face:
                    adj[int(node)].append(i)
            work = dict(X=x, X0=self.old, ids=self.ids, sf=sf, tf=tf, nodes=nodes, pieces=pieces,
                        adj=adj, bi=self.maps, source_body=sb, target_body=tb)
            with mp.get_context('spawn').Pool(self.workers, initializer=worker_init, initargs=(work,)) as pool:
                rows = []
                worker = pressure_row_map if pressure_coordinates else row_map
                for row in pool.imap(worker, range(len(nodes)), chunksize=8):
                    rows.append(row)
                    if len(rows) % 128 == 0 or len(rows) == len(nodes):
                        status('material_and_weak_force', pair=cid, done=len(rows), total=len(nodes))
            slip, area_check, before, after = [np.array([row[i] for row in rows]) for i in range(3, 7)]
            np.testing.assert_allclose(area_check, area, rtol=1e-7, atol=1e-16)
            limits = aggregate_source_stiffness_hypothesis(source_stresses=stress[sb][under], E=200000.,
                fkn=1., ftol=.1, pair_depth=prediction['depth'], contact_length=prediction['length'], mu=.15, fkt=0.)
            controls = dict(mu=.15, kn=limits['normal_stiffness_hypothesis'],
                            kt_floor=limits['tangential_lower_bound'], slto=prediction['own_SLTO'])
            augmentation = self.context.normal_history(keys)
            law_p = np.maximum(augmentation-controls['kn']*gap,0.)
            p_n = law_p if normal_from_gap else np.where(np.isnan(p_n),law_p,p_n)
            active = (augmentation - controls['kn']*gap > 0) & (p_n > 0)
            prior = self.context.contact_prior(keys, before, after, active, allow_trial_support_history=True)
            old = prior['prior_elastic_local_mm']
            if pressure_coordinates:
                q, law = pressure_traction(p_n,gap,slip,old,augmentation,controls)
            else:
                q, law = current_traction(p_n, area_check, gap, slip, old, augmentation, controls)
            lam = area_check[:, None]*q
            for (i, source, target, _, _, _, _, columns), coefficients in zip(rows,q if pressure_coordinates else lam):
                loads = np.einsum('k,kij->ij', coefficients, columns)
                for b, indices, values in ((sb, source, loads[:len(source)]), (tb, target, loads[len(source):])):
                    dofs = (3*np.array([self.maps[b][int(v)] for v in indices])[:, None] + np.arange(3)).ravel()
                    np.add.at(forces[b], dofs, values.ravel())
                    if record_pair_forces:
                        np.add.at(pair_forces[f'body{b}_pair{cid}_N'], dofs, values.ravel())
            path = folder/f'pair{cid}_field.npz'
            np.savez_compressed(path, keys=keys, gap=gap, slip=slip, area=area_check, q=q,
                                multipliers_N=lam, augmentation=augmentation, old=old, kn=controls['kn'],
                                kt_floor=controls['kt_floor'], slto=controls['slto'],
                                active_law=augmentation-controls['kn']*gap>0, **law)
            weights = area_check/area_check.sum()
            normal_ref = q[:, 0]-law['normal_residual_MPa']
            normal_rms = np.sqrt(weights @ law['normal_residual_MPa']**2)
            norm = max(np.sqrt(weights @ normal_ref**2), np.finfo(float).tiny)
            d = dissipation_inequality(q, slip, old, law['candidate_elastic_local_mm'],
                                       law['plastic_increment_mm'], law['physical_dissipation_MPa_mm'])
            contacts[cid] = dict(normal_rms_MPa=float(normal_rms), normal_rms_relative=float(normal_rms/norm),
                active=int(active.sum()), open_with_pressure=int(np.count_nonzero((gap>0)&(q[:, 0]>0))),
                max_penetration_mm=float(np.maximum(-gap, 0.).max()),
                slipping=int(np.count_nonzero(np.linalg.norm(law['plastic_increment_mm'], axis=1)>1e-14)),
                friction_rms_MPa=float(np.sqrt(weights @ np.sum(law['friction_residual_MPa']**2, axis=1))),
                cone=cone_inequality(q, mu=.15), dissipation=d, trial_history_events=prior['events'])
        equations, remote = body_equations(self.context, self.boundary, self.meshes, self.springs, candidate, internal, forces)
        body = {b: float(np.linalg.norm(eq)/max(np.linalg.norm(forces[b]), 1e-20)) for b, eq in equations.items()}
        np.savez_compressed(folder/'body_residuals.npz', **{f'body{b}_equation_N': eq for b, eq in equations.items()},
                           **{f'body{b}_contact_force_N': f for b, f in forces.items()})
        if record_pair_forces:
            np.savez_compressed(folder/'pair_nodal_forces.npz', **pair_forces)
        self.context.verify_parent_unchanged()
        return dict(contacts=contacts, body_relative=body, elapsed_s=time.monotonic()-t0, **remote)
