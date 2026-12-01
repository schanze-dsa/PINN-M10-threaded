"""Compare the archived UPDATE66 candidate with same-displacement native results."""
import argparse
import json
from pathlib import Path

import numpy as np

from atomic_status import write_json_atomic
from audit_joint_local_proposal_20261102 import PAIRS
from diagnose_update66_fixed_contact_20261113 import digest, read_npz
from native_force_frame_diagnostic import reference_tangent_current_normal
from surface_projection_geometry import SIGNS


def norm(values):
    return float(np.linalg.norm(values))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def node_rows(inventory, nodes):
    rows = np.searchsorted(inventory, nodes)
    if np.any(rows == len(inventory)) or not np.array_equal(inventory[rows], nodes):
        raise ValueError('Node is missing from the physical inventory')
    return rows


def partition(raw, records):
    """Read exclusive nodes from reactions and shared source nodes from FSUM."""
    count = np.zeros(len(raw), dtype=int)
    for ids, force, _ in records:
        if len(np.unique(ids)) != len(ids) or force.shape != (len(ids), 3):
            raise ValueError('Invalid native pair force inventory')
        count[ids] += 1
    loads = []
    for ids, force, side in records:
        shared = count[ids] > 1
        if np.any(shared) and side != 'source':
            raise ValueError('Native FSUM cannot split overlapping target loads')
        load = raw[ids].copy()
        load[shared] = force[shared]
        loads.append(load)
    return loads


def corner_counts(index, status, nnodes):
    if np.any((status < 0) | (status > 3) | (status != np.rint(status))):
        raise ValueError('Invalid native STAT or OLDST')
    counts = np.zeros((nnodes, 4), dtype=int)
    np.add.at(counts, (index, status.astype(int)), 1)
    return counts


def comparison_basis(coords, faces):
    """Common geometric axes for visualization, including collapsed target Q4s."""
    vertices = coords[faces]
    normal = np.zeros_like(coords)
    edge = np.zeros_like(coords)
    facet_normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    facet_normal += np.cross(vertices[:, 2] - vertices[:, 0], vertices[:, 3] - vertices[:, 0])
    for corner, (u, v) in enumerate(SIGNS):
        d_r = np.einsum('k,nki->ni', .25*SIGNS[:, 0]*(1 + v*SIGNS[:, 1]), vertices)
        d_s = np.einsum('k,nki->ni', .25*SIGNS[:, 1]*(1 + u*SIGNS[:, 0]), vertices)
        n = np.cross(d_r, d_s)
        collapsed = np.linalg.norm(n, axis=1) <= 1e-14
        n[collapsed] = facet_normal[collapsed]
        lengths = np.linalg.norm(n, axis=1)
        good = lengths > 1e-14
        np.add.at(normal, faces[good, corner], n[good]/lengths[good, None])
        for tangent in (d_r, d_s):
            good = np.linalg.norm(tangent, axis=1) > 1e-14
            ids, first = np.unique(faces[good, corner], return_index=True)
            empty = np.linalg.norm(edge[ids], axis=1) <= 1e-14
            edge[ids[empty]] = tangent[good][first[empty]]
    length = np.linalg.norm(normal, axis=1)
    if np.any(length <= 1e-14):
        raise ValueError('Comparison surface has an undefined normal')
    normal /= length[:, None]
    edge -= np.sum(edge*normal, axis=1)[:, None]*normal
    length = np.linalg.norm(edge, axis=1)
    if np.any(length <= 1e-14):
        raise ValueError('Comparison surface has an undefined tangent')
    edge /= length[:, None]
    return np.stack((normal, edge, np.cross(normal, edge)), axis=1)


def table(path, fields):
    names, columns = [], []
    for name, values in fields.items():
        values = np.asarray(values)
        values = values.reshape(len(values), -1) if values.size else values.reshape(0, 1)
        for j, column in enumerate(values.T):
            names.append(name if values.shape[1] == 1 else f'{name}_{j + 1}')
            columns.append(column)
    np.savetxt(path, np.column_stack(columns), fmt='%.17g', delimiter=',',
               header=','.join(names), comments='')


def range_or_none(values):
    return [float(values.min()), float(values.max())] if values.size else None


def archived_pair_loads(folder, contact, bodies, sizes):
    forces = {b: np.zeros((sizes[b], 3)) for b in bodies}
    alternative_delta = {b: np.zeros_like(force) for b, force in forces.items()}
    frames = contact['current_tangent_frame']
    frames = np.concatenate((np.cross(frames[:, 0], frames[:, 1])[:, None], frames), axis=1)
    old = contact['old_tangent_frame']
    old = np.concatenate((np.cross(old[:, 0], old[:, 1])[:, None], old), axis=1)
    alternative = reference_tangent_current_normal(old, frames[:, 0])
    q = contact['coefficient_MPa']
    traction = np.einsum('ni,nij->nj', q, frames)
    delta = np.einsum('ni,nij->nj', q, alternative-frames)
    weight_sum = np.full((len(traction), len(bodies)), np.nan)
    for filename, sha in read_json(folder/'row_hashes.json').items():
        if digest(folder/filename) != sha:
            raise ValueError(f'Changed contact force row {filename}')
        row = read_npz(folder/filename)
        i = int(row['row'])
        if row['node_id'] != contact['node_ids'][i]:
            raise ValueError(f'Wrong row-to-node map for {filename}')
        t = traction[i]
        for j, body in enumerate(bodies):
            dofs, values = row[f'dofs{body}'], row[f'force{body}']
            np.add.at(forces[body].ravel(), dofs, values)
            if t@t:
                blocks = values.reshape(-1, 3)
                weights = blocks@t/(t@t)
                np.testing.assert_allclose(weights[:, None]*t, blocks, rtol=1e-9, atol=1e-13)
                weight_sum[i, j] = weights.sum()
                np.add.at(alternative_delta[body].ravel(), dofs, (weights[:, None]*delta[i]).ravel())
            elif np.any(values):
                raise ValueError('Zero-traction row has nonzero weak force')
    return forces, weight_sum, alternative_delta


def state_tables(run, out, previous, parent, cid, weights, source_diff, source_native):
    slot = read_npz(run/f'native_slots_report/pair{cid}_all_slots.npz')
    extra = read_npz(out/f'pair{cid}_extra_slots.npz')
    field = read_npz(run/f'trial/pair{cid}_field.npz')
    raw = read_npz(run/f'independent_full_node_audit/pair{cid}/contact_raw.npz')
    ids = slot['node_ids']
    rows = node_rows(ids, field['keys'][:, 1])
    np.testing.assert_array_equal(raw['node_ids'], ids[rows])
    np.testing.assert_array_equal(slot['facet_element_ids'], extra['element_ids'])
    corner_ids = slot['facet_corner_node_ids']
    corners = node_rows(ids, corner_ids)
    stat1, stat2 = (slot[f'native_step{s}_status'] for s in (1, 2))
    counts = corner_counts(corners, stat2, len(ids))
    own_closed = slot['own_pressure_MPa'] > 0
    native_closed = counts[:, 2:].sum(axis=1) > 0
    np.testing.assert_array_equal(native_closed, slot['native_step2_node_any_closed'])
    parent_index = {tuple(key): j for j, key in enumerate(parent['contact_keys'])}
    parent_rows = np.array([parent_index[(cid, node)] for node in ids])
    np.testing.assert_array_equal(field['augmentation'],
                                  parent['normal_augmented_multiplier_MPa'][parent_rows[rows]])
    np.testing.assert_allclose(field['q'][:, 0], slot['own_pressure_MPa'][rows],
                               atol=0, rtol=4*np.finfo(float).eps)
    np.testing.assert_allclose(field['old'], raw['prior_elastic_local_mm'], atol=1e-15, rtol=1e-12)
    focus = np.zeros(len(ids), dtype=bool)
    if cid == 7:
        prior = read_npz(previous/'trial/pair7_field.npz')
        old_sliding = prior['keys'][np.linalg.norm(prior['plastic_increment_mm'], axis=1) > 1e-14, 1]
        focus[rows] = (np.isin(ids[rows], old_sliding)
                       & (np.linalg.norm(field['plastic_increment_mm'], axis=1) <= 1e-14))
        if np.count_nonzero(focus) != 45:
            raise ValueError('Pair7 focal inventory differs from the selected event')
    nodes = dict(node_id=ids, own_supported=slot['own_supported'], own_closed=own_closed,
                 native_any_closed=native_closed, native_STAT_0_1_2_3_count=counts,
                 pair7_solver_slide_to_stick=focus,
                 own_parent_supported=parent['contact_supported'][parent_rows],
                 own_parent_active=parent['contact_active'][parent_rows],
                 own_parent_elastic_global_mm=parent['contact_elastic_slip'][parent_rows],
                 own_parent_aug_MPa=parent['normal_augmented_multiplier_MPa'][parent_rows],
                 native_force_XYZ_N=source_native, difference_XYZ_N=source_diff)
    for name, values in {
        'own_gap_mm': field['gap'], 'own_active_law': field['active_law'],
        'own_KN_MPa_per_mm': np.broadcast_to(field['kn'], len(rows)),
        'own_KT_MPa_per_mm': field['kt_MPa_per_mm'],
        'own_projected_area_mm2': field['area'], 'own_weight_sum_source_target_mm2': weights,
        'own_N_T1_T2_MPa': field['q'], 'own_relative_slip_mm': field['slip'],
        'own_old_tangent_XYZ': raw['old_tangent_frame'].reshape(-1, 6),
        'own_current_tangent_XYZ': raw['current_tangent_frame'].reshape(-1, 6),
        'own_prior_elastic_local_mm': raw['prior_elastic_local_mm'],
        'own_elastic_local_mm': raw['candidate_elastic_local_mm'],
        'own_plastic_increment_mm': raw['plastic_increment_mm'],
        'own_dissipation_MPa_mm': raw['physical_dissipation_MPa_mm'],
    }.items():
        arr = np.full((len(ids), *values.shape[1:]), np.nan)
        arr[rows] = values
        nodes[name] = arr
    table(out/f'pair{cid}_source_states.csv', nodes)
    different = own_closed != native_closed
    if np.any(different):
        table(out/f'pair{cid}_closure_disagreements.csv', {k: v[different] for k, v in nodes.items()})
    if focus.any():
        table(out/'pair7_transition_45_nodes.csv', {k: v[focus] for k, v in nodes.items()})
    slots = dict(element_id=np.repeat(extra['element_ids'], 4), corner=np.tile(np.arange(1, 5), len(corners)),
                 source_node_id=corner_ids.ravel(), own_supported=slot['own_supported'][corners].ravel(),
                 candidate_source_state_diff=different[corners].ravel(), pair7_solver_slide_to_stick=focus[corners].ravel())
    for step in (1, 2):
        prefix = f'native_step{step}_'
        slots.update({k: v.ravel() for k, v in slot.items() if k.startswith(prefix) and v.ndim == 2})
        for name in ('ggeom', 'gstart', 'slideR', 'slideS', 'absR', 'absS'):
            slots[prefix+name] = extra[f'{name}_{step}'].ravel()
        slots[prefix+'CAREA_element_mm2'] = np.repeat(extra[f'Carea_element_{step}_mm2'], 4)
        slots[prefix+'apparent_P_minus_KN_PENE_MPa'] = (
            slot[prefix+'pressure'] - slot[prefix+'KN']*slot[prefix+'penetration']).ravel()
    table(out/f'pair{cid}_native_slots.csv', slots)
    if focus.any():
        table(out/'pair7_transition_45_native_slots.csv', {k: v[focus[corners].ravel()] for k, v in slots.items()})
    native_only = native_closed & ~own_closed
    own_only = own_closed & ~native_closed
    closed_disagreements = native_only[corners] & (stat2 >= 2)
    reported = stat2 >= 2
    shear = np.hypot(slot['native_step2_tau_R'], slot['native_step2_tau_S'])
    kt = slot['native_step2_KT']
    elastic_defined = reported & (kt > 0)
    return dict(
        source_nodes=len(ids), own_closed=int(own_closed.sum()), native_any_closed=int(native_closed.sum()),
        native_only=int(native_only.sum()), own_only=int(own_only.sum()),
        native_only_outside_support=int((native_only & ~slot['own_supported']).sum()),
        native_only_with_support=int((native_only & slot['own_supported']).sum()),
        native_closed_disagreement_GGAP_mm=range_or_none(extra['ggeom_2'][closed_disagreements]),
        native_closed_disagreement_PRES_MPa=range_or_none(slot['native_step2_pressure'][closed_disagreements]),
        own_only_gap_mm=range_or_none(nodes['own_gap_mm'][own_only]),
        own_only_pressure_MPa=range_or_none(slot['own_pressure_MPa'][own_only]),
        native_mixed_open_closed_nodes=int(np.count_nonzero((counts[:, :2].sum(axis=1) > 0) & native_closed)),
        native_mixed_stick_slip_nodes=int(np.count_nonzero((counts[:, 2] > 0) & (counts[:, 3] > 0))),
        native_status_counts=counts.sum(axis=0).tolist(), native_STAT_changes_step1_to_2=int(np.count_nonzero(stat1 != stat2)),
        observed_mu=range_or_none(slot['native_step2_MU'][stat2 >= 2]),
        parent_max_elastic_norm_mm=float(np.linalg.norm(parent['contact_elastic_slip'][parent_rows],axis=1).max()),
        native_tau_norm_div_KT_minus_ELSI_range_mm=range_or_none(
            shear[elastic_defined]/kt[elastic_defined] - slot['native_step2_elastic_slip'][elastic_defined]),
        native_step1_FDDIS_range=range_or_none(slot['native_step1_FDDIS'].ravel()),
        native_step2_FDDIS_range=range_or_none(slot['native_step2_FDDIS'].ravel()),
        apparent_multiplier_range_MPa=range_or_none(
            slots['native_step2_apparent_P_minus_KN_PENE_MPa'][stat2.ravel() >= 2]),
        own_projected_support_area_mm2=float(field['area'].sum()),
        native_element_CAREA_sum_mm2=float(extra['Carea_element_2_mm2'].sum()),
        source_force_difference_native_only_N=norm(source_diff[native_only]),
        source_force_difference_own_only_N=norm(source_diff[own_only]),
        source_force_difference_on_focus_nodes_N=norm(source_diff[focus]),
        focus_nodes=int(focus.sum()), native_focus_corner_counts=counts[focus].sum(axis=0).tolist(),
        native_focus_nodes_with_any_sliding=int(np.count_nonzero(counts[focus, 2])),
        native_focus_nodes_without_closed_corners=int(np.count_nonzero(counts[focus, 2:].sum(axis=1) == 0)),
        native_focus_max_PLSI_mm=float(slot['native_step2_plastic_slip'][focus[corners]].max(initial=0.)))


def run(trial, out, previous, store):
    here = Path(__file__).resolve().parent
    source = trial/'last_current_candidate.npz'
    prior_candidate = previous/'last_current_candidate.npz'
    head_file = store/'HEAD.json'
    head = read_json(head_file)
    parent_dir = store/'states'/head['id']
    parent_file = parent_dir/'state.npz'
    parent_manifest = parent_dir/'manifest.json'
    archive = out/'contract.json'
    independent = trial/'independent_full_node_audit'
    force_report = trial/'native_force/summary.json'
    slot_report = trial/'native_slots_report/summary.json'
    files = [source, prior_candidate, head_file, parent_file, parent_manifest, archive,
             force_report, slot_report, independent/'summary.json', independent/'gates.json',
             independent/'candidate.npz', trial/'native/patch.inp', Path(__file__)]
    sha = digest(source)
    if digest(independent/'candidate.npz') != sha:
        raise ValueError('Independent recomputation used another candidate')
    for file in (archive, force_report, slot_report, independent/'summary.json'):
        if read_json(file)['candidate_sha256'] != sha:
            raise ValueError(f'Candidate mismatch in {file}')
    if head['angle_deg'] != 0 or read_json(parent_manifest)['state_sha256'] != digest(parent_file):
        raise ValueError('Invalid reference parent')
    candidate, prior, parent = map(read_npz, (source, prior_candidate, parent_file))
    if candidate['parameters'].shape != (5401,) or int(candidate['accepted_steps']) != 0:
        raise ValueError('Unexpected candidate acceptance or parameter shape')
    if candidate['parameters'].tobytes() != prior['parameters'].tobytes():
        raise ValueError('PINN parameters differ from the preceding candidate')

    by_body = {b: {} for b in range(1, 5)}
    raw1, raw2, positions = {}, {}, {}
    for b in by_body:
        path = trial/f'native_force/body{b}_step1_raw.npz'
        path2 = trial/f'native_force/body{b}_step2_raw.npz'
        mesh_file = store.parent/f'body_{b}/mesh.npz'
        files.extend((path, path2, mesh_file))
        raw1[b], raw2[b], mesh = map(read_npz, (path, path2, mesh_file))
        np.testing.assert_array_equal(raw1[b]['node_ids'], mesh['node_ids'])
        positions[b] = mesh['X'] + candidate[f'body{b}_u']
        np.testing.assert_array_equal(raw1[b]['node_ids'], raw2[b]['node_ids'])
        np.testing.assert_array_equal(raw1[b]['own_contact_N'], raw2[b]['own_contact_N'])
        np.testing.assert_allclose(raw1[b]['native_contact_N'], raw2[b]['native_contact_N'], atol=1e-14, rtol=1e-10)
    summaries, pair_weights = {}, {}
    for cid, sblock, tblock, sb, tb in PAIRS:
        folder = independent/f'pair{cid}'
        native_file = out/f'pair{cid}_contact_forces.npz'
        files.extend((native_file, folder/'contact_raw.npz', folder/'row_hashes.json',
                      out/f'pair{cid}_extra_slots.npz', trial/f'trial/pair{cid}_field.npz',
                      trial/f'native_slots_report/pair{cid}_all_slots.npz'))
        contact, native = map(read_npz, (folder/'contact_raw.npz', native_file))
        sizes = {b: len(raw1[b]['node_ids']) for b in (sb, tb)}
        own, weights, alternative = archived_pair_loads(folder, contact, (sb, tb), sizes)
        pair_weights[cid] = weights
        summaries[cid] = {}
        for side, body, block in (('source', sb, sblock), ('target', tb, tblock)):
            ids = native[f'{side}_node_ids']
            faces_file = here/f'model_inputs/element_block_{block:02d}.npy'
            files.append(faces_file)
            faces = np.load(faces_file)[:, 5:9]
            np.testing.assert_array_equal(ids, np.unique(faces))
            idx = node_rows(raw1[body]['node_ids'], ids)
            coords = positions[body][idx]
            local = comparison_basis(coords, node_rows(ids, faces))
            other = np.ones(sizes[body], dtype=bool)
            other[idx] = False
            if norm(own[body][other]) > 1e-12:
                raise ValueError('Own pair has nonzero force outside its declared side')
            by_body[body][cid] = (idx, native[f'{side}_force_N'], side, own[body][idx],
                                  local, alternative[body][idx])

    bodies, resultants = {}, {cid: [] for cid in summaries}
    for b, pairs in by_body.items():
        first = raw1[b]
        raw_force = first['native_contact_N']
        native_loads = partition(raw_force, [data[:3] for data in pairs.values()])
        reconstructed, reconstructed_own = np.zeros_like(raw_force), np.zeros_like(raw_force)
        frame_delta = np.zeros_like(raw_force)
        full_error = first['own_contact_N'] - raw_force
        for (cid, data), native in zip(pairs.items(), native_loads):
            idx, fsum, side, own, frame, alt = data
            np.add.at(reconstructed, idx, native)
            np.add.at(reconstructed_own, idx, own)
            np.add.at(frame_delta, idx, alt)
            err = own - native
            exclusive = ~np.isin(idx, np.concatenate([item[0] for key, item in pairs.items() if key != cid]))
            fsum_error = norm((fsum-native)[exclusive])
            if side == 'source' and fsum_error > 1e-6*norm(native[exclusive]):
                raise ValueError(f'Native source FSUM fails reaction calibration for pair {cid}')
            own_local, native_local, error_local = (
                np.einsum('nij,nj->ni', frame, f) for f in (own, native, err))
            table(out/f'pair{cid}_{side}_node_forces.csv',
                  dict(node_id=first['node_ids'][idx], own_XYZ_N=own, native_XYZ_N=native,
                       difference_XYZ_N=err, native_raw_FSUM_XYZ_N=fsum,
                       shared_comparison_basis_N_T1_T2_XYZ=frame.reshape(-1, 9),
                       own_N_T1_T2_N=own_local, native_N_T1_T2_N=native_local,
                       difference_N_T1_T2_N=error_local, old_tangent_force_delta_XYZ_N=alt))
            resultants[cid].append((own.sum(axis=0), native.sum(axis=0)))
            only_this_pair = full_error.copy()
            np.add.at(only_this_pair, idx, alt)
            summaries[cid][side] = dict(
                body=b, nodes=len(idx), own_XYZ_resultant_N=own.sum(axis=0).tolist(),
                native_XYZ_resultant_N=native.sum(axis=0).tolist(),
                relative=norm(err)/norm(native), error_N=norm(err), denominator_N=norm(native),
                diff_XYZ_component_L2_N=np.linalg.norm(err, axis=0).tolist(),
                diff_N_T1_T2_component_L2_N=np.linalg.norm(error_local, axis=0).tolist(),
                native_FSUM_norm_N=norm(fsum),
                frame_only_counterfactual_side_error_N=norm(err+alt),
                frame_only_this_pair_counterfactual_relative_body=norm(only_this_pair)/norm(raw_force),
                global_body_error_squared_fraction=(norm(err)/norm(full_error))**2,
                fsum_difference_on_exclusive_nodes_N=fsum_error)
            if side == 'source':
                summaries[cid]['states'] = state_tables(
                    trial, out, previous, parent, cid, pair_weights[cid], err, native)
        np.testing.assert_allclose(reconstructed_own, first['own_contact_N'], atol=2e-12, rtol=1e-11)
        if norm(reconstructed - raw_force)/norm(raw_force) > 1e-6:
            raise ValueError('Native FSUM partition fails original force tolerance')
        both = [raw1[b], raw2[b]]
        bodies[b] = dict(relative_by_native_step=[
            norm(data['own_contact_N'] - data['native_contact_N'])/norm(data['native_contact_N'])
            for data in both], original_native_denominator_N=norm(raw_force),
            native_pair_reconstruction_relative=norm(reconstructed - raw_force)/norm(raw_force),
            original_error_N=norm(full_error),
            frame_only_counterfactual_relative=norm(full_error+frame_delta)/norm(raw_force))
    for cid, ((own_s, native_s), (own_t, native_t)) in resultants.items():
        summaries[cid]['own_two_sided_resultant_N'] = (own_s + own_t).tolist()
        summaries[cid]['native_two_sided_resultant_N'] = (native_s + native_t).tolist()
    maximum = max(max(row['relative_by_native_step']) for row in bodies.values())
    np.testing.assert_allclose(maximum, max(x['relative_contact_force_difference']
                                           for x in read_json(force_report)['bodies']), rtol=1e-12)
    evidence = {str(path): digest(path) for path in files}
    if evidence[str(head_file)] != digest(head_file) or read_json(head_file) != head:
        raise ValueError('The parent HEAD changed during the audit')
    write_json_atomic(out/'equivalence_summary.json', dict(
        candidate_sha256=sha, head=head, parent_state_sha256=evidence[str(parent_file)],
        pinning=dict(parameters=5401, byte_equal_preceding_candidate=True),
        original_global_node_force_max_relative=maximum, original_force_gate_passed=maximum <= 1e-6,
        own_full_node_bodies=read_json(independent/'summary.json')['bodies'],
        bodies=bodies, pairs=summaries, native_same_displacement_diagnostic=True,
        complete_native_history_verified=False, accepted_steps=0, evidence_sha256=evidence))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'out', 'previous', 'store'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.trial, args.out, args.previous, args.store)
