"""Replay frozen pair 9 overlap quadrature and audit native frame provenance."""
import argparse
import json
from pathlib import Path

import numpy as np

from atomic_status import write_json_atomic
from audit_update66_native_equivalence_20261117 import node_rows, norm, table
from check_m10_facet_force_frame_20261110 import face_basis
from check_m10_native_force_frame_20261110 import basis
from diagnose_update66_fixed_contact_20261113 import PROJECT, digest, read_npz
from native_force_frame_diagnostic import reference_tangent_current_normal
from projected_overlap import clip_polygon, cross2, inverse_shape
from surface_projection_geometry import SIGNS, _unit


def quadrature(source, target, ray, order):
    e1 = _unit(np.cross(np.eye(3)[np.argmin(abs(ray))], ray))
    plane = np.column_stack((e1, np.cross(ray, e1)))
    origin = source.mean(0)
    s, t = (source-origin)@plane, (target-origin)@plane
    polygon = clip_polygon(s, t)
    p, w = np.polynomial.legendre.leggauss(order)
    u, v = (x.ravel() for x in np.meshgrid((1+p)/2, (1+p)/2, indexing='ij'))
    product = np.outer(w, w).ravel()/4
    for i in range(1, len(polygon)-1):
        a, b, c = polygon[[0, i, i+1]]
        jac = abs(cross2(b-a, c-a))
        if jac < 1e-15:
            continue
        z = a+u[:, None]*(b-a)+((1-u)*v)[:, None]*(c-a)
        yield inverse_shape(s,z), inverse_shape(t,z), product*(1-u)*jac, jac, i-1


def point_frame(vertices, N):
    u, v = (N@SIGNS).T
    dr = (.25*SIGNS[:, 0]*(1+v[:, None]*SIGNS[:, 1]))@vertices
    ds = (.25*SIGNS[:, 1]*(1+u[:, None]*SIGNS[:, 0]))@vertices
    normal, tangent = _unit(np.cross(dr,ds)), _unit(dr)
    return np.stack((normal,tangent,np.cross(normal,tangent)), axis=1)


def coordinates(coefficients, frames):
    return np.einsum('qi,qij->qj', coefficients, frames)


def components(global_vectors, frames):
    return np.einsum('qij,qj->qi', frames, global_vectors)


def matrix(to_frame, from_frame):
    return to_frame@from_frame.transpose(0, 2, 1)


def frame_error(frame):
    return float(np.max(np.abs(matrix(frame,frame)-np.eye(3)))), float(np.min(np.linalg.det(frame)))


def native_corner_field(slot, step):
    pre = f'native_step{step}_'
    return np.stack((slot[pre+'pressure'], slot[pre+'tau_R'], slot[pre+'tau_S']), axis=-1)


def run(trial, comparison, out, root):
    candidate = trial/'last_current_candidate.npz'
    store = root/'joint_increment_state_store_20261102_v2'
    head_path = store/'HEAD.json'
    head = json.loads(head_path.read_text())
    manifest = store/'states'/head['id']/'manifest.json'
    parent_path = manifest.with_name('state.npz')
    previous = root/'update66_adaptive_spin_20261116_01/attempt_02/last_current_candidate.npz'
    post = out/'native_post_contract.json'
    prior_summary = comparison/'equivalence_summary.json'
    native_file = out/'native_element_step2.npz'
    slot_file = trial/'native_slots_report/pair9_all_slots.npz'
    raw = trial/'independent_full_node_audit/pair9/contact_raw.npz'
    geo_file = trial/'independent_full_node_audit/current_geometry_audit/pair9_raw.npz'
    force_csv = [comparison/f'pair9_{s}_node_forces.csv' for s in ('source','target')]
    force_body2 = trial/'native_force/body2_step1_raw.npz'
    blocks = [PROJECT/f'model_inputs/element_block_{b:02d}.npy' for b in (8,9)]
    meshes = [root/f'body_{b}/mesh.npz' for b in (3,2)]
    files = [candidate, head_path, parent_path, manifest, previous, post, prior_summary,native_file,
             slot_file,raw,geo_file,force_body2,*force_csv,*blocks,*meshes, Path(__file__),
             PROJECT/'projected_overlap.py',PROJECT/'surface_projection_geometry.py',
             PROJECT/'native_force_frame_diagnostic.py',PROJECT/'check_m10_facet_force_frame_20261110.py']
    hashes = {str(file): digest(file) for file in files}
    sha = hashes[str(candidate)]
    previous_audit = json.loads(prior_summary.read_text())
    for item in (post, prior_summary):
        if json.loads(item.read_text())['candidate_sha256'] != sha:
            raise ValueError('Not the benchmarked PAIR7_EVENT_REPAIR candidate')
    if sha != '250fdc1222440a57c4af6d97baa1549833377f7f6eb16f696abbc49345bbb731':
        raise ValueError('This audit is bound to the frozen 0.82464% candidate')
    if (head['angle_deg'] != 0 or head['generation'] != 0 or
            hashes[str(parent_path)] != json.loads(manifest.read_text())['state_sha256']):
        raise ValueError('Parent state verification failed')
    cand, parent = map(read_npz,(candidate,parent_path))
    if cand['parameters'].shape != (5401,) or cand['parameters'].tobytes() != read_npz(previous)['parameters'].tobytes():
        raise ValueError('PINN weight verification failed')

    archive, geo, slot, native = map(read_npz,(raw,geo_file,slot_file,native_file))
    source_block, target_block = [np.load(file) for file in blocks]
    np.testing.assert_array_equal(source_block[:,0], slot['facet_element_ids'])
    np.testing.assert_array_equal(source_block[:,0], native['element_ids'])
    np.testing.assert_array_equal(source_block[:,5:9], native['corner_node_ids'])
    np.testing.assert_array_equal(source_block[:,5:9], slot['facet_corner_node_ids'])
    source_ids,sidx = np.unique(source_block[:,5:9],return_inverse=True)
    target_ids,tidx = np.unique(target_block[:,5:9],return_inverse=True)
    source_faces,target_faces = sidx.reshape(-1,4),tidx.reshape(-1,4)
    source_mesh,target_mesh = map(read_npz,meshes)
    si,ti = node_rows(source_mesh['node_ids'],source_ids),node_rows(target_mesh['node_ids'],target_ids)
    S0 = source_mesh['X'][si]+parent['body3_u'][si]
    T0 = target_mesh['X'][ti]+parent['body2_u'][ti]
    S = source_mesh['X'][si]+cand['body3_u'][si]
    T = target_mesh['X'][ti]+cand['body2_u'][ti]
    current, old = basis(S,source_faces),basis(S0,source_faces)
    rays = _unit(current[source_faces,0].sum(1))
    supported = node_rows(source_ids, archive['node_ids'])
    np.testing.assert_array_equal(source_ids,geo['source_node_ids'])
    np.testing.assert_allclose(current[supported,1:],archive['current_tangent_frame'],rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(old[supported,1:],archive['old_tangent_frame'],rtol=1e-12,atol=1e-13)
    q = np.zeros_like(S)
    q[supported] = archive['coefficient_MPa']
    old_projected = reference_tangent_current_normal(old,current[:,0])
    own_global = coordinates(q,current)
    own_transported = coordinates(q,old_projected)
    native_q = native_corner_field(slot,2)
    piece = geo['overlap_pieces']
    xf = piece[:,0].astype(int)
    yf = piece[:,1].astype(int)
    native_cur = np.stack([face_basis(S,f,current[:,0]) for f in source_faces])
    native_old = np.stack([face_basis(S0,f,old[:,0]) for f in source_faces])
    native_proj = reference_tangent_current_normal(native_old.reshape(-1,3,3),
                     native_cur[:,:,0].reshape(-1,3)).reshape(-1,4,3,3)
    native_geometric_corner_traction = coordinates(native_q.reshape(-1,3),native_proj.reshape(-1,3,3)).reshape(-1,4,3)
    native_current_corner_traction = coordinates(native_q.reshape(-1,3),native_cur.reshape(-1,3,3)).reshape(-1,4,3)
    variants = dict(current=own_global[source_faces], own_parent_diagnostic=own_transported[source_faces],
                    native_corner_parent_GEOMETRIC=native_geometric_corner_traction,
                    native_corner_current_GEOMETRIC=native_current_corner_traction)
    assembled = {name:[np.zeros_like(S),np.zeros_like(T)] for name in variants}
    higher_order = {name:[np.zeros_like(S),np.zeros_like(T)] for name in variants}
    virtual_work = dict.fromkeys(variants,0.)
    mass = np.zeros(len(S))
    offsets = [0]
    ledger = {}
    max_gap_projection = 0.
    quadrature_area_gap = 0.
    for j, (i,k,archived_area) in enumerate(zip(xf,yf,piece[:,2])):
        f,g = source_faces[i],target_faces[k]
        count = 0
        area = 0.
        for Ns,Nt,w,jac,triangle in quadrature(S[f],T[g],rays[i],6):
            cur,par = point_frame(S[f],Ns),point_frame(S0[f],Ns)
            geo_frame = reference_tangent_current_normal(par,cur[:,0])
            x,y = Ns@S[f],Nt@T[g]
            gap = y-x
            max_gap_projection = max(max_gap_projection,float(np.max(np.linalg.norm(np.cross(gap,rays[i]),axis=1))))
            tractions = {name:Ns@corner[i] for name,corner in variants.items()}
            for name, h in tractions.items():
                source_load = -Ns.T@(w[:,None]*h)
                target_load = Nt.T@(w[:,None]*h)
                np.add.at(assembled[name][0],f,source_load)
                np.add.at(assembled[name][1],g,target_load)
                virtual_work[name] += float(np.sum(w*np.sum(h*(Nt@(T-T0)[g]-Ns@(S-S0)[f]),axis=1)))
            np.add.at(mass,f,w@Ns)
            own_h, native_h = tractions['current'],tractions['native_corner_parent_GEOMETRIC']
            corner_rs_in_same_basis = components(own_h,geo_frame)[:,1:]
            native_rs_in_same_basis = components(native_h,geo_frame)[:,1:]
            fields = dict(piece_id=np.full(len(w),j),triangle_id=np.full(len(w),triangle),
                          Ns=Ns,Nt=Nt,source_uv=Ns@SIGNS,target_uv=Nt@SIGNS,
                          source_XYZ_mm=x,target_XYZ_mm=y,parent_source_XYZ_mm=Ns@S0[f],
                          parent_target_XYZ_mm=Nt@T0[g],projected_weight_mm2=w,
                          triangle_map_Jacobian_mm2=np.full(len(w),jac),
                          current_GEOMETRIC_N_T1_T2_XYZ=cur,parent_GEOMETRIC_N_T1_T2_XYZ=par,
                          native_R_S_GEOMETRIC_HYPOTHESIS_N_R_S_XYZ=geo_frame,
                          parent_to_current_component_matrix=matrix(cur,par),
                          parent_axes_to_current_global_rotation=cur.transpose(0,2,1)@par,
                          native_GEOMETRIC_to_current_component_matrix=matrix(cur,geo_frame),
                          native_exported_point_basis_available=np.zeros(len(w),bool),
                          native_exported_point_weight_available=np.zeros(len(w),bool),
                          own_pressure_and_local_traction=components(own_h,cur),
                          own_RS_common_GEOMETRIC_MPa=corner_rs_in_same_basis,
                          native_raw_corner_RS_interpolated_on_own_quadrature_MPa=Ns@native_q[i,:,1:],
                          native_RS_reconstructed_common_GEOMETRIC_MPa=native_rs_in_same_basis,
                          delta_RS_common_GEOMETRIC_MPa=corner_rs_in_same_basis-native_rs_in_same_basis,
                          delta_XYZ_reconstruction_MPa=own_h-native_h,
                          delta_point_force_reconstruction_XYZ_N=w[:,None]*(own_h-native_h))
            for name,h in tractions.items():
                fields[name+'_traction_XYZ_MPa'] = h
                fields[name+'_point_force_XYZ_N'] = w[:,None]*h
            for name,values in fields.items():
                ledger.setdefault(name,[]).append(values)
            area += float(w.sum())
            count += len(w)
        if count == 0:
            raise ValueError(f'Frozen positive overlap {j} was dropped')
        quadrature_area_gap = max(quadrature_area_gap,abs(area-archived_area))
        offsets.append(offsets[-1]+count)
        for Ns,Nt,w,_,_ in quadrature(S[f],T[g],rays[i],8):
            for name,corner in variants.items():
                force = w[:,None]*(Ns@corner[i])
                np.add.at(higher_order[name][0],f,-Ns.T@force)
                np.add.at(higher_order[name][1],g,Nt.T@force)
    data = {key:np.concatenate(values) for key,values in ledger.items()}
    np.savez_compressed(out/'pair9_overlap_quadrature.npz', **data,
                        piece_offsets=np.array(offsets),piece_source_element_id=source_block[xf,0],
                        piece_target_element_id=target_block[yf,0],piece_source_node_ids=source_ids[source_faces[xf]],
                        piece_target_node_ids=target_ids[target_faces[yf]],piece_area_mm2=piece[:,2],
                        source_material_node_ids=source_ids, source_current_node_frame=current,
                        source_parent_node_frame=old, source_parent_projected_node_frame=old_projected)
    np.testing.assert_allclose(mass,geo['projected_area_mm2'],atol=5e-13,rtol=2e-11)
    if quadrature_area_gap > 5e-13:
        raise ValueError('Reconstructed overlap weights do not replay archived areas')

    native_step1 = native_corner_field(slot,1)
    closed = slot['native_step2_status']>=2
    i_seg = slot['native_step2_segment'].astype(int)
    target_by_source = [set() for _ in source_faces]
    for i,k in zip(xf,yf):
        target_by_source[i].add(target_block[k,0])
    target_match = np.array([[e in target for e in corners] for target,corners in zip(target_by_source,i_seg)])
    own_facet_r_s = components(own_global[source_faces].reshape(-1,3),native_proj.reshape(-1,3,3)).reshape(-1,4,3)
    masks = closed & np.isin(source_ids[source_faces],archive['node_ids'])
    corners = dict(element_id=np.repeat(source_block[:,0],4),corner_id=np.tile(np.arange(1,5),len(source_faces)),
                   source_node_id=source_ids[source_faces].ravel(),native_STAT=slot['native_step2_status'].ravel(),
                   native_OLDST=slot['native_step2_old_status'].ravel(),native_reported_ISEG=i_seg.ravel(),
                   ISEG_is_own_overlap_target_for_source_face=target_match.ravel(),
                   source_XYZ_mm=S[source_faces].reshape(-1,3),
                   native_CORNER_CAREA_mm2=native['corner_CAREA_mm2'].ravel(),
                   native_PRES_R_S_step1_MPa=native_step1.reshape(-1,3),
                   native_PRES_R_S_step2_MPa=native_q.reshape(-1,3),
                   own_components_in_reconstructed_native_basis_MPa=own_facet_r_s.reshape(-1,3),
                   reconstructed_native_parent_projected_frame=native_proj.reshape(-1,9),
                   reconstructed_native_current_frame=native_cur.reshape(-1,9),
                   own_parent_node_frame=old[source_faces].reshape(-1,9),
                   own_current_node_frame=current[source_faces].reshape(-1,9),
                   native_selected_element_corner_FSUM_N=native['selected_element_corner_FSUM_N'].reshape(-1,3))
    for step in (1,2):
        for key in ('elastic_slip','plastic_slip','FDDIS','KT'):
            name = f'native_step{step}_{key}'
            corners[name] = slot[name].ravel()
    table(out/'pair9_native_corner_ledger.csv',corners)
    residuals, pair_gate = {}, []
    native_pair = []
    for j,(side,ids,file) in enumerate(zip(('source','target'),(source_ids,target_ids),force_csv)):
        forces = np.genfromtxt(file,delimiter=',',names=True)
        np.testing.assert_array_equal(forces['node_id'],ids)
        archived = np.stack([forces[f'own_XYZ_N_{k}'] for k in (1,2,3)],axis=1)
        oracle = np.stack([forces[f'native_XYZ_N_{k}'] for k in (1,2,3)],axis=1)
        np.testing.assert_allclose(assembled['current'][j],archived,rtol=1e-10,atol=1e-12)
        native_pair.append(oracle)
        by_variant = {name:values[j] for name,values in assembled.items()}
        current_f = by_variant['current']
        parent_f = by_variant['own_parent_diagnostic']
        native_geom = by_variant['native_corner_parent_GEOMETRIC']
        diffs = dict(frame_delta_N=current_f-parent_f,native_field_substitution_N=parent_f-native_geom,
                     native_reconstruction_to_oracle_N=native_geom-oracle)
        np.testing.assert_allclose(sum(diffs.values()),current_f-oracle,atol=1e-16,rtol=1e-12)
        table(out/f'pair9_{side}_force_decomposition.csv',
              dict(node_id=ids,native_reaction_oracle_N=oracle,**by_variant,**diffs))
        denominator = norm(oracle)
        raw_error = current_f-oracle
        frame_delta = diffs['frame_delta_N']
        residuals[side] = dict(denominator_N=denominator,original_relative=norm(current_f-oracle)/denominator,
                               replay_relative=norm(archived-current_f)/norm(archived),
                               frame_change_cosine_to_error=float(np.vdot(frame_delta,raw_error)/(norm(frame_delta)*norm(raw_error))),
                               error_squared_fraction_removed_by_parent_transport=float(1-(norm(parent_f-oracle)/norm(raw_error))**2),
                               order6_to_8_force_delta_divided_by_native_force={
                                   k:norm(v-higher_order[k][j])/denominator for k,v in by_variant.items()},
                               component_delta_L2_N={k:norm(v) for k,v in diffs.items()},
                               candidate_hypotheses_relative={k:norm(v-oracle)/denominator for k,v in by_variant.items()})
        pair_gate.append(norm(current_f-oracle)/denominator)
    body2 = read_npz(force_body2)
    b2_rows = node_rows(body2['node_ids'],target_ids)
    body_diff = body2['own_contact_N']-body2['native_contact_N']
    body_denominator = norm(body2['native_contact_N'])
    transported_b2 = body_diff.copy()
    transported_b2[b2_rows] += assembled['own_parent_diagnostic'][1]-assembled['current'][1]
    parent_relative = norm(transported_b2)/body_denominator
    np.testing.assert_allclose(parent_relative,
         previous_audit['pairs']['9']['target']['frame_only_this_pair_counterfactual_relative_body'],rtol=2e-8)
    fsum = np.zeros_like(S)
    np.add.at(fsum,source_faces,native['selected_element_corner_FSUM_N'])
    selected_replay_error = norm(fsum-native_pair[0])/norm(native_pair[0])
    projected_residual = data['delta_XYZ_reconstruction_MPa']
    normal_delta = np.sum(projected_residual*data['current_GEOMETRIC_N_T1_T2_XYZ'][:,0],axis=1)
    tangent_delta = projected_residual-normal_delta[:,None]*data['current_GEOMETRIC_N_T1_T2_XYZ'][:,0]
    weights = data['projected_weight_mm2']
    current_and_geometric = ('current_GEOMETRIC_N_T1_T2_XYZ','parent_GEOMETRIC_N_T1_T2_XYZ',
                             'native_R_S_GEOMETRIC_HYPOTHESIS_N_R_S_XYZ')
    if any(digest(Path(path))!=value for path,value in hashes.items()):
        raise ValueError('Frozen audit inputs changed during processing')
    write_json_atomic(out/'summary.json',dict(
        candidate_sha256=sha,parent_state_sha256=hashes[str(parent_path)],head=head,pinn_parameters_byte_equal=5401,
        overlap_pieces=len(piece),quadrature_points=offsets[-1],effective_supported_source_nodes=len(supported),
        native_corners_total=len(source_faces)*4,native_closed_corners=int(closed.sum()),
        native_closed_own_supported_common_corners=int(masks.sum()),
        native_ISEG_closed_with_own_overlap_on_source_face=int((closed&target_match).sum()),
        native_ISEG_closed_valid_target=int((closed&np.isin(i_seg,target_block[:,0])).sum()),
        original_pair_force_relative_both_sides=pair_gate,by_side=residuals,
        body2_entire_original_relative=norm(body_diff)/body_denominator,
        body2_entire_parent_transport_diagnostic_relative=parent_relative,
        corner_common_basis_R_S_difference_L2_MPa=np.linalg.norm(
            (own_facet_r_s-native_q)[masks,1:],axis=0).tolist(),
        own_quadrature_projected_area_mm2=float(data['projected_weight_mm2'].sum()),
        native_element_CAREA_sum_mm2=float(native['element_CAREA_mm2'].sum()),
        native_corner_CAREA_sum_mm2=float(native['corner_CAREA_mm2'].sum()),
        max_piece_area_replay_difference_mm2=quadrature_area_gap,
        max_in_plane_ray_gap_mm=max_gap_projection,
        max_frame_orthogonality_defect_and_min_determinant={key:frame_error(data[key]) for key in current_and_geometric},
        point_common_basis_delta_L2_MPa=np.linalg.norm(data['delta_RS_common_GEOMETRIC_MPa'],axis=0).tolist(),
        point_reconstructed_XYZ_difference_area_weighted_L2=norm(projected_residual*np.sqrt(data['projected_weight_mm2'][:,None])),
        point_reconstructed_tangent_RMS_area_weighted_MPa=norm(tangent_delta*np.sqrt(weights[:,None]))/np.sqrt(weights.sum()),
        point_reconstructed_normal_RMS_area_weighted_MPa=norm(normal_delta*np.sqrt(weights))/np.sqrt(weights.sum()),
        point_reconstructed_force_difference_L2_N=norm(data['delta_point_force_reconstruction_XYZ_N']),
        net_two_side_reaction_N=(native_pair[0].sum(axis=0)+native_pair[1].sum(axis=0)).tolist(),
        net_two_side_by_replay_N={k:(v[0].sum(axis=0)+v[1].sum(axis=0)).tolist() for k,v in assembled.items()},
        virtual_work_point_to_node_absolute_gap_N_mm={
            k:abs(virtual_work[k] - float(np.sum(v[0]*(S-S0)) + np.sum(v[1]*(T-T0))))
            for k,v in assembled.items()},
        native_element_CNT_sum_N=native['CNT_N'].sum(axis=0).tolist(),
        selected_element_FSUM_assembled_relative_to_native_reaction=selected_replay_error,
        true_native_quadrature_or_frame_export_available=False,native_history_verified=False,
        accepted_steps=0,physical_model_changed=False,input_hashes=hashes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trial','comparison','out','root'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    run(*(getattr(args,key).resolve() for key in ('trial','comparison','out','root')))
