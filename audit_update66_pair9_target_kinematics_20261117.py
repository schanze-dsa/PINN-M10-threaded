"""Read-only body 2 modal, material-point and support audit for frozen pair 9."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from atomic_status import write_json_atomic
from audit_current_projected_geometry import evaluate_pair
from audit_update66_native_equivalence_20261117 import node_rows, norm, table
from audit_update66_pair9_transport_20261117 import quadrature
from diagnose_update66_fixed_contact_20261113 import PROJECT, digest, read_npz
from surface_projection_geometry import _unit, nodal_contact_normals


TARGET=759395


def decompose(X, difference):
    center=X.mean(0)
    arm=X-center
    t=difference.mean(0)
    A=np.stack([np.cross(axis,arm).ravel() for axis in np.eye(3)],axis=1)
    theta,_,rank,_=np.linalg.lstsq(A,(difference-t).ravel(),rcond=None)
    if rank!=3:
        raise ValueError('Body rotation modes are rank-deficient')
    rotate=np.cross(theta,arm)
    residual=difference-t-rotate
    np.testing.assert_allclose(A.T@residual.ravel(),0.,atol=1e-9,rtol=0)
    np.testing.assert_allclose(residual.sum(0),0.,atol=1e-11,rtol=0)
    np.testing.assert_allclose(t+rotate+residual,difference,atol=1e-15,rtol=1e-12)
    return t, theta, rotate, residual


def fit_finite(old,new):
    a,b=old.mean(0),new.mean(0)
    U,_,V=np.linalg.svd((old-a).T@(new-b))
    fix=np.diag([1.,1.,np.sign(np.linalg.det(U@V))])
    R=(U@fix@V).T
    rv=Rotation.from_matrix(R).as_rotvec()
    err=new-((old-a)@R.T+b)
    return dict(rotation_vector_rad=rv.tolist(),centroid_translation_mm=(b-a).tolist(),
                residual_L2_mm=norm(err))


def interpolate(weights,field,node_index):
    return np.einsum('qi,qij->qj',weights,field[node_index])


def local(frame,value):
    return np.einsum('qij,qj->qi',frame,value)


def stats(a,w,mask):
    values=a[mask]
    weight=w[mask]
    if not len(values):
        return None
    measure=np.square(values)
    mean=np.einsum('q,q...->...',weight,measure)/weight.sum()
    return dict(count=len(values),area_mm2=float(weight.sum()),weighted_RMS=np.sqrt(mean).tolist(),
                mean=np.einsum('q,q...->...',weight,values).tolist()/float(weight.sum()) if values.ndim==1 else
                      (np.einsum('q,qj->j',weight,values)/weight.sum()).tolist(),
                max_absolute=np.max(np.abs(values),axis=0).tolist())


def fresh_geometry(S,T,faces,targets,block_ids,face_ids,target_ids,pin,step,out):
    num,mass,meta=evaluate_pair(S,faces,T,targets,pin)
    if meta['failures']:
        raise ValueError(f'Native step {step} own-geometry replay failures {meta["failures"][:3]}')
    normals=nodal_contact_normals(S,faces)
    rays=_unit(normals[faces].sum(axis=1))
    s_element,t_element=block_ids
    records=[]
    focus_faces=set(np.flatnonzero(np.any(target_ids[targets]==TARGET,axis=1)))
    incident_count=sum(int(j) in focus_faces for _,j,_ in meta['overlap_pieces'])
    active_targets=np.unique(meta['overlap_pieces'][:,1].astype(int))
    n759395=node_rows(target_ids,np.array([TARGET]))[0]
    if not incident_count:
        vertex_distance=np.linalg.norm(T[targets[active_targets]]-T[n759395],axis=-1).min(axis=1)
        focus_faces={int(active_targets[np.argmin(vertex_distance)])}
    for i,j,area in meta['overlap_pieces']:
        i,j=int(i),int(j)
        if j not in focus_faces:
            continue
        f,g=faces[i],targets[j]
        for Ns,Nt,w,_,triangle in quadrature(S[f],T[g],rays[i],6):
            records.append(dict(source_element=np.full(len(w),s_element[i]),
                target_element=np.full(len(w),t_element[j]),triangle=np.full(len(w),triangle),
                source_nodes=np.broadcast_to(face_ids[f],Ns.shape),target_nodes=np.broadcast_to(target_ids[g],Nt.shape),
                source_weights=Ns,target_weights=Nt,weight_mm2=w,source_xyz_mm=Ns@S[f],target_xyz_mm=Nt@T[g],
                contact_ray_xyz=np.broadcast_to(rays[i],(len(w),3)),
                node759395_shape_weight=Nt[:,target_ids[g]==TARGET].sum(axis=1)))
    if records:
        data={name:np.concatenate([row[name] for row in records]) for name in records[0]}
        table(out/f'native_geometry_759395_step{step}.csv',data)
        effective=float(data['weight_mm2']@data['node759395_shape_weight'])
    else:
        effective=0.
    np.savez_compressed(out/f'native_research_pair9_step{step}.npz',
        source_node_ids=face_ids,source_mass_mm2=mass,source_gap_mm=np.divide(num,mass,out=np.full_like(mass,np.nan),where=mass>0),
        overlap_pieces=meta['overlap_pieces'],face_coverage=meta['face_coverage'])
    return dict(pieces=len(meta['overlap_pieces']),support=int(np.count_nonzero(mass>0)),
                node759395_incident_pieces=incident_count,collected_target_elements=t_element[list(focus_faces)].tolist(),
                collected_shape_rule='incident_or_closest_active_target_face_by_vertex_distance',
                node759395_actual_target_effective_integration_weight_mm2=effective)


def audit(trial,hist,transport,out,root):
    out.mkdir(exist_ok=False)
    store=root/'joint_increment_state_store_20261102_v2'
    head_file=store/'HEAD.json'
    head=json.loads(head_file.read_text())
    parent_path=store/'states'/head['id']/'state.npz'
    candidate_path=trial/'last_current_candidate.npz'
    previous=root/'update66_adaptive_spin_20261116_01/attempt_02/last_current_candidate.npz'
    native_summary=hist/'native_history_summary.json'
    contact_path=trial/'trial/pair9_field.npz'
    quadrature_path=transport/'pair9_overlap_quadrature.npz'
    remote_path=trial/'independent_full_node_audit/remote_state.npz'
    the_blocks=[PROJECT/f'model_inputs/element_block_{i:02d}.npy' for i in (8,9)]
    mesh_files=[root/f'body_{i}/mesh.npz' for i in (1,2,3)]
    native_files=[hist/f'native_displacement_{i}.npz' for i in range(1,7)]
    own_files=[hist/f'own_pair9_step{i}.npz' for i in range(1,7)]
    slot_files=[hist/f'native_pair9_step{i}.npz' for i in range(1,7)]
    frozen_native_slots=trial/'native_slots_report/pair9_all_slots.npz'
    direct_native_force=root/'update66_pair9_invariance_closure_20261117_01/pair9_target_native_ENF_EMAT_node_forces.csv'
    files=[head_file,parent_path,candidate_path,previous,native_summary,contact_path,quadrature_path,remote_path,
           frozen_native_slots,direct_native_force,*the_blocks,*mesh_files,*native_files,*own_files,*slot_files,
           Path(__file__),PROJECT/'model_inputs/nodes.npz',PROJECT/'model_inputs/boundary_audit.json',
           PROJECT/'contact_sampling_20261029_v2/train/pair_9_0.npz']
    checks={str(p):digest(p) for p in files}
    if checks[str(candidate_path)]!='250fdc1222440a57c4af6d97baa1549833377f7f6eb16f696abbc49345bbb731':
        raise ValueError('Wrong frozen candidate')
    if checks[str(parent_path)]!='d29de71a2de1102c62f03ecd36a675d8bb5473bf495b6932c1a88cc89855ccb8' or head['angle_deg']!=0:
        raise ValueError('Wrong 0-degree parent')
    cand,old=map(read_npz,(candidate_path,parent_path))
    np.testing.assert_array_equal(cand['parameters'],read_npz(previous)['parameters'])
    if cand['parameters'].size!=5401:
        raise ValueError('Unexpected parameter count')
    m1,mt,ms=map(read_npz,mesh_files)
    source,target=map(np.load,the_blocks)
    raw_faces,raw_targets=source[:,5:9],target[:,5:9]
    source_ids,faces=np.unique(raw_faces,return_inverse=True)
    target_ids,targets=np.unique(raw_targets,return_inverse=True)
    faces,targets=faces.reshape(-1,4),targets.reshape(-1,4)
    isrc,itgt=node_rows(ms['node_ids'],source_ids),node_rows(mt['node_ids'],target_ids)
    nt=node_rows(mt['node_ids'],np.array([TARGET]))[0]
    Xt,Xs=mt['X'],ms['X']
    inventory=read_npz(PROJECT/'model_inputs/nodes.npz')
    np.testing.assert_array_equal(Xt,inventory['coordinates_mm'][node_rows(inventory['node_ids'],mt['node_ids'])])
    np.testing.assert_array_equal(Xs,inventory['coordinates_mm'][node_rows(inventory['node_ids'],ms['node_ids'])])
    q=np.load(quadrature_path)
    piece=q['piece_id']
    sn,tn=q['piece_source_node_ids'][piece],q['piece_target_node_ids'][piece]
    sidx,tidx=node_rows(ms['node_ids'],sn),node_rows(mt['node_ids'],tn)
    Ns,Nt=q['Ns'],q['Nt']
    w=q['projected_weight_mm2']
    B=q['current_GEOMETRIC_N_T1_T2_XYZ']
    direct_focus=np.any(tn==TARGET,axis=1)
    target_xyz=q['target_XYZ_mm']
    near_distance=np.linalg.norm(target_xyz-(Xt[nt]+cand['body2_u'][nt]),axis=1)
    tface_id=q['piece_target_element_id'][piece]
    nearest_eid=tface_id[np.argmin(near_distance)]
    ips=np.flatnonzero((tface_id==nearest_eid)|direct_focus)
    xsp,xtp=interpolate(Ns,Xs,sidx),interpolate(Nt,Xt,tidx)
    np.testing.assert_allclose(xsp,q['parent_source_XYZ_mm'],atol=4e-12,rtol=0)
    np.testing.assert_allclose(xtp,q['parent_target_XYZ_mm'],atol=4e-12,rtol=0)
    ref=xtp-xsp
    # The archived parent is a zero displacement reference on this interface.
    np.testing.assert_array_equal(old['body3_u'],0.)
    np.testing.assert_array_equal(old['body2_u'],0.)
    us,ut=cand['body3_u'],cand['body2_u']
    frozen=interpolate(Nt,ut,tidx)-interpolate(Ns,us,sidx)
    np.testing.assert_allclose(ref+frozen,q['target_XYZ_mm']-q['source_XYZ_mm'],atol=4e-12,rtol=0)
    frozen_local=local(B,frozen)
    fdata=read_npz(contact_path)
    own_q=np.zeros(len(source_ids))
    own_q[node_rows(source_ids,fdata['keys'][:,1])]=fdata['q'][:,0]
    ksrc=node_rows(source_ids,sn)
    own_closed=np.einsum('qi,qi->q',Ns,own_q[ksrc])>0.
    native_frozen=read_npz(frozen_native_slots)
    np.testing.assert_array_equal(raw_faces,native_frozen['facet_corner_node_ids'])
    sface_id=q['piece_source_element_id'][piece]
    corner_index=node_rows(source[:,0],sface_id)
    # Match the pressure-loaded source trace and the public closing flag for
    # an element/corner. This is a representative own point, not native GP data.
    freeze_reported=np.einsum('qi,qi->q',Ns,
        (native_frozen['native_step2_status'][corner_index]>=2).astype(float))>0.
    selected=np.zeros(len(piece),bool)
    selected[ips]=True
    azimuth=np.arctan2(target_xyz[:,1],target_xyz[:,0])
    focus_angle=np.arctan2(Xt[nt,1],Xt[nt,0])
    direction_delta=np.arctan2(np.sin(azimuth-focus_angle),np.cos(azimuth-focus_angle))
    nearby=np.abs(direction_delta)<=np.deg2rad(5.625)
    native_load_table=np.genfromtxt(direct_native_force,delimiter=',',names=True)
    native_load_row=native_load_table[node_rows(native_load_table['node_id'],np.array([TARGET]))[0]]
    contact_load=[float(native_load_row[f'mapped_original_ENF_N_{i}']) for i in (1,2,3)]
    pin=float(np.load(PROJECT/'contact_sampling_20261029_v2/train/pair_9_0.npz')['pinball'])
    zeta=np.zeros(len(piece))
    previous_local=np.zeros_like(frozen_local)
    native_records=[]
    node_history=[]
    frozen_s_focus=interpolate(Ns[ips],us,sidx[ips])
    frozen_t_focus=interpolate(Nt[ips],ut,tidx[ips])
    support_records=[]
    for j,(inp,own_file,slot_file) in enumerate(zip(native_files,own_files,slot_files),1):
        print(f'Pair 9 path step {j}/6',flush=True)
        d,own,slot=map(read_npz,(inp,own_file,slot_file))
        un,tv=d['body3_u'],d['body2_u']
        np.testing.assert_array_equal(own['node_ids'],source_ids)
        np.testing.assert_array_equal(slot['corner_node_ids'],raw_faces)
        active_native=np.einsum('qi,qi->q',Ns,own['pressure_MPa'][ksrc])>0.
        native_public=np.einsum('qi,qi->q',Ns,(slot['STAT'][corner_index]>=2).astype(float))>0.
        common=own_closed&freeze_reported&active_native&native_public
        at_s=interpolate(Ns,un,sidx)
        at_t=interpolate(Nt,tv,tidx)
        relative=at_t-at_s
        rel_local=local(B,relative)
        step_local=rel_local-previous_local
        zeta+=np.linalg.norm(step_local[:,1:],axis=1)
        gap=local(B,ref+relative)[:,0]
        stage=dict(step=j,time_s=float(d['time_s']),angle_deg=float(d['angle_deg']),
            origin_remote_DOF_XYZ_RXYZ=d['remote_DOF_XYZ_RXYZ'].tolist(),
            common_representative_points=int(common.sum()),common_closest_face_points=int((common&selected).sum()),
            common_incident_points=int((common&direct_focus).sum()),
            common_nearby_points=int((common&nearby).sum()),
            total_frozen_points=len(piece),
            native_relative_local_mm=stats(rel_local,w,common),
            native_increment_local_mm=stats(step_local,w,common),
            native_gap_common_normal_mm=stats(gap,w,common),
            native_cumulative_tangent_material_path_length_mm=stats(zeta,w,common),
            focus_native_relative_local_mm=stats(rel_local,w,common&selected),
            focus_native_gap_mm=stats(gap,w,common&selected))
        node_history.append(dict(step=j,time_s=float(d['time_s']),angle_deg=float(d['angle_deg']),
            native_Target759395_u_XYZ_mm=tv[nt],Target759395_XYZ_reference_mm=Xt[nt],
            frozen_candidate_endpoint_at_this_angle=(ut[nt] if j==6 else np.full(3,np.nan)),
            frozen_candidate_has_solved_same_angle=bool(j==6)))
        stage['native_body2_mode_from_parent']=fit_finite(Xt,Xt+tv)
        stage['native_body1_mode_from_parent']=fit_finite(m1['X'],m1['X']+d['body1_u'])
        native_records.append(stage)
        np.savez_compressed(out/f'material_chart_native_replay_step{j}.npz',
            point_id=np.arange(len(piece)),common_representative_closure=common,
            native_source_u_XYZ_mm=at_s,native_target_u_XYZ_mm=at_t,
            native_target_minus_source_u_XYZ_mm=relative,native_relative_common_N_T1_T2_mm=rel_local,
            native_increment_common_N_T1_T2_mm=step_local,native_gap_mm=gap,
            native_cumulative_tangent_material_path_mm=zeta)
        # Full node/shape ledger near the flagged node, including original
        # source corner kinematics before interpolation.
        table(out/f'fixed_material_chart_759395_step{j}.csv',dict(
            point_id=ips,source_element=sface_id[ips],target_element=tface_id[ips],
            source_corner_ids=sn[ips],target_corner_ids=tn[ips],Ns=Ns[ips],Nt=Nt[ips],
            weight_mm2=w[ips],same_representative_closed=common[ips],
            native_source_corner_u_XYZ_mm=un[sidx[ips]].reshape(len(ips),12),
            frozen_source_corner_endpoint_u_XYZ_mm=us[sidx[ips]].reshape(len(ips),12),
            native_source_u_XYZ_mm=at_s[ips],native_target_u_XYZ_mm=at_t[ips],
            archived_candidate_endpoint_source_u_XYZ_mm=frozen_s_focus,
            archived_candidate_endpoint_target_u_XYZ_mm=frozen_t_focus,
            source_point_reference_XYZ_mm=xsp[ips],target_point_reference_XYZ_mm=xtp[ips],
            native_relative_common_N_T1_T2_mm=rel_local[ips],native_increment_common_N_T1_T2_mm=step_local[ips],
            native_gap_mm=gap[ips],native_cumulative_tangent_path_mm=zeta[ips]))
        support_records.append(fresh_geometry(Xs[isrc]+un[isrc],Xt[itgt]+tv[itgt],faces,targets,
            (source[:,0],target[:,0]),source_ids,target_ids,pin,j,out))
        old_research=read_npz(out/f'native_research_pair9_step{j}.npz')
        np.testing.assert_allclose(old_research['source_mass_mm2'],own['area_mm2'],rtol=1e-8,atol=1e-16)
        previous_local=rel_local

    # No candidate fields are fabricated at the five intermediate angles.
    table(out/'node759395_displacements_six_steps.csv',{
        k:np.stack([row[k] for row in node_history]) for k in node_history[0]})
    delta=tv-ut
    trans,theta,spin,elastic=decompose(Xt,delta)
    same_side=np.broadcast_to(trans,delta.shape)
    parts=[same_side,spin,elastic]
    modal=dict(centroid_mm=Xt.mean(0).tolist(),rotation_vector_rad=theta.tolist(),translation_mm=trans.tolist(),
               delta_L2_mm=norm(delta),parts_L2_mm=[norm(x) for x in parts],
               squared_norm_shares=[(norm(x)/norm(delta))**2 for x in parts],
               target759395_native_minus_candidate_XYZ_mm=delta[nt].tolist(),
               target759395_contribution_Y_mm=[float(x[nt,1]) for x in parts],
               finite_rigid_fit=fit_finite(Xt+ut,Xt+tv))
    table(out/'body2_rigid_and_residual_decomposition.csv',dict(node_id=mt['node_ids'],reference_XYZ_mm=Xt,
       native_minus_candidate_XYZ_mm=delta,centroid_translation_XYZ_mm=same_side,
       fitted_rotation_displacement_XYZ_mm=spin,remaining_displacement_XYZ_mm=elastic))
    only_source=interpolate(Ns,un-us,sidx)
    diff=relative-frozen
    pieces_local=[local(B,interpolate(Nt,part,tidx)) for part in parts]
    np.testing.assert_allclose(sum(pieces_local)-local(B,only_source),local(B,diff),atol=2e-16,rtol=1e-11)
    change=local(B,diff)
    saved_endl=dict(point_id=np.arange(len(piece)),source_element=sface_id,target_element=tface_id,
         source_corners=sn,target_corners=tn,Ns=Ns,Nt=Nt,weight_mm2=w,common_representative_closure=common,
        target759395_actual_shape_weight=np.einsum('qi,qi->q',Nt,tn==TARGET),
        native_relative_local_mm=rel_local,frozen_relative_local_mm=frozen_local,relative_difference_local_mm=change,
        native_gap_mm=gap,frozen_gap_mm=local(B,ref+frozen)[:,0],
        relative_difference_xyz_mm=diff,frame_common_N_T1_T2_XYZ=B,
        translation_contribution_local_mm=pieces_local[0],rotation_contribution_local_mm=pieces_local[1],
        body2_remaining_local_mm=pieces_local[2],source_displacement_contribution_local_mm=-local(B,only_source))
    np.savez_compressed(out/'pair9_endpoint_common_material_points.npz',**saved_endl)
    table(out/'pair9_endpoint_759395_relative_motion.csv',
          {k:v[ips] if v.ndim<=2 else v[ips].reshape(len(ips),-1) for k,v in saved_endl.items()})
    remote=read_npz(remote_path)
    org=json.loads((PROJECT/'model_inputs/boundary_audit.json').read_text())
    archived_remote=dict(rotation_vector_rad=Rotation.from_matrix(remote['remote_rotation']).as_rotvec().tolist(),
        pilot_translation_xyz_mm=(remote['remote_pilot_position']-org['pilot_point_mm']).tolist(),
        prescribed_body2_fixed_dofs=int(len(mt['fixed_dofs'])),native_zero_degree_accepted_baseline=True)
    if any(digest(Path(file))!=val for file,val in checks.items()):
        raise ValueError('An immutable input changed')
    write_json_atomic(out/'summary.json',dict(
        stage='read_only_pair9_target_path_and_same_angle_endpoint',node_id=TARGET,source_hashes=checks,
        own_saved_same_angle_substeps=[6], own_intermediate_same_angle_fields_available=False,
        first_observable_same_angle_comparison_substep=6, native_states=native_records,
        native_independent_support_search=support_records,pinn_parameters_byte_equal=5401,
        accepted_steps=int(head['generation']),archived_remote=archived_remote,
        reference_point_focus_neighbor_ids=np.unique(raw_targets[np.any(raw_targets==TARGET,axis=1)]).tolist(),
        frozen_node_direct_quadrature_points=int(direct_focus.sum()),
        frozen_node_mapped_native_contact_force_N=contact_load,
        nearest_frozen_quadrature_distance_mm=float(np.min(near_distance)),
        nearest_frozen_quadrature_target_element=int(nearest_eid),
        azimuth_sector_half_width_deg=5.625,
        focus_frozen_target_element_ids=np.unique(tface_id[ips]).tolist(),
        focus_mesh_target_element_ids=target[np.any(raw_targets==TARGET,axis=1),0].tolist(),
        focus_frozen_source_element_ids=np.unique(sface_id[ips]).tolist(),
        archived_candidate_body2_mode_from_parent=fit_finite(Xt,Xt+ut),
        archived_candidate_body1_mode_from_parent=fit_finite(m1['X'],m1['X']+cand['body1_u']),
        body2_relative_endpoint_decomposition=modal,endpoint_common_relative_difference_local_mm=stats(change,w,common),
        endpoint_focus_relative_difference_local_mm=stats(change,w,common&selected),
        endpoint_nearby_relative_difference_local_mm=stats(change,w,common&nearby),
        endpoint_rigid_and_residual_common_local_mm=[stats(x,w,common) for x in pieces_local],
        endpoint_own_frozen_relative_local_mm=stats(frozen_local,w,common),
        endpoint_native_relative_local_mm=stats(rel_local,w,common),
        endpoint_own_frozen_gap_mm=stats(local(B,ref+frozen)[:,0],w,common),
        native_raw_internal_overlap_gp_available=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    keys=('trial','hist','transport','out','root')
    for key in keys:
        p.add_argument(key,type=Path)
    a=p.parse_args()
    audit(*(getattr(a,k).resolve() for k in keys))
