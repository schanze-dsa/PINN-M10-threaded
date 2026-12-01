"""Export current Q4 quadrature and original contact-law contributions per event node."""
import numpy as np

from atomic_status import write_json_atomic
from audit_update66_pair9_transport_20261117 import quadrature
from surface_projection_geometry import SIGNS, _unit, nodal_contact_normals
from update66_spin_support_event import actual_geometry
from diagnose_update66_fixed_contact_20261113 import read_npz


def node_ledger(engine, pair, point, geometry, field, ids):
    cid, _, _, sf, tf, *_ = pair
    x = actual_geometry(engine, point)
    nodes, faces = np.unique(sf, return_inverse=True)
    faces = faces.reshape(sf.shape)
    normals = nodal_contact_normals(x[nodes], faces)
    rays = _unit(normals[faces].sum(1))
    blocks = next((a,b) for c,a,b,*_ in __import__(
        'audit_joint_local_proposal_20261102').PAIRS if c == cid)
    source_eid, target_eid = [
        np.load(engine.project/'model_inputs'/f'element_block_{i:02}.npy')[:,0] for i in blocks]
    rows, arrays = [], {}
    stored = {int(node): i for i, node in enumerate(field['keys'][:,1])}
    for node in ids:
        local = int(np.searchsorted(engine.ids[nodes], node))
        if engine.ids[nodes[local]] != node:
            raise ValueError('Event node outside complete source inventory')
        adjacent, slots = np.where(faces == local)
        mass = float(geometry['mass'][local])
        f = stored.get(node)
        row = dict(node=node, source_element_ids=source_eid[adjacent].tolist(),
                   area_mm2=mass, supported=mass > 0, pressure_MPa=None, gap_mm=None,
                   quadrature_weight_mm2=0., weak_weight_mm2=0., source_force_N=[0.,0.,0.],
                   target_force_N=[0.,0.,0.])
        if mass == 0:
            rows.append(row)
            continue
        if f is None:
            raise ValueError('Positive-area event node is absent from the reassembled contact law')
        n = normals[local]
        face, slot = adjacent[0], slots[0]
        v = SIGNS[slot, 1]
        tangent = (.25*SIGNS[:,0]*(1+v*SIGNS[:,1]))@x[sf[face]]
        tangent = _unit(tangent-(tangent@n)*n)
        frame = np.stack([n, tangent, np.cross(n,tangent)])
        traction = field['q'][f]@frame
        points = []
        for si, ti, _ in geometry['pieces']:
            si, ti = int(si), int(ti)
            if si not in adjacent:
                continue
            s, t = x[sf[si]], x[tf[ti]]
            idx = int(np.flatnonzero(faces[si] == local)[0])
            for ns, nt, w, jac, tri in quadrature(s, t, rays[si], 6):
                weight = w*ns[:,idx]
                sf_force = -ns[:,:,None]*(weight[:,None,None]*traction)
                tf_force = nt[:,:,None]*(weight[:,None,None]*traction)
                rel = nt@t-ns@s
                points.append(dict(source_element=np.full(len(w),source_eid[si]),
                    target_element=np.full(len(w),target_eid[ti]), triangle=np.full(len(w),tri),
                    source_nodes=np.broadcast_to(engine.ids[sf[si]],ns.shape),
                    target_nodes=np.broadcast_to(engine.ids[tf[ti]],nt.shape),
                    source_shape=ns,target_shape=nt,area_jacobian_mm2=np.full(len(w),jac),
                    weight_mm2=w,weighted_material_shape_mm2=weight,
                    gap_mm=rel@n,source_force_N=sf_force,target_force_N=tf_force,
                    nodal_moment_Nmm=(np.cross(s[None],sf_force)+np.cross(t[None],tf_force)).sum(1),
                    integrated_moment_Nmm=np.cross(rel,weight[:,None]*traction)))
        merged = {name:np.concatenate([p[name] for p in points]) for name in points[0]}
        actual_mass = float(merged['weighted_material_shape_mm2'].sum())
        np.testing.assert_allclose(actual_mass, mass, atol=0, rtol=1e-7)
        source, target = [merged[k].sum((0,1)) for k in ('source_force_N','target_force_N')]
        scale = max(float(np.linalg.norm(source)+np.linalg.norm(target)), np.finfo(float).tiny)
        np.testing.assert_allclose(source+target,0.,atol=1e-12*scale,rtol=0)
        moment_error = np.linalg.norm((merged['nodal_moment_Nmm']-merged['integrated_moment_Nmm']).sum(0))
        parent = engine.context._indices(field['keys'][f:f+1])[0]
        row.update(quadrature_weight_mm2=float(merged['weight_mm2'].sum()),
            weak_weight_mm2=actual_mass, quadrature_count=len(merged['weight_mm2']),
            gap_mm=float(field['gap'][f]), pressure_MPa=float(field['q'][f,0]),
            traction_global_MPa=traction.tolist(),current_frame_xyz=frame.tolist(),
            source_force_N=source.tolist(),target_force_N=target.tolist(),
            resultant_moment_Nmm=merged['integrated_moment_Nmm'].sum(0).tolist(),
            moment_integration_error_Nmm=float(moment_error),
            parent_supported=bool(engine.context._arrays['contact_supported'][parent]),
            parent_elastic_global_mm=engine.context._arrays['contact_elastic_slip'][parent].tolist(),
            parent_augmentation_MPa=float(field['augmentation'][f]),
            elastic_increment_state_mm=field['candidate_elastic_local_mm'][f].tolist(),
            plastic_increment_mm=field['plastic_increment_mm'][f].tolist(),
            dissipation_MPa_mm=float(field['physical_dissipation_MPa_mm'][f]))
        rows.append(row)
        arrays.update({f'node{node}_{key}':value for key,value in merged.items()})
    return rows, arrays


def audit_changed_nodes(engine, current, trial, center, output, event, new_geometry):
    for pair in engine.pairs:
        cid = pair[0]
        gids, lids = [event[name][str(cid)] for name in ('right_trial_gains','right_trial_losses')]
        nodes = sorted(set(gids+lids))
        if not nodes:
            continue
        old = read_npz(center/f'pair{cid}_geometry.npz')
        old_geometry = dict(mass=old['area'], pieces=old['pieces'])
        old_rows, old_rule = node_ledger(engine,pair,current,old_geometry,
                                        read_npz(center/f'pair{cid}_field.npz'),nodes)
        new_rows, new_rule = node_ledger(engine,pair,trial,new_geometry[cid],
                                        read_npz(output/f'pair{cid}_field.npz'),nodes)
        write_json_atomic(output/f'pair{cid}_changed_node_audit.json', dict(
            nodes=[dict(before=a,after=b) for a,b in zip(old_rows,new_rows)],
            unchanged_material_parent=engine.context.parent_id))
        np.savez_compressed(output/f'pair{cid}_changed_node_quadrature.npz',
                            **{f'before_{k}':v for k,v in old_rule.items()},
                            **{f'after_{k}':v for k,v in new_rule.items()})
