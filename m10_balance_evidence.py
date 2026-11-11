"""Force and moment balance from the nonlinear replay and physical reactions."""
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

from atomic_status import write_json_atomic
from increment_remote_configuration import RemoteConstraintConfiguration


def resultants(positions, force, origin):
    lever = positions - origin
    return np.concatenate((force.sum(axis=0), np.cross(lever, force).sum(axis=0)))


def support_reactions(residual, fixed, remote_indices, jacobian):
    reaction = np.zeros_like(residual)
    if jacobian is not None:
        dual = np.linalg.solve(jacobian @ jacobian.T, jacobian @ residual[remote_indices].ravel())
        reaction[remote_indices] = (jacobian.T @ dual).reshape(-1, 3)
    reaction.ravel()[fixed] = residual.ravel()[fixed]
    return reaction


def audit_balance(context, candidate, audit, model, project, data, output):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    boundary_path = project / 'model_inputs/boundary_inputs.npz'
    nodes_path = project / 'model_inputs/nodes.npz'
    for path in (boundary_path, nodes_path):
        key = str(path.relative_to(project)).replace('/', '\\')
        if digest(path) != model['model_input_sha256'][key]:
            raise ValueError('Original M10 boundary or node inventory changed')
    with np.load(boundary_path) as raw:
        boundary = dict(raw)
    with np.load(nodes_path) as raw:
        node_ids = raw['node_ids']
        coordinates = raw['coordinates_mm']
    origin = boundary['pilot_point']
    replay_file = audit / 'raw_physical_audit.npz'
    inputs = [Path(__file__), boundary_path, nodes_path, replay_file]
    rows, arrays = [], {}
    global_result = np.zeros(6)
    global_scale = np.zeros(2)
    with np.load(replay_file) as replay:
        for body in context.body_ids:
            mesh_path = data / f'body_{body}/mesh.npz'
            spring_path = data / f'body_{body}/Ks.npz'
            internal_path = audit / f'body_{body}/internal_force.npz'
            inputs.extend((mesh_path, spring_path, internal_path))
            with np.load(mesh_path) as raw:
                mesh = dict(raw)
            indices = np.searchsorted(node_ids, mesh['node_ids'])
            np.testing.assert_array_equal(node_ids[indices], mesh['node_ids'])
            np.testing.assert_array_equal(coordinates[indices], mesh['X'])
            displacement = candidate[f'body{body}_u']
            positions = mesh['X'] + displacement
            fixed = mesh['fixed_dofs']
            fixed_nodes = np.searchsorted(mesh['node_ids'], boundary['fixed_node_ids'][boundary['fixed_body'] == body])
            np.testing.assert_array_equal(mesh['node_ids'][fixed_nodes], boundary['fixed_node_ids'][boundary['fixed_body'] == body])
            np.testing.assert_array_equal(np.sort(fixed), np.sort((3 * fixed_nodes[:, None] + np.arange(3)).ravel()))
            spring_mask = boundary['spring_body'] == body
            spring_nodes = np.searchsorted(mesh['node_ids'], boundary['spring_node_ids'][spring_mask])
            np.testing.assert_array_equal(mesh['node_ids'][spring_nodes], boundary['spring_node_ids'][spring_mask])
            np.testing.assert_array_equal(mesh['X'][spring_nodes], boundary['spring_points'][spring_mask])
            old_vectors = boundary['spring_points'][spring_mask] - boundary['spring_anchors'][spring_mask]
            new_vectors = old_vectors + displacement[spring_nodes]
            old_length = np.linalg.norm(old_vectors, axis=1)
            new_length = np.linalg.norm(new_vectors, axis=1)
            stiffness = boundary['spring_stiffness'][spring_mask]
            if np.any(old_length <= 0) or np.any(new_length <= 0):
                raise ValueError('Degenerate physical spring length')
            spring = np.zeros_like(displacement)
            np.add.at(spring, spring_nodes, -(stiffness * (new_length - old_length))[:, None] * new_vectors / new_length[:, None])
            linear_spring = -(sparse.load_npz(spring_path) @ displacement.ravel()).reshape(-1, 3)
            contact = replay[f'body{body}_contact_force_N'].reshape(-1, 3)
            with np.load(internal_path) as raw:
                internal = raw['internal_force_N']
            if internal.shape != displacement.shape:
                raise ValueError('Internal force inventory differs from the original mesh')
            jacobian = remote_indices = None
            if body == int(boundary['remote_body']):
                remote = RemoteConstraintConfiguration(context, boundary, mesh)
                remote_indices = np.searchsorted(mesh['node_ids'], remote.node_ids)
                jacobian = remote.jacobian(positions[remote_indices])
            saved_residual = internal - linear_spring - contact
            saved_support = support_reactions(saved_residual, fixed, remote_indices, jacobian)
            np.testing.assert_allclose((saved_residual - saved_support).ravel(), replay[f'body{body}_equation_N'],
                                       rtol=1e-8, atol=1e-9)
            support = support_reactions(internal - spring - contact, fixed, remote_indices, jacobian)
            total = contact + spring + support
            node_scale = sum(np.linalg.norm(force, axis=1) for force in (contact, spring, support))
            center = positions.mean(axis=0)
            length = max(float(np.sqrt(np.mean(np.sum((positions - center)**2, axis=1)))), 1.0)
            scale = max(float(node_scale.sum()), 1e-8)
            resultant = resultants(positions, total, center)
            relative = np.array([np.linalg.norm(resultant[:3]) / scale,
                                 np.linalg.norm(resultant[3:]) / (length * scale)])
            rows.append(dict(body=body, force_relative=float(relative[0]), moment_relative=float(relative[1]),
                             spring_force_linearization_difference_N=float(np.linalg.norm(spring - linear_spring)),
                             resultant_N_Nmm=resultant.tolist(), passed=bool(np.max(relative) <= .01)))
            global_result += resultants(positions, spring + support, origin)
            global_scale += [scale, node_scale @ np.linalg.norm(positions - origin, axis=1)]
            arrays[f'body{body}_spring_N'] = spring
            arrays[f'body{body}_support_N'] = support
            arrays[f'body{body}_total_N'] = total
    relative = np.array([np.linalg.norm(global_result[:3]), np.linalg.norm(global_result[3:])]) / np.maximum(global_scale, 1e-8)
    passed = bool(np.max(relative) <= .01 and all(row['passed'] for row in rows))
    fields = output / 'balance_raw.npz'
    np.savez_compressed(fields, **arrays)
    report = output / 'balance.json'
    write_json_atomic(report, dict(passed=passed, bodies=rows, assembly_external_resultant_N_Nmm=global_result.tolist(),
                                   assembly_force_relative=float(relative[0]), assembly_moment_relative=float(relative[1]),
                                   moment_origin_mm=origin.tolist(), relative_limit=.01))
    inputs.extend((fields, report))
    return passed, {str(path): digest(path) for path in inputs}
