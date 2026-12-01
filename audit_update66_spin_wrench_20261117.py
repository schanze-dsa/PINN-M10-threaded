"""Audit body 2 wrench directly from hashed independent four-pair node-force rows."""
from pathlib import Path
import json

import numpy as np

from audit_update66_four_body_balance_20261112 import force_budget
from update66_free_body import rigid_wrench
from atomic_status import write_json_atomic
from diagnose_update66_fixed_contact_20261113 import digest, read_npz


def audit_wrench(engine, candidate_path, audit, output):
    candidate_path, audit, output = map(Path, (candidate_path, audit, output))
    summary_path = audit/'summary.json'
    summary = json.loads(summary_path.read_text())
    candidate_sha = digest(candidate_path)
    if (summary['candidate_sha256'] != candidate_sha
            or summary['history_parent_id'] != engine.context.parent_id
            or summary['target_angle_deg'] != engine.context.target_angle_deg):
        raise ValueError('Independent force ledger must be from the exact analyzed state')
    candidate = read_npz(candidate_path, candidate_sha)
    archived = read_npz(audit/'raw_physical_audit.npz')
    internal = {
        b: read_npz(audit/f'body_{b}/internal_force.npz')['internal_force_N'].ravel()
        for b in engine.meshes
    }
    per_pair = {}
    for cid, sb, tb, *_ in engine.pairs:
        folder = audit/f'pair{cid}'
        checksum = json.loads((folder/'row_hashes.json').read_text())
        if not checksum or json.loads((folder/'errors.json').read_text()):
            raise ValueError(f'Incomplete independent contact assembly for pair {cid}')
        field = read_npz(folder/'contact_raw.npz')
        if set(checksum) != {f'row_{i:05d}.npz' for i in range(len(field['node_ids']))}:
            raise ValueError(f'Independent contact row inventory mismatch for pair {cid}')
        for b in engine.meshes:
            per_pair[b, cid] = np.zeros(engine.meshes[b]['X'].size)
        for name, sha in sorted(checksum.items()):
            raw = read_npz(folder/name, sha)
            for b in (sb, tb):
                np.add.at(per_pair[b, cid], raw[f'dofs{b}'], raw[f'force{b}'])
    budgets = force_budget(engine, candidate, per_pair, internal, archived)
    body = 2
    mesh = engine.meshes[body]
    vectors, _ = budgets[body]
    x = mesh['X'] + candidate['body2_u']
    origin = x.mean(axis=0)
    rigid_z = np.cross([0., 0., 1.], x-origin).ravel()
    terms = {}
    for name, f in vectors.items():
        if f.shape != rigid_z.shape:
            continue
        wrench = rigid_wrench(x, f)
        virtual = float(rigid_z@f)
        np.testing.assert_allclose(wrench[-1], virtual, atol=1e-11, rtol=5e-13)
        terms[name] = dict(force_N=wrench[:3].tolist(), moment_Nmm=wrench[3:].tolist(),
                           moment_z_virtual_work_Nmm=virtual)
    np.testing.assert_allclose(
        terms['residual_N']['moment_Nmm'],
        np.asarray(terms['internal_N']['moment_Nmm'])-terms['total_external_N']['moment_Nmm'],
        atol=1e-11, rtol=1e-9)
    value = dict(candidate_sha256=candidate_sha, independent_summary_sha256=digest(summary_path),
        angle_deg=engine.context.target_angle_deg, body=body, moment_origin_xyz_mm=origin.tolist(), terms=terms)
    np.savez_compressed(output, node_ids=mesh['node_ids'], current_coordinates_mm=x,
                        rigid_z_direction_mm_per_rad=rigid_z, **vectors)
    write_json_atomic(output.with_suffix('.json'), value)
    return value
