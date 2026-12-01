"""Read-only reconstruction of both archived M10 semismooth corrector runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from m10_release_paths import DATA_ROOT

import numpy as np
from scipy import sparse

from coupled_contact_corrector import _local_h, contact_law
from increment_contact_replay import replay_contact


P = Path(__file__).resolve().parent
R = DATA_ROOT
ROOT = R / 'update66_contact_corrector_20261111_01'
OLD = R / 'same_load_outer_continuation_20261110_01/numerical/outer_000/operator'
NEW = ROOT / 'update66_operator'
PAIRS = (5, 7, 9, 11)
RADIUS = .0002


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding='utf-8').splitlines()]


def read_npz(path, sha=None):
    if sha is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Archived field hash mismatch at {path}')
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def maximum(v):
    return float(np.max(abs(v), initial=0.))


def radius_cap(u, direction):
    moving = np.abs(direction) > 0
    limit = np.full(u.shape, np.inf)
    limit[moving] = (RADIUS - np.sign(direction[moving]) * u[moving]) / abs(direction[moving])
    i = int(np.argmin(limit))
    return max(0., float(limit[i])), i


class Replay:
    def __init__(self, name, operator):
        self.path = ROOT / name
        self.name = name
        self.op = operator
        self.base = read_npz(operator / 'joint/base.npz')
        keys = self.base['contact_keys']
        self.n = len(keys)
        self.mask = {pair: keys[:, 0] == pair for pair in PAIRS}
        self.controls = {}
        table = read_json(operator / 'controls.json')['predictions']
        for key, column in (('kn', 'current_KN'), ('kt_floor', 'current_KT_lower'), ('slto', 'own_SLTO')):
            self.controls[key] = np.empty(self.n)
            for row in table:
                self.controls[key][self.mask[row['pair']]] = row[column]
        self.controls['mu'] = .15
        chart = read_npz(self.path / 'startup/frozen_parameterization.npz')
        history = read_npz(self.path / 'startup/old_history_input.npz')
        np.testing.assert_array_equal(history['contact_keys'], keys)
        self.prior = history['prior_elastic_slip']
        self.old = history['normal_multiplier_history']
        self.pscale = chart['pressure_MPa']
        self.tscale = chart['tangent_MPa']
        self.weight = chart['weight']
        self.force_scale = chart['base_reference_mass_mm2'][:, None] * np.column_stack(
            [self.pscale, self.tscale, self.tscale])
        self.gain = float(chart['gauge_coordinate_gain'])
        self.reaction_scale = float(chart['retained_reaction_N']) * np.sqrt(13.)
        self.map = read_npz(self.path / 'startup/retained_reaction_affine_map.npz')
        self.H = sparse.load_npz(operator / 'joint/Hcurrent.npz')
        self.K = sparse.load_npz(operator / 'global/Kcurrent.npz')
        self.B = sparse.load_npz(operator / 'global/Bphysical.npz')
        self.C = sparse.load_npz(operator / 'global/Ccurrent.npz')
        self.anchor = read_npz(operator / 'global/raw.npz')
        candidate = read_npz(operator / 'prepared/anchor/candidate.npz')
        self.anchor_u = np.concatenate([candidate[f'body{i}_u'].ravel() for i in range(1, 5)])
        self.fixed = self.anchor['fixed_dofs']
        contact_nodes = np.unique(np.concatenate([
            np.load(P / 'model_inputs' / f'element_block_{b:02}.npy')[:, 5:9].ravel() for b in range(4, 12)]))
        self.bodies = []
        offset = 0
        for body in range(1, 5):
            mesh = read_npz(R / f'body_{body}/mesh.npz')
            x = mesh['X'] - mesh['X'].mean(0)
            inertia = (x*x).sum()*np.eye(3) - x.T@x
            s = slice(offset, offset+x.size)
            self.bodies.append((body, s, mesh['node_ids'], x, inertia, np.isin(mesh['node_ids'], contact_nodes)))
            offset += x.size
        anchor_force = self.B @ self.anchor['lambda_N']
        self.body_scale = np.array([np.linalg.norm(anchor_force[s]) for _, s, *_ in self.bodies])
        folder = self.path / 'startup/current_area_rows'
        self.area_rows = np.array(read_json(folder / 'contract.json')['kinematic_rows'])
        self.areas = {}
        for file in sorted(folder.glob('evaluation_*.npz')):
            with np.load(file) as data:
                self.areas[data['area_mm2'].tobytes()] = sparse.csr_matrix(
                    (data['jacobian_data'], data['jacobian_indices'], data['jacobian_indptr']),
                    shape=(len(self.area_rows), self.H.shape[1]))

    def law(self, h):
        return contact_law(h, self.prior, self.old, **self.controls)

    def local_residual(self, force, gauge, h):
        f = ((force-self.law(h)['multipliers_N'])/self.force_scale)*np.sqrt(self.weight[:, None])
        r = self.map['r0'] + self.map['force_matrix']@(force.ravel()-self.base['multipliers_N'])
        r += self.map['gauge_matrix']@gauge
        return np.r_[f.ravel(), r/self.reaction_scale]

    def location(self, i):
        for body, s, ids, _, _, surface in self.bodies:
            if s.start <= i < s.stop:
                node, component = divmod(i-s.start, 3)
                return dict(body=body, node=int(ids[node]), dof='XYZ'[component], contact_surface=bool(surface[node]))
        raise ValueError(f'DOF outside all bodies at {i}')

    def rigid_and_support(self, du, absolute):
        output = []
        for body, s, ids, x, inertia, surface in self.bodies:
            u = du[s].reshape(-1, 3)
            t = u.mean(0)
            rotation = np.linalg.solve(inertia, np.cross(x, u-t).sum(0))
            rigid = t + np.cross(rotation, x)
            exceeds = np.any(abs(absolute[s].reshape(-1, 3)) > RADIUS, axis=1)
            output.append(dict(body=body, nodes=len(ids), violating_nodes=int(exceeds.sum()),
                violating_noncontact_nodes=int((exceeds & ~surface).sum()), max_step_mm=maximum(u),
                rigid_energy_fraction=float(np.sum(rigid**2)/max(np.sum(u**2),1e-300)),
                translation_mm=t.tolist(), rotation_rad=rotation.tolist(),
                rigid_removed_max_mm=maximum(u-rigid)))
        return output

    def equilibrium(self, u, f, r):
        e = self.anchor['current_equation_N'] + self.K@(u-self.anchor_u)
        e -= self.B@(f.ravel()-self.anchor['lambda_N'])
        e += self.C.T@(r-self.anchor['current_reaction'])
        e[self.fixed] = 0.
        return e

    def metrics(self, h, f, r, e, *, physical=True):
        n = self.n
        area = h[3*n:]
        if np.any(area <= 0):
            raise ValueError('A supported archived trial must retain positive areas')
        law = self.law(h)
        elastic = self.prior+h[n:3*n].reshape(n, 2)
        plastic = elastic+law['coefficient_MPa'][:, 1:]/law['kt'][:, None]
        q = f/area[:, None]
        res = q-law['coefficient_MPa']
        diss = -np.einsum('ni,ni->n', q[:, 1:], plastic)
        noise = 128*np.finfo(float).eps*(np.linalg.norm(q[:,1:], axis=1) *
            (np.linalg.norm(elastic, axis=1)+np.linalg.norm(plastic, axis=1)))
        without_gauge = e-self.C[5:].T@r[5:]
        body = np.array([np.linalg.norm(without_gauge[s]) for _, s, *_ in self.bodies])
        body /= self.body_scale
        normal = res[:, 0]/self.pscale
        tangent = res[:, 1:]/self.tscale[:, None]
        diss_scale = self.tscale*self.controls['slto']
        rn = np.sqrt(self.weight)*normal/.02
        rt = np.sqrt(self.weight[:,None])*tangent/.02
        rd = np.sqrt(self.weight)*np.minimum(diss, 0.)/diss_scale
        merit = float((body/.01)@(body/.01) + rn@rn + np.sum(rt**2)+rd@rd)
        active = law['active']
        stick = active & ~law['sliding']
        slide = active & law['sliding']
        states = active.astype(np.int8)+slide.astype(np.int8)
        pair_rows = []
        for pair, mask in self.mask.items():
            w = area[mask]/sum(area[mask])
            admissible = mask & (q[:,0] >= 0)
            row = dict(pair=pair, open=int((~active[mask]).sum()), closed=int(active[mask].sum()),
                stick=int(stick[mask].sum()), slip=int(slide[mask].sum()),
                implicit_normal_RMS_MPa=float(np.sqrt(w@res[mask,0]**2)),
                implicit_friction_RMS_MPa=float(np.sqrt(w@np.sum(res[mask,1:]**2,axis=1))),
                auxiliary_tensile_nodes=int((mask & ~admissible).sum()),
                implicit_negative_dissipation=int(np.count_nonzero(diss[mask] < -noise[mask])))
            if physical and np.any(admissible):
                aa = admissible
                direct = replay_contact(q[aa], h[:n][aa], h[n:3*n].reshape(n,2)[aa], self.prior[aa],
                    **{k: v[aa] if isinstance(v, np.ndarray) else v for k,v in self.controls.items()},
                    normal_multiplier_history=self.old[aa])
                wd = area[aa]/area[aa].sum()
                row.update(physical_law_evaluated_nodes=int(aa.sum()),
                    physical_friction_RMS_admissible_MPa=float(np.sqrt(wd@np.sum(direct['friction_residual_MPa']**2,axis=1))),
                    physical_negative_dissipation_admissible=int(np.count_nonzero(direct['physical_dissipation_MPa_mm'] < -noise[aa])))
            pair_rows.append(row)
        return dict(merit=merit, scaled_body=float(np.sum((body/.01)**2)), scaled_normal=float(rn@rn),
            scaled_friction=float(np.sum(rt**2)), scaled_dissipation=float(rd@rd), body_no_gauge_relative=body.tolist(),
            equilibrium_KKT_N=float(np.linalg.norm(e)), retained_reaction_N=maximum(r[5:]),
            negative_dissipation=int(np.count_nonzero(diss < -noise)), pairs=pair_rows), states

    def direction_fields(self, state, full, row, inner):
        z = state['auxiliary_coordinates']
        d = inner['direction']
        f = state['auxiliary_forces_N']
        gauge = state['gauge_increment']
        h = state['kinematics']
        df = d[:3*self.n].reshape(self.n,3)*self.force_scale
        dg = d[3*self.n:]*self.gain
        du = full['displacement']-state['displacement']
        dr = full['reactions']-state['reactions']
        np.testing.assert_allclose(full['auxiliary_coordinates'], z+d, rtol=0., atol=0.)
        np.testing.assert_allclose(full['auxiliary_forces_N'], f+df, rtol=1e-10, atol=1e-11)
        de = self.K@du - self.B@df.ravel() + self.C.T@dr
        de[self.fixed] = 0.
        dh = self.H@du
        dh[self.area_rows] = self.areas[h[self.area_rows].tobytes()]@du
        law = self.law(h)
        dlaw = np.einsum('nij,nj->ni',law['force_kinematic_jacobian'],_local_h(dh,self.n))
        rr = self.local_residual(f,gauge,h)
        jac = np.r_[(((df-dlaw)/self.force_scale)*np.sqrt(self.weight[:,None])).ravel(),
            (self.map['force_matrix']@df.ravel()+self.map['gauge_matrix']@dg)/self.reaction_scale]
        np.testing.assert_allclose(rr, -inner['rhs'], rtol=1e-8, atol=1e-10)
        lin_err = np.linalg.norm(jac+rr)/np.linalg.norm(rr)
        np.testing.assert_allclose(lin_err, row['relative_residual'], rtol=1e-4, atol=2e-7)
        return dict(z=z, d=d, du=du, df=df, dr=dr, dg=dg, dh=dh, de=de, rr=rr, jac=jac, dlaw=dlaw)

    def unified_slope(self, h, f, r, e, d):
        n = self.n
        law = self.law(h)
        area = h[3*n:,None]
        darea = d['dh'][3*n:,None]
        q = f/area
        dq = (d['df']-q*darea)/area
        coeff = law['coefficient_MPa']
        dc = (d['dlaw']-coeff*darea)/area
        scale = np.column_stack([self.pscale,self.tscale,self.tscale])*.02
        contact = np.sum(self.weight[:,None]*(q-coeff)*(dq-dc)/scale**2)
        kt = law['kt']
        rate = self.controls['mu']/self.controls['slto']
        dkt = np.where(rate*coeff[:,0]>self.controls['kt_floor'],rate*dc[:,0],0.)
        plastic = self.prior + h[n:3*n].reshape(n,2) + coeff[:,1:]/kt[:,None]
        dplastic = d['dh'][n:3*n].reshape(n,2) + dc[:,1:]/kt[:,None]
        dplastic -= coeff[:,1:]*(dkt/kt**2)[:,None]
        diss = -np.sum(q[:,1:]*plastic,axis=1)
        ddiss = -np.sum(dq[:,1:]*plastic+q[:,1:]*dplastic,axis=1)
        dissipation = np.sum(self.weight*np.minimum(diss,0.)*ddiss/(self.tscale*self.controls['slto'])**2)
        no_gauge = e-self.C[5:].T@r[5:]
        de = d['de']-self.C[5:].T@d['dr'][5:]
        body = sum((no_gauge[s]@de[s])/(scale*.01)**2
                   for (_,s,*_),scale in zip(self.bodies,self.body_scale))
        return float(2*(contact+dissipation+body))


def analyze(replay, output):
    folder = replay.path / 'corrector'
    inner_rows = [row for row in read_rows(folder/'inner.jsonl') if row['passed']]
    updates = read_rows(folder/'iterations.jsonl')
    trials = read_rows(folder/'trials.jsonl')
    out_steps, out_trials, raw_directions = [], [], []
    next_trial = 0
    for k, row in enumerate(inner_rows):
        step = updates[k]
        state = read_npz(Path(step['path']), step['sha256'])
        start_u = state['displacement']
        force = state['auxiliary_forces_N']
        gauge = state['gauge_increment']
        h = state['kinematics']
        reactions = state['reactions']
        eq = replay.equilibrium(start_u, force, reactions)
        m0, s0 = replay.metrics(h, force, reactions, eq)
        first_trial = trials[next_trial]
        full = read_npz(Path(first_trial['path']), first_trial['sha256'])
        d = replay.direction_fields(state, full, row, read_npz(Path(row['path']), row['sha256']))
        cap, limiting = radius_cap(start_u-replay.base['displacement'], d['du'])
        maximum_index = int(np.argmax(abs(d['du'])))
        slope = replay.unified_slope(h, force, reactions, eq, d)
        previous = dict(update=k, residual_at_base=m0, full_step_max_mm=maximum(d['du']),
            full_step_max_location=replay.location(maximum_index), radius_limit_location=replay.location(limiting),
            full_trial_max_mm=maximum(full['displacement']-replay.base['displacement']), alpha_cap=cap,
            full_step_force_l2_N=float(np.linalg.norm(d['df'])), full_step_gauge_max=maximum(d['dg']),
            rigid=replay.rigid_and_support(d['du'], full['displacement']-replay.base['displacement']))
        raw_directions.append({key:d[key] for key in ['du','df','dr','dg']})
        for j in range(35):
            entry = trials[next_trial]
            trial = full if j == 0 else read_npz(Path(entry['path']), entry['sha256'])
            next_trial += 1
            alpha = 2.**(-j)
            np.testing.assert_array_equal(trial['auxiliary_coordinates'], d['z']+alpha*d['d'])
            np.testing.assert_allclose(trial['displacement'], start_u+alpha*d['du'], atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(trial['reactions'], reactions+alpha*d['dr'], atol=2e-9, rtol=1e-9)
            model = d['rr']+alpha*d['jac']
            local_prediction = float(d['rr']@d['rr']-model@model)
            actual_u = maximum(trial['displacement']-replay.base['displacement'])
            out = dict(update=k, trial=entry['trial'], alpha=alpha, status=entry['error'],
                predicted_local_decrease=local_prediction, predicted_unified_decrease_first_order=-alpha*slope,
                displacement_linf_mm=actual_u)
            if entry['error'] is None:
                trial_force = trial['auxiliary_forces_N']
                t_metrics, s1 = replay.metrics(trial['kinematics'], trial_force, trial['reactions'], eq+alpha*d['de'])
                local_actual = float(step['merit']-entry['merit'])
                unified_actual = float(m0['merit']-t_metrics['merit'])
                changes = []
                for pair, mask in replay.mask.items():
                    a,b=s0[mask],s1[mask]
                    changes.append(dict(pair=pair, newly_closed=int(((a==0)&(b>0)).sum()),
                        newly_open=int(((a>0)&(b==0)).sum()), stick_to_slip=int(((a==1)&(b==2)).sum()),
                        slip_to_stick=int(((a==2)&(b==1)).sum()), switched=int((a!=b).sum()),
                        switch_rate=float(np.mean(a!=b))))
                out.update(actual_local_decrease=local_actual, actual_unified_decrease=unified_actual,
                    rho_local=local_actual/local_prediction if abs(local_prediction)>1e-15 else None,
                    rho_unified=unified_actual/(-alpha*slope) if abs(alpha*slope)>1e-15 else None,
                    metrics=t_metrics, changes=changes)
                # Every evaluated trial in these archives is the next retained update.
                saved = updates[k+1]
                np.testing.assert_equal(entry['merit'],saved['merit'])
                previous.update(retained_alpha=alpha, retained_max_step_mm=maximum(trial['displacement']-start_u),
                    retained_trial=entry['trial'], changes=changes, after=t_metrics)
            out_trials.append(out)
            if entry['error'] is None:
                break
        out_steps.append(previous)
    if next_trial != len(trials):
        raise ValueError('Not all archived line-search trials were reconstructed')
    output.mkdir()
    (output/'iterations.json').write_text(json.dumps(out_steps, indent=2, allow_nan=False))
    (output/'trials.json').write_text(json.dumps(out_trials, indent=2, allow_nan=False))
    columns = ['update','trial','alpha','status','displacement_linf_mm','predicted_local_decrease',
        'actual_local_decrease','rho_local','predicted_unified_decrease_first_order','actual_unified_decrease','rho_unified']
    with (output/'trials.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(out_trials)
    np.savez_compressed(output/'directions.npz', **{
        key: np.stack([row[key] for row in raw_directions]) for key in raw_directions[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    for label, operator in [('cached_tangent_trial', OLD), ('updated_tangent_trial', NEW)]:
        analyze(Replay(label, operator), args.output/label)
