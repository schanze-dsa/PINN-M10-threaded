"""Bounded mixed M10 search with explicit closed pressure variables."""
import argparse
import json
from pathlib import Path
import traceback
import zipfile

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from coupled_contact_corrector import _global_h, _local_h, contact_law
from run_update66_bounded_mixed_direction_20261112 import remove_physical_reactions
from run_update66_mixed_contact_20261112 import (
    AFTER, OUTPUT, PAIRS, PROJECT, ROOT, ConstrainedCorrection, CurrentTrial,
    PardisoFactor, Replay, baseline_state, digest, inputs, local_source_closure,
    read_npz, score, write_json_atomic,
)


RADIUS = .0002


def constrained_step(residual, jac, U, offset, p, P):
    """Minimize the coupled residual with an exact displacement and pressure check."""
    linear, gram = jac.T@residual, jac.T@jac
    scaling = max(float(residual@residual), 1.)
    selected = set(np.argmax(abs(U), axis=0).tolist())
    pressure_rows = np.any(P != 0., axis=1)
    pressure = LinearConstraint(P[pressure_rows], -p[pressure_rows], np.inf)
    x = np.zeros(U.shape[1])
    for _ in range(20):
        rows = sorted(selected)
        trust = LinearConstraint(U[rows]/RADIUS, (-.999*RADIUS-offset[rows])/RADIUS,
                                 (.999*RADIUS-offset[rows])/RADIUS)
        opt = minimize(lambda z: (2*linear@z+z@gram@z)/scaling, x,
                       jac=lambda z: 2*(linear+gram@z)/scaling, method='SLSQP',
                       constraints=[pressure, trust], options=dict(ftol=1e-12, maxiter=150))
        x = opt.x
        violation = abs(offset+U@x)-.999*RADIUS
        bad = np.flatnonzero(violation>1e-12)
        if not len(bad):
            if np.min(p+P@x) < -1e-10 or np.max(abs(offset+U@x))>RADIUS:
                raise ValueError('Bounded pressure or displacement chart failed exact check')
            return x, opt.message
        selected.update(bad[np.argsort(violation[bad])[-24:]])
    raise ValueError('Closed-pressure SQP displacement constraints did not stabilize')


def direction(model, factor, data, value, bulk, mesh_z):
    h = _local_h(value['h'], model.n)
    area, gap = h[:, 3], h[:, 0]
    normal = model.old-model.controls['kn']*gap
    closed = normal>0.
    p = np.where(closed, value['q'][:, 0], 0.)
    effective = h.copy()
    effective[:, 0] = (model.old-p)/model.controls['kn']
    law = contact_law(_global_h(effective), model.prior, model.old, **model.controls)
    J = law['force_kinematic_jacobian'].copy()
    Fp = np.column_stack([area, -J[:,1:,0]/model.controls['kn'][:,None]])
    Fp[~closed] = 0.
    J[:, :, 0] = 0.
    r = value['body_eq'] - model.B@(law['multipliers_N']-area[:,None]*value['q']).ravel()
    n, ng = factor.n, factor.m-5
    U, P = [], []

    def basis(du, auxiliary):
        dh = _local_h(model.H@du,model.n)
        dp = auxiliary - np.where(closed, model.controls['kn']*dh[:,0], 0.)
        scales = max(np.max(abs(du))/RADIUS, np.max(abs(dp)/model.pscale), 1e-20)
        U.append(du/scales)
        P.append(dp/scales)

    for b, sl, *_ in model.bodies:
        defect = np.zeros(n)
        defect[sl] = r[sl]
        error = value['remote'] if b==3 else np.zeros(5)
        basis(factor.solve(defect,np.r_[error,np.zeros(ng)])[0],np.zeros(model.n))
    for j in range(ng):
        c = np.zeros(factor.m)
        c[j+5] = -model.gain
        basis(factor.solve(np.zeros(n),c)[0],np.zeros(model.n))
    # Independent pressure fields, including local thread bands and their
    # constitutive mismatch. Each also receives its four-body response.
    groups = [closed & model.mask[cid] for cid in PAIRS[:-1]]
    thread = closed & model.mask[11]
    edges = np.linspace(mesh_z[thread].min(), mesh_z[thread].max(), 9)
    ids = np.searchsorted(edges[1:-1],mesh_z,side='right')
    groups += [thread & (ids==j) for j in range(8)]
    for mask in groups:
        if mask.any():
            for pattern in (model.pscale, np.maximum(normal,0.)-p):
                dp = np.where(mask,pattern,0.)
                if np.any(dp):
                    applied = model.B@(Fp*dp[:,None]).ravel()
                    basis(factor.solve(-applied)[0],dp)
    U, P = np.column_stack(U), np.column_stack(P)
    H = np.stack([_local_h(model.H@du,model.n) for du in U.T],axis=-1)
    force = np.einsum('nij,njk->nik',J,H)+Fp[:,:,None]*P[:,None,:]
    C = model.C[:5]
    body = remove_physical_reactions(C,model.fixed,r)
    tangent = remove_physical_reactions(C,model.fixed,model.K@U-model.B@force.reshape(3*model.n,-1))
    scale = np.empty(n)
    for b, sl, *_ in model.bodies:
        scale[sl] = .01*np.linalg.norm(bulk[f'body{b}_contact_force_N'])
    normal_weights = np.empty(model.n)
    for mask in model.mask.values():
        normal_weights[mask] = np.sqrt(area[mask]/area[mask].sum())/(.02*model.pscale[mask])
    nr = p-np.maximum(normal,0.)
    dnr = P + np.where(closed[:,None], model.controls['kn'][:,None]*H[:,0], 0.)
    residual = np.r_[body/scale, nr*normal_weights, value['remote']/1e-10]
    jac = np.vstack([tangent/scale[:,None], dnr*normal_weights[:,None], (C@U)/1e-10])
    u = np.concatenate([data[f'body{b}_u'].ravel() for b in range(1,5)])
    x, message = constrained_step(residual,jac,np.vstack([U,U]),np.r_[u-model.anchor_u,np.zeros(n)],p,P)
    after = residual+jac@x
    if np.linalg.norm(after)>=np.linalg.norm(residual) or not np.any(x):
        raise ValueError('No descent in the coupled body and normal residual model')
    return u,U@x,p,P@x,dict(basis_size=len(x),predicted_before=float(residual@residual),
                            predicted_after=float(after@after),optimizer_message=message)


def main(out):
    import tensorflow as tf
    from threadpoolctl import threadpool_limits

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    previous = ROOT/'update66_bounded_mixed_trial_20261112_01'
    if json.loads((previous/'summary.json').read_text())['result']['stage2_numerical_pass']:
        raise ValueError('Use the already-passing current field for the next closure stage')
    out.mkdir(exist_ok=False)
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(PROJECT/name,name)
    ctx, *_ = inputs()
    baseline = AFTER/'candidate.npz'
    data = read_npz(baseline)
    bulk = read_npz(AFTER/'raw_physical_audit.npz')
    engine = CurrentTrial(PROJECT,ROOT,ctx,data)
    write_json_atomic(out/'contract.json',dict(source_sha256=sources, candidate_sha256=digest(baseline),
        rejected_trial_sha256=digest(previous/'summary.json'),original_radius_mm=RADIUS, accepted_steps=0,
        neural_updates=0,FEM_response_labels=False,physical_accepted=False))
    model = Replay('updated_tangent_trial',OUTPUT/'update66_operator')
    value = baseline_state(data,bulk)

    def status(stage, **details):
        write_json_atomic(out/'status.json',dict(stage=stage,physical_accepted=False,accepted_steps=0,**details))

    status('factorizing_existing_tangent_for_independent_pressure_variables')
    with threadpool_limits(limits=4):
        factor = ConstrainedCorrection(model.K,model.C,model.fixed,factor_factory=PardisoFactor)
        try:
            u,du,p,dp,report = direction(model,factor,data,value,bulk,
                engine.reference[np.searchsorted(engine.ids,engine.keys[:,1]),2])
        finally:
            factor.close()
    np.savez_compressed(out/'direction.npz',u=u,du=du,p=p,dp=dp)
    write_json_atomic(out/'direction_summary.json',dict(**report,max_du_mm=float(np.max(abs(du))),
        max_dp_MPa=float(np.max(abs(dp))),tangent_only=True))
    h = _local_h(value['h'],model.n)
    dh = _local_h(model.H@du,model.n)
    closed = model.old-model.controls['kn']*h[:,0]>0.
    frozen = json.loads((ROOT/'update66_mixed_contact_20261112_02/baseline.json').read_text())
    native = json.loads((PROJECT/'acceptance_contracts/m10_native_normal_v2_20261103.json').read_text())
    result = None
    for i,alpha in enumerate((1.,.5,.25,.125),1):
        trial_u = u+alpha*du
        if max(np.max(abs(alpha*du)),np.max(abs(trial_u-model.anchor_u)))>RADIUS:
            raise ValueError('Trial exceeds original radius')
        guess = np.maximum(model.old-model.controls['kn']*(h[:,0]+alpha*dh[:,0]),0.)
        trial_p = np.where(closed,np.maximum(p+alpha*dp,0.),guess)
        trial = dict(data)
        for b, sl, *_ in model.bodies:
            trial[f'body{b}_u'] = trial_u[sl].reshape(data[f'body{b}_u'].shape)
        status('full_current_trial_with_independent_closed_pressure',trial=i,alpha=alpha)
        folder = out/f'trial_{i:03d}'
        result = engine.evaluate(trial,trial_p*h[:,3],folder)
        if result.get('requires_support_relinearization'):
            write_json_atomic(folder/'decision.json',dict(**result,accepted_steps=0,physical_accepted=False))
            continue
        for cid in PAIRS:
            row = result['contacts'][cid]
            row['normal_rms_fixed_scale'] = row['normal_rms_MPa']/frozen['normal_scale_MPa'][str(cid)]
            row['friction_rms_fixed_scale'] = row['friction_rms_MPa']/frozen['friction_scale_MPa'][str(cid)]
            row['native_penetration_ratio'] = row['max_penetration_mm']/native['pairs'][str(cid)]['tolerance_mm']
            active = read_npz(folder/f'pair{cid}_field.npz')['active_law']
            old = closed[model.mask[cid]]
            row['active_entered'] = int(np.count_nonzero(active&~old))
            row['active_left'] = int(np.count_nonzero(old&~active))
        rows = result['contacts'].values()
        merit = max(score(result['body_relative'],[v['normal_rms_fixed_scale'] for v in rows],
                          [v['friction_rms_fixed_scale'] for v in rows],result['remote_constraint_error']),
                    *(v['native_penetration_ratio'] for v in rows))
        result.update(merit=merit,local_numeric_pass=merit<=1 and
            all(v['cone']['passed'] and v['dissipation']['passed'] for v in rows),physical_accepted=False,alpha=alpha)
        write_json_atomic(folder/'decision.json',result)
        break
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',dict(result=result,accepted_steps=0,physical_accepted=False))
    status('closed_pressure_sqp_trial_finished')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    out=parser.parse_args().output
    try:
        main(out)
    except Exception:
        if out.is_dir():
            write_json_atomic(out/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
