"""Stage-2 trust-box SQP predictor, with normal restoring stiffness on all contacts."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from coupled_contact_corrector import _global_h, _local_h, contact_law
from feasible_contact_corrector import constrained_coefficients
from run_update66_mixed_contact_20261112 import (
    AFTER, OUTPUT, PROJECT, ROOT, ConstrainedCorrection, PardisoFactor, Replay,
    baseline_state, digest, local_source_closure, read_npz, write_json_atomic,
)


def mixed_law_model(model, value):
    """Target pair 11 first while keeping physical normal slopes on other closed rows."""
    h = _local_h(value['h'], model.n)
    gaps, area = h[:, 0], h[:, 3]
    normal_argument = model.old-model.controls['kn']*gaps
    thread = model.base['contact_keys'][:, 0] == 11
    p = np.where(normal_argument>0, np.where(thread, normal_argument, value['p_n']/area), 0.)
    effective = h.copy()
    effective[:, 0] = (model.old-p)/model.controls['kn']
    law = contact_law(_global_h(effective), model.prior, model.old, **model.controls)
    return law, normal_argument


def remove_physical_reactions(C, fixed, raw):
    """Return the free-body equation after eliminating the original remote reactions."""
    r = np.asarray(raw).copy()
    r[fixed] = 0.
    cf = C.copy().tolil()
    cf[:, fixed] = 0.
    cf = cf.tocsr()
    return r - cf.T @ np.linalg.solve((cf@cf.T).toarray(), np.asarray(cf@r))


def direction(model, factor, value, body_forces, status):
    law, original_trial_normal = mixed_law_model(model,value)
    h = _local_h(value['h'], model.n)
    load_change = (law['multipliers_N']-h[:,3,None]*value['q']).ravel()
    r0 = value['body_eq']-model.B@load_change
    n, ng = factor.n, factor.m-5
    remote = value['remote']
    # Four body residual responses and every original free rigid coordinate.
    # The latter are search directions, with no added constraint reaction.
    columns = []
    for b, sl, *_ in model.bodies:
        r = np.zeros(n)
        r[sl] = r0[sl]
        c = np.r_[remote if b==3 else np.zeros(5), np.zeros(ng)]
        columns.append(factor.solve(r,c)[0])
    for j in range(ng):
        c = np.zeros(factor.m)
        c[5+j] = -model.gain
        columns.append(factor.solve(np.zeros(n),c)[0])
    U = np.column_stack(columns)
    U *= .0002/np.maximum(np.max(abs(U),axis=0), np.finfo(float).tiny)
    Jf = law['force_kinematic_jacobian']
    J = np.column_stack([(model.K@u-model.B@np.einsum('nij,nj->ni',Jf,
        _local_h(model.H@u,model.n)).ravel()) for u in U.T])
    C = model.C[:5]
    r_free = remove_physical_reactions(C, model.fixed, r0)
    J_free = remove_physical_reactions(C, model.fixed, J)
    scales = np.empty(n)
    for b, sl, *_ in model.bodies:
        scales[sl] = .01 * max(np.linalg.norm(body_forces[b]), 1e-20)
    # Remote pose components retain their original explicit tolerance.
    residual = np.r_[r_free/scales, remote/1e-10]
    jacobian = np.vstack([J_free/scales[:,None], (C@U)/1e-10])
    u = value['u']
    constraints = np.r_[u-model.anchor_u, np.zeros(n)]
    Z = np.concatenate([U,U],axis=0)
    x, check = constrained_coefficients(residual,jacobian,constraints,Z,
        np.empty(0),np.empty((0,U.shape[1])),np.zeros(U.shape[1]),[],.0002)
    du = U@x
    predicted = residual+jacobian@x
    old_norm, new_norm = np.linalg.norm(residual), np.linalg.norm(predicted)
    if not check['success'] or not new_norm<old_norm or not np.any(du):
        raise ValueError('The bounded mixed predictor did not produce a verified descent direction')
    radius_check = max(np.max(abs(du)), np.max(abs(u-model.anchor_u+du)))
    if radius_check>.0002:
        raise ValueError('Bounded SQP failed the exact original displacement radius')
    report = dict(predicted_merit_before=float(old_norm**2),predicted_merit_after=float(new_norm**2),
                  max_du_mm=float(np.max(abs(du))), maximum_both_reference_radii_mm=float(radius_check),
                  physical_accepted=False, **check)
    status('bounded_mixed_direction_verified', **{k:v for k,v in report.items() if k!='physical_accepted'})
    # Pressure direction is represented in Newton coordinates for closed rows.
    local_step = _local_h(model.H@du,model.n)
    p_base = law['coefficient_MPa'][:,0]
    p_direction = np.where(original_trial_normal>0, -model.controls['kn']*local_step[:,0], 0.)
    return du, p_base, p_direction, local_step[:,3], report


def main(out):
    from threadpoolctl import threadpool_limits

    previous = ROOT/'update66_mixed_inner_retry_20261112_01'
    report = json.loads((previous/'summary.json').read_text())
    if not report['linear_direction_verified'] or report['full_step_max_mm']<=.0002:
        raise ValueError('Actual verified but inadmissible root direction required')
    out.mkdir(exist_ok=False)
    sources = {name:digest(PROJECT/name) for name in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in sources:
            z.write(PROJECT/name,name)
    write_json_atomic(out/'contract.json',dict(sources=sources,original_radius_mm=.0002,
        candidate_sha256=digest(AFTER/'candidate.npz'), inadmissible_direction_sha256=digest(previous/'verified_linear_direction.npz'),
        FEM_response_labels=False,accepted_steps=0,neural_updates=0))
    model = Replay('updated_tangent_trial',OUTPUT/'update66_operator')
    seed = read_npz(AFTER/'candidate.npz')
    baseline = read_npz(AFTER/'raw_physical_audit.npz')
    value = baseline_state(seed,baseline)
    value['u'] = np.concatenate([seed[f'body{b}_u'].ravel() for b in range(1,5)])
    forces = {b:baseline[f'body{b}_contact_force_N'] for b in range(1,5)}

    def status(stage, **details):
        write_json_atomic(out/'status.json',dict(stage=stage,accepted_steps=0,physical_accepted=False,**details))

    status('factorizing_current_KKT_for_bounded_sqp')
    with threadpool_limits(limits=4):
        factor = ConstrainedCorrection(model.K,model.C,model.fixed,factor_factory=PardisoFactor)
        try:
            du,p,dp,darea,result = direction(model,factor,value,forces,status)
        finally:
            factor.close()
    np.savez_compressed(out/'bounded_direction.npz',displacement_direction_mm=du,pressure_base_MPa=p,
        pressure_direction_MPa=dp,area_direction_mm2=darea,original_displacement_mm=value['u'])
    write_json_atomic(out/'summary.json',dict(**result,method='bounded_normal_friction_body_SQP_predictor',
        tangent_only=True, accepted_steps=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
