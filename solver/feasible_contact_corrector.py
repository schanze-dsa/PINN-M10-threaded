"""Trust-constrained semismooth correction with cone-feasible force directions."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize

from actual_pressure_contact_derivative import actual_pressure_direction
from contact_work_restoration import physical_objective, trial_objective
from coupled_contact_corrector import ContactDomainError, _local_h
from increment_contact_replay import replay_contact
from m10_saved_field_physics import cone_inequality, dissipation_inequality


def _lin(matrix, lower, upper):
    magnitude = np.max(abs(matrix), axis=1)
    good = magnitude > 0
    if np.any((~good) & ((lower > 0) | (upper < 0))):
        raise ValueError('Infeasible constant trust constraint')
    return LinearConstraint(matrix[good] / magnitude[good,None],
        lower[good] / magnitude[good], upper[good] / magnitude[good])


def scale_reaction_coordinates(U,J,D,Z,weights,reactions,radius):
    """Replace gauge coefficients by the explicitly scaled retained reactions."""
    count = len(reactions)
    if not count:
        return U,J,D,Z,weights
    force_columns = D.shape[1]-count
    scale = np.maximum(abs(reactions),.999e-8)
    target = np.zeros_like(D)
    target[:,force_columns:] = np.diag(scale)
    change = np.eye(D.shape[1])
    change[-count:] = np.linalg.solve(D[:,-count:],target-np.column_stack(
        [D[:,:force_columns],np.zeros((count,count))]))
    displacements = U@change
    normalization = np.maximum(1.,np.max(abs(displacements),axis=0)/radius)
    change /= normalization
    predicted = target/normalization
    np.testing.assert_allclose(D@change,predicted,rtol=1e-7,atol=1e-11)
    return U@change,J@change,predicted,Z@change,weights/normalization


def constrained_coefficients(residual, jac, u, U, r, D, inverse_scales, groups, radius,
                             component_slopes=None, protected_contact=None):
    """Solve the small problem and check every physical displacement DOF."""
    k = jac.shape[1]
    selected = set(np.argmax(abs(U),axis=0).tolist())
    caps = np.maximum(abs(r),.999e-8)
    # Keep the exact physical guard separate from the numerical subproblem.
    # A current iterate at the boundary remains a feasible zero step.
    bound = np.maximum(.999*radius,abs(u))
    group_matrix = np.zeros((len(groups),k))
    for j, group in enumerate(groups):
        group_matrix[j,group] = inverse_scales[group]
    static = []
    if len(groups):
        static.append(LinearConstraint(group_matrix,np.full(len(groups),-np.inf),np.ones(len(groups))))
    if len(r):
        static.append(_lin(D,-caps-r,caps-r))
    if component_slopes is not None and np.any(component_slopes):
        count = len(component_slopes)
        static.append(_lin(component_slopes,np.full(count,-np.inf),np.zeros(count)))
    def contact_change(x):
        return 0.
    if protected_contact is not None:
        contact,contact_jac = protected_contact
        contact_linear = contact_jac.T@contact
        contact_quadratic = contact_jac.T@contact_jac
        contact_scale = max(float(contact@contact),1e-30)
        def contact_change(x):
            return float((2*contact_linear@x+x@contact_quadratic@x)/contact_scale)
        static.append(NonlinearConstraint(contact_change,-np.inf,0.,
            jac=lambda x:2*(contact_linear+contact_quadratic@x)/contact_scale))
    bounds = Bounds(np.where(inverse_scales>0,0.,-np.inf),np.full(k,np.inf))
    x = np.zeros(k)
    slope = jac.T@residual
    gram = jac.T@jac
    base = float(residual@residual)
    for attempt in range(30):
        ids = np.array(sorted(selected))
        cons = static+[_lin(U[ids],-bound[ids]-u[ids],bound[ids]-u[ids])]
        res = minimize(lambda y: float(base+2*slope@y+y@gram@y),
            x,jac=lambda y: 2*(slope+gram@y),method='SLSQP',
            constraints=cons,bounds=bounds,options=dict(ftol=1e-12,maxiter=150))
        x = res.x
        excess = abs(u+U@x)-bound
        invalid = np.flatnonzero(excess>1e-11)
        if not len(invalid):
            ray_fraction = 1.
            if protected_contact is not None and contact_change(x)>0.:
                linear = float(2*contact_linear@x)
                quadratic = float(x@contact_quadratic@x)
                if linear<0. and quadratic>0.:
                    ray_fraction = min(1.,.995*(-linear/quadratic))
                    x = ray_fraction*x
            predicted_reaction = r+D@x
            mixing = group_matrix@x
            reaction_excess = float(np.max(abs(predicted_reaction)-caps,initial=0.))
            feasible = (reaction_excess<=1e-11
                and np.all(mixing<=1.+1e-12) and np.all(x[inverse_scales>0]>=0.)
                and contact_change(x)<=1e-12
                and np.max(abs(u+U@x),initial=0.)<=radius+1e-11)
            return x, dict(success=bool(feasible), optimizer_converged=bool(res.success),
                optimizer_message=str(res.message), constraint_passes=attempt+1, active_displacement_rows=len(ids),
                max_linear_reaction_N=float(np.max(abs(predicted_reaction),initial=0.)),
                max_linear_reaction_excess_N=reaction_excess,
                predicted_relative_protected_contact_change=contact_change(x),
                certified_ray_fraction=ray_fraction,
                max_mixing_fraction=float(np.max(mixing,initial=0.)))
        selected.update(invalid[np.argsort(excess[invalid])[-24:]])
    return x, dict(success=False, optimizer_message='Displacement constraint generation exhausted',
        constraint_passes=30,active_displacement_rows=len(selected))


def physical_contact_metrics(system, value, pair_ids):
    """Use applied pressure for the friction return and original signed work."""
    n = system.n
    raw = value['raw']
    force = raw['auxiliary_forces_N']
    h = raw['kinematics']
    area = h[3*n:]
    q = force/area[:,None]
    mu = np.broadcast_to(system.controls['mu'],(n,))
    if np.ptp(mu)>0:
        raise ValueError('Expected the original uniform M10 friction coefficient')
    cone = cone_inequality(q,mu=float(mu[0]))
    if np.any(force[:,0]<0):
        return dict(cone_pass=False, negative_dissipation=None, negative_pressure=int(np.sum(force[:,0]<0)))
    slip = h[n:3*n].reshape(n,2)
    replay = replay_contact(q,h[:n],slip,system.prior,**system.controls,
        normal_multiplier_history=system.old)
    diss = replay['physical_dissipation_MPa_mm']
    plastic = replay['plastic_increment_mm']
    elastic = replay['candidate_elastic_local_mm']
    original_dissipation = dissipation_inequality(q,slip,system.prior,elastic,plastic,diss)
    traction = np.linalg.norm(q[:,1:],axis=1)
    error_bound = traction*np.finfo(float).eps*(128*(np.linalg.norm(slip,axis=1)
        +np.linalg.norm(system.prior,axis=1)+np.linalg.norm(elastic,axis=1))+16*np.linalg.norm(plastic,axis=1))
    bad = diss < -error_bound
    rn = area*replay['normal_residual_MPa']/system.force_scale[:,0]*system.weights[:,0]
    rt = area[:,None]*replay['friction_residual_MPa']/system.force_scale[:,1:]*system.weights[:,1:]
    # Normalize work with force scale x the original slip tolerance. Only
    # negative work outside the independent roundoff bound contributes.
    negative_work = np.where(bad,-diss,0.)*area/(system.force_scale[:,1]*system.controls['slto'])
    rows = []
    for pair in np.unique(pair_ids):
        i = pair_ids==pair
        mass = area[i]/area[i].sum()
        rows.append(dict(pair=int(pair), negative_dissipation=int(np.sum(bad[i])),
            normal_RMS_MPa=float(np.sqrt(mass@(replay['normal_residual_MPa'][i]**2))),
            friction_RMS_MPa=float(np.sqrt(mass@np.sum(replay['friction_residual_MPa'][i]**2,axis=1)))))
    reaction_rows = raw['reactions'][system.response.physical_constraints:]/system.reaction_scale
    work_rows = -negative_work*system.weights[:,0]
    residual = np.r_[rn,rt.ravel(),work_rows,reaction_rows]
    return dict(cone_pass=cone['passed'], negative_pressure=0,
        negative_dissipation=original_dissipation['failed_points'], minimum_dissipation=float(diss.min()),
        negative_work_norm=float(np.linalg.norm(work_rows)),
        normal_merit=float(rn@rn), friction_merit=float(np.sum(rt**2)),
        combined_merit=float(residual@residual),physical_residual=residual,
        maximum_retained_reaction_N=float(np.max(abs(raw['reactions'][system.response.physical_constraints:]),initial=0.)),
        pairs=rows, dissipation_mask=bad, actual_return_force_N=area[:,None]*replay['law_MPa'])


def _force_groups(pair_ids, active, bad):
    for pair in np.unique(pair_ids):
        current = pair_ids == pair
        for node in np.flatnonzero(current & bad):
            yield np.array([node])
        yield np.flatnonzero(current & ~bad & active)
        yield np.flatnonzero(current & ~bad & ~active)


def _basis(system, z, value, physical, pair_ids, gauge_cache):
    force, _ = system.decode(z)
    local = system.linearize(z,value)
    # Disjoint groups. In each group, force targets and the current force
    # are endpoints of a convex combination inside the original cone.
    active = value['law']['active']
    bad = physical['dissipation_mask']
    full_target = value['law']['multipliers_N']
    tangential_target = np.column_stack([force[:,0],physical['actual_return_force_N']])
    columns, groups = [], []
    for indices in _force_groups(pair_ids,active,bad):
        group = []
        for target in (full_target,tangential_target):
            df = np.zeros_like(force)
            df[indices] = target[indices]-force[indices]
            if np.any(df):
                group.append(len(columns))
                columns.append((df,np.zeros(system.gc)))
        if group:
            groups.append(np.array(group))
    for i in range(system.gc):
        dg = np.zeros(system.gc)
        dg[i] = system.gauge_gain
        columns.append((np.zeros_like(force),dg))
    if not columns:
        return None
    U,J,D,Z,weights = [],[],[],[],[]
    gauge_start = len(columns)-system.gc
    for i,(df,dg) in enumerate(columns):
        if i<gauge_start:
            du,dr = system.response.linear_direction(df.ravel(),dg)
        else:
            key = i-gauge_start
            if key not in gauge_cache:
                gauge_cache[key] = system.response.linear_direction(df.ravel(),dg)
            du,dr = gauge_cache[key]
        scale = max(1.,float(np.max(abs(du),initial=0.))/system.radius)
        dh = local.kinematic_H@du
        h = _local_h(dh,system.n)
        normal = (system.weights[:,0]*df[:,0]/system.force_scale[:,0]
            +np.einsum('ni,ni->n',local.local[:,0],h))
        dt,dw = actual_pressure_direction(force,value['raw']['kinematics'],system.prior,system.controls,df,dh)
        tangential = (df[:,1:]-dt)*system.weights[:,1:]/system.force_scale[:,1:]
        work = np.where(bad,dw,0.)*system.weights[:,0]/(system.force_scale[:,1]*system.controls['slto'])
        retained = dr[system.response.physical_constraints:]
        if system.gc:
            mapped = system.reaction_map.force_matrix@df.ravel()+system.reaction_map.gauge_matrix@dg
            np.testing.assert_allclose(retained,mapped,rtol=1e-7,atol=1e-8)
        U.append(du/scale)
        J.append(np.r_[normal,tangential.ravel(),work,retained/system.reaction_scale]/scale)
        D.append(retained/scale)
        Z.append(system.encode(df,dg)/scale)
        weights.append(1./scale if i<gauge_start else 0.)
    u,j,d,coordinates = (np.column_stack(v) for v in (U,J,D,Z))
    reactions = value['raw']['reactions'][system.response.physical_constraints:]
    return scale_reaction_coordinates(u,j,d,coordinates,np.array(weights),reactions,system.radius)+(groups,)


def reportable(physical):
    return {key:value for key,value in physical.items() if not isinstance(value,np.ndarray)}


def solve_feasible_contact(system, z0, pair_ids, *, max_updates=20, on_update=None, on_trial=None, on_basis=None):
    """Retain only force-cone-feasible, physically improving same-load trials."""
    z = np.asarray(z0,float).copy()
    pair_ids = np.asarray(pair_ids)
    if pair_ids.shape!=(system.n,) or max_updates<1:
        raise ValueError('Complete pair inventory and positive iteration ceiling required')
    value = system.evaluate(z)
    p = physical_contact_metrics(system,value,pair_ids)
    if not p['cone_pass']:
        raise ValueError('The initial force does not satisfy the original Coulomb cone')
    updates = 0
    reason = 'feasible_contact_safety_ceiling'
    gauge_cache = {}

    def closed():
        return bool(np.max(abs(value['residual']),initial=0.)<=1e-10
            and p['maximum_retained_reaction_N']<1e-8 and p['cone_pass'] and p['negative_dissipation']==0)

    if on_update:
        on_update(updates,z,value,reportable(p))
    for _ in range(max_updates):
        if closed():
            break
        if on_basis:
            on_basis(updates)
        basis = _basis(system,z,value,p,pair_ids,gauge_cache)
        if basis is None:
            reason = 'no_constitutive_direction'
            break
        U,J,D,Z,scales,groups = basis
        center = getattr(system.response,'trust_reference_u0',system.response.u0)
        displacement = value['raw']['displacement']-center
        reactions = value['raw']['reactions'][system.response.physical_constraints:]
        residual, jacobian, slopes, mode = physical_objective(p,J,system.n)
        base_merit = float(residual@residual)
        contact = slice(0,3*system.n)
        # One diagonal coordinate change equilibrates the short subproblem
        # without changing the set of permitted physical force updates.
        balance = np.maximum(1.,np.linalg.norm(jacobian,axis=0))
        balance = np.maximum(balance,np.linalg.norm(J[contact],axis=0))
        U,D,Z,jacobian = (matrix/balance for matrix in (U,D,Z,jacobian))
        scales = scales/balance
        protected = (p['physical_residual'][contact],J[contact]/balance) if mode=='negative_work_restoration' else None
        x,subproblem = constrained_coefficients(residual,jacobian,displacement,U,reactions,D,scales,groups,system.radius,
            component_slopes=slopes/balance if protected is None else None,protected_contact=protected)
        if not subproblem['success']:
            reason = 'no_certified_feasible_subproblem'
            if on_trial:
                on_trial(z+Z@x,None,dict(reason=reason,subproblem=subproblem),None)
            break
        direction = Z@x
        derivative = jacobian@x
        for cut in range(16):
            alpha = 2.**(-cut)
            proposed = z+alpha*direction
            model = residual+alpha*derivative
            prediction = base_merit-float(model@model)
            record = dict(alpha=alpha, mode=mode, predicted_decrease=prediction, columns=J.shape[1],subproblem=subproblem,
                predicted_max_displacement_mm=float(np.max(abs(displacement+alpha*(U@x)),initial=0.)))
            if prediction<=1e-14*max(1.,base_merit):
                reason = 'no_predicted_feasible_descent'
                if on_trial:
                    on_trial(proposed,None,dict(record,reason=reason),None)
                break
            try:
                trial = system.evaluate(proposed)
            except ContactDomainError as error:
                if on_trial:
                    on_trial(proposed,None,dict(record,reason=str(error)),error.raw)
                continue
            trial_physics = physical_contact_metrics(system,trial,pair_ids)
            trial_merit, physics_ok = trial_objective(p,trial_physics,mode)
            actual = base_merit-trial_merit if np.isfinite(trial_merit) else None
            rho = actual/prediction if actual is not None else None
            eligible = (physics_ok and rho is not None and rho>=1e-4
                and trial_physics['maximum_retained_reaction_N']<=max(p['maximum_retained_reaction_N'],1e-8)+1e-11)
            if on_trial:
                on_trial(proposed,trial,dict(record,actual_decrease=actual,rho=rho,retained=bool(eligible),
                    implicit_merit_change=value['merit']-trial['merit'],
                    physics=reportable(trial_physics), reason=None if eligible else 'physics_filter'),None)
            if eligible:
                z,value,p = proposed,trial,trial_physics
                updates += 1
                if on_update:
                    on_update(updates,z,value,reportable(p))
                break
        else:
            reason = 'no_admissible_improving_trial'
            break
        if reason=='no_predicted_feasible_descent':
            break
    converged = closed()
    if converged:
        reason = 'local_contact_closure_converged'
    return dict(parameters=z,evaluation=value,physics=reportable(p),updates=updates,
        reason=reason,converged=converged,physical_accepted=False,neural_updates=0)
