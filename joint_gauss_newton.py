"""Damped current residual Gauss-Newton in an explicit equality tangent.

Standard optimization of the unchanged objective; all physical fields evaluated
by the caller. Neither a converged CG nor a smaller loss accepts a load step.
"""
import inspect
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg
from joint_interface_problem import InfeasibleJointTrial
from joint_constraint_sqp import restore_reaction_feasibility
from checked_krylov_budget import KrylovBudgetExhausted


def constrained_gauss_newton(evaluate,linearize,constraints,x0,*,max_updates=8,parameter_radius=.02,cg_maxiter=24,cg_tolerance=1e-3,
                            damping=1.,feasible_trials=False,on_trial=None,on_update=None,on_linear=None,trial_guard=None,preconditioner_factory=None,on_state=None):
    if max_updates<1 or parameter_radius<=0 or cg_maxiter<1 or not 0<cg_tolerance<1 or damping<=0:raise ValueError('Invalid Gauss-Newton controls')
    x=np.asarray(x0,float).copy();v=evaluate(x);c,J=constraints(x);updates=0;reason='local_update_budget_end';penalty=1.
    if on_update:on_update(0,x,v)
    def save_state(phase):
        if on_state:on_state(dict(parameters=x.copy(),damping=float(damping),accepted_updates=updates,phase=phase))
    save_state('initial')
    for iteration in range(max_updates):
        lin=linearize(x);g=lin.vjp(lin.r)
        np.testing.assert_allclose(2*g,v['gradient'],rtol=1e-7,atol=1e-7)
        if len(c):
            scale=np.linalg.norm(J,axis=1)
            if np.any(scale==0):raise ValueError('Unobservable equality in Gauss-Newton')
            A=J/scale[:,None];S=A@A.T;cn=c/scale
            tangent=lambda z:z-A.T@np.linalg.solve(S,A@z)
            normal=-A.T@np.linalg.solve(S,cn)
        else:
            tangent=lambda z:z.copy()
            normal=np.zeros_like(x)
        def H(z):return lin.vjp(lin.jvp(z))+damping*z
        def mv(z):
            projected=tangent(z);return tangent(H(projected))+z-projected
        tolerances={'rtol' if 'rtol' in inspect.signature(cg).parameters else 'tol':cg_tolerance,'atol':0.}
        cg_iterations=[0]
        def count(_):cg_iterations[0]+=1
        # A rejected inner direction is never an optimizer update. Increase
        # standard LM damping at this exact same x/objective, retaining the
        # original Krylov budgets/tolerance. Unknown failures still propagate.
        for krylov_retry in range(9):
            rhs=-tangent(g+H(normal)) if np.any(normal) else -tangent(g)
            operator=LinearOperator((len(x),len(x)),matvec=mv,dtype=np.float64)
            preconditioner=None;preconditioner_report=None
            if preconditioner_factory is not None:
                def curvature(z):return tangent(lin.vjp(lin.jvp(tangent(z))))
                preconditioner,preconditioner_report=preconditioner_factory(curvature,damping,tangent)
            try:
                step,info=cg(operator,rhs,maxiter=cg_maxiter,callback=count,M=preconditioner,**tolerances)
                break
            except KrylovBudgetExhausted as error:
                if on_linear:on_linear(dict(iteration=iteration,stage='krylov_exhausted_retry_damping',
                    cg_info=error.attempts[-1]['info'],cg_iterations=cg_iterations[0],
                    cg_relative_residual=error.attempts[-1]['relative_residual'],damping=damping,
                    krylov_retry=krylov_retry,direction_returned=False,accepted_updates=updates,
                    original_relative_tolerance=cg_tolerance,preconditioner=preconditioner_report))
                if krylov_retry==8:raise
                damping*=10.
                save_state('retry_inner_solve_with_new_damping')
        rel=float(np.linalg.norm(operator@step-rhs)/max(np.linalg.norm(rhs),1e-30))
        if info<0 or not np.isfinite(step).all():raise ValueError('Gauss-Newton linear solve breakdown')
        d=normal+tangent(step);linear_error=np.linalg.norm(J@d+c)/max(np.linalg.norm(c),1.)
        if linear_error>1e-8:raise ValueError('Gauss-Newton direction violates original equality equations')
        if on_linear:on_linear(dict(iteration=iteration,cg_info=int(info),cg_iterations=cg_iterations[0],cg_relative_residual=rel,
            damping=damping,equality_linear_residual=float(linear_error),preconditioner=preconditioner_report,
            jvp_calls=getattr(lin,'jvp_calls',None),vjp_calls=getattr(lin,'vjp_calls',None)))
        length=float(np.max(abs(d)))
        if length<1e-13 and np.max(abs(c),initial=0.)<1e-8:reason='local_constrained_stationary';break
        d*=min(1.,parameter_radius/max(length,1e-30));dc=J@d
        if len(c):
            # Multiplier estimate for the unchanged full (not half) objective.
            nu=-np.linalg.solve(S,A@v['gradient'])/scale;penalty=max(penalty,1.2*np.max(abs(nu))+1.)
        merit0=v['loss']+penalty*np.linalg.norm(c,1)
        slope=float(v['gradient']@d)+penalty*float(np.sum(np.where(c>0,dc,np.where(c<0,-dc,abs(dc)))))
        if slope>=0:
            damping*=10.;reason='local_gauss_newton_not_descent';save_state('non_descent_damping');continue
        step_length=1.;improved=False
        for _ in range(35):
            trial=x+step_length*d
            try:
                proposal=evaluate(trial);tc,tJ=constraints(trial)
                if on_trial:on_trial(trial,proposal,None)
                if feasible_trials and len(tc) and np.max(abs(tc))>1e-8:
                    restored=restore_reaction_feasibility(evaluate,constraints,trial,max_updates=8,parameter_radius=parameter_radius,
                        tolerance=1e-8,on_trial=on_trial)
                    if restored['constraint_linf']>1e-8:
                        raise InfeasibleJointTrial('nonlinear_reaction_restoration_requires_backtracking',restored['evaluation']['raw'])
                    trial=restored['parameters'];proposal=restored['evaluation'];tc,tJ=constraints(trial)
                if trial_guard is not None:trial_guard(trial,proposal)
            except InfeasibleJointTrial as error:
                proposal=None
                if on_trial:on_trial(trial,None,error)
            if proposal is not None and proposal['loss']+penalty*np.linalg.norm(tc,1)<=merit0+1e-4*step_length*slope:
                # Restoring the nonlinear equality can materially change the
                # step. Compare the actual restored NN state, never the cheaper
                # infeasible predictor or a force field with reactions removed.
                predicted=float(lin.r@lin.r-np.linalg.norm(lin.r+lin.jvp(trial-x))**2)
                ratio=(v['loss']-proposal['loss'])/max(predicted,1e-30)
                damping=max(1e-8,damping*.3) if ratio>.75 else damping*3 if ratio<.25 else damping
                x=trial;v=proposal;c=tc;J=tJ;updates+=1;improved=True;reason='local_update_budget_end'
                if on_update:on_update(updates,x,v)
                save_state('optimizer_update_retained_unaccepted_load')
                break
            step_length*=.5
        if not improved:reason='local_line_search_requires_refresh';break
    save_state('terminated')
    return dict(parameters=x,evaluation=v,updates=updates,reason=reason,damping=float(damping),constraint_linf=float(np.max(abs(c),initial=0.)),
        physical_accepted=False,accepted_load_steps=0)
