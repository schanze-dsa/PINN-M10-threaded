"""Small-equality SQP in NN parameter space, not a force-field projection.

The actual NN outputs and physical fields are always evaluated and saved. The
linear constraint solve supplies an optimizer direction only. No postprocessed
field, physical acceptance, history commit or weaker gate is produced here.
"""
import numpy as np
from joint_interface_problem import InfeasibleJointTrial,_lbfgs_direction


def constrained_joint_descent(evaluate,constraints,x0,*,max_updates=30,parameter_radius=.05,max_backtracks=35,on_trial=None,on_update=None):
    if max_updates<1 or parameter_radius<=0:raise ValueError('Invalid constrained optimizer budget')
    x=np.asarray(x0,float).copy();v=evaluate(x);c,J=constraints(x);memory=[];updates=0;penalty=1.;reason='local_update_budget_end'
    if on_update:on_update(0,x,v)
    for _ in range(max_updates):
        c=np.asarray(c,float);J=np.asarray(J,float);g=v['gradient']
        if J.shape!=(len(c),len(x)) or not np.isfinite(c).all() or not np.isfinite(J).all():raise ValueError('Invalid actual equality Jacobian')
        # Positive inverse L-BFGS metric. Row equilibration changes no equation.
        Mg=-_lbfgs_direction(g,memory);MJ=np.column_stack([-_lbfgs_direction(row,memory) for row in J])
        S=J@MJ;scale=np.sqrt(np.maximum(np.diag(S),0.))
        if np.any(scale==0):raise ValueError('Unobservable retained-reaction constraint')
        equilibrated=S/scale[:,None]/scale[None,:];rhs=(c-J@Mg)/scale
        try:nu=np.linalg.solve(equilibrated,rhs)/scale
        except np.linalg.LinAlgError:raise ValueError('Singular retained-reaction equality linearization')
        d=-Mg-MJ@nu
        linear_error=np.linalg.norm(J@d+c)/max(np.linalg.norm(c),1.)
        if not np.isfinite(d).all() or linear_error>1e-8:raise ValueError('Equality SQP direction failed its original equations')
        penalty=max(penalty,1.2*float(np.max(abs(nu)))+1.)
        length=float(np.max(abs(d)))
        if length<1e-13 and np.max(abs(c))<1e-8:reason='local_constrained_stationary';break
        d*=min(1.,parameter_radius/max(length,1e-30))
        merit0=v['loss']+penalty*np.linalg.norm(c,1)
        # Exact directional derivative of the l1 equality merit with Jd.
        dc=J@d;dcost=float(np.sum(np.where(c>0,dc,np.where(c<0,-dc,abs(dc)))))
        slope=float(g@d)+penalty*dcost
        if slope>=0:reason='local_merit_direction_requires_refresh';break
        step=1.;improved=False
        for _ in range(max_backtracks):
            trial=x+step*d
            try:
                proposal=evaluate(trial);tc,tJ=constraints(trial)
                if on_trial:on_trial(trial,proposal,None)
            except InfeasibleJointTrial as error:
                proposal=None
                if on_trial:on_trial(trial,None,error)
            if proposal is not None and proposal['loss']+penalty*np.linalg.norm(tc,1)<=merit0+1e-4*step*slope:
                s=trial-x;y=proposal['gradient']+tJ.T@nu-g-J.T@nu;curvature=float(s@y)
                if curvature>1e-12*np.linalg.norm(s)*np.linalg.norm(y):memory.append((s,y,1./curvature));memory=memory[-7:]
                else:memory=[]
                x=trial;v=proposal;c=tc;J=tJ;updates+=1;improved=True
                if on_update:on_update(updates,x,v)
                break
            step*=.5
        if not improved:reason='local_line_search_requires_refresh';break
    return dict(parameters=x,evaluation=v,updates=updates,reason=reason,constraint_linf=float(np.max(abs(c))),merit_penalty=penalty,
        physical_accepted=False,accepted_load_steps=0)


def restore_reaction_feasibility(evaluate,constraints,x0,*,max_updates=8,parameter_radius=.02,tolerance=1e-8,on_trial=None,on_update=None):
    """Newton restoration in parameter space; every field is re-evaluated.

    No multiplier/reaction/field is overwritten. This finishes numerical SQP
    feasibility after a local optimization budget, not physical acceptance.
    """
    x=np.asarray(x0,float).copy();v=evaluate(x);c,J=constraints(x);updates=0;reason='reaction_restoration_budget_end'
    if on_update:on_update(0,x,v)
    for _ in range(max_updates):
        if np.max(abs(c))<=tolerance:reason='reaction_feasibility_restored';break
        S=J@J.T;scale=np.sqrt(np.maximum(np.diag(S),0.))
        if np.any(scale==0):raise ValueError('Unobservable reaction restoration equation')
        d=-J.T@(np.linalg.solve(S/scale[:,None]/scale[None,:],c/scale)/scale)
        if np.linalg.norm(J@d+c)>1e-8*max(np.linalg.norm(c),1.):raise ValueError('Reaction restoration linear equations failed')
        d*=min(1.,parameter_radius/max(float(np.max(abs(d))),1e-30));step=1.;improved=False
        for _ in range(35):
            trial=x+step*d
            try:
                proposal=evaluate(trial);tc,tJ=constraints(trial)
                if on_trial:on_trial(trial,proposal,None)
            except InfeasibleJointTrial as error:
                proposal=None
                if on_trial:on_trial(trial,None,error)
            if proposal is not None and np.linalg.norm(tc)<(1-1e-4*step)*np.linalg.norm(c):
                x=trial;v=proposal;c=tc;J=tJ;updates+=1;improved=True
                if on_update:on_update(updates,x,v)
                break
            step*=.5
        if not improved:reason='reaction_restoration_requires_refresh';break
    if np.max(abs(c))<=tolerance:reason='reaction_feasibility_restored'
    return dict(parameters=x,evaluation=v,updates=updates,reason=reason,constraint_linf=float(np.max(abs(c))),physical_accepted=False,accepted_load_steps=0)
