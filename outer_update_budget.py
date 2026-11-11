"""Original shared update ceiling and optional existing numerical subgate stop.

Reaching the local target is only a reason to run independent physics, never
an acceptance/history/native certificate. Restoration spends the same budget.
"""
import numpy as np


def restoration_budget(maximum,used,total):
    if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<0 for v in (maximum,used)):
        raise ValueError('Actual nonnegative integer update counts required')
    if total is None:return int(maximum)
    if isinstance(total,bool) or not isinstance(total,(int,np.integer)) or total<1 or used>total:
        raise ValueError('Original total update budget exceeded or invalid')
    return min(int(maximum),int(total-used))


def local_contact_target(value):
    pairs=value.get('pair_terms',{})
    if set(pairs)!={'5','7','9','11'}:return False
    if any(not np.isfinite(row.get(k,np.inf)) or not 0<=row[k]<=.02**2
           for row in pairs.values() for k in ('normal_energy','friction_energy')):return False
    r=np.asarray(value['raw']['reactions'],float)
    return bool(value['terms']['penetration']==0 and np.isfinite(r).all() and r.size>5 and np.max(abs(r[5:]))<1e-8)


class _NumericalContactTarget(Exception):
    def __init__(self,k,x,value):self.k=k;self.x=np.array(x,copy=True);self.value=value


def gauss_newton_until_local_target(evaluate,linearize,constraints,x0,*,on_update=None,solver=None,**options):
    if solver is None:
        from joint_gauss_newton import constrained_gauss_newton
        solver=constrained_gauss_newton
    def update(k,x,value):
        if on_update:on_update(k,x,value)
        if local_contact_target(value):raise _NumericalContactTarget(k,x,value)
    try:return solver(evaluate,linearize,constraints,x0,on_update=update,**options)
    except _NumericalContactTarget as done:
        return dict(parameters=done.x,evaluation=done.value,updates=done.k,
            reason='local_contact_numeric_target_requires_independent_audit',physical_accepted=False,accepted_load_steps=0)
