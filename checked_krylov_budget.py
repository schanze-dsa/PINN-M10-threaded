"""Bounded Krylov retries at the original tolerance; no physical acceptance."""
import numpy as np


class KrylovBudgetExhausted(ValueError):
    def __init__(self,attempts):
        self.attempts=tuple(dict(row) for row in attempts)
        super().__init__('Krylov budget exhausted above the original tolerance; no training direction returned')


def solve_checked_cg(cg_impl,A,b,*,budgets=(64,128,256),report=None,**kwargs):
    rhs=np.asarray(b,float);options=dict(kwargs);options.pop('maxiter',None)
    tolerance=options.get('rtol',options.get('tol'))
    absolute=options.get('atol',0.)
    if rhs.ndim!=1 or not np.isfinite(rhs).all() or tolerance is None or not 0<tolerance<1 or absolute<0:
        raise ValueError('Finite explicit original Krylov tolerances and RHS required')
    if not budgets or any(not isinstance(n,int) or n<1 for n in budgets) or any(a>=b for a,b in zip(budgets,budgets[1:])):
        raise ValueError('Strictly increasing positive finite iteration budgets required')
    scale=float(np.linalg.norm(rhs));threshold=max(float(absolute),float(tolerance)*scale)
    attempts=[]
    for budget in budgets:
        candidate,info=cg_impl(A,rhs,maxiter=budget,**options)
        candidate=np.asarray(candidate,float)
        if candidate.shape!=rhs.shape or not np.isfinite(candidate).all():raise ValueError('Nonfinite Krylov direction')
        residual=float(np.linalg.norm(A@candidate-rhs))
        row=dict(budget=budget,info=int(info),absolute_residual=residual,
            relative_residual=residual/scale if scale else residual,requested_relative_tolerance=float(tolerance),
            passed=bool(info==0 and residual<=threshold))
        if report is not None:report(row)
        attempts.append(row)
        if info<0:raise ValueError('Krylov numerical breakdown; no training direction returned')
        if row['passed']:return candidate,info
        options['x0']=candidate.copy()
    raise KrylovBudgetExhausted(attempts)
