"""Small coupled Newton subproblem with an independent common angle bound."""
import numpy as np
from scipy.optimize import minimize


def split_spin(spin, displacement):
    angle = float(spin@displacement/(spin@spin))
    return angle,displacement-angle*spin


def trust_offsets(accumulated, *, local):
    return np.zeros_like(accumulated[:1]) if local else accumulated


def require_trust_step(offsets, step, radius):
    if np.max(abs(offsets+step))>radius*(1+1e-8):
        raise ValueError('Finite pose crossed the nonspin trust radius')


def bounded_step(rest_basis, offsets, radius, angle_limit, r, J, groups, *,
                 closest=None, required_descent=None, metric=None):
    """Constrain all nonspin DOFs, with active box rows added as needed."""
    n = J.shape[1]
    lo = -radius-offsets.min(axis=0)
    hi = radius-offsets.max(axis=0)
    if np.any(lo>0) or np.any(hi<0):
        raise ValueError('The starting nonspin displacement exceeds its trust box')
    H = J.T@J
    g = J.T@r
    # Normalization improves termination when residual and trust radius scales differ.
    scale = max(np.linalg.norm(g),1e-16)
    H,g = H/scale,g/scale
    fun = lambda q: float(q@g+.5*q@H@q)
    jac = lambda q: g+H@q
    objective, gradient = fun,jac
    constraints = []
    if closest is not None:
        M = np.eye(n) if metric is None else metric
        objective = lambda q: float(.5*(q-closest)@M@(q-closest))
        gradient = lambda q: M@(q-closest)
    if required_descent is not None:
        direction,margin = required_descent
        if not np.isfinite(margin) or margin<=0 or not np.any(direction):
            raise ValueError('Positive, attainable axial descent margin required')
        constraints.append(dict(type='ineq',fun=lambda q:float(direction@q/margin-1.),
                                jac=lambda q:direction/margin))
    for v,A in groups:
        s = max(np.linalg.norm(v)**2,1e-24)
        base = A.T@v/s
        gram = A.T@A/s
        constraints.append(dict(type='ineq',fun=lambda q,g=base,H=gram: float(-q@(2*g+H@q)),
                                jac=lambda q,g=base,H=gram:-2*(g+H@q)))
    rows = np.zeros((len(lo),n))
    rows[:,1:] = rest_basis
    selected = set()
    q = np.zeros(n) if closest is None else closest.copy()
    for _ in range(24):
        active = np.array(sorted(selected),dtype=int)
        U = rows[active]/radius
        box = dict(type='ineq',fun=lambda q:np.r_[(hi[active]/radius-U@q),(U@q-lo[active]/radius)],
                   jac=lambda q:np.vstack((-U,U)))
        result = minimize(objective,q,jac=gradient,method='SLSQP',constraints=constraints+([box] if selected else []),
            bounds=[(-angle_limit,angle_limit)]+[(None,None)]*(n-1),
            options=dict(ftol=1e-11,maxiter=150))
        q = result.x
        u = rest_basis@q[1:]
        excess = np.maximum(lo-u,u-hi)
        if np.max(excess)<=radius*1e-8:
            if (not np.isfinite(q).all() or fun(q)>=0 or any(c['fun'](q)<-1e-8 for c in constraints)
                or (closest is not None and not result.success)):
                raise ValueError(f'No verified descent inside block bounds ({result.message})')
            return q
        selected.update(map(int,np.argsort(excess)[-12:]))
    raise ValueError('Block trust-box constraints did not settle')
