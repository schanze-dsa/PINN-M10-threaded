"""Trust and activity-set rules for the unchanged M10 load increment."""
import numpy as np


def contact_branch_delta(old_keys, old_active, keys, active):
    old_support = set(map(tuple,old_keys))
    support = set(map(tuple,keys))
    old = set(map(tuple,np.asarray(old_keys)[np.asarray(old_active,bool)]))
    new = set(map(tuple,np.asarray(keys)[np.asarray(active,bool)]))
    def keys_as_ints(keys):
        return [[int(pair), int(node)] for pair, node in sorted(keys)]

    rows = dict(newly_closed=keys_as_ints(new-old),reopened=keys_as_ints(old-new),
                gained_support=keys_as_ints(support-old_support),lost_support=keys_as_ints(old_support-support))
    return dict(**rows,requires_new_tangent=any(rows.values()))


def admissible_fraction(u, direction, references, radius):
    """Largest fraction keeping every physical DOF inside every trust box."""
    d = np.asarray(direction,float)
    moving = d!=0.
    if not moving.any():
        return 0.
    limits = []
    for reference in references:
        offset = u-reference
        if np.max(abs(offset))>radius:
            raise ValueError('Newton starting point is outside the original trust radius')
        limits.append(float(np.min((radius-np.sign(d[moving])*offset[moving])/abs(d[moving]))))
    return max(0.,min(1.,*limits))


def armijo_decrease(old, current, slope, alpha):
    return bool(np.isfinite([old,current,slope,alpha]).all() and alpha>0 and slope<0
                and current<old and current<=old+1e-4*alpha*slope)
