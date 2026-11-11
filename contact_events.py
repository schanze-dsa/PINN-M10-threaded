"""Normal active-set event bracketing; no field labels or history mutation.

Predictor(alpha) must RE-EVALUATE trial geometry/normal solve and return signed
gap (open positive) and UNCLIPPED signed pressure (compression positive).
Active points release when pressure crosses below zero; inactive points close
when gap crosses below zero. A clipped p=max(p,0) cannot locate release.
Finite probing cannot certify absence of arbitrarily short hidden events.
"""
import numpy as np
def locate_first_event(predictor,old_active,*,probes=16,fraction_tolerance=1e-10,max_bisections=80):
    active=np.asarray(old_active,bool).reshape(-1)
    if probes<2 or not 0<fraction_tolerance<1:raise ValueError('Invalid event resolution')
    calls=0
    def values(a):
        nonlocal calls
        g,p=map(lambda v:np.asarray(v,float).reshape(-1),predictor(float(a)));calls+=1
        if g.shape!=active.shape or p.shape!=active.shape or not np.isfinite(g).all() or not np.isfinite(p).all():raise ValueError('Invalid/nonfinite normal predictor')
        return np.where(active,p,g)
    fractions=np.linspace(0,1,probes+1);old=values(0)
    if np.any(old<0):raise ValueError('Initial state already violates its normal branch')
    found=[];seen=set()
    for a,b in zip(fractions[:-1],fractions[1:]):
        new=values(b)
        candidates=np.flatnonzero((old>=0)&(new<0))
        for i in candidates:
            if int(i) in seen:continue
            seen.add(int(i));lo=float(a);hi=float(b);flo=float(old[i])
            if flo==0:hi=lo
            else:
                for _ in range(max_bisections):
                    if hi-lo<=fraction_tolerance:break
                    mid=(lo+hi)/2;fm=float(values(mid)[i])
                    if fm>=0:lo=mid
                    else:hi=mid
                if hi-lo>fraction_tolerance:raise RuntimeError('Event root failed to resolve')
            root=(lo+hi)/2;found.append(dict(point=int(i),kind='release' if active[i] else 'closure',fraction=root,bracket=[lo,hi],predictor_at_root=float(values(root)[i])))
        old=new
    if not found:return None
    first=min(r['fraction'] for r in found);events=[r for r in found if abs(r['fraction']-first)<=fraction_tolerance]
    return dict(fraction=first,events=events,predictor_evaluations=calls,scan_intervals=probes,history_committed=False,normal_state_solved=False,requires_event_endpoint_solve=True,remaining_interval=[first,1.])
