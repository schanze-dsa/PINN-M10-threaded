"""Immutable trial helpers; scores are own physical residuals, never FEM errors."""
from pathlib import Path
import json
import numpy as np
from joint_multiscale_features import parameters_for_features


def preparation_ready(root,*,owner_alive):
    root=Path(root)
    if (root/'failure.json').exists():raise ValueError('Actual preparation failed; preserve its logs')
    if owner_alive:return False
    if not (root/'summary.json').is_file():raise ValueError('Preparation owner exited without a complete summary')
    summary=json.loads((root/'summary.json').read_text())
    if not summary.get('operator_path') or summary.get('physical_accepted') is not False:raise ValueError('Explicit unaccepted prepared operator required')
    return True


def trial_start(candidate,*,frequencies,pair_ids=(5,7,9,11),hidden=(24,24),gauge_count=13):
    result={k:np.array(v,copy=True) for k,v in candidate.items()}
    result['parameters']=parameters_for_features(candidate['parameters'],source_frequencies=candidate.get('network_feature_frequencies',()),
        frequencies=frequencies,pair_count=len(pair_ids),hidden=hidden,gauge_count=gauge_count)
    result.update(network_feature_frequencies=np.asarray(frequencies,float),network_hidden_widths=np.asarray(hidden,int),
        network_gauge_count=np.array(gauge_count),network_pair_ids=np.asarray(pair_ids,int))
    return result


def remaining_budget(results):
    consumed=0
    for result in results:
        n=result['local_updates']
        if isinstance(n,bool) or not isinstance(n,int) or n<0:raise ValueError('Actual nonnegative optimizer/restoration update count required')
        consumed+=n
    if consumed>724:raise ValueError('Original remaining724 budget exceeded')
    return 724-consumed


def numerically_admissible(terms,*,ceilings,reaction_linf,derivatives_passed):
    if derivatives_passed is not True or not np.isfinite(reaction_linf) or reaction_linf>1e-8:return False
    for name in ('normal','friction'):
        value=terms.get(name,np.nan);ceiling=ceilings.get(name,np.nan)
        if not np.isfinite([value,ceiling]).all() or min(value,ceiling)<0 or value>ceiling:return False
    return True


def physical_score(audit,scales):
    audit=Path(audit);summary=json.loads((audit/'summary.json').read_text());pairs=[];score=0.
    if summary.get('stage')!='complete_nonlinear_audit_unaccepted':raise ValueError('Complete independent physical replay required')
    for row in summary['contacts']:
        cid=row['pair']
        if row.get('failures')!=0 or row.get('physics_evaluation_complete') is not True:raise ValueError('Incomplete physical contact law')
        with np.load(audit/('pair%d/contact_raw.npz'%cid)) as a:
            mass=a['mass'];normal=a['normal_history_residual_MPa'];tangent=a['friction_residual_MPa']
        if mass.ndim!=1 or not len(mass) or np.any(mass<=0) or not np.isfinite(mass).all() or normal.shape!=mass.shape or tangent.shape!=(len(mass),2) or not np.isfinite(normal).all() or not np.isfinite(tangent).all():
            raise ValueError('Complete finite original raw physical fields required')
        ps,ts=scales[cid]
        if min(ps,ts)<=0 or not np.isfinite([ps,ts]).all():raise ValueError('Original positive frozen scales required')
        w=mass/mass.sum();nr=float(np.sqrt(w@(normal**2)));tr=float(np.sqrt(w@np.sum(tangent*tangent,axis=1)))
        value=(nr/ps)**2+(tr/ts)**2;score+=value
        pairs.append(dict(pair=cid,augmented_normal_RMS_MPa=nr,friction_RMS_MPa=tr,same_scale_score=value))
    worst=max(v['nonlinear_equilibrium_relative'] for v in summary['bodies'])
    if not np.isfinite(worst):raise ValueError('Finite independent body equilibrium required')
    return dict(same_scale_score=score,pairs=pairs,maximum_body_equilibrium_relative=worst,
        body_equilibrium_passed=worst<=.01,physical_accepted=False,FEM_error_measured=False)
