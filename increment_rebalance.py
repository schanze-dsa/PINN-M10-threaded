"""Reintegrate and re-equilibrate actual same-load candidates at fixed NN force.

Default hooks use the current nonlinear material/contact replay and full
unsymmetric M10 KKT. Each attempted correction is independently re-searched;
linear convergence is never promoted to nonlinear or load acceptance. Support
loss, failed quadrature and unresolved transitions retain their raw evidence.
"""
from pathlib import Path
from argparse import Namespace
import hashlib,json,math,traceback
import numpy as np
from atomic_status import write_json_atomic
from increment_candidate_input import load_increment_candidate
from increment_configuration import increment_metadata,require_increment_identity
P=Path(__file__).resolve().parent


def _default_audit(candidate,context,output):
    from increment_physical_replay import audit_candidate
    return audit_candidate(candidate,context,output)


def _default_operator(audit,context,output):
    from build_increment_operator import pipeline
    from validated_increment_operator import validate_increment_operator
    sha=hashlib.sha256((audit/'candidate.npz').read_bytes()).hexdigest()
    pipeline(Namespace(audit=audit,root=output,store=context.store.root,target=context.target_angle_deg,candidate_sha=sha,stage=None))
    validate_increment_operator(output,context,P)
    return output


def _measure(context,folder,candidate):
    report=json.loads((folder/'summary.json').read_text());require_increment_identity(context,report)
    sha=hashlib.sha256(Path(candidate).read_bytes()).hexdigest()
    if report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False or report.get('candidate_sha256')!=sha:
        raise ValueError('Independent same-candidate nonlinear replay required')
    if hashlib.sha256((folder/'candidate.npz').read_bytes()).hexdigest()!=sha:raise ValueError('Replayed raw candidate differs')
    bodies=report.get('bodies',[]);contacts=report.get('contacts',[])
    if sorted(v['body'] for v in bodies)!=list(context.body_ids) or not contacts or any(v.get('physics_evaluation_complete') is not True or v.get('failures')!=0 for v in contacts):raise ValueError('Incomplete independent nonlinear evaluation')
    if any(v.get('loaded_lost_keys')!=[] for v in report.get('geometry',[])):raise ValueError('Loaded support loss requires an independently solved event')
    values=np.array([v['nonlinear_equilibrium_relative'] for v in bodies],float)
    remote=np.asarray([] if report.get('remote_constraint_error') is None else report['remote_constraint_error'],float)
    if not np.isfinite(values).all() or np.any(values<0) or not np.isfinite(remote).all() or remote.shape!=((5,) if 3 in context.body_ids else (0,)):
        raise ValueError('Finite physical body equilibrium and actual remote constraints required')
    worst=float(values.max());constraint=float(np.max(abs(remote),initial=0.))
    return dict(merit=max(worst/.01,constraint/1.e-10),worst_equilibrium_relative=worst,
        remote_constraint_linf=constraint,nonlinear_equilibrium_verified=bool(worst<=.01 and constraint<=1.e-10))


def rebalance_candidate(context,candidate,output,*,initial_audit=None,audit_candidate=_default_audit,
                        build_operator=_default_operator,displacement_radius_mm=.0002,max_iterations=12):
    if not math.isfinite(displacement_radius_mm) or not 0<displacement_radius_mm<=.0002 or isinstance(max_iterations,bool) or not isinstance(max_iterations,int) or max_iterations<1:
        raise ValueError('Original displacement radius and positive finite Newton safety ceiling required')
    candidate=Path(candidate);output=Path(output);output.mkdir(exist_ok=False);meta=increment_metadata(context)
    write_json_atomic(output/'contract.json',dict(**meta,initial_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),max_iterations=max_iterations,
        displacement_radius_mm=displacement_radius_mm,NN_force_changed=False,FEM_field_labels=False))
    def state(stage,**more):
        value=dict(stage=stage,**meta,physical_accepted=False,load_advancement_enabled=False,**more)
        write_json_atomic(output/'status.json',value);return value
    try:
        load_increment_candidate(candidate,context)
        audit=Path(initial_audit) if initial_audit is not None else output/'initial_audit'
        if initial_audit is None:audit_candidate(candidate,context,audit)
        metric=_measure(context,audit,candidate)
        for iteration in range(max_iterations+1):
            context.verify_parent_unchanged()
            if metric['nonlinear_equilibrium_verified']:
                result=state('complete_same_load_nonlinear_rebalance_unaccepted',candidate_path=str(candidate),audit_path=str(audit),newton_updates=iteration,**metric)
                write_json_atomic(output/'summary.json',result);return result
            if iteration==max_iterations:raise RuntimeError('Nonlinear rebalance safety ceiling; no load or material history accepted')
            step=output/('newton_%03d'%iteration);step.mkdir()
            state('building_actual_current_KKT',iteration=iteration,**metric)
            operator=Path(build_operator(audit,context,step/'operator'))
            linear=json.loads((operator/'global/summary.json').read_text())
            if linear.get('candidate_sha256')!=hashlib.sha256(candidate.read_bytes()).hexdigest() or not np.isfinite(linear['newton_linear_residual']) or linear['newton_linear_residual']>=1.e-8:
                raise ValueError('Actual same-candidate Newton linear solve not verified')
            with np.load(operator/'global/raw.npz') as raw:
                du=raw['du_linear_unaccepted_mm'].copy();fixed=raw['fixed_dofs'].copy()
            current,_=load_increment_candidate(candidate,context);names=['body%d_u'%b for b in context.body_ids]
            n=sum(current[name].size for name in names)
            if du.shape!=(n,) or not np.isfinite(du).all() or fixed.dtype.kind not in 'iu' or np.any(fixed<0) or np.any(fixed>=n) or np.any(du[fixed]!=0):raise ValueError('Invalid actual constrained Newton direction')
            norm=float(np.max(abs(du),initial=0.))
            if norm==0:raise RuntimeError('Zero Newton direction with failed independent nonlinear equilibrium')
            scale=min(1.,displacement_radius_mm/norm);improved=False
            for cut in range(7):
                alpha=scale*2.**(-cut);trial=step/('trial_%02d'%cut);trial.mkdir()
                data={k:v.copy() for k,v in current.items()};first=0
                for name in names:
                    count=data[name].size;data[name]+=alpha*du[first:first+count].reshape(data[name].shape);first+=count
                file=trial/'candidate.npz';np.savez_compressed(file,**data)
                state('independent_nonlinear_correction_replay',iteration=iteration,cutback=cut,alpha=alpha,**metric)
                audit_candidate(file,context,trial/'audit');value=_measure(context,trial/'audit',file)
                write_json_atomic(trial/'decision.json',dict(previous=metric,current=value,alpha=alpha,correction_retained=value['merit']<metric['merit'],load_accepted=False))
                if value['merit']<metric['merit']:
                    candidate=file;audit=trial/'audit';metric=value;improved=True;break
            if not improved:raise RuntimeError('No independently improving current nonlinear correction; raw trials retained')
    except Exception:
        state('failed_same_load_nonlinear_rebalance',error=traceback.format_exc());raise
