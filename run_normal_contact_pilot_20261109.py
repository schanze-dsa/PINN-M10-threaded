"""Actual M10 normal-gradient diagnosis followed by a bounded coupled NN pilot.

Not a hard normal layer or full active-set solver. No field postprocessing,
FEM response labels, accepted-state migration or loading advancement.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS'):
    os.environ[key]='16'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import argparse,json,hashlib,time,subprocess,traceback,zipfile,functools
import numpy as np
from atomic_status import write_json_atomic
from run_m10_multiscale_comparison_20261106 import setup as base_setup,scale_values
from m10_multiscale_trial import physical_score,numerically_admissible
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
SOURCE=R/'best_multiscale_continuation40_20261107_01'
OUT=R/'normal_contact_pilot_20261109_01'
INDEX=P/'continuation_20261109/progress106_index.json'
OPERATOR=R/'stopped276_refresh_20261106_01/operator'
CONFIG=R/'full15_fixed_configuration_20261103_01/selected_configuration.json'
GROUP=R/'thin_area_group_preflight_20261103_01/summary.json'
OWN_OUTPUT=False

def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def setup():
    ctx,_,_=base_setup();saved=json.loads(INDEX.read_text());summary=json.loads((SOURCE/'summary.json').read_text())
    if digest(SOURCE/'summary.json')!=saved['summary_sha256'] or summary.get('remaining_original_optimizer_updates')!=660 or summary.get('actual_new_updates')!=40:
        raise ValueError('Actual independently replayed final40/remaining660 source required')
    candidate=Path(summary['candidate_path']);chart=Path(summary['force_chart_path'])
    if digest(candidate)!=summary['candidate_sha256'] or digest(SOURCE/'audit/candidate.npz')!=summary['candidate_sha256']:raise ValueError('Final40 raw/replayed candidate differs')
    from architecture_candidate_input import load_architecture_candidate
    data,_=load_architecture_candidate(candidate,ctx)
    pointer=json.loads((SOURCE/'train/optimizer_state.json').read_text())
    if pointer!=summary['actual_optimizer_pointer'] or digest(pointer['raw_path'])!=pointer['raw_sha256']:raise ValueError('Matched source optimizer changed')
    with np.load(pointer['raw_path']) as a:
        if int(a['accepted_updates'])!=40 or not np.array_equal(a['parameters'],data['parameters']):raise ValueError('Actual final40 parameters/damping pair required')
        damping=float(a['damping'])
    owner=json.loads((SOURCE/'pipeline/contract.json').read_text())
    with zipfile.ZipFile(SOURCE/'pipeline/source_snapshot.zip') as z:
        for name,h in owner['source_sha256'].items():
            if z.namelist().count(name)!=1 or hashlib.sha256(z.read(name)).hexdigest()!=h:raise ValueError('Original40 source archive differs')
    ctx.verify_parent_unchanged();return ctx,candidate,chart,damping

def diagnostics(problem,constraints,x):
    from normal_contact_gradient import normal_gradient_channels,normal_activity
    from joint_residual_linearization import JointResidualLinearization
    folder=OUT/'normal_diagnostic';folder.mkdir(exist_ok=False)
    write_json_atomic(folder/'status.json',dict(stage='actual_normal_gradient_channel_diagnosis',pid=os.getpid(),physical_accepted=False))
    value=problem.evaluate(x);channels=normal_gradient_channels(problem,x);n=problem.n
    total=channels['total'];combined=channels['pressure']+channels['mass']+channels['gap']
    relative=float(np.linalg.norm(combined-total)/max(np.linalg.norm(total),1e-30))
    c,J=constraints.value_jacobian(x);scale=np.linalg.norm(J,axis=1)
    if np.any(scale==0):raise ValueError('Unobservable original reaction equality')
    A=J/scale[:,None];S=A@A.T
    project=lambda v:v-A.T@np.linalg.solve(S,A@v)
    lin=JointResidualLinearization(problem,x);normal_cotangent=np.zeros_like(lin.r);normal_cotangent[:n]=lin.r[:n]
    normal_vjp=2*lin.vjp(normal_cotangent)
    vjp_error=float(np.linalg.norm(normal_vjp-total)/max(np.linalg.norm(total),1e-30))
    gap=value['raw']['kinematics'][:n];mass=value['raw']['kinematics'][3*n:]
    old=np.asarray(problem.scales['normal_multiplier_history_MPa']);active=normal_activity(gap,old,problem.controls['kn'])
    opening=np.zeros_like(lin.r);opening[:n]=np.where(active,0.,lin.r[:n]);g_open=2*lin.vjp(opening);g_closed=total-g_open
    only_friction=dict(normal=0.,friction=1.,penetration=0.,retained_reaction=0.)
    g_friction=problem.evaluate(x,term_weights=only_friction)['gradient']
    pn=project(total);pf=project(g_friction)
    cosine=lambda a,b:float(a@b/np.linalg.norm(a)/np.linalg.norm(b)) if np.linalg.norm(a)>0 and np.linalg.norm(b)>0 else None
    checks=[]
    directions=[np.random.default_rng(209).normal(size=len(x)),pn.copy()]
    for number,d in enumerate(directions):
        if np.linalg.norm(d)==0:continue
        d/=np.linalg.norm(d)
        for epsilon in (3e-8,1e-8):
            try:
                plus=problem.evaluate(x+epsilon*d)['terms']['normal'];minus=problem.evaluate(x-epsilon*d)['terms']['normal']
                fd=(plus-minus)/(2*epsilon);ad=float(total@d)
                checks.append(dict(direction=number,epsilon=epsilon,adjoint=ad,finite_difference=fd,
                    relative_error=abs(fd-ad)/max(abs(fd),abs(ad),1e-9)))
            except ValueError as error:checks.append(dict(direction=number,epsilon=epsilon,error=str(error),relative_error=None))
    pressure_root=problem.root.numpy()+problem.root_gain.numpy()*(problem._outputs(problem.x*0+x).numpy()-problem.y0.numpy())[:,0]
    hidden=[];k=0;outputs=[]
    for cid,coords in zip(np.unique(problem.pair_ids),problem.coordinates):
        coords=coords.numpy();y=np.concatenate([coords]+[v for f in problem.feature_frequencies for v in (np.sin(np.pi*f*coords),np.cos(np.pi*f*coords))],axis=1) if problem.feature_frequencies else coords
        layer_reports=[]
        for layer,(a,b) in enumerate(zip((problem.input_width,)+problem.hidden,problem.hidden+(3,))):
            W=x[k:k+a*b].reshape(a,b);k+=a*b;bias=x[k:k+b];k+=b;y=y@W+bias
            if layer<len(problem.hidden):
                y=np.tanh(y);layer_reports.append(dict(layer=layer,absolute_activation_above_099_fraction=float(np.mean(abs(y)>.99))))
        outputs.append(y);hidden.append(dict(pair=int(cid),layers=layer_reports))
    np.testing.assert_allclose(np.concatenate(outputs),problem._outputs(problem.x*0+x).numpy(),rtol=1e-10,atol=1e-10)
    np.savez_compressed(folder/'raw_gradient_channels.npz',parameters=x,normal_gradient=total,direct_pressure_gradient=channels['pressure'],
        mass_feedback_gradient=channels['mass'],gap_feedback_gradient=channels['gap'],opening_normal_gradient=g_open,
        closed_normal_gradient=g_closed,friction_gradient=g_friction,equality_J=J,equality_residual=c,normal_active_mask=active,
        gap_mm=gap,current_mass_mm2=mass,pressure_root=pressure_root,normal_weighted_residual=lin.r[:n])
    passed=relative<1e-4 and vjp_error<1e-4 and bool(checks) and all(v['relative_error'] is not None and v['relative_error']<1e-4 for v in checks)
    report=dict(stage='complete_actual_normal_gradient_diagnosis',normal_energy=value['terms']['normal'],full_loss=value['loss'],
        channel_closure_relative_error=relative,normal_VJP_relative_error=vjp_error,finite_difference_checks=checks,
        gradient_norms={name:float(np.linalg.norm(v)) for name,v in channels.items()},
        projected_normal_gradient_norm=float(np.linalg.norm(pn)),projected_friction_gradient_norm=float(np.linalg.norm(pf)),
        projected_normal_friction_cosine=cosine(pn,pf),direct_pressure_gap_cosine=cosine(channels['pressure'],channels['gap']),
        inactive_normal_energy_fraction=float(np.sum(lin.r[:n][~active]**2)/np.sum(lin.r[:n]**2)),
        normal_active_nodes=int(active.sum()),normal_inactive_nodes=int((~active).sum()),
        root_abs_quantiles=np.quantile(abs(pressure_root),[0,.01,.5,.99,1]).tolist(),hidden_saturation=hidden,
        passed=passed,threshold=1e-4,diagnostic_scope='current cached coupled NN model; not independent native certification',
        hard_active_set_layer_implemented=False,physical_accepted=False)
    write_json_atomic(folder/'summary.json',report);write_json_atomic(folder/'status.json',report)
    if not passed:raise ValueError('Actual normal gradient diagnosis failed; no normal pilot direction allowed')
    problem.evaluate(x)

def solve():
    import train_joint_current_increment_20261102 as train
    from solve_current_m10_increment import solve_current_increment
    from normal_leading_correction import normal_leading_gauss_newton
    ctx,candidate,chart,damping=setup();config=json.loads(CONFIG.read_text());group=json.loads(GROUP.read_text())
    if config.get('configuration_search_closed') is not True or group.get('passed') is not True or group.get('selected_count')!=24:raise ValueError('Original selected configuration required')
    with np.load(candidate) as a:n=len(a['contact_keys'])
    def hook(problem,constraints,x):
        diagnostics(problem,constraints,x)
        normal_weights=dict(normal=1.,friction=0.,penetration=0.,retained_reaction=0.)
        train.GN_SOLVER_OVERRIDE=functools.partial(normal_leading_gauss_newton,
            normal_evaluate=lambda z:problem.evaluate(z,term_weights=normal_weights),normal_count=n)
    train.AFTER_PREFLIGHT=hook
    train.GN_SOLVER_DESCRIPTION='Normal active-branch GN direction; unchanged original full-loss monotone filter; not a hard normal layer'
    train.GN_SOLVER_SOURCES=[Path(__file__).name,'normal_contact_gradient.py','normal_leading_correction.py']
    solve_current_increment(ctx,OPERATOR,R/'stopped276_refresh_20261106_01/initial_replay',chart,OUT/'train',config['settings'],
        np.asarray(group['selected_keys'],np.int64),max_updates=3,resume_checkpoint=candidate,
        component_ceiling_path=SOURCE/'train/component_ceiling.json',initial_damping=damping,feature_frequencies=(1,2,4,8))

def latest():
    from adopt_existing_increment import _last_complete_record
    row=_last_complete_record(OUT/'train/loss.jsonl')
    if row is None or digest(row['raw_path'])!=row['raw_sha256']:raise ValueError('No exact complete diagnostic-pilot candidate')
    if isinstance(row['local_update'],bool) or not isinstance(row['local_update'],int) or not 0<=row['local_update']<=11:raise ValueError('Original3GN plus8 restoration allocation exceeded')
    return row

def audit():
    from architecture_physical_replay import audit_architecture_candidate
    ctx,*_=setup();row=latest();write_json_atomic(OUT/'selected_proposal.json',row)
    audit_architecture_candidate(row['raw_path'],ctx,OUT/'audit',workers=4,bulk_threads=4,bulk_batch_size=128)

def compare():
    ctx,candidate,chart,damping=setup();row=latest();scales=scale_values(chart,candidate)
    before=physical_score(SOURCE/'audit',scales);after=physical_score(OUT/'audit',scales)
    ceilings=json.loads((SOURCE/'train/component_ceiling.json').read_text())['ceilings']
    admissible=numerically_admissible(row['terms'],ceilings=ceilings,reaction_linf=row['retained_reaction_linf_N'],
        derivatives_passed=json.loads((OUT/'normal_diagnostic/summary.json').read_text())['passed'])
    result=dict(stage='complete_normal_contact_pilot_unaccepted',before=before,after=after,actual_new_updates=row['local_update'],
        remaining_original_optimizer_updates=660-row['local_update'],winner_lineage_optimizer_updates=328+row['local_update'],
        total_budget_spent=340+row['local_update'],candidate_path=row['raw_path'],candidate_sha256=row['raw_sha256'],force_chart_path=str(OUT/'train/frozen_parameterization.npz'),
        contact_score_reduction_percent=100*(1-after['same_scale_score']/before['same_scale_score']),numerically_admissible=admissible,
        hard_normal_layer_implemented=False,physical_accepted=False,full15deg_ready=False,load_advancement_enabled=False,FEM_error_measured=False,
        scope='bounded normal-branch NN-space correction with original full objective; independent full physics, not accepted contact solve')
    write_json_atomic(OUT/'summary.json',result);return result

def main(prepare_only=False):
    global OWN_OUTPUT
    from m10_compute_ownership import assert_m10_compute_available
    assert_m10_compute_available(P);ctx,candidate,chart,damping=setup()
    from validated_increment_operator import validate_increment_operator
    validate_increment_operator(OPERATOR,ctx,P)
    if prepare_only:
        print(json.dumps(dict(stage='actual_final40_normal_pilot_seed_verified',candidate_sha256=digest(candidate),damping=damping,remaining=660,physical_accepted=False)));return
    OUT.mkdir(exist_ok=False);OWN_OUTPUT=True;watch=OUT/'pipeline';watch.mkdir();started=time.monotonic()
    from build_accepted_configuration_operator_20261104 import local_source_closure
    hashes={name:digest(P/name) for name in local_source_closure(Path(__file__).name)}
    pointer=json.loads((SOURCE/'train/optimizer_state.json').read_text())
    files=[INDEX,SOURCE/'summary.json',SOURCE/'pipeline/contract.json',SOURCE/'pipeline/source_snapshot.zip',SOURCE/'train/optimizer_state.json',
        Path(pointer['raw_path']),candidate,chart,SOURCE/'train/component_ceiling.json',CONFIG,GROUP]
    inputs={str(f):digest(f) for f in files}
    write_json_atomic(watch/'contract.json',dict(controller_pid=os.getpid(),source_sha256=hashes,input_sha256=inputs,
        source_candidate=str(candidate),source_chart=str(chart),initial_damping=damping,original_budget_remaining=660,maximum_GN_updates=3,maximum_restoration_updates=8,
        model_physics_changed=False,full_objective_monotonicity_required=True,direction_objective='normal branch residual',
        hard_normal_layer_implemented=False,no_after_the_fact_force_zeroing=True,all_inventory_retained=True,
        physical_accepted=False,full15deg_ready=False,FEM_field_labels=False))
    with zipfile.ZipFile(watch/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in hashes:z.write(P/name,name)
    def state(stage,**details):
        ctx.verify_parent_unchanged()
        if any(digest(P/f)!=h for f,h in hashes.items()) or any(digest(f)!=h for f,h in inputs.items()):raise ValueError('Active normal-pilot source/input changed')
        write_json_atomic(watch/'status.json',dict(stage=stage,pid=os.getpid(),elapsed=time.monotonic()-started,physical_accepted=False,
            accepted_steps=ctx.accepted_steps,target_angle_deg=ctx.target_angle_deg,full15deg_ready=False,**details))
    solve_failed=False
    for phase in ['solve','audit']:
        state('starting_'+phase)
        with (watch/(phase+'.stdout.log')).open('x') as out,(watch/(phase+'.stderr.log')).open('x') as err:
            child=subprocess.Popen([os.sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--phase',phase],cwd=P,
                stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            state('running_'+phase,child_pid=child.pid);code=child.wait()
        if code:
            write_json_atomic(watch/('failure_'+phase+'.json'),dict(exit_code=code,physical_accepted=False))
            if phase=='solve' and (OUT/'train/loss.jsonl').is_file():solve_failed=True
            else:raise RuntimeError('Normal diagnostic/pilot phase failed; preserve evidence: '+phase)
    result=compare();state('complete_normal_pilot_unaccepted_solve_failed' if solve_failed else result['stage'],
        remaining_original_optimizer_updates=result['remaining_original_optimizer_updates'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['solve','audit']);parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    try:
        if args.phase=='solve':solve()
        elif args.phase=='audit':audit()
        else:main(args.prepare_only)
    except Exception:
        owner=OUT/'pipeline/contract.json'
        own_child=args.phase is not None and owner.is_file() and json.loads(owner.read_text()).get('controller_pid')==os.getppid()
        if OUT.exists() and (OWN_OUTPUT or own_child):
            folder=OUT/'pipeline';folder.mkdir(exist_ok=True);failure=dict(error=traceback.format_exc(),physical_accepted=False,full15deg_ready=False)
            write_json_atomic(folder/('exception_%s_%d.json'%(args.phase,os.getpid())),failure)
            if args.phase is None:write_json_atomic(folder/'status.json',dict(stage='failed_normal_contact_pilot',**failure))
        raise
