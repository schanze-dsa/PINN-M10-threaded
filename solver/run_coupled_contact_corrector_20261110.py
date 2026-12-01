"""Serial actual M10 implicit contact corrector; NOT a new NN training run.

Preserve exact final40 network seed. A new nonlinear force-space algorithm
tests the original-law coupled closure at the same .03deg target. Raw algebraic
iterates never become accepted loading states or claimed neural predictions.
"""
from pathlib import Path
from m10_release_paths import DATA_ROOT
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS'):os.environ[name]='16'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import argparse,json,time,hashlib,traceback,subprocess,zipfile
import numpy as np
from atomic_status import write_json_atomic
from run_normal_contact_pilot_20261109 import setup as final40_setup,OPERATOR,CONFIG,GROUP,SOURCE
from run_m10_multiscale_comparison_20261106 import scale_values
from coupled_contact_corrector import CoupledContactSystem,semismooth_solve,finalize_contact_solution,contact_law
from corrector_candidate_input import corrector_arrays,load_corrector_candidate,audit_corrector_candidate
from m10_multiscale_trial import physical_score
P=Path(__file__).resolve().parent
R=DATA_ROOT
OUT=R/'coupled_contact_corrector_20261110_01'
OWN=False
RETRY_FROM=None


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(value,system):
    return dict(merit=value['merit'],residual_linf=float(np.max(abs(value['residual']),initial=0)),
        auxiliary_tensile_nodes=int(np.count_nonzero(value['raw']['auxiliary_forces_N'][:,0]<0)),
        normal_active=int(value['law']['active'].sum()),sliding=int(value['law']['sliding'].sum()),
        retained_reaction_linf_N=float(np.max(abs(value['raw']['reactions'][system.response.physical_constraints:]),initial=0)),
        max_du_mm=float(np.max(abs(value['raw']['displacement']-getattr(system.response,'trust_reference_u0',system.response.u0)))),
        minimum_current_area_mm2=float(value['raw']['kinematics'][3*system.n:].min()),physical_accepted=False,neural_updates=0)


def execute_corrector(problem,constraints,x,context,seed_path):
    folder=OUT/'corrector';folder.mkdir(exist_ok=False);started=time.monotonic()
    def state(stage,**extra):
        context.verify_parent_unchanged()
        write_json_atomic(folder/'status.json',{**dict(stage=stage,pid=os.getpid(),elapsed=time.monotonic()-started,
            accepted_steps=0,physical_accepted=False,neural_updates=0,full15deg_ready=False),**extra})
    seed=problem.evaluate(x);n=problem.n;gc=problem.response.gauge_count
    force_scale=problem.area.numpy()[:,None]*np.column_stack([problem.pscale.numpy(),problem.tscale.numpy(),problem.tscale.numpy()])
    weights=np.broadcast_to(np.sqrt(problem.weights.numpy())[:,None],(n,3)).copy()
    controls=dict(mu=problem.mu.numpy(),**problem.controls)
    system=CoupledContactSystem(problem.response,prior_elastic_slip=problem.prior.numpy(),normal_history=problem.scales['normal_multiplier_history_MPa'],
        controls=controls,force_scale=force_scale,residual_scale=weights,gauge_gain=problem.gauge_gain,
        reaction_scale=problem.reaction_scale*np.sqrt(gc) if gc else problem.reaction_scale,
        displacement_radius_mm=problem.displacement_radius_mm,reaction_map=constraints.map)
    z=system.encode(seed['raw']['multipliers_N'],seed['raw']['gauge_increment']);value=system.evaluate(z)
    np.testing.assert_allclose(value['raw']['displacement'],seed['raw']['displacement'],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(value['raw']['kinematics'],seed['raw']['kinematics'],rtol=1e-12,atol=1e-12)
    from joint_contact_residual import current_contact_residual
    original=current_contact_residual(seed['raw']['multipliers_N'],seed['raw']['kinematics'],problem.prior,
        **controls,**problem.normal_options)
    q=seed['raw']['multipliers_N']/seed['raw']['kinematics'][3*n:,None]
    np.testing.assert_allclose(original['normal'],q[:,0]-value['law']['coefficient_MPa'][:,0],rtol=1e-10,atol=1e-12)
    # The original tangential residual uses the NN pressure, while this implicit
    # law uses the normal-law pressure. Away from a root they generally differ!
    # Compare instead at the law output with the same geometry (both use p_law).
    exact=current_contact_residual(value['law']['multipliers_N'],seed['raw']['kinematics'],problem.prior,**controls,**problem.normal_options)
    np.testing.assert_allclose(exact['normal'],0.,atol=1e-10)
    np.testing.assert_allclose(exact['friction'],0.,atol=1e-10)
    state('checking_actual_force_space_derivatives',**metric(value,system))
    lin=system.linearize(z,value);rng=np.random.default_rng(1010);d=rng.normal(size=len(z));d/=np.linalg.norm(d)
    ad=lin@d;checks=[]
    for eps in (1e-7,3e-8):
        fd=(system.evaluate(z+eps*d)['residual']-system.evaluate(z-eps*d)['residual'])/(2*eps)
        checks.append(dict(epsilon=eps,relative_error=float(np.linalg.norm(fd-ad)/max(np.linalg.norm(fd),np.linalg.norm(ad),1e-12))))
    w=rng.normal(size=len(z));left=float(w@ad);right=float(d@lin.rmatvec(w));dual=abs(left-right)/max(abs(left),abs(right),1e-9)
    passed=all(c['relative_error']<1e-4 for c in checks) and dual<1e-4
    report=dict(checks=checks,duality_relative_error=dual,threshold=1e-4,passed=passed,
        original_law_at_law_output_matches=True,original_NN_pressure_residual_not_relabelled=True,physical_accepted=False)
    write_json_atomic(folder/'actual_derivative_check.json',report)
    np.savez_compressed(folder/'derivative_raw.npz',auxiliary=z,direction=d,jvp=ad,cotangent=w,vjp=lin.rmatvec(w))
    if not passed:raise ValueError('Actual coupled corrector derivatives failed; no Newton update')
    state('building_contact_gauge_preconditioner')
    lin.preconditioner()
    (folder/'iterates').mkdir();(folder/'trials').mkdir();(folder/'inner').mkdir();trials=[0];inner=[0]
    def update(k,params,v):
        path=folder/'iterates'/('algebraic_%05d.npz'%k)
        np.savez_compressed(path,auxiliary_coordinates=params,auxiliary_forces_N=v['raw']['auxiliary_forces_N'],
            law_forces_N=v['law']['multipliers_N'],displacement=v['raw']['displacement'],kinematics=v['raw']['kinematics'],
            reactions=v['raw']['reactions'],residual=v['residual'],gauge_increment=v['raw']['gauge_increment'])
        row=dict(newton_update=k,path=str(path),sha256=digest(path),**metric(v,system))
        with (folder/'iterations.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        state('solving_coupled_contact',**row)
    def trial(params,v,error):
        trials[0]+=1;row=dict(trial=trials[0],error=None if error is None else str(error),physical_accepted=False)
        raw=v['raw'] if v is not None else error.raw
        path=folder/'trials'/('trial_%05d.npz'%trials[0])
        arrays=dict(auxiliary_coordinates=params)
        if raw is not None:arrays.update({k:v for k,v in raw.items() if isinstance(v,np.ndarray)})
        np.savez_compressed(path,**arrays);row.update(path=str(path),sha256=digest(path))
        if v is not None:row.update(metric(v,system))
        with (folder/'trials.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    def inner_report(row):
        inner[0]+=1;row=dict(row);arrays={k:row.pop(k) for k in ('direction','rhs','progress')}
        path=folder/'inner'/('attempt_%05d.npz'%inner[0]);np.savez_compressed(path,**arrays)
        row.update(path=str(path),sha256=digest(path),elapsed=time.monotonic()-started)
        with (folder/'inner.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        state('checked_coupled_inner_solve',**row)
    state('starting_semismooth_contact')
    result=semismooth_solve(system,z,max_updates=20,on_update=update,on_trial=trial,on_inner=inner_report)
    summary=dict(reason=result['reason'],converged=result['converged'],newton_updates=result['updates'],trials=trials[0],
        original_NN_budget_remaining=659,full15deg_ready=False,**metric(result['evaluation'],system))
    write_json_atomic(folder/'summary.json',summary)
    if not result['converged']:
        state('local_corrector_not_converged',**summary);return
    final=finalize_contact_solution(system,result)
    np.savez_compressed(folder/'final_closure_raw.npz',**final)
    seed_data={k:v.copy() for k,v in np.load(seed_path).items()}
    arrays=corrector_arrays(seed_data,final,seed_path);candidate=OUT/'candidate.npz';np.savez_compressed(candidate,**arrays)
    load_corrector_candidate(candidate,context)
    state('complete_local_corrector_unaccepted',candidate=str(candidate),candidate_sha256=digest(candidate),**summary)


def solve():
    import train_joint_current_increment_20261102 as train
    from solve_current_m10_increment import solve_current_increment
    ctx,candidate,chart,damping=final40_setup();config=json.loads(CONFIG.read_text());group=json.loads(GROUP.read_text())
    train.PREFLIGHT_ONLY=True
    train.AFTER_PREFLIGHT=lambda problem,constraints,x:execute_corrector(problem,constraints,x,ctx,candidate)
    train.GN_SOLVER_OVERRIDE=None;train.GN_SOLVER_DESCRIPTION='No NN optimization: separate coupled physical-corrector hook'
    train.GN_SOLVER_SOURCES=[Path(__file__).name,'coupled_contact_corrector.py','corrector_candidate_input.py']
    solve_current_increment(ctx,OPERATOR,R/'stopped276_refresh_20261106_01/initial_replay',chart,OUT/'startup',config['settings'],
        np.asarray(group['selected_keys'],np.int64),max_updates=1,resume_checkpoint=candidate,
        component_ceiling_path=SOURCE/'train/component_ceiling.json',initial_damping=damping,feature_frequencies=(1,2,4,8))


def audit():
    ctx,*_=final40_setup()
    audit_corrector_candidate(OUT/'candidate.npz',ctx,OUT/'audit',workers=4,bulk_threads=4,bulk_batch_size=128)


def main(prepare_only=False):
    global OWN
    from m10_compute_ownership import assert_m10_compute_available
    from validated_increment_operator import validate_increment_operator
    assert_m10_compute_available(P);ctx,candidate,chart,damping=final40_setup();validate_increment_operator(OPERATOR,ctx,P)
    if prepare_only:
        print(json.dumps(dict(seed_verified=True,candidate_sha256=digest(candidate),original_NN_budget_remaining=659,
            neural_updates=0,physical_accepted=False)));return
    OUT.mkdir(exist_ok=False);OWN=True;watch=OUT/'pipeline';watch.mkdir();started=time.monotonic()
    from build_accepted_configuration_operator_20261104 import local_source_closure
    hashes={name:digest(P/name) for name in local_source_closure(Path(__file__).name)}
    files=[candidate,chart,SOURCE/'summary.json',SOURCE/'train/component_ceiling.json',CONFIG,GROUP,
        P/'continuation_20261110/progress109_index.json']
    if RETRY_FROM is not None:
        prior=json.loads((RETRY_FROM/'pipeline/status.json').read_text())
        previous=json.loads((RETRY_FROM/'pipeline/contract.json').read_text())
        if prior.get('stage')!='failed_solve' or previous.get('source_candidate')!=str(candidate):raise ValueError('Actual same-seed failed attempt required')
        iterations=[json.loads(row) for row in (RETRY_FROM/'corrector/iterations.jsonl').read_text().splitlines() if row.strip()]
        if len(iterations)!=1 or iterations[0]['newton_update']!=0:raise ValueError('A retained Newton update requires explicit iterate adoption, not seed replay')
        files += [RETRY_FROM/'pipeline/status.json',RETRY_FROM/'pipeline/contract.json',RETRY_FROM/'pipeline/source_snapshot.zip',
                  RETRY_FROM/'corrector/iterations.jsonl',Path(iterations[0]['path'])]
    inputs={str(file):digest(file) for file in files}
    write_json_atomic(watch/'contract.json',dict(controller_pid=os.getpid(),source_sha256=hashes,input_sha256=inputs,
        physical_accepted=False,full15deg_ready=False,accepted_steps=0,neural_updates=0,original_NN_budget_remaining=659,
        algorithm='force-consistency semismooth Newton with true-residual checked GMRES',GMRES_budgets=[64,128,256],GMRES_tolerance=.001,
        original_law_unchanged=True,original_trust_radius_mm=.0002,maximum_Newton_updates=20,
        source_candidate=str(candidate),network_predicts_corrected_forces=False,all_inventory_retained=True,FEM_field_labels=False))
    if RETRY_FROM is not None:
        write_json_atomic(watch/'retry_provenance.json',dict(previous_attempt=str(RETRY_FROM),previous_retained_Newton_updates=0,
            same_exact_seed=True,no_neural_weight_reset=True,rerun_startup_checks=True,reason='trial radius precheck and typed support-domain backtracking repair'))
    with zipfile.ZipFile(watch/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in hashes:z.write(P/name,name)
    def state(stage,**extra):
        ctx.verify_parent_unchanged()
        if any(digest(P/name)!=sha for name,sha in hashes.items()) or any(digest(name)!=sha for name,sha in inputs.items()):raise ValueError('Frozen corrector sources/inputs changed')
        write_json_atomic(watch/'status.json',{**dict(stage=stage,pid=os.getpid(),elapsed=time.monotonic()-started,
            accepted_steps=0,physical_accepted=False,full15deg_ready=False,neural_updates=0),**extra})
    for phase in ('solve','audit'):
        if phase=='audit' and not (OUT/'candidate.npz').exists():
            state('stopped_local_closure_failed_no_physical_candidate');return
        with (watch/(phase+'.stdout.log')).open('x') as out,(watch/(phase+'.stderr.log')).open('x') as err:
            child=subprocess.Popen([os.sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--phase',phase,'--output',str(OUT)],cwd=P,
                stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            state('running_'+phase,child_pid=child.pid);code=child.wait()
        if code:
            state('failed_'+phase,exit_code=code);return
    scales=scale_values(chart,candidate);before=physical_score(SOURCE/'audit',scales);after=physical_score(OUT/'audit',scales)
    summary=dict(before=before,after=after,contact_score_reduction_percent=100*(1-after['same_scale_score']/before['same_scale_score']),
        physical_accepted=False,full15deg_ready=False,neural_updates=0,network_predicts_corrected_forces=False,
        original_NN_budget_remaining=659,FEM_error_measured=False,candidate_sha256=digest(OUT/'candidate.npz'))
    write_json_atomic(OUT/'summary.json',summary);state('complete_corrector_and_independent_audit_unaccepted')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['solve','audit']);parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--retry-from',type=Path);args=parser.parse_args()
    if args.output is not None:
        OUT=args.output.resolve()
        if OUT.parent!=R.resolve():raise ValueError('Explicit direct child of the M10 result root required')
    if args.retry_from is not None:RETRY_FROM=args.retry_from.resolve()
    try:
        if args.phase=='solve':solve()
        elif args.phase=='audit':audit()
        else:main(args.prepare_only)
    except Exception:
        owner=OUT/'pipeline/contract.json'
        child=args.phase is not None and owner.exists() and json.loads(owner.read_text()).get('controller_pid')==os.getppid()
        if OWN or child:
            write_json_atomic(OUT/'pipeline'/('exception_%s_%d.json'%(args.phase,os.getpid())),dict(error=traceback.format_exc(),physical_accepted=False))
        raise
