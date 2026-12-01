"""One owner for current-configuration refresh and actual NN continuation.

Uses the same accepted parent/.03deg and remaining659 total NN updates.
No architecture ablation, signed-corrector seed, FEM labels or load commits.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS'):os.environ[name]='16'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import argparse,json,time,hashlib,subprocess,traceback,zipfile
import numpy as np
from atomic_status import write_json_atomic
from increment_state_store import IncrementStateStore
from increment_audit_context import IncrementAuditContext
from architecture_rebalance import rebalance_architecture_candidate
from architecture_physical_replay import audit_architecture_candidate
from architecture_candidate_input import load_architecture_candidate
from outer_replay_input import validate_outer_replay
from same_load_outer_loop import continue_same_load
from build_increment_operator import pipeline as build_current_operator
from validated_increment_operator import validate_increment_operator
from run_normal_contact_pilot_20261109 import setup as final40_setup,SOURCE,CONFIG,GROUP
from run_m10_multiscale_comparison_20261106 import scale_values
from m10_multiscale_trial import physical_score
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
OUT=R/'same_load_outer_continuation_20261110_01'
STORE=R/'joint_increment_state_store_20261102_v2'
OWN=False


def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def context(parent):
    store=IncrementStateStore(STORE,json.loads((STORE/'contract.json').read_text()))
    return IncrementAuditContext(store,.03,dict(angle_deg=.03,history=dict(parent_id=parent)))


def describe(ctx,seed):
    data,report,signature=validate_outer_replay(ctx,seed['candidate_path'],seed['audit_path'])
    scales=scale_values(seed['force_chart_path'],seed['candidate_path']);score=physical_score(seed['audit_path'],scales)
    normal=json.loads((P/'acceptance_contracts/m10_native_normal_v2_20261103.json').read_text())
    normal_ok=all(v['augmented_normal_RMS_MPa']/scales[v['pair']][0]<=.02 for v in score['pairs'])
    friction_ok=all(v['friction_RMS_MPa']/scales[v['pair']][1]<=.02 for v in score['pairs'])
    geometry_ok=all(v['max_penetration_mm']<=normal['pairs'][str(v['pair'])]['tolerance_mm'] for v in report['geometry'])
    cone_ok=all(v['max_cone_excess_MPa']<=1e-10 for v in report['contacts'])
    remote=np.asarray(report['remote_constraint_error'],float);remote_ok=remote.shape==(5,) and np.isfinite(remote).all() and np.max(abs(remote))<=1e-10
    return dict(field_sha256=signature,score=score['same_scale_score'],physical_metrics=score,
        numerical_normal_passed=bool(normal_ok),numerical_friction_passed=bool(friction_ok),
        contact_numeric_passed=bool(normal_ok and friction_ok and geometry_ok and cone_ok and remote_ok and score['body_equilibrium_passed']),
        physical_accepted=False,FEM_error_measured=False)


def execute_phase(request):
    packet=json.loads(Path(request).read_text());ctx=context(packet['parent_id']);seed=packet['seed'];output=Path(packet['output']);phase=packet['phase']
    for file,sha in packet['input_sha256'].items():
        if digest(file)!=sha:raise ValueError('Phase input changed: '+file)
    result_path=Path(request).parent/'result.json'
    if phase=='rebalance':
        result=rebalance_architecture_candidate(ctx,seed['candidate_path'],output,initial_audit=seed['audit_path'])
    elif phase=='build':
        from argparse import Namespace
        sha=digest(Path(seed['audit_path'])/'candidate.npz')
        build_current_operator(Namespace(root=output,audit=Path(seed['audit_path']),store=STORE,target=.03,candidate_sha=sha,stage=None))
        validate_increment_operator(output,ctx,P);result=dict(operator_path=str(output),physical_accepted=False)
    elif phase=='replay':
        audit_architecture_candidate(seed['candidate_path'],ctx,output,workers=4,bulk_threads=4,bulk_batch_size=128)
        result=dict(audit_path=str(output),physical_accepted=False)
    elif phase=='train':
        import train_joint_current_increment_20261102 as train
        from solve_current_m10_increment import solve_current_increment
        from adopt_existing_increment import _last_complete_record
        config=json.loads(CONFIG.read_text());group=json.loads(GROUP.read_text());remaining=int(packet['remaining'])
        train.PREFLIGHT_ONLY=False;train.AFTER_PREFLIGHT=None;train.GN_SOLVER_OVERRIDE=None
        train.GN_SOLVER_DESCRIPTION='Original complete-residual NN GN; same-load current-configuration outer continuation'
        train.GN_SOLVER_SOURCES=[Path(__file__).name,'outer_update_budget.py','same_load_outer_loop.py']
        failed=False
        try:
            solve_current_increment(ctx,Path(packet['operator']),Path(seed['audit_path']),Path(seed['force_chart_path']),output,
                config['settings'],np.asarray(group['selected_keys'],np.int64),max_updates=remaining,resume_checkpoint=None,
                component_ceiling_path=SOURCE/'train/component_ceiling.json',initial_damping=float(seed['damping']),
                feature_frequencies=(1,2,4,8),total_update_limit=remaining,stop_on_contact_target=True)
        except Exception:
            write_json_atomic(Path(request).parent/'optimizer_failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
            if not (output/'loss.jsonl').exists():raise
            failed=True
        row=_last_complete_record(output/'loss.jsonl')
        if row is None or digest(row['raw_path'])!=row['raw_sha256']:raise ValueError('No complete exact own NN checkpoint to replay')
        count=row['local_update']
        if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=remaining:raise ValueError('Shared original update budget exceeded')
        damping=float(seed['damping']);matched=False;pointer=None
        file=output/'optimizer_state.json'
        if file.exists():
            pointer=json.loads(file.read_text())
            if digest(pointer['raw_path'])!=pointer['raw_sha256']:raise ValueError('Actual saved optimizer state changed')
            with np.load(pointer['raw_path']) as raw,np.load(row['raw_path']) as candidate:
                damping=float(raw['damping']);matched=bool(np.array_equal(raw['parameters'],candidate['parameters']))
        result=dict(candidate_path=row['raw_path'],force_chart_path=str(output/'frozen_parameterization.npz'),actual_optimizer_updates=count,
            damping=damping,optimizer_parameters_match_saved_final_candidate=matched,optimizer_pointer=pointer,
            exact_optimizer_trajectory_resumed=False,solver_failed=failed,physical_accepted=False)
    else:raise ValueError('Unknown serial outer phase')
    ctx.verify_parent_unchanged();write_json_atomic(result_path,result)


class ActualOperations:
    def __init__(self,ctx,verify_sources):self.ctx=ctx;self.verify_sources=verify_sources
    describe=staticmethod(describe)
    def phase(self,name,ctx,seed,output,**extra):
        self.verify_sources();ctx.verify_parent_unchanged();output=Path(output);watch=output.with_name(output.name+'.job');watch.mkdir()
        files=[Path(seed['candidate_path']),Path(seed['force_chart_path'])]
        if seed.get('audit_path'):files += [Path(seed['audit_path'])/'candidate.npz',Path(seed['audit_path'])/'contract.json',Path(seed['audit_path'])/'summary.json']
        packet=dict(phase=name,parent_id=ctx.parent_id,seed=seed,output=str(output),input_sha256={str(f):digest(f) for f in files},**extra)
        request=watch/'request.json';write_json_atomic(request,packet)
        with (watch/'stdout.log').open('x') as out,(watch/'stderr.log').open('x') as err:
            child=subprocess.Popen([os.sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--request',str(request)],cwd=P,
                stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write_json_atomic(watch/'status.json',dict(stage='running_'+name,child_pid=child.pid,physical_accepted=False))
            code=child.wait()
        self.verify_sources();ctx.verify_parent_unchanged()
        if code:
            write_json_atomic(watch/'status.json',dict(stage='failed_'+name,exit_code=code,physical_accepted=False))
            raise RuntimeError('Actual same-load phase failed: '+name+'; raw logs retained')
        write_json_atomic(watch/'status.json',dict(stage='complete_'+name,physical_accepted=False))
        return json.loads((watch/'result.json').read_text())
    def rebalance(self,ctx,seed,output):return self.phase('rebalance',ctx,seed,output)
    def build(self,ctx,seed,output):return self.phase('build',ctx,seed,output)['operator_path']
    def train(self,ctx,operator,seed,output,remaining):return self.phase('train',ctx,seed,output,operator=str(operator),remaining=remaining)
    def replay(self,ctx,seed,output):return self.phase('replay',ctx,seed,output)['audit_path']


def main(prepare_only=False):
    global OWN
    from m10_compute_ownership import assert_m10_compute_available
    from build_accepted_configuration_operator_20261104 import local_source_closure
    assert_m10_compute_available(P);ctx,candidate,chart,damping=final40_setup()
    seed=dict(candidate_path=str(candidate),force_chart_path=str(chart),audit_path=str(SOURCE/'audit'),damping=damping)
    initial=describe(ctx,seed)
    if prepare_only:
        print(json.dumps(dict(stage='same_load_outer_seed_and_existing_replay_verified',initial=initial,remaining_updates=659,
                             target_angle_deg=.03,physical_accepted=False)));return
    OUT.mkdir(exist_ok=False);OWN=True;started=time.monotonic()
    sources={name:digest(P/name) for name in local_source_closure(Path(__file__).name)}
    files=[candidate,chart,SOURCE/'summary.json',SOURCE/'audit/summary.json',SOURCE/'train/component_ceiling.json',CONFIG,GROUP,
        P/'continuation_20261110/progress112_index.json']
    inputs={str(f):digest(f) for f in files}
    write_json_atomic(OUT/'contract.json',dict(source_sha256=sources,input_sha256=inputs,parent_id=ctx.parent_id,target_angle_deg=.03,
        same_load_only=True,remaining_total_NN_updates=659,maximum_outer_refreshes=8,source_seed=seed,
        radius_per_verified_current_configuration_mm=.0002,full15deg_ready=False,physical_accepted=False,FEM_field_labels=False))
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in sources:z.write(P/name,name)
    def verify():
        if any(digest(P/name)!=h for name,h in sources.items()) or any(digest(name)!=h for name,h in inputs.items()):raise ValueError('Frozen same-load outer source/input changed')
        ctx.verify_parent_unchanged()
    verify();write_json_atomic(OUT/'status.json',dict(stage='running_real_same_load_outer_continuation',pid=os.getpid(),
        parent_id=ctx.parent_id,target_angle_deg=.03,physical_accepted=False,full15deg_ready=False))
    result=continue_same_load(ctx,seed,OUT/'numerical',ActualOperations(ctx,verify),remaining_updates=659,max_refreshes=8)
    verify();write_json_atomic(OUT/'summary.json',result)
    write_json_atomic(OUT/'status.json',dict(stage=result['stage'],elapsed=time.monotonic()-started,
        remaining_updates=result['remaining_updates'],actual_optimizer_updates=result['actual_optimizer_updates'],physical_accepted=False,full15deg_ready=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--request',type=Path);args=parser.parse_args()
    try:execute_phase(args.request) if args.request else main(args.prepare_only)
    except Exception:
        if OWN:write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False,load_advancement_enabled=False))
        raise
