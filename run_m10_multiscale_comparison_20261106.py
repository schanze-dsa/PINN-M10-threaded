"""Dependent M10 optimization: wait for current owner, compare, replay, select.

Both arms start at the same actual276 field on one independently verified
current operator. No extra FEM solve, response labels, accepted-state migration,
load advancement, or automatic15deg task resumption occurs in this experiment.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS'):
    os.environ[key]='16'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import argparse,json,hashlib,time,subprocess,traceback,zipfile
import numpy as np
from atomic_status import write_json_atomic
from increment_state_store import IncrementStateStore
from increment_audit_context import IncrementAuditContext
from increment_configuration import increment_metadata
from m10_multiscale_trial import preparation_ready,trial_start,remaining_budget,physical_score,numerically_admissible

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
PREP=R/'stopped276_refresh_20261106_01'
OUT=R/'m10_multiscale_comparison_20261106_01'
RECOVERY=P/'continuation_20261106_stop_for_optimization.json'
CONFIG=R/'full15_fixed_configuration_20261103_01/selected_configuration.json'
GROUP=R/'thin_area_group_preflight_20261103_01/summary.json'
ARMS={'multiscale':(1,2,4,8),'raw':()}
MAX_GN_UPDATES=12
OWN_OUTPUT=False

def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def setup():
    root=R/'joint_increment_state_store_20261102_v2'
    store=IncrementStateStore(root,json.loads((root/'contract.json').read_text()))
    record=json.loads(RECOVERY.read_text());pair=record['actual_saved_pair']
    ctx=IncrementAuditContext(store,pair['target_angle_deg'],dict(angle_deg=pair['target_angle_deg'],history=dict(parent_id=pair['history_parent_id'])))
    if pair['total_optimizer_updates']!=276 or record['remaining_original_optimizer_updates']!=724:raise ValueError('Actual276/724 lineage required')
    return ctx,record,Path(record['backup_path'])

def preparation_owner_alive():
    command="Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    raw=subprocess.check_output(['powershell.exe','-NoProfile','-Command',command],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    rows=json.loads(raw.decode('utf-8-sig')) if raw.strip() else []
    if isinstance(rows,dict):rows=[rows]
    expected=str(P/'refresh_stopped276_m10_20261106.py').replace('\\','/').lower()
    return any(expected in str(row.get('CommandLine','')).replace('\\','/').lower() for row in rows)

def scale_values(chart_path,candidate_path):
    with np.load(chart_path) as chart,np.load(candidate_path) as candidate:
        ids=candidate['contact_keys'][:,0];values={}
        for cid in np.unique(ids):
            ps=chart['pressure_MPa'][ids==cid];ts=chart['tangent_MPa'][ids==cid]
            if np.ptp(ps)>1e-12 or np.ptp(ts)>1e-12 or np.min(ps)<=0 or np.min(ts)<=0:raise ValueError('Original constant per-pair scales required')
            values[int(cid)]=(float(ps[0]),float(ts[0]))
        return values

def prepare_arm(name):
    ctx,record,backup=setup();ready=json.loads((PREP/'summary.json').read_text())
    from validated_increment_operator import validate_increment_operator
    operator=Path(ready['operator_path']);validate_increment_operator(operator,ctx,P)
    folder=OUT/name;folder.mkdir(exist_ok=False)
    with np.load(operator/'prepared/anchor/candidate.npz') as a:candidate=dict(a)
    start=trial_start(candidate,frequencies=ARMS[name])
    with np.load(operator/'joint/base.npz') as base:
        # Current KKT reaction/gauge baseline, not the previous operator's rows.
        start['current_reactions']=base['reactions'].copy();start['frozen_kinematics']=base['kinematics'].copy()
    start['gauge_increment']=np.zeros(13)
    np.savez_compressed(folder/'start_candidate.npz',**start)
    write_json_atomic(folder/'start_contract.json',dict(**increment_metadata(ctx),raw_candidate_sha256=digest(operator/'prepared/anchor/candidate.npz'),
        feature_frequencies=list(ARMS[name]),force_field_modified=False,initial_weights_randomized=False,
        physical_accepted=False,neural_training=False))

def solve_arm(name):
    from solve_current_m10_increment import solve_current_increment
    ctx,record,backup=setup();ready=json.loads((PREP/'summary.json').read_text())
    config=json.loads(CONFIG.read_text());group=json.loads(GROUP.read_text())
    if config.get('configuration_search_closed') is not True or group.get('passed') is not True or group.get('selected_count')!=24:
        raise ValueError('Actual frozen physical/numerical configuration required')
    solve_current_increment(ctx,ready['operator_path'],ready['audit_path'],backup/'frozen_parameterization.npz',OUT/name/'train',
        config['settings'],np.asarray(group['selected_keys'],np.int64),max_updates=MAX_GN_UPDATES,
        component_ceiling_path=backup/'component_ceiling.json',initial_damping=record['actual_saved_pair']['optimizer_damping'],
        feature_frequencies=ARMS[name])

def selected_proposal(name):
    from adopt_existing_increment import _last_complete_record
    folder=OUT/name;row=_last_complete_record(folder/'train/loss.jsonl')
    if row is None:return dict(candidate_path=str(folder/'start_candidate.npz'),local_updates=0,training_updated=False)
    candidate=Path(row['raw_path'])
    if digest(candidate)!=row['raw_sha256']:raise ValueError('Actual comparison checkpoint changed')
    count=row['local_update']
    if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=MAX_GN_UPDATES+8:
        raise ValueError('Original bounded GN+restoration count exceeded')
    return dict(candidate_path=str(candidate),candidate_sha256=row['raw_sha256'],local_updates=count,training_updated=count>0)

def audit_arm(name):
    from architecture_physical_replay import audit_architecture_candidate
    ctx,record,backup=setup();selected=selected_proposal(name)
    write_json_atomic(OUT/name/'selected_proposal.json',selected)
    audit_architecture_candidate(selected['candidate_path'],ctx,OUT/name/'audit',workers=4,bulk_threads=4,bulk_batch_size=128)

def compare():
    ctx,record,backup=setup();scales=scale_values(backup/'frozen_parameterization.npz',backup/'checkpoint.npz')
    baseline=physical_score(PREP/'initial_replay',scales);results=[]
    initial=[]
    for name in ARMS:
        folder=OUT/name;selected=selected_proposal(name);score=physical_score(folder/'audit',scales)
        metric_file=folder/'train/initial_metrics.json'
        if metric_file.is_file():initial.append(json.loads(metric_file.read_text()))
        from adopt_existing_increment import _last_complete_record
        row=_last_complete_record(folder/'train/loss.jsonl')
        checks=[folder/'train'/file for file in ['gradient_check.json','reaction_constraint_check.json','gauss_newton_actual_derivative_check.json']]
        derivatives_passed=all(f.is_file() and json.loads(f.read_text()).get('passed') is True for f in checks)
        ceilings=json.loads((backup/'component_ceiling.json').read_text())['ceilings']
        admissible=row is not None and numerically_admissible(row['terms'],ceilings=ceilings,
            reaction_linf=row['retained_reaction_linf_N'],derivatives_passed=derivatives_passed)
        results.append(dict(arm=name,feature_frequencies=list(ARMS[name]),**selected,physical=score,numerically_admissible=admissible,
            physical_score_reduction_percent=100*(1-score['same_scale_score']/baseline['same_scale_score'])))
    # Architecture claims require exactly the same physical objective at start.
    if len(initial)!=2:raise ValueError('Both real starts must be evaluated; no architecture ranking after preflight failure')
    np.testing.assert_allclose(initial[0]['loss'],initial[1]['loss'],rtol=1e-10,atol=1e-12)
    for term in initial[0]['terms']:np.testing.assert_allclose(initial[0]['terms'][term],initial[1]['terms'][term],rtol=1e-10,atol=1e-12)
    remaining=remaining_budget(results)
    eligible=[v for v in results if v['training_updated'] and v['numerically_admissible'] and v['physical']['body_equilibrium_passed'] and v['physical']['same_scale_score']<baseline['same_scale_score']]
    best=min(eligible,key=lambda v:v['physical']['same_scale_score']) if eligible else None
    result=dict(stage='complete_real_m10_local_architecture_comparison_unaccepted',**increment_metadata(ctx),baseline=baseline,results=results,
        same_initial_objective_verified=True,remaining_original_optimizer_updates=remaining,best_numerical_proposal=None if best is None else best['arm'],
        physical_accepted=False,load_advancement_enabled=False,full15deg_ready=False,FEM_field_labels=False,FEM_error_measured=False,
        interpretation='Independent current nonlinear augmented-law residuals; no native/history/event/MPC-EAS acceptance or network migration certification')
    write_json_atomic(OUT/'summary.json',result);return result

def main():
    global OWN_OUTPUT
    ctx,record,backup=setup();OUT.mkdir(exist_ok=False);OWN_OUTPUT=True;watch=OUT/'pipeline';watch.mkdir();started=time.monotonic()
    from build_accepted_configuration_operator_20261104 import local_source_closure
    hashes={name:digest(P/name) for name in local_source_closure(Path(__file__).name)}
    inputs={str(f):digest(f) for f in [RECOVERY,CONFIG,GROUP,backup/'checkpoint.npz',backup/'frozen_parameterization.npz',backup/'component_ceiling.json']}
    write_json_atomic(watch/'contract.json',dict(**increment_metadata(ctx),controller_pid=os.getpid(),source_sha256=hashes,input_sha256=inputs,
        predecessor=str(PREP),original_updates=276,remaining_original_safety_updates=724,arms={k:list(v) for k,v in ARMS.items()},
        maximum_GN_updates_each=MAX_GN_UPDATES,maximum_restoration_updates_each=8,total_reserved_updates=40,
        physical_accepted=False,full15_automation_resumed=False,FEM_field_labels=False))
    with zipfile.ZipFile(watch/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in hashes:z.write(P/name,name)
    def state(stage,**extra):
        ctx.verify_parent_unchanged()
        if any(digest(P/f)!=h for f,h in hashes.items()) or any(digest(f)!=h for f,h in inputs.items()):raise ValueError('Dependent optimization source/input changed')
        write_json_atomic(watch/'status.json',dict(stage=stage,pid=os.getpid(),elapsed=time.monotonic()-started,
            **increment_metadata(ctx),physical_accepted=False,full15deg_ready=False,**extra))
    while not preparation_ready(PREP,owner_alive=preparation_owner_alive()):
        state('waiting_existing276_operator_no_training',neural_training=False);time.sleep(30)
    from m10_compute_ownership import assert_m10_compute_available
    assert_m10_compute_available(P)
    ready=json.loads((PREP/'summary.json').read_text())
    from validated_increment_operator import validate_increment_operator
    validate_increment_operator(ready['operator_path'],ctx,P)
    for name in ARMS:
        prepare_arm(name)
        for phase in ('solve','audit'):
            state('starting_'+phase,arm=name,neural_training=phase=='solve')
            with (watch/(name+'_'+phase+'.stdout.log')).open('x') as stdout,(watch/(name+'_'+phase+'.stderr.log')).open('x') as stderr:
                child=subprocess.Popen([os.sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--phase',phase,'--arm',name],
                    cwd=P,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                state('running_'+phase,arm=name,child_pid=child.pid,neural_training=phase=='solve')
                code=child.wait()
            if code:
                write_json_atomic(watch/('failure_'+name+'_'+phase+'.json'),dict(exit_code=code,physical_accepted=False))
                if phase=='audit':raise RuntimeError('Independent replay failed; do not rank or advance')
                # Preserve preflight/solver failure, then audit its actual last
                # raw fields. It never becomes a successful training claim.
    result=compare();state(result['stage'],neural_training=False,remaining_original_optimizer_updates=result['remaining_original_optimizer_updates'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['solve','audit']);parser.add_argument('--arm',choices=list(ARMS));args=parser.parse_args()
    try:
        if args.phase is None:main()
        elif not args.arm:raise ValueError('Actual arm required')
        elif args.phase=='solve':solve_arm(args.arm)
        else:audit_arm(args.arm)
    except Exception:
        owner_file=OUT/'pipeline/contract.json'
        own_child=args.phase is not None and owner_file.is_file() and json.loads(owner_file.read_text()).get('controller_pid')==os.getppid()
        if OUT.exists() and (OWN_OUTPUT or own_child):
            folder=OUT/'pipeline';folder.mkdir(exist_ok=True)
            failure=dict(error=traceback.format_exc(),physical_accepted=False,full15deg_ready=False)
            write_json_atomic(folder/('exception_%s_%s_%d.json'%(args.arm,args.phase,os.getpid())),failure)
            if args.phase is None:write_json_atomic(folder/'status.json',dict(stage='failed_dependent_comparison',**failure))
        raise
