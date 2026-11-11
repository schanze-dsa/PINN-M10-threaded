"""Actual NN/force/current-body/contact local optimization with accepted history.

Uses current exact nonsymmetric KKT (not initial Ke). Every update is a raw
local proposal requiring independent nonlinear/event audits. No load/state
commit, FEM response labels, native PRES assumption or full15deg readiness.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='16'
from pathlib import Path
import argparse,json,time,hashlib,zipfile,traceback
import numpy as np
from scipy import sparse
from frozen_joint_response import FrozenJointResponse
from finite_constrained_correction import ConstrainedCorrection
from interface_body_operator import PardisoFactor
from joint_interface_problem import JointInterfaceProblem,InfeasibleJointTrial,monotone_descent
from joint_multiscale_features import checked_frequencies,parameters_for_features,force_chart_for_features
from joint_reaction_constraints import RetainedReactionMap,NeuralReactionConstraints,physical_null_lift
from joint_constraint_sqp import constrained_joint_descent,restore_reaction_feasibility
from joint_residual_linearization import JointResidualLinearization
from joint_gauss_newton import constrained_gauss_newton
from outer_update_budget import restoration_budget,gauss_newton_until_local_target
from atomic_status import write_json_atomic

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
BASE=R/'joint_response_inputs_20261031_01';GLOBAL=R/'rebalanced_global_finite_adjoint_20261031_01'
CAND=R/'nonlinear_physical_trial_20261030_01/candidate.npz'
CONTROLS=P/'own_full_pair_controls_20261031_01/predictions_before_native_table_read.json'
OUT=R/'joint_local_training_20261102_01'
FORCE_CHART=None
HFILE=None
EXTRA_SOURCES=[]
OPERATOR_SCOPE='exact current physical nonsymmetric KKT local response'
INITIAL_STATE_VERIFIER=None
TRIAL_GUARD_FACTORY=None
INITIAL_HISTORY_PROVIDER=None
PREFLIGHT_ONLY=False
AFTER_PREFLIGHT=None
GN_CG_MAXITER=24
GN_INITIAL_DAMPING=1.
GN_PRECONDITIONER_FACTORY=None
GN_SOLVER_OVERRIDE=None
GN_SOLVER_DESCRIPTION='Original full-residual constrained Gauss-Newton'
GN_SOLVER_SOURCES=[]
GN_TOTAL_UPDATE_LIMIT=None
GN_STOP_ON_CONTACT_TARGET=False
NATIVE_NORMAL_INPUT_PROVIDER=None
RESPONSE_FACTORY=None
INCREMENT_CONTEXT=None
INCREMENT_FRAME_PROVIDER=None
ALLOW_TRIAL_HISTORY_EVENTS=False
FEATURE_FREQUENCIES=()


def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def old_accepted_steps():return 0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps


def state(stage,**more):
    write_json_atomic(OUT/'status.json',dict(stage=stage,pid=os.getpid(),accepted_steps=old_accepted_steps(),load_advancement_enabled=False,full15deg_ready=False,**more))


def main(max_updates,constrained=False,resume=None,equilibrium_reactions=False,native_first_normal=False,restoration_only=False,gauss_newton=False,feasible_trials=False):
    features=checked_frequencies(FEATURE_FREQUENCIES)
    OUT.mkdir(exist_ok=False);(OUT/'trials').mkdir();(OUT/'iterates').mkdir();start=time.time();sha=digest(CAND)
    hfile=BASE/'Hcurrent.npz' if HFILE is None else HFILE
    inputs=[CAND,BASE/'base.npz',BASE/'Hcurrent.npz',BASE/'contract.json',BASE/'inventory.json',GLOBAL/'Kcurrent.npz',GLOBAL/'Ccurrent.npz',GLOBAL/'Bphysical.npz',CONTROLS,
        P/'model_inputs/nodes.npz',R/'nodal_bundle_initial_20261030/geometry.npz']
    if resume is not None:inputs.append(resume)
    inputs.append(hfile)
    if FORCE_CHART is not None:inputs.append(FORCE_CHART)
    identity=json.loads((BASE/'contract.json').read_text())
    for path,saved in identity['input_sha256'].items():
        if digest(path)!=saved:raise ValueError('Joint frozen input provenance mismatch '+path)
    controls=json.loads(CONTROLS.read_text())
    if identity['candidate_sha256']!=sha or controls['candidate_sha256']!=sha:raise ValueError('Current body/contact/control candidates differ')
    from joint_increment_history import resolve_joint_history,verify_increment_response_identity
    if INCREMENT_CONTEXT is not None and not native_first_normal:raise ValueError('Original augmented normal law required for accepted incremental history')
    verify_increment_response_identity(INCREMENT_CONTEXT,identity,json.loads((GLOBAL/'contract.json').read_text()))
    prior_history,normal_history,history_report=resolve_joint_history(np.load(BASE/'base.npz')['contact_keys'],INITIAL_HISTORY_PROVIDER,
        context=INCREMENT_CONTEXT,frame_provider=INCREMENT_FRAME_PROVIDER,allow_trial_events=ALLOW_TRIAL_HISTORY_EVENTS)
    inputs += [Path(p) for p in history_report.get('input_paths',[])]
    from native_normal_input import resolve_native_normal_input
    native_tolerance,native_report=resolve_native_normal_input(np.load(BASE/'base.npz')['contact_keys'],NATIVE_NORMAL_INPUT_PROVIDER)
    if native_report is not None:
        if not native_first_normal:raise ValueError('Native compliance input requires explicit original augmented normal law')
        inputs += [Path(p) for p in native_report['input_paths']]
    sources=[Path(__file__).name,'joint_interface_problem.py','joint_multiscale_features.py','pair_contact_monitor.py','joint_contact_residual.py','frozen_joint_response.py',
        'finite_constrained_correction.py','interface_body_operator.py','atomic_status.py','joint_reaction_constraints.py','joint_constraint_sqp.py',
        'joint_residual_linearization.py','joint_gauss_newton.py','joint_initial_history.py','joint_increment_history.py','native_normal_input.py','outer_update_budget.py']+EXTRA_SOURCES+GN_SOLVER_SOURCES
    sources=list(dict.fromkeys(sources))
    contract=dict(candidate_sha256=sha,source_sha256={f:digest(P/f) for f in sources},input_sha256={str(f):digest(f) for f in inputs},
        angle_deg=.03 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.target_angle_deg,max_local_updates=max_updates,accepted_steps=old_accepted_steps(),FEM_field_labels=False,full15deg_ready=False,
        physical_acceptance_enabled=False,model=OPERATOR_SCOPE,
        differential_candidate_sha256=json.loads((GLOBAL/'contract.json').read_text())['candidate_sha256'],
        force_chart_reference=str(FORCE_CHART) if FORCE_CHART is not None else None,
        network_feature_frequencies=list(features),network_hidden_widths=[24,24],
        history=history_report,native_normal_loss_contract=native_report,preflight_only=PREFLIGHT_ONLY,pressure='N multipliers/current area basis coefficient; native PRES gate pending',
        optimizer='equality-tangent matrix-free damped Gauss-Newton' if gauss_newton else 'equality SQP + current reaction Jacobian' if constrained else 'L-BFGS7 + Armijo1e-4',
        gauss_newton_direction_mode=GN_SOLVER_DESCRIPTION,
        total_GN_plus_restoration_update_limit=GN_TOTAL_UPDATE_LIMIT,stop_on_existing_local_contact_target=GN_STOP_ON_CONTACT_TARGET,
        no_postprocessed_force_projection=True,retained_reaction_equality=constrained,equilibrium_reaction_identity=equilibrium_reactions,
        resume_path=str(resume) if resume is not None else None,
        normal_model='native zero augmented multiplier first-branch diagnostic' if native_first_normal else 'ideal complementarity',
        normal_augmentation_path_certified=False,first_increment_only=INCREMENT_CONTEXT is None,reaction_feasibility_restoration_only=restoration_only,
        gauss_newton=gauss_newton,gauss_newton_cg_maxiter=GN_CG_MAXITER if gauss_newton else None,
        gauss_newton_preconditioner=GN_PRECONDITIONER_FACTORY is not None,restore_each_trial_before_acceptance=feasible_trials)
    write_json_atomic(OUT/'contract.json',contract)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sources:z.write(P/f,f)
    base=dict(np.load(BASE/'base.npz'));N=len(base['contact_keys']);pairs=base['contact_keys'][:,0]
    nodes=np.load(P/'model_inputs/nodes.npz');old=np.load(R/'nodal_bundle_initial_20261030/geometry.npz');coordinates=[]
    kn=np.empty(N);kt=np.empty(N);slto=np.empty(N)
    for cid in [5,7,9,11]:
        ids=base['contact_keys'][pairs==cid,1];ix=np.searchsorted(nodes['node_ids'],ids)
        np.testing.assert_array_equal(nodes['node_ids'][ix],ids)
        x=old['X'][old['pair']==cid];center=(x.min(0)+x.max(0))/2;scale=np.maximum((x.max(0)-x.min(0))/2,1.)
        coordinates.append((nodes['coordinates_mm'][ix]-center)/scale)
        q=next(v for v in controls['predictions'] if v['pair']==cid);kn[pairs==cid]=q['current_KN'];kt[pairs==cid]=q['current_KT_lower'];slto[pairs==cid]=q['own_SLTO']
    initial_file=np.load(CAND)
    # The physical operator anchor and its hash remain the original exact file.
    # Both candidate weights and chart reference weights are lifted in memory.
    initial=parameters_for_features(initial_file['parameters'],source_frequencies=initial_file.get('network_feature_frequencies',()),
        frequencies=features,pair_count=len(coordinates),gauge_count=13)
    if FORCE_CHART is None:initial[-13:]=0.
    state('factorizing_current_unsymmetric_KKT',elapsed=time.time()-start)
    op=ConstrainedCorrection(sparse.load_npz(GLOBAL/'Kcurrent.npz'),sparse.load_npz(GLOBAL/'Ccurrent.npz'),base['fixed_dofs'],factor_factory=PardisoFactor)
    try:
        response=FrozenJointResponse(op,sparse.load_npz(GLOBAL/'Bphysical.npz'),sparse.load_npz(hfile),base['multipliers_N'],base['displacement'],base['kinematics'],base['reactions'],physical_constraints=5)
        if RESPONSE_FACTORY is not None:response=RESPONSE_FACTORY(response)
        normal_options=dict(normal_model='augmented_lagrange',normal_multiplier_history=normal_history) if native_first_normal else {}
        if native_tolerance is not None:normal_options['native_penetration_tolerance_mm']=native_tolerance
        np.savez_compressed(OUT/'old_history_input.npz',contact_keys=base['contact_keys'],prior_elastic_slip=prior_history,normal_multiplier_history=normal_history)
        write_json_atomic(OUT/'old_history_provenance.json',history_report)
        problem=JointInterfaceProblem(response,coordinates,initial,pairs,dict(mu=.15,kn=kn,kt_floor=kt,slto=slto),prior_history,feature_frequencies=features,**normal_options)
        if FORCE_CHART is not None:
            from joint_increment_history import accepted_history_force_chart
            chart,history_transfer=accepted_history_force_chart(dict(np.load(FORCE_CHART)),base['contact_keys'],INCREMENT_CONTEXT)
            chart=force_chart_for_features(chart,frequencies=features,pair_count=len(coordinates),gauge_count=response.gauge_count)
            if history_transfer is not None:write_json_atomic(OUT/'accepted_chart_history_transfer.json',history_transfer)
            problem.restore_force_chart(chart,gauge_origin=initial[-response.gauge_count:],allow_loss_contract_migration=native_tolerance is not None)
            anchor_force=problem.evaluate(initial)['raw']['multipliers_N']
            np.testing.assert_allclose(anchor_force.ravel(),base['multipliers_N'],rtol=1e-10,atol=1e-12)
        np.savez_compressed(OUT/'frozen_parameterization.npz',**problem.force_chart())
        if resume is None:start_parameters=initial
        else:
            saved=np.load(resume)
            start_parameters=parameters_for_features(saved['parameters'],source_frequencies=saved.get('network_feature_frequencies',()),
                frequencies=features,pair_count=len(coordinates),gauge_count=response.gauge_count)
        v0=problem.evaluate(start_parameters);write_json_atomic(OUT/'initial_metrics.json',dict(loss=v0['loss'],terms=v0['terms'],pair_terms=v0['pair_terms'],accepted_steps=old_accepted_steps()))
        if INITIAL_STATE_VERIFIER is not None:INITIAL_STATE_VERIFIER(start_parameters,v0,problem.force_chart())
        # Verify the actual objective before updates, away from known chart
        # switches. This diagnostic probe is never the training starting state.
        rng=np.random.default_rng(56);d=rng.normal(size=len(initial));d/=np.linalg.norm(d);probe=start_parameters+1e-4*d
        vp=problem.evaluate(probe);gradient_checks=[]
        for direction in range(2):
            d=np.random.default_rng(61+direction).normal(size=len(initial));d/=np.linalg.norm(d);ad=float(vp['gradient']@d)
            for eps in [3e-8,1e-8]:
                plus=problem.evaluate(probe+eps*d)['loss'];minus=problem.evaluate(probe-eps*d)['loss'];fd=(plus-minus)/(2*eps)
                gradient_checks.append(dict(direction=direction,epsilon=eps,adjoint=ad,finite_difference=fd,relative_error=abs(ad-fd)/max(abs(ad),abs(fd),1e-9)))
        write_json_atomic(OUT/'gradient_check.json',dict(checks=gradient_checks,passed=all(v['relative_error']<1e-4 for v in gradient_checks),probe_is_unaccepted=True,threshold=1e-4))
        np.savez_compressed(OUT/'gradient_probe.npz',parameters=probe,gradient=vp['gradient'],**{k:v for k,v in vp['raw'].items() if k!='parameters'})
        if any(v['relative_error']>=1e-4 for v in gradient_checks):raise ValueError('Actual current contact objective gradient failed; do not optimize')
        if constrained:
            state('building_exact_retained_reaction_constraints',elapsed=time.time()-start)
            if equilibrium_reactions:
                references={b:np.load(R/('body_%d/mesh.npz'%b))['X'] for b in range(1,5)}
                lift=physical_null_lift(response,references);reaction_map=RetainedReactionMap.from_equilibrium_identity(response,lift)
                write_json_atomic(OUT/'reaction_primal_adjoint_checks.json',dict(residuals=reaction_map.primal_adjoint_residuals,threshold=1e-8,physical_null_lift_columns=lift.shape[1]))
            else:reaction_map=RetainedReactionMap(response)
            constraints=NeuralReactionConstraints(problem,reaction_map)
            predicted=reaction_map.evaluate(v0['raw']['multipliers_N'].ravel(),v0['raw']['gauge_increment']);actual=v0['raw']['reactions'][5:]
            np.testing.assert_allclose(predicted,actual,atol=1e-8,rtol=1e-8)
            np.savez_compressed(OUT/'retained_reaction_affine_map.npz',force_matrix=reaction_map.force_matrix,gauge_matrix=reaction_map.gauge_matrix,r0=reaction_map.r0,
                predicted_start_reactions=predicted,actual_start_reactions=actual)
            c,J=constraints.value_jacobian(probe);d=np.random.default_rng(62).normal(size=len(initial));d/=np.linalg.norm(d);eps=1e-7
            fd=(constraints.value_jacobian(probe+eps*d)[0]-constraints.value_jacobian(probe-eps*d)[0])/(2*eps)
            error=float(np.linalg.norm(fd-J@d)/max(np.linalg.norm(fd),np.linalg.norm(J@d),1e-9))
            write_json_atomic(OUT/'reaction_constraint_check.json',dict(relative_error=error,passed=error<1e-4,affine_map_absolute_error=float(abs(actual-predicted).max())))
            if error>=1e-4:raise ValueError('Actual NN retained reaction equality gradient failed')
        if gauss_newton:
            state('checking_actual_matrix_free_residual_jacobian',elapsed=time.time()-start)
            lin=JointResidualLinearization(problem,probe);d=np.random.default_rng(114).normal(size=len(initial));d/=np.linalg.norm(d);eps=1e-8
            fd=(JointResidualLinearization(problem,probe+eps*d).r-JointResidualLinearization(problem,probe-eps*d).r)/(2*eps);ad=lin.jvp(d)
            jerror=float(np.linalg.norm(fd-ad)/max(np.linalg.norm(fd),np.linalg.norm(ad),1e-12))
            w=np.random.default_rng(115).normal(size=len(lin.r));left=float(ad@w);right=float(d@lin.vjp(w));dual_error=abs(left-right)/max(abs(left),abs(right),1e-9)
            gerror=float(np.linalg.norm(2*lin.vjp(lin.r)-vp['gradient'])/max(np.linalg.norm(vp['gradient']),1e-12))
            check=dict(jvp_relative_error=jerror,duality_relative_error=dual_error,full_gradient_relative_error=gerror,threshold=1e-4,
                passed=all(e<1e-4 for e in [jerror,dual_error,gerror]),accepted_steps=old_accepted_steps())
            write_json_atomic(OUT/'gauss_newton_actual_derivative_check.json',check)
            if not check['passed']:raise ValueError('Actual matrix-free residual derivatives failed')
        if AFTER_PREFLIGHT is not None:AFTER_PREFLIGHT(problem,constraints if constrained else None,start_parameters)
        if PREFLIGHT_ONLY:
            result=dict(stage='complete_history_preflight_no_training' if INCREMENT_CONTEXT is not None else 'complete_initial_history_preflight_no_training',accepted_steps=old_accepted_steps(),local_updates=0,load_advancement_enabled=False,
                full15deg_ready=False,FEM_field_labels=False,history_parent_id=history_report.get('parent_id'),elapsed=time.time()-start,
                initial_loss=v0['loss'],initial_terms=v0['terms'],actual_objective_reaction_residual_derivatives_checked=True)
            write_json_atomic(OUT/'summary.json',result);write_json_atomic(OUT/'status.json',result);return
        trial_guard=None if TRIAL_GUARD_FACTORY is None else TRIAL_GUARD_FACTORY(problem.evaluate,start_parameters)
        trial_count=0;invalid=0;last_update=0
        inventory=json.loads((BASE/'inventory.json').read_text());full_keys=np.array([(p['pair'],i) for p in inventory for i in p['original_node_ids']],np.int64)
        current_lookup={tuple(k):i for i,k in enumerate(base['contact_keys'])}
        def on_trial(x,value,error):
            nonlocal trial_count,invalid
            trial_count+=1
            raw=value['raw'] if value is not None else error.raw
            if error is not None:invalid+=1
            file=OUT/'trials'/('trial_%05d.npz'%trial_count);np.savez_compressed(file,**raw)
            row=dict(trial=trial_count,local_update=last_update,loss=None if value is None else value['loss'],reason=str(error) if error else None,
                valid_local_response=value is not None,physical_accepted=False,raw_sha256=digest(file),elapsed=time.time()-start)
            with (OUT/'trials.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            state('local_joint_optimization',local_updates=last_update,trials=trial_count,invalid_trials=invalid,latest_trial=row,elapsed=time.time()-start)
        def on_update(k,x,value):
            nonlocal last_update
            last_update=k;raw=value['raw'];full_force=np.zeros((len(full_keys),3));supported=np.zeros(len(full_keys),bool)
            for i,key in enumerate(full_keys):
                if tuple(key) in current_lookup:supported[i]=True;full_force[i]=raw['multipliers_N'][current_lookup[tuple(key)]]
            candidate=dict(parameters=x,contact_keys=base['contact_keys'],multipliers_N=raw['multipliers_N'],frozen_kinematics=raw['kinematics'],
                current_reactions=raw['reactions'],gauge_increment=raw['gauge_increment'],original_contact_keys=full_keys,original_multipliers_N=full_force,
                original_supported_mask=supported,prior_elastic_slip_mm=prior_history,local_update=np.array(k),accepted_steps=np.array(old_accepted_steps()))
            candidate.update(network_feature_frequencies=np.asarray(features,float),network_hidden_widths=np.array([24,24]),
                network_gauge_count=np.array(response.gauge_count),network_pair_ids=np.array([5,7,9,11]))
            offset=0
            for b in range(1,5):
                size=int(identity['body_dofs'][str(b)]);candidate['body%d_u'%b]=raw['displacement'][offset:offset+size].reshape(-1,3);offset+=size
            file=OUT/'iterates'/('iterate_%05d.npz'%k);np.savez_compressed(file,**candidate)
            row=dict(local_update=k,loss=value['loss'],terms=value['terms'],raw_path=str(file),raw_sha256=digest(file),
                max_displacement_change_mm=float(abs(raw['displacement']-response.u0).max()),min_frozen_area_mm2=float(raw['kinematics'][3*N:].min()),elapsed=time.time()-start,physical_accepted=False)
            row['pair_terms']=value['pair_terms']
            row['retained_reaction_linf_N']=float(abs(raw['reactions'][5:]).max())
            with (OUT/'loss.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            state('local_joint_optimization',local_updates=k,trials=trial_count,invalid_trials=invalid,latest_update=row,elapsed=time.time()-start)
            print(json.dumps(row),flush=True)
        if gauss_newton:
            optimizer_state_count=[0];optimizer_states=OUT/'optimizer_states';optimizer_states.mkdir()
            def save_optimizer_state(snapshot):
                optimizer_state_count[0]+=1
                file=optimizer_states/('state_%06d.npz'%optimizer_state_count[0])
                np.savez_compressed(file,**snapshot)
                write_json_atomic(OUT/'optimizer_state.json',dict(raw_path=str(file),raw_sha256=digest(file),
                    accepted_optimizer_updates=snapshot['accepted_updates'],damping=snapshot['damping'],phase=snapshot['phase'],
                    accepted_steps=old_accepted_steps(),physical_accepted=False))
            def on_linear(row):
                with (OUT/'linear_solves.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(**row,elapsed=time.time()-start))+'\n')
                state('matrix_free_gauss_newton',local_updates=last_update,latest_linear=row,elapsed=time.time()-start)
            default_solver=gauss_newton_until_local_target if GN_STOP_ON_CONTACT_TARGET else constrained_gauss_newton
            solver=default_solver if GN_SOLVER_OVERRIDE is None else GN_SOLVER_OVERRIDE
            if GN_TOTAL_UPDATE_LIMIT is not None and max_updates>GN_TOTAL_UPDATE_LIMIT:raise ValueError('GN allocation exceeds original total remaining budget')
            result=solver(problem.evaluate,lambda x:JointResidualLinearization(problem,x),constraints.value_jacobian,start_parameters,
                max_updates=max_updates,feasible_trials=feasible_trials,on_trial=on_trial,on_update=on_update,on_linear=on_linear,
                trial_guard=trial_guard,cg_maxiter=GN_CG_MAXITER,preconditioner_factory=GN_PRECONDITIONER_FACTORY,
                damping=GN_INITIAL_DAMPING,on_state=save_optimizer_state)
            gn_updates=result['updates'];gn_termination=result['reason']
            # Finish nonlinear equality feasibility in parameter space, not by
            # replacing reactions or projecting physical force fields.
            restore_limit=restoration_budget(8,gn_updates,GN_TOTAL_UPDATE_LIMIT)
            if restore_limit:
                restored=restore_reaction_feasibility(problem.evaluate,constraints.value_jacobian,result['parameters'],max_updates=restore_limit,
                    on_trial=on_trial,on_update=lambda k,x,v:on_update(gn_updates+k,x,v) if k else None)
                result=restored;result['updates']+=gn_updates;restoration_reason=restored['reason']
            else:restoration_reason='not_run_original_total_budget_exhausted'
            if trial_guard is not None:trial_guard(result['parameters'],result['evaluation'])
            write_json_atomic(OUT/'gauss_newton_termination.json',dict(gauss_newton_updates=gn_updates,gauss_newton_reason=gn_termination,
                restoration_reason=restoration_reason,total_local_updates=result['updates'],accepted_steps=old_accepted_steps()))
        elif restoration_only:result=restore_reaction_feasibility(problem.evaluate,constraints.value_jacobian,start_parameters,max_updates=max_updates,on_trial=on_trial,on_update=on_update)
        elif constrained:result=constrained_joint_descent(problem.evaluate,constraints.value_jacobian,start_parameters,max_updates=max_updates,on_trial=on_trial,on_update=on_update)
        else:result=monotone_descent(problem.evaluate,start_parameters,max_updates=max_updates,on_trial=on_trial,on_update=on_update)
        if INCREMENT_CONTEXT is not None:INCREMENT_CONTEXT.verify_parent_unchanged()
        final=result['evaluation'];raw=final['raw'];np.savez_compressed(OUT/'checkpoint_final.npz',parameters=result['parameters'],gradient=final['gradient'],**{k:v for k,v in raw.items() if k!='parameters'})
        summary=dict(stage='complete_local_proposal_requires_nonlinear_audit',local_updates=result['updates'],trials=trial_count,invalid_trials=invalid,termination=result['reason'],
            initial_loss=v0['loss'],final_loss=final['loss'],initial_terms=v0['terms'],final_terms=final['terms'],
            local_loss_ratio=final['loss']/v0['loss'],elapsed=time.time()-start,accepted_steps=old_accepted_steps(),load_advancement_enabled=False,FEM_field_labels=False,
            nonlinear_equilibrium_verified=False,history_events_resolved=False,native_PRES_verified=False,full15deg_ready=False,
            proposal_path=str(OUT/'iterates'/('iterate_%05d.npz'%result['updates'])))
        summary['retained_reaction_equality']=constrained;summary['retained_reaction_linf_N']=float(abs(raw['reactions'][5:]).max())
        write_json_atomic(OUT/'summary.json',summary);write_json_atomic(OUT/'status.json',summary)
        write_json_atomic(OUT/'acceptance_history.json',dict(accepted_steps=old_accepted_steps(),accepted_loads=[],local_updates=result['updates'],physical_accepted=False))
    finally:op.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--max-updates',type=int,default=20);parser.add_argument('--constrained',action='store_true');parser.add_argument('--resume',type=Path);parser.add_argument('--equilibrium-reactions',action='store_true');parser.add_argument('--native-first-normal',action='store_true');parser.add_argument('--restoration-only',action='store_true');parser.add_argument('--gauss-newton',action='store_true');parser.add_argument('--feasible-trials',action='store_true');args=parser.parse_args()
    if args.constrained:OUT=R/'joint_constrained_training_20261102_01'
    if args.equilibrium_reactions:
        if not args.constrained:raise ValueError('Equilibrium reaction identity requires constrained solver')
        OUT=R/'joint_constrained_training_20261102_02'
    if args.native_first_normal:
        if not args.constrained or not args.equilibrium_reactions:raise ValueError('Native first-branch comparison retains exact reaction constraints')
        OUT=R/'joint_native_first_training_20261102_01'
    if args.restoration_only:
        if not args.constrained or not args.equilibrium_reactions or not args.native_first_normal:raise ValueError('Restoration run currently scoped to native first-branch proposal')
        OUT=R/'joint_native_first_restore_20261102_01'
    if args.gauss_newton:
        if not args.constrained or not args.equilibrium_reactions or not args.native_first_normal or args.restoration_only:raise ValueError('Gauss-Newton first branch keeps the verified reaction and explicit normal contracts')
        OUT=R/'joint_native_gauss_newton_20261102_01'
    if args.feasible_trials:
        if not args.gauss_newton:raise ValueError('Feasible-trial comparison requires the same Gauss-Newton baseline')
        OUT=R/'joint_native_feasible_gn_20261102_01'
    try:main(args.max_updates,args.constrained,args.resume,args.equilibrium_reactions,args.native_first_normal,args.restoration_only,args.gauss_newton,args.feasible_trials)
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=old_accepted_steps()));state('failed');raise
