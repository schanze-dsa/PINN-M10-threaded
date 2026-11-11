"""Actual NN solve for one advancing M10 increment, bound to accepted history.

Called by the complete path backend after current nonlinear equilibration and
support/force-chart handling. It neither assumes the first increment nor accepts
or advances a load. These operations remain the controller's responsibility.
"""
from pathlib import Path
import json,time,inspect,hashlib
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT


def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def solve_current_increment(context,operator,audited_candidate,force_chart,output,settings,selected_area_keys,*,max_updates=1000,
                            resume_checkpoint=None,component_ceiling_path=None,initial_damping=1.,feature_frequencies=(),
                            total_update_limit=None,stop_on_contact_target=False):
    import numpy as np
    import train_joint_current_increment_20261102 as train
    import joint_gauss_newton as gn
    from joint_multiscale_features import checked_frequencies,parameters_for_features
    from audited_increment_frames import AuditedIncrementFrames
    from verify_native_normal_contract_20261103 import configuration
    from contact_component_filter import ContactComponentFilter
    from current_selected_area import CurrentSelectedArea
    from nonlinear_kinematic_rows import NonlinearKinematicRowsResponse
    from checked_krylov_budget import solve_checked_cg
    from validated_increment_operator import validate_increment_operator
    from increment_audit_context import IncrementAuditContext
    if not isinstance(context,IncrementAuditContext):raise ValueError('Real accepted increment context required')
    if isinstance(max_updates,bool) or not isinstance(max_updates,int) or max_updates<1:raise ValueError('Positive finite solver safety ceiling required')
    if not np.isfinite(initial_damping) or initial_damping<=0:raise ValueError('Finite positive optimization damping required')
    if settings['CG_attempt_budgets']!=[64,128,256] or settings['CG_relative_tolerance']!=.001 or settings['current_displacement_trust_radius_mm']!=.0002:
        raise ValueError('Original selected numerical/physical settings required')
    ctx=context;audit=Path(audited_candidate);OPERATOR=Path(operator);cfg=dict(settings=settings)
    identity=validate_increment_operator(OPERATOR,ctx,P);normal,paths=configuration()
    train.BASE=OPERATOR/'joint';train.GLOBAL=OPERATOR/'global';train.HFILE=train.BASE/'Hcurrent.npz'
    train.CAND=OPERATOR/'prepared/anchor/candidate.npz';train.CONTROLS=OPERATOR/'controls.json';train.OUT=Path(output)
    train.FORCE_CHART=Path(force_chart)
    train.FEATURE_FREQUENCIES=checked_frequencies(feature_frequencies)
    train.INCREMENT_CONTEXT=ctx;train.INCREMENT_FRAME_PROVIDER=AuditedIncrementFrames(audit,ctx,identity['candidate_sha256'])
    train.INITIAL_HISTORY_PROVIDER=None;train.ALLOW_TRIAL_HISTORY_EVENTS=True
    train.NATIVE_NORMAL_INPUT_PROVIDER=lambda keys:dict(contract_version=normal['contract_version'],
        tolerance_mm=[normal['pairs'][str(int(k[0]))]['tolerance_mm'] for k in keys],input_paths=paths,
        current_candidate_verified=False,scope=normal['scope'])
    selected=np.asarray(selected_area_keys)
    if selected.ndim!=2 or selected.shape[1]!=2 or selected.dtype.kind not in 'iu' or not len(selected) or len(np.unique(selected,axis=0))!=len(selected):
        raise ValueError('Explicit checked current nonlinear-area material keys required')
    current_keys=np.load(train.BASE/'base.npz')['contact_keys']
    if not set(map(tuple,selected)).issubset(set(map(tuple,current_keys))):raise ValueError('Nonlinear-area key outside current support; resolve its event')
    def response_factory(response):
        area=CurrentSelectedArea(np.load(train.BASE/'base.npz')['contact_keys'],selected,train.OUT/'current_area_rows')
        return NonlinearKinematicRowsResponse(response,area.rows,area)
    train.RESPONSE_FACTORY=response_factory
    def guard_factory(evaluate,parameters):
        guard=ContactComponentFilter(evaluate,parameters)
        if component_ceiling_path is not None:
            saved=json.loads(Path(component_ceiling_path).read_text())
            ceilings=saved.get('ceilings',{})
            if saved.get('physical_gate_changed') is not False or set(ceilings)!={'normal','friction'} or any(not np.isfinite(v) or v<0 for v in ceilings.values()):raise ValueError('Actual unchanged prior component ceilings required')
            guard.ceilings={name:float(value) for name,value in ceilings.items()};guard(parameters)
        write_json_atomic(train.OUT/'component_ceiling.json',dict(ceilings=guard.ceilings,physical_gate_changed=False,
            continuation_source=None if component_ceiling_path is None else str(component_ceiling_path)))
        return lambda x,v:guard.validate(v)
    train.TRIAL_GUARD_FACTORY=guard_factory;train.GN_CG_MAXITER=64;train.GN_PRECONDITIONER_FACTORY=None
    train.GN_INITIAL_DAMPING=float(initial_damping)
    if total_update_limit is not None and (isinstance(total_update_limit,bool) or not isinstance(total_update_limit,int) or total_update_limit<max_updates):
        raise ValueError('Explicit original GN plus restoration total budget required')
    if type(stop_on_contact_target) is not bool:raise ValueError('Explicit numerical contact target option required')
    train.GN_TOTAL_UPDATE_LIMIT=total_update_limit;train.GN_STOP_ON_CONTACT_TARGET=stop_on_contact_target
    train.EXTRA_SOURCES=[Path(__file__).name,'validated_increment_operator.py','audited_increment_frames.py','increment_configuration.py',
        'increment_audit_context.py','increment_remote_configuration.py','current_selected_area.py','nonlinear_kinematic_rows.py',
        'contact_component_filter.py','checked_krylov_budget.py']
    train.OPERATOR_SCOPE='Actual advancing target and accepted complete history; same selected settings/current K-B-H-remote; independent nonlinear/event acceptance required'
    def verify_start(parameters,value,chart):
        candidate=np.load(train.CAND if resume_checkpoint is None else resume_checkpoint);raw=value['raw'];base=np.load(train.BASE/'base.npz')
        expected_parameters=parameters_for_features(candidate['parameters'],source_frequencies=candidate.get('network_feature_frequencies',()),
            frequencies=train.FEATURE_FREQUENCIES,pair_count=4,gauge_count=13)
        np.testing.assert_array_equal(parameters,expected_parameters)
        np.testing.assert_allclose(raw['multipliers_N'],candidate['multipliers_N'],rtol=1.e-10,atol=1.e-12)
        expected=np.concatenate([candidate['body%d_u'%b].ravel() for b in ctx.body_ids])
        np.testing.assert_allclose(raw['displacement'],expected,rtol=1.e-12,atol=1.e-12)
        expected_reactions=base['reactions'] if resume_checkpoint is None else candidate['current_reactions']
        np.testing.assert_allclose(raw['reactions'],expected_reactions,rtol=1.e-12,atol=1.e-12)
        write_json_atomic(train.OUT/'selected_start_check.json',dict(candidate_sha256=digest(train.CAND if resume_checkpoint is None else resume_checkpoint),selected_checkpoint_reproduced=True,
            continuation=resume_checkpoint is not None,force_field_projected=False,accepted_steps=ctx.accepted_steps,
            network_feature_frequencies=list(train.FEATURE_FREQUENCIES),raw_weights_lifted_without_force_change=bool(train.FEATURE_FREQUENCIES and not len(candidate.get('network_feature_frequencies',()))),
            maximum_force_difference_N=float(np.max(abs(raw['multipliers_N']-candidate['multipliers_N']))),
            maximum_displacement_difference_mm=float(np.max(abs(raw['displacement']-expected)))))
    train.INITIAL_STATE_VERIFIER=verify_start
    original=gn.cg;calls=[0];started=time.monotonic()
    def checked_cg(A,b,**kwargs):
        calls[0]+=1;attempt=[0]
        def implementation(operator,rhs,**options):
            attempt[0]+=1;value,info=original(operator,rhs,**options)
            folder=train.OUT/'inner_raw';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/('solve%05d_attempt%02d.npz'%(calls[0],attempt[0])),rhs=rhs,direction=value,info=info,iteration_budget=options['maxiter'])
            return value,info
        def report(row):
            with (train.OUT/'checked_inner_solves.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(**row,solve_call=calls[0],elapsed=time.monotonic()-started))+'\n')
        return solve_checked_cg(implementation,A,b,budgets=tuple(cfg['settings']['CG_attempt_budgets']),report=report,**kwargs)
    checked_cg.__signature__=inspect.signature(original);gn.cg=checked_cg
    try:train.main(max_updates,constrained=True,resume=train.CAND if resume_checkpoint is None else Path(resume_checkpoint),equilibrium_reactions=True,native_first_normal=True,gauss_newton=True,feasible_trials=True)
    finally:gn.cg=original
