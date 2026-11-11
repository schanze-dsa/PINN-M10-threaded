"""Connect actual M10 numerical stages for one real accepted-parent target.

No state is committed here. Independent native/history/event certification
and a complete physical acceptance audit are required after this numerical
chain. The current in-flight first solve must be reused, not duplicated.
"""
from pathlib import Path
from argparse import Namespace
import hashlib,json,traceback,zipfile
import numpy as np
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata,require_increment_identity
from increment_feature_candidate import load_feature_increment_candidate as load_increment_candidate
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT


class SupportChartTransitionRequired(ValueError):pass


class M10NumericalOperations:
    """Concrete production hooks; injection is for integration tests only."""
    def __init__(self,settings,selected_area_keys,max_updates,*,component_ceiling_path=None,initial_damping=1.):
        self.settings=settings;self.keys=selected_area_keys;self.max_updates=max_updates
        self.component_ceiling_path=component_ceiling_path;self.initial_damping=initial_damping
    def predict(self,context,output):
        from next_increment_predictor import predict_from_accepted
        meshes={}
        for b in context.body_ids:
            with np.load(R/('body_%d/mesh.npz'%b)) as m:meshes[b]=dict(m)
        with np.load(P/'model_inputs/boundary_inputs.npz') as boundary:predict_from_accepted(context,meshes,dict(boundary),output)
        return dict(candidate_path=output/'candidate.npz',force_chart_path=output/'accepted_force_chart.npz')
    def replay(self,context,candidate,output):
        from feature_increment_adapters import audit_feature_increment_candidate as audit_candidate
        return audit_candidate(candidate,context,output)
    def rebalance(self,context,candidate,audit,output):
        from feature_increment_adapters import rebalance_feature_increment_candidate as rebalance_candidate
        return rebalance_candidate(context,candidate,output,initial_audit=audit)
    def build(self,context,audit,output):
        from build_increment_operator import pipeline
        from validated_increment_operator import validate_increment_operator
        pipeline(Namespace(root=output,audit=audit,store=context.store.root,target=context.target_angle_deg,
            candidate_sha=hashlib.sha256((audit/'candidate.npz').read_bytes()).hexdigest(),stage=None))
        validate_increment_operator(output,context,P);return output
    def train(self,context,operator,audit,chart,output):
        from solve_current_m10_increment import solve_current_increment
        from joint_multiscale_features import checked_frequencies
        with np.load(chart) as a:features=checked_frequencies(a.get('feature_frequencies',()))
        solve_current_increment(context,operator,audit,chart,output,self.settings,self.keys,max_updates=self.max_updates,
            component_ceiling_path=self.component_ceiling_path,initial_damping=self.initial_damping,feature_frequencies=features,
            total_update_limit=self.max_updates,stop_on_contact_target=True)
        summary=json.loads((output/'summary.json').read_text())
        if summary.get('stage')!='complete_local_proposal_requires_nonlinear_audit':raise ValueError('Actual optimizer has not terminated')
        return dict(candidate_path=summary['proposal_path'],force_chart_path=output/'frozen_parameterization.npz',actual_optimizer_updates=summary['local_updates'])


def _check_replay(context,candidate,audit):
    _,sha=load_increment_candidate(candidate,context)
    report=json.loads((audit/'summary.json').read_text());require_increment_identity(context,report)
    if report.get('candidate_sha256')!=sha or report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False:
        raise ValueError('Complete same-candidate independent nonlinear replay required')
    if hashlib.sha256((audit/'candidate.npz').read_bytes()).hexdigest()!=sha:raise ValueError('Replayed raw candidate differs')
    with np.load(candidate) as raw:keys=raw['contact_keys'].copy()
    current=[]
    for row in report['geometry']:
        if row.get('loaded_lost_keys')!=[]:raise SupportChartTransitionRequired('Loaded support loss requires a solved event endpoint')
        with np.load(audit/('current_geometry_audit/pair%d_raw.npz'%row['pair'])) as raw:current.append(raw['current_keys'].copy())
    if not current or not np.array_equal(np.concatenate(current),keys):raise SupportChartTransitionRequired('Fresh support requires explicit event/NN-chart transport; no rows may be dropped')
    return sha


def solve_increment_numerics(context,output,settings,selected_area_keys,*,max_updates=1000,seed=None,operations=None,
                             component_ceiling_path=None,initial_damping=1.):
    """Serial numerical trial. seed reuses own saved fields, never old trial IDs.

    Caller handles process ownership before starting; this is not a second-job
    launcher or a substitute for the acceptance/commit layer.
    """
    if isinstance(max_updates,bool) or not isinstance(max_updates,int) or max_updates<1:raise ValueError('Positive original optimizer safety ceiling required')
    if operations is None:
        from m10_compute_ownership import assert_m10_compute_available
        assert_m10_compute_available(P)
    context.verify_parent_unchanged();output=Path(output);output.mkdir(exist_ok=False)
    ops=M10NumericalOperations(settings,selected_area_keys,max_updates,
        component_ceiling_path=component_ceiling_path,initial_damping=initial_damping) if operations is None else operations
    meta=increment_metadata(context);digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    from build_accepted_configuration_operator_20261104 import local_source_closure
    sources=local_source_closure(Path(__file__).name) if operations is None else [Path(__file__).name,'m10_compute_ownership.py']
    source_hashes={name:digest(P/name) for name in sources}
    write_json_atomic(output/'contract.json',dict(**meta,settings=settings,selected_area_keys=np.asarray(selected_area_keys).tolist(),
        max_optimizer_updates=max_updates,source_sha256=source_hashes,seed_is_own_candidate=seed is not None,
        physical_acceptance_enabled=False,production_numerical_path=operations is None,FEM_field_labels=False,
        component_ceiling_path=None if component_ceiling_path is None else str(component_ceiling_path),
        component_ceiling_sha256=None if component_ceiling_path is None else digest(component_ceiling_path),
        initial_damping=initial_damping,exact_optimizer_trajectory_resumed=False))
    with zipfile.ZipFile(output/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in sources:z.write(P/name,name)
    def stage(name,**details):
        context.verify_parent_unchanged()
        if any(digest(P/name)!=h for name,h in source_hashes.items()):raise ValueError('Source changed during serial numerical increment')
        write_json_atomic(output/'status.json',dict(stage=name,**meta,physical_accepted=False,load_advancement_enabled=False,**details))
    try:
        stage('using_saved_candidate' if seed is not None else 'predicting_next_angle')
        initial=dict(seed) if seed is not None else ops.predict(context,output/'predictor')
        candidate=Path(initial['candidate_path']);chart=Path(initial['force_chart_path']);_,sha=load_increment_candidate(candidate,context)
        hashes={str(candidate):sha,str(chart):digest(chart)}
        if component_ceiling_path is not None:hashes[str(Path(component_ceiling_path))]=digest(component_ceiling_path)
        audit=Path(initial['audit_path']) if initial.get('audit_path') else output/'initial_replay'
        if not initial.get('audit_path'):
            stage('independent_initial_replay');ops.replay(context,candidate,audit)
        _check_replay(context,candidate,audit)
        stage('nonlinear_rebalance');balanced=ops.rebalance(context,candidate,audit,output/'rebalance')
        if balanced.get('nonlinear_equilibrium_verified') is not True:raise ValueError('Independent nonlinear body/remote equilibrium failed')
        candidate=Path(balanced['candidate_path']);audit=Path(balanced['audit_path']);_check_replay(context,candidate,audit)
        stage('building_current_operator');operator=Path(ops.build(context,audit,output/'operator'))
        stage('training_current_interface');learned=ops.train(context,operator,audit,chart,output/'train')
        candidate=Path(learned['candidate_path']);chart=Path(learned['force_chart_path']);load_increment_candidate(candidate,context)
        updates=learned['actual_optimizer_updates']
        if isinstance(updates,bool) or not isinstance(updates,int) or updates<0:raise ValueError('Actual optimizer update count required; zero must not be fabricated as one')
        stage('independent_final_replay');audit=output/'final_replay';ops.replay(context,candidate,audit)
        sha=_check_replay(context,candidate,audit);context.verify_parent_unchanged()
        if any(digest(f)!=h for f,h in hashes.items()):raise ValueError('Immutable seed/force chart changed during solve')
        result=dict(stage='complete_m10_increment_numerics_unaccepted',**meta,candidate_path=str(candidate),candidate_sha256=sha,
            force_chart_path=str(chart),force_chart_sha256=digest(chart),audit_path=str(audit),operator_path=str(operator),
            actual_optimizer_updates=updates,input_sha256=hashes,physical_accepted=False,load_advancement_enabled=False,
            full15deg_ready=False,production_numerical_path=operations is None,FEM_field_labels=False)
        write_json_atomic(output/'summary.json',result);write_json_atomic(output/'status.json',result);return result
    except Exception:
        failure=dict(stage='failed_m10_increment_numerics',**meta,error=traceback.format_exc(),physical_accepted=False,load_advancement_enabled=False)
        # A source/HEAD change can be the original error. Do not re-run that
        # failed prerequisite in the logger and lose the actual failure record.
        write_json_atomic(output/'failure.json',failure);write_json_atomic(output/'status.json',failure);raise
