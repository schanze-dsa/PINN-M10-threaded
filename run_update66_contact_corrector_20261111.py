"""Bounded same-angle physical correction of the independently replayed update 66."""
import argparse
import json
import multiprocessing.context
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from atomic_status import write_json_atomic
from diagnose_m10_contact_consistency_20261111 import PROJECT, ROOT, LIVE, OUTER, TRAIN, checkpoint, digest

REPLAY = ROOT / 'contact_consistency_update66_replay_20261111_01/audit'
ARCHIVED = ROOT / 'best_multiscale_continuation40_20261107_01/audit'
STORE = ROOT / 'joint_increment_state_store_20261102_v2'
OUTPUT = ROOT / 'update66_contact_corrector_20261111_01'
BUILD_WORKERS = 8


def inputs():
    from increment_audit_context import IncrementAuditContext
    from increment_configuration import require_increment_identity
    from increment_rebalance import _measure
    from increment_state_store import IncrementStateStore

    candidate, row = checkpoint()
    chart = TRAIN / 'frozen_parameterization.npz'
    owner = json.loads((LIVE / 'contract.json').read_text())
    store = IncrementStateStore(STORE, json.loads((STORE / 'contract.json').read_text()))
    target = owner['target_angle_deg']
    context = IncrementAuditContext(store, target, dict(angle_deg=target, history=dict(parent_id=owner['parent_id'])))
    report = json.loads((REPLAY / 'summary.json').read_text())
    require_increment_identity(context, report)
    if digest(REPLAY / 'candidate.npz') != row['raw_sha256'] or report['candidate_sha256'] != row['raw_sha256']:
        raise ValueError('Exact update-66 independent replay required')
    equilibrium = _measure(context, REPLAY, candidate)
    if not equilibrium['nonlinear_equilibrium_verified']:
        raise ValueError('Update-66 seed must satisfy the original body and remote equilibrium checks')
    if any(digest(PROJECT / name) != value for name, value in owner['source_sha256'].items()):
        raise ValueError('Original active source closure changed')
    return context, candidate, chart, row, equilibrium


def solve(output, operator, refreshed):
    import numpy as np
    import tensorflow as tf
    from threadpoolctl import threadpool_limits
    import run_coupled_contact_corrector_20261110 as corrector
    from run_normal_contact_pilot_20261109 import CONFIG, GROUP
    from solve_current_m10_increment import solve_current_increment
    import train_joint_current_increment_20261102 as trainer

    context, candidate, chart, _, _ = inputs()
    # Match the recorded checkpoint's successful reaction reproduction setup.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS'):
        os.environ[key] = '16'
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    tf.config.threading.set_intra_op_parallelism_threads(16)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    output.mkdir(exist_ok=False)
    corrector.OUT = output
    trainer.PREFLIGHT_ONLY = True
    trainer.AFTER_PREFLIGHT = lambda problem, constraints, params: corrector.execute_corrector(problem, constraints, params, context, candidate)
    trainer.GN_SOLVER_OVERRIDE = None
    trainer.GN_SOLVER_DESCRIPTION = 'Update-66 physical contact closure diagnostic'
    trainer.GN_SOLVER_SOURCES = [Path(__file__).name, 'coupled_contact_corrector.py', 'corrector_candidate_input.py']
    settings = json.loads(CONFIG.read_text())['settings']
    keys = np.asarray(json.loads(GROUP.read_text())['selected_keys'], dtype=np.int64)
    with threadpool_limits(limits=16):
        solve_current_increment(context, operator, REPLAY if refreshed else ARCHIVED, chart, output / 'startup',
            settings, keys, max_updates=1, resume_checkpoint=None if refreshed else candidate,
            feature_frequencies=(1, 2, 4, 8), total_update_limit=1)
    context.verify_parent_unchanged()


def build_stage(root, stage):
    from threadpoolctl import threadpool_limits
    from build_increment_operator import run_stage

    context, candidate, _, _, _ = inputs()
    # Cap the original construction pools within this diagnostic child only.
    spawn = multiprocessing.context.SpawnContext
    original_pool = spawn.Pool

    def bounded_pool(self, processes=None, *args, **kwargs):
        return original_pool(self, min(processes or BUILD_WORKERS, BUILD_WORKERS), *args, **kwargs)

    spawn.Pool = bounded_pool
    try:
        with threadpool_limits(limits=BUILD_WORKERS):
            run_stage(argparse.Namespace(root=root, stage=stage, audit=REPLAY, store=STORE,
                                         target=context.target_angle_deg, candidate_sha=digest(candidate)))
    finally:
        spawn.Pool = original_pool


def audit(output, candidate):
    from corrector_candidate_input import audit_corrector_candidate
    from m10_multiscale_trial import physical_score
    from run_m10_multiscale_comparison_20261106 import scale_values

    context, seed, chart, _, _ = inputs()
    audit_corrector_candidate(candidate, context, output / 'audit', workers=4, bulk_threads=4, bulk_batch_size=128)
    scales = scale_values(chart, seed)
    before = physical_score(REPLAY, scales)
    after = physical_score(output / 'audit', scales)
    write_json_atomic(output / 'summary.json', dict(before=before, after=after, physical_accepted=False,
        load_advancement_enabled=False, network_predicts_corrected_forces=False, neural_updates=0,
        candidate_sha256=digest(candidate), history_path_certified=False))


def main(output):
    from build_accepted_configuration_operator_20261104 import local_source_closure
    from build_increment_operator import STAGES
    from increment_configuration import increment_metadata
    from validated_increment_operator import validate_increment_operator

    context, candidate, chart, row, equilibrium = inputs()
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    local_operator = OUTER / 'operator'
    validate_increment_operator(local_operator, context, PROJECT)
    source_hashes = {name: digest(PROJECT / name) for name in local_source_closure(Path(__file__).name)}
    evidence = {str(file): digest(file) for file in (candidate, chart, STORE / 'HEAD.json', REPLAY / 'contract.json',
                REPLAY / 'summary.json', REPLAY / 'current_controls.json', local_operator / 'pipeline/contract.json')}
    metadata = increment_metadata(context)
    write_json_atomic(output / 'contract.json', dict(**metadata, source_sha256=source_hashes, input_sha256=evidence,
        checkpoint_update=row['local_update'], candidate_sha256=row['raw_sha256'], seed_equilibrium=equilibrium,
        original_law_unchanged=True, trust_radius_mm=.0002, construction_workers_cap=BUILD_WORKERS,
        neural_updates=0, physical_accepted=False, load_advancement_enabled=False, FEM_field_labels=False))
    with zipfile.ZipFile(output / 'source_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for name in source_hashes:
            archive.write(PROJECT / name, name)

    def verify():
        context.verify_parent_unchanged()
        if any(digest(PROJECT / name) != value for name, value in source_hashes.items()) or any(digest(Path(name)) != value for name, value in evidence.items()):
            raise ValueError('Frozen corrector evidence or sources changed')

    def state(stage, **details):
        write_json_atomic(output / 'status.json', dict(stage=stage, pid=os.getpid(), elapsed=time.monotonic()-started,
            checkpoint_update=row['local_update'], target_angle_deg=context.target_angle_deg, neural_updates=0,
            physical_accepted=False, load_advancement_enabled=False, **details))

    def child(label, *args):
        verify()
        with (output / (label + '.stdout.log')).open('x') as stdout, (output / (label + '.stderr.log')).open('x') as stderr:
            flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
            process = subprocess.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), *map(str, args)],
                cwd=PROJECT, stdout=stdout, stderr=stderr, creationflags=flags)
            state(label, child_pid=process.pid)
            code = process.wait()
        verify()
        if code:
            raise RuntimeError(f'{label} exited with code {code}; raw logs retained')

    trial = output / 'cached_tangent_trial'
    child('running_corrector_on_existing_tangent', '--phase', 'solve', '--output', trial, '--operator', local_operator)
    if not (trial / 'candidate.npz').exists():
        local = json.loads((trial / 'corrector/summary.json').read_text())
        if local['reason'] != 'contact_line_search_requires_refresh':
            state('stopped_without_closed_contact_field', last_trial=local)
            return
        # Only the independently audited nonnegative update-66 seed is used
        # for refresh. Unclosed signed auxiliary Newton loads remain evidence.
        refreshed = output / 'update66_operator'
        watch = refreshed / 'pipeline'
        watch.mkdir(parents=True)
        builder_sources = {name: digest(PROJECT / name) for name in local_source_closure('build_increment_operator.py')}
        write_json_atomic(watch / 'contract.json', dict(**metadata, source_sha256=builder_sources,
            candidate_sha256=digest(candidate), audited_source=str(REPLAY), stages=STAGES, FEM_field_labels=False))
        with zipfile.ZipFile(watch / 'source_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
            for name in builder_sources:
                archive.write(PROJECT / name, name)
        for stage in STAGES:
            child('refresh_' + stage, '--phase', 'build', '--output', refreshed, '--stage', stage)
        write_json_atomic(watch / 'status.json', dict(**metadata, stage='complete_actual_increment_operator', candidate_sha256=digest(candidate)))
        validate_increment_operator(refreshed, context, PROJECT)
        trial = output / 'updated_tangent_trial'
        child('running_corrector_on_update66_tangent', '--phase', 'solve', '--output', trial, '--operator', refreshed, '--refreshed')
    if not (trial / 'candidate.npz').exists():
        state('stopped_without_closed_contact_field', last_trial=json.loads((trial / 'corrector/summary.json').read_text()))
        return
    child('independent_replay_of_corrected_field', '--phase', 'audit', '--output', output, '--candidate', trial / 'candidate.npz')
    state('complete_corrector_trial_and_independent_replay', corrected_candidate=str(trial / 'candidate.npz'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--phase', choices=('solve', 'build', 'audit'))
    parser.add_argument('--operator', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--stage')
    parser.add_argument('--refreshed', action='store_true')
    args = parser.parse_args()
    try:
        if args.phase == 'solve':
            solve(args.output, args.operator, args.refreshed)
        elif args.phase == 'build':
            build_stage(args.output, args.stage)
        elif args.phase == 'audit':
            audit(args.output, args.candidate)
        else:
            main(args.output)
    except Exception:
        args.output.mkdir(exist_ok=True, parents=True)
        write_json_atomic(args.output / 'failure.json', dict(error=traceback.format_exc(), physical_accepted=False, neural_updates=0))
        raise
