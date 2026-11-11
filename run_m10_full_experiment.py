"""Run the original M10 path from independently accepted complete states."""
import argparse
import json
from pathlib import Path

import numpy as np

from adopt_same_load_outer import completed_outer_provider
from atomic_status import write_json_atomic
from equivalent_reference_replay import bind_equivalent_reference_result
from increment_audit_context import IncrementAuditContext
from increment_state_store import IncrementStateStore
from m10_compute_ownership import M10ComputeBusy, assert_m10_compute_available
from m10_increment_backend import M10IncrementBackend
from m10_physical_readiness import audit_m10_physical_readiness
from nonlinear_increment_loop import run_increment_loop

PROJECT = Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
DATA = DATA_ROOT


def open_store(path):
    return IncrementStateStore(path, json.loads((path / 'contract.json').read_text()))


def run(output, first_run, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    try:
        assert_m10_compute_available(PROJECT)
    except M10ComputeBusy as busy:
        return dict(stage='existing_numerical_owner_active', process_ids=list(busy.process_ids), target_angle_deg=15.0)

    store = open_store(DATA / 'feature_increment_state_store_20261110_v1')
    first_contract = json.loads((first_run / 'contract.json').read_text())
    first_angle = float(first_contract['target_angle_deg'])
    if not 0 < first_angle < 15:
        raise ValueError('First numerical run must identify an advancing initial load')
    settings = json.loads((DATA / 'full15_fixed_configuration_20261103_01/selected_configuration.json').read_text())['settings']
    keys = json.loads((DATA / 'thin_area_group_preflight_20261103_01/summary.json').read_text())['selected_keys']

    def existing(context):
        if context.accepted_steps:
            return None
        assert_m10_compute_available(PROJECT)
        original = open_store(DATA / 'joint_increment_state_store_20261102_v2')
        original_context = IncrementAuditContext(original, first_angle,
                                                 dict(angle_deg=first_angle, history=dict(parent_id=first_contract['parent_id'])))
        result = completed_outer_provider(original_context, first_run, PROJECT, active_process_ids=[])
        return bind_equivalent_reference_result(original_context, context, result)

    backend = M10IncrementBackend(store, output / 'backend', settings, np.asarray(keys, dtype=np.int64),
                                  independent_auditor=audit_m10_physical_readiness,
                                  existing_result_provider=existing)
    # A failed increment returns control for same-angle repair. The original
    # first angle is also the step size until an accepted loading policy exists.
    return run_increment_loop(store, backend, output, target_angle=15.0, initial_increment=first_angle,
                              min_increment=first_angle, max_attempts=max_attempts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-run', type=Path, default=DATA / 'same_load_outer_continuation_20261110_01')
    parser.add_argument('--max-attempts', type=int, default=501)
    args = parser.parse_args()
    result = run(args.output, args.first_run, args.max_attempts)
    if result['stage'] == 'existing_numerical_owner_active':
        write_json_atomic(args.output / 'handoff_status.json', result)
    print(json.dumps(result, indent=2))
