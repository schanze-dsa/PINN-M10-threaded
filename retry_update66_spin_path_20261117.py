"""Repeat the same initial path after the recorded-overlap replay fix."""
import argparse
import json
from pathlib import Path
import traceback

import run_update66_spin_path_20261117 as runner
from spin_path_overlap_fallback import install


def main(out, failed, updates, workers, resume_support=False, reevaluate=None, continue_terminal=False,
         interrupted=None, forensic_report=None, recover_tangent_from=None, event_segments=0,
         batch_events=False, replay_rejected=None):
    contract = json.loads((failed/'contract.json').read_text())
    if contract['target_angle_deg'] != runner.ANGLES[0]:
        raise ValueError('Retry requires the original first angle')
    if not resume_support and not continue_terminal and 'nan location mismatch' not in json.loads((failed/'failure.json').read_text())['error']:
        raise ValueError('Retry requires the original first angle and recorded overlap failure')
    entry = runner.local_source_closure
    runner.local_source_closure = lambda name: entry(Path(__file__).name)
    runner.run(out, updates, workers, resume=failed if resume_support else None,
               reevaluate=reevaluate, continue_from=failed if continue_terminal else None,
               interrupted=interrupted, forensic_report=forensic_report,
               recover_tangent_from=recover_tangent_from, event_segments=event_segments,
               batch_events=batch_events, replay_rejected=replay_rejected)


if __name__ in ('__main__', '__mp_main__'):
    install()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('failed', type=Path)
    parser.add_argument('--updates', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume-support', action='store_true')
    parser.add_argument('--reevaluate', type=Path)
    parser.add_argument('--continue-terminal', action='store_true')
    parser.add_argument('--interrupted-tangent-run', type=Path)
    parser.add_argument('--tangent-forensic-report', type=Path)
    parser.add_argument('--recover-tangent-from', type=Path)
    parser.add_argument('--event-segments', type=int, default=0)
    parser.add_argument('--batch-events', action='store_true')
    parser.add_argument('--replay-rejected', type=Path,
                        help='Replay the archived damping-1 full ray at the same terminal center')
    args = parser.parse_args()
    if args.replay_rejected and not (args.continue_terminal and args.batch_events and
            not args.recover_tangent_from and not args.interrupted_tangent_run):
        parser.error('Archived replay requires an isolated terminal batch continuation')
    if args.updates < 1 or args.workers < 1:
        parser.error('Positive update and worker counts required')
    if args.event_segments < 0 or (args.event_segments and (not args.continue_terminal
            or args.interrupted_tangent_run or args.recover_tangent_from
            or args.resume_support or args.reevaluate)):
        parser.error('Event segments require an independently audited terminal checkpoint')
    if args.batch_events and (args.updates != 1 or args.event_segments < 2):
        parser.error('Batch experiment requires one ordinary update and at least two witnesses')
    if bool(args.interrupted_tangent_run) != bool(args.tangent_forensic_report):
        parser.error('Both the interrupted run and its forensic report are required')
    if (args.interrupted_tangent_run or args.recover_tangent_from) and (not args.continue_terminal
            or args.resume_support or args.reevaluate
            or (args.interrupted_tangent_run and args.recover_tangent_from)):
        parser.error('Choose one tangent recovery source with --continue-terminal')
    try:
        main(args.out.resolve(), args.failed.resolve(), args.updates, args.workers,
             args.resume_support, args.reevaluate.resolve() if args.reevaluate else None,
             args.continue_terminal,
             args.interrupted_tangent_run.resolve() if args.interrupted_tangent_run else None,
             args.tangent_forensic_report.resolve() if args.tangent_forensic_report else None,
             args.recover_tangent_from.resolve() if args.recover_tangent_from else None,
             args.event_segments, args.batch_events, args.replay_rejected)
    except Exception:
        if args.out.is_dir():
            runner.write_json_atomic(args.out/'failure.json',
                dict(error=traceback.format_exc(), accepted_steps=0))
        raise
