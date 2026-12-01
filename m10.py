"""Command-line entry point for the UPDATE66 threaded M10 workflow."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("train", help="resume the PINN training branch")
    train.add_argument("--prepare-only", action="store_true")
    repair = stages.add_parser("repair", help="run the 0.03 degree pair-7 event correction")
    for name in ("source", "audit", "output"):
        repair.add_argument(name, type=Path)
    solve = stages.add_parser("solve", help="continue one audited 0.003 degree Newton update")
    solve.add_argument("checkpoint", type=Path)
    solve.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "solver"
    if args.stage == "train":
        script = "run_same_load_outer_20261110.py"
        options = ["--prepare-only"] if args.prepare_only else []
    elif args.stage == "repair":
        script = "run_update66_pair7_event_20261116.py"
        options = [str(p.resolve()) for p in (args.source, args.audit, args.output)]
    else:
        script = "retry_update66_spin_path_20261117.py"
        options = [str(args.output.resolve()), str(args.checkpoint.resolve()), "--continue-terminal",
                   "--updates", "1", "--event-segments", "4", "--batch-events", "--workers", "4"]
    return subprocess.call([sys.executable, str(folder / script), *options], cwd=folder)


if __name__ == "__main__":
    sys.exit(main())
