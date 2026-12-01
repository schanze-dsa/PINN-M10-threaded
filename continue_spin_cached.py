"""Run one audited same-load continuation with exact support-search memoization."""
import argparse
from pathlib import Path

import run_update66_spin_path_20261117 as runner
import update66_spin_batch_events as batch
from atomic_status import write_json_atomic
from spin_geometry_cache import GeometryCache
from spin_path_overlap_fallback import install


if __name__ in ('__main__', '__mp_main__'):
    install()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error('Continuation requires a new output directory')
    closure = runner.local_source_closure
    runner.local_source_closure = lambda name: closure(Path(__file__).name)
    cache = GeometryCache(batch.geometry)
    batch.geometry = cache
    try:
        runner.run(output, 1, 4, continue_from=args.checkpoint.resolve(),
                   event_segments=4, batch_events=True)
    finally:
        if output.is_dir():
            write_json_atomic(output/'geometry_cache.json', dict(hits=cache.hits,
                misses=cache.misses, stored_payload_bytes=cache.bytes,
                geometry_compute_seconds=cache.compute_seconds))
