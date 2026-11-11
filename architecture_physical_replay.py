"""Serialize a process-local trial reader adapter into the unchanged replay.

The live construction worker's58 source files are never edited. This adapter
runs only in a separate serial audit process, archives all supplemental reader
sources through the existing audit contract, and restores globals on any exit.
It changes only neural parameter-schema validation, not physical kernels/gates.
"""
from pathlib import Path
import hashlib
import threading
from architecture_candidate_input import load_architecture_candidate
from atomic_status import write_json_atomic
_LOCK=threading.Lock()


def audit_architecture_candidate(candidate,context,output,*,replay_module=None,**options):
    if replay_module is None:
        import increment_physical_replay as replay_module
    if not _LOCK.acquire(blocking=False):raise RuntimeError('Architecture replay adapter is serial per process')
    original_reader=replay_module.load_increment_candidate;original_sources=replay_module.EXTRA_SOURCES
    extra=['architecture_physical_replay.py','architecture_candidate_input.py','joint_multiscale_features.py']
    try:
        data,sha=load_architecture_candidate(candidate,context)
        replay_module.load_increment_candidate=load_architecture_candidate
        replay_module.EXTRA_SOURCES=list(dict.fromkeys(list(original_sources)+extra))
        result=replay_module.audit_candidate(candidate,context,output,**options)
        root=Path(__file__).parent
        write_json_atomic(Path(output)/'candidate_architecture_reader.json',dict(candidate_sha256=sha,
            source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in extra},
            feature_frequencies=data.get('network_feature_frequencies',[]).tolist() if hasattr(data.get('network_feature_frequencies',[]),'tolist') else [],
            physical_kernels_changed=False,raw_fields_modified=False,physical_accepted=False,accepted_network_migration_certified=False))
        return result
    finally:
        replay_module.load_increment_candidate=original_reader
        replay_module.EXTRA_SOURCES=original_sources
        _LOCK.release()
