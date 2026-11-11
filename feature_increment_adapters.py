"""Versioned replay/rebalance readers for actual feature-parent increments.

Only schema dispatch changes; numerical kernels, fields and gates stay intact.
The running old-parent outer owner keeps its frozen architecture adapter.
"""
from pathlib import Path
import hashlib,threading
from increment_feature_candidate import load_feature_increment_candidate
from atomic_status import write_json_atomic
_REPLAY_LOCK=threading.Lock();_REBALANCE_LOCK=threading.Lock()
_SOURCES=['feature_increment_adapters.py','increment_feature_candidate.py','increment_network_schema.py','architecture_candidate_input.py','joint_multiscale_features.py']


def _report(output,sha):
    write_json_atomic(Path(output)/'feature_increment_reader.json',dict(candidate_sha256=sha,physical_kernels_changed=False,
        raw_fields_modified=False,physical_accepted=False,
        source_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in _SOURCES}))


def audit_feature_increment_candidate(candidate,context,output,*,replay_module=None,**options):
    if replay_module is None:import increment_physical_replay as replay_module
    if not _REPLAY_LOCK.acquire(blocking=False):raise RuntimeError('Feature increment replay is serial per process')
    reader=replay_module.load_increment_candidate;sources=replay_module.EXTRA_SOURCES
    try:
        _,sha=load_feature_increment_candidate(candidate,context)
        replay_module.load_increment_candidate=load_feature_increment_candidate
        replay_module.EXTRA_SOURCES=list(dict.fromkeys(list(sources)+_SOURCES))
        result=replay_module.audit_candidate(candidate,context,output,**options);_report(output,sha);return result
    finally:
        replay_module.load_increment_candidate=reader;replay_module.EXTRA_SOURCES=sources;_REPLAY_LOCK.release()


def rebalance_feature_increment_candidate(context,candidate,output,*,rebalance_module=None,**options):
    if rebalance_module is None:import increment_rebalance as rebalance_module
    if not _REBALANCE_LOCK.acquire(blocking=False):raise RuntimeError('Feature increment rebalance is serial per process')
    reader=rebalance_module.load_increment_candidate
    try:
        _,sha=load_feature_increment_candidate(candidate,context)
        rebalance_module.load_increment_candidate=load_feature_increment_candidate
        options.setdefault('audit_candidate',audit_feature_increment_candidate)
        result=rebalance_module.rebalance_candidate(context,Path(candidate),Path(output),**options)
        load_feature_increment_candidate(result['candidate_path'],context);_report(output,sha);return result
    finally:
        rebalance_module.load_increment_candidate=reader;_REBALANCE_LOCK.release()
