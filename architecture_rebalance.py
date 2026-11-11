"""Explicit feature-family adapter over unchanged same-load bulk rebalance.

No weights, forces, replay kernels or acceptance gates are replaced. Adapter
source identities accompany the original rebalance contract and raw fields.
"""
from pathlib import Path
import hashlib,threading
from architecture_candidate_input import load_architecture_candidate
from architecture_physical_replay import audit_architecture_candidate
from atomic_status import write_json_atomic
_LOCK=threading.Lock()


def rebalance_architecture_candidate(context,candidate,output,*,rebalance_module=None,**options):
    if rebalance_module is None:import increment_rebalance as rebalance_module
    if not _LOCK.acquire(blocking=False):raise RuntimeError('Architecture rebalance is serial per process')
    reader=rebalance_module.load_increment_candidate
    try:
        _,sha=load_architecture_candidate(candidate,context)
        rebalance_module.load_increment_candidate=load_architecture_candidate
        options.setdefault('audit_candidate',audit_architecture_candidate)
        result=rebalance_module.rebalance_candidate(context,Path(candidate),Path(output),**options)
        load_architecture_candidate(result['candidate_path'],context)
        names=['architecture_rebalance.py','architecture_candidate_input.py','architecture_physical_replay.py','joint_multiscale_features.py']
        write_json_atomic(Path(output)/'architecture_reader.json',dict(seed_sha256=sha,physical_kernels_changed=False,
            neural_weights_changed=False,neural_forces_changed=False,physical_accepted=False,
            source_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in names}))
        return result
    finally:
        rebalance_module.load_increment_candidate=reader;_LOCK.release()
