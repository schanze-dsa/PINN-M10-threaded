"""Explicit implicit-corrector trial reader; corrected loads are NOT NN output.

This adapter changes schema validation only. The independent nonlinear replay
retains its original physical kernels, material inventory and acceptance gates.
"""
from pathlib import Path
import hashlib,threading
import numpy as np
from architecture_candidate_input import load_architecture_candidate
from atomic_status import write_json_atomic
_LOCK=threading.Lock()


def corrector_arrays(seed_data,solution,seed_path):
    data={name:np.array(value,copy=True) for name,value in seed_data.items()}
    force=np.asarray(solution['multipliers_N']);mask=data['original_supported_mask']
    if force.shape!=data['multipliers_N'].shape or not np.isfinite(force).all() or np.any(force[:,0]<0):raise ValueError('Complete admissible law force required')
    if not 0<=float(solution['closure_linf'])<1e-8:raise ValueError('Returned field closure required')
    data['multipliers_N']=force.copy();data['original_multipliers_N']=np.zeros_like(data['original_multipliers_N']);data['original_multipliers_N'][mask]=force
    offset=0
    for name in sorted(k for k in data if k.startswith('body') and k.endswith('_u')):
        shape=data[name].shape;size=data[name].size
        data[name]=np.asarray(solution['displacement'][offset:offset+size]).reshape(shape).copy();offset+=size
    if offset!=len(solution['displacement']):raise ValueError('Complete body displacement inventory required')
    data.update(frozen_kinematics=np.array(solution['kinematics']),current_reactions=np.array(solution['reactions']),
        gauge_increment=np.array(solution['gauge_increment']),candidate_kind=np.array('coupled_contact_corrector_v1'),
        network_predicts_corrected_forces=np.array(False),corrector_local_closure_linf=np.array(solution['closure_linf']),
        corrector_seed_path=np.array(str(Path(seed_path).resolve())),
        corrector_seed_sha256=np.array(hashlib.sha256(Path(seed_path).read_bytes()).hexdigest()),corrector_law_output_N=force.copy())
    return data


def load_corrector_candidate(file,context):
    data,sha=load_architecture_candidate(file,context)
    if str(data.get('candidate_kind',''))!='coupled_contact_corrector_v1':raise ValueError('Explicit physical-corrector candidate kind required')
    flag=data.get('network_predicts_corrected_forces')
    if np.shape(flag)!=() or np.asarray(flag).dtype.kind!='b' or bool(flag):raise ValueError('Corrected forces must not be claimed as neural predictions')
    closure=data.get('corrector_local_closure_linf')
    if np.shape(closure)!=() or not np.isfinite(closure) or not 0<=float(closure)<1e-8:raise ValueError('Converged local closure required; not a physical acceptance certificate')
    if not np.array_equal(data.get('corrector_law_output_N'),data['multipliers_N']):raise ValueError('Actual law-produced loads must be retained without postprocessing')
    seed=Path(str(data.get('corrector_seed_path','')))
    if seed.resolve()==Path(file).resolve() or not seed.is_file():raise ValueError('Separate actual neural seed required')
    if hashlib.sha256(seed.read_bytes()).hexdigest()!=str(data.get('corrector_seed_sha256','')):raise ValueError('Neural seed bytes differ')
    original,_=load_architecture_candidate(seed,context)
    if not np.array_equal(original['parameters'],data['parameters']):raise ValueError('Corrector does not train or replace the seed network')
    if not np.array_equal(original['contact_keys'],data['contact_keys']):raise ValueError('Corrector must preserve all input material keys')
    context.verify_parent_unchanged();return data,sha


def audit_corrector_candidate(candidate,context,output,*,replay_module=None,**options):
    if replay_module is None:import increment_physical_replay as replay_module
    if not _LOCK.acquire(blocking=False):raise RuntimeError('Physical corrector replay is serial per process')
    reader=replay_module.load_increment_candidate;sources=replay_module.EXTRA_SOURCES
    extra=['corrector_candidate_input.py','architecture_candidate_input.py','joint_multiscale_features.py']
    try:
        _,sha=load_corrector_candidate(candidate,context)
        replay_module.load_increment_candidate=load_corrector_candidate
        replay_module.EXTRA_SOURCES=list(dict.fromkeys(list(sources)+extra))
        result=replay_module.audit_candidate(candidate,context,output,**options)
        write_json_atomic(Path(output)/'corrector_reader.json',dict(candidate_sha256=sha,physical_kernels_changed=False,
            raw_fields_modified=False,network_predicts_corrected_forces=False,physical_accepted=False,
            source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in extra}))
        return result
    finally:
        replay_module.load_increment_candidate=reader;replay_module.EXTRA_SOURCES=sources;_LOCK.release()
