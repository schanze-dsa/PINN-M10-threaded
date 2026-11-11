"""Remote weights for the next accepted reference, separate from Newton data.

During an increment the old accepted weights are fixed. After independent
acceptance, the next increment must use areas of its new reference surface.
This geometric update itself does not certify native MPC or commit a state.
"""
import numpy as np
from pathlib import Path
import hashlib
from boundary_constraints import quad_nodal_areas
from atomic_status import write_json_atomic


def remote_next_reference(iteration_state,current_positions,remote_faces):
    required={'remote_node_ids','remote_weights','remote_rotation','remote_pilot_position'}
    if set(iteration_state)!=required:raise ValueError('Complete actual evaluated remote state required')
    state={k:np.array(v,copy=True) for k,v in iteration_state.items()};x=np.asarray(current_positions,float);f=np.asarray(remote_faces)
    ids=state['remote_node_ids'];w=state['remote_weights'];R=state['remote_rotation'];p=state['remote_pilot_position']
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or x.shape!=(len(ids),3) or not np.isfinite(x).all() or w.shape!=(len(ids),) or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Matching finite complete remote inventory required')
    if R.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(p).all() or not np.allclose(R.T@R,np.eye(3),rtol=1.e-12,atol=1.e-12) or not np.isclose(np.linalg.det(R),1.,rtol=1.e-12,atol=1.e-12):raise ValueError('Proper actual remote pose required')
    if f.ndim!=2 or f.shape[1]!=4 or f.dtype.kind not in 'iu' or f.size==0 or np.any(f<0) or np.any(f>=len(ids)):raise ValueError('Original remote face topology required')
    weights=quad_nodal_areas(x,f)
    if weights.shape!=w.shape or not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('New accepted reference has unresolved remote nodal areas')
    state['remote_weights']=weights;return state


def save_remote_replay_states(iteration_state,current_positions,remote_faces,output):
    """Keep fixed Newton weights and candidate next-reference weights distinct.

    remote_state.npz is consumed by complete-state staging. No accepted HEAD
    or native certificate is written here. Existing replay evidence is immutable.
    """
    output=Path(output)
    names=['remote_iteration_state.npz','remote_state.npz','remote_reference_geometry.npz','remote_reference_contract.json']
    if any((output/name).exists() for name in names):raise FileExistsError('Remote replay evidence already exists')
    next_state=remote_next_reference(iteration_state,current_positions,remote_faces)
    with (output/names[0]).open('xb') as f:np.savez_compressed(f,**iteration_state)
    with (output/names[1]).open('xb') as f:np.savez_compressed(f,**next_state)
    with (output/names[2]).open('xb') as f:np.savez_compressed(f,current_positions_mm=current_positions,original_remote_faces=remote_faces)
    digest=lambda file:hashlib.sha256(Path(file).read_bytes()).hexdigest()
    result=dict(stage='candidate_next_remote_reference_saved_unaccepted',
        output_sha256={name:digest(output/name) for name in names[:3]},
        iteration_weights='actual old accepted reference, fixed throughout the current Newton solve',
        staged_weights='current surface Q4 nodal areas for a potential next accepted reference',
        source_sha256={name:digest(Path(__file__).parent/name) for name in [Path(__file__).name,'boundary_constraints.py']},
        physical_accepted=False,native_MPC_certified=False)
    write_json_atomic(output/names[3],result)
    return result
