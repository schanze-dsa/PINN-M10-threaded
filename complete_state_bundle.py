"""Pack complete unaccepted physical/NN state without making up gate evidence.

Retains all material keys, not only current supported equations. NN force chart
state is required alongside the weight vector: weights alone cannot replay a
recentered pressure/tangent chart. No history or force is silently zeroed.
"""
import re,numpy as np
from increment_network_schema import candidate_network_schema


def complete_increment_arrays(candidate,bulk_histories,elastic_slip_global,network_state,*,remote_state=None):
    body_ids=sorted(int(re.fullmatch(r'body(\d+)_u',k).group(1)) for k in candidate if re.fullmatch(r'body(\d+)_u',k))
    if not body_ids or set(body_ids)!=set(bulk_histories):raise ValueError('Missing actual body material history')
    required={'base_parameters','base_output','base_reference_mass_mm2','pressure_root','tangent_base','root_gain_sqrt_MPa'}
    if not required.issubset(network_state):raise ValueError('Incomplete neural force-chart checkpoint')
    keys=np.asarray(candidate['original_contact_keys']);N=len(keys);supported=np.asarray(candidate['original_supported_mask']);force=np.asarray(candidate['original_multipliers_N'])
    current=np.asarray(candidate['contact_keys']);n=len(current)
    if keys.shape!=(N,2) or keys.dtype.kind not in 'iu' or supported.shape!=(N,) or supported.dtype.kind!='b' or force.shape!=(N,3):raise ValueError('Invalid complete material inventory')
    if not np.array_equal(keys[supported],current):raise ValueError('Full/supported material order mismatch')
    elastic=np.asarray(elastic_slip_global,float);active=supported&(force[:,0]>0)
    if elastic.shape!=(N,3) or np.any(elastic[~active]!=0):raise ValueError('Open/unsupported elastic memory requires explicit event resolution')
    shapes=dict(base_parameters=np.shape(candidate['parameters']),base_output=(n,3),base_reference_mass_mm2=(n,),pressure_root=(n,),tangent_base=(n,2),root_gain_sqrt_MPa=(n,))
    if any(np.shape(network_state[k])!=shape for k,shape in shapes.items()):raise ValueError('NN force-chart shape mismatch')
    out=dict(contact_keys=keys,contact_supported=supported,contact_active=active,contact_elastic_slip=elastic,
        contact_multipliers_N=force,network_parameters=candidate['parameters'],nn_supported_keys=current)
    out.update(candidate_network_schema(candidate,network_state))
    for b in body_ids:
        h=bulk_histories[b];u=np.asarray(candidate['body%d_u'%b])
        if not {'F','strain'}.issubset(h):raise ValueError('Missing F or corotated strain')
        F=np.asarray(h['F']);e=np.asarray(h['strain'])
        if u.ndim!=2 or u.shape[1]!=3 or F.ndim!=4 or F.shape[-2:]!=(3,3) or F.shape!=e.shape:raise ValueError('Invalid complete body state shapes')
        out['body%d_u'%b]=u;out['body%d_F'%b]=F;out['body%d_strain'%b]=e
    for name,value in network_state.items():out['nn_'+name]=value
    if remote_state is not None:
        required={'remote_rotation','remote_pilot_position','remote_node_ids','remote_weights'}
        if set(remote_state)!=required:raise ValueError('Complete accepted remote pose/weights required')
        R=np.asarray(remote_state['remote_rotation'],float);p=np.asarray(remote_state['remote_pilot_position'],float)
        ids=np.asarray(remote_state['remote_node_ids']);w=np.asarray(remote_state['remote_weights'],float)
        if R.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(p).all() or not np.allclose(R.T@R,np.eye(3),rtol=1e-12,atol=1e-12) or not np.isclose(np.linalg.det(R),1.,rtol=1e-12,atol=1e-12):
            raise ValueError('Proper finite remote rotation and pilot required')
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or w.shape!=ids.shape or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
            raise ValueError('Unique remote identities and explicit finite weights required')
        out.update(remote_state)
    return {k:np.array(v,copy=True) for k,v in out.items()}
