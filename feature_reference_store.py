"""Prepare a separate, exactly equivalent feature-schema reference store.

Never changes the live raw-reference HEAD. This resolves a schema change at
the reference instead of bypassing the store's per-increment shape checks.
Only additional first-layer feature weights are zero; no physical field,
normal/elastic memory, geometry, material or remote pose is initialized anew.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from increment_state_store import IncrementStateStore
from joint_multiscale_features import checked_frequencies,parameter_count,lift_raw_parameters
from increment_network_schema import accepted_network_schema
from atomic_status import write_json_atomic


def _verify_embedding(old,new,pair_count,hidden,gauge_count,frequencies):
    per_old=(len(old)-gauge_count)//pair_count;per_new=(len(new)-gauge_count)//pair_count;width=hidden[0]
    for pair in range(pair_count):
        a=old[pair*per_old:(pair+1)*per_old];b=new[pair*per_new:(pair+1)*per_new]
        W=b[:(3+6*len(frequencies))*width].reshape(-1,width)
        if not np.array_equal(W[:3].ravel(),a[:3*width]) or np.any(W[3:]!=0) or not np.array_equal(b[W.size:],a[3*width:]):
            raise ValueError('Reference embedding did not preserve the exact old network function')
    if gauge_count and not np.array_equal(old[-gauge_count:],new[-gauge_count:]):raise ValueError('Reference gauge coordinates changed')


def prepare_feature_reference_store(source_store,destination,*,frequencies,hidden,gauge_count,pair_ids):
    destination=Path(destination)
    if destination.exists():raise ValueError('Never overwrite an existing reference store')
    old=source_store.recover();a=old['arrays'];freq=checked_frequencies(frequencies);ids=np.asarray(pair_ids)
    if not old['head']['reference_only'] or old['metadata']['accepted_steps']!=0 or old['metadata']['angle_deg']!=0:
        raise ValueError('Schema reference preparation requires the unchanged unaccepted zero-angle reference')
    if not freq or ids.dtype.kind not in 'iu' or ids.ndim!=1 or not len(ids) or np.any(np.diff(ids)<=0):raise ValueError('Explicit feature map and ordered pair family required')
    if not np.array_equal(np.unique(a['nn_supported_keys'][:,0]),ids):raise ValueError('Reference pair material family differs')
    if len(a.get('nn_feature_frequencies',())) or len(a.get('network_feature_frequencies',())):raise ValueError('Reference already has a feature map; no implicit second migration')
    expected=parameter_count(len(ids),tuple(hidden),gauge_count)
    if np.shape(a['network_parameters'])!=(expected,) or np.shape(a['nn_base_parameters'])!=(expected,):raise ValueError('Original raw family must match explicit widths and gauge count')
    lifted={name:np.array(value,copy=True) for name,value in a.items()}
    for name in ['network_parameters','nn_base_parameters']:
        lifted[name]=lift_raw_parameters(a[name],pair_count=len(ids),hidden=tuple(hidden),gauge_count=gauge_count,frequencies=freq)
        _verify_embedding(a[name],lifted[name],len(ids),tuple(hidden),gauge_count,freq)
    lifted.update(network_feature_frequencies=np.asarray(freq),network_hidden_widths=np.asarray(hidden,dtype=np.int64),
        network_gauge_count=np.array(gauge_count,dtype=np.int64),network_pair_ids=ids.copy(),nn_feature_frequencies=np.asarray(freq))
    accepted_network_schema(lifted)
    exempt={'network_parameters','nn_base_parameters'}
    if any(not np.array_equal(lifted[name],value) for name,value in a.items() if name not in exempt):raise ValueError('Non-network reference field changed')
    original_head=old['id'];source_store.recover()
    contract=json.loads((source_store.root/'contract.json').read_text())
    target=IncrementStateStore(destination,contract);new_id=target.initialize(lifted,body_ids=old['metadata']['body_ids'],geometry_id=old['metadata']['geometry_id'])
    if source_store.recover()['id']!=original_head:raise ValueError('Live reference changed during feature-store preparation')
    new=target.recover()
    if any(not np.array_equal(new['arrays'][name],value) for name,value in a.items() if name not in exempt):raise ValueError('Persisted physical reference differs')
    paths=[source_store.root/'contract.json',source_store.root/'states'/original_head/'manifest.json',source_store.root/'states'/original_head/'state.npz']
    result=dict(stage='reference_preserving_feature_store_prepared',source_reference_id=original_head,feature_reference_id=new_id,
        source_store=str(source_store.root),feature_store=str(target.root),contract_sha256=source_store.contract_sha256,
        all_physical_arrays_identical=True,raw_input_weights_identical=True,added_feature_weights_exactly_zero=True,
        remaining_layers_and_gauges_identical=True,source_HEAD_unchanged=True,reference_only=True,physical_accepted=False,
        frequencies=list(freq),hidden_widths=list(hidden),gauge_count=int(gauge_count),pair_ids=ids.tolist(),
        accepted_steps=0,full15deg_ready=False,scope='exact learned-family reference equivalence, not initial contact branch or native/history certification',
        input_sha256={str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in paths},
        source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in [Path(__file__).name,'increment_network_schema.py','joint_multiscale_features.py']})
    write_json_atomic(target.root/'reference_lift_certificate.json',result);return result
