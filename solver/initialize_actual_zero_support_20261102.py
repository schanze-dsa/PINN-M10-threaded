"""Initialize actual84old zero histories from verified unloaded HEAD/planes.

No raw area, support mask, force, displacement or acceptance flag is changed.
This is an initial-memory bridge, not a solved loaded event endpoint.
"""
from pathlib import Path
import json,time,hashlib,zipfile
import numpy as np
from initial_support_history import CoplanarZeroHistorySeed,support_agreement
from accepted_increment_context import AcceptedIncrementContext
from increment_state_store import IncrementStateStore
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
OUT=P/'actual_zero_support_initialization_20261102_02'
STORE=R/'joint_increment_state_store_20261102_v2'
AUDIT=R/'m10_component_guard_20261102_01/audit'


def initialize(store,base_keys):
    ctx=AcceptedIncrementContext(store);old=store.recover();a=old['arrays'];lookup={tuple(k):i for i,k in enumerate(a['contact_keys'])}
    ix=np.array([lookup[tuple(k)] for k in base_keys]);incoming=base_keys[~a['contact_supported'][ix]]
    nodes=np.load(P/'model_inputs/nodes.npz');ids=nodes['node_ids'];X=nodes['coordinates_mm'];seeds=[];reports=[]
    for cid,sb,tb in [(7,6,7),(9,8,9)]:
        keys=incoming[incoming[:,0]==cid]
        if not len(keys):continue
        source=np.load(P/('model_inputs/element_block_%02d.npy'%sb))[:,5:9];target=np.load(P/('model_inputs/element_block_%02d.npy'%tb))[:,5:9]
        sn,si=np.unique(source,return_inverse=True);tn,ti=np.unique(target,return_inverse=True)
        if not np.isin(keys[:,1],sn).all():raise ValueError('History keys do not belong to source geometry')
        seed=CoplanarZeroHistorySeed(store,cid,keys,X[np.searchsorted(ids,sn)],si.reshape(source.shape),X[np.searchsorted(ids,tn)],ti.reshape(target.shape))
        ctx.initial_support_prior(seed,store,keys);seeds.append(seed);reports.append(seed.report)
    covered={tuple(k) for s in seeds for k in s._keys}
    if set(map(tuple,incoming))!=covered:raise ValueError('Some incoming keys have no coplanar zero-history witness')
    elastic=a['contact_elastic_slip'][ix].copy();normal=ctx.normal_history(base_keys)
    if np.any(elastic!=0):raise ValueError('This initial bridge cannot rotate or reset nonzero old history')
    # The zero vector has zero coordinates in every current tangent frame.
    prior=elastic[:,:2].copy();prior.setflags(write=False)
    if store.recover()['id']!=ctx.parent_id:raise ValueError('Accepted HEAD changed during initialization')
    return dict(prior_elastic_slip=prior,normal_multiplier_history=normal,parent_id=ctx.parent_id,accepted_steps=ctx.accepted_steps,old_angle_deg=ctx.angle_deg,
        input_paths=[str(store.root/'states'/ctx.parent_id/'manifest.json'),str(store.root/'states'/ctx.parent_id/'state.npz')],incoming_keys=incoming,seed_reports=reports,
        history='verified unloaded accepted HEAD; old zero field extension on incoming coplanar planar supports only')


def main():
    OUT.mkdir(exist_ok=False);start=time.time();candidate=np.load(AUDIT/'candidate.npz');keys=candidate['contact_keys']
    store=IncrementStateStore(STORE,json.loads((STORE/'contract.json').read_text()));value=initialize(store,keys)
    reports=[]
    for cid in [7,9]:
        samples=[]
        for scale in [1.,100.,10000.]:
            data=np.load(P/('support_resolution_20261102_01/pair%d_fraction0e+00_scale%.0e.npz'%(cid,scale)));samples.append(data['mass_mm2'])
        agreement=support_agreement(samples);types,counts=np.unique(agreement['classification'],return_counts=True)
        reports.append(dict(pair=cid,classification_counts={k:int(v) for k,v in zip(types,counts)},physical_branch_certified=False))
        np.savez_compressed(OUT/('pair%d_raw_support_agreement.npz'%cid),raw_mass=agreement['raw_mass'],classification=agreement['classification'])
    np.savez_compressed(OUT/'initial_history.npz',contact_keys=keys,incoming_keys=value['incoming_keys'],prior_elastic_slip=value['prior_elastic_slip'],
        normal_multiplier_history=value['normal_multiplier_history'])
    inputs=[P/'model_inputs/nodes.npz']+[P/('model_inputs/element_block_%02d.npy'%b) for b in [6,7,8,9]]
    sources=[Path(__file__).name,'initial_support_history.py','accepted_increment_context.py']
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sources:z.write(P/f,f)
    report=dict(stage='initial_old_history_initialized_no_load_acceptance',parent_id=value['parent_id'],incoming_nodes=len(value['incoming_keys']),
        current_supported_nodes=len(keys),seed_reports=value['seed_reports'],support_agreement=reports,elapsed=time.time()-start,
        input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in sources},
        accepted_steps=0,FEM_field_labels=False,events_resolved=False,normal_state_solved=False,load_advanced=False)
    write_json_atomic(OUT/'summary.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0));raise
