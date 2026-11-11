"""Save complete independently replayed trial history, never publish HEAD.

No reconstruction of elastic memory from displayed traction, zero reference
reset, or inferred remote pose. Native normal end-state certification is a
separate mandatory acceptance gate; the fixed accepted input is recorded here.
"""
from pathlib import Path
import hashlib,json,re
import numpy as np
from atomic_status import write_json_atomic
from audited_increment_identity import audited_increment_metadata
from complete_state_bundle import complete_increment_arrays


def stage_increment_replay(audit,network_state_path,context,output,*,require_remote_state=True,reference_source_context=None):
    audit,network_state_path,output=map(Path,(audit,network_state_path,output))
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    identity=json.loads((audit/'contract.json').read_text());report=json.loads((audit/'summary.json').read_text())
    equivalence=None
    if reference_source_context is None:
        meta=audited_increment_metadata(context,identity)
    else:
        # Audit provenance stays bound to its actual original reference. The
        # destination can differ only by a separately proved exact NN lift.
        from equivalent_reference_replay import verify_equivalent_reference
        from increment_configuration import increment_metadata
        audited_increment_metadata(reference_source_context,identity)
        audited_increment_metadata(reference_source_context,report)
        equivalence=verify_equivalent_reference(reference_source_context,context)
        meta=increment_metadata(context)
    sha=digest(audit/'candidate.npz')
    if sha!=identity.get('candidate_sha256') or sha!=report.get('candidate_sha256') or report.get('stage')!='complete_nonlinear_audit_unaccepted' or report.get('physical_accepted') is not False:
        raise ValueError('Complete unaccepted independently audited candidate required')
    contacts=report.get('contacts',[])
    if not contacts or any(c.get('physics_evaluation_complete') is not True or c.get('failures')!=0 for c in contacts):raise ValueError('Incomplete physical contact history')
    inputs=[audit/name for name in ['contract.json','summary.json','candidate.npz']]+[network_state_path]
    candidate=dict(np.load(audit/'candidate.npz'));network=dict(np.load(network_state_path));histories={}
    if sorted(context.body_ids)!=sorted(int(m.group(1)) for k in candidate if (m:=re.fullmatch(r'body(\d+)_u',k))):raise ValueError('Candidate/accepted body inventory differs')
    for b in context.body_ids:
        folder=audit/('body_%d'%b);hash_file=folder/'chunk_hashes.json';hashes=json.loads(hash_file.read_text());inputs.append(hash_file)
        old=context._arrays['body%d_F'%b];F=np.empty_like(old);strain=np.empty_like(old);done=0
        for name,expected in sorted(hashes.items()):
            match=re.fullmatch(r'chunk_(\d+)_(\d+)\.npz',name)
            if not match:raise ValueError('Unknown material history chunk')
            first,last=map(int,match.groups());file=folder/name
            if first!=done or not first<last<=len(F) or digest(file)!=expected:raise ValueError('Missing, overlapping or changed audited material history')
            with np.load(file) as raw:
                for key,target in [('candidate_F',F),('candidate_strain',strain)]:
                    if raw[key].shape!=target[first:last].shape or not np.isfinite(raw[key]).all():raise ValueError('Incomplete finite material history chunk')
                    target[first:last]=raw[key]
            inputs.append(file);done=last
        if done!=len(F):raise ValueError('Missing final material history chunk')
        histories[b]=dict(F=F,strain=strain)
    full=np.asarray(candidate['original_contact_keys']);keys=np.asarray(candidate['contact_keys'])
    if not np.array_equal(full,context._arrays['contact_keys']):raise ValueError('Original complete accepted material inventory changed')
    lookup={tuple(k):i for i,k in enumerate(full)};elastic=np.zeros((len(full),3));covered=set()
    for row in contacts:
        cid=row['pair'];file=audit/('pair%d/contact_raw.npz'%cid);inputs.append(file)
        with np.load(file) as raw:
            local=np.column_stack([np.full(len(raw['node_ids']),cid),raw['node_ids']]);mask=keys[:,0]==cid
            if not np.array_equal(local,keys[mask]) or cid in covered:raise ValueError('Audited contact history/candidate inventory differs')
            np.testing.assert_allclose(raw['coefficient_MPa']*raw['mass'][:,None],candidate['multipliers_N'][mask],rtol=1.e-12,atol=1.e-12)
            if not np.array_equal(raw['normal_multiplier_history_MPa'],context.normal_history(local)):
                raise ValueError('Normal input history was not the actual accepted history')
            elastic[[lookup[tuple(k)] for k in local]]=raw['candidate_elastic_global_mm'];covered.add(cid)
    if covered!=set(keys[:,0]):raise ValueError('Missing candidate contact history')
    remote_path=audit/'remote_state.npz'
    if require_remote_state and not remote_path.is_file():raise ValueError('Actual independently replayed finite remote state required')
    remote=dict(np.load(remote_path)) if remote_path.is_file() else None
    if remote is not None:inputs.append(remote_path)
    arrays=complete_increment_arrays(candidate,histories,elastic,network,remote_state=remote)
    # This is the exact multiplier input held fixed during the trial replay,
    # not a guessed native post-augmentation history update.
    arrays['normal_augmented_multiplier_MPa']=context._arrays['normal_augmented_multiplier_MPa'].copy()
    if equivalence is not None:inputs.extend(Path(p) for p in equivalence['input_sha256'])
    hashes={str(f):digest(f) for f in inputs};context.verify_parent_unchanged()
    output.mkdir(exist_ok=False)
    write_json_atomic(output/'source_contract.json',dict(**meta,candidate_sha256=sha,input_sha256=hashes,
        source_sha256={name:digest(Path(__file__).parent/name) for name in [Path(__file__).name,'complete_state_bundle.py']},
        normal_memory_role='actual accepted input held fixed in this trial; native final augmentation not certified',
        **({'reference_equivalence':equivalence} if equivalence is not None else {})))
    trial=context.store.stage(arrays,angle_deg=context.target_angle_deg,body_ids=list(context.body_ids),geometry_id=sha)
    context.verify_parent_unchanged()
    if reference_source_context is not None:
        try:reference_source_context.verify_parent_unchanged()
        except ValueError:
            context.store.reject(trial,'Original replay parent changed; no load acceptance')
            raise
    if any(digest(f)!=h for f,h in hashes.items()):
        context.store.reject(trial,'Replay inputs changed while staging; no load acceptance')
        raise ValueError('Replay inputs changed during complete-state staging')
    result=dict(stage='complete_independent_increment_staged_unaccepted',trial_id=trial,**meta,HEAD_unchanged=True,
        physical_accepted=False,native_history_certified=False,full15deg_ready=False)
    write_json_atomic(output/'summary.json',result)
    return result
