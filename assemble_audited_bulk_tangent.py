"""Assemble only hash-verified, same-candidate saved element tangents."""
from pathlib import Path
import re,json,hashlib,time,zipfile,os
import numpy as np
from scipy import sparse
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata,require_increment_identity
from audited_increment_identity import audited_increment_metadata


def assemble_element_chunks(connectivity,node_count,chunks,conversion=None):
    conn=np.asarray(connectivity);force=np.zeros((node_count,3));rows=[];cols=[];values=[];done=0
    if conn.ndim!=2 or conn.shape[1]!=8 or conn.dtype.kind not in 'iu' or np.any(conn<0) or np.any(conn>=node_count):raise ValueError('Original eight-node topology required')
    for first,last,a in chunks:
        if first!=done or not first<last<=len(conn):raise ValueError('Missing or overlapping raw element chunk')
        K=np.asarray(a['tangent']);f=np.asarray(a['element_force_N']);count=last-first
        if K.shape!=(count,24,24) or f.shape!=(count,8,3) or not np.isfinite(K).all() or not np.isfinite(f).all():raise ValueError('Malformed actual element tangent/force')
        np.add.at(force,conn[first:last].ravel(),f.reshape(-1,3))
        dof=(3*conn[first:last,:,None]+np.arange(3)).reshape(-1,24)
        rows.append(np.repeat(dof,24,axis=1).ravel());cols.append(np.tile(dof,(1,24)).ravel());values.append(K.ravel());done=last
    if done!=len(conn):raise ValueError('Not all actual material elements were assembled')
    if conversion is not None:conversion('coo_start', None)
    coo=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(3*node_count,3*node_count))
    if conversion is not None:conversion('csr_start', coo)
    K=coo.tocsr()
    if conversion is not None:conversion('csr_complete', K)
    return K,force


def build_from_audit(audit,output,root,project,*,increment_context=None):
    audit,output,root,project=map(Path,(audit,output,root,project));output.mkdir(exist_ok=False);start=time.time()
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    identity=json.loads((audit/'contract.json').read_text());candidate=digest(audit/'candidate.npz')
    meta=audited_increment_metadata(increment_context,identity)
    if identity['candidate_sha256']!=candidate:raise ValueError('Audited current candidate changed')
    for source in ['finite_enhanced_batch.py','finite_bulk.py']:
        if digest(project/source)!=identity['source_sha256'][source]:raise ValueError('Constitutive source differs from the audited raw chunks')
    contract=dict(candidate_sha256=candidate,audited_source=str(audit),audit_contract_sha256=digest(audit/'contract.json'),
        source_sha256={f:digest(project/f) for f in [Path(__file__).name,'increment_configuration.py','audited_increment_identity.py']},**meta,FEM_field_labels=False,raw_chunks_reused_only_at_identical_state=True)
    write_json_atomic(output/'contract.json',contract);reports=[];index={}
    with zipfile.ZipFile(output/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in [Path(__file__).name,'increment_configuration.py','audited_increment_identity.py']:z.write(project/f,f)
    for b in range(1,5):
        mesh=np.load(root/('body_%d/mesh.npz'%b));folder=output/('body_%d'%b);folder.mkdir();hashes=json.loads((audit/('body_%d/chunk_hashes.json'%b)).read_text())
        def chunks():
            for name,expected in sorted(hashes.items()):
                f=audit/('body_%d'%b)/name
                if digest(f)!=expected:raise ValueError('Audited raw material chunk hash mismatch')
                first,last=map(int,re.fullmatch(r'chunk_(\d+)_(\d+)\.npz',name).groups())
                with np.load(f) as a:yield first,last,dict(tangent=a['tangent'],element_force_N=a['element_force_N'])
                if last%4096==0:write_json_atomic(output/'status.json',dict(stage='assembling_actual_audited_bulk',pid=os.getpid(),body=b,done=last,total=len(mesh['connectivity']),accepted_steps=meta['accepted_steps']))
        K,force=assemble_element_chunks(mesh['connectivity'],len(mesh['X']),chunks())
        expected=np.load(audit/('body_%d/internal_force.npz'%b))['internal_force_N'];error=float(np.linalg.norm(force-expected)/max(np.linalg.norm(expected),1e-20))
        if error>1e-8:raise ValueError('Raw element accumulation differs from independent audited internal force')
        sparse.save_npz(folder/'Ke_current.npz',K);np.savez_compressed(folder/'internal_force.npz',internal_force_N=force)
        reports.append(dict(body=b,elements=len(mesh['connectivity']),current_tangent_nnz=K.nnz,internal_force_audit_relative=error))
        index[str(b)]=dict(raw_directory=str(audit/('body_%d'%b)),chunk_hashes_sha256=digest(audit/('body_%d/chunk_hashes.json'%b)))
    write_json_atomic(output/'raw_recovery_index.json',index)
    report=dict(stage='complete',candidate_sha256=candidate,bodies=reports,elapsed=time.time()-start,**meta,FEM_field_labels=False)
    write_json_atomic(output/'summary.json',report);write_json_atomic(output/'status.json',report)
