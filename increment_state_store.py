"""Durable all-component increment transactions, not an acceptance oracle.

Immutable hash-identified bundles contain body/material/contact/NN state. A
single atomic HEAD publish advances all components together. Failed/raw trials
stay inspectable; no audit or exit code is manufactured here. Actual M10 gates
must come from independently evaluated physics and matching event endpoints.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,os,re,uuid,time
import numpy as np
from projected_path_state import ContactPathState,PathTransaction,REQUIRED_GATES


def _bytes(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _write_new(path,data):
    with Path(path).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())


def _retry_windows_publish(operation):
    # New checkpoints can briefly be held by Windows scanners. Keep both the
    # immutable bundle and HEAD semantics; permanent access failures still fail.
    for attempt in range(8):
        try:return operation()
        except PermissionError as error:
            if getattr(error,'winerror',None) not in {5,32,33} or attempt==7:raise
            time.sleep(min(.01*2**attempt,.5))


class IncrementStateStore:
    def __init__(self,root,contract):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        for name in ['states','staging','audits','rejections']:(self.root/name).mkdir(exist_ok=True)
        raw=_bytes(contract);self.contract_sha256=hashlib.sha256(raw).hexdigest();path=self.root/'contract.json'
        with self._lock():
            if path.exists():
                if path.read_bytes()!=raw:raise ValueError('Frozen increment contract changed')
            else:_write_new(path,raw)

    @contextmanager
    def _lock(self):
        # OS locks release on process death; a surviving lock-file is harmless.
        with (self.root/'commit.lock').open('a+b') as stream:
            if stream.tell()==0:stream.write(b'0');stream.flush()
            stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                try:yield
                finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                try:yield
                finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

    def _check_contract(self):
        if _digest(self.root/'contract.json')!=self.contract_sha256:raise ValueError('Contract file corrupted')

    def _head(self):
        self._check_contract();return json.loads((self.root/'HEAD.json').read_text(encoding='utf-8'))

    def _publish_head(self,head):
        temp=self.root/('HEAD.'+uuid.uuid4().hex+'.tmp');_write_new(temp,_bytes(head))
        _retry_windows_publish(lambda:os.replace(temp,self.root/'HEAD.json'))

    def _validate_shapes(self,arrays,body_ids):
        if not body_ids or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or v<=0 for v in body_ids) or len(set(body_ids))!=len(body_ids):
            raise ValueError('Explicit unique positive body IDs required')
        required={'contact_keys','contact_supported','contact_active','contact_elastic_slip','contact_multipliers_N','network_parameters'}
        for b in body_ids:required.update(['body%d_u'%b,'body%d_F'%b,'body%d_strain'%b])
        if not required.issubset(arrays):raise ValueError('Incomplete body/material/contact/NN snapshot')
        for a in arrays.values():
            if np.asarray(a).dtype.kind not in 'biuf':raise ValueError('Real numeric checkpoint arrays only; no pickle objects')
        keys=np.asarray(arrays['contact_keys']);n=len(keys)
        if keys.shape!=(n,2) or not n or keys.dtype.kind not in 'iu' or len(np.unique(keys,axis=0))!=n:raise ValueError('Invalid material inventory')
        for name,shape in [('contact_supported',(n,)),('contact_active',(n,)),('contact_elastic_slip',(n,3)),('contact_multipliers_N',(n,3))]:
            if np.shape(arrays[name])!=shape:raise ValueError('Contact state shape mismatch')
        if np.asarray(arrays['network_parameters']).ndim!=1:raise ValueError('Flat complete NN parameter state required')
        for b in body_ids:
            u,F,e=[np.asarray(arrays['body%d_%s'%(b,k)]) for k in ['u','F','strain']]
            if u.ndim!=2 or u.shape[1]!=3 or not len(u) or F.ndim!=4 or F.shape[-2:]!=(3,3) or not F.shape[0] or not F.shape[1] or e.shape!=F.shape:
                raise ValueError('Body displacement/material history shapes mismatch')

    def _write_bundle(self,arrays,metadata,parent_id):
        arrays={name:np.asarray(v) for name,v in arrays.items()};self._validate_shapes(arrays,metadata['body_ids'])
        temp=self.root/'staging'/uuid.uuid4().hex;temp.mkdir()
        with (temp/'state.npz').open('xb') as stream:
            np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        manifest=dict(metadata=metadata,parent_id=parent_id,contract_sha256=self.contract_sha256,state_sha256=_digest(temp/'state.npz'))
        raw=_bytes(manifest);identity=hashlib.sha256(raw).hexdigest();_write_new(temp/'manifest.json',raw)
        target=self.root/'states'/identity
        if target.exists():
            if (target/'manifest.json').read_bytes()!=raw or _digest(target/'state.npz')!=manifest['state_sha256']:raise ValueError('Existing immutable bundle corrupted')
            # Duplicate/orphan staging is deliberately not recursively deleted.
        else:_retry_windows_publish(lambda:os.rename(temp,target))
        return identity

    def _load_bundle(self,identity):
        if not isinstance(identity,str) or not re.fullmatch('[0-9a-f]{64}',identity):raise ValueError('Invalid bundle ID')
        folder=self.root/'states'/identity;raw=(folder/'manifest.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=identity:raise ValueError('Checkpoint manifest hash mismatch')
        manifest=json.loads(raw)
        if manifest['contract_sha256']!=self.contract_sha256 or _digest(folder/'state.npz')!=manifest['state_sha256']:raise ValueError('Checkpoint state hash/contract mismatch')
        with np.load(folder/'state.npz',allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
        self._validate_shapes(arrays,manifest['metadata']['body_ids'])
        for a in arrays.values():a.setflags(write=False)
        return dict(id=identity,metadata=manifest['metadata'],parent_id=manifest['parent_id'],arrays=arrays)

    def _valid_physical_state(self,state):
        a=state['arrays'];meta=state['metadata']
        if any(not np.isfinite(v).all() for v in a.values()):raise ValueError('Nonfinite trial cannot be accepted; raw bundle retained')
        contact=ContactPathState(a['contact_keys'],a['contact_supported'],a['contact_active'],a['contact_elastic_slip'],
            meta['angle_deg'],meta['accepted_steps'],meta['geometry_id'])
        force=a['contact_multipliers_N']
        if np.any(force[:,0]<0) or np.any(force[~contact.active]!=0):raise ValueError('Open/unsupported contact force or tensile normal multiplier')
        for b in meta['body_ids']:
            F=a['body%d_F'%b];e=a['body%d_strain'%b]
            if np.any(np.linalg.det(F)<=0) or not np.allclose(e,np.swapaxes(e,-1,-2),atol=1e-12,rtol=1e-12):raise ValueError('Invalid accepted body material history')
        return contact

    def initialize(self,arrays,*,body_ids,geometry_id):
        self._validate_shapes(arrays,body_ids)
        if not isinstance(geometry_id,str) or not geometry_id:raise ValueError('Reference geometry identity required')
        with self._lock():
            if (self.root/'HEAD.json').exists():raise ValueError('Cannot overwrite existing accepted/reference HEAD')
            meta=dict(angle_deg=0.,accepted_steps=0,body_ids=list(map(int,body_ids)),geometry_id=geometry_id)
            identity=self._write_bundle(arrays,meta,None);s=self._load_bundle(identity);self._valid_physical_state(s)
            self._publish_head(dict(id=identity,angle_deg=0.,generation=0,reference_only=True,contract_sha256=self.contract_sha256,audit_sha256=None))
            return identity

    def recover(self):
        head=self._head();state=self._load_bundle(head['id']);meta=state['metadata']
        if head['generation']!=meta['accepted_steps'] or head['angle_deg']!=meta['angle_deg'] or head['contract_sha256']!=self.contract_sha256:
            raise ValueError('HEAD/state mismatch')
        if not head['reference_only']:
            path=self.root/'audits'/(head['audit_sha256']+'.json')
            if _digest(path)!=head['audit_sha256']:raise ValueError('Accepted audit corrupted')
            audit=json.loads(path.read_text())
            if audit['trial_id']!=head['id']:raise ValueError('Accepted audit identity mismatch')
        self._valid_physical_state(state);state['head']=head;return state

    def stage(self,arrays,*,angle_deg,body_ids,geometry_id):
        old=self.recover()
        if not np.isfinite(angle_deg) or not old['metadata']['angle_deg']<angle_deg<=15 or not isinstance(geometry_id,str) or not geometry_id:
            raise ValueError('Trial angle/geometry invalid')
        self._validate_shapes(arrays,body_ids)
        meta=dict(angle_deg=float(angle_deg),accepted_steps=old['metadata']['accepted_steps']+1,body_ids=list(map(int,body_ids)),geometry_id=geometry_id)
        return self._write_bundle(arrays,meta,old['id'])

    def reject(self,trial_id,reason):
        trial=self._load_bundle(trial_id)
        with self._lock():
            path=self.root/'rejections'/(trial_id+'.json')
            if path.exists():return
            _write_new(path,_bytes(dict(trial_id=trial_id,parent_id=trial['parent_id'],reason=str(reason))))

    def commit(self,trial_id,audit_path):
        trial=self._load_bundle(trial_id);raw=Path(audit_path).read_bytes();audit=json.loads(raw)
        with self._lock():
            old=self.recover()
            if trial['parent_id']!=old['id'] or (self.root/'rejections'/(trial_id+'.json')).exists():raise ValueError('Rejected/stale increment cannot commit')
            if audit.get('trial_id')!=trial_id or audit.get('parent_id')!=old['id'] or audit.get('contract_sha256')!=self.contract_sha256:
                raise ValueError('Audit identity/contract mismatch')
            if audit.get('diagnostic_only') is not False or any(audit.get('gates',{}).get(g) is not True for g in REQUIRED_GATES):
                raise ValueError('Missing/failed/diagnostic-only independent physical gate')
            a,b=old['arrays'],trial['arrays'];meta=trial['metadata']
            if meta['body_ids']!=old['metadata']['body_ids'] or any(np.shape(a[k])!=np.shape(b[k]) for k in a if k.startswith('body') or k=='network_parameters'):
                raise ValueError('Body/NN schema changed across increment')
            if meta['accepted_steps']!=old['metadata']['accepted_steps']+1 or not old['metadata']['angle_deg']<meta['angle_deg']<=15:
                raise ValueError('Wrong increment epoch/angle')
            old_contact=self._valid_physical_state(old);self._valid_physical_state(trial);tx=PathTransaction(old_contact)
            candidate=tx.propose(b['contact_keys'],b['contact_supported'],b['contact_active'],b['contact_elastic_slip'],meta['angle_deg'],meta['geometry_id'],
                resolved_events=audit.get('resolved_events'),endpoint_geometry_id=audit.get('endpoint_geometry_id'))
            tx.commit(candidate,audit['gates'],candidate.fingerprint)
            ah=hashlib.sha256(raw).hexdigest();path=self.root/'audits'/(ah+'.json')
            if path.exists():
                if path.read_bytes()!=raw:raise ValueError('Audit hash collision/corruption')
            else:_write_new(path,raw)
            self._publish_head(dict(id=trial_id,angle_deg=meta['angle_deg'],generation=meta['accepted_steps'],reference_only=False,
                contract_sha256=self.contract_sha256,audit_sha256=ah))
            return trial_id
