"""Material-keyed, immutable contact history and explicit trial transactions.

This is path infrastructure, not a nonlinear solve or native history certificate.
All original source points remain in the inventory even with zero support.
Event evidence and audit hashes must originate from independently solved trials.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np

REQUIRED_GATES=frozenset(['equilibrium','constitutive','free_boundary','interface_traction',
    'penetration','cone','balance','dissipation','current_geometry','history_transport',
    'native_contact_contract','finite_MPC','EAS_stress_recovery'])


def _keys(values):
    a=np.asarray(values)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or np.any(a!=np.floor(a)):
        raise ValueError('Material keys must be finite integers without truncation')
    if np.any(a<0) or np.any(a>=2**63):raise ValueError('Material keys outside int64 domain')
    return a.astype(np.int64)


def _mask(values):
    a=np.asarray(values)
    if a.dtype.kind not in 'biuf' or not np.isfinite(a).all() or np.any((a!=0)&(a!=1)):
        raise ValueError('Support/activity must be known binary states')
    return a.astype(bool)


class TransitionRequired(ValueError):
    def __init__(self,events):
        self.events=events
        super().__init__('Support/activity transition requires an equilibrated event endpoint')


@dataclass(frozen=True)
class ContactPathState:
    keys:np.ndarray
    supported:np.ndarray
    active:np.ndarray
    elastic_slip:np.ndarray
    angle_deg:float
    accepted_steps:int
    geometry_id:str

    def __post_init__(self):
        object.__setattr__(self,'keys',_keys(self.keys))
        object.__setattr__(self,'supported',_mask(self.supported))
        object.__setattr__(self,'active',_mask(self.active))
        for name,dtype in [('keys',np.int64),('supported',bool),('active',bool),('elastic_slip',float)]:
            a=np.array(getattr(self,name),dtype=dtype,copy=True);a.setflags(write=False);object.__setattr__(self,name,a)
        n=len(self.keys)
        if self.keys.shape!=(n,2) or len(np.unique(self.keys,axis=0))!=n:raise ValueError('Invalid pair/material node inventory')
        if self.supported.shape!=(n,) or self.active.shape!=(n,) or self.elastic_slip.shape!=(n,3):raise ValueError('History shape mismatch')
        if not np.isfinite(self.elastic_slip).all() or np.any(self.active&~self.supported):raise ValueError('Invalid support/activity history')
        if np.any(self.elastic_slip[~self.active]!=0.):raise ValueError('Open or unsupported point carries unresolved elastic memory')
        if not np.isfinite(self.angle_deg) or not 0<=self.angle_deg<=15 or not np.isfinite(self.accepted_steps) or self.accepted_steps<0 or self.accepted_steps!=int(self.accepted_steps) or not isinstance(self.geometry_id,str) or not self.geometry_id:
            raise ValueError('Invalid load state or geometry identity')

    @property
    def fingerprint(self):
        h=hashlib.sha256(json.dumps([float(self.angle_deg),int(self.accepted_steps),self.geometry_id]).encode())
        for a in [self.keys,self.supported,self.active,self.elastic_slip]:
            h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
        return h.hexdigest()

    def save(self,path):
        path=Path(path)
        if path.suffix!='.npz':raise ValueError('Checkpoint must name the exact .npz file')
        try:
            with path.open('xb') as stream:
                np.savez_compressed(stream,keys=self.keys,supported=self.supported,active=self.active,elastic_slip=self.elastic_slip,
                    angle_deg=self.angle_deg,accepted_steps=self.accepted_steps,geometry_id=self.geometry_id,fingerprint=self.fingerprint)
        except FileExistsError:raise ValueError('Never overwrite an accepted history checkpoint')

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            s=cls(a['keys'],a['supported'],a['active'],a['elastic_slip'],float(a['angle_deg']),int(a['accepted_steps']),str(a['geometry_id']))
            if s.fingerprint!=str(a['fingerprint']):raise ValueError('History checkpoint fingerprint mismatch')
            return s


class PathTransaction:
    def __init__(self,accepted):self.accepted=accepted;self._trials={}

    def propose(self,keys,supported,active,elastic_slip,angle_deg,geometry_id,*,resolved_events=None,endpoint_geometry_id=None):
        old=self.accepted;keys=_keys(keys)
        lookup={tuple(k):i for i,k in enumerate(keys)}
        if keys.shape!=old.keys.shape or len(lookup)!=len(keys) or set(lookup)!=set(map(tuple,old.keys)):
            raise ValueError('Every original material point must remain in the inventory')
        index=np.array([lookup[tuple(k)] for k in old.keys]);supported=_mask(supported)[index]
        active=_mask(active)[index];elastic=np.asarray(elastic_slip,float)[index]
        if not old.angle_deg<angle_deg<=15:raise ValueError('Trial must advance from the last accepted angle')
        events=[]
        for before,after,up,down in [(old.supported,supported,'support_gain','support_loss'),(old.active,active,'closure','release')]:
            for i in np.flatnonzero(before!=after):events.append(dict(pair=int(old.keys[i,0]),node=int(old.keys[i,1]),kind=up if after[i] else down))
        canonical=lambda values:sorted((int(v['pair']),int(v['node']),v['kind']) for v in values)
        if events and (resolved_events is None or endpoint_geometry_id!=geometry_id or canonical(events)!=canonical(resolved_events)):
            raise TransitionRequired(events)
        candidate=ContactPathState(old.keys,supported,active,elastic,float(angle_deg),old.accepted_steps+1,geometry_id)
        self._trials[candidate.fingerprint]=old.fingerprint
        return candidate

    def reject(self,candidate):
        if candidate.fingerprint not in self._trials:raise ValueError('Unknown trial')
        del self._trials[candidate.fingerprint]

    def commit(self,candidate,gates,audited_fingerprint):
        key=candidate.fingerprint
        if self._trials.get(key)!=self.accepted.fingerprint:raise ValueError('Unknown, rejected or stale trial')
        if audited_fingerprint!=key:raise ValueError('Audit belongs to a different trial')
        if any(gates.get(name) is not True for name in REQUIRED_GATES):raise ValueError('Missing or failed physical acceptance gate')
        self.accepted=candidate;self._trials.clear();return candidate
