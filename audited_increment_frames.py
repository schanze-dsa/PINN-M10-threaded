"""Material-frame provider from a same-parent independent nonlinear replay.

Reads actual old/current frames, never infers accepted history from a trial.
The consumer must still resolve any reported branch event before acceptance.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from audited_increment_identity import audited_increment_metadata
from increment_contact_replay import transport_old_elastic


class AuditedIncrementFrames:
    def __init__(self,audit,context,candidate_sha256):
        self.audit=Path(audit);self.context=context
        identity=json.loads((self.audit/'contract.json').read_text());report=json.loads((self.audit/'summary.json').read_text())
        audited_increment_metadata(context,identity)
        if report.get('stage')!='complete_nonlinear_audit_unaccepted' or identity.get('candidate_sha256')!=candidate_sha256 or report.get('candidate_sha256')!=candidate_sha256:
            raise ValueError('Complete independently replayed same-candidate material frames required')
        paths=[self.audit/name for name in ['contract.json','summary.json','candidate.npz']]
        if self._digest(paths[-1])!=candidate_sha256:raise ValueError('Candidate changed before reading material frames')
        with np.load(paths[-1]) as a:self.keys=a['contact_keys'].copy()
        self.old=np.empty((len(self.keys),2,3));self.current=np.empty_like(self.old);self.active=np.empty(len(self.keys),bool)
        for cid in np.unique(self.keys[:,0]):
            file=self.audit/('pair%d/contact_raw.npz'%cid);paths.append(file)
            with np.load(file) as raw:
                mask=self.keys[:,0]==cid
                if not np.array_equal(raw['node_ids'],self.keys[mask,1]):raise ValueError('Independent material frame inventory differs from NN candidate')
                self.old[mask]=raw['old_tangent_frame'];self.current[mask]=raw['current_tangent_frame'];self.active[mask]=raw['coefficient_MPa'][:,0]>0
        # Validate the complete actual old memory/frame pair without replacing
        # the event-aware history accessor or synthesizing new material points.
        ix=context._indices(self.keys)
        transport_old_elastic(context._arrays['contact_elastic_slip'][ix],self.old,self.current)
        self.hashes={str(f):self._digest(f) for f in paths};context.verify_parent_unchanged()
    @staticmethod
    def _digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
    def __call__(self,keys):
        self.context.verify_parent_unchanged()
        if not np.array_equal(keys,self.keys):raise ValueError('NN material key order differs from independent replay')
        if any(self._digest(f)!=h for f,h in self.hashes.items()):raise ValueError('Audited material frame input changed')
        return dict(keys=self.keys.copy(),old_frame=self.old.copy(),current_frame=self.current.copy(),active=self.active.copy(),
            parent_id=self.context.parent_id,target_angle_deg=self.context.target_angle_deg,input_paths=list(self.hashes))
