"""Immutable old material/contact state from the one accepted full-state HEAD.

Reading a trial candidate or substituting current pressure for old augmentation
is deliberately unsupported. Transport on changed branches needs an actual
event endpoint solve; this persistent-branch accessor never resets memory.
"""
import numpy as np
from projected_path_state import _keys,_mask,TransitionRequired


class AcceptedIncrementContext:
    def __init__(self,store):
        state=store.recover();self.parent_id=state['id'];self.angle_deg=state['metadata']['angle_deg']
        self.accepted_steps=state['metadata']['accepted_steps'];self.body_ids=tuple(state['metadata']['body_ids'])
        self._arrays=state['arrays'];a=self._arrays;self._lookup={tuple(k):i for i,k in enumerate(a['contact_keys'])}
        multiplier=a.get('normal_augmented_multiplier_MPa')
        if multiplier is None or np.shape(multiplier)!=(len(self._lookup),) or not np.isfinite(multiplier).all() or np.any(multiplier<0):
            raise ValueError('Explicit finite old augmented multiplier required from accepted state')
        if np.any(multiplier[~a['contact_supported']]!=0):raise ValueError('Unsupported normal memory requires resolved event history')

    def _indices(self,keys):
        keys=_keys(keys)
        if keys.ndim!=2 or keys.shape[1]!=2 or len(np.unique(keys,axis=0))!=len(keys):raise ValueError('Unique pair/material keys required')
        try:return np.array([self._lookup[tuple(k)] for k in keys],int)
        except KeyError as error:raise ValueError('Unknown material point; no implicit zero history') from error

    def body_history(self,body,first,last):
        if body not in self.body_ids or not all(isinstance(v,(int,np.integer)) and not isinstance(v,bool) for v in [body,first,last]):raise ValueError('Explicit body/chunk indices required')
        F=self._arrays['body%d_F'%body];e=self._arrays['body%d_strain'%body]
        if not 0<=first<last<=len(F):raise ValueError('Invalid old material history chunk')
        return dict(F=F[first:last],strain=e[first:last])

    def normal_history(self,keys):
        result=self._arrays['normal_augmented_multiplier_MPa'][self._indices(keys)].copy();result.setflags(write=False);return result

    def initial_support_prior(self,seed,store,keys):
        if seed.parent_id!=self.parent_id:raise ValueError('Initial support seed belongs to another accepted parent')
        ix=self._indices(keys);value=seed.prior(store,keys)
        np.testing.assert_array_equal(value['elastic_slip_global'],self._arrays['contact_elastic_slip'][ix])
        np.testing.assert_array_equal(value['normal_augmented_multiplier_MPa'],self._arrays['normal_augmented_multiplier_MPa'][ix])
        return value

    def evaluate_bulk_chunk(self,body,reference,connectivity,trial_u,first,last):
        from finite_enhanced_batch import evaluate_batch
        X=np.asarray(reference,float);u=np.asarray(trial_u,float);conn=np.asarray(connectivity)
        old=self.body_history(body,first,last)
        if conn.dtype.kind not in 'iu' or conn.ndim!=2 or conn.shape[1]!=8 or len(conn)!=len(self._arrays['body%d_F'%body]):raise ValueError('Original complete material connectivity required')
        if X.shape!=self._arrays['body%d_u'%body].shape or u.shape!=X.shape or np.any(conn<0) or np.any(conn>=len(X)):raise ValueError('Trial/reference/accepted topology mismatch')
        cells=conn[first:last]
        degenerate=np.any(np.diff(np.sort(cells,axis=1),axis=1)==0,axis=1)
        return evaluate_batch(X[cells],u[cells],history=old,enhanced=~degenerate)

    def friction_prior(self,keys,rotations,tangent_frames,*,supported,active):
        ix=self._indices(keys);R=np.asarray(rotations,float);T=np.asarray(tangent_frames,float);n=len(ix)
        if R.shape!=(n,3,3) or T.shape!=(n,2,3) or not np.isfinite(R).all() or not np.isfinite(T).all():raise ValueError('Finite current transport/frame arrays required')
        if not np.allclose(R@np.swapaxes(R,-1,-2),np.eye(3),atol=1e-12,rtol=1e-12) or not np.allclose(np.linalg.det(R),1,atol=1e-12,rtol=1e-12):raise ValueError('Proper objective rotations required')
        if not np.allclose(T@np.swapaxes(T,-1,-2),np.eye(2),atol=1e-12,rtol=1e-12):raise ValueError('Orthonormal current tangent frames required')
        support=_mask(supported);act=_mask(active)
        if support.shape!=(n,) or act.shape!=(n,) or np.any(act&~support):raise ValueError('Invalid current branch inventory')
        events=[]
        for old,new,up,down in [(self._arrays['contact_supported'][ix],support,'support_gain','support_loss'),(self._arrays['contact_active'][ix],act,'closure','release')]:
            for j in np.flatnonzero(old!=new):events.append(dict(pair=int(keys[j,0]),node=int(keys[j,1]),kind=up if new[j] else down))
        if events:raise TransitionRequired(events)
        rotated=np.einsum('nij,nj->ni',R,self._arrays['contact_elastic_slip'][ix])
        normal=np.cross(T[:,0],T[:,1])
        if np.any(abs(np.einsum('ni,ni->n',rotated,normal))>1e-10*np.maximum(np.linalg.norm(rotated,axis=1),1e-12)):
            raise ValueError('Transported old memory has unresolved normal component; never project it away')
        result=np.einsum('nij,nj->ni',T,rotated);result.setflags(write=False);return result
