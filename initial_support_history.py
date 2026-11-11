"""Old zero-field extension on an unloaded coplanar initial interface ONLY.

This initializes known old memory, not a loaded contact state or an event
certificate. Raw areas/support masks are never changed. Other activation,
release, nonzero prior history and later increments still require event solves.
"""
import numpy as np,hashlib
from projected_path_state import _keys


def support_agreement(raw_mass):
    mass=np.array(raw_mass,dtype=float,copy=True)
    if mass.ndim!=2 or not mass.shape[0] or not mass.shape[1] or not np.isfinite(mass).all():raise ValueError('Finite raw support samples required')
    positive=mass>0;classification=np.full(mass.shape[1],'unresolved_sign',dtype='<U24')
    classification[np.all(positive,axis=0)]='positive_in_all_samples'
    classification[np.all(~positive,axis=0)]='zero_in_all_samples'
    classification[np.any(mass<0,axis=0)]='negative_mass_unresolved'
    return dict(raw_mass=mass,classification=classification,physical_branch_certified=False,
        scope='Numerical sample agreement only; no rigorous error bound or physical support certification')


class CoplanarZeroHistorySeed:
    def __init__(self,store,pair,keys,source_positions,source_faces,target_positions,target_faces):
        old=store.recover();a=old['arrays'];meta=old['metadata'];keys=_keys(keys)
        if meta['angle_deg']!=0 or meta['accepted_steps']!=0 or old['head']['reference_only'] is not True:raise ValueError('Initial unloaded reference HEAD required; no later-step memory reset')
        if keys.ndim!=2 or keys.shape[1]!=2 or not len(keys) or np.any(keys[:,0]!=pair) or len(np.unique(keys,axis=0))!=len(keys):raise ValueError('Explicit unique incoming pair/material keys required')
        lookup={tuple(k):i for i,k in enumerate(a['contact_keys'])}
        try:ix=np.array([lookup[tuple(k)] for k in keys])
        except KeyError as error:raise ValueError('Incoming key missing from original full inventory') from error
        if np.any(a['contact_supported'][ix]) or np.any(a['contact_active'][ix]):raise ValueError('Seed applies only to previously unsupported/inactive material keys')
        zero=['contact_multipliers_N','contact_elastic_slip','normal_augmented_multiplier_MPa']
        zero += ['body%d_%s'%(b,name) for b in meta['body_ids'] for name in ['u','strain']]
        if any(name not in a or not np.isfinite(a[name]).all() or np.any(a[name]!=0) for name in zero):raise ValueError('Explicit old globally unloaded zero fields required; never reset a preloaded state')
        for b in meta['body_ids']:
            F=a['body%d_F'%b]
            if not np.array_equal(F,np.broadcast_to(np.eye(3),F.shape)):raise ValueError('Original undeformed material reference required')
        xs=np.asarray(source_positions,float);xt=np.asarray(target_positions,float);sf=np.asarray(source_faces);tf=np.asarray(target_faces)
        for X,faces in [(xs,sf),(xt,tf)]:
            if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all() or faces.ndim!=2 or faces.shape[1]!=4 or faces.dtype.kind not in 'iu' or not len(faces) or np.any(faces<0) or np.any(faces>=len(X)):raise ValueError('Original finite Q4 interface geometry required')
        combined=np.r_[xs,xt];axes=np.flatnonzero(np.ptp(combined,axis=0)==0.)
        if len(axes)!=1:raise ValueError('This initializer requires one exactly common coordinate-aligned plane; no snapping or gap tolerance')
        axis=int(axes[0])
        def directions(X,faces):
            T=X[faces];normal=np.cross(T[:,1]-T[:,0],T[:,3]-T[:,0]);component=normal[:,axis]
            if np.any(component==0) or not np.isfinite(component).all():raise ValueError('Nondegenerate opposed interface faces required')
            return np.sign(component)
        ns=directions(xs,sf);nt=directions(xt,tf)
        if not (np.all(ns==ns[0]) and np.all(nt==-ns[0])):raise ValueError('Source and target normals must be consistently opposed')
        self.parent_id=old['id'];self._keys=keys.copy();self._keys.setflags(write=False);self._allowed=set(map(tuple,keys))
        self._elastic=a['contact_elastic_slip'][ix].copy();self._normal=a['normal_augmented_multiplier_MPa'][ix].copy()
        self._elastic.setflags(write=False);self._normal.setflags(write=False)
        self._report=dict(parent_id=self.parent_id,pair=int(pair),material_keys=keys.tolist(),coordinate_plane_axis=axis,coordinate_plane_value_mm=float(combined[0,axis]),
            source_geometry_sha256=hashlib.sha256(xs.tobytes()+sf.tobytes()).hexdigest(),target_geometry_sha256=hashlib.sha256(xt.tobytes()+tf.tobytes()).hexdigest(),
            history_initialized=True,events_resolved=False,normal_state_solved=False,load_advanced=False,accepted_steps=0,
            scope='Extension of explicit old zero fields at an exactly coplanar unloaded reference; no event-angle/native/loaded-state certificate')

    @property
    def report(self):return dict(self._report)

    def prior(self,store,keys):
        if store.recover()['id']!=self.parent_id:raise ValueError('Initial history seed belongs to a stale accepted parent')
        keys=_keys(keys)
        if keys.ndim!=2 or keys.shape[1]!=2 or len(np.unique(keys,axis=0))!=len(keys):raise ValueError('Unique incoming material keys required')
        lookup={tuple(k):i for i,k in enumerate(self._keys)}
        try:ix=np.array([lookup[tuple(k)] for k in keys],int)
        except KeyError as error:raise ValueError('Key has no initial zero-field witness') from error
        result=dict(elastic_slip_global=self._elastic[ix],normal_augmented_multiplier_MPa=self._normal[ix])
        for a in result.values():a.setflags(write=False)
        return result
