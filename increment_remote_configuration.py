"""Finite remote constraint tied to the actual accepted geometry and pose.

Later steps require a saved pose; reconstructing identity or total-angle pose
would discard accepted finite motion. Native MPC conformance is separate.
"""
import numpy as np
from increment_configuration import load_angle_deg
from finite_remote_constraints import finite_remote_map,finite_remote_residual,remote_jacobian
from remote_reaction_hessian import weighted_remote_hessian_factors
from finite_remote_increment import remote_increment_map,remote_increment_residual,remote_increment_jacobian,remote_increment_hessian_factors


class RemoteConstraintConfiguration:
    def __init__(self,context,boundary,mesh,*,body=3):
        self.context=context;self.angle=np.deg2rad(load_angle_deg(context))
        self.node_ids=np.array(boundary['remote_node_ids'],copy=True);ix=np.searchsorted(mesh['node_ids'],self.node_ids)
        if np.any(ix>=len(mesh['node_ids'])) or not np.array_equal(mesh['node_ids'][ix],self.node_ids):
            raise ValueError('Original remote nodes do not belong to the expected body')
        self.original=np.array(boundary['remote_points'],float,copy=True);self.pilot=np.array(boundary['pilot_point'],float,copy=True)
        if not np.array_equal(mesh['X'][ix],self.original):raise ValueError('Remote original coordinates differ from original body')
        self.weights=np.array(boundary['remote_weights'],float,copy=True)
        self.reference=self.original.copy();self.pose=dict(rotation=np.eye(3),pilot_position=self.pilot.copy())
        if context is not None:
            context.verify_parent_unchanged();old=context.store.recover()
            if old['id']!=context.parent_id:raise ValueError('Accepted remote parent changed')
            u=context.old_body_displacement(body)
            if u.shape!=mesh['X'].shape:raise ValueError('Accepted remote body topology differs')
            self.reference+=u[ix];a=old['arrays']
            required=['remote_rotation','remote_pilot_position','remote_node_ids','remote_weights']
            if all(k in a for k in required):
                if not np.array_equal(a['remote_node_ids'],self.node_ids):raise ValueError('Accepted remote node inventory differs')
                self.weights=np.array(a['remote_weights'],float,copy=True)
                self.pose=dict(rotation=np.array(a['remote_rotation'],copy=True),pilot_position=np.array(a['remote_pilot_position'],copy=True))
            elif not (context.accepted_steps==0 and context.angle_deg==0 and old['head']['reference_only'] is True and np.array_equal(u,np.zeros_like(u))):
                raise ValueError('Noninitial accepted remote state has no recorded finite pose/weights; no identity reset')
        if self.weights.shape!=(len(self.node_ids),) or not np.isfinite(self.weights).all() or np.any(self.weights<0) or self.weights.sum()<=0:
            raise ValueError('Explicit finite accepted remote weights required')
        # Validate the saved pose using the same finite map as all derivatives.
        if context is not None:remote_increment_map(self.reference,self.reference,self.weights,self.pose)

    def residual(self,current):
        if self.context is None:return finite_remote_residual(self.original,current,self.weights,self.pilot,self.angle)
        return remote_increment_residual(self.reference,current,self.weights,self.pose,self.pilot,self.angle)

    def jacobian(self,current):
        if self.context is None:return remote_jacobian(self.original,current,self.weights,self.pilot,self.angle)
        return remote_increment_jacobian(self.reference,current,self.weights,self.pose,self.pilot,self.angle)

    def hessian(self,current,reaction):
        if self.context is None:return weighted_remote_hessian_factors(self.original,current,self.weights,self.pilot,self.angle,reaction)
        return remote_increment_hessian_factors(self.reference,current,self.weights,self.pose,self.pilot,self.angle,reaction)

    def candidate_state(self,current):
        if self.context is None:value=finite_remote_map(self.original,current,self.weights,self.pilot)
        else:value=remote_increment_map(self.reference,current,self.weights,self.pose)
        return dict(remote_rotation=np.array(value['rotation'],copy=True),remote_pilot_position=np.array(value['pilot_position'],copy=True),
            remote_node_ids=self.node_ids.copy(),remote_weights=self.weights.copy())
