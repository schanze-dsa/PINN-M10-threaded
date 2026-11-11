"""Feasible NN nodal forces + complete frozen KKT/contact objective.

Only a local nonlinear-outer-iterate proposal, never a load acceptance. Frozen
reference masses define NN force units; current mass remains differentiated in
the contact law. Retained gauge reactions vanish; original physical reactions
are responses, not fictitious zero-force boundary conditions.
"""
import numpy as np
import tensorflow as tf
from joint_contact_residual import current_contact_residual
from joint_multiscale_features import checked_frequencies,parameter_count
from pair_contact_monitor import summarize_pair_residuals
from nonlinear_kinematic_rows import NonlinearKinematicRowsResponse
from current_selected_area import SelectedAreaSupportEvent


class InfeasibleJointTrial(ValueError):
    def __init__(self,message,raw):super().__init__(message);self.raw=raw


class JointInterfaceProblem:
    def __init__(self,response,coordinates,parameters,pair_ids,controls,prior_elastic_slip,*,hidden=(24,24),displacement_radius_mm=2e-4,normal_model='ideal_complementarity',normal_multiplier_history=None,native_penetration_tolerance_mm=None,feature_frequencies=()):
        self.response=response;self.coordinates=[tf.constant(c,tf.float64) for c in coordinates]
        self.hidden=tuple(hidden);self.parameters0=np.asarray(parameters,float).copy();self.pair_ids=np.asarray(pair_ids)
        self.feature_frequencies=checked_frequencies(feature_frequencies)
        self.input_width=3+6*len(self.feature_frequencies)
        self.n=len(pair_ids);self.displacement_radius_mm=float(displacement_radius_mm)
        if self.displacement_radius_mm<=0 or not np.isfinite(self.displacement_radius_mm):raise ValueError('Positive explicit outer trust radius required')
        if sum(len(c) for c in coordinates)!=self.n or response.lam0.shape!=(3*self.n,) or response.h0.shape!=(4*self.n,):raise ValueError('Current NN/contact row mismatch')
        expected=parameter_count(len(coordinates),self.hidden,response.gauge_count,self.feature_frequencies)
        if self.parameters0.shape!=(expected,) or not np.isfinite(self.parameters0).all():raise ValueError('Complete original architecture parameter vector required')
        if any(c.shape.rank!=2 or c.shape[1]!=3 or not np.isfinite(c).all() for c in self.coordinates):raise ValueError('Finite original normalized coordinates required')
        if not np.isfinite(response.h0).all() or np.any(response.h0[3*self.n:]<=0):raise ValueError('Positive current supported area required')
        self.x=tf.Variable(self.parameters0,dtype=tf.float64)
        self.y0=tf.stop_gradient(self._outputs(self.x));area=response.h0[3*self.n:].copy()
        self.area=tf.constant(area,tf.float64);q0=response.lam0.reshape(self.n,3)/area[:,None];mu=np.asarray(controls['mu'],float)
        if mu.shape not in [(),(self.n,)] or np.any(mu<=0) or not np.isfinite(mu).all():raise ValueError('Invalid friction coefficient')
        v0=np.divide(q0[:,1:],(mu*q0[:,0])[:,None],out=np.zeros((self.n,2)),where=q0[:,0,None]>0)
        if np.any(q0[:,0]<0) or np.any(np.linalg.norm(v0,axis=1)>1+1e-10) or np.any(q0[q0[:,0]==0,1:]!=0):raise ValueError('Own base forces violate cone parameterization')
        self.root=tf.constant(np.sqrt(q0[:,0]),tf.float64);self.vbase=tf.constant(v0,tf.float64)
        self.mu=tf.constant(mu,tf.float64);self.controls={k:np.asarray(controls[k],float).copy() for k in ['kn','kt_floor','slto']}
        if any(a.shape!=(self.n,) or np.any(a<=0) or not np.isfinite(a).all() for a in self.controls.values()):raise ValueError('Positive per-point original contact controls required')
        if np.shape(prior_elastic_slip)!=(self.n,2) or not np.isfinite(prior_elastic_slip).all():raise ValueError('Explicit transported old elastic history required')
        self.prior=tf.constant(prior_elastic_slip,tf.float64)
        self.native_penetration_tolerance=None
        if native_penetration_tolerance_mm is not None:
            tol=np.asarray(native_penetration_tolerance_mm,float)
            if normal_model!='augmented_lagrange' or tol.shape!=(self.n,) or not np.isfinite(tol).all() or np.any(tol<=0):
                raise ValueError('Explicit positive per-material native allowance requires the original augmented normal model')
            self.native_penetration_tolerance=tf.constant(tol.copy(),tf.float64)
        if normal_model not in ['ideal_complementarity','augmented_lagrange']:raise ValueError('Unknown explicit normal model')
        self.normal_options=dict(normal_model=normal_model)
        if normal_model=='augmented_lagrange':
            old=np.asarray(normal_multiplier_history,float)
            if old.shape!=(self.n,) or not np.isfinite(old).all() or np.any(old<0):raise ValueError('Explicit old augmented normal history required')
            self.normal_options['normal_multiplier_history']=tf.constant(old.copy(),tf.float64)
        weight=np.empty(self.n);ps=np.empty(self.n);ts=np.empty(self.n);root_gain=np.empty(self.n)
        # Freeze scales from the own base state, never a FEM response field.
        for cid in np.unique(self.pair_ids):
            mask=self.pair_ids==cid;w=area[mask]/area[mask].sum();weight[mask]=w
            pscale=max(float(np.sqrt(w@(q0[mask,0]**2))),1.)
            tscale=max(float(np.sqrt(w@np.sum(q0[mask,1:]**2,axis=1))),.01)
            ps[mask]=pscale;ts[mask]=tscale;root_gain[mask]=np.sqrt(pscale)
        self.weights=tf.constant(weight,tf.float64);self.pscale=tf.constant(ps,tf.float64);self.tscale=tf.constant(ts,tf.float64)
        self.root_gain=tf.constant(root_gain,tf.float64)
        self.reaction_scale=max(float(np.linalg.norm(response.lam0)/np.sqrt(len(response.lam0))),1.)
        self.scales=dict(pressure_MPa=ps,tangent_MPa=ts,root_gain_sqrt_MPa=root_gain,weight=weight,
            retained_reaction_N=self.reaction_scale,gap_mm=1e-4,gauge_coordinate_gain=.001,
            normal_mode_code=np.array(int(normal_model=='augmented_lagrange')),normal_multiplier_history_MPa=np.asarray(normal_multiplier_history if normal_multiplier_history is not None else np.zeros(self.n)))
        self.chart_base_parameters=self.parameters0.copy();self.gauge_gain=.001
        self.gauge_parameter_origin=tf.zeros((response.gauge_count,),tf.float64)

    def force_chart(self):
        p=self.root.numpy()**2;q=np.c_[p,(self.mu.numpy()*p)[:,None]*self.vbase.numpy()]
        chart=dict(base_parameters=self.chart_base_parameters,base_output=self.y0.numpy(),base_reference_mass_mm2=self.area.numpy(),
            pressure_root=self.root.numpy(),tangent_base=self.vbase.numpy(),base_multipliers_N=self.area.numpy()[:,None]*q,
            gauge_parameter_origin=self.gauge_parameter_origin.numpy(),**self.scales)
        if self.native_penetration_tolerance is not None:chart['native_penetration_tolerance_mm']=self.native_penetration_tolerance.numpy()
        if self.feature_frequencies:chart['feature_frequencies']=np.asarray(self.feature_frequencies)
        return {k:np.array(v,copy=True) for k,v in chart.items()}

    def restore_force_chart(self,chart,*,gauge_origin,allow_loss_contract_migration=False):
        if checked_frequencies(chart.get('feature_frequencies',()))!=self.feature_frequencies:
            raise ValueError('Saved feature map differs; explicit learned-weight lift required')
        saved=chart.get('native_penetration_tolerance_mm')
        current=None if self.native_penetration_tolerance is None else self.native_penetration_tolerance.numpy()
        same=(saved is None and current is None) or (saved is not None and current is not None and np.array_equal(saved,current))
        if not same and allow_loss_contract_migration is not True:raise ValueError('Explicit loss-contract migration required; force chart cannot silently change penetration law')
        shapes=dict(base_parameters=self.parameters0.shape,base_output=(self.n,3),base_reference_mass_mm2=(self.n,),
            pressure_root=(self.n,),tangent_base=(self.n,2))
        if not (set(shapes)|set(self.scales)).issubset(chart):raise ValueError('Incomplete original NN force chart/scales')
        for k,shape in shapes.items():
            if np.shape(chart[k])!=shape or not np.isfinite(chart[k]).all():raise ValueError('Invalid saved NN force chart '+k)
        for k,v in self.scales.items():
            if np.shape(chart[k])!=np.shape(v) or not np.isfinite(chart[k]).all():raise ValueError('Invalid frozen training scale '+k)
        if int(chart['normal_mode_code'])!=int(self.scales['normal_mode_code']) or not np.array_equal(chart['normal_multiplier_history_MPa'],self.scales['normal_multiplier_history_MPa']):
            raise ValueError('NN chart restore must not change the original normal law/history')
        positive=['base_reference_mass_mm2','pressure_MPa','tangent_MPa','root_gain_sqrt_MPa','weight','retained_reaction_N','gap_mm','gauge_coordinate_gain']
        if any(np.any(np.asarray(chart[k])<=0) for k in positive) or np.any(chart['pressure_root']<0) or np.any(np.linalg.norm(chart['tangent_base'],axis=1)>1+1e-10):
            raise ValueError('Invalid positive/cone NN chart basis')
        origin=np.asarray(gauge_origin,float)
        if origin.shape!=(self.response.gauge_count,) or not np.isfinite(origin).all():raise ValueError('Explicit current gauge parameter origin required')
        output=self._outputs(tf.constant(chart['base_parameters'],tf.float64)).numpy()
        if not np.allclose(output,chart['base_output'],rtol=1e-12,atol=1e-12):raise ValueError('Saved chart does not belong to this NN architecture/input coordinate basis')
        self.chart_base_parameters=np.array(chart['base_parameters'],copy=True);self.y0=tf.constant(chart['base_output'],tf.float64)
        self.area=tf.constant(chart['base_reference_mass_mm2'],tf.float64);self.root=tf.constant(chart['pressure_root'],tf.float64);self.vbase=tf.constant(chart['tangent_base'],tf.float64)
        self.scales={k:np.array(chart[k],copy=True) for k in self.scales}
        self.weights=tf.constant(chart['weight'],tf.float64);self.pscale=tf.constant(chart['pressure_MPa'],tf.float64);self.tscale=tf.constant(chart['tangent_MPa'],tf.float64)
        self.root_gain=tf.constant(chart['root_gain_sqrt_MPa'],tf.float64);self.reaction_scale=float(chart['retained_reaction_N'])
        self.gauge_gain=float(chart['gauge_coordinate_gain']);self.gauge_parameter_origin=tf.constant(origin,tf.float64)

    def gauge_coordinates(self,parameters):
        gc=self.response.gauge_count
        return self.gauge_gain*(parameters[-gc:]-self.gauge_parameter_origin) if gc else tf.zeros((0,),tf.float64)

    def _outputs(self,v):
        result=[];k=0
        for coords in self.coordinates:
            y=coords
            if self.feature_frequencies:
                y=tf.concat([coords]+[v for f in self.feature_frequencies for v in (tf.sin(np.pi*f*coords),tf.cos(np.pi*f*coords))],axis=1)
            for layer,(a,b) in enumerate(zip((self.input_width,)+self.hidden,self.hidden+(3,))):
                W=tf.reshape(v[k:k+a*b],(a,b));k+=a*b;bias=v[k:k+b];k+=b;y=y@W+bias
                if layer<len(self.hidden):y=tf.tanh(y)
            result.append(y)
        return tf.concat(result,0)

    def multipliers(self):
        return self._multipliers_at(self.x)

    def _multipliers_at(self,x):
        delta=self._outputs(x)-self.y0;pressure=tf.square(self.root+self.root_gain*delta[:,0]);v=self.vbase+delta[:,1:]
        norm=tf.sqrt(tf.reduce_sum(v*v,axis=1)+tf.constant(1e-60,tf.float64));v=v/tf.maximum(tf.ones_like(norm),norm)[:,None]
        return self.area[:,None]*tf.concat([pressure[:,None],(self.mu*pressure)[:,None]*v],1)

    def residual_components(self,lam,h,r):
        residual=current_contact_residual(lam,h,self.prior,mu=self.mu,**self.controls,**self.normal_options)
        w=tf.sqrt(self.weights);gc=self.response.gauge_count
        penetration=tf.nn.relu(-h[:self.n])/1e-4 if self.native_penetration_tolerance is None else tf.nn.relu(-h[:self.n]-self.native_penetration_tolerance)/self.native_penetration_tolerance
        return dict(normal=w*residual['normal']/self.pscale,
            friction=tf.reshape(w[:,None]*residual['friction']/self.tscale[:,None],[-1]),
            penetration=w*penetration,
            retained_reaction=r[self.response.physical_constraints:]/self.reaction_scale/np.sqrt(gc) if gc else tf.zeros((0,),tf.float64))

    def residual_vector(self,lam,h,r):
        return tf.concat(list(self.residual_components(lam,h,r).values()),0)

    def evaluate(self,parameters,*,term_weights=None):
        x=np.asarray(parameters,float)
        if x.shape!=self.parameters0.shape or not np.isfinite(x).all():raise ValueError('Invalid joint parameter trial')
        names=('normal','friction','penetration','retained_reaction')
        if term_weights is None:term_weights=dict.fromkeys(names,1.)
        if set(term_weights)!=set(names) or any(not np.isscalar(v) or not np.isfinite(v) or v<0 for v in term_weights.values()):
            raise ValueError('Complete finite nonnegative diagnostic term weights required')
        self.x.assign(x)
        with tf.GradientTape() as tape:
            lam=self.multipliers();gc=self.response.gauge_count
            gauge=self.gauge_coordinates(self.x)
            preview_raw=None
            if isinstance(self.response,NonlinearKinematicRowsResponse):
                preview=self.response.base.forward(lam.numpy().ravel(),gauge.numpy())
                preview_raw=dict(parameters=x.copy(),multipliers_N=lam.numpy(),kinematics=preview['kinematics'],
                    reactions=preview['reactions'],displacement=preview['displacement'],gauge_increment=gauge.numpy())
                du=preview['displacement']-getattr(self.response,'trust_reference_u0',self.response.u0)
                if np.max(abs(du))>self.displacement_radius_mm:raise InfeasibleJointTrial('outer_displacement_trust_region',preview_raw)
            try:h,r,u=self.response.tensorflow_map(tf.reshape(lam,[-1]),gauge)
            except SelectedAreaSupportEvent as error:
                if preview_raw is None:raise
                raise InfeasibleJointTrial('support_event_requires_research: '+str(error),preview_raw) from error
            raw=dict(parameters=x.copy(),multipliers_N=lam.numpy(),kinematics=h.numpy(),reactions=r.numpy(),displacement=u.numpy(),gauge_increment=gauge.numpy())
            mass=raw['kinematics'][3*self.n:];du=raw['displacement']-getattr(self.response,'trust_reference_u0',self.response.u0)
            if not all(np.isfinite(v).all() for v in raw.values()):raise InfeasibleJointTrial('nonfinite_current_response',raw)
            if np.any(mass<=0):raise InfeasibleJointTrial('support_change_requires_current_research',raw)
            if np.max(abs(du))>self.displacement_radius_mm:raise InfeasibleJointTrial('outer_displacement_trust_region',raw)
            components=self.residual_components(lam,h,r)
            normal,friction,penetration,retained=[tf.reduce_sum(v*v) for v in components.values()]
            loss=sum(term_weights[k]*v for k,v in zip(names,(normal,friction,penetration,retained)))
        gradient=tape.gradient(loss,self.x).numpy()
        if not np.isfinite(loss) or not np.isfinite(gradient).all():raise InfeasibleJointTrial('nonfinite_joint_loss_gradient',raw)
        pair_terms=summarize_pair_residuals({k:v.numpy() for k,v in components.items()},self.pair_ids,
            pressure_scale=self.pscale.numpy(),tangent_scale=self.tscale.numpy())
        return dict(loss=float(loss),gradient=gradient,terms=dict(normal=float(normal),friction=float(friction),penetration=float(penetration),retained_reaction=float(retained)),pair_terms=pair_terms,raw=raw)


def _lbfgs_direction(g,memory):
    q=g.copy();coeff=[]
    for s,y,rho in reversed(memory):
        a=rho*(s@q);coeff.append(a);q-=a*y
    if memory:
        s,y,_=memory[-1];q*=float(s@y)/max(float(y@y),1e-30)
    for (s,y,rho),a in zip(memory,reversed(coeff)):q+=s*(a-rho*(y@q))
    return -q


def monotone_descent(evaluate,x0,*,max_updates=20,parameter_radius=.05,max_backtracks=35,on_trial=None,on_update=None):
    """Limited-memory backtracking, preserving every caller-reported raw trial.

    Local updates never imply physical acceptance, history commit or load advance.
    """
    if not isinstance(max_updates,int) or max_updates<1 or parameter_radius<=0 or max_backtracks<1:raise ValueError('Invalid local optimizer budget/radius')
    x=np.asarray(x0,float).copy();v=evaluate(x);memory=[];updates=0;reason='local_update_budget_end'
    if on_update:on_update(0,x,v)
    for iteration in range(1,max_updates+1):
        g=v['gradient'];direction=_lbfgs_direction(g,memory)
        if not np.isfinite(direction).all() or g@direction>=0:memory=[];direction=-g
        size=float(np.max(abs(direction)))
        if size==0:reason='local_zero_gradient';break
        direction*=min(1.,parameter_radius/size);slope=float(g@direction);step=1.;improved=False
        for backtrack in range(max_backtracks):
            trial=x+step*direction
            try:
                proposal=evaluate(trial)
                if on_trial:on_trial(trial,proposal,None)
            except InfeasibleJointTrial as e:
                proposal=None
                if on_trial:on_trial(trial,None,e)
            if proposal is not None and proposal['loss']<=v['loss']+1e-4*step*slope:
                s=trial-x;y=proposal['gradient']-g;curvature=float(s@y)
                if curvature>1e-12*np.linalg.norm(s)*np.linalg.norm(y):memory.append((s,y,1./curvature));memory=memory[-7:]
                else:memory=[]
                x=trial;v=proposal;updates+=1;improved=True
                if on_update:on_update(updates,x,v)
                break
            step*=.5
        if not improved:reason='local_line_search_requires_refresh';break
    return dict(parameters=x,evaluation=v,updates=updates,reason=reason,physical_accepted=False,accepted_load_steps=0)
