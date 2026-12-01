"""Local implicit physical corrector, separate from learned force prediction.

Auxiliary (possibly signed) Newton loads are algebraic iterates, not physical
candidates. The forward law retains original augmentation, current mass and
both tangential return-map components. No clipping of stored fields, state
commit, FEM response labels or accepted-load advancement occurs here.
"""
import numpy as np
import inspect
from scipy.sparse.linalg import LinearOperator,gmres
from nonlinear_kinematic_rows import NonlinearKinematicRowsResponse
from current_selected_area import SelectedAreaSupportEvent


class ContactDomainError(ValueError):
    def __init__(self,message,raw=None):
        super().__init__(message);self.raw=raw


class InnerContactSolveError(RuntimeError):pass


def contact_law(kinematics,prior_elastic_slip,normal_history,*,mu,kn,kt_floor,slto):
    """Original AL pressure and Coulomb law plus local generalized derivative.

    Jacobian columns per node are (gap, slip1, slip2, current area). At a
    switching equality use the inactive normal / floor / sticking derivative;
    directional FD checks at kinks must use the matching one-sided branch.
    """
    h=np.asarray(kinematics,float);old=np.asarray(normal_history,float);prior=np.asarray(prior_elastic_slip,float)
    if h.ndim!=1 or len(h)%4:raise ValueError('Four complete kinematic blocks required')
    n=len(h)//4
    if old.shape!=(n,) or prior.shape!=(n,2) or np.any(old<0):raise ValueError('Explicit original accepted histories required')
    values=[np.broadcast_to(np.asarray(x,float),(n,)) for x in (mu,kn,kt_floor,slto)]
    if not all(np.isfinite(x).all() and np.all(x>0) for x in values):raise ValueError('Positive original contact controls required')
    if not all(np.isfinite(x).all() for x in (h,old,prior)):raise ValueError('Finite kinematics/history required')
    mu,kn,floor,slto=values;g=h[:n];e=prior+h[n:3*n].reshape(n,2);mass=h[3*n:]
    if np.any(mass<=0):raise ContactDomainError('support_change_requires_current_research',{'kinematics':h.copy()})
    active=old-kn*g>0;p=np.maximum(old-kn*g,0.);dp=-kn*active
    pressure_control=mu*p/slto;kt=np.maximum(floor,pressure_control);dk=np.where(pressure_control>floor,mu/slto,0.)
    trial=-kt[:,None]*e;norm=np.sqrt(np.sum(trial*trial,axis=1)+1e-60);limit=mu*p
    sliding=norm>limit;factor=np.minimum(1.,limit/norm);tau=trial*factor[:,None]
    # Differentiation through kt(p), the disk radius and both slip components.
    direction=trial/norm[:,None]
    tangent=np.eye(2)[None,:,:]/norm[:,None,None]-trial[:,:,None]*trial[:,None,:]/norm[:,None,None]**3
    dt_dp=np.where(sliding[:,None],mu[:,None]*direction+limit[:,None]*np.einsum('nij,nj->ni',tangent,-dk[:,None]*e),-dk[:,None]*e)
    dt_de=np.where(sliding[:,None,None],-kt[:,None,None]*limit[:,None,None]*tangent,-kt[:,None,None]*np.eye(2)[None,:,:])
    q=np.column_stack([p,tau]);dq=np.zeros((n,3,4));dq[:,0,0]=dp;dq[:,1:,0]=dt_dp*dp[:,None];dq[:,1:,1:3]=dt_de
    derivative=mass[:,None,None]*dq;derivative[:,:,3]=q
    return dict(coefficient_MPa=q,multipliers_N=mass[:,None]*q,force_kinematic_jacobian=derivative,
                active=active,sliding=sliding,kt=kt)


def _local_h(h,n):return np.column_stack([h[:n],h[n:3*n].reshape(n,2),h[3*n:]])
def _global_h(h):return np.r_[h[:,0],h[:,1:3].ravel(),h[:,3]]


class CoupledContactSystem:
    def __init__(self,response,*,prior_elastic_slip,normal_history,controls,force_scale,residual_scale,
                 gauge_gain,reaction_scale,displacement_radius_mm,reaction_map):
        self.response=response;self.n=len(response.lam0)//3;self.gc=response.gauge_count;self.size=3*self.n+self.gc
        self.prior=np.array(prior_elastic_slip,copy=True);self.old=np.array(normal_history,copy=True);self.controls=controls
        self.force_scale=np.asarray(force_scale,float).copy();self.weights=np.asarray(residual_scale,float).copy()
        if any(x.shape!=(self.n,3) or np.any(x<=0) or not np.isfinite(x).all() for x in (self.force_scale,self.weights)):
            raise ValueError('Complete positive unchanged force and row scales required')
        self.gauge_gain=float(gauge_gain);self.reaction_scale=float(reaction_scale);self.radius=float(displacement_radius_mm);self.reaction_map=reaction_map
        if min(self.gauge_gain,self.reaction_scale,self.radius)<=0:raise ValueError('Positive coordinate/radius scales required')
        if self.gc and reaction_map is None:raise ValueError('Verified actual retained reaction map required')
        self.gauge_displacements=None

    def encode(self,forces,gauge):
        if np.shape(forces)!=(self.n,3) or np.shape(gauge)!=(self.gc,):raise ValueError('Complete force/gauge values required')
        return np.r_[(np.asarray(forces)/self.force_scale).ravel(),np.asarray(gauge)/self.gauge_gain]

    def decode(self,z):
        z=np.asarray(z,float)
        if z.shape!=(self.size,) or not np.isfinite(z).all():raise ValueError('Complete finite auxiliary force/gauge iterate required')
        return z[:3*self.n].reshape(self.n,3)*self.force_scale,z[3*self.n:]*self.gauge_gain

    def evaluate(self,z):
        force,gauge=self.decode(z)
        # The body response is available before selected geometry is searched.
        # Reject out-of-model displacements first, so a large Newton trial is
        # not mistaken for an accepted physical support event or a fatal bug.
        preview=None
        if isinstance(self.response,NonlinearKinematicRowsResponse):
            preview=self.response.base.forward(force.ravel(),gauge)
            du=preview['displacement']-getattr(self.response,'trust_reference_u0',self.response.u0)
            if np.max(abs(du),initial=0)>self.radius:
                raise ContactDomainError('outer_displacement_trust_region',dict(preview,auxiliary_forces_N=force))
        try:raw=self.response.forward(force.ravel(),gauge)
        except SelectedAreaSupportEvent as error:
            # Only this explicit geometry-domain exception is a backtrackable
            # trial. Gradient/search implementation failures stay fatal.
            raise ContactDomainError('selected_support_event_trial_requires_research: '+str(error),
                                     None if preview is None else dict(preview,auxiliary_forces_N=force)) from error
        if not all(np.isfinite(raw[k]).all() for k in ('displacement','kinematics','reactions')):raise ContactDomainError('nonfinite_response',raw)
        du=raw['displacement']-getattr(self.response,'trust_reference_u0',self.response.u0)
        if np.max(abs(du),initial=0)>self.radius:raise ContactDomainError('outer_displacement_trust_region',dict(raw,auxiliary_forces_N=force))
        law=contact_law(raw['kinematics'],self.prior,self.old,**self.controls)
        retained=self.reaction_map.evaluate(force.ravel(),gauge) if self.gc else np.empty(0)
        rf=(force-law['multipliers_N'])/self.force_scale*self.weights
        residual=np.r_[rf.ravel(),retained/self.reaction_scale]
        return dict(residual=residual,merit=float(residual@residual),law=law,raw=dict(raw,auxiliary_forces_N=force,gauge_increment=gauge),
                    retained_reactions_N=retained,physical_accepted=False)

    def linearize(self,z,value=None):return ContactJacobian(self,z,self.evaluate(z) if value is None else value)

    def gauge_response(self):
        if self.gauge_displacements is None:
            self.gauge_displacements=np.empty((len(self.response.u0),self.gc))
            for j in range(self.gc):
                da=np.zeros(self.gc);da[j]=self.gauge_gain
                self.gauge_displacements[:,j]=self.response.linear_direction(np.zeros(3*self.n),da)[0]
        return self.gauge_displacements


class ContactJacobian(LinearOperator):
    def __init__(self,system,z,value):
        self.system=system;self.value=value;self.n=system.n
        response=system.response
        self.kinematic_H=response.kinematic_jacobian(value['raw']['displacement']) if hasattr(response,'kinematic_jacobian') else response.H
        self.local=-value['law']['force_kinematic_jacobian']*system.weights[:,:,None]/system.force_scale[:,:,None]
        self.matvec_calls=0
        super().__init__(dtype=np.dtype(float),shape=(system.size,system.size))

    def _matvec(self,d):
        s=self.system;d=np.asarray(d,float).reshape(-1)
        dl=d[:3*self.n].reshape(self.n,3)*s.force_scale;da=d[3*self.n:]*s.gauge_gain
        du,_=s.response.linear_direction(dl.ravel(),da);dh=_local_h(self.kinematic_H@du,self.n)
        rf=s.weights*d[:3*self.n].reshape(self.n,3)+np.einsum('nij,nj->ni',self.local,dh)
        rr=(s.reaction_map.force_matrix@dl.ravel()+s.reaction_map.gauge_matrix@da)/s.reaction_scale if s.gc else np.empty(0)
        self.matvec_calls+=1
        return np.r_[rf.ravel(),rr]

    def _rmatvec(self,w):
        s=self.system;w=np.asarray(w,float).reshape(-1);wf=w[:3*self.n].reshape(self.n,3);wr=w[3*self.n:]/s.reaction_scale
        gh=_global_h(np.einsum('nij,ni->nj',self.local,wf));gu=self.kinematic_H.T@gh
        gl,ga=s.response.pullback(np.zeros_like(s.response.h0),np.zeros_like(s.response.r0),gu)
        if s.gc:gl=gl+s.reaction_map.force_matrix.T@wr;ga=ga+s.reaction_map.gauge_matrix.T@wr
        return np.r_[(s.weights*wf+gl.reshape(self.n,3)*s.force_scale).ravel(),ga*s.gauge_gain]

    def preconditioner(self):
        """Contact diagonal + exact small retained-gauge saddle Schur block.

        Only changes the numerical linear solver, not the residual equations.
        No singular value truncation, diagonal shift or tiny-support deletion.
        """
        s=self.system;D=s.weights.ravel()
        if not s.gc:return LinearOperator(self.shape,matvec=lambda b:np.asarray(b)/D,dtype=float)
        dh=self.kinematic_H@s.gauge_response();U=np.empty((3*self.n,s.gc))
        for j in range(s.gc):U[:,j]=np.einsum('nij,nj->ni',self.local,_local_h(dh[:,j],self.n)).ravel()
        V=s.reaction_map.force_matrix*s.force_scale.ravel()[None,:]/s.reaction_scale
        W=s.reaction_map.gauge_matrix*s.gauge_gain/s.reaction_scale
        DU=U/D[:,None];S=W-V@DU
        # Equilibrate small Schur solve algebraically; never change its rank.
        row=np.max(abs(S),axis=1)
        if np.any(row==0) or not np.isfinite(S).all():raise ValueError('Unobservable corrector gauge Schur system')
        col=np.max(abs(S/row[:,None]),axis=0)
        if np.any(col==0):raise ValueError('Unobservable corrector gauge column')
        scaled=S/row[:,None]/col[None,:]
        if np.linalg.matrix_rank(scaled)!=s.gc:raise ValueError('Singular corrector gauge Schur system')
        def solve(b):
            t=np.asarray(b)[:3*self.n]/D
            dg=np.linalg.solve(scaled,(np.asarray(b)[3*self.n:]-V@t)/row)/col
            return np.r_[t-DU@dg,dg]
        return LinearOperator(self.shape,matvec=solve,dtype=float)


def checked_gmres(A,b,*,M=None,budgets=(64,128,256),tolerance=1e-3,report=None,implementation=None):
    implementation=gmres if implementation is None else implementation
    if tuple(budgets)!=(64,128,256) or tolerance!=1e-3:raise ValueError('Original strict inner residual budget/tolerance required')
    b=np.asarray(b,float);bnorm=float(np.linalg.norm(b))
    if bnorm==0:return np.zeros_like(b)
    for budget in budgets:
        progress=[]
        # With an explicit callback, legacy maxiter counts inner iterations.
        tolerance_option={'rtol':tolerance} if 'rtol' in inspect.signature(gmres).parameters else {'tol':tolerance}
        direction,info=implementation(A,b,M=M,**tolerance_option,atol=0.,restart=min(64,budget),maxiter=budget,
                                     callback=lambda value:progress.append(float(value)),callback_type='legacy')
        relative=float(np.linalg.norm(A@direction-b)/bnorm) if np.isfinite(direction).all() else float('inf')
        passed=info==0 and relative<=tolerance
        if report:report(dict(budget=budget,info=int(info),relative_residual=relative,passed=passed,
                              inner_iterations=len(progress),direction=direction.copy(),rhs=b.copy(),progress=np.asarray(progress)))
        if passed:return direction
    raise InnerContactSolveError('No GMRES direction passed the original true residual gate')


def semismooth_solve(system,z0,*,max_updates=20,root_tolerance=1e-10,on_update=None,on_trial=None,on_inner=None):
    if isinstance(max_updates,bool) or not isinstance(max_updates,int) or max_updates<1:raise ValueError('Positive Newton safety ceiling required')
    z=np.asarray(z0,float).copy();value=system.evaluate(z);updates=0;reason='newton_safety_ceiling'
    if on_update:on_update(0,z,value)
    converged=lambda v:bool(np.max(abs(v['residual']),initial=0)<=root_tolerance and np.max(abs(v['raw']['reactions'][system.response.physical_constraints:]),initial=0)<1e-8)
    for _ in range(max_updates):
        if converged(value):reason='local_contact_closure_converged';break
        J=system.linearize(z,value);M=J.preconditioner();direction=checked_gmres(J,-value['residual'],M=M,report=on_inner)
        slope=2*float(value['residual']@(J@direction))
        if not np.isfinite(slope) or slope>=0:reason='non_descent_semismooth_direction';break
        improved=False
        for backtrack in range(35):
            step=2.**(-backtrack);trial=z+step*direction
            try:
                proposal=system.evaluate(trial)
                if on_trial:on_trial(trial,proposal,None)
            except ContactDomainError as error:
                proposal=None
                if on_trial:on_trial(trial,None,error)
            if proposal is not None and proposal['merit']<=value['merit']+1e-4*step*slope:
                z=trial;value=proposal;updates+=1;improved=True
                if on_update:on_update(updates,z,value)
                break
        if not improved:reason='contact_line_search_requires_refresh';break
    if converged(value):reason='local_contact_closure_converged'
    return dict(parameters=z,evaluation=value,updates=updates,reason=reason,converged=converged(value),
                physical_accepted=False,accepted_steps=0,neural_updates=0)


def finalize_contact_solution(system,result):
    """Return the implicit law output only after closure, then replay its load.

    The law is part of this forward solver, not a mask applied to saved NN
    fields. Its actual returned force is always sent through the body response
    again. Any resulting closure/reaction violation prevents candidate output.
    """
    if result.get('converged') is not True:raise ValueError('No physical corrector candidate before local closure')
    auxiliary=system.evaluate(result['parameters'])
    force=auxiliary['law']['multipliers_N'].copy();gauge=auxiliary['raw']['gauge_increment'].copy()
    actual=system.evaluate(system.encode(force,gauge))
    closure=float(np.max(abs(actual['residual']),initial=0))
    reaction=float(np.max(abs(actual['raw']['reactions'][system.response.physical_constraints:]),initial=0))
    if closure>=1e-8 or reaction>=1e-8:raise ValueError('Returned force failed body/law closure or original reaction gate')
    return dict(multipliers_N=force,gauge_increment=gauge,displacement=actual['raw']['displacement'],
        kinematics=actual['raw']['kinematics'],reactions=actual['raw']['reactions'],closure_linf=closure,
        retained_reaction_linf_N=reaction,network_predicts_corrected_forces=False,physical_accepted=False,
        law_at_returned_body_N=actual['law']['multipliers_N'],auxiliary_forces_N=auxiliary['raw']['auxiliary_forces_N'])
