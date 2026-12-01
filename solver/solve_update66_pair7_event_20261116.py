"""Reduced M10 Newton model with the original, branchwise pair-7 return."""
import numpy as np
from scipy.optimize import brentq, minimize

from actual_pressure_contact_derivative import actual_pressure_direction
from update66_mixed_contact import pressure_traction


def friction(pressure, elastic, dp, de, controls):
    mu,floor,slto=controls
    stiffness=np.maximum(floor,mu*pressure/slto)
    phi=stiffness*np.linalg.norm(elastic,axis=1)-mu*pressure
    count=dp.shape[1]
    n=len(pressure)
    q,law=pressure_traction(pressure,-pressure,elastic,np.zeros_like(elastic),np.zeros(n),
                            dict(mu=mu,kn=1.,kt_floor=floor,slto=slto))
    tangent,_=actual_pressure_direction(np.tile(q,(count,1)),
        np.r_[np.tile(-pressure,count),np.tile(elastic.ravel(),count),np.ones(count*n)],
        np.zeros((count*n,2)),dict(mu=mu,kt_floor=floor,slto=slto),
        np.c_[dp.T.ravel(),np.zeros((count*n,2))],
        np.r_[np.zeros(count*n),de.transpose(2,0,1).ravel(),np.zeros(count*n)])
    return q[:,1:],tangent.reshape(count,n,2).transpose(1,2,0),phi>0.,law


def first_transition(pressure, dp, elastic, de, controls):
    mu,floor,slto=controls

    def margin(alpha):
        p=pressure+alpha*dp
        return np.maximum(floor,mu*p/slto)*np.linalg.norm(elastic+alpha*de,axis=1)-mu*p

    left=0.
    value=margin(left)
    for right in np.linspace(0.,1.,65)[1:]:
        new=margin(right)
        altered=np.flatnonzero((value>0.)!=(new>0.))
        if len(altered):
            events=[(brentq(lambda t,i=i:margin(t)[i],left,right,xtol=5e-14),int(i)) for i in altered]
            first=min(t for t,_ in events)
            return first,[i for t,i in events if t-first<=1e-8]
        left,value=right,new
    return None,[]


class Metric:
    """Squared norm of r + J x + M z without expanding the full DOF array per iteration."""
    def __init__(self,r,J,M):
        self.s=float(r@r)
        self.g=J.T@r
        self.H=J.T@J
        self.c=M.T@r
        self.E=M.T@J
        self.D=M.T@M

    def evaluate(self,x,z,dz):
        t=self.c+self.E@x
        v=self.D@z
        value=self.s+2*x@self.g+x@self.H@x+2*t@z+z@v
        grad=2*(self.g+self.H@x+self.E.T@z+dz.T@(t+v))
        return float(value),grad


class Model:
    def __init__(self,a,field,M,xyz,radius,extra_margin=0.):
        r,J,B,F,force,w,W=(a[k] for k in ('residual','J','B','F','force','w','W'))
        bodies=[slice(i,j) for i,j in zip(a['starts'],a['stops'])]
        self.bodies=bodies
        w=w.ravel()
        self.fields=field
        self.M=M[:,np.flatnonzero(np.tile([False,True,True],len(field['q'])))].tocsr()
        self.scale=np.maximum.reduce([np.linalg.norm(J[s],axis=0)/np.linalg.norm(r[s]) for s in bodies])
        self.scale=np.maximum(self.scale,np.linalg.norm(W,axis=0)/np.linalg.norm(w))
        self.radius=radius
        self.angle_scale=float(a['theta_ref']/self.scale[0])
        self.box=B[:,1:]/self.scale[1:]/.0002
        self.controls=tuple(float(field[k]) for k in ('mu','kt_floor','slto'))
        self.dp=field['dp']/self.scale
        self.de=field['ds'].transpose(0,2,1)/self.scale
        self.dt=field['dt'].transpose(0,2,1)/self.scale
        self.p=field['q'][:,0]
        self.e=field['old']+field['slip']
        self.q0=field['q'][:,1:]
        arms=xyz-xyz.mean(0)
        blocks=np.vstack([np.tile(np.eye(3),(1,len(xyz))),
                        np.cross(np.eye(3)[:,None],arms).reshape(3,-1)])
        self.contact_wrench=blocks@self.M[bodies[0]]
        self.wrench_scale=a['wrench_scale']
        self.wrench=w
        self.W=W/self.scale
        Wc=np.zeros((12,self.M.shape[1]))
        Wc[:6]=-self.contact_wrench/self.wrench_scale[0,:,None]
        self.Wc=Wc
        self.metrics={}
        for i,s in enumerate(bodies):
            d=np.linalg.norm(r[s])
            self.metrics[f'body{i+1}']=Metric(r[s]/d,J[s]/(self.scale*d),-self.M[s]/d)
        for name in ('pair5_body1','pair5_body2','pair9_body2'):
            s=a[name]
            d=np.linalg.norm(r[s])
            self.metrics[name]=Metric(r[s]/d,J[s]/(self.scale*d),-self.M[s]/d)
        for b in range(2):
            for label,lo,hi in (('force',0,3),('moment',3,6),('axial',2,3)):
                s=slice(6*b+lo,6*b+hi)
                d=np.linalg.norm(w[s])
                from scipy.sparse import csr_matrix
                self.metrics[f'wrench{b+1}_{label}']=Metric(w[s]/d,self.W[s]/d,csr_matrix(Wc[s]/d))
        self.limit={name:1. for name in self.metrics}
        for name in self.limit:
            if name.startswith('wrench'):
                self.limit[name]=(1.-.00015)**2
        # Internal proposal margin. Actual moment still uses the original strict descent rule.
        self.limit['wrench1_moment']=(.85-extra_margin)**2
        self.limit['wrench2_axial']=(1.-max(.00015,2e-5/abs(w[8]*self.wrench_scale[1,2])))**2
        s=bodies[1]
        d=np.linalg.norm(r[s])
        self.f=force[s]/d
        self.F=F[s]/(self.scale*d)
        self.objective_weights=(np.linalg.norm(r[slice(b.start,b.stop)])/n for b,n in zip(bodies,a['objective_scales']))
        self.merit_weights=np.square(list(self.objective_weights))
        self.merit_weights/=self.merit_weights.sum()
        self.last=None

    def return_correction(self,x):
        p=self.p+self.dp@x
        e=self.e+np.einsum('ijk,k->ij',self.de,x)
        # Trial kinematics are small and pair 7 stays closed in the verified chart.
        p_positive=np.maximum(p,0.)
        q,dq,slide,_=friction(p_positive,e,np.where(p[:,None]>0,self.dp,0.),self.de,self.controls)
        z=q-self.q0-np.einsum('ijk,k->ij',self.dt,x)
        return z.ravel(),(dq-self.dt).reshape(-1,len(x)),slide

    def evaluate(self,x):
        if self.last is not None and np.array_equal(self.last[0],x):
            return self.last[1]
        z,dz,slide=self.return_correction(x)
        rows={name:value.evaluate(x,z,dz) for name,value in self.metrics.items()}
        value,grad=rows['body2']
        f=self.f+self.F@x
        body=[rows[f'body{i}'] for i in range(1,5)]
        merit=(sum(s*v for s,(v,_) in zip(self.merit_weights,body)),
               sum(s*g for s,(_,g) in zip(self.merit_weights,body)))
        result=dict(rows=rows,objective=(float(value-1e-4*(f@f)),grad-2e-4*(self.F.T@f)),
                    merit=merit,correction=z,sliding=slide)
        self.last=(x.copy(),result)
        return result

    def solve(self,seed):
        names=list(self.metrics)
        def constraints(x):
            c=self.evaluate(x)
            return -np.r_[[c['rows'][n][0]-self.limit[n] for n in names],c['merit'][0]-1.]

        def jacobian(x):
            c=self.evaluate(x)
            return -np.vstack([c['rows'][n][1] for n in names]+[c['merit'][1]])

        q=seed*self.scale
        added=[]
        bound=self.radius/self.angle_scale
        constraints_list=[dict(type='ineq',fun=constraints,jac=jacobian)]
        for _ in range(12):
            trial=minimize(lambda x:self.evaluate(x)['objective'][0],q,
                           jac=lambda x:self.evaluate(x)['objective'][1],method='SLSQP',
                           bounds=[(-bound,bound)]+[(None,None)]*13,constraints=constraints_list,
                           options=dict(ftol=1e-12,maxiter=120))
            q=trial.x
            value=self.box@q[1:]
            bad=np.flatnonzero(abs(value)>1.+1e-8)
            if not len(bad):
                break
            rows=[int(i) for i in bad[np.argsort(abs(value[bad]))[-12:]] if int(i) not in added]
            if not rows:
                break
            U=np.c_[np.zeros(len(rows)),self.box[rows]]
            constraints_list.append(dict(type='ineq',fun=lambda z,U=U:np.r_[1.-U@z,1.+U@z],
                                         jac=lambda z,U=U:np.vstack((-U,U))))
            added.extend(rows)
        local=self.evaluate(q)
        max_violation=float(max(0.,-constraints(q).min(),abs(value).max()-1.))
        verified=max_violation<1e-8 and local['merit'][0]<1. and np.min(self.p+self.dp@q)>0.
        return q/self.scale,dict(solver_succeeded=bool(trial.success),message=str(trial.message),
            feasible=bool(verified),max_violation=max_violation,weighted_node_merit_ratio=local['merit'][0],
            body2_threshold=float(local['objective'][0]),row_norms={n:float(v[0]) for n,v in local['rows'].items()},
            predicted_number_sliding=int(local['sliding'].sum()),box_rows=len(added))
