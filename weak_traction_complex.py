"""Independent NumPy current weak traction replay and checked derivatives.

No conjugation, real-valued geometry decisions or derivative projection are
permitted inside a recorded complex branch. Thin support can require full AD.
"""
import numpy as np
from surface_projection_geometry import SIGNS
from projected_contact_complex import unit,cross2,inverse


def values(op,xs,xt,multipliers):
    batch=len(xs);Sall=xs[:,op.faces];normal=np.zeros_like(xs)
    for k,(u,v) in enumerate(SIGNS):
        du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);dv=.25*SIGNS[:,1]*(1+u*SIGNS[:,0])
        n=unit(np.cross(np.einsum('i,bfij->bfj',du,Sall),np.einsum('i,bfij->bfj',dv,Sall)))
        for face,node in enumerate(op.faces[:,k]):normal[:,node]+=n[:,face]
    normal=unit(normal);rays=unit(normal[:,op.faces].sum(2))
    As=np.zeros((batch,op.ns,op.ns),dtype=xs.dtype);At=np.zeros((batch,op.ns,op.nt),dtype=xs.dtype)
    r=op.r.numpy()[None];v=op.v.numpy()[None];w0=op.w.numpy()[None]
    for (si,ti),(axis,program,triangles) in zip(op.pairs,op.records):
        if not triangles:continue
        face=op.faces[si];target=op.targets[ti];S=xs[:,face];T=xt[:,target];q=rays[:,si]
        e1=unit(np.cross(np.eye(3)[axis],q));e2=np.cross(q,e1);B=np.stack([e1,e2],axis=2)
        origin=S.mean(1)[:,None];s=(S-origin)@B;t=(T-origin)@B;memo={}
        def point(expr):
            if expr in memo:return memo[expr]
            if expr[0]=='S':val=s[:,expr[1]]
            else:
                start=point(expr[1]);end=point(expr[2]);a=t[:,expr[3]];edge=t[:,expr[4]]-a
                ds=cross2(edge,start-a);de=cross2(edge,end-a);val=start+(end-start)*(ds/(ds-de))[:,None]
            memo[expr]=val;return val
        polygon=[point(e) for e in program];Wss=np.zeros((batch,4,4),dtype=xs.dtype);Wst=np.zeros_like(Wss)
        for ia,ib,ic in triangles:
            a,b,c=polygon[ia],polygon[ib],polygon[ic];det=cross2(b-a,c-a)
            z=a[:,None]+r*(b-a)[:,None]+(1-r)*v*(c-a)[:,None];w=w0*(1-r[:,:,0])*det[:,None]
            Ns=inverse(s,z);Nt=inverse(t,z)
            Wss+=np.swapaxes(Ns,1,2)@(w[:,:,None]*Ns);Wst+=np.swapaxes(Ns,1,2)@(w[:,:,None]*Nt)
        for i,node in enumerate(face):
            As[:,node,face]+=Wss[:,i];At[:,node,target]+=Wst[:,i]
    As=As[:,op.nodes];At=At[:,op.nodes];mass=As.sum(2);basis=[]
    for node,(face,k) in zip(op.nodes,op.anchors):
        _,v=SIGNS[k];du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);d=np.einsum('i,bij->bj',du,xs[:,op.faces[face]])
        n=normal[:,node];t1=unit(d-n*np.sum(d*n,axis=1,keepdims=True));basis.append(np.stack([n,t1,np.cross(n,t1)],axis=1))
    Q=np.stack(basis,axis=1);h=np.einsum('bqk,bqkj->bqj',multipliers/mass[:,:,None],Q)
    fs=-np.swapaxes(As,1,2)@h;ft=np.swapaxes(At,1,2)@h
    return np.concatenate([fs,ft],axis=1),mass


def force_matrix_numpy(op,xs,xt):
    if not op.topology_matches(xs,xt):raise ValueError('Weak physical force topology changed; re-record')
    count=3*len(op.nodes)
    a=np.broadcast_to(np.asarray(xs,float),(count,*np.shape(xs)))
    b=np.broadcast_to(np.asarray(xt,float),(count,*np.shape(xt)))
    lam=np.eye(count).reshape(count,len(op.nodes),3)
    force,mass=values(op,a,b,lam)
    return force.reshape(count,-1).T,mass[0]


def complex_force_linearize(op,xs,xt,multipliers,step=1e-30,chunk=32):
    op._validate(xs,xt,multipliers)
    if not np.isfinite(step) or step<=0 or chunk<1:raise ValueError('Invalid complex force derivative configuration')
    xs=np.asarray(xs,float);xt=np.asarray(xt,float);lam=np.asarray(multipliers,float)
    z=np.r_[xs.ravel(),xt.ravel()];force,mass=values(op,xs[None],xt[None],lam[None])
    Jx=np.empty((3*(len(xs)+len(xt)),len(z)))
    for start in range(0,len(z),chunk):
        cols=np.arange(start,min(start+chunk,len(z)));c=np.broadcast_to(z,(len(cols),len(z))).astype(complex)
        c[np.arange(len(cols)),cols]+=1j*step
        f,_=values(op,c[:,:xs.size].reshape(-1,*xs.shape),c[:,xs.size:].reshape(-1,*xt.shape),np.broadcast_to(lam,(len(cols),*lam.shape)))
        Jx[:,cols]=f.imag.reshape(len(cols),-1).T/step
    Jlam,_=force_matrix_numpy(op,xs,xt)
    return force[0],mass[0],Jx,Jlam


def rigid_covariance(xs,xt,result):
    force,_,Jx,_=result;z=np.r_[xs,xt];errors=[]
    for e in np.eye(3):
        errors.append(np.max(abs(Jx@np.tile(e,len(z)))))
        errors.append(np.max(abs(Jx@np.cross(e,z).ravel()-np.cross(e,force).ravel())))
    return float(max(errors))


def checked_force_linearize(op,xs,xt,multipliers,*,force_AD=False,tolerance=1e-8,chunk=32):
    if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Invalid physical covariance threshold')
    if force_AD:
        result=op.linearize(xs,xt,multipliers);backend='AD';first=None
    else:
        result=complex_force_linearize(op,xs,xt,multipliers,chunk=chunk);backend='complex'
        first=rigid_covariance(xs,xt,result)
        if not all(np.isfinite(v).all() for v in result) or first>tolerance:
            result=op.linearize(xs,xt,multipliers);backend='AD'
    final=rigid_covariance(xs,xt,result)
    if not all(np.isfinite(v).all() for v in result) or final>tolerance:
        raise ValueError('Physical force derivative rigid covariance failed after '+backend)
    return result,dict(backend=backend,accelerated_rigid_covariance=first,final_rigid_covariance=final)
