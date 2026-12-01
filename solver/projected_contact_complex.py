"""Batched complex-step differentiation of an already recorded smooth branch.

All norms use sqrt(v dot v), not conjugate norms. No real subtraction is used.
Cross-checked against independent full AD; does not differentiate branch changes.
"""
import numpy as np
from surface_projection_geometry import SIGNS

def unit(x):return x/np.sqrt(np.sum(x*x,axis=-1,keepdims=True))
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def shape(uv):
    u=uv[...,0,None];v=uv[...,1,None]
    return (.25*(1+u*SIGNS[:,0])*(1+v*SIGNS[:,1]),
            .25*SIGNS[:,0]*(1+v*SIGNS[:,1]),.25*SIGNS[:,1]*(1+u*SIGNS[:,0]))

def inverse(vertices,points):
    uv=np.zeros_like(points)
    for _ in range(8):
        N,du,dv=shape(uv);r=N@vertices-points;a=du@vertices;b=dv@vertices;det=cross2(a,b)
        uv-=np.stack([cross2(r,b)/det,cross2(a,r)/det],axis=-1)
    return shape(uv)[0]

def values(op,xs,xt):
    Bn=len(xs);T=xs[:,op.faces];norm=np.zeros_like(xs)
    for k,(u,v) in enumerate(SIGNS):
        du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);dv=.25*SIGNS[:,1]*(1+u*SIGNS[:,0])
        n=unit(np.cross(np.einsum('k,bfkj->bfj',du,T),np.einsum('k,bfkj->bfj',dv,T)))
        for i,node in enumerate(op.faces[:,k]):norm[:,node]+=n[:,i]
    norm=unit(norm);rays=unit(norm[:,op.faces].sum(2));numerator=np.zeros((Bn,op.ns),dtype=xs.dtype);area=np.zeros_like(numerator)
    r=op.r.numpy()[None];v=op.v.numpy()[None];w0=op.w.numpy()[None]
    for (si,ti),(axis,program,triangles) in zip(op.pairs,op.records):
        if not triangles:continue
        face=op.faces[si];S=xs[:,face];T=xt[:,op.targets[ti]];q=rays[:,si]
        e1=unit(np.cross(np.eye(3)[axis],q));e2=np.cross(q,e1);basis=np.stack([e1,e2],axis=2);origin=S.mean(1)[:,None]
        s=(S-origin)@basis;t=(T-origin)@basis;memo={}
        def point(expr):
            if expr in memo:return memo[expr]
            if expr[0]=='S':value=s[:,expr[1]]
            else:
                start=point(expr[1]);end=point(expr[2]);a=t[:,expr[3]];edge=t[:,expr[4]]-a
                ds=cross2(edge,start-a);de=cross2(edge,end-a);value=start+(end-start)*(ds/(ds-de))[:,None]
            memo[expr]=value;return value
        polygon=[point(e) for e in program];n=norm[:,face];num=np.zeros((Bn,4),dtype=xs.dtype);mass=np.zeros_like(num)
        for ia,ib,ic in triangles:
            a,b,c=polygon[ia],polygon[ib],polygon[ic];det=cross2(b-a,c-a)
            z=a[:,None]+r*(b-a)[:,None]+(1-r)*v*(c-a)[:,None];w=w0*(1-r[:,:,0])*det[:,None]
            Ns=inverse(s,z);Nt=inverse(t,z);rel=Nt@T-Ns@S;g=rel@n.transpose(0,2,1)
            num+=np.sum(w[:,:,None]*Ns*g,axis=1);mass+=np.sum(w[:,:,None]*Ns,axis=1)
        for k,node in enumerate(face):numerator[:,node]+=num[:,k];area[:,node]+=mass[:,k]
    m=area[:,op.nodes];return numerator[:,op.nodes]/m,m

def complex_linearize(op,xs,xt,step=1e-30,chunk=32):
    if not op.topology_matches(xs,xt):raise ValueError('Projection topology changed; re-record before differentiation')
    if step<=0 or chunk<1:raise ValueError('Invalid complex step/chunk')
    xs=np.asarray(xs,float);xt=np.asarray(xt,float);z=np.r_[xs.ravel(),xt.ravel()]
    g,m=values(op,xs[None],xt[None]);J=np.empty((len(op.nodes),len(z)));M=np.empty_like(J)
    for start in range(0,len(z),chunk):
        cols=np.arange(start,min(start+chunk,len(z)));c=np.broadcast_to(z,(len(cols),len(z))).astype(complex)
        c[np.arange(len(cols)),cols]+=1j*step
        a=c[:,:xs.size].reshape(-1,*xs.shape);b=c[:,xs.size:].reshape(-1,*xt.shape);gc,mc=values(op,a,b)
        J[:,cols]=gc.imag.T/step;M[:,cols]=mc.imag.T/step
    return g[0],m[0],J,M
