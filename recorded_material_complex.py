"""Checked complex replay for current-overlap material increments, AD fallback.

All clipping and inverse shape records are those of the same local AD operator.
Old geometry remains fixed; current material weights are NOT frozen.
"""
import numpy as np
from surface_projection_geometry import SIGNS
from projected_contact_complex import unit,cross2,inverse
from checked_projected_derivative import rigid_derivative_residual


def values(op,xs,xt,*,return_frames=False):
    Bn=len(xs);T=xs[:,op.faces];norm=np.zeros_like(xs)
    for k,(u,v) in enumerate(SIGNS):
        du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);dv=.25*SIGNS[:,1]*(1+u*SIGNS[:,0])
        n=unit(np.cross(np.einsum('k,bfkj->bfj',du,T),np.einsum('k,bfkj->bfj',dv,T)))
        for i,node in enumerate(op.faces[:,k]):norm[:,node]+=n[:,i]
    norm=unit(norm);rays=unit(norm[:,op.faces].sum(2))
    numerator=np.zeros((Bn,op.ns,3),dtype=xs.dtype);oldnum=np.zeros_like(numerator);area=np.zeros((Bn,op.ns),dtype=xs.dtype)
    r=op.r.numpy()[None];v=op.v.numpy()[None];w0=op.w.numpy()[None];oldS=op.old_source.numpy();oldT=op.old_target.numpy()
    for (si,ti),(axis,program,triangles) in zip(op.pairs,op.records):
        if not triangles:continue
        face=op.faces[si];target=op.targets[ti];S=xs[:,face];T=xt[:,target];q=rays[:,si]
        So=oldS[face];To=oldT[target];old_origin=So.mean(0)
        e1=unit(np.cross(np.eye(3)[axis],q));e2=np.cross(q,e1);basis=np.stack([e1,e2],2);origin=S.mean(1)[:,None]
        s=(S-origin)@basis;t=(T-origin)@basis;memo={}
        def point(expr):
            if expr in memo:return memo[expr]
            if expr[0]=='S':value=s[:,expr[1]]
            else:
                start=point(expr[1]);end=point(expr[2]);a=t[:,expr[3]];edge=t[:,expr[4]]-a
                ds=cross2(edge,start-a);de=cross2(edge,end-a);value=start+(end-start)*(ds/(ds-de))[:,None]
            memo[expr]=value;return value
        polygon=[point(e) for e in program];num=np.zeros((Bn,4,3),dtype=xs.dtype);old=np.zeros_like(num);mass=np.zeros((Bn,4),dtype=xs.dtype)
        for ia,ib,ic in triangles:
            a,b,c=polygon[ia],polygon[ib],polygon[ic];det=cross2(b-a,c-a)
            z=a[:,None]+r*(b-a)[:,None]+(1-r)*v*(c-a)[:,None];w=w0*(1-r[:,:,0])*det[:,None]
            Ns=inverse(s,z);Nt=inverse(t,z);rel=Nt@(T-To)-Ns@(S-So)
            oldrel=Nt@(To-old_origin)-Ns@(So-old_origin);weights=w[:,:,None]*Ns
            num+=np.einsum('bqi,bqj->bij',weights,rel);old+=np.einsum('bqi,bqj->bij',weights,oldrel);mass+=weights.sum(1)
        for k,node in enumerate(face):numerator[:,node]+=num[:,k];oldnum[:,node]+=old[:,k];area[:,node]+=mass[:,k]
    m=area[:,op.nodes];relative=numerator[:,op.nodes]/m[:,:,None];oldrelative=oldnum[:,op.nodes]/m[:,:,None]
    basis=[]
    for node,(f,k) in zip(op.nodes,op.anchors):
        _,v=SIGNS[k];du=.25*SIGNS[:,0]*(1+v*SIGNS[:,1]);d=np.einsum('k,bkj->bj',du,xs[:,op.faces[f]]);n=norm[:,node]
        t1=unit(d-n*np.sum(d*n,axis=1,keepdims=True));basis.append(np.stack([t1,np.cross(n,t1)],1))
    Q=np.stack(basis,1);slip=np.einsum('bnkj,bnj->bnk',Q,relative)+np.einsum('bnkj,bnj->bnk',Q-op.old_basis.numpy()[None],oldrelative)
    if return_frames:return slip,m,dict(old=op.old_basis.numpy().copy(),current=Q)
    return slip,m


def complex_material_linearize(op,xs,xt,step=1e-30,chunk=32):
    if not op.topology_matches(xs,xt):raise ValueError('Material projection topology changed; re-record')
    if step<=0 or chunk<1:raise ValueError('Invalid complex differentiation configuration')
    xs=np.asarray(xs,float);xt=np.asarray(xt,float);z=np.r_[xs.ravel(),xt.ravel()];s,m=values(op,xs[None],xt[None])
    J=np.empty((2*len(op.nodes),len(z)));M=np.empty((len(op.nodes),len(z)))
    for first in range(0,len(z),chunk):
        cols=np.arange(first,min(first+chunk,len(z)));c=np.broadcast_to(z,(len(cols),len(z))).astype(complex);c[np.arange(len(cols)),cols]+=1j*step
        a=c[:,:xs.size].reshape(-1,*xs.shape);b=c[:,xs.size:].reshape(-1,*xt.shape);sc,mc=values(op,a,b)
        J[:,cols]=sc.imag.reshape(len(cols),-1).T/step;M[:,cols]=mc.imag.T/step
    return s[0],m[0],J,M


def checked_material_linearize(op,xs,xt,*,chunk=32,rigid_tolerance=1e-11):
    if rigid_tolerance<=0 or not np.isfinite(rigid_tolerance):raise ValueError('Invalid rigid check threshold')
    result=complex_material_linearize(op,xs,xt,chunk=chunk)
    residual=rigid_derivative_residual(xs,xt,result[2],result[3]);backend='complex'
    if residual>rigid_tolerance:result=op.linearize(xs,xt);backend='AD'
    final=rigid_derivative_residual(xs,xt,result[2],result[3])
    if not all(np.isfinite(v).all() for v in result) or final>rigid_tolerance:raise ValueError('Current material derivative failed rigid invariance after '+backend)
    return result,dict(backend=backend,accelerated_rigid_residual=residual,final_rigid_residual=final)
