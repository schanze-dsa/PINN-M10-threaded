"""Geometry-built, initial-tangent B-bar elasticity response. No solution labels.

Floating rigid modes are retained in a small Schur system with the ACTUAL weak
springs. Temporary algebraic anchor coordinates do not physically clamp a body.
Finite-rotation/midpoint constitutive equivalence is not claimed here.
"""
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.linalg import splu

SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
GAUSS=np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T

def hex_shape(xi):
    xi=np.asarray(xi,float).reshape(-1,3)
    v=1+xi[:,None,:]*SIGNS[None]
    N=np.prod(v,axis=2)/8
    d=np.stack([SIGNS[:,a][None]*np.prod(v[:,:,np.arange(3)!=a],axis=2)/8 for a in range(3)],axis=2)
    return N,d

def hex_gradients(T,xi):
    N,d=hex_shape(xi)
    J=np.einsum('nai,gaj->ngij',T,d)
    det=np.linalg.det(J)
    if np.any(det<=0):raise ValueError('Nonpositive hex Jacobian')
    grad=np.einsum('gaj,ngji->ngai',d,np.linalg.inv(J))
    return N,grad,det

def hex_stiffness(T,E,nu):
    if E<=0 or not -1<nu<.5:raise ValueError('Invalid elastic constants')
    T=np.asarray(T,float).reshape(-1,8,3)
    _,grad,det=hex_gradients(T,GAUSS)
    B=np.zeros((len(T),8,6,24))
    for i in range(8):
        x,y,z=grad[:,:,i].transpose(2,0,1)
        B[:,:,0,3*i]=x;B[:,:,1,3*i+1]=y;B[:,:,2,3*i+2]=z
        B[:,:,3,3*i]=y;B[:,:,3,3*i+1]=x
        B[:,:,4,3*i+1]=z;B[:,:,4,3*i+2]=y
        B[:,:,5,3*i]=z;B[:,:,5,3*i+2]=x
    divergence=B[:,:,:3].sum(2)
    mean=np.sum(det[:,:,None]*divergence,axis=1)/det.sum(1)[:,None]
    B[:,:,:3]+=(mean[:,None,None,:]-divergence[:,:,None,:])/3
    G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    D=np.diag([2*G]*3+[G]*3);D[:3,:3]+=lam
    DB=np.einsum('ab,ngbj->ngaj',D,B)
    K=np.einsum('ngai,ngaj,ng->nij',B,DB,det,optimize=True)
    return .5*(K+K.transpose(0,2,1))

def assemble_stiffness(X,conn,E,nu,batch=256,progress=None):
    conn=np.asarray(conn,np.int32);n=len(conn);values=np.empty((n,24,24))
    for start in range(0,n,batch):
        stop=min(start+batch,n);values[start:stop]=hex_stiffness(X[conn[start:stop]],E,nu)
        if progress is not None:progress(stop,n)
    dofs=(3*conn[:,:,None]+np.arange(3,dtype=np.int32)).reshape(n,24)
    rows=np.repeat(dofs,24,axis=1).ravel();cols=np.tile(dofs,(1,24)).ravel()
    K=sparse.coo_matrix((values.ravel(),(rows,cols)),shape=(3*len(X),3*len(X))).tocsr()
    K.sum_duplicates();K.sort_indices()
    return K

def cross_matrix(x):
    x,y,z=np.asarray(x,float)
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def rigid_modes(X):
    X=np.asarray(X,float);r=X-X.mean(0);length=max(np.sqrt(np.mean(np.sum(r*r,axis=1))),1e-12)
    R=np.zeros((len(X),3,6));R[:,:,:3]=np.eye(3)
    for i,v in enumerate(r/length):R[i,:,3:]=-cross_matrix(v)
    return R.reshape(-1,6)

def remote_constraint(X,weights,pilot):
    """Same five LOCAL rigid-mode averages as boundary_constraints.py."""
    X=np.asarray(X,float);w=np.asarray(weights,float);w=w/w.sum();center=w@X;r=X-center
    inertia=np.sum(w[:,None,None]*(np.sum(r*r,axis=1)[:,None,None]*np.eye(3)-np.einsum('ni,nj->nij',r,r)),axis=0)
    if np.linalg.eigvalsh(inertia)[0]<=1e-12*np.linalg.eigvalsh(inertia)[-1]:raise ValueError('Unobservable remote rotation')
    C=np.empty((6,len(X),3))
    for i,v in enumerate(r):
        rotation=np.linalg.solve(inertia,w[i]*cross_matrix(v))
        C[:3,i]=w[i]*np.eye(3)-cross_matrix(np.asarray(pilot)-center)@rotation
        C[3:,i]=rotation
    return C[[0,1,3,4,5]].reshape(5,-1)

class SparseFactor:
    def __init__(self,A):
        self.A=A.tocsr()
        self.factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        self.backend='scipy_superlu'
    def solve(self,b):return self.factor.solve(np.asarray(b,float))

class PardisoFactor:
    """Optional pinned Python wrapper around the host's existing MKL library."""
    def __init__(self,A):
        import os,sys
        from pathlib import Path
        vendor=Path(__file__).resolve().parent/'operator_vendor'
        if vendor.exists() and str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
        if os.name=='nt':
            dll=Path(sys.prefix)/'Library/bin/mkl_rt.2.dll'
            if dll.exists():os.environ.setdefault('PYPARDISO_MKL_RT',str(dll))
        from pypardiso import PyPardisoSolver
        self.A=A.tocsr();self.A.sum_duplicates();self.A.sort_indices()
        self.factor=PyPardisoSolver(mtype=11)
        self.factor.factorize(self.A);self.backend='MKL_PARDISO_real_unsymmetric'
    def solve(self,b):return self.factor.solve(self.A,np.asarray(b,float))
    def solve_transpose(self,b):
        # The pinned wrapper treats CSC as a transposed CSR solve. A.T in CSC
        # has exactly A's CSR arrays, so its phase-33 solve reuses the same
        # unsymmetric factorization and sets its documented transpose flag.
        return self.factor.solve(self.A.T.tocsc(),np.asarray(b,float))
    def close(self):self.factor.free_memory(everything=True)

class BodyResponse:
    def __init__(self,Ke,Ks,X,fixed=None,C=None,factor_factory=SparseFactor):
        self.Ke=Ke.tocsr();self.Ks=Ks.tocsr();self.K=self.Ke+self.Ks;n=self.K.shape[0]
        self.C=sparse.csr_matrix((0,n)) if C is None else sparse.csr_matrix(C)
        self.fixed=np.asarray([] if fixed is None else fixed,int)
        self.R=np.empty((n,0)) if len(self.fixed) else rigid_modes(X)
        if self.R.shape[1]:
            _,_,pivot=linalg.qr(self.R.T,mode='economic',pivoting=True)
            anchors=pivot[:6]
            if np.linalg.matrix_rank(self.R[anchors])<6:raise ValueError('Unobservable rigid modes')
        else:anchors=self.fixed
        self.anchors=np.asarray(anchors,int)
        self.free=np.setdiff1d(np.arange(n),anchors)
        self.factor=factor_factory(self.K[self.free][:,self.free])
        self.H=(self.Ks@self.R)[self.free]
        self.Z=self.factor.solve(self.H) if self.R.shape[1] else self.H.copy()
        self.CF=self.C[:,self.free]
        self.Y=self.factor.solve(self.CF.T.toarray()) if self.C.shape[0] else np.empty((len(self.free),0))
        G=self.R.T@(self.Ks@self.R)-self.H.T@self.Z
        L=self.C@self.R-self.CF@self.Z
        W=self.CF@self.Y
        M=np.block([[G,L.T],[L,-W]])
        self.nr=self.R.shape[1];self.nc=self.C.shape[0]
        if len(M):
            skew=np.linalg.norm(M-M.T)/max(np.linalg.norm(M),1e-300)
            if skew>1e-7:raise ValueError('Nonreciprocal condensed response')
            M=.5*(M+M.T)
            self.scale=1/np.sqrt(np.maximum(np.max(abs(M),axis=1),1e-30))
            scaled=M*self.scale[:,None]*self.scale[None,:]
            self.coarse=linalg.lu_factor(scaled)
            self.coarse_condition=float(np.linalg.cond(scaled))
            if not np.isfinite(self.coarse_condition) or self.coarse_condition>1e14:raise ValueError('Singular rigid/constraint Schur system')
        else:self.coarse=None;self.coarse_condition=0.
        self.last={}

    def solve(self,f,d=None):
        f=np.asarray(f,float);matrix=f.ndim==2
        if not matrix:f=f[:,None]
        if self.nc==0 and d is not None and np.asarray(d).size:raise ValueError('Unexpected constraint values')
        d=np.zeros((self.nc,f.shape[1])) if d is None or self.nc==0 else np.broadcast_to(np.asarray(d,float).reshape(self.nc,-1),(self.nc,f.shape[1]))
        v=self.factor.solve(f[self.free]);v=v.reshape(len(self.free),-1)
        if self.coarse is not None:
            rhs=np.concatenate([self.R.T@f-self.H.T@v,d-self.CF@v],axis=0)
            coarse=self.scale[:,None]*linalg.lu_solve(self.coarse,self.scale[:,None]*rhs)
            a=coarse[:self.nr];multipliers=coarse[self.nr:]
            v=v-self.Z@a-self.Y@multipliers
        else:a=np.empty((0,f.shape[1]));multipliers=np.empty((0,f.shape[1]))
        u=self.R@a;u[self.free]+=v
        self.last=dict(rigid_coordinates=a,constraint_multipliers=multipliers)
        return u if matrix else u[:,0]

class RetainedBodyResponse:
    """Elastic DOFs eliminated; unconstrained rigid coordinates remain unknown.

    G*u=alpha is an algebraic gauge, not a physical clamp. Its multiplier rho
    must converge to zero as a separate physical force-balance residual. Keeping
    alpha explicit avoids amplifying imperfect NN force balance by weak springs.
    """
    def __init__(self,Ke,Ks,X,fixed=None,C=None,factor_factory=SparseFactor):
        n=Ke.shape[0]
        physical=sparse.csr_matrix((0,n)) if C is None else sparse.csr_matrix(C)
        fixed=np.asarray([] if fixed is None else fixed,int)
        if not len(fixed):
            R=rigid_modes(X)
            _,_,pivot=linalg.qr(R.T,mode='economic',pivoting=True);anchors=pivot[:6]
            N=linalg.null_space(np.asarray(physical@R)) if physical.shape[0] else np.eye(6)
            values=N.T@np.linalg.inv(R[anchors])
            rows=np.repeat(np.arange(len(N.T)),6);cols=np.tile(anchors,len(N.T))
            G=sparse.coo_matrix((values.ravel(),(rows,cols)),shape=(len(N.T),n)).tocsr()
        else:G=sparse.csr_matrix((0,n))
        self.G=G;self.physical_constraints=physical.shape[0];self.retained_modes=G.shape[0]
        self.response=BodyResponse(Ke,Ks,X,fixed=fixed,C=sparse.vstack([physical,G],format='csr'),factor_factory=factor_factory)

    def solve(self,f,alpha=None,d=None):
        d=np.zeros(self.physical_constraints) if d is None else np.asarray(d,float)
        alpha=np.zeros(self.retained_modes) if alpha is None else np.asarray(alpha,float)
        u=self.response.solve(f,np.r_[d,alpha])
        rho=self.response.last['constraint_multipliers'][self.physical_constraints:,0].copy()
        return u,rho

    def adjoint(self,grad_u,grad_rho):
        v=self.response.solve(grad_u,np.r_[np.zeros(self.physical_constraints),grad_rho])
        grad_alpha=self.response.last['constraint_multipliers'][self.physical_constraints:,0].copy()
        return v,grad_alpha
