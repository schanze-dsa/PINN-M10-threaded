"""Assemble Kbulk+Kspring-Dx(Fcontact)+sum(reaction*D2constraint).

All blocks retain their measured unsymmetric entries. This is a frozen
linearization utility, not a nonlinear body solve or contact acceptance gate.
"""
import numpy as np
from scipy import sparse
from scipy import linalg


def retained_reference_gauge(reference,physical_constraints,fixed=None):
    from interface_body_operator import rigid_modes
    X=np.asarray(reference,float);n=X.size
    C=sparse.csr_matrix(physical_constraints)
    if C.shape[1]!=n:raise ValueError('Gauge constraint/reference shape mismatch')
    if fixed is not None and len(fixed):return sparse.csr_matrix((0,n))
    R=rigid_modes(X);_,_,pivot=linalg.qr(R.T,mode='economic',pivoting=True);anchors=pivot[:6]
    if np.linalg.matrix_rank(R[anchors])!=6:raise ValueError('Gauge reference rigid modes unobservable')
    N=linalg.null_space(np.asarray(C@R)) if C.shape[0] else np.eye(6)
    values=N.T@np.linalg.inv(R[anchors])
    return sparse.coo_matrix((values.ravel(),(np.repeat(np.arange(len(N.T)),6),np.tile(anchors,len(N.T)))),shape=(len(N.T),n)).tocsr()


def assemble_coupled_physical_tangent(bulk_tangents,springs,contact_force_derivatives,reaction_hessians):
    ids=sorted(bulk_tangents)
    if not ids:raise ValueError('No physical body tangents')
    bulk={};sizes={};offsets={};offset=0
    def checked(value,shape):
        a=sparse.csr_matrix(value)
        if a.shape!=shape or not np.isfinite(a.data).all():raise ValueError('Invalid physical tangent block shape/value')
        return a
    for b in ids:
        a=sparse.csr_matrix(bulk_tangents[b]);n=a.shape[0]
        bulk[b]=checked(a,(n,n));sizes[b]=n;offsets[b]=offset;offset+=n
    if any(b not in sizes for b in [*springs,*reaction_hessians]):raise ValueError('Unknown body in diagonal tangent term')
    contact={}
    for (a,b),value in contact_force_derivatives.items():
        if a not in sizes or b not in sizes:raise ValueError('Unknown body in contact force tangent')
        contact[(a,b)]=checked(value,(sizes[a],sizes[b]))
    diagonal={}
    for b in ids:
        shape=(sizes[b],sizes[b]);diagonal[b]=bulk[b]
        if b in springs:diagonal[b]=diagonal[b]+checked(springs[b],shape)
        if b in reaction_hessians:diagonal[b]=diagonal[b]+checked(reaction_hessians[b],shape)
    blocks=[]
    for a in ids:
        row=[]
        for b in ids:
            value=diagonal[a] if a==b else sparse.csr_matrix((sizes[a],sizes[b]))
            if (a,b) in contact:value=value-contact[(a,b)]
            row.append(value)
        blocks.append(row)
    return sparse.bmat(blocks,format='csr'),offsets
