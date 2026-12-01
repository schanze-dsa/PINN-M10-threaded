"""Batched unnormalized pressure action on an already recorded overlap branch."""
import numpy as np

from projected_contact_complex import cross2, inverse, unit
from surface_projection_geometry import SIGNS


def pressure_action(op, xs, xt, coefficient):
    """Integrate the original source/target shape product using current measure."""
    source_faces = xs[:, op.faces]
    normals = np.zeros_like(xs)
    for corner, (u, v) in enumerate(SIGNS):
        du = .25*SIGNS[:,0]*(1.+v*SIGNS[:,1])
        dv = .25*SIGNS[:,1]*(1.+u*SIGNS[:,0])
        normal = unit(np.cross(du@source_faces, dv@source_faces))
        for face, node in enumerate(op.faces[:,corner]):
            normals[:,node] += normal[:,face]
    normals = unit(normals)
    rays = unit(normals[:,op.faces].sum(2))
    r, v, w0 = op.r.numpy()[None], op.v.numpy()[None], op.w.numpy()[None]
    result = np.zeros((len(xs), len(xs[0])+len(xt[0]), 3), dtype=np.result_type(xs, xt, coefficient))
    area = np.zeros((len(xs), len(op.nodes)), dtype=np.result_type(xs, xt))
    q = np.zeros_like(xs, dtype=result.dtype)
    for j, (node, (face, corner)) in enumerate(zip(op.nodes, op.anchors)):
        _, s = SIGNS[corner]
        du = .25*SIGNS[:,0]*(1.+s*SIGNS[:,1])
        n = normals[:,node]
        t = du@xs[:,op.faces[face]]
        t = unit(t-n*np.sum(t*n, axis=1, keepdims=True))
        basis = np.stack([n,t,np.cross(n,t)],axis=1)
        q[:,node] = np.einsum('bk,bkj->bj', coefficient[:,j], basis)
    for (i,j), (axis,program,triangles) in zip(op.pairs,op.records):
        if not triangles:
            continue
        sn, tn = op.faces[i], op.targets[j]
        s, t, ray = xs[:,sn], xt[:,tn], rays[:,i]
        e = unit(np.cross(np.eye(3)[axis],ray))
        basis = np.stack([e,np.cross(ray,e)],axis=2)
        origin = s.mean(1)[:,None]
        s,t = (s-origin)@basis,(t-origin)@basis
        memo = {}

        def point(expr):
            if expr not in memo:
                if expr[0]=='S':
                    memo[expr] = s[:,expr[1]]
                else:
                    _, first, last, a, b = expr
                    x, y = point(first),point(last)
                    edge = t[:,b]-t[:,a]
                    dx, dy = cross2(edge,x-t[:,a]),cross2(edge,y-t[:,a])
                    memo[expr] = x+(y-x)*(dx/(dx-dy))[:,None]
            return memo[expr]

        polygon = [point(expr) for expr in program]
        local_area = np.zeros((len(xs),4), dtype=area.dtype)
        for ia,ib,ic in triangles:
            a,b,c = polygon[ia],polygon[ib],polygon[ic]
            jac = cross2(b-a,c-a)
            z = a[:,None]+r*(b-a)[:,None]+(1.-r)*v*(c-a)[:,None]
            weight = w0*(1.-r[:,:,0])*jac[:,None]
            Ns,Nt = inverse(s,z),inverse(t,z)
            traction = Ns@q[:,sn]
            result[:,sn] -= Ns.transpose(0,2,1)@(weight[:,:,None]*traction)
            result[:,len(xs[0])+tn] += Nt.transpose(0,2,1)@(weight[:,:,None]*traction)
            local_area += np.einsum('bq,bqj->bj',weight,Ns)
        for j,node in enumerate(op.nodes):
            hit = np.flatnonzero(sn==node)
            if len(hit):
                area[:,j] += local_area[:,hit[0]]
    return result,area
