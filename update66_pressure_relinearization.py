"""Current-contact Jacobian actions and freshly integrated structural response."""
from types import SimpleNamespace
import os

import numpy as np
from scipy import sparse

from actual_pressure_contact_derivative import actual_pressure_direction
from current_area_pressure import integrate_pressure, pressure_tangent
from current_pressure_complex import pressure_action


def remote_blocks(engine, candidate, force, offset, total):
    """Refresh finite remote Jacobian and reaction Hessian at the exact endpoint."""
    from finite_enhanced_batch import evaluate_batch
    from increment_remote_configuration import RemoteConstraintConfiguration

    mesh = engine.meshes[3]
    u = candidate['body3_u']
    ix = np.searchsorted(mesh['node_ids'],engine.boundary['remote_node_ids'])
    conn = mesh['connectivity']
    touching = np.flatnonzero(np.any(np.isin(conn,ix),axis=1))
    prior = engine.context.body_history(3,0,len(conn))
    internal = np.zeros_like(u)
    for first in range(0,len(touching),128):
        subset = touching[first:first+128]
        cells = conn[subset]
        enhanced = ~np.any(np.diff(np.sort(cells,axis=1),axis=1)==0,axis=1)
        raw = evaluate_batch(mesh['X'][cells],u[cells],history={k:v[subset] for k,v in prior.items()},
                             enhanced=enhanced)
        np.add.at(internal,cells.ravel(),raw['force'].reshape(-1,3))
    dofs = (3*ix[:,None]+np.arange(3)).ravel()
    residual = internal.ravel()[dofs]+(engine.springs[3]@u.ravel())[dofs]-force[dofs]
    remote = RemoteConstraintConfiguration(engine.context,engine.boundary,mesh)
    points = engine.boundary['remote_points']+u[ix]
    jac = remote.jacobian(points)
    np.testing.assert_array_equal(np.isin(dofs,mesh['fixed_dofs']),False)
    rho = -np.linalg.solve(jac@jac.T,jac@residual)
    C = sparse.coo_matrix((jac.ravel(),(np.repeat(np.arange(5),len(dofs)),
                           np.tile(dofs+offset,5))),shape=(5,total)).tocsr()
    lift, local = remote.hessian(points,rho)
    h = lift.T@local@lift
    h = sparse.coo_matrix((h.ravel(),(np.repeat(dofs,len(dofs)),np.tile(dofs,len(dofs)))),
                           shape=(u.size,u.size)).tocsr()
    return C,h,rho,residual+jac.T@rho


WORK = None


def prepare_rows(work, context):
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ[key] = '1'
    import build_current_material_projection_20261030 as stars

    global WORK
    stars.init(work)
    WORK = context


def local_data(row):
    import build_current_material_projection_20261030 as stars
    from recorded_weak_traction import RecordedWeakTraction

    material,xs,xt,sn,tn,proxy,_ = stars.local_problem(row)
    op = RecordedWeakTraction(xs,material.faces,xt,material.targets,material.pairs,
                                order=6,output_nodes=material.nodes)
    return material,op,xs,xt,sn,tn,proxy


def force_columns(row):
    _,op,xs,xt,sn,tn,_ = local_data(row)
    columns,area = pressure_action(op,np.broadcast_to(xs,(3,*xs.shape)),
                                    np.broadcast_to(xt,(3,*xt.shape)),np.eye(3)[:,None,:])
    return sn,tn,columns[:,0:len(xs)],columns[:,len(xs):],area[0,0]


def contact_direction(row):
    from projected_contact_complex import values as normal_values
    from projected_contact_jacobian import RecordedProjection
    from recorded_material_complex import values as material_values

    w = SimpleNamespace(**WORK)
    material,op,xs,xt,sn,tn,proxy = local_data(row)
    gap_operator = RecordedProjection(xs,material.faces,xt,material.targets,material.pairs,
                                        order=6,output_nodes=material.nodes)
    dxs,dxt = w.motion[sn].transpose(2,0,1),w.motion[tn].transpose(2,0,1)
    count = len(dxs)
    eps = 1e-30
    a,b = xs[None]+1j*eps*dxs,xt[None]+1j*eps*dxt
    thin = w.field['area'][row] < 1e-6*proxy
    if thin:
        _,_,g_x,m_x = gap_operator.linearize(xs,xt)
        _,_,s_x,_ = material.linearize(xs,xt)
        displacement = np.concatenate([dxs.reshape(count,-1),dxt.reshape(count,-1)],axis=1)
        dg,ds,dm = (displacement@J.T for J in (g_x,s_x,m_x))
        dg,dm = dg[:,0],dm[:,0]
    else:
        g,m = normal_values(gap_operator,a,b)
        slip,_ = material_values(material,a,b)
        dg,ds,dm = g[:,0].imag/eps,slip[:,0].imag/eps,m[:,0].imag/eps
    q = w.field['q'][row]
    active = w.field['active_law'][row]
    dp = w.pressure[row]-float(w.field['kn'])*dg if active else np.zeros(count)
    controls = dict(mu=.15,kt_floor=float(w.field['kt_floor']),slto=float(w.field['slto']))
    if active:
        dt,_ = actual_pressure_direction(np.broadcast_to(q,(count,3)),
            np.r_[np.full(count,w.field['gap'][row]),
                  np.tile(w.field['slip'][row],count),np.ones(count)],
            np.broadcast_to(w.field['old'][row],(count,2)),controls,
            np.column_stack([dp,np.zeros_like(ds)]),np.r_[dg,ds.ravel(),np.zeros(count)])
    else:
        dt = np.zeros_like(ds)
    dq = np.column_stack([dp,dt])
    force, pressure_area = pressure_action(op,a,b,q[None,None,:]+1j*eps*dq[:,None,:])
    derivative = force.imag/eps
    check = None
    if row in w.controls:
        f0,_ = integrate_pressure(op,xs,xt,q[None])
        np.testing.assert_allclose(f0,force[0].real,rtol=1e-6,atol=1e-12)
        j = int(np.argmax(np.linalg.norm(derivative.reshape(count,-1),axis=1)))
        exact, exact_area = pressure_tangent(op,xs,xt,q[None],dxs[j],dxt[j],dq[j:j+1])
        check = dict(row=row, direction=j, thin=bool(thin),
            force_error_N=float(np.linalg.norm(derivative[j]-exact)),
            force_relative=float(np.linalg.norm(derivative[j]-exact)/max(np.linalg.norm(exact),1e-25)),
            area_error_mm2=float(abs(pressure_area[j,0].imag/eps-exact_area[0])))
        np.testing.assert_allclose(derivative[j],exact,rtol=1e-6,atol=1e-12)
    if not all(np.isfinite(x).all() for x in (derivative,dg,dp,dm)):
        raise ValueError('Nonfinite current area/contact derivative')
    return sn,tn,derivative,dp,dg,dm,check
