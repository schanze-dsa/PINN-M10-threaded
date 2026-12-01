"""Assemble current four-body follower and active friction/contact derivatives."""
import multiprocessing as mp
import os
import time

import numpy as np
from scipy import sparse

from actual_pressure_contact_derivative import actual_pressure_direction
from current_area_pressure import pressure_tangent
from current_pressure_complex import pressure_action
from update66_pressure_relinearization import local_data, prepare_rows


FIELD = None
CHECKS = None


def initialize(work, field, checks):
    global FIELD,CHECKS
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ[key] = '1'
    prepare_rows(work,{})
    FIELD,CHECKS = field,checks


def active_row(i):
    from projected_contact_complex import values as normal_values
    from projected_contact_jacobian import RecordedProjection
    from recorded_material_complex import values as material_values

    material,op,xs,xt,s,t,proxy = local_data(i)
    q = FIELD['q'][i]
    if not FIELD['active_law'][i] or q[0]<=0:
        raise ValueError('Active tangent requires an actual positive current law pressure')
    n = xs.size+xt.size
    z = np.r_[xs.ravel(),xt.ravel()]
    gap_operator = RecordedProjection(xs,material.faces,xt,material.targets,material.pairs,
                                       order=6,output_nodes=material.nodes)
    thin = FIELD['area'][i]<1e-6*proxy
    if thin:
        _,_,d_gap,d_area = gap_operator.linearize(xs,xt)
        _,_,d_slip,_ = material.linearize(xs,xt)
    else:
        d_gap,d_area,d_slip = np.empty((1,n)),np.empty((1,n)),np.empty((2,n))
    derivative = np.empty((n,n))
    j_best = None
    max_column = -1.
    eps = 1e-30
    for start in range(0,n,24):
        cols = np.arange(start,min(start+24,n))
        count = len(cols)
        c = np.broadcast_to(z,(count,n)).astype(complex)
        c[np.arange(count),cols] += 1j*eps
        a,b = c[:,:xs.size].reshape(-1,*xs.shape),c[:,xs.size:].reshape(-1,*xt.shape)
        if not thin:
            gap,area = normal_values(gap_operator,a,b)
            slip,_ = material_values(material,a,b)
            d_gap[0,cols],d_area[0,cols] = gap[:,0].imag/eps,area[:,0].imag/eps
            d_slip[:,cols] = slip[:,0].imag.T/eps
        dp = -float(FIELD['kn'])*d_gap[0,cols]
        ds = d_slip[:,cols].T
        dt,_ = actual_pressure_direction(np.broadcast_to(q,(count,3)),
            np.r_[np.full(count,FIELD['gap'][i]),np.tile(FIELD['slip'][i],count),np.ones(count)],
            np.broadcast_to(FIELD['old'][i],(count,2)),
            dict(mu=.15,kt_floor=float(FIELD['kt_floor']),slto=float(FIELD['slto'])),
            np.column_stack([dp,np.zeros_like(ds)]),np.r_[d_gap[0,cols],ds.ravel(),np.zeros(count)])
        dq = np.column_stack([dp,dt])
        f,area = pressure_action(op,a,b,q[None,None]+1j*eps*dq[:,None])
        derivative[:,cols] = f.imag.reshape(count,-1).T/eps
        if i in CHECKS:
            sizes = np.linalg.norm(derivative[:,cols],axis=0)
            j = int(np.argmax(sizes))
            if sizes[j]>max_column:
                max_column = sizes[j]
                j_best = int(cols[j]),dq[j:j+1].copy()
    check = None
    if j_best is not None:
        j,dq = j_best
        v = np.zeros(n)
        v[j] = 1.
        expect,area = pressure_tangent(op,xs,xt,q[None],v[:xs.size].reshape(xs.shape),
                                       v[xs.size:].reshape(xt.shape),dq)
        difference = np.linalg.norm(expect.ravel()-derivative[:,j])
        np.testing.assert_allclose(expect.ravel(),derivative[:,j],rtol=2e-6,atol=1e-10)
        check = dict(node=int(FIELD['keys'][i,1]), thin=bool(thin),column=j,
            derivative_error_N_per_mm=float(difference),
            derivative_relative=float(difference/max(np.linalg.norm(expect),1e-25)),
            area_derivative_error_mm=float(abs(area[0]-d_area[0,j])))
    if not all(np.isfinite(v).all() for v in (derivative,d_gap,d_area)):
        raise ValueError('Current active contact tangent contains nonfinite entries')
    details = dict(node=int(FIELD['keys'][i,1]),dp_dgap_MPa_per_mm=-float(FIELD['kn']),
        gap_derivative_norm=float(np.linalg.norm(d_gap)),area_derivative_norm_mm=float(np.linalg.norm(d_area)),
        follower_contact_norm_N_per_mm=float(np.linalg.norm(derivative)))
    return s,t,derivative,details,check


def assemble_active_contact(items, dofs, total, workers, status, checkpoint=None, recovery=None):
    rows,cols,values = [],[],[]
    checks,inventory = [],[]
    for cid,work,field in items:
        active = np.flatnonzero(field['active_law'])
        inactive = np.flatnonzero(~field['active_law'])
        np.testing.assert_array_equal(field['q'][inactive],0.)
        module = f'pair{cid}_tangent'
        restored = recovery.load(module, (total,total), 'coo') if recovery else None
        if restored is not None:
            matrix, record = restored
            pair_rows, pair_checks = record['rows'], record['checks']
            if [r['node'] for r in pair_rows] != field['keys'][active,1].tolist():
                raise ValueError(f'Recovered pair {cid} active material points differ')
            checkpoint.save(module, matrix, rows=pair_rows, checks=pair_checks,
                            active_points=len(active), recovered_from=str(recovery.folder))
            if matrix.nnz:
                rows.append(matrix.row)
                cols.append(matrix.col)
                values.append(matrix.data)
            inventory.extend(pair_rows)
            checks.extend(pair_checks)
            continue
        started = time.monotonic()
        if checkpoint:
            checkpoint.event('contact_tangent_start', module, pair=cid, done=0, total=len(active))
        if not len(active):
            if checkpoint:
                checkpoint.save(module, sparse.coo_matrix((total,total)), rows=[], checks=[],
                                active_points=0, assembly_s=time.monotonic()-started)
            continue
        first, first_row, first_check = len(values), len(inventory), len(checks)
        a = field['area'][active]
        control = {int(active[np.argmin(a)]),int(active[len(a)//2]),int(active[np.argmax(a)])}
        with mp.get_context('spawn').Pool(workers,initializer=initialize,initargs=(work,field,control)) as pool:
            for done,(s,t,D,row,test) in enumerate(pool.imap(active_row,active,chunksize=2),1):
                k = np.r_[dofs[s].ravel(),dofs[t].ravel()]
                if np.any(k<0) or D.shape!=(len(k),len(k)):
                    raise ValueError('Current contact-to-body tangent DOFs invalid')
                rows.append(np.repeat(k,len(k)))
                cols.append(np.tile(k,len(k)))
                values.append(D.ravel())
                inventory.append(dict(pair=cid,**row))
                if test is not None:
                    checks.append(dict(pair=cid,**test))
                if done%32==0 or done==len(active):
                    status('assembling_active_contact_tangent',pair=cid,done=done,total=len(active))
        if checkpoint:
            matrix = sparse.coo_matrix((np.concatenate(values[first:]),
                (np.concatenate(rows[first:]),np.concatenate(cols[first:]))),shape=(total,total))
            checkpoint.save(module, matrix, rows=inventory[first_row:], checks=checks[first_check:],
                            active_points=len(active), assembly_s=time.monotonic()-started)
            rows[first:], cols[first:], values[first:] = [matrix.row], [matrix.col], [matrix.data]
    if not values:
        return sparse.csr_matrix((total,total)),inventory,checks
    begin = time.monotonic()
    if checkpoint:
        checkpoint.event('joint_contact_csr_start', 'contact_assembly')
    matrix = sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                               shape=(total,total)).tocsr()
    if checkpoint:
        checkpoint.event('joint_contact_csr_complete', 'contact_assembly', shape=list(matrix.shape),
                         nnz=matrix.nnz, elapsed_conversion_s=time.monotonic()-begin,
                         csr_bytes=sum(a.nbytes for a in (matrix.data,matrix.indices,matrix.indptr)))
    return matrix,inventory,checks
