"""Replay the original pair-7 law and weak force, one material row at a time."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np
from scipy import sparse

from actual_pressure_contact_derivative import actual_pressure_direction
from current_pressure_complex import pressure_action
from projected_contact_complex import values as gap_values
from projected_contact_jacobian import RecordedProjection
from recorded_material_complex import values as material_values
from run_update66_block_newton_20261113 import (PROJECT, ROOT, RUN, CurrentTrial, body_dofs, digest,
    inputs, read_chart, read_npz, write_json_atomic)
from update66_mixed_contact import pressure_traction
from update66_pressure_relinearization import local_data, prepare_rows


MOTION = None
FIELD = None
LEVER = None
BODY1 = None


def initialize(work, field, motion, lever, body1):
    global MOTION,FIELD,LEVER,BODY1
    prepare_rows(work,{})
    MOTION,FIELD,LEVER,BODY1 = motion,field,lever,body1


def row(i):
    material,op,xs,xt,sn,tn,proxy = local_data(i)
    slip,area,frames = material_values(material,xs[None],xt[None],return_frames=True)
    columns,_ = pressure_action(op,np.broadcast_to(xs,(3,*xs.shape)),np.broadcast_to(xt,(3,*xt.shape)),
                                np.eye(3)[:,None,:])
    nodes = np.r_[sn,tn]
    f = np.einsum('k,kij->ij',FIELD['q'][i],columns)
    mask = BODY1[nodes]
    torque = np.cross(LEVER[nodes[mask]],f[mask]).sum(0)
    result=(nodes,columns,slip[0,0],area[0,0],frames['old'][0],frames['current'][0,0],f,torque)
    if MOTION is None:
        return result
    dx,dy=MOTION[sn].transpose(2,0,1),MOTION[tn].transpose(2,0,1)
    eps=1e-30
    X,Y=xs[None]+1j*eps*dx,xt[None]+1j*eps*dy
    normal=RecordedProjection(xs,material.faces,xt,material.targets,material.pairs,order=6,
                              output_nodes=material.nodes)
    if FIELD['area'][i]<1e-6*proxy:
        _,_,jg,_=normal.linearize(xs,xt)
        _,_,js,_=material.linearize(xs,xt)
        d=np.c_[dx.reshape(len(dx),-1),dy.reshape(len(dy),-1)]
        dg=(d@jg.T)[:,0]
        ds=d@js.T
    else:
        gap,_=gap_values(normal,X,Y)
        sl,_=material_values(material,X,Y)
        dg,ds=gap[:,0].imag/eps,sl[:,0].imag/eps
    dp=-float(FIELD['kn'])*dg
    old=np.broadcast_to(FIELD['old'][i],(len(dp),2))
    q=FIELD['q'][i]
    dt,_=actual_pressure_direction(np.broadcast_to(q,(len(dp),3)),
        np.r_[np.full(len(dp),FIELD['gap'][i]),np.tile(FIELD['slip'][i],len(dp)),np.ones(len(dp))],old,
        dict(mu=.15,kt_floor=float(FIELD['kt_floor']),slto=float(FIELD['slto'])),
        np.c_[dp,np.zeros_like(ds)],np.r_[dg,ds.ravel(),np.zeros(len(dp))])
    df,_=pressure_action(op,X,Y,q[None,None,:]+1j*eps*np.c_[dp,dt][:,None,:])
    df=df.imag/eps
    wrench_action=(np.cross(LEVER[nodes[mask]],df[:,mask,:])+
                   np.cross(MOTION[nodes[mask]].transpose(2,0,1),f[mask])).sum(1)
    return (*result,dg,ds,dp,dt,df,wrench_action)


def evaluate_rows(engine, work, field, motion, lever, body1, progress):
    with mp.get_context('spawn').Pool(engine.workers,initializer=initialize,
                                     initargs=(work,field,motion,lever,body1)) as pool:
        records=[]
        for i, item in enumerate(pool.imap(row,range(len(field['keys'])),chunksize=4),1):
            records.append(item)
            if i%64==0 or i==len(field['keys']):
                progress(i,len(field['keys']))
    return records


def snapshot(engine, chart, seed, dofs, offsets, total, motion, progress):
    u,items=read_chart(engine,chart,seed)
    _,work,field=next(v for v in items if v[0]==7)
    pos=engine.meshes[1]['X']+u['body1_u']
    ids=np.searchsorted(engine.ids,engine.meshes[1]['node_ids'])
    mask=np.zeros(len(engine.ids),bool)
    mask[ids]=True
    lever=work['X']-pos.mean(0)
    if motion is not None:
        # The moving moment arm is measured relative to the moving centroid.
        motion_for_lever=motion.copy()
        motion_for_lever[ids]-=motion[ids].mean(0)
    else:
        motion_for_lever=None
    # Material directions must use absolute motion. The common centroid term
    # is removed from the wrench derivative after assembly, below.
    rows=evaluate_rows(engine,work,field,motion,lever,mask,progress)
    force=np.zeros(total)
    indexes=[]
    source_rows=[]
    values=[]
    result={name:np.array([rec[i] for rec in rows]) for name,i in
            [('slip',2),('area',3),('old_frame',4),('current_frame',5),('body1_moment',7)]}
    for i,rec in enumerate(rows):
        nodes,col,_,_,_,_,f,_=rec[:8]
        loc=dofs[nodes].ravel()
        np.add.at(force,loc,f.ravel())
        indexes.append(np.tile(loc,3))
        source_rows.append(np.repeat(3*i+np.arange(3),len(loc)))
        values.append(col.reshape(3,-1).ravel())
    prior=engine.context.contact_prior(field['keys'],result['old_frame'],result['current_frame'],
          field['active_law'],allow_trial_support_history=True)
    controls={k:float(field[k]) for k in ('kn','kt_floor','slto')}
    controls['mu']=.15
    q,law=pressure_traction(field['q'][:,0],field['gap'],result['slip'],prior['prior_elastic_local_mm'],
                            prior['normal_multiplier_history_MPa'],controls)
    np.testing.assert_array_equal(prior['normal_multiplier_history_MPa'],field['augmentation'])
    np.testing.assert_allclose(prior['prior_elastic_local_mm'],field['old'],rtol=1e-10,atol=2e-14)
    np.testing.assert_allclose(result['slip'],field['slip'],rtol=1e-8,atol=2e-13)
    np.testing.assert_allclose(q,field['q'],rtol=1e-8,atol=2e-11)
    np.testing.assert_allclose(result['area'],field['area'],rtol=1e-8,atol=2e-14)
    result.update(q=q,gap=field['gap'],old=field['old'],augmentation=field['augmentation'],
        law_active=field['active_law'],keys=field['keys'],force_N=force,**controls,**law)
    if motion is not None:
        for name,i in (('dg',8),('ds',9),('dp',10),('dt',11),('moment_J',13)):
            result[name]=np.array([rec[i] for rec in rows])
        for i,rec in enumerate(rows):
            nodes=rec[0]
            take=mask[nodes]
            correction=(motion_for_lever[nodes[take]]-motion[nodes[take]]).transpose(2,0,1)
            result['moment_J'][i]+=np.cross(correction,rec[6][take]).sum(1)
    M=sparse.coo_matrix((np.concatenate(values),(np.concatenate(indexes),np.concatenate(source_rows))),
                        shape=(total,3*len(rows))).tocsr()
    return result,M


def run(source, out):
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    base=source/'attempt_02'
    index=json.loads((PROJECT/'continuation_20261112/update66_adaptive_spin_index_20261116.json').read_text())
    if any(digest(Path(f))!=h for f,h in index['hashes'].items()):
        raise ValueError('Archived adaptive-spin evidence changed')
    ctx,*_=inputs()
    seed=read_npz(RUN/'last_current_candidate.npz')
    engine=CurrentTrial(PROJECT,ROOT,ctx,seed)
    dofs,offsets,_,total=body_dofs(engine)
    operator=base/'current_operator'
    a=read_npz(operator/'block_actions.npz')
    motion=a['B'][dofs]
    if np.any(dofs<0):
        motion=np.where(dofs[:,:,None]>=0,motion,0.)
    data={}
    for n in (2,3,4):
        chart=source/f'attempt_{n:02d}'/'trial'
        def report(done,count):
            write_json_atomic(out/'audit_status.json',dict(stage='pair7_rows',archived_trial=n,done=done,total=count))
        d,M=snapshot(engine,chart,seed,dofs,offsets,total,motion if n==2 else None,report)
        np.savez_compressed(out/f'pair7_{n:02d}.npz',**d)
        if n==2:
            sparse.save_npz(out/'pair7_current_map.npz',M)
        data[n]=d
    center=data[2]
    reports={}
    for n in (3,4):
        end=data[n]
        np.testing.assert_array_equal(center['keys'],end['keys'])
        np.testing.assert_array_equal(center['old'],end['old'])
        np.testing.assert_array_equal(center['old_frame'],end['old_frame'])
        q=read_npz(source/f'attempt_{n:02d}/direction.npz')['coordinates']
        pred=center['body1_moment']+np.einsum('ijd,j->id',center['moment_J'],q)
        prior_slide=np.linalg.norm(center['plastic_increment_mm'],axis=1)>1e-14
        slide=np.linalg.norm(end['plastic_increment_mm'],axis=1)>1e-14
        error=end['body1_moment']-pred
        groups={'slip_to_stick':prior_slide&~slide,'stick_to_slip':~prior_slide&slide,
                'stayed_slip':prior_slide&slide,'stayed_stick':~prior_slide&~slide}
        report={name:dict(count=int(mask.sum()),current_Mz_N_mm=float(center['body1_moment'][mask,2].sum()),
            predicted_Mz_N_mm=float(pred[mask,2].sum()),actual_Mz_N_mm=float(end['body1_moment'][mask,2].sum()),
            error_Mz_N_mm=float(error[mask,2].sum())) for name,mask in groups.items()}
        np.savez_compressed(out/f'pair7_moment_rows_{n:02d}.npz',keys=center['keys'],prediction_N_mm=pred,
                            actual_N_mm=end['body1_moment'],current_N_mm=center['body1_moment'],**groups)
        reports[n]=dict(groups=report,net_Mz_error_N_mm=float(error[:,2].sum()))
    ctx.verify_parent_unchanged()
    write_json_atomic(out/'audit_summary.json',dict(candidate_sha256=digest(base/'last_current_candidate.npz'),
       parent_id=ctx.parent_id, archived_trial_replays=reports,elapsed_s=time.monotonic()-start,
       body_order=list(offsets),full_body_trials=0,accepted_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    try:
        run(args.source.resolve(),args.out.resolve())
    except Exception:
        if args.out.exists():
            write_json_atomic(args.out/'failure.json',dict(error=traceback.format_exc()))
        raise
