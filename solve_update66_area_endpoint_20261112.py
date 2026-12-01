"""Restart the same-angle pressure/displacement solve on a current support chart."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy import sparse

from run_update66_mixed_contact_20261112 import (
    AFTER, OUTPUT, PAIRS, PROJECT, ROOT, ConstrainedCorrection, CurrentTrial, PardisoFactor,
    digest, inputs, local_source_closure, read_npz, write_json_atomic,
)
from run_update66_zero_area_20261112 import geometry, star_work, trial_candidate, measure_left
from run_update66_bounded_mixed_direction_20261112 import remove_physical_reactions
from run_update66_closed_pressure_sqp_20261112 import constrained_step
from replay_update66_area_endpoint_20261112 import metrics
from update66_pressure_relinearization import contact_direction, force_columns, prepare_rows, remote_blocks
from current_area_pressure import locate_support_event
from increment_configuration import configuration_coordinates


RADIUS = .0002


def read_chart(engine, trial, seed):
    inp = read_npz(trial/'trial_input.npz')
    candidate = dict(seed)
    for b in engine.meshes:
        candidate[f'body{b}_u'] = inp[f'body{b}_u']
    _, x = configuration_coordinates(engine.ids,engine.reference,engine.meshes,candidate,engine.context)
    items = []
    for pair in engine.pairs:
        cid = pair[0]
        g = read_npz(trial/f'pair{cid}_geometry.npz')
        field = read_npz(trial/f'pair{cid}_field.npz')
        nodes = np.unique(pair[3])
        np.testing.assert_array_equal(engine.ids[nodes],g['all_source_nodes'])
        work = star_work(engine,pair,x,dict(nodes=nodes,pieces=g['pieces']),nodes[g['area']>0])
        np.testing.assert_array_equal(engine.ids[work['nodes']],field['keys'][:,1])
        items.append((cid,work,field))
    return candidate,items


def body_dofs(engine):
    size = sum(mesh['X'].size for mesh in engine.meshes.values())
    g = np.full((len(engine.ids),3),-1,dtype=np.int64)
    offsets, fixed = {}, []
    first = 0
    for b,mesh in engine.meshes.items():
        stop = first+mesh['X'].size
        g[np.searchsorted(engine.ids,mesh['node_ids'])] = np.arange(first,stop).reshape(-1,3)
        fixed.extend(first+mesh['fixed_dofs'])
        offsets[b] = slice(first,stop)
        first = stop
    return g,offsets,np.asarray(fixed,dtype=np.int64),size


def rebuild_force_map(engine, items, dofs, total, folder, status):
    rows, cols, data = [],[],[]
    start = 0
    for cid,work,field in items:
        count = len(field['keys'])
        with mp.get_context('spawn').Pool(engine.workers,initializer=prepare_rows,initargs=(work,{})) as pool:
            for i,(sn,tn,s,t,area) in enumerate(pool.imap(force_columns,range(count),chunksize=8)):
                k = np.r_[dofs[sn].ravel(),dofs[tn].ravel()]
                if np.any(k<0):
                    raise ValueError('Pressure map references an unknown body node')
                rows.append(np.repeat(k,3))
                cols.append(np.tile(3*(start+i)+np.arange(3),len(k)))
                data.append(np.concatenate([s.reshape(3,-1),t.reshape(3,-1)],axis=1).T.ravel())
                if not np.isclose(area,field['area'][i],rtol=1e-6,atol=1e-23):
                    raise ValueError(f'Current pressure map area differs on {cid}, row {i}')
                if (i+1)%256==0 or i+1==count:
                    status('rebuilding_current_pressure_map',pair=cid,done=i+1,total=count)
        start += count
    B = sparse.coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(total,start*3)).tocsr()
    sparse.save_npz(folder/'pressure_to_body_force.npz',B)
    return B


def direction(engine, trial, seed, original_anchor, out, status):
    from threadpoolctl import threadpool_limits

    candidate,items = read_chart(engine,trial,seed)
    raw = read_npz(trial/'body_residuals.npz')
    dofs,body,fixed,total = body_dofs(engine)
    current = np.concatenate([candidate[f'body{b}_u'].ravel() for b in body])
    initial = np.concatenate([seed[f'body{b}_u'].ravel() for b in body])
    r = np.concatenate([raw[f'body{b}_equation_N'] for b in body])
    f = np.concatenate([raw[f'body{b}_contact_force_N'] for b in body])
    B = rebuild_force_map(engine,items,dofs,total,out,status)
    q = np.concatenate([v['q'] for _,_,v in items])
    force_error = float(np.linalg.norm(B@q.ravel()-f)/max(np.linalg.norm(f),1e-20))
    if force_error>1e-8:
        raise ValueError('Fresh pressure map failed the independent nonlinear force replay')
    status('refreshing_finite_remote_and_structural_KKT')
    C,Hremote,rho,remote_eq = remote_blocks(engine,candidate,raw['body3_contact_force_N'],body[3].start,total)
    ids = np.searchsorted(engine.meshes[3]['node_ids'],engine.boundary['remote_node_ids'])
    remote_dofs = (3*ids[:,None]+np.arange(3)).ravel()
    np.testing.assert_allclose(remote_eq,raw['body3_equation_N'][remote_dofs],atol=1e-9,rtol=1e-8)
    K = {}
    for b in body:
        K[b] = sparse.load_npz(trial/f'body{b}_bulk_tangent.npz')+engine.springs[b]
        if b==3:
            K[b] = K[b]+Hremote
    K = sparse.block_diag(list(K.values()),format='csr')
    old_constraints = sparse.load_npz(OUTPUT/'update66_operator/global/Ccurrent.npz')
    gauges = old_constraints[5:]
    current_constraints = sparse.vstack([C,gauges],format='csr')
    from increment_remote_configuration import RemoteConstraintConfiguration
    remote = RemoteConstraintConfiguration(engine.context,engine.boundary,engine.meshes[3])
    pose_error = remote.residual(engine.boundary['remote_points']+candidate['body3_u'][ids])
    keys = np.concatenate([v['keys'] for _,_,v in items])
    area = np.concatenate([v['area'] for _,_,v in items])
    active = np.concatenate([v['active_law'] for _,_,v in items])
    gap = np.concatenate([v['gap'] for _,_,v in items])
    law = np.concatenate([np.maximum(v['augmentation']-v['kn']*v['gap'],0.) for _,_,v in items])
    frozen = json.loads((ROOT/'update66_mixed_contact_20261112_02/baseline.json').read_text())
    p_scale = np.array([frozen['normal_scale_MPa'][str(k)] for k in keys[:,0]])
    U,P = [],[]
    n = len(keys)

    def add(du,dp):
        scale = max(np.max(abs(du))/RADIUS,np.max(abs(dp)/p_scale),1e-20)
        U.append(du/scale)
        P.append(dp/scale)

    with threadpool_limits(limits=4):
        factor = ConstrainedCorrection(K,current_constraints,fixed,factor_factory=PardisoFactor)
        try:
            for b, sl in body.items():
                defect = np.zeros(total)
                defect[sl] = r[sl]
                prescribed = np.r_[pose_error if b==3 else np.zeros(5),np.zeros(gauges.shape[0])]
                add(factor.solve(defect,prescribed)[0],np.zeros(n))
            for j in range(gauges.shape[0]):
                constraint = np.zeros(current_constraints.shape[0])
                constraint[5+j] = -RADIUS
                add(factor.solve(np.zeros(total),constraint)[0],np.zeros(n))
            thread = (keys[:,0]==11)&active
            z = engine.reference[np.searchsorted(engine.ids,keys[:,1]),2]
            bins = np.linspace(z[thread].min(),z[thread].max(),9)
            region = np.searchsorted(bins[1:-1],z,side='right')
            groups = [active&(keys[:,0]==i) for i in (5,7,9)]+[thread&(region==i) for i in range(8)]
            for g in groups:
                dp = np.where(g,law-q[:,0],0.)
                if np.any(dp):
                    applied = B[:,::3]@dp
                    add(factor.solve(-applied)[0],dp)
        finally:
            factor.close()
    U,P = np.column_stack(U),np.column_stack(P)
    motion = np.zeros((*dofs.shape,U.shape[1]))
    in_mesh = dofs[:,0]>=0
    motion[in_mesh] = U[dofs[in_mesh]]
    Dforce = np.zeros_like(U)
    Dp,Dg,Da = np.zeros_like(P),np.zeros_like(P),np.zeros_like(P)
    controls = []
    begin = 0
    for cid,work,field in items:
        count = len(field['keys'])
        selected = {int(np.argmin(field['area'])),count//2,int(np.argmax(field['area']))}
        settings = dict(motion=motion,pressure=P[begin:begin+count],field=field,controls=selected)
        with mp.get_context('spawn').Pool(engine.workers,initializer=prepare_rows,initargs=(work,settings)) as pool:
            for i,(sn,tn,df,dp,dg,dm,check) in enumerate(pool.imap(contact_direction,range(count),chunksize=4)):
                k = np.r_[dofs[sn].ravel(),dofs[tn].ravel()]
                np.add.at(Dforce,k,df.reshape(len(U.T),-1).T)
                Dp[begin+i],Dg[begin+i],Da[begin+i] = dp,dg,dm
                if check is not None:
                    controls.append(dict(pair=cid,node=int(field['keys'][i,1]),**check))
                if (i+1)%128==0 or i+1==count:
                    status('relinearizing_current_area_normal_friction_force',pair=cid,done=i+1,total=count)
        begin += count
    kn = np.concatenate([np.full(len(v['keys']),float(v['kn'])) for _,_,v in items])
    weights = np.empty(n)
    for cid in PAIRS:
        selected = keys[:,0]==cid
        weights[selected] = np.sqrt(area[selected]/area[selected].sum())/(.02*p_scale[selected])
    rbody = remove_physical_reactions(C,fixed,r)
    Jbody = remove_physical_reactions(C,fixed,K@U-Dforce)
    scales = np.zeros(total)
    for sl in body.values():
        scales[sl] = .01*max(np.linalg.norm(f[sl]),1e-20)
    residual = np.r_[rbody/scales,weights*(q[:,0]-law),pose_error/1e-10]
    jac = np.vstack([Jbody/scales[:,None],weights[:,None]*(Dp+(kn*active)[:,None]*Dg),(C@U)/1e-10])
    x,message = constrained_step(residual,jac,np.vstack([U,U,U]),np.r_[current-original_anchor,
        current-initial,np.zeros(total)],q[:,0],Dp)
    du,dp,dg = U@x,Dp@x,Dg@x
    after = residual+jac@x
    if np.linalg.norm(after)>=np.linalg.norm(residual) or not np.any(du):
        raise ValueError('Fresh current SQP did not produce a descent direction')
    np.savez_compressed(out/'direction.npz',du=du,dp=dp,dg=dg,p=q[:,0],keys=keys,gap=gap,area=area,
                        current=current,area_direction=Da@x,rho=rho)
    np.savez_compressed(out/'reduced_contact_actions.npz',keys=keys,base_area_mm2=area,
                        gap_direction=Dg,pressure_direction=Dp,area_direction=Da,
                        selected_coordinates=x)
    write_json_atomic(out/'linearization.json',dict(support_counts={cid:len(v['keys']) for cid,_,v in items},
        pressure_map_nnz=B.nnz,pressure_map_relative_force_replay=force_error,
        retained_directions=U.shape[1],current_tangent_nnz=K.nnz,coordinate_ad_checks=controls,
        predicted_before=float(residual@residual),predicted_after=float(after@after),
        max_du_mm=float(np.max(abs(du))),optimizer_message=str(message),physical_accepted=False,
        source_configuration= str(trial),frozen_controls_within_linearization=True))
    return candidate,keys,q[:,0],du,dp,items


def main(out, endpoint):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    root_report = json.loads((endpoint/'summary.json').read_text())
    ctx, *_ = inputs()
    seed = read_npz(AFTER/'candidate.npz')
    engine = CurrentTrial(PROJECT,ROOT,ctx,seed)
    anchor = read_npz(OUTPUT/'update66_operator/prepared/anchor/candidate.npz')
    original_anchor = np.concatenate([anchor[f'body{b}_u'].ravel() for b in ctx.body_ids])
    out.mkdir(exist_ok=False)
    sources = {n:digest(PROJECT/n) for n in local_source_closure(Path(__file__).name)}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for n in sources:
            archive.write(PROJECT/n,n)
    write_json_atomic(out/'contract.json',dict(endpoint_summary_sha256=digest(endpoint/'summary.json'),
        original_candidate_sha256=digest(AFTER/'candidate.npz'),sources=sources,parent_id=ctx.parent_id,
        target_angle_deg=.03,radius_mm=RADIUS,accepted_steps=0,FEM_response_labels=False))
    start = time.monotonic()

    def status(stage,**more):
        write_json_atomic(out/'status.json',dict(stage=stage,elapsed_s=time.monotonic()-start,
            physical_accepted=False,accepted_steps=0,**more))

    base_trial = endpoint/'endpoint'
    base_merit = root_report['merit']
    last = None
    for outer in range(0 if root_report['numerical_gates_pass'] else 3):
        frame = out/f'iteration_{outer:02}'
        frame.mkdir()
        candidate,keys,p,du,dp,items = direction(engine,base_trial,seed,original_anchor,frame,status)
        verified = {cid:v['keys'][:,1] for cid,_,v in items}
        retained = False
        for cut in range(5):
            alpha = .5**cut
            trial = frame/f'trial_{cut:02}'
            proposal = trial_candidate(engine,candidate,du,alpha)
            q = p+alpha*dp
            if np.min(q)<-1e-10:
                raise ValueError('Pressure search violated its constrained coordinate domain')
            result = engine.evaluate(proposal,np.maximum(q,0.),trial,pressure_coordinates=True,input_keys=keys,
                                     verified_support=verified,save_bulk_tangent=True)
            if result.get('requires_support_relinearization'):
                write_json_atomic(trial/'decision.json',dict(**result,retained=False))
                # Stop at the first observed zero-area endpoint on this
                # search path and relinearize before taking another direction.
                pair = next(item for item in engine.pairs if item[0]==result['pair'])
                cache = {}
                def sample(a):
                    c = trial_candidate(engine,candidate,du,a)
                    _,x = configuration_coordinates(engine.ids,engine.reference,engine.meshes,c,ctx)
                    cache[a] = geometry(engine,pair,x)
                    return cache[a]['mass']
                bracket = locate_support_event(sample,0.,alpha,probes=4,fraction_tolerance=1e-7)
                if bracket is None:
                    raise ValueError('Fresh trial support change did not reproduce')
                lo,hi,ix = bracket
                gl,gr = cache[lo],cache[hi]
                lost = ix[gl['mass'][ix]>0]
                left = trial_candidate(engine,candidate,du,lo)
                _,xl = configuration_coordinates(engine.ids,engine.reference,engine.meshes,left,ctx)
                local = next(v for cid,_,v in items if cid==pair[0])
                controls = dict(mu=.15,kn=float(local['kn']),kt_floor=float(local['kt_floor']),slto=float(local['slto']))
                chart = {tuple(k):v for k,v in zip(keys,p+lo*dp)}
                coeff = np.array([chart[(pair[0],int(engine.ids[gl['nodes'][i]]))] for i in lost])
                evidence = measure_left(engine,pair,xl,gl,lost,coeff,controls) if len(lost) else []
                right = trial_candidate(engine,candidate,du,hi)
                _,xr = configuration_coordinates(engine.ids,engine.reference,engine.meshes,right,ctx)
                new_support = {}
                for item in engine.pairs:
                    gright = geometry(engine,item,xr)
                    gleft = geometry(engine,item,xl)
                    new_support[item[0]] = engine.ids[gright['nodes'][gright['mass']>0]]
                    np.testing.assert_array_equal(engine.ids[gleft['nodes'][gleft['mass']>0]],verified[item[0]])
                    if item[0]!=pair[0]:
                        np.testing.assert_array_equal(new_support[item[0]],verified[item[0]])
                write_json_atomic(trial/'event_bracket.json',dict(lo=lo,hi=hi,pair=pair[0],left_force=evidence,
                    zero_support_right=engine.ids[gr['nodes'][lost]].tolist(),physical_accepted=False))
                base_trial = frame/'event_right'
                event_value = engine.evaluate(right,np.maximum(p+hi*dp,0.),base_trial,pressure_coordinates=True,
                    input_keys=keys,verified_support=new_support,save_bulk_tangent=True)
                if event_value.get('requires_support_relinearization'):
                    raise ValueError('Re-search did not match the recorded event chart')
                last = metrics(base_trial,event_value)
                base_merit = last['merit']
                write_json_atomic(base_trial/'decision.json',dict(**last,retained_for_event_relinearization=True,
                    physical_accepted=False))
                retained = True
                break
            last = metrics(trial,result)
            good = last['merit']<base_merit or last['numerical_gates_pass']
            write_json_atomic(trial/'decision.json',dict(**last,retained=good,physical_accepted=False))
            if good:
                base_trial = trial
                base_merit = last['merit']
                retained = True
                break
        if not retained or last['numerical_gates_pass']:
            break
    ctx.verify_parent_unchanged()
    audit = None
    if root_report['numerical_gates_pass'] or (last is not None and last['numerical_gates_pass']):
        from architecture_candidate_input import load_architecture_candidate
        import increment_physical_replay as replay

        candidate,items = read_chart(engine,base_trial,seed)
        keys = np.concatenate([v['keys'] for _,_,v in items])
        forces = np.concatenate([v['multipliers_N'] for _,_,v in items])
        full_keys = seed['original_contact_keys']
        current_inventory = set(map(tuple,keys))
        supported = np.array([tuple(k) in current_inventory for k in full_keys])
        np.testing.assert_array_equal(full_keys[supported],keys)
        full_forces = np.zeros_like(seed['original_multipliers_N'])
        full_forces[supported] = forces
        gaps = np.concatenate([v['gap'] for _,_,v in items])
        slips = np.concatenate([v['slip'] for _,_,v in items])
        areas = np.concatenate([v['area'] for _,_,v in items])
        candidate.update(contact_keys=keys,multipliers_N=forces,original_supported_mask=supported,
            original_multipliers_N=full_forces,frozen_kinematics=np.r_[gaps,slips.ravel(),areas],
            candidate_kind=np.array('current_area_pressure_coupled_trial'),
            network_predicts_corrected_forces=np.array(False))
        source = out/'candidate_for_independent_audit.npz'
        np.savez_compressed(source,**candidate)
        audit = out/'independent_full_node_replay'
        status('separate_independent_full_node_replay')
        reader = replay.load_increment_candidate
        try:
            replay.load_increment_candidate = load_architecture_candidate
            replay.audit_candidate(source,ctx,audit,workers=4,bulk_batch_size=128)
        finally:
            replay.load_increment_candidate = reader
        audit_independent_gates(audit)
    write_json_atomic(out/'summary.json',dict(last=last,final_diagnostic_trial=str(base_trial),
        physical_accepted=False,accepted_steps=0,independent_replay=str(audit) if audit else None,
        scientific_acceptance_pending=True))
    status('same_load_current_chart_trials_finished')


def audit_independent_gates(audit):
    from m10_normal_acceptance import evaluate_normal_acceptance
    from m10_saved_field_physics import cone_inequality, dissipation_inequality

    physical = json.loads((audit/'summary.json').read_text())
    controls = json.loads((audit/'current_controls.json').read_text())
    frozen = json.loads((ROOT/'update66_mixed_contact_20261112_02/baseline.json').read_text())
    contract = json.loads((PROJECT/'acceptance_contracts/m10_native_normal_v2_20261103.json').read_text())
    contacts = []
    for cid in PAIRS:
        v = read_npz(audit/f'pair{cid}/contact_raw.npz')
        g = read_npz(audit/f'current_geometry_audit/pair{cid}_raw.npz')
        use = g['projected_area_mm2']>0
        np.testing.assert_array_equal(g['source_node_ids'][use],v['node_ids'])
        p = v['coefficient_MPa']
        area = v['mass']
        n = evaluate_normal_acceptance(pressure_MPa=p[:,0],gap_mm=g['gap_current_mm'][use],
            kn_MPa_per_mm=np.full(len(p),controls[str(cid)]['kn']),
            augmented_multiplier_MPa=v['normal_multiplier_history_MPa'],
            native_tolerance_mm=np.full(len(p),contract['pairs'][str(cid)]['tolerance_mm']),
            area_weights=area,frozen_pressure_scale_MPa=frozen['normal_scale_MPa'][str(cid)],
            controls_verified=False,physical_pressure_verified=False,history_verified=False,
            geometry_verified=all(w['integration_failures']==[] for w in physical['geometry']))
        n.pop('raw_normal_residual_MPa')
        n.pop('raw_gap_mm')
        w = area/area.sum()
        fr = float(np.sqrt(w@np.sum(v['friction_residual_MPa']**2,axis=1))/frozen['friction_scale_MPa'][str(cid)])
        contacts.append(dict(pair=cid,normal=n,friction_relative_RMS=fr,
            cone=cone_inequality(p,mu=.15),dissipation=dissipation_inequality(p,v['slip'],
                v['prior_elastic_local_mm'],v['candidate_elastic_local_mm'],
                v['plastic_increment_mm'],v['physical_dissipation_MPa_mm'])))
    max_body = max(v['nonlinear_equilibrium_relative'] for v in physical['bodies'])
    passed = max_body<=.01 and all(c['normal']['numerical_normal_checks_passed']
        and c['friction_relative_RMS']<=.02 and c['cone']['passed']
        and c['dissipation']['passed'] for c in contacts)
    write_json_atomic(audit/'gates.json',dict(contacts=contacts,max_body_relative=max_body,
        numerical_gates_pass=passed,physical_accepted=False,native_history_verified=False,
        parent_history_committed=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('endpoint',type=Path)
    args = parser.parse_args()
    try:
        main(args.output,args.endpoint)
    except Exception:
        if args.output.is_dir():
            write_json_atomic(args.output/'failure.json',dict(error=traceback.format_exc(),physical_accepted=False))
        raise
