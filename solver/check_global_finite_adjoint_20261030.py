"""Assemble/factor the complete FROZEN current physical KKT linearization.

Waits for existing nonduplicate physical jobs. Checks actual unsymmetric
Newton/adjoint linear solves and a virtual-work identity, but never calls that
a converged nonlinear response, accepted load step or full-path NN training.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='16'
from pathlib import Path
import json,time,hashlib,zipfile,traceback
import numpy as np
from scipy import sparse,linalg
from finite_coupled_linearization import assemble_coupled_physical_tangent,retained_reference_gauge
from finite_constrained_correction import ConstrainedCorrection
from interface_body_operator import rigid_modes,PardisoFactor
from finite_remote_constraints import remote_jacobian,finite_remote_residual
from remote_reaction_hessian import weighted_remote_hessian_factors
from atomic_status import write_json_atomic
from candidate_contact_rows import pair_material_forces
from increment_configuration import increment_metadata,load_angle_deg,require_increment_identity
from increment_remote_configuration import RemoteConstraintConfiguration

from m10_release_paths import DATA_ROOT
P=Path(__file__).resolve().parent;R=DATA_ROOT
RUN=R/'finite_coupled_candidate_20261030_01';BULK=R/'current_bulk_tangents_20261030_01'
FORCE=R/'current_weak_physical_force_20261030_01';JFORCE=R/'current_physical_tangent_20261030_01'
AUDIT=R/'current_weak_physical_force_audit_20261030_01';REMOTE=R/'current_remote_hessian_audit_20261030_01'
OUT=R/'global_finite_adjoint_check_20261030_02'
PAIRS=[(5,2,1),(7,4,1),(9,3,2),(11,4,3)]
EXTRA_SOURCES=[]
INCREMENT_CONTEXT=None


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True);start=time.time();meta=increment_metadata(INCREMENT_CONTEXT)
    for dependency in [BULK,FORCE,JFORCE,AUDIT,REMOTE]:
        while not (dependency/'summary.json').exists():
            if (dependency/'failure.json').exists():raise ValueError('Global adjoint prerequisite failed: '+str(dependency))
            if time.time()-start>7200:raise TimeoutError('Global adjoint prerequisite timed out')
            write_json_atomic(OUT/'status.json',dict(stage='waiting_current_linearization',dependency=dependency.name,pid=os.getpid(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));time.sleep(5)
        require_increment_identity(INCREMENT_CONTEXT,json.loads((dependency/'summary.json').read_text()))
    if not json.loads((REMOTE/'summary.json').read_text())['current_remote_hessian_checks_passed']:
        raise ValueError('Actual current remote Hessian check has not passed')
    sources=[Path(__file__).name,'finite_coupled_linearization.py','finite_constrained_correction.py','interface_body_operator.py',
        'finite_remote_constraints.py','finite_remote_increment.py','remote_reaction_hessian.py','candidate_contact_rows.py','material_force_remap.py','increment_configuration.py','increment_remote_configuration.py']+EXTRA_SOURCES
    contract=dict(candidate_sha256=digest(RUN/'candidate.npz'),source_sha256={f:digest(P/f) for f in sources},
        dependencies={str(d):dict(summary_sha256=digest(d/'summary.json'),contract_sha256=digest(d/'contract.json') if (d/'contract.json').exists() else None)
            for d in [BULK,FORCE,JFORCE,AUDIT,REMOTE]},**meta,FEM_field_labels=False)
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=contract:raise ValueError('Global linearization cache identity mismatch')
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in sources:z.write(P/f,f)
    if (OUT/'summary.json').exists():return
    data=np.load(RUN/'candidate.npz');meshes={b:np.load(R/('body_%d/mesh.npz'%b)) for b in range(1,5)}
    offset={};total=0
    for b in meshes:offset[b]=total;total+=meshes[b]['X'].size
    current=np.concatenate([data['body%d_u'%b].ravel() for b in meshes]);fixed=np.concatenate([meshes[b]['fixed_dofs']+offset[b] for b in meshes])
    bulk={b:sparse.load_npz(BULK/('body_%d/Ke_current.npz'%b)) for b in meshes}
    springs={b:sparse.load_npz(R/('body_%d/Ks.npz'%b)) for b in meshes};contact={}
    for cid,sb,tb in PAIRS:
        for a in [sb,tb]:
            for b in [sb,tb]:
                J=sparse.load_npz(JFORCE/('pair%d/body%d_body%d_Jphysical.npz'%(cid,a,b)))
                contact[(a,b)]=contact[(a,b)]+J if (a,b) in contact else J
    # Build the global multiplier-to-physical-force map with all current nodes.
    rr=[];cc=[];vv=[];column=0;lam=[];oldgeom=np.load(R/'nodal_bundle_initial_20261030/geometry.npz')
    for cid,sb,tb in PAIRS:
        pg=np.load(FORCE/('pair%d/physical_geometry.npz'%cid));ids=pg['node_ids']
        q,event=pair_material_forces(data,cid,ids,pg['original_inventory_ids'],oldgeom)
        lam.append(q.ravel())
        for b in [sb,tb]:
            B=sparse.load_npz(FORCE/('pair%d/body%d_Bphysical.npz'%(cid,b))).tocoo()
            rr.append(B.row+offset[b]);cc.append(B.col+column);vv.append(B.data)
        column+=q.size
    B=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(total,column)).tocsr();lam=np.concatenate(lam)
    force=B@lam
    fint=np.concatenate([np.load(BULK/('body_%d/internal_force.npz'%b))['internal_force_N'].ravel() for b in meshes])
    ks=sparse.block_diag([springs[b] for b in meshes],format='csr');residual=fint+ks@current-force
    boundary=np.load(P/'model_inputs/boundary_inputs.npz');remote_ids=np.searchsorted(meshes[3]['node_ids'],boundary['remote_node_ids'])
    Xr=boundary['remote_points'];xr=Xr+data['body3_u'][remote_ids]
    remote=RemoteConstraintConfiguration(INCREMENT_CONTEXT,boundary,meshes[3])
    jac=remote.jacobian(xr);local_dofs=(3*remote_ids[:,None]+np.arange(3)).ravel()
    C=sparse.coo_matrix((jac.ravel(),(np.repeat(np.arange(5),len(local_dofs)),np.tile(local_dofs+offset[3],5))),shape=(5,total)).tocsr()
    gauges=[];gauge_counts={}
    for b,mesh in meshes.items():
        n=mesh['X'].size
        if len(mesh['fixed_dofs']):continue
        initialC=sparse.load_npz(R/('body_%d/C.npz'%b));localG=retained_reference_gauge(mesh['X'],initialC).tocoo()
        G=sparse.coo_matrix((localG.data,(localG.row,localG.col+offset[b])),shape=(localG.shape[0],total)).tocsr()
        gauges.append(G);gauge_counts[str(b)]=G.shape[0]
    C=sparse.vstack([C,*gauges],format='csr');free=np.setdiff1d(np.arange(total),fixed)
    Cf=C[:,free];reaction=-np.linalg.solve((Cf@Cf.T).toarray(),np.asarray(Cf@residual[free]))
    equation=residual+C.T@reaction;errors=np.r_[remote.residual(xr),np.zeros(C.shape[0]-5)]
    L,Hc=remote.hessian(xr,reaction[:5]);Hlocal=L.T@Hc@L
    hi,hj=np.indices(Hlocal.shape);Hbody=sparse.coo_matrix((Hlocal.ravel(),(local_dofs[hi.ravel()],local_dofs[hj.ravel()])),shape=bulk[3].shape).tocsr()
    K,actual_offsets=assemble_coupled_physical_tangent(bulk,springs,contact,{3:Hbody})
    if actual_offsets!=offset:raise ValueError('Global body offset contract mismatch')
    sparse.save_npz(OUT/'Kcurrent.npz',K);sparse.save_npz(OUT/'Ccurrent.npz',C);sparse.save_npz(OUT/'Bphysical.npz',B)
    write_json_atomic(OUT/'status.json',dict(stage='factorizing_unsymmetric_global_KKT',pid=os.getpid(),DOFs=total,nnz=K.nnz,accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps,elapsed=time.time()-start))
    op=ConstrainedCorrection(K,C,fixed,factor_factory=PardisoFactor)
    du,dmu=op.solve(equation,errors);newton_error=op.linear_residual
    gu=np.zeros(total);gu[offset[3]+local_dofs[2]]=1.
    zu,ze=op.adjoint(gu);adjoint_error=op.adjoint_residual;gradient=B.T@zu
    rng=np.random.default_rng(41);dl=rng.normal(size=len(lam));dl/=np.linalg.norm(dl)
    dc=np.r_[np.zeros(5),rng.normal(size=C.shape[0]-5)*1e-3]
    direction,dual_direction=op.solve(-B@dl,-dc)
    forward=float(gu@direction);adjoint=float(gradient@dl+ze@dc)
    identity_error=abs(forward-adjoint)/max(abs(forward),abs(adjoint),1e-12)
    op.close()
    if identity_error>1e-7:raise ValueError('Actual frozen unsymmetric KKT adjoint identity failed')
    np.savez_compressed(OUT/'raw.npz',du_linear_unaccepted_mm=du,delta_reaction=dmu,current_reaction=reaction,
        displacement_objective_gradient=gu,objective_adjoint_u=zu,objective_adjoint_constraint=ze,
        objective_gradient_lambda_N=gradient,lambda_N=lam,load_direction=dl,constraint_direction=dc,
        linear_response_direction=direction,current_equation_N=equation,fixed_dofs=fixed,gauge_targets=C[5:]@current,**remote.candidate_state(xr))
    report=dict(stage='complete_frozen_linearization_only',DOFs=total,current_tangent_nnz=K.nnz,remote_constraints=5,
        retained_gauge_counts=gauge_counts,total_current_interface_points=len(lam)//3,newton_linear_residual=newton_error,
        adjoint_linear_residual=adjoint_error,adjoint_direction_identity_relative=identity_error,
        linear_max_displacement_change_mm=float(abs(du).max()),candidate_sha256=contract['candidate_sha256'],
        nonlinear_residual_after_update_verified=False,global_frozen_linearization_checked=True,**meta,accepted=False,
        native_MPC_KN_KT_path_certified=False,FEM_field_labels=False,elapsed=time.time()-start)
    write_json_atomic(OUT/'summary.json',report);write_json_atomic(OUT/'status.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps))
        write_json_atomic(OUT/'status.json',dict(stage='failed',pid=os.getpid(),accepted_steps=0 if INCREMENT_CONTEXT is None else INCREMENT_CONTEXT.accepted_steps));raise
