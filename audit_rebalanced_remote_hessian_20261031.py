"""Current 576-node remote reaction-Hessian check at the rebalanced state."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,time,hashlib,traceback
import numpy as np
from scipy import sparse
from finite_remote_constraints import remote_jacobian,finite_remote_residual
from remote_reaction_hessian import weighted_remote_hessian_factors
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata,load_angle_deg,require_increment_identity
from increment_remote_configuration import RemoteConstraintConfiguration

from m10_release_paths import DATA_ROOT
P=Path(__file__).resolve().parent;R=DATA_ROOT
RUN=R/'nonlinear_physical_trial_20261030_01';BULK=R/'rebalanced_bulk_tangents_20261031_01'
FORCE=P/'rebalanced_physical_coupling_20261031_01';OUT=R/'rebalanced_remote_hessian_audit_20261031_01'
INCREMENT_CONTEXT=None


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False);start=time.time();candidate=digest(RUN/'candidate.npz')
    meta=increment_metadata(INCREMENT_CONTEXT)
    require_increment_identity(INCREMENT_CONTEXT,json.loads((BULK/'contract.json').read_text()))
    require_increment_identity(INCREMENT_CONTEXT,json.loads((FORCE/'summary.json').read_text()))
    if json.loads((BULK/'status.json').read_text())['stage']!='complete':raise ValueError('Bulk not complete')
    if json.loads((BULK/'contract.json').read_text())['candidate_sha256']!=candidate:raise ValueError('Bulk candidate mismatch')
    if json.loads((FORCE/'summary.json').read_text())['candidate_sha256']!=candidate:raise ValueError('Physical coupling candidate mismatch')
    if max(v['relative_difference'] for v in json.loads((FORCE/'physical_force_replay_audit.json').read_text())['checks'])>1e-8:raise ValueError('Physical force replay has not passed')
    data=np.load(RUN/'candidate.npz');boundary=np.load(P/'model_inputs/boundary_inputs.npz');mesh=np.load(R/'body_3/mesh.npz');u=data['body3_u']
    ids=np.searchsorted(mesh['node_ids'],boundary['remote_node_ids']);X=boundary['remote_points'];x=X+u[ids];pilot=boundary['pilot_point']
    remote=RemoteConstraintConfiguration(INCREMENT_CONTEXT,boundary,mesh);weights=remote.weights
    jac=remote.jacobian(x);dofs=(3*ids[:,None]+np.arange(3)).ravel()
    C=sparse.coo_matrix((jac.ravel(),(np.repeat(np.arange(5),len(dofs)),np.tile(dofs,5))),shape=(5,u.size)).tocsr()
    fint=np.load(BULK/'body_3/internal_force.npz')['internal_force_N'].ravel();force=np.load(RUN/'raw_physical_audit.npz')['body3_contact_force_N']
    residual=fint+sparse.load_npz(R/'body_3/Ks.npz')@u.ravel()-force
    eta=-np.linalg.solve((C@C.T).toarray(),np.asarray(C@residual));L,H=remote.hessian(x,eta)
    controls=[];raw={}
    for seed in [37,79]:
        d=np.random.default_rng(seed).normal(size=x.shape);d/=np.linalg.norm(d);pred=L.T@(H@(L@d.ravel()))
        for h in [.01,.003,.001]:
            fd=(remote.jacobian(x+h*d).T@eta-remote.jacobian(x-h*d).T@eta)/(2*h)
            error=float(np.linalg.norm(pred-fd)/max(np.linalg.norm(fd),1e-20));controls.append(dict(seed=seed,step_mm=h,relative_hessian_direction_error=error));raw['fd_%d_%g'%(seed,h)]=fd
        raw['direction_%d'%seed]=d;raw['prediction_%d'%seed]=pred
    passed=all(c['relative_hessian_direction_error']<=1e-6 for c in controls)
    result=dict(stage='complete',candidate_sha256=candidate,remote_nodes=len(X),controls=controls,current_remote_hessian_checks_passed=passed,
        native_MPC_path_equivalence_certified=False,**meta,accepted=False,FEM_field_labels=False,elapsed=time.time()-start,
        source_sha256={f:digest(P/f) for f in [Path(__file__).name,'finite_remote_constraints.py','finite_remote_increment.py','remote_reaction_hessian.py','increment_configuration.py','increment_remote_configuration.py']})
    np.savez_compressed(OUT/'raw.npz',Lcov=L,Hcovariance=H,reaction=eta,reference=remote.reference,current=x,weights=weights,pilot=pilot,jacobian=jac,**remote.candidate_state(x),**raw)
    (OUT/'source.py').write_bytes(Path(__file__).read_bytes());write_json_atomic(OUT/'summary.json',result);write_json_atomic(OUT/'status.json',result)
    print(json.dumps(result,indent=2),flush=True)
    if not passed:raise ValueError('Current remote Hessian direction check failed')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0));raise
