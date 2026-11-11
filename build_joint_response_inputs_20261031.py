"""Join verified, candidate-identical current physics into joint-response inputs.

No solve, FEM response labels, event/history commit or acceptance is performed.
"""
from pathlib import Path
import json,hashlib,time,zipfile,traceback
import numpy as np
from scipy import sparse
from joint_kinematic_assembly import assemble_joint_kinematics
from atomic_status import write_json_atomic
from increment_configuration import increment_metadata,require_increment_identity

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
CAND=R/'nonlinear_physical_trial_20261030_01/candidate.npz'
GLOBAL=R/'rebalanced_global_finite_adjoint_20261031_01'
NORMAL=R/'rebalanced_normal_derivatives_20261031_01'
MATERIAL=P/'rebalanced_material_derivatives_20261030_01'
PHYSICAL=P/'rebalanced_physical_coupling_20261031_01/physical_force'
OUT=R/'joint_response_inputs_20261031_01'
INCREMENT_CONTEXT=None


def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def main():
    start=time.time();OUT.mkdir(exist_ok=True);sha=digest(CAND);meta=increment_metadata(INCREMENT_CONTEXT)
    deps=[GLOBAL/'summary.json',NORMAL/'summary.json',MATERIAL/'contract.json',PHYSICAL/'contract.json']
    for f in deps:
        v=json.loads(f.read_text());actual=v.get('candidate_sha256',v.get('input_sha256',{}).get(str(CAND)))
        require_increment_identity(INCREMENT_CONTEXT,v)
        if actual!=sha:raise ValueError('Candidate provenance mismatch '+str(f))
    sources=[Path(__file__).name,'joint_kinematic_assembly.py','frozen_joint_response.py','finite_constrained_correction.py','increment_configuration.py']
    used=[CAND,*deps];pairs=[];body_dofs={}
    for b in range(1,5):
        f=R/('body_%d/mesh.npz'%b);used.append(f);body_dofs[b]=np.load(f)['X'].size
    for cid,sb,tb in [(5,2,1),(7,4,1),(9,3,2),(11,4,3)]:
        nd=NORMAL/'thread' if cid==11 else NORMAL/('planar/pair%d'%cid)
        md=MATERIAL/('pair%d'%cid);fd=PHYSICAL/('pair%d'%cid)
        def load(f):used.append(f);return dict(np.load(f))
        normal=load(nd/'node_gap_area.npz');material=load(md/'material_slip.npz');physical=load(fd/'physical_geometry.npz')
        blocks={}
        for name,suffix,folder in [('normal_blocks','Jnormal',nd),('area_blocks','Jarea',nd),('slip_blocks','Jtangent',md)]:
            blocks[name]={}
            for b in [sb,tb]:
                f=folder/('body%d_%s.npz'%(b,suffix));used.append(f);blocks[name][b]=sparse.load_npz(f)
        pairs.append(dict(pair=cid,bodies=(sb,tb),normal=normal,material=material,physical_node_ids=physical['node_ids'],**blocks))
    H,h,keys,inventory=assemble_joint_kinematics(pairs,body_dofs)
    raw=load(GLOBAL/'raw.npz');candidate=load(CAND)
    u=np.concatenate([candidate['body%d_u'%b].ravel() for b in body_dofs])
    if raw['lambda_N'].shape!=(3*len(keys),) or H.shape!=(4*len(keys),len(u)):raise ValueError('Global response dimensions mismatch')
    B=sparse.load_npz(GLOBAL/'Bphysical.npz')
    if B.shape!=(len(u),3*len(keys)):raise ValueError('Current force column contract mismatch')
    used.append(GLOBAL/'Bphysical.npz')
    contract=dict(candidate_sha256=sha,input_sha256={str(f):digest(f) for f in used},source_sha256={f:digest(P/f) for f in sources},
        body_order=list(body_dofs),body_dofs=body_dofs,kinematic_layout=['gap_N','material_slip_2N','current_mass_N'],physical_constraints=5,retained_gauges=13,
        FEM_field_labels=False,**meta,nonlinear_acceptance=False)
    if (OUT/'contract.json').exists():
        if json.loads((OUT/'contract.json').read_text())!=json.loads(json.dumps(contract)):raise ValueError('Refuse mixed source/input joint cache')
        if (OUT/'summary.json').exists():return
    else:
        write_json_atomic(OUT/'contract.json',contract)
        with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in sources:z.write(P/f,f)
    sparse.save_npz(OUT/'Hcurrent.npz',H)
    np.savez_compressed(OUT/'base.npz',kinematics=h,contact_keys=keys,displacement=u,multipliers_N=raw['lambda_N'],reactions=raw['current_reaction'],fixed_dofs=raw['fixed_dofs'])
    write_json_atomic(OUT/'inventory.json',inventory)
    report=dict(stage='complete_joint_frozen_inputs',candidate_sha256=sha,supported_points=len(keys),original_inventory=sum(len(i['original_node_ids']) for i in inventory),
        new_support_events=sum(len(i['newly_supported_node_ids']) for i in inventory),DOFs=len(u),kinematic_rows=H.shape[0],kinematic_nnz=H.nnz,
        min_current_mass_mm2=float(h[3*len(keys):].min()),elapsed=time.time()-start,**meta,trained=False,
        history_events_resolved=False,nonlinear_acceptance=False,FEM_field_labels=False)
    write_json_atomic(OUT/'summary.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),accepted_steps=0));raise
