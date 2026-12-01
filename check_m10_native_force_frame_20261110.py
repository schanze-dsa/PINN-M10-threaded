"""Read-only M10 old-tangent/current-normal force-frame counterfactual.

Preserve every source row and raw native moment. This is NOT force prediction,
field supervision, a candidate correction, or a native history certificate.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from m10_release_paths import DATA_ROOT
import json,hashlib,zipfile
import numpy as np
from scipy import sparse
from surface_projection_geometry import SIGNS,nodal_contact_normals
from native_force_frame_diagnostic import reference_tangent_current_normal,convert_force_coefficients
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
R=DATA_ROOT
OUT=R/'native_force_frame_counterfactual_20261110_01'
PRIOR=R/'native_law_force_reaction_check_20261104_02'
OP=R/'accepted_configuration_build_20261104_01'


def basis(vertices,faces):
    n=nodal_contact_normals(vertices,faces);out=[]
    for node in range(len(vertices)):
        f,k=np.argwhere(faces==node)[0];_,v=SIGNS[k];d=(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]))@vertices[faces[f]]
        t=d-n[node]*np.dot(d,n[node]);t=t/np.linalg.norm(t);out.append([n[node],t,np.cross(n[node],t)])
    return np.asarray(out)


def main():
    OUT.mkdir(exist_ok=False)
    cfgpath=R/'full15_fixed_configuration_20261103_01/selected_configuration.json';cfg=json.loads(cfgpath.read_text());cf=Path(cfg['selected']['candidate']);candidate=dict(np.load(cf))
    ndpath=P/'model_inputs/nodes.npz';nd=dict(np.load(ndpath));ids=nd['node_ids'];X=nd['coordinates_mm']
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    files=[Path(__file__).resolve(),P/'native_force_frame_diagnostic.py',P/'surface_projection_geometry.py',cf,cfgpath,ndpath,
        R/'native_law_force_reaction_check_20261104_03/summary.json']
    force={b:np.zeros(meshes[b]['X'].size) for b in meshes};original={b:np.zeros_like(force[b]) for b in meshes}
    pairs=[]
    for cid,block,sb,tb in [(5,4,2,1),(7,6,4,1),(9,8,3,2),(11,10,4,3)]:
        facefile=P/('model_inputs/element_block_%02d.npy'%block);lawfile=PRIOR/('pair%d_own_law.npz'%cid)
        files.extend([facefile,lawfile]);raw=dict(np.load(lawfile));conn=np.load(facefile)[:,5:9];sn,inv=np.unique(conn,return_inverse=True);faces=inv.reshape(conn.shape)
        ix=np.searchsorted(ids,sn);u=candidate['body%d_u'%sb][np.searchsorted(meshes[sb]['node_ids'],sn)]
        old=basis(X[ix],faces);current=basis(X[ix]+u,faces);supported=np.searchsorted(sn,raw['node_ids'])
        np.testing.assert_array_equal(sn[supported],raw['node_ids'])
        old,current=old[supported],current[supported]
        alternative=reference_tangent_current_normal(old,current[:,0])
        lam=raw['multipliers_N'];converted=convert_force_coefficients(lam,alternative,current)
        # Diagnostic basis conversion preserves all normal entries and the
        # tangential norm; this is not pressure/cone clipping or equilibrium repair.
        np.testing.assert_allclose(converted[:,0],lam[:,0],rtol=1.e-12,atol=1.e-15)
        np.testing.assert_allclose(np.linalg.norm(converted[:,1:],axis=1),np.linalg.norm(lam[:,1:],axis=1),rtol=1.e-10,atol=1.e-14)
        for b in [sb,tb]:
            file=OP/('coupling/physical_force/pair%d/body%d_Bphysical.npz'%(cid,b));files.append(file);B=sparse.load_npz(file)
            force[b]+=B@converted.ravel();original[b]+=B@lam.ravel()
        np.savez_compressed(OUT/('pair%d_diagnostic_only.npz'%cid),node_ids=raw['node_ids'],unmodified_law_multipliers_N=lam,
            reference_basis=old,current_material_basis=current,alternative_force_basis=alternative,diagnostic_current_chart_coefficients_N=converted)
        pairs.append(dict(pair=cid,all_supported_rows=len(lam),maximum_tangent_basis_angle_rad=float(np.arccos(np.clip(np.einsum('ni,ni->n',current[:,1],alternative[:,1]),-1,1)).max())))
    reports=[]
    for b in meshes:
        file=PRIOR/('body%d_raw.npz'%b);files.append(file);raw=dict(np.load(file));native=raw['native_contact_force_N'];own=original[b].reshape(-1,3);alternative=force[b].reshape(-1,3)
        np.testing.assert_allclose(own,raw['own_law_contact_force_N'],rtol=1.e-13,atol=1.e-13)
        difference=alternative-native;rel=float(np.linalg.norm(difference)/np.linalg.norm(native))
        np.savez_compressed(OUT/('body%d_raw.npz'%b),node_ids=raw['node_ids'],native_RHS_N=native,original_own_RHS_N=own,alternative_frame_RHS_N=alternative,difference_N=difference)
        reports.append(dict(body=b,original_relative_difference=float(np.linalg.norm(own-native)/np.linalg.norm(native)),
            alternative_frame_relative_difference=rel,maximum_absolute_difference_N=float(abs(difference).max()),passed_original_1e6=rel<=1.e-6))
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.suffix=='.py':z.write(f,f.name)
    result=dict(stage='complete_read_only_force_frame_counterfactual',candidate_sha256=cfg['selected']['candidate_sha256'],pairs=pairs,bodies=reports,input_sha256=hashes,
        frozen_relative_threshold=1.e-6,all_bodies_passed=all(v['passed_original_1e6'] for v in reports),
        physical_acceptance_enabled=False,training=False,FEM_field_labels=False,native_history_certified=False,production_kernel_changed=False,
        limitation='One old own-prescribed field and one alternative force-frame hypothesis only; coefficients are diagnostic basis conversions, never submitted as candidates')
    write_json_atomic(OUT/'summary.json',result);print(json.dumps({k:result[k] for k in ['stage','pairs','bodies','all_bodies_passed']},indent=2))


if __name__=='__main__':main()
