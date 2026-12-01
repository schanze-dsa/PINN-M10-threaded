"""Independent per-facet reference-force-frame diagnostic, no production edit.

Reintegrates both unchanged and alternative weak loads from the same own-law
coefficients. All overlap pieces and tiny support are retained. No acceptance,
training, native response fitting or force/moment correction occurs here.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from m10_release_paths import DATA_ROOT
import json,hashlib,zipfile,time
import numpy as np
from scipy import sparse
from surface_projection_geometry import SIGNS,nodal_contact_normals,_unit
from projected_overlap import integrate_quad_overlap
from native_force_frame_diagnostic import reference_tangent_current_normal
from check_m10_native_force_frame_20261110 import basis
from atomic_status import write_json_atomic
P=Path(__file__).resolve().parent
R=DATA_ROOT
OUT=R/'native_facet_force_frame_counterfactual_20261110_01'
PRIOR=R/'native_law_force_reaction_check_20261104_02'
OP=R/'accepted_configuration_build_20261104_01'


def face_basis(points,face,normals):
    out=[]
    for k,(_,v) in enumerate(SIGNS):
        d=(.25*SIGNS[:,0]*(1+v*SIGNS[:,1]))@points[face]
        n=normals[face[k]];t=_unit(d-n*(d@n));out.append([n,t,np.cross(n,t)])
    return np.asarray(out)


def main():
    OUT.mkdir(exist_ok=False);started=time.monotonic()
    cfgpath=R/'full15_fixed_configuration_20261103_01/selected_configuration.json';cfg=json.loads(cfgpath.read_text());cf=Path(cfg['selected']['candidate']);candidate=dict(np.load(cf))
    ndpath=P/'model_inputs/nodes.npz';nd=dict(np.load(ndpath));ids=nd['node_ids'];X=nd['coordinates_mm']
    meshes={b:dict(np.load(R/('body_%d/mesh.npz'%b))) for b in range(1,5)}
    files=[Path(__file__).resolve(),P/'native_force_frame_diagnostic.py',P/'projected_overlap.py',P/'surface_projection_geometry.py',
           P/'check_m10_native_force_frame_20261110.py',cf,cfgpath,ndpath,R/'native_law_force_reaction_check_20261104_03/summary.json']
    base={b:np.zeros(meshes[b]['X'].size) for b in meshes};alt={b:np.zeros_like(base[b]) for b in meshes};pairs=[]
    for cid,sblock,tblock,sb,tb in [(5,4,5,2,1),(7,6,7,4,1),(9,8,9,3,2),(11,10,11,4,3)]:
        lawfile=PRIOR/('pair%d_own_law.npz'%cid);raw=dict(np.load(lawfile));files.append(lawfile)
        originals={}
        for b in [sb,tb]:
            file=OP/('coupling/physical_force/pair%d/body%d_Bphysical.npz'%(cid,b));files.append(file)
            originals[b]=(sparse.load_npz(file)@raw['multipliers_N'].ravel()).reshape(-1,3);base[b]+=originals[b].ravel()
        if cid not in [9,11]:
            for b in [sb,tb]:alt[b]+=originals[b].ravel()
            continue
        sfpath=P/('model_inputs/element_block_%02d.npy'%sblock);tfpath=P/('model_inputs/element_block_%02d.npy'%tblock)
        gpath=OP/('prepared/anchor/current_geometry_audit/pair%d_raw.npz'%cid);files.extend([sfpath,tfpath,gpath])
        source,si=np.unique(np.load(sfpath)[:,5:9],return_inverse=True);sf=si.reshape(-1,4)
        target,ti=np.unique(np.load(tfpath)[:,5:9],return_inverse=True);tf=ti.reshape(-1,4)
        sbi=np.searchsorted(meshes[sb]['node_ids'],source);tbi=np.searchsorted(meshes[tb]['node_ids'],target)
        So=X[np.searchsorted(ids,source)];To=X[np.searchsorted(ids,target)];S=So+candidate['body%d_u'%sb][sbi];T=To+candidate['body%d_u'%tb][tbi]
        current=basis(S,sf);old=basis(So,sf);norm=current[:,0];nold=old[:,0];rays=_unit(norm[sf].sum(axis=1));geometry=dict(np.load(gpath));pieces=geometry['overlap_pieces']
        q=np.zeros((len(S),3));q[np.searchsorted(source,raw['node_ids'])]=raw['coefficient_MPa'];h=np.einsum('nk,nkj->nj',q,current)
        fs=np.zeros_like(S);ft=np.zeros_like(T);afs=np.zeros_like(S);aft=np.zeros_like(T);mass=np.zeros(len(S))
        frame_cache={};done=0
        for s,t,area in pieces:
            if area<=0:raise ValueError('Original recorded overlap must be positive; no filtering')
            s,t=int(s),int(t);f=sf[s];g=tf[t]
            if s not in frame_cache:
                cq=face_basis(S,f,norm);oq=face_basis(So,f,nold);aq=reference_tangent_current_normal(oq,norm[f])
                component=np.einsum('nj,nkj->nk',h[f],cq);frame_cache[s]=np.einsum('nk,nkj->nj',component,aq)
            _,m,meta=integrate_quad_overlap(S[f],T[g],rays[s],norm[f],order=6,material_matrices=True)
            if not meta['points']:raise ValueError('Recorded positive physical overlap disappeared')
            Wss,Wst=meta['source_material_matrix'],meta['target_material_matrix'];ha=frame_cache[s]
            np.add.at(fs,f,-Wss@h[f]);np.add.at(ft,g,Wst.T@h[f]);np.add.at(afs,f,-Wss@ha);np.add.at(aft,g,Wst.T@ha);np.add.at(mass,f,m);done+=1
            if done%256==0:write_json_atomic(OUT/'status.json',dict(stage='read_only_facet_frame_reintegration',pair=cid,done=done,total=len(pieces),elapsed=time.monotonic()-started,training=False))
        comparisons=[]
        for b,bi,own,new in [(sb,sbi,fs,afs),(tb,tbi,ft,aft)]:
            field=np.zeros_like(meshes[b]['X']);field[bi]=own;alternative=np.zeros_like(field);alternative[bi]=new
            check=float(np.linalg.norm(field-originals[b])/max(np.linalg.norm(originals[b]),1.e-30));comparisons.append(dict(body=b,unchanged_kernel_relative_reproduction=check))
            np.savez_compressed(OUT/('pair%d_body%d.npz'%(cid,b)),node_ids=meshes[b]['node_ids'],unchanged_reintegrated_force_N=field,original_operator_force_N=originals[b],alternative_per_facet_force_N=alternative)
            if check>1.e-7:raise ValueError('Independent per-facet integrals do not reproduce the unchanged physical map')
            alt[b]+=alternative.ravel()
        massdiff=float(np.linalg.norm(mass[np.searchsorted(source,raw['node_ids'])]-raw['mass'])/np.linalg.norm(raw['mass']))
        pairs.append(dict(pair=cid,overlap_pieces=done,rows=len(raw['node_ids']),unchanged_mass_relative_difference=massdiff,body_reproduction=comparisons))
    reports=[]
    for b in meshes:
        file=PRIOR/('body%d_raw.npz'%b);files.append(file);raw=dict(np.load(file));native=raw['native_contact_force_N'];own=base[b].reshape(-1,3);alternative=alt[b].reshape(-1,3)
        np.testing.assert_allclose(own,raw['own_law_contact_force_N'],rtol=1.e-13,atol=1.e-13)
        rel=float(np.linalg.norm(alternative-native)/np.linalg.norm(native))
        reports.append(dict(body=b,original_relative_difference=float(np.linalg.norm(own-native)/np.linalg.norm(native)),alternative_per_facet_frame_relative=rel,passed_original_1e6=rel<=1.e-6))
        np.savez_compressed(OUT/('body%d_raw.npz'%b),node_ids=raw['node_ids'],native_RHS_N=native,original_own_RHS_N=own,alternative_frame_RHS_N=alternative)
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.suffix=='.py':z.write(f,f.name)
    result=dict(stage='complete_read_only_per_facet_force_frame_diagnostic',candidate_sha256=cfg['selected']['candidate_sha256'],pairs=pairs,bodies=reports,input_sha256=hashes,
        physical_acceptance_enabled=False,training=False,FEM_field_labels=False,production_kernel_changed=False,native_history_certified=False,elapsed=time.monotonic()-started)
    write_json_atomic(OUT/'summary.json',result);print(json.dumps({k:result[k] for k in ['stage','pairs','bodies','elapsed']},indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        OUT.mkdir(exist_ok=True);write_json_atomic(OUT/'failure.json',dict(error=traceback.format_exc(),training=False,physical_accepted=False));raise
