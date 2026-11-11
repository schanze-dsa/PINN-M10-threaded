"""Actual saved-field checks for four gates, not an all-path certification.

No constitutive, cone or dissipation flag is inferred from training loss. The
native, material-history integration, finite-MPC/EAS and event gates remain
separate. Every original material point and hashed bulk chunk is checked.
"""
from pathlib import Path
import json,re,hashlib
import numpy as np
from m10_saved_field_physics import constitutive_identity,cone_inequality,dissipation_inequality
from atomic_status import write_json_atomic


def audit_saved_field_gates(audit,candidate,report,material,bulk_shapes,output):
    audit,output=Path(audit),Path(output)
    if not {'E_MPa','nu','mu'}.issubset(material):raise ValueError('Explicit original material contract required')
    E,nu,mu=[material[k] for k in ['E_MPa','nu','mu']]
    output.mkdir(exist_ok=False);inputs=[];bodies=[];pairs=[]
    if sorted(v['body'] for v in report['bulk'])!=sorted(bulk_shapes):raise ValueError('All independent bulk bodies required')
    for b,shape in sorted(bulk_shapes.items()):
        count=int(shape[0]);hashfile=audit/('body_%d/chunk_hashes.json'%b);hashes=json.loads(hashfile.read_text());inputs.append(hashfile)
        done=0;chunks=[]
        for name,h in sorted(hashes.items()):
            m=re.fullmatch(r'chunk_(\d+)_(\d+)\.npz',name)
            if m is None:raise ValueError('Unexpected independent bulk chunk name')
            first,last=map(int,m.groups());file=hashfile.parent/name
            if first!=done or not first<last<=count or hashlib.sha256(file.read_bytes()).hexdigest()!=h:raise ValueError('Missing, overlapping or changed independent bulk chunk')
            with np.load(file,allow_pickle=False) as raw:
                F,e,s=[raw[k] for k in ['candidate_F','candidate_strain','stress_Cauchy_MPa']]
                if F.shape!=(last-first,*shape[1:]):raise ValueError('Bulk Gauss inventory differs from actual accepted material topology')
                value=constitutive_identity(F,e,s,E=E,nu=nu)
            chunks.append(dict(file=str(file),first=first,last=last,**value));inputs.append(file);done=last
        if done!=count:raise ValueError('Independent constitutive evidence does not cover every original element')
        bodies.append(dict(body=b,elements=done,passed=all(v['passed'] for v in chunks),chunks=chunks))
    keys=np.asarray(candidate['original_contact_keys']);original_pairs=sorted(set(map(int,keys[:,0])))
    contacts=report['contacts'];geometry=report['geometry']
    if sorted(v['pair'] for v in contacts)!=original_pairs or sorted(v['pair'] for v in geometry)!=original_pairs:raise ValueError('Every original contact pair required exactly once')
    for entry in contacts:
        cid=entry['pair'];rawfile=audit/('pair%d/contact_raw.npz'%cid);geomfile=audit/('current_geometry_audit/pair%d_raw.npz'%cid);inputs.extend([rawfile,geomfile])
        if entry.get('physics_evaluation_complete') is not True or entry.get('failures')!=0:raise ValueError('Complete independent contact evaluation required')
        row=next(v for v in geometry if v['pair']==cid)
        with np.load(rawfile,allow_pickle=False) as raw,np.load(geomfile,allow_pickle=False) as g:
            original=keys[keys[:,0]==cid,1]
            if not np.array_equal(original,g['source_node_ids']):raise ValueError('Geometry must retain every original material node')
            area=g['projected_area_mm2'];support=area>0;gap=g['gap_current_mm']
            if area.shape!=original.shape or not np.isfinite(area).all() or np.any(area<0) or gap.shape!=area.shape or not np.isfinite(gap[support]).all():raise ValueError('Unmodified complete finite supported geometry required')
            np.testing.assert_array_equal(raw['node_ids'],original[support])
            q=raw['coefficient_MPa'];cone=cone_inequality(q,mu=mu)
            dissip=dissipation_inequality(q,raw['slip'],raw['prior_elastic_local_mm'],raw['candidate_elastic_local_mm'],raw['plastic_increment_mm'],raw['physical_dissipation_MPa_mm'])
        pairs.append(dict(pair=cid,cone=cone,dissipation=dissip,current_geometry=dict(passed=row.get('integration_failures')==[],
            original_material_points=len(original),supported_material_points=int(support.sum()),history_events_resolved=False)))
    gates=dict(constitutive=all(v['passed'] for v in bodies),cone=all(v['cone']['passed'] for v in pairs),
        dissipation=all(v['dissipation']['passed'] for v in pairs),current_geometry=all(v['current_geometry']['passed'] for v in pairs))
    metric=output/'metrics.json';sources=[Path(__file__).resolve(),Path(__file__).resolve().parent/'m10_saved_field_physics.py']
    result=dict(stage='complete_saved_own_field_identity_checks',candidate_sha256=report['candidate_sha256'],history_parent_id=report.get('history_parent_id'),
        gates=gates,bodies=bodies,pairs=pairs,diagnostic_only=True,native_certification=False,physical_accepted=False,
        limitation='These four raw-field properties do not prove native pressure, update history, finite MPC/EAS equivalence, free boundary, balance or event closure',
        arithmetic_allowance='IEEE64 roundoff bounds only; no new physical error allowance',FEM_field_labels=False)
    write_json_atomic(metric,result);inputs.extend([metric,*sources]);hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    evidence={}
    for gate in gates:
        raw=[str(f) for f in inputs if (('/body_' in f.as_posix()) if gate=='constitutive' else ('/pair' in f.as_posix()))]
        evidence[gate]=[str(metric),*raw]
    return dict(gates=gates,evidence_by_gate=evidence,input_sha256=hashes,metrics_path=str(metric),diagnostic_only=True)
