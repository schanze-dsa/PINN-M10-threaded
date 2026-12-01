"""Verify source/target tangential work on every retained real pair-7 support."""
import argparse
from copy import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
from scipy import sparse

from atomic_status import write_json_atomic
from diagnose_normal_friction_20261112 import AFTER, R, digest, read_pair
from increment_contact_replay import replay_contact
from increment_configuration import configuration_coordinates
from run_update66_contact_corrector_20261111 import PROJECT, inputs


WORK = None


def local_virtual_work(material,xs,xt,lam,vs,vt,frames=None,force=None):
    """Compare weak nodal work to separately integrated fixed-frame B−A motion."""
    import tensorflow as tf
    from recorded_material_complex import values as material_values
    from recorded_weak_traction import RecordedWeakTraction
    from weak_traction_complex import values as weak_values

    if frames is None:
        _,_,basis = material_values(material,xs[None],xt[None],return_frames=True)
        frames = basis['current'][0]
    if force is None:
        op = RecordedWeakTraction(xs,material.faces,xt,material.targets,material.pairs,
            order=6,output_nodes=material.nodes)
        force = weak_values(op,xs[None],xt[None],lam[None])[0][0]
    # The virtual directions do not update the current quadrature or frame.
    # Reuse the independent material integral with a prescribed displacement
    # difference and identical old/current frames to extract that integral.
    virtual = copy(material)
    virtual.old_source = tf.constant(xs-vs,tf.float64)
    virtual.old_target = tf.constant(xt-vt,tf.float64)
    virtual.old_basis = tf.constant(frames,tf.float64)
    slip = material_values(virtual,xs[None],xt[None])[0][0]
    nodal = float(np.sum(force[:len(xs)]*vs)+np.sum(force[len(xs):]*vt))
    quadrature = float(np.sum(lam[:,1:]*slip))
    action = np.einsum('ni,nij->j',lam[:,1:],frames)
    return force,slip,nodal,quadrature,action


def initialize(data):
    global WORK
    WORK = data
    import build_current_material_projection_20261030 as stars
    stars.init(data)


def calculate(i):
    import build_current_material_projection_20261030 as stars
    from recorded_material_complex import values as material_values
    from recorded_weak_traction import RecordedWeakTraction
    from weak_traction_complex import values as weak_values

    w = WORK
    material,xs,xt,sn,tn,_,_ = stars.local_problem(i)
    slide,mass,basis = material_values(material,xs[None],xt[None],return_frames=True)
    original = w['contact']
    np.testing.assert_allclose(mass[0,0],original['mass'][i],rtol=1e-9,atol=1e-18)
    np.testing.assert_allclose(slide[0,0],original['slip'][i],rtol=1e-9,atol=1e-13)
    np.testing.assert_allclose(basis['current'][0,0],original['current_tangent_frame'][i],atol=1e-12)
    rawfile = w['rawfolder']/f'row_{i:05}.npz'
    if digest(rawfile)!=w['row_hashes'][rawfile.name]:
        raise ValueError('Saved physical row changed')
    op = RecordedWeakTraction(xs,material.faces,xt,material.targets,material.pairs,order=6,output_nodes=material.nodes)
    lam = w['multipliers'][i:i+1]
    tangential = lam.copy()
    tangential[:,0] = 0.
    returned = np.column_stack([np.zeros(1),original['mass'][i:i+1,None]*original['law_MPa'][i:i+1]])
    forces,_ = weak_values(op,np.broadcast_to(xs,(3,*xs.shape)),np.broadcast_to(xt,(3,*xt.shape)),
        np.stack([lam,tangential,returned]))
    with np.load(rawfile) as saved:
        np.testing.assert_array_equal(saved['node_id'],original['node_ids'][i])
        np.testing.assert_allclose(forces[0],saved['force'],rtol=1e-11,atol=1e-14)
        dofs4,dofs1 = saved['dofs4'],saved['dofs1']
    checks = []
    work_actual = []
    for force,load in zip(forces[1:],(tangential,returned)):
        for vs,vt in ((w['virtual'][sn],w['virtual'][tn]),
                      (np.zeros_like(xs),np.broadcast_to(w['translation'],xt.shape))):
            _,slip,a,b,action = local_virtual_work(material,xs,xt,load,vs,vt,basis['current'][0],force)
            work_scale = np.linalg.norm(force)*np.linalg.norm(np.r_[vs,vt])
            action_error = max(np.linalg.norm(force[:len(xs)].sum(0)+action),
                np.linalg.norm(force[len(xs):].sum(0)-action))
            checks.append([abs(a-b)/max(work_scale,1e-25),action_error/max(np.linalg.norm(action),1e-25)])
        actual_s = xs-w['X0'][sn]
        actual_t = xt-w['X0'][tn]
        _,slip,a,b,_ = local_virtual_work(material,xs,xt,load,actual_s,actual_t,basis['current'][0],force)
        full_work = float(np.sum(load[:,1:]*slide[0]))
        frame_term = float(np.sum(load[:,1:]*(slide[0]-slip)))
        work_actual.append([a,b,full_work,frame_term])
    return dict(index=i, node=int(original['node_ids'][i]), checks=np.array(checks), work=np.array(work_actual),
        dofs4=dofs4,dofs1=dofs1,actual4=forces[1,:len(xs)].ravel(),actual1=forces[1,len(xs):].ravel(),
        return4=forces[2,:len(xs)].ravel(),return1=forces[2,len(xs):].ravel())


def main(out):
    context,_,_,_,_ = inputs()
    file = AFTER/'candidate.npz'
    original = json.loads((AFTER/'summary.json').read_text())
    if digest(file)!=original['candidate_sha256']:
        raise ValueError('The corrected independent field changed')
    with np.load(file) as raw:
        candidate = dict(raw)
    with np.load(PROJECT/'model_inputs/nodes.npz') as nodes:
        ids,reference = nodes['node_ids'],nodes['coordinates_mm']
    meshes = {}
    for b in context.body_ids:
        with np.load(R/f'body_{b}/mesh.npz') as mesh:
            meshes[b] = dict(mesh)
    X0,X = configuration_coordinates(ids,reference,meshes,candidate,context)
    sf,tf = (np.searchsorted(ids,np.load(PROJECT/'model_inputs'/f'element_block_{n:02}.npy')[:,5:9]) for n in (6,7))
    with np.load(AFTER/'current_geometry_audit/pair7_raw.npz') as raw:
        geometry = dict(raw)
    inventory = np.unique(sf)
    np.testing.assert_array_equal(ids[inventory],geometry['source_node_ids'])
    nodes = inventory[geometry['projected_area_mm2']>0]
    pieces = {i:[] for i in range(len(sf))}
    for s,t,a in geometry['overlap_pieces']:
        if a>0.:
            pieces[int(s)].append(int(t))
    adj = {int(node):[] for node in inventory}
    for i,face in enumerate(sf):
        for node in face:
            adj[int(node)].append(i)
    contact,controls = read_pair(AFTER,7)
    lam = geometry['multipliers_N']
    np.testing.assert_array_equal(ids[nodes],contact['node_ids'])
    replay = replay_contact(contact['coefficient_MPa'],contact['gap'],contact['slip'],
        contact['prior_elastic_local_mm'],**controls,normal_multiplier_history=contact['normal_multiplier_history_MPa'])
    for key in ('law_MPa','physical_dissipation_MPa_mm','return_map_dissipation_MPa_mm'):
        np.testing.assert_allclose(replay[key],contact[key],rtol=1e-12,atol=1e-14)
    bi = {b:{int(v):i for i,v in enumerate(np.searchsorted(ids,meshes[b]['node_ids']))} for b in (1,4)}
    rawfolder = AFTER/'pair7'
    row_hashes = json.loads((rawfolder/'row_hashes.json').read_text())
    data = dict(X=X,X0=X0,ids=ids,sf=sf,tf=tf,nodes=nodes,pieces=pieces,adj=adj,bi=bi,
        source_body=4,target_body=1,contact=contact,multipliers=lam,rawfolder=rawfolder,row_hashes=row_hashes,
        virtual=np.random.default_rng(6417).normal(0.,.002,size=X.shape),translation=np.array([.002,-.001,.0007]))
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    with mp.get_context('spawn').Pool(4,initializer=initialize,initargs=(data,)) as pool:
        results = []
        for row in pool.imap(calculate,range(len(nodes)),chunksize=4):
            results.append(row)
            if len(results)%32==0 or len(results)==len(nodes):
                write_json_atomic(out/'status.json',dict(stage='verifying_pair7_virtual_work',rows=len(results),
                    total=len(nodes),elapsed_s=time.monotonic()-start,accepted_steps=0))
    checks = np.stack([row['checks'] for row in results])
    work = np.stack([row['work'] for row in results])
    errors = {}
    nodal = {}
    for b in (1,4):
        a = np.zeros(meshes[b]['X'].size)
        t = a.copy()
        for row in results:
            np.add.at(a,row[f'dofs{b}'],row[f'actual{b}'])
            np.add.at(t,row[f'dofs{b}'],row[f'return{b}'])
        nodal[f'body{b}_actual_N'] = a
        nodal[f'body{b}_return_N'] = t
        matrix = sparse.load_npz(R/'update66_contact_corrector_20261111_01/update66_operator'/
            f'coupling/physical_force/pair7/body{b}_Bphysical.npz')
        pure = lam.copy(); pure[:,0] = 0.
        frozen = matrix@pure.ravel()
        errors[str(b)] = dict(relative_frozen_geometry_difference=float(np.linalg.norm(frozen-a)/np.linalg.norm(a)),
            vector_alignment=float(frozen@a/(np.linalg.norm(frozen)*np.linalg.norm(a))))
    np.savez_compressed(out/'raw_virtual_work.npz',node_ids=ids[nodes],checks=checks,actual_increment_work=work,
        D_actual=replay['physical_dissipation_MPa_mm'],D_return=replay['return_map_dissipation_MPa_mm'],**nodal)
    context.verify_parent_unchanged()
    write_json_atomic(out/'summary.json',dict(stage='complete_pair7_mapping_check',source_A_body=4,target_B_body=1,
        supports=len(nodes),untouched_candidate_sha256=digest(file),maximum_virtual_work_normalized_error=float(checks[:,:,0].max()),
        maximum_action_reaction_relative_error=float(checks[:,:,1].max()),
        physical_increment_work_with_frame_term_closure_N_mm=float(np.max(abs(work[:,:,0]+work[:,:,3]-work[:,:,2]))),
        frozen_geometry_mapping_comparison=errors,elapsed_s=time.monotonic()-start,
        original_map_modified=False,native_full_path_certified=False,accepted_steps=0,physical_accepted=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
