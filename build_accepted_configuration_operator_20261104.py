"""Serial, same-parent current M10 operator construction; no optimizer search.

Every numerical builder reads the real accepted state and actual target angle.
This is assembly/verification, not loading, acceptance or full15deg training.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='16'
import argparse,ast,hashlib,json,subprocess,time,traceback,zipfile
from atomic_status import write_json_atomic

P=Path(__file__).resolve().parent
from m10_release_paths import DATA_ROOT
R=DATA_ROOT
STAGES=['prepare','bulk','material','physical','physical_tangent','normal','remote','global','joint']


def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def context(args):
    from increment_state_store import IncrementStateStore
    from increment_audit_context import IncrementAuditContext
    store=IncrementStateStore(args.store,json.loads((args.store/'contract.json').read_text()))
    identity=json.loads((args.audit/'contract.json').read_text())
    return IncrementAuditContext(store,args.target,identity)


def local_source_closure(entry):
    pending=[entry];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        file=P/name
        if not file.is_file():continue
        seen.add(name)
        for node in ast.walk(ast.parse(file.read_text(encoding='utf-8-sig'))):
            modules=[]
            if isinstance(node,ast.Import):modules=[v.name for v in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:modules=[node.module]
            for module in modules:
                local=module.split('.')[0]+'.py'
                if (P/local).is_file():pending.append(local)
    return sorted(seen)


def physical_replay(args,ctx):
    import numpy as np
    from scipy import sparse
    from candidate_contact_rows import pair_material_forces
    from increment_configuration import increment_metadata
    anchor=args.root/'prepared/anchor';physical=args.root/'coupling/physical_force'
    candidate=dict(np.load(anchor/'candidate.npz'));raw=np.load(anchor/'raw_physical_audit.npz')
    forces={b:np.zeros(candidate['body%d_u'%b].size) for b in ctx.body_ids}
    for cid,sb,tb in [(5,2,1),(7,4,1),(9,3,2),(11,4,3)]:
        g=np.load(physical/('pair%d/physical_geometry.npz'%cid))
        force,event=pair_material_forces(candidate,cid,g['node_ids'],g['original_inventory_ids'])
        if event['new_supported_keys']:raise ValueError('Candidate support differs from its independent nonlinear replay')
        for b in [sb,tb]:forces[b]+=sparse.load_npz(physical/('pair%d/body%d_Bphysical.npz'%(cid,b)))@force.ravel()
    checks=[]
    for b,f in forces.items():
        expected=raw['body%d_contact_force_N'%b]
        error=float(np.linalg.norm(f-expected)/max(np.linalg.norm(expected),1.e-20))
        if error>1.e-8:raise ValueError('Current physical force differs from saved independent replay: body '+str(b))
        checks.append(dict(body=b,relative_difference=error))
    write_json_atomic(args.root/'coupling/physical_force_replay_audit.json',dict(checks=checks,candidate_sha256=args.candidate_sha,**increment_metadata(ctx)))
    return checks


def run_stage(args):
    import numpy as np
    from increment_configuration import increment_metadata
    ctx=context(args);meta=increment_metadata(ctx);root=args.root;anchor=root/'prepared/anchor'
    bulk=root/'bulk';material=root/'material';coupling=root/'coupling';physical=coupling/'physical_force';tangent=coupling/'coordinate_tangent'
    normal=root/'normal';remote=root/'remote';global_dir=root/'global';joint=root/'joint'
    if args.stage=='prepare':
        from prepare_increment_anchor import prepare_increment_anchor
        prepare_increment_anchor(args.audit,root/'prepared',ctx,expected_candidate_sha256=args.candidate_sha)
    elif args.stage=='bulk':
        from assemble_audited_bulk_tangent import build_from_audit
        build_from_audit(args.audit,bulk,R,P,increment_context=ctx)
    elif args.stage=='material':
        import build_current_material_projection_20261030 as b
        b.RUN=anchor;b.OUT=material;b.INCREMENT_CONTEXT=ctx;b.main()
    elif args.stage=='physical':
        import build_current_weak_physical_force_20261030 as b
        coupling.mkdir(exist_ok=True);b.RUN=anchor;b.OUT=physical;b.INCREMENT_CONTEXT=ctx
        b.FORCE_MATRIX_BACKEND='checked_numpy';b.main();physical_replay(args,ctx)
    elif args.stage=='physical_tangent':
        import build_current_physical_tangent_20261030 as b
        b.RUN=anchor;b.PHYSICAL=physical;b.OUT=tangent;b.INCREMENT_CONTEXT=ctx;b.main()
        checks=physical_replay(args,ctx)
        write_json_atomic(coupling/'summary.json',dict(stage='complete_current_physical_coupling',candidate_sha256=args.candidate_sha,
            physical_force_replay=checks,**meta,FEM_field_labels=False,full15deg_ready=False))
    elif args.stage=='normal':
        import build_corrected_planar_normals_20261030 as planes
        import build_corrected_thread_normal_20261030 as thread
        normal.mkdir(exist_ok=True)
        planes.RUN=anchor;planes.OUT=normal/'planar';planes.INCREMENT_CONTEXT=ctx;planes.main()
        thread.RUN=anchor;thread.GEOMETRY=anchor/'current_geometry_audit';thread.OUT=normal/'thread';thread.INCREMENT_CONTEXT=ctx;thread.main()
        a=json.loads((planes.OUT/'summary.json').read_text());b=json.loads((thread.OUT/'summary.json').read_text())
        count=sum(v['rows'] for v in a['pairs'])+b['nodes']
        if count!=len(np.load(anchor/'candidate.npz')['contact_keys']):raise ValueError('Current normal inventory differs')
        write_json_atomic(normal/'summary.json',dict(stage='complete',candidate_sha256=args.candidate_sha,current_supported_nodes=count,
            **meta,history_events_resolved=False,FEM_field_labels=False))
    elif args.stage=='remote':
        import audit_rebalanced_remote_hessian_20261031 as b
        b.RUN=anchor;b.BULK=bulk;b.FORCE=coupling;b.OUT=remote;b.INCREMENT_CONTEXT=ctx;b.main()
    elif args.stage=='global':
        import check_global_finite_adjoint_20261030 as b
        b.RUN=anchor;b.BULK=bulk;b.FORCE=physical;b.JFORCE=tangent;b.AUDIT=coupling;b.REMOTE=remote;b.OUT=global_dir;b.INCREMENT_CONTEXT=ctx;b.main()
    elif args.stage=='joint':
        import build_joint_response_inputs_20261031 as b
        b.CAND=anchor/'candidate.npz';b.GLOBAL=global_dir;b.NORMAL=normal;b.MATERIAL=material;b.PHYSICAL=physical;b.OUT=joint;b.INCREMENT_CONTEXT=ctx;b.main()
        controls=json.loads((args.audit/'current_controls.json').read_text())
        prediction=json.loads((P/'own_full_pair_controls_20261031_01/predictions_before_native_table_read.json').read_text())
        for row in prediction['predictions']:
            c=controls[str(row['pair'])];row.update(current_KN=c['kn'],current_KT_lower=c['kt_lower'],own_SLTO=c['slto'])
        prediction.update(candidate_sha256=args.candidate_sha,source_current_controls_sha256=digest(args.audit/'current_controls.json'),
            **meta,FEM_field_labels=False,native_full_path_verified=False)
        write_json_atomic(root/'controls.json',prediction)
    else:raise ValueError('Unknown construction stage')
    ctx.verify_parent_unchanged()


def pipeline(args):
    from increment_configuration import increment_metadata
    ctx=context(args);meta=increment_metadata(ctx);args.root.mkdir(exist_ok=False);watch=args.root/'pipeline';watch.mkdir();start=time.time()
    sources=local_source_closure(Path(__file__).name);hashes={f:digest(P/f) for f in sources}
    write_json_atomic(watch/'contract.json',dict(source_sha256=hashes,audited_source=str(args.audit),candidate_sha256=args.candidate_sha,
        stages=STAGES,configuration_search_closed=True,**meta,FEM_field_labels=False,full15deg_ready=False))
    with zipfile.ZipFile(watch/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sources:z.write(P/f,f)
    for stage in STAGES:
        ctx.verify_parent_unchanged()
        if digest(args.audit/'candidate.npz')!=args.candidate_sha or any(digest(P/f)!=h for f,h in hashes.items()):raise ValueError('Immutable candidate or source changed during construction')
        command=[os.sys.executable,'-X','utf8',str(Path(__file__)), '--root',str(args.root),'--audit',str(args.audit),'--store',str(args.store),
            '--target',str(args.target),'--candidate-sha',args.candidate_sha,'--stage',stage]
        with (watch/(stage+'.stdout.log')).open('x') as out,(watch/(stage+'.stderr.log')).open('x') as err:
            child=subprocess.Popen(command,cwd=P,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write_json_atomic(watch/'status.json',dict(stage='running_'+stage,pid=os.getpid(),child_pid=child.pid,elapsed=time.time()-start,**meta,training=False))
            if child.wait():raise RuntimeError('Accepted-configuration builder failed: '+stage+'; raw failure retained')
    ctx.verify_parent_unchanged()
    write_json_atomic(watch/'status.json',dict(stage='complete_actual_increment_operator',elapsed=time.time()-start,candidate_sha256=args.candidate_sha,
        **meta,training=False,HEAD_unchanged=True,full15deg_ready=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--target',type=float,required=True)
    parser.add_argument('--candidate-sha',required=True);parser.add_argument('--stage',choices=STAGES);args=parser.parse_args()
    try:run_stage(args) if args.stage else pipeline(args)
    except Exception:
        folder=args.root/'pipeline';folder.mkdir(parents=True,exist_ok=True)
        failure=dict(stage=args.stage,error=traceback.format_exc(),load_advancement_enabled=False,training=False)
        write_json_atomic(folder/('failure_'+str(args.stage)+'.json'),failure);raise
