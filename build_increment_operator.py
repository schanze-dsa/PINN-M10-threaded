"""Actual advancing-angle operator pipeline with explicit native-v2 geometry.

Reuses existing numerical builders without editing the running frozen first
job. No duplicate optimizer is launched here and no load acceptance is implied.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time,traceback,zipfile
from atomic_status import write_json_atomic
import build_accepted_configuration_operator_20261104 as numerical
from prepare_native_increment_anchor import prepare_native_increment_anchor
from increment_configuration import increment_metadata
P=Path(__file__).resolve().parent
STAGES=numerical.STAGES


def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def run_stage(args):
    if args.stage=='prepare':
        ctx=numerical.context(args)
        return prepare_native_increment_anchor(args.audit,args.root/'prepared',ctx,expected_candidate_sha256=args.candidate_sha)
    return numerical.run_stage(args)


def pipeline(args):
    ctx=numerical.context(args);meta=increment_metadata(ctx);args.root.mkdir(exist_ok=False)
    watch=args.root/'pipeline';watch.mkdir();start=time.monotonic()
    sources=numerical.local_source_closure(Path(__file__).name);hashes={name:digest(P/name) for name in sources}
    write_json_atomic(watch/'contract.json',dict(source_sha256=hashes,audited_source=str(args.audit),
        candidate_sha256=args.candidate_sha,stages=STAGES,configuration_search_closed=True,
        geometry_preparation_contract='m10-native-normal-v2-2026-11-03',**meta,FEM_field_labels=False,full15deg_ready=False))
    with zipfile.ZipFile(watch/'source_snapshot.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in sources:z.write(P/name,name)
    for stage in STAGES:
        ctx.verify_parent_unchanged()
        if digest(args.audit/'candidate.npz')!=args.candidate_sha or any(digest(P/name)!=h for name,h in hashes.items()):raise ValueError('Immutable candidate or construction source changed')
        command=[os.sys.executable,'-X','utf8',str(Path(__file__)),'--root',str(args.root),'--audit',str(args.audit),
            '--store',str(args.store),'--target',str(args.target),'--candidate-sha',args.candidate_sha,'--stage',stage]
        with (watch/(stage+'.stdout.log')).open('x') as out,(watch/(stage+'.stderr.log')).open('x') as err:
            child=subprocess.Popen(command,cwd=P,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write_json_atomic(watch/'status.json',dict(stage='running_'+stage,pid=os.getpid(),child_pid=child.pid,
                elapsed=time.monotonic()-start,**meta,training=False))
            if child.wait():raise RuntimeError('Actual increment operator stage failed: '+stage)
    ctx.verify_parent_unchanged()
    write_json_atomic(watch/'status.json',dict(stage='complete_actual_increment_operator',elapsed=time.monotonic()-start,
        candidate_sha256=args.candidate_sha,**meta,training=False,HEAD_unchanged=True,full15deg_ready=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--target',type=float,required=True)
    parser.add_argument('--candidate-sha',required=True);parser.add_argument('--stage',choices=STAGES);args=parser.parse_args()
    try:run_stage(args) if args.stage else pipeline(args)
    except Exception:
        folder=args.root/'pipeline';folder.mkdir(parents=True,exist_ok=True)
        write_json_atomic(folder/('failure_'+str(args.stage)+'.json'),dict(stage=args.stage,error=traceback.format_exc(),training=False,load_advancement_enabled=False))
        raise
