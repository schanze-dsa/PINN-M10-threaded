"""Require an actual complete same-parent numerical operator before solving."""
from pathlib import Path
import hashlib,json,math
from increment_configuration import increment_metadata,require_increment_identity


def validate_increment_operator(operator,context,project):
    operator,project=Path(operator),Path(project)
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    read=lambda f:json.loads(Path(f).read_text())
    identity=read(operator/'pipeline/contract.json');require_increment_identity(context,identity)
    status=read(operator/'pipeline/status.json');require_increment_identity(context,status)
    candidate=operator/'prepared/anchor/candidate.npz';sha=digest(candidate)
    if status.get('stage')!='complete_actual_increment_operator' or identity.get('candidate_sha256')!=sha or status.get('candidate_sha256')!=sha:
        raise ValueError('Complete same-candidate current operator required')
    for name,h in identity['source_sha256'].items():
        if digest(project/name)!=h:raise ValueError('Current operator source changed: '+name)
    for name in ['prepared','bulk','material','coupling/physical_force','coupling/coordinate_tangent','normal','remote','global','joint']:
        folder=operator/name;file=folder/'contract.json'
        # Aggregated normal has its independently built plane/thread contracts.
        if name=='remote':contracts=[folder/'summary.json']
        elif name=='normal' and not file.is_file():contracts=[folder/'planar/contract.json',folder/'thread/contract.json']
        else:contracts=[file]
        for f in contracts:
            value=read(f);require_increment_identity(context,value)
            actual=value.get('candidate_sha256',value.get('input_sha256',{}).get(str(candidate)))
            if actual is not None and actual!=sha:raise ValueError('Differential candidate differs: '+name)
            for p,h in value.get('input_sha256',{}).items():
                if digest(p)!=h:raise ValueError('Current operator numerical input changed: '+str(p))
            for p,h in value.get('source_sha256',{}).items():
                if digest(project/p)!=h:raise ValueError('Current component source changed: '+str(p))
        value=read(folder/('contract.json' if name=='prepared' else 'summary.json'));require_increment_identity(context,value)
        if value.get('candidate_sha256',sha)!=sha:raise ValueError('Current summary candidate differs: '+name)
    if read(operator/'global/summary.json').get('global_frozen_linearization_checked') is not True or read(operator/'remote/summary.json').get('current_remote_hessian_checks_passed') is not True:
        raise ValueError('Actual global/remote differential audit did not pass')
    force=read(operator/'coupling/physical_force_replay_audit.json');require_increment_identity(context,force)
    checks=force.get('checks',[])
    if len(checks)!=len(context.body_ids) or {v['body'] for v in checks}!=set(context.body_ids) or any(not math.isfinite(v['relative_difference']) or v['relative_difference']>1.e-8 for v in checks):
        raise ValueError('Actual independently replayed physical forces failed')
    context.verify_parent_unchanged()
    return dict(candidate_sha256=sha,operator=str(operator),**increment_metadata(context))
