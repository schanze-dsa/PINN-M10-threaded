"""Durable tangent modules tied to one unchanged Newton chart."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
from scipy import sparse

from atomic_status import write_json_atomic


def file_hash(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def matrix_info(matrix):
    arrays = (matrix.data, matrix.indices, matrix.indptr) if matrix.format == 'csr' else (
        matrix.data, matrix.row, matrix.col)
    if matrix.format == 'csr':
        matrix.check_format(full_check=True)
    if matrix.dtype != np.float64 or not np.isfinite(matrix.data).all():
        raise ValueError('Tangent payload must contain finite float64 values')
    return dict(shape=list(matrix.shape), format=matrix.format, dtype=str(matrix.dtype),
                entries=matrix.nnz, matrix_bytes=sum(a.nbytes for a in arrays),
                index_dtypes=[str(a.dtype) for a in arrays[1:]])


class TangentCheckpoint:
    def __init__(self, folder, identity, status):
        self.folder, self.identity, self.status = folder, identity, status

    def event(self, stage, module, **details):
        record = dict(stage=stage, module=module,
                      time_utc=datetime.now(timezone.utc).isoformat(), **details)
        self.status(stage, **{k: v for k, v in record.items() if k != 'stage'})
        with (self.folder/'assembly_events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')

    def load(self, module, shape, fmt):
        manifest = self.folder/f'{module}.json'
        if not manifest.is_file():
            return None
        record = json.loads(manifest.read_text(encoding='utf-8'))
        path = self.folder/f'{module}.npz'
        if record['identity'] != self.identity:
            raise ValueError(f'{module} checkpoint identity differs')
        if not path.is_file() or file_hash(path) != record['sha256']:
            raise ValueError(f'{module} checkpoint hash differs')
        matrix = sparse.load_npz(path)
        if matrix.shape != shape or matrix.format != fmt or matrix_info(matrix) != record['payload']:
            raise ValueError(f'{module} checkpoint metadata differs')
        return matrix, record

    def save(self, module, matrix, **details):
        start = time.monotonic()
        payload = matrix_info(matrix)
        nnz, csr_bytes = matrix.nnz, payload['matrix_bytes']
        if matrix.format == 'coo':
            csr_start = time.monotonic()
            compressed = matrix.tocsr()
            nnz = compressed.nnz
            csr_bytes = sum(a.nbytes for a in (compressed.data, compressed.indices, compressed.indptr))
            details['csr_conversion_s'] = time.monotonic() - csr_start
            del compressed
        with tempfile.NamedTemporaryFile(dir=self.folder, suffix='.npz', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            sparse.save_npz(temporary, matrix)
            loaded = sparse.load_npz(temporary)
            if matrix_info(loaded) != payload:
                raise ValueError(f'{module} matrix did not round-trip')
            keys = ('data', 'indices', 'indptr') if matrix.format == 'csr' else ('data', 'row', 'col')
            for key in keys:
                np.testing.assert_array_equal(getattr(loaded, key), getattr(matrix, key))
            del loaded
            sha = file_hash(temporary)
            with temporary.open('r+b') as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, self.folder/f'{module}.npz')
            record = dict(identity=self.identity, payload=payload, sha256=sha, nnz=nnz,
                          csr_bytes=csr_bytes, unassembled_entries=matrix.nnz,
                          save_and_verify_s=time.monotonic()-start, **details)
            write_json_atomic(self.folder/f'{module}.json', record)
        finally:
            temporary.unlink(missing_ok=True)
        self.event('tangent_checkpoint_saved', module, shape=payload['shape'], nnz=nnz,
                   csr_bytes=csr_bytes, sha256=sha, save_and_verify_s=record['save_and_verify_s'])
        return record


def verify_legacy_recovery(interrupted, evidence, prior, trial, input_hashes, resume_hashes, sources):
    """Verify the forensic inventory and the original run's config and source archive."""
    old = json.loads((interrupted/'contract.json').read_text(encoding='utf-8'))
    report = json.loads(evidence.read_text(encoding='utf-8'))
    original = json.loads((interrupted/'updates.json').read_text(encoding='utf-8'))['updates'][-1]
    if (old['input_sha256'] != input_hashes or old['resumed_fields_and_directions_sha256'] != resume_hashes
            or Path(old['continuation_checkpoint']).resolve() != prior
            or old['history_parent_id'] != report['parent_id'] or old['target_angle_deg'] != .003
            or report['checkpoint_sha256'] != resume_hashes[str(prior/'last_current_candidate.npz')]
            or original['newton_update'] != report['iteration'] or Path(original['trial']).resolve() != trial
            or report['iteration'] != 10):
        raise ValueError('Interrupted run does not identify the same audited Newton center')
    instrumented = {'assemble_audited_bulk_tangent.py', 'run_update66_body_newton_20261112.py',
                    'run_update66_spin_path_20261117.py', 'retry_update66_spin_path_20261117.py',
                    'update66_active_contact_tangent.py'}
    with zipfile.ZipFile(interrupted/'source_snapshot.zip') as archive:
        for name, sha in old['source_sha256'].items():
            if (hashlib.sha256(archive.read(name)).hexdigest() != sha
                    or (name not in instrumented and sources.get(name) != sha)):
                raise ValueError(f'Interrupted run source identity differs at {name}')
    step = interrupted/'newton_10'
    recovered = {}
    for item in report['matrices']:
        body = item['body']
        if not item['saved']:
            continue
        path = step/f'body{body}_bulk_tangent.npz'
        if file_hash(path) != item['sha256']:
            raise ValueError(f'Legacy body {body} matrix hash differs')
        matrix = sparse.load_npz(path)
        info = matrix_info(matrix)
        if (info['shape'] != item['shape'] or info['entries'] != item['nnz']
                or info['matrix_bytes'] != item['csr_array_bytes'] or info['format'] != 'csr'
                or info['index_dtypes'] != ['int32', 'int32']):
            raise ValueError(f'Legacy body {body} matrix metadata differs')
        recovered[body] = dict(path=str(path), sha256=item['sha256'], payload=info)
    if set(recovered) != {1, 2, 3}:
        raise ValueError('Expected three verified legacy bulk tangent modules')
    return recovered
