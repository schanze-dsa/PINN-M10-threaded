"""Atomic progress updates that tolerate a briefly open Windows reader."""
import json
import os
from pathlib import Path
import tempfile
import time


def write_json_atomic(path,value,retry_seconds=2.):
    if retry_seconds<0:raise ValueError('Negative retry duration')
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=str(path.parent),
            prefix=path.stem+'.',suffix='.tmp',delete=False) as stream:
        json.dump(value,stream,indent=2);temporary=Path(stream.name)
    deadline=time.monotonic()+retry_seconds;delay=.01
    try:
        while True:
            try:
                os.replace(str(temporary),str(path));return
            except PermissionError:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise
                time.sleep(min(delay,remaining));delay=min(2*delay,.1)
    finally:
        if temporary.exists():temporary.unlink()
