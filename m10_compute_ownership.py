"""Refuse another M10 numerical pipeline while real project jobs are active."""
from pathlib import Path
import os,json,subprocess


class M10ComputeBusy(RuntimeError):
    def __init__(self,pids):
        self.process_ids=tuple(pids)
        super().__init__('Existing M10 processes still own the numerical work: '+repr(pids))


def assert_m10_compute_available(project,*,records=None,current_pid=None):
    pid=os.getpid() if current_pid is None else current_pid
    if isinstance(pid,bool) or not isinstance(pid,int) or pid<=0:raise ValueError('Actual current PID required')
    if records is None:
        command="Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
        raw=subprocess.check_output(['powershell.exe','-NoProfile','-Command',command],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        value=json.loads(raw.decode('utf-8-sig')) if raw.strip() else []
        records=value if isinstance(value,list) else [value]
    lookup={int(row['ProcessId']):row for row in records}
    if len(lookup)!=len(records):raise ValueError('Actual process inventory contains duplicate PIDs')
    ancestors=set();cursor=pid
    while cursor and cursor not in ancestors:
        ancestors.add(cursor)
        cursor=int(lookup.get(cursor,{}).get('ParentProcessId',0))
    prefix=str(Path(project).resolve()).replace('\\','/').lower().rstrip('/')+'/'
    others=sorted(int(row['ProcessId']) for row in records if int(row['ProcessId']) not in ancestors
        and prefix in str(row.get('CommandLine','')).replace('\\','/').lower())
    if others:raise M10ComputeBusy(others)
    return dict(stage='no_other_live_m10_python_job',current_pid=pid,other_m10_pids=[],
        computation_started=False,physical_accepted=False)
