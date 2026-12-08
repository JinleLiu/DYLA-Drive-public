"""Share simulation slots across development, return-bank and confirmation queues."""
import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path
from r5_io import read,save

LEDGER=Path('r8/resources/initial_cpu_workers.json')
def identity(pid):
    try:
        fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return int(fields[1]),int(fields[19])
    except (OSError,IndexError,ValueError):return None

def register_existing():
    if LEDGER.exists():return
    current={}
    for pid_name in os.listdir('/proc'):
        if not pid_name.isdecimal():continue
        ref=Path('/proc')/pid_name/'cmdline'
        try:
            argv=ref.read_bytes().split(b'\0');pid=int(ref.parent.name)
            if len(argv)<2 or os.fsdecode(argv[1]) not in ('scripts/r8_return_bank.py','scripts/r8_official.py'):continue
            if (ref.parent/'cwd').resolve()!=Path.cwd():continue
            stamp=identity(pid)
            if stamp:current[pid]=dict(pid=pid,parent=stamp[0],start_ticks=stamp[1],worker=os.fsdecode(argv[1]))
        except OSError:continue
    top=[v for v in current.values() if v['parent'] not in current]
    save(LEDGER,dict(registered_before_shared_slots=top,wall=time.time(),reason='Count already running simulator workers until exit. No already running job is stopped.'))
    print('registered existing workers',len(top))

@contextmanager
def cpu_slot():
    capacity=8
    try:
        quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota!='max':capacity=min(capacity,max(1,int(quota)//int(period)))
    except FileNotFoundError:pass
    root=Path('r8/resources/compute_slots');root.mkdir(exist_ok=True,parents=True)
    old=read(LEDGER)['registered_before_shared_slots'] if LEDGER.is_file() else []
    # Serialize admission only. A finishing bank shard must not immediately
    # reclaim its slot ahead of all processes waiting for their first case.
    held=None
    with (root/'admission.lock').open('a') as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        while held is None:
            active=sum(identity(p['pid'])==(p['parent'],p['start_ticks']) for p in old)
            for index in range(max(0,capacity-active)):
                handle=(root/str(index)).open('a')
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:handle.close();continue
                held=handle;break
            if held is None:time.sleep(.2)
    try:yield
    finally:held.close()

if __name__=='__main__':register_existing()
