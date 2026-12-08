from pathlib import Path
import json
import hashlib
import os
import time

R=Path('r31')
F=R/'resources'
G=R/'registration'
CODEPATH='r31/code:r30/revision/code:r30/code:r29/compat/route_edges_v1:r29/code:r28/code:r27/code:r26/code:r26/start/DYLA_R26_Start/probe:r25/code:r25/start/DYLA_R25_Start/code:r24/code:r24/start/DYLA_R24_Start/probe:r22/code:r21/code:r20/code:r19/code:r18/code:r16/code:src:scripts'
def read(path):
    return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()
def put(path, obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)
def immutable(path,obj):
    path=Path(path)
    if path.exists():
        if read(path)!=obj:
            raise ValueError('Existing registration has a different identity: '+str(path))
    else:
        with path.open('x') as f:
            json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
