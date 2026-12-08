"""Identifiers and file operations used only by this round."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,gzip,json,os,time

R=Path("r33")
G=R/"registration"
F=R/"resources"
X=R/"exchange"
AUTHOR=Path("r32/handoff/interplan_source")
CORE=("R32-Anchor","PDM","PLUTO","DiffusionPlanner","DTPP-603")
ANCHOR="af45bd04ba877fafd0ec07a2b17b0672343bb1c7a5c7c742f8190315262894b2"
CHECK=[".venv/bin/python","-B","scripts/run_checked.py","--label"]
OLD_PATH="r32/code:r31/code:r30/revision/code:r30/code:r29/compat/route_edges_v1:r29/code:r28/code:r27/code:r26/code:r26/start/DYLA_R26_Start/probe:r25/code:r25/start/DYLA_R25_Start/code:r24/code:r24/start/DYLA_R24_Start/probe:r22/code:r21/code:r20/code:r19/code:r18/code:r16/code:src:scripts"
SIM_PATH="r33/code:"+str(AUTHOR)+":"+str(AUTHOR/"drivers")+":r17/code:r16/code:r13/code:r11ab/code:scripts:"+OLD_PATH
def now():return datetime.now(timezone.utc).isoformat()
def read(p):
    p=Path(p);b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix==".gz" else b)
def canonical(x):return json.dumps(x,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def put(p,x,immutable=False):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    data=canonical(x)+b"\n"
    if p.suffix==".gz":data=gzip.compress(data,compresslevel=6,mtime=0)
    if immutable and p.exists():
        assert read(p)==x,p
        return
    t=p.with_name(p.name+f".{os.getpid()}.{time.time_ns()}.writing")
    with t.open("xb") as f:f.write(data)
    os.replace(t,p)
def runid():return read(R/"RUN_CONTEXT.json")["run_id"]
def simenv():
    return dict(os.environ,PYTHONHASHSEED="11031",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=SIM_PATH,R11AB_VERSION="native_mode",FOURTHPLAN_R8_PLUTO_FORWARD_QUEUE="1",FOURTHPLAN_R8_RPC_TIMING="1",
        FOURTHPLAN_R8_PLUTO_INFO=str(F/"author_pluto.json"),R13_SHADOW_INFO=str(F/"unused_shadow.json"),
        NUPLAN_DATA_ROOT=str(Path("r28/data").resolve()),NUPLAN_MAPS_ROOT=str(Path("r6/data/dataset/maps").resolve()))

