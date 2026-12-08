"""Shared IO and exact per-frame recording; no planner decisions here."""
import gzip,hashlib,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
from r5_io import read,save,sha
import numpy as np
R=Path('r13')
def conf():return read(R/'config/register.json')
def directory(fold,i,pr,arm):
    return Path(os.environ.get('R13_RUN_ROOT',str(R/'runs')))/fold/pr/f'{i:02d}'/arm
def gzwrite(p,data):
    with gzip.open(p,'wt',compresslevel=4) as f:json.dump(data,f,allow_nan=False,separators=(',',':'))
def gzread(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def digest(t,a):
    h=hashlib.sha256();h.update(np.ascontiguousarray(t).tobytes());h.update(np.ascontiguousarray(a).tobytes());return h.hexdigest()
def layer_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def signature(data):return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
