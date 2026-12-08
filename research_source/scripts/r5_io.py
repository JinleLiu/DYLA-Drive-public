import hashlib,json,os
from pathlib import Path
import numpy as np
from r4_atomic import write_json

def read(path):
    return json.loads(Path(path).read_text())

def scalar(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,data,default=scalar,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

