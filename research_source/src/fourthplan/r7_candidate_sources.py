"""Episode-stable parameter streams. Units match BatchIDMPolicy and rear-axle paths."""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.stats import qmc

SOURCES=('progress_smooth','follow_yield','lateral_clearance')
ANCHOR_OFFSETS=(0.,-1.,1.)
ANCHOR_FRACTIONS=(.2,.4,.6,.8,1.)

@dataclass(frozen=True)
class CandidateSpec:
    source:int
    prefix:int
    parent:int
    offset:float
    fraction:float
    headway:float
    gap:float
    accel:float
    decel:float=3.

def stream_seed(log,token,source,seed):
    return int.from_bytes(hashlib.sha256(f'{log}/{token}/{source}/{seed}'.encode()).digest()[:4],'little')

def streams(log,token,seed):
    return [qmc.Sobol(d=4,scramble=True,seed=stream_seed(log,token,k,seed)).random_base2(6) for k in range(3)]

def spec(source,prefix,parent,u):
    f=ANCHOR_FRACTIONS[parent%5];offset=ANCHOR_OFFSETS[parent//5];T,gap,accel=1.5,1.,1.5
    if source==0:f=.5+.5*u[0];T=.9+.9*u[1];accel=.5+1.9*u[2]
    elif source==1:f=.1+.7*u[0];T=1.5+1.5*u[1];gap=1+3*u[2];accel=.4+1.1*u[3]
    elif source==2:offset=float(-1.5+3*u[0])
    else:raise ValueError(source)
    return CandidateSpec(source,prefix,int(parent),float(offset),float(f),float(T),float(gap),float(accel))

def quota_table(b):
    return np.array([(i,j,b-i-j) for i in range(b+1) for j in range(b-i+1)],dtype=int)
def apportion(w,b):
    p=np.maximum(np.asarray(w,dtype=float),0)+1e-5
    n=b*p/p.sum();q=np.floor(n).astype(int);q[np.argsort(-(n-q),kind='stable')[:b-q.sum()]]+=1
    return q
