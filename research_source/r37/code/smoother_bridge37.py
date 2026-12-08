"""Place the original JerkFiltered output on the R33 clock without extending the native path."""
import sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path('r37/peer_inputs/SMOOTHER_DEV001/smoother').resolve()),str(Path('r37/deps/autoware/cmeel.prefix/lib/python3.10/site-packages').resolve())]
from autoware37 import solve

def plan_mature(t,arc,native,stations,speed,accel,lo,hi,cfg):
    cap=native.copy()
    inside=(stations>=lo)&(stations<=hi)
    cap[inside]=np.minimum(cap[inside],cfg['service'])
    result=solve(arc,native,cap,speed,accel,cfg.get('mature_settings'))
    if not result['ok']:
        return None,dict(mature_status=result['reason'],iterations=result.get('iterations',0))
    grid=result['stations_m']
    ref=np.maximum(result['grid_speed_mps'],0.)
    distance=np.zeros(len(t))
    for i,dt in enumerate(np.diff(t)):
        v0=np.interp(distance[i],grid,ref)
        mid=distance[i]+.5*dt*v0
        next_s=distance[i]+dt*np.interp(mid,grid,ref)
        if next_s>grid[-1]+1e-6 and grid[-1]<arc[-1]-.01:
            return None,dict(mature_status='truncated_uncovered_horizon',iterations=result['iterations'])
        distance[i+1]=min(arc[-1],next_s)
    return (distance,np.interp(distance,grid,ref),np.interp(distance,grid,result['grid_acceleration_mps2'])),dict(mature_status='solved',iterations=result['iterations'],mature_ms=result['elapsed_ms'])
