"""Observed one-second motion errors for an actor initially inside a tight passing margin."""
from types import SimpleNamespace
import math
import numpy as np
from behaviors31 import projected_separation

def corners(track):
    _,_,x,y,h,l,w,_=track
    c,s=math.cos(h),math.sin(h)
    local=np.array([[l,w],[l,-w],[-l,-w],[-l,w]])*.5
    return local@np.array([[c,s],[-s,c]])+[x,y]

def error_bound(track_id,history,clocks):
    samples=[]
    bytime=[]
    for frame in history:
        bytime.append(next((v for v in frame if v[0]==track_id),None))
    # Actual error of four visible corners compared to earlier constant-speed/fixed-yaw forecasts.
    for j in range(1,len(bytime)):
        b=bytime[j]
        if b is None:continue
        for i in range(j):
            a=bytime[i];dt=(clocks[j]-clocks[i])*1e-6
            if not .15<=dt<=1.05 or a is None:continue
            vel=np.asarray(a[7] if a[7] is not None else [0.,0.])
            residual=float(np.linalg.norm(corners(b)-(corners(a)+dt*vel),axis=1).max())
            samples.append((dt,residual))
    supported=bool(samples and max(d for d,v in samples)>=.85)
    return dict(history_support=supported,max_corner_residual_m=max((v for d,v in samples),default=None),
                sample_count=len(samples),observed_max_horizon_s=max((d for d,v in samples),default=0.))

def evidence(path,packet,vehicle,buffer):
    near={};times=np.arange(41,dtype=float)/10.
    for track in packet['objects'][-1]:
        token,kind,x,y,h,l,w,vel=track
        actor=dict(heading=h,length=l,width=w,xy=[x,y],velocity=vel if vel is not None else [0.,0.])
        distance=projected_separation(path[:41],actor,vehicle,times)
        early=float(distance[:11].min())
        if early>=buffer:continue
        errors=error_bound(token,packet['objects'],packet['clocks'])
        # Apply no additional tolerance to late-arriving, drifting, or moving road users.
        # When the current gap is below the legacy clearance buffer, only a historically stable
        # stationary body with positive separation beyond its observed corner-error envelope may pass.
        stable=np.linalg.norm(actor['velocity'])<=.1 and kind not in ('PEDESTRIAN','BICYCLE')
        err=errors['max_corner_residual_m']
        passed=bool(stable and errors['history_support'] and err is not None and early>err and float(distance.min())>0.)
        near[token]=dict(type=kind,first_cycle_min_m=early,begin_m=float(distance[0]),preview_min_m=float(distance.min()),
             stable_reported_speed=bool(stable),passes=passed,**errors)
    return dict(narrow=near,passes=all(v['passes'] for v in near.values()))
