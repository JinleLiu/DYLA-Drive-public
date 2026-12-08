"""Arrival longitudinal integration on a native trajectory. Times and distances are SI."""
import math

import numpy as np

DEFAULT=dict(service=2.85,deceleration=2.0,acceleration=1.75,jerk=2.8,
             anticipation=.65,braking_envelope=1.40,speed_response=.85,accel_response=.42,
             overlap_s=.75,overlap_weight=.32,recovery_time=3.0,deadline_s=.15)

def plan_speed(t,arc,native_speed,stations,speed,accel,lo,hi,cfg,previous,recover):
    """Integrate constant jerk over each native sample interval, starting at measured v and a."""
    distance=np.zeros(len(t));v=np.zeros(len(t));a=np.zeros(len(t))
    v[0]=speed;a[0]=accel
    for i,dt in enumerate(np.diff(t)):
        look=min(arc[-1],distance[i]+max(.8,cfg['anticipation']*v[i]))
        pos=np.interp(look,arc,stations)
        nominal=np.interp(look,arc,native_speed)
        exit_station=np.interp(distance[i],arc,stations)
        if exit_station<=hi or not recover:
            limit=math.sqrt(cfg['service']**2+2*cfg['braking_envelope']*max(lo-pos,0.))
            target=min(nominal,limit)
        else:target=nominal
        desired=max(-cfg['deceleration'],min(cfg['acceleration'],(target-v[i])/cfg['speed_response']))
        if previous is not None and t[i]<cfg['overlap_s']:
            prior=np.interp(t[i],previous[0],previous[1])
            weight=cfg['overlap_weight']*(1-t[i]/cfg['overlap_s'])
            desired=(1-weight)*desired+weight*prior
        jerk=max(-cfg['jerk'],min(cfg['jerk'],(desired-a[i])/cfg['accel_response']))
        next_a=a[i]+jerk*dt
        next_v=max(0.,v[i]+.5*(a[i]+next_a)*dt)
        distance[i+1]=min(arc[-1],distance[i]+.5*(v[i]+next_v)*dt)
        v[i+1]=next_v;a[i+1]=next_a
    return distance,v,a

FROZEN = {**DEFAULT, **{'accel_response': 0.35, 'anticipation': 1.05, 'deadline_s': 1.0, 'deceleration': 2.4, 'jerk': 3.8, 'service': 2.65, 'speed_response': 0.58}}
