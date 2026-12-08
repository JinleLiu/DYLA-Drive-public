"""Apply a speed bound along a selected interval of the current native reference."""
import math
import numpy as np
from shapely.geometry import Point, LineString
from physics33 import native_trajectory,risk,footprint_trace
from common import arrays

def cap_reference(raw,ego,max_speed):
    clocks,a=arrays(raw)
    start=int(np.searchsorted(clocks,ego.time_us))
    if start>=len(a)-5:return raw
    path=a[start:].copy()
    dt=np.diff(clocks[start:])*1e-6
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
    if arc[-1]<.5:return raw
    desired=np.empty(len(path));desired[0]=0.
    velocity=ego.dynamic_car_state.speed
    for i,t in enumerate(dt):
        velocity=max(max_speed,velocity-2.2*t)
        desired[i+1]=min(arc[i+1],desired[i]+velocity*t)
    if np.max(arc-desired)<.03:return raw
    unique=np.r_[True,np.diff(arc)>1e-6]
    d=arc[unique]
    b=path[unique].copy()
    b[:,2]=np.unwrap(b[:,2])
    result=np.column_stack([np.interp(desired,d,c) for c in b.T])
    elapsed=(clocks[start:]-clocks[start])*1e-6
    result[:,2]=np.arctan2(np.sin(result[:,2]),np.cos(result[:,2]))
    speed=np.maximum(0.,np.gradient(desired,elapsed))
    result[:,3]=speed;result[:,4]=0.
    result[:,5]=np.gradient(speed,elapsed);result[:,6]=0.
    a[start:]=result
    return native_trajectory(a,clocks,ego.car_footprint.vehicle_parameters)

class Contract:
    def __init__(self,geom,family,choice):
        self.line=LineString(geom['line'])
        self.origin=geom['origin'];self.family=family;self.choice=choice
        self.ended=False;self.active=False
        if family=='segment':self.targets=geom['route_intervals']
        else:
            pair=[(a,b) for a in geom['objects'] for b in geom['objects'] if b['s']-a['s']>=12 and b['s']<42]
            if not pair:raise ValueError('no visible separated object pair')
            a,b=min(pair,key=lambda p:(p[1]['s'],p[0]['s']));self.objects=[a,b]
            self.targets=[[0.,a['s']],[0.,b['s']]]
    def apply(self,agent,pl,inp,raw):
        ego,obs=inp.history.current_state
        k=inp.iteration.index
        v=ego.car_footprint.vehicle_parameters
        p=ego.rear_axle;rear=Point(p.x-v.rear_length*math.cos(p.heading),p.y-v.rear_length*math.sin(p.heading))
        s=self.line.project(rear)-self.origin
        lo,hi=self.targets[self.choice]
        speed=float(ego.dynamic_car_state.speed)
        row=dict(k=k,clock=ego.time_us,rear_s=s,speed=speed,interval=[lo,hi],family=self.family,choice=self.choice)
        def unchanged(reason):
            row['reason']=reason
            return raw,row
        if self.ended:return unchanged('after_end')
        if self.family=='object':
            visible={str(o.track_token):o for o in obs.tracked_objects.tracked_objects}
            obj=self.objects[self.choice];row['track']=obj['track']
            if obj['track'] not in visible:
                self.ended=True;return unchanged('lost_target')
            target=visible[obj['track']]
            hi=max(self.line.project(Point(c.x,c.y)) for c in target.box.all_corners())-self.origin
            row['observed_downstream_s']=hi
        if s>=hi:
            self.ended=True;return unchanged('observed_rear_clear')
        if self.line.distance(rear)>3. and not (s<=.1 and any(str(x.id) in self.directed_edges for x in self.map_api.get_all_map_objects(p.point,self.lane_layer))):
            self.ended=True;return unchanged('route_departure')
        e=agent.audit.now or {}
        item=agent.events[-1] if agent.events else {}
        latest_risk=agent.risk_log[-1] if agent.risk_log else {}
        risk_override=(latest_risk.get('k')==e.get('k') and latest_risk.get('selected')!=latest_risk.get('anchor'))
        danger=(risk_override or agent.hazard or agent.forced_high or agent.pending_stop is not None or agent.dispatch[-1]['submitted']==5 or
                agent.audit.native_brake or pl.rpc.last_profile.get('native_braking') or e.get('protected') or
                e.get('r30',{}).get('protected') or e.get('r26',{}).get('joint') or e.get('r29',{}).get('wait',{}).get('objects')
                or item.get('sample_role')=='confirmed_stall' or any(str(x.status.name)=='RED' and 'c/'+str(x.lane_connector_id) in self.route_edges for x in inp.traffic_light_data))
        if danger:return unchanged('native_protection')
        # Enforce the service cap on approach, with braking distance in metres.
        cap=2.7
        remaining=max(0.,lo-s)
        # The tracker took 0.9-1.2 s to reach the target band on the late-strip development arm.
        lead=1.05*speed+2.
        if remaining>max(lead,(speed**2-cap**2)/3.6+lead):return unchanged('before_approach')
        proposal=cap_reference(raw,ego,math.sqrt(cap**2+3.6*max(remaining-lead,0.)))
        if proposal is raw:return unchanged('native_within_bound')
        path,_=agent.forecast.trace(ego,proposal,k)
        check=risk(path,agent.current_rows,v)
        if (not np.isfinite(path).all() or (check['first_s'] is not None and check['first_s']<=3)
                or footprint_trace(agent.projector,path,v) is not True):return unchanged('preview_rejected')
        self.active=True
        return proposal,dict(row,reason='pace_applied')
