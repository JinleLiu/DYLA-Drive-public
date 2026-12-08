"""A longitudinal reference on the native R33 path, with observed release and shared protection."""
import math,time
import numpy as np
from shapely.geometry import Point
from task36_deploy import Contract
from physics33 import native_trajectory,risk,footprint_trace
from common import arrays

DEFAULT=dict(service=2.85,deceleration=2.0,acceleration=1.75,jerk=2.8,
             anticipation=.65,braking_envelope=1.40,speed_response=.85,accel_response=.42,
             overlap_s=.75,overlap_weight=.32,recovery_time=3.0,deadline_s=.15)

def protected(agent,pl,inp,edges):
    e=agent.audit.now or {}
    item=agent.events[-1] if agent.events else {}
    latest=agent.risk_log[-1] if agent.risk_log else {}
    return bool((latest.get('k')==e.get('k') and latest.get('selected')!=latest.get('anchor')) or
        agent.hazard or agent.forced_high or agent.pending_stop is not None or agent.dispatch[-1]['submitted']==5 or
        agent.audit.native_brake or pl.rpc.last_profile.get('native_braking') or e.get('protected') or
        e.get('r30',{}).get('protected') or e.get('r26',{}).get('joint') or e.get('r29',{}).get('wait',{}).get('objects') or
        item.get('sample_role')=='confirmed_stall' or any(str(x.status.name)=='RED' and 'c/'+str(x.lane_connector_id) in edges for x in inp.traffic_light_data))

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

class Continuous(Contract):
    def __init__(self,g,family,choice,method,params):
        super().__init__(g,family,choice)
        self.method=method;self.cfg=dict(DEFAULT,**params)
        self.previous=None;self.released=False;self.release_clock=None
    def apply(self,agent,pl,inp,raw):
        start=time.perf_counter();ego,_=inp.history.current_state;k=inp.iteration.index
        pose=ego.rear_axle;vp=ego.car_footprint.vehicle_parameters
        rear=Point(pose.x-vp.rear_length*math.cos(pose.heading),pose.y-vp.rear_length*math.sin(pose.heading))
        s=self.line.project(rear)-self.origin;lo,hi=self.targets[self.choice]
        speed=float(ego.dynamic_car_state.speed);accel=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
        cfg=self.cfg;no_link=self.method.endswith('no_link');no_recovery=self.method.endswith('no_recovery')
        row=dict(rear_s=s,speed=speed,observed_accel=accel,interval=[lo,hi],choice=self.choice,family=self.family,
                 phase='recovery' if self.released else 'inside' if s>=lo else 'approach',release_clock=self.release_clock)
        def fallback(why):
            self.previous=None
            return raw,dict(row,reason=why)
        if self.ended:return fallback('after_end')
        if not self.released and s>=hi:
            self.released=True;self.release_clock=int(ego.time_us);row.update(released_now=True,release_clock=self.release_clock,phase='recovery')
        if self.released and (no_recovery or not self.active or (ego.time_us-self.release_clock)*1e-6>=cfg['recovery_time']):
            self.ended=True
            return fallback('observed_rear_clear' if no_recovery or not self.active else 'recovery_handoff_complete')
        if self.line.distance(rear)>3. and not (s<=.1 and any(str(x.id) in self.directed_edges for x in self.map_api.get_all_map_objects(pose.point,self.lane_layer))):
            self.ended=True;return fallback('route_departure')
        if protected(agent,pl,inp,self.route_edges):return fallback('native_protection')
        clocks,states=arrays(raw);j=int(np.searchsorted(clocks,ego.time_us))
        if j>=len(states)-5:return fallback('native_short_horizon')
        path=states[j:];t=(clocks[j:]-clocks[j])*1e-6
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
        if arc[-1]<.5 or np.any(np.diff(t)<=0):return fallback('native_stationary')
        remaining=lo-s
        if remaining>max(2.,(max(speed,3.)**2-cfg['service']**2)/(2*cfg['braking_envelope']))+2.0*max(speed,2.):
            return fallback('before_approach')
        mask=np.r_[True,np.diff(arc)>1e-6];d=arc[mask];nodes=path[mask].copy()
        nodes[:,2]=np.unwrap(nodes[:,2]);native_v=np.maximum(0.,np.gradient(arc,t))[mask]
        node_s=np.array([self.line.project(Point(x-vp.rear_length*math.cos(h),y-vp.rear_length*math.sin(h)))-self.origin for x,y,h in nodes[:,:3]])
        if node_s[-1]<s-.5:return fallback('no_forward_route')
        previous=None
        if self.previous is not None and not no_link:
            old_clock,old_a=self.previous
            if old_clock[0]<ego.time_us<old_clock[-1]:previous=((old_clock-ego.time_us)*1e-6,old_a)
        a0=0. if no_link else accel
        if self.method.endswith('_smoother'):
            from smoother_bridge37 import plan_mature
            solution,detail=plan_mature(t,d,native_v,node_s,speed,accel,lo,hi,cfg)
            row.update(detail)
            if solution is None:return fallback(detail['mature_status'])
            distance,v,a=solution
        else:
            distance,v,a=plan_speed(t,d,native_v,node_s,speed,a0,lo,hi,cfg,previous,not no_recovery)
        if not all(np.isfinite(z).all() for z in (distance,v,a)):return fallback('invalid_solution')
        # A path cannot be extended past native support. End-of-support fields agree with the held pose.
        held=np.r_[False,np.diff(distance)<1e-7]
        v[held]=0.;a[held]=0.
        result=np.column_stack([np.interp(distance,d,col) for col in nodes.T])
        result[:,2]=np.arctan2(np.sin(result[:,2]),np.cos(result[:,2]))
        result[:,3]=v;result[:,4]=0.;result[:,5]=a;result[:,6]=0.
        if np.max(np.abs(distance-arc))<.03:return fallback('native_within_bound')
        proposed=states.copy();proposed[j:]=result
        proposal=native_trajectory(proposed,clocks,vp)
        forecast,_=agent.forecast.trace(ego,proposal,k)
        check=risk(forecast,agent.current_rows,vp)
        if not np.isfinite(forecast).all() or (check['first_s'] is not None and check['first_s']<=3.) or footprint_trace(agent.projector,forecast,vp) is not True:return fallback('preview_rejected')
        if time.perf_counter()-start>cfg['deadline_s']:return fallback('solver_deadline')
        self.active=True;self.previous=(clocks[j:].copy(),a.copy())
        return proposal,dict(row,reason='pace_applied',overlap_used=previous is not None,a0=a0,v0=speed,
                             ref_v_1s=float(np.interp(1.,t,v)),ref_a_1s=float(np.interp(1.,t,a)),native_span_m=float(arc[-1]))
