"""nuPlan planner using only initialization, observation history and current signals."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from shapely.geometry import LineString, Point
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2,StateVector2D,TimePoint
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from tuplan_garage.planning.simulation.planner.pdm_planner.abstract_pdm_planner import AbstractPDMPlanner
from .r6_candidates import actor_rows,cv_future,interp,evaluate,paths,choose
from .r6_value import pick

def packed_path(discrete):
    arr=np.array([[p.x,p.y,p.heading] for p in discrete])
    arr=arr[np.r_[True,np.linalg.norm(np.diff(arr[:,:2],axis=0),axis=1)>1e-5]]
    if len(arr)<2:raise ValueError('route has fewer than two distinct points')
    return np.c_[np.r_[0,np.cumsum(np.linalg.norm(np.diff(arr[:,:2],axis=0),axis=1))],arr[:,:2],np.unwrap(arr[:,2])]

def lead(actors,rear,vehicle):
    if not len(actors):return 150.,0.,None
    dx=actors[:,:2]-rear[:2];direction=np.array([np.cos(rear[2]),np.sin(rear[2])])
    ahead=dx@direction;side=dx@np.array([-direction[1],direction[0]])
    valid=np.flatnonzero((ahead>0)&(abs(side)<(vehicle[2]+actors[:,4])*.5)&(ahead<125))
    if not len(valid):return 150.,0.,None
    i=valid[np.argmin(ahead[valid])]
    return max(0.,ahead[i]-vehicle[0]-.5*(vehicle[1]+actors[i,3])),float(actors[i,5:7]@direction),int(i)

def trajectory(ego,pose,v,a):
    veh=ego.car_footprint.vehicle_parameters;head=np.unwrap(pose[:,2])
    turn=np.diff(head,prepend=head[0])/.1
    steering=np.arctan(veh.wheel_base*turn/np.maximum(v,.35)).clip(-.65,.65)
    future=[EgoState.build_from_rear_axle(StateSE2(*pose[j]),StateVector2D(v[j],0.),StateVector2D(a[j],0.),
              float(steering[j]),TimePoint(ego.time_us+j*100000),veh,angular_vel=float(turn[j])) for j in range(1,81)]
    return InterpolatedTrajectory([ego,*future])

class DylaPlanner(AbstractPDMPlanner):
    requires_scenario=False
    def __init__(self,method='Uniform',stage='base'):
        super().__init__(100);self.method=method;self.ledger=[];self.line=None;self.limit=13.4
        self.model={}
        files={'Uniform':[],'Joint':['joint','demand'],'Value':['joint','demand','Value'],'NoLanguage':['joint','NoLanguage']}
        for key in files[method]:
            self.model[key]=json.loads((Path('r6/models/nuplan')/stage/(key+'.json')).read_text())
    def name(self):return 'DYLA-'+self.method
    def observation_type(self):return DetectionsTracks
    def initialize(self,initialization):
        self._map_api=initialization.map_api;self._load_route_dicts(initialization.route_roadblock_ids)
        self.line=None;self.ledger=[];self._iteration=0
    def update_route(self,ego):
        if self.line is None:self._route_roadblock_correction(ego)
        pt=Point(ego.rear_axle.x,ego.rear_axle.y)
        def key(lane):
            line=lane.baseline_path.linestring;d=line.distance(pt)
            if d>12:return d+3
            h=lane.baseline_path.get_nearest_pose_from_position(ego.rear_axle).heading
            return d+2*(1-np.cos(h-ego.rear_axle.heading))
        self.current_lane=min(self._route_lane_dict.values(),key=key)
        self.path=packed_path(self._get_discrete_centerline(self.current_lane));self.line=LineString(self.path[:,1:3])
        self.limit=float(self.current_lane.speed_limit_mps or 13.4)
        self.lights={}
    def state(self,inputs):
        ego,obs=inputs.history.current_state;veh=ego.car_footprint.vehicle_parameters
        rear=np.array([ego.rear_axle.x,ego.rear_axle.y,ego.rear_axle.heading]);p=Point(*rear[:2])
        if self.line is None or self.line.distance(p)>5 or self.line.length-self.line.project(p)<12:self.update_route(ego)
        along=self.line.project(p);base=interp(self.path,along);ahead=interp(self.path,along+20)
        # The local route limit follows the currently occupied on-route lane.
        if self._iteration%10==0:
            from nuplan.common.maps.maps_datatypes import SemanticMapLayer
            edges=self._map_api.get_all_map_objects(ego.center,SemanticMapLayer.LANE)
            matched=[edge for edge in edges if edge.id in self._route_lane_dict]
            if matched:self.limit=float(matched[0].speed_limit_mps or self.limit)
        red=150.
        for light in inputs.traffic_light_data or []:
            lid=str(light.lane_connector_id)
            if light.status.name!='RED' or lid not in self._route_lane_dict:continue
            if lid not in self.lights:
                entry=self._route_lane_dict[lid].baseline_path.discrete_path[0]
                point=Point(entry.x,entry.y)
                self.lights[lid]=self.line.project(point) if self.line.distance(point)<3.5 else -1000
            distance=self.lights[lid]-along-veh.front_length
            if -1.5<=distance<red:red=max(0.,distance)
        actors=actor_rows(obs);actors=actors[np.linalg.norm(actors[:,:2]-rear[:2],axis=1)<140]
        vehicle=[veh.rear_axle_to_center,veh.length,veh.width];gap,vel,idx=lead(actors,rear,vehicle)
        hist=inputs.history.ego_states;obs_hist=inputs.history.observations;prev=max(0,len(hist)-6)
        past=hist[prev];past_rear=np.array([past.rear_axle.x,past.rear_axle.y,past.rear_axle.heading])
        _,pv,pi=lead(actor_rows(obs_hist[prev]),past_rear,vehicle)
        speed=ego.dynamic_car_state.speed;lim=float(np.clip(self.limit,2.,35.))
        vel=lim if idx is None else vel;pv=lim if pi is None else pv
        nearby=np.linalg.norm(actors[:,:2]-rear[:2],axis=1)<40
        cross=nearby&(abs(np.sin(actors[:,2]-rear[2]))>.5)&(np.linalg.norm(actors[:,5:7],axis=1)>.6)
        x=np.array([speed,ego.dynamic_car_state.rear_axle_acceleration_2d.x,past.dynamic_car_state.speed,gap,vel,
              max(0,speed-vel),lim,abs(np.arctan2(np.sin(ahead[2]-base[2]),np.cos(ahead[2]-base[2])))/20,
              red,nearby.sum(),cross.sum(),actors[nearby,7].sum(),self.path[-1,0]-along,self.line.distance(p),
              min(30,gap/max(.01,speed-vel)),pv])
        return dict(x=x,rear=rear,path=self.path,along=along,clock=ego.time_us,vehicle=vehicle,predicted=cv_future(actors))
    def compute_planner_trajectory(self,current_input):
        start=time.perf_counter();st=self.state(current_input);t1=time.perf_counter();x=st['x']
        if self.method=='Uniform':quota=np.full(3,4)
        else:
            from .r6_models import weights
            w=weights(x,self.model['demand']) if 'demand' in self.model else np.ones(3)/3
            quota=pick(x,w,12,self.model['joint'],self.model.get(self.method),self.method,np.ones(3)/3)
        t2=time.perf_counter();data=evaluate(st,603,quota);t3=time.perf_counter();i=choose(data)
        if i<0:
            pose,s,v,a=paths(st,np.array([[0.,4.,.45]]),np.array([2]))
            from .r6_candidates import separation
            fallback_margin=float(separation(st,pose,st['predicted']).min())
            pose,v,a=pose[0],v[0],a[0]
        else:
            pose,v,a=data['pose'][i],data['v'][i],data['a'][i];fallback_margin=None
        t4=time.perf_counter();tr=trajectory(current_input.history.current_state[0],pose,v,a)
        self.ledger.append(dict(clock=st['clock'],quota=quota.tolist(),generated=len(data['ids']),unique=int(len(set(data['keys']))),
             eligible=int(np.sum(data['unique_adm'])),fallback=int(i<0),fallback_margin=fallback_margin,
             selected_source=int(data['source'][i]) if i>=0 else -1,actual_mode=int(data['h'][i]) if i>=0 else -1,
             selected_id=data['ids'][i] if i>=0 else None,q_plan=float(data['plan'][i]) if i>=0 else None,
             times_s=[t1-start,t2-t1,t3-t2,t4-t3,time.perf_counter()-t4]))
        self._iteration+=1
        return tr

