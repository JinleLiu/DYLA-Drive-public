"""Offline only. No deployment planner imports this module."""
from dataclasses import replace
import numpy as np
import shapely
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2,StateVector2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from .r7_metric_bank import capture

def blend(a,b,f,t):
    aa,bb=a.box,b.box
    def mix(x,y):return (1-f)*x+f*y
    h=aa.center.heading+f*np.arctan2(np.sin(bb.center.heading-aa.center.heading),np.cos(bb.center.heading-aa.center.heading))
    box=OrientedBox(StateSE2(mix(aa.center.x,bb.center.x),mix(aa.center.y,bb.center.y),h),mix(aa.length,bb.length),mix(aa.width,bb.width),mix(aa.height,bb.height))
    kw=dict(tracked_object_type=a.tracked_object_type,oriented_box=box,metadata=replace(a.metadata,timestamp_us=int(t)))
    if isinstance(a,Agent):
        return Agent(**kw,velocity=StateVector2D(mix(a.velocity.x,b.velocity.x),mix(a.velocity.y,b.velocity.y)))
    return StaticObject(**kw)

class LoggedFuture:
    red_light_token='red_light'
    def __init__(self,scenario,start,ego,cache,prior_collisions=()):
        self.maps=[];self.frames=[];self.active=0;self.collided_track_ids=list(prior_collisions)
        self.times=[];self.expert_xy=[];self.tokens=[];self.observed_times=[]
        origin=scenario.get_time_point(start).time_us
        for i in range(start,min(scenario.get_number_of_iterations(),start+56)):
            if i not in cache:
                t=scenario.get_time_point(i).time_us
                det=scenario.get_tracked_objects_at_iteration(i).tracked_objects.tracked_objects
                expert=scenario.get_ego_state_at_iteration(i).rear_axle
                cache[i]=(t,{obj.track_token:obj for obj in det},[expert.x,expert.y])
            self.observed_times.append(cache[i][0])
            if cache[i][0]>=origin+5_000_000:break
        ts=np.array(self.observed_times)
        if ts[-1]<origin+5_000_000 or np.any(np.diff(ts)>180000):raise ValueError('insufficient contiguous logged actor support')
        for k in range(51):
            tick=origin+100000*k;j=int(np.searchsorted(ts,tick));right=cache[start+j];left=right if ts[j]==tick else cache[start+j-1]
            f=0 if left[0]==right[0] else (tick-left[0])/(right[0]-left[0])
            objects=right[1] if left is right else {tok:blend(a,right[1][tok],f,tick) for tok,a in left[1].items() if tok in right[1] and abs(a.center.x-ego.center.x)<130 and abs(a.center.y-ego.center.y)<130}
            objects={tok:a for tok,a in objects.items() if abs(a.center.x-ego.center.x)<130 and abs(a.center.y-ego.center.y)<130}
            tok=list(objects)
            self.maps.append(PDMOccupancyMap(tok,np.array([objects[s].box.geometry for s in tok],dtype=object)))
            self.frames.append(objects);self.times.append(tick)
            self.expert_xy.append((1-f)*np.asarray(left[2])+f*np.asarray(right[2]))
        # PDMScorer looks up the occupancy frame first, then unique_objects for that frame.
    def __getitem__(self,i):
        self.active=int(i);return self.maps[self.active]
    @property
    def unique_objects(self):return self.frames[self.active]

def speed_scores(pl,states,ego):
    center=states[:,:,:2]+ego.car_footprint.vehicle_parameters.rear_axle_to_center*np.stack((np.cos(states[:,:,2]),np.sin(states[:,:,2])),axis=-1)
    pts=shapely.points(center.reshape(-1,2))
    tree=pl._drivable_area_map
    indices=tree.query(pts,predicate='intersects')
    lim=np.full(len(pts),-np.inf)
    speed_cache=getattr(pl,'_label_speed_cache',{})
    for i in np.unique(indices[1]):
        token=tree.tokens[i]
        if token not in speed_cache:
            edge=pl._map_api.get_map_object(token,Layer.LANE)
            if edge is not None:values=[edge.speed_limit_mps]
            else:
                connector=pl._map_api.get_map_object(token,Layer.LANE_CONNECTOR)
                values=[e.speed_limit_mps for e in connector.incoming_edges+connector.outgoing_edges] if connector else []
            speed_cache[token]=max([v for v in values if v is not None] or [-np.inf])
        ids=indices[0,indices[1]==i];lim[ids]=np.maximum(lim[ids],speed_cache[token])
    pl._label_speed_cache=speed_cache
    lim[~np.isfinite(lim)]=np.inf
    exceed=np.maximum(np.linalg.norm(states[:,:,3:5],axis=-1)-lim.reshape(states.shape[:2]),0)
    return np.maximum(0,1-exceed.sum(1)*.1/(2.23*4))
def reference(pl,ego,states,gt):
    scorer=PDMScorer(pl._proposal_sampling)
    scorer.score_proposals(states,ego,gt,pl._centerline,pl._route_lane_dict,pl._drivable_area_map,pl._map_api)
    raw=capture(scorer)
    line=pl._centerline.linestring
    d=shapely.line_locate_point(line,shapely.points(states[:,-1,:2]))-shapely.line_locate_point(line,shapely.points(states[:,0,:2]))
    exp=shapely.line_locate_point(line,shapely.Point(gt.expert_xy[40]))-shapely.line_locate_point(line,shapely.Point(gt.expert_xy[0]))
    p=np.where(d < -2,0,np.minimum(1,np.maximum(d,2)/max(exp,2)))
    speed=speed_scores(pl,states,ego);m=raw[:,:3].prod(1)*(p>=.2)
    q=m*(5*p+5*raw[:,4]+4*speed+2*raw[:,5])/16
    assert np.isfinite(q).all()
    return np.column_stack((q,raw[:,:3],p>=.2,p,raw[:,4],speed,raw[:,5],d,np.full(len(q),exp)))
