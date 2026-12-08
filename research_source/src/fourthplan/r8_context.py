"""Current measurements and constant-world-velocity predictions. Coordinates are global rear axle."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
import yaml
from shapely.geometry import Point, LineString

DT=.1
TIME=np.arange(81)*DT
MODES=('NATIVE','SMOOTH','ADVANCE','YIELD','PLUTO')

@lru_cache(maxsize=1)
def comfort():
    base=Path('r6/external/nuplan/nuplan/planning/script/config/common/simulation_metric/low_level')
    def config(k):
        return next(iter(yaml.safe_load((base/(k+'_statistics.yaml')).read_text()).values()))
    lon=config('ego_lon_acceleration')
    return lon['min_lon_accel'],lon['max_lon_accel'],config('ego_lon_jerk')['max_abs_lon_jerk'],config('ego_lat_acceleration')['max_abs_lat_accel']

@dataclass
class Scene:
    ego:object
    hist:np.ndarray
    times:np.ndarray
    actors:list
    lights:tuple
    red:tuple
    previous:object
    timestamp:int


def build_context(current,route,previous_plan):
    ego,obs=current.history.current_state
    history=list(current.history.ego_states)
    hist=np.array([[e.dynamic_car_state.rear_axle_velocity_2d.x,e.dynamic_car_state.rear_axle_acceleration_2d.x,
                    e.dynamic_car_state.center_acceleration_2d.x,e.dynamic_car_state.angular_velocity] for e in history])
    times=np.array([e.time_us for e in history],dtype=np.int64)
    xy=ego.rear_axle.point.array
    past={}
    if len(current.history.observations)>=4:
        for obj in current.history.observations[-4].tracked_objects.tracked_objects:
            past[obj.track_token]=obj.center.point.array
    actors=[]
    for o in obs.tracked_objects.tracked_objects:
        pos=o.center.point.array
        if np.linalg.norm(pos-xy)>110:continue
        v=getattr(o,'velocity',None)
        vel=np.zeros(2) if v is None else np.array([v.x,v.y])
        measured=(pos-past[o.track_token])/max((times[-1]-times[-4])*1e-6,.01) if len(times)>=4 and o.track_token in past else vel
        actors.append(dict(id=o.track_token,kind=o.tracked_object_type.name,pos=pos,vel=vel,
                           measured=measured,heading=o.center.heading,length=o.box.length,width=o.box.width))
    lights=tuple(sorted((str(l.lane_connector_id),l.status.name) for l in current.traffic_light_data))
    red=tuple((k,route[k].polygon) for k,status in lights if status=='RED' and k in route)
    return Scene(ego,hist,times,sorted(actors,key=lambda a:a['id']),lights,red,previous_plan,ego.time_us)


class RouteSpeeds:
    def __init__(self,lanes):
        entries=[(k,v) for k,v in lanes.items() if v.speed_limit_mps and v.speed_limit_mps>0]
        self.tree=shapely.STRtree([v.polygon for _,v in entries])
        self.limits=np.array([v.speed_limit_mps for _,v in entries])
        self.ids=np.array([k for k,_ in entries])
        self.cache={}
    def at(self,path,dist,default):
        if id(path) not in self.cache:
            grid=np.arange(0,path.length+1,1.)
            pts=path.interpolate(grid,as_array=True)
            vals=np.full(len(grid),np.inf)
            if len(self.limits):
                idx,lanes=self.tree.query(shapely.points(pts[:,:2]),predicate='intersects')
                np.minimum.at(vals,idx,self.limits[lanes])
            self.cache[id(path)]=(grid,np.where(np.isfinite(vals),vals,default))
        grid,vals=self.cache[id(path)]
        return np.interp(dist,grid,vals)


class Geometry:
    """Quintic joins the measured motion tangent to the stable parent's path, reparameterized by arc length."""
    def __init__(self,scene,path,speedmap,default):
        e=scene.ego; xy=e.rear_axle.point.array; h=e.rear_axle.heading
        self.base=float(path.project(Point(*xy)))
        dyn=e.dynamic_car_state; v=dyn.rear_axle_velocity_2d.array;a=dyn.rear_axle_acceleration_2d.array
        self.v0=float(np.linalg.norm(v));slip=float(np.arctan2(v[1],v[0])) if self.v0>.1 else 0.
        self.slip=slip
        self.a0=float(a@np.array([np.cos(slip),np.sin(slip)]))
        dist=max(.1,min(path.length-self.base,165.))
        u=np.linspace(0,dist,max(4,int(dist/.35)+1))
        base=path.interpolate(self.base+u,as_array=True)
        join=min(dist,max(6.,min(18.,self.v0*1.4+4)))
        goal=path.interpolate(np.array([self.base+join]),as_array=True)[0]
        t=np.minimum(u/join,1)[:,None]; t2=t*t;t3=t2*t;t4=t3*t;t5=t4*t
        T0=np.array([np.cos(h+slip),np.sin(h+slip)])
        T1=np.array([np.cos(goal[2]),np.sin(goal[2])])
        lat=a@np.array([-np.sin(slip),np.cos(slip)])
        curv0=lat/self.v0**2 if self.v0>1 else np.tan(e.tire_steering_angle)/e.car_footprint.vehicle_parameters.wheel_base
        hpair=path.interpolate(np.array([max(self.base,self.base+join-.5),self.base+join]),as_array=True)[:,2]
        curv1=np.arctan2(np.sin(hpair[1]-hpair[0]),np.cos(hpair[1]-hpair[0]))/min(.5,join)
        q=(1-10*t3+15*t4-6*t5)*xy+(10*t3-15*t4+6*t5)*goal[:2]
        q+=(t-6*t3+8*t4-3*t5)*join*T0+(-4*t3+7*t4-3*t5)*join*T1
        q+=(t2-3*t3+3*t4-t5)*.5*join**2*curv0*np.array([-T0[1],T0[0]])
        q+=(t3-2*t4+t5)*.5*join**2*curv1*np.array([-T1[1],T1[0]])
        q[u>join]=base[u>join,:2]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        good=np.r_[True,np.diff(arc)>1e-5];self.s=arc[good];self.xy=q[good]
        if len(self.s)<3:raise ValueError('parent route has no forward extent')
        self.line=LineString(self.xy); self.limits=speedmap.at(path,self.base+u[good],default)
        dx,dy=np.gradient(self.xy,self.s,axis=0).T
        angle=np.unwrap(np.arctan2(dy,dx));angle[0]=angle[1]+np.arctan2(np.sin(h+slip-angle[1]),np.cos(h+slip-angle[1]))
        self.head=angle-slip*np.exp(-self.s/2)
        self.curv=np.gradient(angle,self.s)
        self.cap=np.minimum(self.limits,np.sqrt(.70*comfort()[3]/np.maximum(np.abs(self.curv),.001)))
        self.actors=[];self.stop=self.s[-1]
        for token,poly in scene.red:
            hit=self.line.intersection(poly)
            if hit.is_empty:continue
            coords=shapely.get_coordinates(hit)
            if len(coords):
                entry=np.min(shapely.line_locate_point(self.line,shapely.points(coords)))
                if entry>1:self.stop=min(self.stop,max(0.,entry-e.car_footprint.vehicle_parameters.front_length-.5))
        for obj in scene.actors:
            pred=obj['pos']+TIME[:,None]*obj['vel'];points=shapely.points(pred)
            s=shapely.line_locate_point(self.line,points);d=shapely.distance(self.line,points)
            ph=np.interp(s,self.s,self.head)
            cosine=np.cos(obj['heading']-ph);sine=np.sin(obj['heading']-ph)
            width=(np.abs(sine)*obj['length']+np.abs(cosine)*obj['width'])/2
            length=(np.abs(cosine)*obj['length']+np.abs(sine)*obj['width'])/2
            relevant=(s>0.2)&(d<width+e.car_footprint.vehicle_parameters.width/2+.25)
            if relevant.any():
                self.actors.append((obj,s,length,relevant,cosine))
    def poses(self,s):
        return np.column_stack([np.interp(s,self.s,v) for v in [*self.xy.T,self.head]])
