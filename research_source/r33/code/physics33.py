"""Current-observation collision projections and measurable stopping using the installed controller."""
import copy
import math
import numpy as np
from time import perf_counter

def actors(obs):
    return [(str(o.track_token),o.tracked_object_type.name,float(o.center.x),float(o.center.y),float(o.center.heading),
             float(o.box.length),float(o.box.width),tuple(map(float,o.velocity.array)) if hasattr(o,"velocity") else (0.,0.))
            for o in obs.tracked_objects.tracked_objects]

def speeds(rows,history,clocks,correct=False):
    """The forecast can use supported pedestrian displacement. Never mutate a simulator observation."""
    older={}
    for t,frame in zip(clocks,history):
        dt=(clocks[-1]-t)*1e-6
        if .5<=dt<=1.000001:
            for row in frame:
                if row[1]=="PEDESTRIAN":older.setdefault(row[0],(row,dt))
    out=[];evidence=[]
    for track,kind,x,y,h,l,w,vel in rows:
        vx,vy=vel
        if track in older and kind=="PEDESTRIAN" and math.hypot(vx,vy)<=.1:
            past,span=older[track];estimate=[(x-past[2])/span,(y-past[3])/span]
            if math.hypot(*estimate)>=.3:
                evidence.append(dict(track=track,reported=[vx,vy],by_displacement=estimate,past_xy=list(past[2:4]),xy=[x,y],support_s=span))
                if correct:vx,vy=estimate
        out.append((track,kind,x,y,h,l,w,(vx,vy)))
    return out,evidence

def risk(path,rows,vehicle,dt=.1):
    """Return signed box separation and impact speed from ego rollout and current track hypotheses."""
    path=np.asarray(path);n=len(path);t=np.arange(n)*dt
    h=path[:,2];x=np.cos(h);y=np.sin(h);cx=path[:,0]+vehicle.rear_axle_to_center*x;cy=path[:,1]+vehicle.rear_axle_to_center*y
    hx,hy=vehicle.length/2.,vehicle.width/2.
    # Exclude only tracks whose circumscribed boxes cannot reach the trace at any sample.
    reach=float(np.max(np.hypot(cx-cx[0],cy-cy[0])))+math.hypot(hx,hy)
    near=[r for r in rows if math.hypot(r[2]-cx[0],r[3]-cy[0])<=reach+math.hypot(r[5],r[6])*.5+math.hypot(*r[7])*t[-1]+2.]
    if not near:
        return dict(first_s=None,first_track=None,first_kind=None,impact_speed_mps=None,first_cycle_gap_m=None,min_gap_m=None,initial_overlap=False,contacts=[])
    a=np.array([[*r[2:7],*r[7]] for r in near],float)
    ah=np.cos(a[:,2,None]);av=np.sin(a[:,2,None]);ax=a[:,3,None]/2.;ay=a[:,4,None]/2.
    dx=a[:,0,None]+a[:,5,None]*t-cx;dy=a[:,1,None]+a[:,6,None]*t-cy
    c=np.abs(ah*x+av*y);s=np.abs(av*x-ah*y)
    gap=np.maximum.reduce((np.abs(dx*x+dy*y)-hx-ax*c-ay*s,np.abs(dy*x-dx*y)-hy-ax*s-ay*c,
                           np.abs(dx*ah+dy*av)-ax-hx*c-hy*s,np.abs(dy*ah-dx*av)-ay-hx*s-hy*c))
    evidence=[]
    for j in np.flatnonzero((gap<=0.).any(axis=1)):
        hit=int(np.flatnonzero(gap[j]<=0.)[0]);r=near[j]
        evidence.append(dict(track=r[0],type=r[1],k=hit,t_s=float(t[hit]),initial_gap_m=float(gap[j,0]),
                             ego_mps=float(np.hypot(path[hit,3],path[hit,4])),min_m=float(np.min(gap[j]))))
    evidence.sort(key=lambda x:(x["k"],x["track"]));first=evidence[0] if evidence else None
    return dict(first_s=first["t_s"] if first else None,first_track=first["track"] if first else None,first_kind=first["type"] if first else None,
                impact_speed_mps=first["ego_mps"] if first else None,first_cycle_gap_m=float(gap[:,:min(n,11)].min()),
                min_gap_m=float(gap.min()),initial_overlap=bool((gap[:,0]<=0.).any()),contacts=evidence)

def aligned(previous,ego,dt=.1,count=31):
    """Shift the previously issued polyline onto the current measured pose for the cheap event monitor."""
    if previous is None:return None
    clock,p=previous;p=np.asarray(p);first=int(np.rint((int(ego.time_us)-clock)*1.e-6/dt))
    if first<0 or first+count>len(p):return None
    a=p[first:first+count].copy();origin=a[0,:2].copy()
    delta=ego.rear_axle.heading-a[0,2];c,s=math.cos(delta),math.sin(delta)
    a[:,:2]=(a[:,:2]-origin)@np.array([[c,s],[-s,c]])+[ego.rear_axle.x,ego.rear_axle.y]
    a[:,2]+=delta;a[0,3]=ego.dynamic_car_state.rear_axle_velocity_2d.x
    return a

def native_trajectory(a,clocks,vehicle):
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_states
    return InterpolatedTrajectory(state_array_to_ego_states(np.asarray(a),[TimePoint(int(t)) for t in clocks],vehicle))

class TrackerForecast:
    def __init__(self,controller):
        # Unbound class methods and isolated instances avoid touching official tracker instrumentation.
        self.tracker=copy.deepcopy(controller._tracker)
        self.plant=copy.deepcopy(controller._motion_model)
        self.settings=dict(tracker=type(self.tracker).__name__,plant=type(self.plant).__name__,
            accel_filter_tau_s=float(self.plant._accel_time_constant),steering_filter_tau_s=float(self.plant._steering_angle_time_constant),
            max_steering_rad=float(self.plant._max_steering_angle),tracker_dt_s=float(self.tracker._discretization_time),
            lookahead_steps=int(self.tracker._tracking_horizon))
    def trace(self,ego,trajectory,step,n=40):
        from nuplan.common.actor_state.state_representation import TimePoint
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
        states=[ego];controls=[];dt=TimePoint(100000)
        for j in range(n):
            current=states[-1];start=SimulationIteration(current.time_point,step+j);end=SimulationIteration(current.time_point+dt,step+j+1)
            u=type(self.tracker).track_trajectory(self.tracker,start,end,current,trajectory)
            controls.append([float(u.rear_axle_acceleration_2d.x),float(u.tire_steering_rate)])
            states.append(self.plant.propagate_state(current,u,dt))
        return ego_states_to_state_array(states),np.asarray(controls)

def stop_trajectory(ego,pl):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_emergency_brake import PDMEmergencyBrake
    if not hasattr(pl,"_r33_stop_generator"):
        pl._r33_stop_generator=PDMEmergencyBrake(trajectory_sampling=TrajectorySampling(num_poses=80,interval_length=.1),
                                                 max_long_accel=2.40,min_long_accel=-8.)
    return pl._r33_stop_generator._generate_trajectory(ego)

def footprint_trace(projection,states,vehicle):
    if projection is None or projection.road is None:return None
    from shapely.geometry import Polygon
    corners=np.array([[1,1],[1,-1],[-1,-1],[-1,1]],float)*[vehicle.length*.5,vehicle.width*.5]
    for x,y,h in states[:,:3]:
        c,s=math.cos(h),math.sin(h);ctr=[x+vehicle.rear_axle_to_center*c,y+vehicle.rear_axle_to_center*s]
        box=corners@np.array([[c,s],[-s,c]])+ctr
        if not projection.road.covers(Polygon(box)):return False
    return True
