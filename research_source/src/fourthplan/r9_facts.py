"""Action-specific causal measurements from the existing shared LQR preview and observed actors."""
import numpy as np
from .r8_schema import NAMES

FACT_KEYS=('long_m','lat_m','forward_mps','lateral_mps','distance_m','ego_arrival_s','actor_arrival_s',
           'arrival_gap_s','closest_separation_m','time_of_closest_s','ego_displacement_1s_m','critical_present')
def actors_from(inp):
    ego,obs=inp.history.current_state
    center=ego.center
    h=center.heading
    axes=np.array([[np.cos(h),np.sin(h)],[-np.sin(h),np.cos(h)]])
    origin=center.point.array
    rows=[]
    for o in obs.tracked_objects.tracked_objects:
        dp=axes@(o.center.point.array-origin)
        if np.linalg.norm(dp)>110:continue
        vel=getattr(o,'velocity',None)
        v=axes@vel.array if vel is not None else np.zeros(2)
        rows.append((float(np.linalg.norm(dp)),str(o.track_token),dp,v,float(o.box.length),float(o.box.width)))
    rows.sort(key=lambda a:(a[0],a[1]))
    return rows,origin,axes,ego.car_footprint.vehicle_parameters.rear_axle_to_center

def capture(inp,features,simulated):
    actors,origin,axes,offset=actors_from(inp);t=np.arange(41)*.1
    result={}; lookup={i+1:a[1] for i,a in enumerate(actors)}
    for idx,(mode,x) in enumerate(features.items()):
        s=simulated[idx,:41]; center=s[:,:2]+offset*np.stack((np.cos(s[:,2]),np.sin(s[:,2])),axis=1)
        local=(center-origin)@axes.T
        best=None
        for n,(distance,token,dp,v,length,width) in enumerate(actors):
            # Same-time center separation used to select a relevant actor; polygon gates remain the frozen PDM gates.
            future=dp+t[:,None]*v
            sep=np.linalg.norm(local-future,axis=1)
            ti=int(sep.argmin())
            priority=(float(sep[ti]),distance,n)
            if best is None or priority<best[0]:best=(priority,n,dp,v,ti,future)
        travel=float(np.linalg.norm(local[10]-local[0]))
        if best is None:vals=[0.,0.,0.,0.,110.,-1.,-1.,0.,110.,-1.,travel,0.];slot=0
        else:
            (clearance,distance,n),_,dp,v,ti,future=best
            # Arrival order only when the two swept center paths approach the same small region.
            grid=np.linalg.norm(local[:,None,:]-future[None,:,:],axis=2)
            ei,ai=np.unravel_index(int(grid.argmin()),grid.shape)
            available=grid[ei,ai]<=3. and np.linalg.norm(v)>.35
            et,at=(float(t[ei]),float(t[ai])) if available else (-1.,-1.)
            vals=[*dp,*v,distance,et,at,at-et if available else 0.,clearance,float(t[ti]),travel,1.]
            slot=n+1
        result[int(mode)]=dict(base=[float(v) for v in x],relations=[float(v) for v in vals],actor_slot=slot)
    return result,lookup

def instrument(pl):
    impl=pl.preview_sim.simulate_proposals
    def measured(*args,**kwargs):
        value=impl(*args,**kwargs)
        pl.r9_preview=value
        return value
    pl.preview_sim.simulate_proposals=measured
    orig=pl._get_closed_loop_trajectory
    def observed(inp):
        pl.r9_input=inp
        return orig(inp)
    pl._get_closed_loop_trajectory=observed
    return pl

def ranked(features,eligible,version):
    from .r8_quality import fixed_score
    values={m:float(fixed_score(features[m],version)) if m in features else 0. for m in eligible}
    order=sorted(eligible,key=lambda m:(-values[m],m))
    return order,values
