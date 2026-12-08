"""Pre-registered Old proposal and limited progression veto using observable four-second previews."""
import numpy as np
import shapely

def relationship(scene,path,states,cfg):
    v=scene.ego.car_footprint.vehicle_parameters
    h=states[:,:,2];u=np.stack((np.cos(h),np.sin(h)),-1);n=np.stack((-np.sin(h),np.cos(h)),-1)
    center=states[:,:,:2]+v.rear_axle_to_center*u
    line=path.linestring
    s=shapely.line_locate_point(line,shapely.points(states[:,:,:2]))
    route=s-s[:,[0]];max_s=s.max()+v.front_length+2.;min_s=s[0,0]-v.rear_length
    t=.1*np.arange(states.shape[1]);width=v.width/2
    occ=np.zeros(len(t),bool);near=False;critical=None
    for obj in scene.actors:
        pos=obj['pos']+t[:,None]*obj['vel'];d=pos[None,:,:]-center
        direction=np.array([np.cos(obj['heading']),np.sin(obj['heading'])]);side=np.array([-direction[1],direction[0]])
        gaps=[]
        for ax in (u,n,direction,side):
            r=.5*(v.length*abs((u*ax).sum(-1))+v.width*abs((n*ax).sum(-1))+obj['length']*abs((direction*ax).sum(-1))+obj['width']*abs((side*ax).sum(-1)))
            gaps.append(abs((d*ax).sum(-1))-r)
        sep=np.max(gaps,axis=0)
        # Only forward/conflicting objects. A rear parked car is not evidence of priority on the route ahead.
        if float((d[0,0]*u[0,0]).sum()) < -v.rear_length and float(np.linalg.norm(obj['vel']))<.3:continue
        curr=float(sep[0,0]);near|=curr<cfg['near_gap_m']
        gm=sep[:,1:].min(1);future=float(min(gm))
        if critical is None or future<critical['priority_gap_m']:
            critical=dict(priority_gap_m=future,current_gap_m=curr,base_future_gap_m=float(gm[0]),challenge_future_gap_m=float(gm[1]),
                 base_future_min_t_s=.1*(1+int(np.argmin(sep[0,1:]))),challenge_future_min_t_s=.1*(1+int(np.argmin(sep[1,1:]))),
                 object_ref=str(obj['id']),observed_speed_mps=float(np.linalg.norm(obj['vel'])))
        if float(np.linalg.norm(pos[0]-center[0,0]))>max(20.,np.max(route)+15.):continue
        pts=shapely.points(pos);along=shapely.line_locate_point(line,pts);lateral=shapely.distance(line,pts)
        # Bounding disk, conservatively including cross-traffic orientation.
        radius=.5*float(np.hypot(obj['width'],obj['length']))
        occ|=(along+radius>=min_s)&(along-radius<=max_s)&(lateral<=width+radius+.25)
    unoccupied=np.flatnonzero(occ);release_index=int(unoccupied[-1]+1) if len(unoccupied) else 0
    released=release_index<len(t) and t[-1]-t[release_index]>=cfg['minimum_release_s']
    red=bool(scene.red)
    j=min(release_index,len(t)-1);rise=route[:,-1]-route[:,j]
    # Terminal velocity projected on route; trajectory heading can differ from the route tangent.
    headings=path.interpolate(np.clip(s[:,-1],0,path.length),as_array=True)[:,2]
    vel=states[:,-1,3]*np.cos(h[:,-1]-headings)-states[:,-1,4]*np.sin(h[:,-1]-headings)
    return dict(current_near=bool(near),critical=critical,route_signal_observed=red,conflict_occupied_now=bool(occ[0]),occupied_last_second=bool(occ[-10:].any()),release_s=float(t[j]) if released else None,clear_tail_s=float(t[-1]-t[j]) if released else 0.,
        route_progress_m=route[:,-1].tolist(),post_release_progress_m=rise.tolist(),release_speed_mps=states[:,j,3].tolist(),terminal_route_speed_mps=vel.tolist(),release_state='red' if red else 'persistent_conflict' if not released else 'predicted_clear' if len(unoccupied) else 'open_throughout')
def decision(x,c):
    if not x['eligible']:return False,False,'ineligible'
    delta=abs(x['pluto_d1']-x['base_d1']);b=x['base_ttc'];p=x['pluto_ttc']
    old=delta>=c['old_displacement_m'] or (b<c['old_ttc_s'] and p>=b+c['old_ttc_relief_s'])
    if not old:return False,False,'no_old_proposal'
    f=x['relation'];z=c['veto'];a=f['critical'];clear=f['release_state'] in ('open_throughout','predicted_clear')
    if f['current_near']:return True,False,'retain_current_proximity'
    if not clear:return True,False,'retain_signal_or_unresolved_conflict'
    if a and a['base_future_gap_m']<z['future_conflict_gap_m'] and a['challenge_future_gap_m']-a['base_future_gap_m']>=z['hazard_relief_m'] or (b<z['ttc_hazard_s'] and p>=b+c['old_ttc_relief_s']):
        return True,False,'retain_future_risk_relief'
    if a and min(a['challenge_future_gap_m'],a['base_future_gap_m'])<z['clear_gap_m']:return True,False,'retain_uncertain_clearance'
    bp,pp=f['post_release_progress_m'];bv,pv=f['terminal_route_speed_mps']
    veto=(bp>=z['min_reference_progress_m'] and bp-pp>=z['min_lost_progress_m'] and bv-pv>=z['min_lost_speed_mps'] and pv<=z['clear_speed_mps'])
    return True,bool(veto),'veto_open_route_recovery' if veto else 'retain_no_clear_recovery_cost'
