"""Matched batch-LQR preview and continuous causal features. No offline score input."""
import numpy as np
from .r8_context import DT,TIME,comfort
from .r7_metric_bank import capture

from .r8_schema import BASE_NAMES,NAMES

def selectable_modes(features,enforce_gates):
    if not enforce_gates:return sorted(features)
    allowed=[m for m,x in features.items() if all(v>0 for v in x[:3])]
    # With no compliant four-second preview, let native PDM replan at every tick.
    # The suffix-overlap preference cannot establish feasibility.
    return sorted(allowed) if allowed else [0]

def evaluate_executable(pl,scene,geo,arrays,native,identities):
    modes=list(arrays);a=np.stack([arrays[m] for m in modes])
    sim=pl.preview_sim.simulate_proposals(a,scene.ego)
    scores=pl.preview_score.score_proposals(sim,scene.ego,pl._observation,pl._centerline,pl._route_lane_dict,pl._drivable_area_map,pl._map_api)
    raw=capture(pl.preview_score)
    ego=scene.ego.car_footprint.vehicle_parameters
    h=sim[:,:,2];u=np.stack((np.cos(h),np.sin(h)),axis=-1);normal=np.stack((-np.sin(h),np.cos(h)),axis=-1)
    centers=sim[:,:,:2]+u*ego.rear_axle_to_center
    t=TIME[:41]
    clearance=np.full(h.shape,100.);ttc=np.full(len(modes),8.);timegap=np.full(len(modes),20.); critical=[None]*len(modes)
    early_timegap=np.full(len(modes),20.)
    for obj in scene.actors:
        pos=obj['pos']+t[:,None]*obj['vel'];d=pos[None]-centers
        axes=[u,normal,np.array([np.cos(obj['heading']),np.sin(obj['heading'])]),np.array([-np.sin(obj['heading']),np.cos(obj['heading'])])]
        gaps=[]
        for axis in axes:
            dl=np.abs((d*axis).sum(-1))
            radius=ego.length/2*np.abs((u*axis).sum(-1))+ego.width/2*np.abs((normal*axis).sum(-1))
            radius+=obj['length']/2*np.abs((axes[2]*axis).sum(-1))+obj['width']/2*np.abs((axes[3]*axis).sum(-1))
            gaps.append(dl-radius)
        sep=np.max(gaps,axis=0)
        for i in range(len(modes)):
            if sep[i].min()<clearance[i].min():critical[i]=obj['id']
        clearance=np.minimum(clearance,sep)
        closing=-np.diff(sep,axis=1)/DT
        eta=np.divide(np.maximum(sep[:,:-1],0),np.maximum(closing,.01))
        eta=np.where((closing>.35)&(sep[:,:-1]<20),eta,8.)
        ttc=np.minimum(ttc,np.minimum(eta.min(1),np.where(sep<=0,t,8).min(1)))
        s=(d*u).sum(-1);lat=np.abs((d*normal).sum(-1));longgap=s-(ego.length+obj['length'])/2
        gap_series=np.where((s>0)&(lat<(ego.width+obj['width'])/2),np.maximum(0,longgap)/np.maximum(1.,sim[:,:,3]),20.)
        timegap=np.minimum(timegap,gap_series.min(1))
        early_timegap=np.minimum(early_timegap,gap_series[:,:11].min(1))
    amin,amax,jmax,_=comfort()
    # Ego center acceleration includes rotational terms, consistent with the center metric.
    acc=sim[:,:,5]-ego.rear_axle_to_center*sim[:,:,9]**2
    past=scene.hist[-4:-1,2]
    prior=np.concatenate([np.tile(past,(len(modes),1)),acc],axis=1)
    jerk=np.diff(prior,axis=1)/DT
    peak=np.max(np.abs(jerk[:,max(0,len(past)-1):]),axis=1)
    histj=(scene.hist[-1,2]-scene.hist[-2,2])/max(.01,(scene.times[-1]-scene.times[-2])*1e-6) if len(scene.times)>1 else 0.
    lead_gap=100.;lead_v=0.;entry=exit_=8.;dv=0.;actor_id=None
    for obj,s,length,mask,cos in geo.actors:
        if mask[0] and s[0]-length[0]<lead_gap and abs(cos[0])>.65:
            lead_gap=s[0]-length[0]-ego.front_length;lead_v=float(np.linalg.norm(obj['vel']));actor_id=obj['id']
            dv=float(np.linalg.norm(obj['vel']-obj['measured']))
        elif abs(cos[np.flatnonzero(mask)[0]])<=.65 and TIME[mask][0]<entry:
            entry,exit_=TIME[mask][[0,-1]]
    angle=float(geo.poses(np.array([min(30.,geo.s[-1])]))[0,2]-geo.head[0])
    features={}; reasons={}
    for i,m in enumerate(modes):
        suf=0.
        if scene.previous:
            ts,last=scene.previous;d0=(scene.timestamp-ts)*1e-6
            if d0<2:
                xy=np.stack([np.interp(TIME[:11]+d0,TIME,v) for v in last[:,:2].T],axis=1)
                suf=float(np.linalg.norm(a[i,:11,:2]-xy,axis=1).mean())
        features[m]=[float(x) for x in [*raw[i,:6],scores[i],ttc[i],np.min(clearance[i]),jmax-peak[i],
              min(amax-acc[i].max(),acc[i].min()-amin),acc[i,1]-acc[i,0],sim[i,:,3].mean(),suf,timegap[i],
              np.abs(acc[i]).max(),peak[i],identities.get('fraction',1.),geo.v0,geo.a0,histj,lead_gap,lead_v,
              entry,exit_,len(scene.actors),int(geo.stop<geo.s[-1]-.05),np.arctan2(np.sin(angle),np.cos(angle)),geo.limits[0],
              sim[i,10,3]-sim[i,0,3],dv,1.,m]]
        if pl.recipe['version']>=2:
            o=next((z for z in scene.actors if z['id']==critical[i]),None)
            axes=np.stack((u[i,0],normal[i,0]))
            rel=axes@(o['pos']-centers[i,0]) if o is not None else [100.,100.]
            velocity=axes@o['vel'] if o is not None else [0.,0.]
            # Current track velocity vs the recent displacement velocity (mean over 0.3s).
            # Under constant acceleration their difference is a * half the observed interval.
            span=(scene.times[-1]-scene.times[-4])*1e-6 if len(scene.times)>=4 else 0.
            observed=float(u[i,0]@(o['vel']-o['measured'])*2/span) if o is not None and span>.05 else 0.
            overlaps=np.flatnonzero(clearance[i]<=0.)
            features[m]+=[float(z) for z in (o is not None and critical[i]==actor_id,o is not None and critical[i]==critical[0],
                *rel,*velocity,observed,clearance[i,:11].min(),early_timegap[i],
                abs(jerk[i,len(past):len(past)+10]).max(),TIME[overlaps[0]] if len(overlaps) else 4.1,
                geo.curv[0],np.linalg.norm(sim[i,10,:2]-sim[i,0,:2]))]
        assert len(features[m])==len(NAMES if pl.recipe['version']>=2 else BASE_NAMES) and np.isfinite(features[m]).all()
        reasons[m]=dict(closest_actor=critical[i],lead_actor=actor_id,
                       forecast_horizon_s=4.,first_second_xy=sim[i,10,:2].tolist(),
                       first_second_speed=float(sim[i,10,3]))
    return features,reasons

def fixed_score(x,version):
    d=dict(zip(NAMES,x))
    m=d['collision']*d['dac']*d['direction']
    t=np.clip((d['ttc_s']-.4)/3.,0,1)
    buffer=np.clip((d['min_clear_m']+.2)/2.5,0,1)
    comfort_score=(np.clip(.75+d['jerk_margin']/4,0,1)+np.clip(.72+d['acc_margin']/2.5,0,1))/2
    progress=np.clip(d['progress_m']/max(3.,min(d['limit'],max(4.,d['current_speed']+2))*4),0,1)
    if version>=2:
        headway=np.clip(d['early_timegap_s']/1.3,0,1)
        early_margin=np.clip(1.15-d['early_peak_jerk']/6,0,1)
        conflict=np.clip(d['first_overlap_s']/3.,0,1)
        return float(m*(.27*progress+.19*t+.09*buffer+.10*headway+.14*d['pdm_ttc']+
                        .08*conflict+.08*comfort_score+.05*early_margin)-.005*min(d['suffix_error_m'],4))
    return float(m*(.29*progress+.28*t+.13*buffer+.24*comfort_score+.06*d['pdm_ttc'])-.008*min(d['suffix_error_m'],4))
