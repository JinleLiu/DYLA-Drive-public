"""Directed exit support and clock-qualified local closing time on the visible tracker only."""
import math
import numpy as np
from shapely import wkb
from shapely.geometry import Point, Polygon

from peer_facts33 import physical_key
from crossing_choice33 import attach, evidence, prefer
from entry33 import compare_entry

def directed_edges(tile,projection,trace,vehicle):
    steps=projection.trace(trace,vehicle)["rows"]
    edges=projection.edges
    start=steps[0]["occupants"]
    # An off-list lane can feed a goal-connected connector, but no legality is inferred for a lateral move.
    source=[key for key in start if key.startswith("l/")]
    targets=set(s for k in source for s in edges[k]["successors"] if s in edges and s.startswith("c/") and
                edges[s]["in_route"] and edges[s]["goal_reachable"])
    observations=[]
    length,width,offset=vehicle
    for link in sorted(targets):
        exits=[s for s in edges[link]["successors"] if s in edges and s.startswith("l/") and
               edges[s]["in_route"] and edges[s]["goal_reachable"]]
        pavement=wkb.loads(edges[link]["polygon"],hex=True)
        out_polys={s:wkb.loads(edges[s]["polygon"],hex=True) for s in exits}
        samples=[]
        for j,(state,row) in enumerate(zip(trace,steps)):
            heading=float(state[2])
            u=np.array([math.cos(heading),math.sin(heading)])
            v=np.array([-u[1],u[0]])
            center=state[:2]+offset*u
            rear=center-length*.5*u
            corners=[center+du*length*.5*u+dv*width*.5*v for du,dv in ((1,1),(-1,1),(-1,-1),(1,-1))]
            car=Polygon(corners)
            choices={e:da for e,s,d,da in projection.candidates(center,heading) if abs(da)<=math.pi/3}
            leaving=[e for e in exits if e in choices]
            samples.append(dict(tick=j,enters=link in choices,center_out=leaving,
                rear_out=[e for e in leaving if out_polys[e].covers(Point(rear))],
                box_inner=[e for e in leaving if out_polys[e].covers(car)],
                intersects_link=bool(pavement.intersects(car)),drivable=row["body_on_drivable"]))
        entry=next((r["tick"] for r in samples if r["enters"]),None)
        def sustained(field):
            if entry is None:return None
            return next((j for j in range(entry,len(samples)) if all(r[field] for r in samples[j:])),None)
        clear=None
        if entry is not None:
            clear=next((j for j in range(entry,len(samples)) if all(
                    r["center_out"] and r["rear_out"] and not r["intersects_link"] for r in samples[j:])),None)
        continuous=entry is not None and all(r["enters"] or r["center_out"] for r in samples[entry:])
        observations.append(dict(connector=link,exits=exits,entry=entry,center_exit=sustained("center_out"),
            rear_exit=sustained("rear_out"),whole_box_in_receiver=sustained("box_inner"),cleared_link=clear,
            continuously_goal_aligned_after_entry=continuous,whole_body_measured_drivable=all(r["drivable"] is True for r in samples),
            final_speed=float(np.linalg.norm(trace[-1,3:5])),samples=samples))
    return dict(start=start,start_has_unique_observed_lane=len(start)==len(source)==1,
        destination_search_complete=tile["goal_search_complete"],current_goal_route=any(edges[x]["in_route"] and
           edges[x]["goal_reachable"] for x in start),links=observations)

def separation(trace,dimensions,actor):
    length,width,offset=dimensions
    heading=trace[:,2]
    forward=np.stack((np.cos(heading),np.sin(heading)),axis=-1)
    left=np.stack((-np.sin(heading),np.cos(heading)),axis=-1)
    center=trace[:,:2]+offset*forward
    h=actor[4]
    other=np.array([np.cos(h),np.sin(h)])
    lateral=np.array([-np.sin(h),np.cos(h)])
    sec=np.arange(len(trace))*.1
    d=np.asarray(actor[2:4])+sec[:,None]*np.asarray(actor[7] or [0.,0.])-center
    values=[]
    for axis in (forward,left,other,lateral):
        radius=length/2*np.abs((forward*axis).sum(-1))+width/2*np.abs((left*axis).sum(-1))
        radius+=actor[5]/2*np.abs((other*axis).sum(-1))+actor[6]/2*np.abs((lateral*axis).sum(-1))
        values.append(np.abs((d*axis).sum(-1))-radius)
    return np.max(values,axis=0)

def locate(trace,vehicle,actors):
    assert len(trace)==41
    if not actors:
        return dict(ttc_s=8.,signed_gap_m=100.,first_cycle_gap_m=100.,projected_overlap_s=None,
            minimum_local_eta=None,first_cycle_min_local_eta_s=8.,earliest_tangent_from_now_s=8.)
    gaps=np.stack([separation(trace,vehicle,actor) for actor in actors])
    sample=np.arange(41)*.1
    closing=-np.diff(gaps,axis=1)/.1
    eligible=(closing>.35)&(gaps[:,:-1]<20.)
    ratios=np.divide(np.maximum(gaps[:,:-1],0),np.maximum(closing,.01))
    eta=np.where(eligible,ratios,8.)
    i,j=map(int,np.unravel_index(np.argmin(eta),eta.shape))
    witness=None
    if eta[i,j]<8.:
        witness=dict(track=actors[i][0],category=actors[i][1],reported_velocity=actors[i][7],
            local_eta_s=float(eta[i,j]),relative_sample=j,sample_start_s=sample[j],
            sample_plus_local_eta_s=float(sample[j]+eta[i,j]),signed_gap_m=float(gaps[i,j]),
            rate_mps=float(closing[i,j]),whole_horizon_min_gap_m=float(gaps[i].min()),
            visible_xy=actors[i][2:4],profile_m=gaps[i].tolist())
    overlap=np.flatnonzero((gaps<=0.).any(axis=0))
    hit=float(sample[overlap[0]]) if len(overlap) else None
    return dict(ttc_s=min(8.,float(eta.min()),hit if hit is not None else 8.),signed_gap_m=min(100.,float(gaps.min())),
        first_cycle_gap_m=min(100.,float(gaps[:,:11].min())),projected_overlap_s=hit,minimum_local_eta=witness,
        first_cycle_min_local_eta_s=min(8.,float(eta[:,:10].min())),
        earliest_tangent_from_now_s=min(8.,float((eta+sample[:-1]).min())))


def compare_exit(owner,item,tile,previews,physical,anchor,different,protected):
    primary,menu=compare_entry(owner,item,tile,previews,physical,anchor,different,protected)
    facts={}
    origin=previews[anchor][0,:2]
    actors=sorted((r for r in owner.current_rows if np.linalg.norm(np.asarray(r[2:4])-origin)<=110.),
                  key=lambda r:r[0])
    for slot,trace in previews.items():
        reach=directed_edges(tile,owner.projector,trace,item["vehicle"])
        risk=locate(trace,item["vehicle"],actors)
        facts[physical_key(slot)]=evidence(reach,risk)
    enriched=attach(primary,facts)
    from peer_v2_33 import resolve
    revised=resolve(enriched,anchor,different,protected)
    assert revised["pair"]==menu["pair"] and revised["numeric"]==menu["numeric"]
    return enriched,prefer(revised)
