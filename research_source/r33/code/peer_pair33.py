"""R33 peer development v1. Pure current-state comparison and explicit display permutations."""
import itertools
import math
from peer_facts33 import compact, physical_key

LETTERS = "ABC"


def bounded(x, lo=0., hi=1.):
    return min(hi, max(lo,x))


def risk_terms(c, obs):
    overlap = c["first_overlap_s"]
    clearance = c["clearance_1s_m"]
    ttc = c["ttc_s"]
    pdm_ttc = c["pdm_ttc"]
    def near(value, horizon):
        return None if value is None else bounded(1.-value/horizon)
    terms = dict(ttc=near(ttc,3.), box_overlap=near(overlap,4.) if overlap is not None else 0.,
                 first_clearance=near(clearance,1.5), native_ttc=None if pdm_ttc is None else 1.-pdm_ttc)
    closing = 0.
    for a in obs["actors"]:
        gap = a["route_ahead_m"]
        if gap is None or gap<=0:
            continue
        supported = a["motion_supported"]
        vx = a["reported_xy_mps"]
        if vx is None and not supported:
            continue
        # A history norm has no sign. Only the reported longitudinal velocity has a direction.
        actor_forward = vx[0] if vx else 0.
        stopping = obs["speed_mps"] + max(0.,obs["speed_mps"]**2 - max(0.,actor_forward)**2)/4.
        reserve = min(gap-2., gap-max(0.,stopping)*.25)
        closing = max(closing, bounded((c["move1_m"]-reserve)/max(2.,abs(gap))))
    terms["observed_closing"]=closing
    return terms


def numerical(obs, c):
    p=c["route_prefix"]
    scale=max(6.,4.*obs["speed_mps"]+5.)
    coverage=p["known_s"]/p["total_s"] if p["total_s"] else 0.
    forward=p["known_forward_m"]
    # Verified progress is a lower bound. For an unknown tail keep a bounded interval,
    # with a symmetric allowance only for measured but unassociated motion.
    known=0. if forward is None else bounded(forward/scale,-1.,1.)
    unverified=max(0., c["move4_m"]-(p["known_distance_m"] or 0.))
    allowance=bounded(unverified/scale)*(1.-coverage)
    progress_interval=[bounded(known-allowance,-1.,1.),bounded(known+allowance,-1.,1.)]
    goal=obs["task"]["goal_relative_m"]; endpoint=c["end_relative_m"]
    alignment=None
    if goal is not None and endpoint is not None:
        norm=math.hypot(*goal)
        if norm>1.:
            alignment=bounded((norm-math.dist(goal,endpoint))/scale,-1.,1.)
    risks=risk_terms(c,obs)
    terms=dict(native=.65*c["native_score"], known_progress=.65*known,
               uncertain_tail=-.12*(progress_interval[1]-progress_interval[0]),
               local_goal=0. if alignment is None else .12*alignment*(1. if obs["task"]["forward_route_to_goal"] else .35),
               opposed=-.8*bounded(-(c["direction_min4_m"] or 0.)/4.),
               continuous_ttc=-.75*(risks["ttc"] or 0.), native_ttc=-.16*(risks["native_ttc"] or 0.),
               visible_overlap=-.85*risks["box_overlap"], nearby_clearance=-.6*(risks["first_clearance"] or 0.),
               observed_closing=-.5*risks["observed_closing"], comfort=.12*c["comfort_pass"],
               jerk=-.04*bounded(c["early_jerk"]/5.), crossing=-.4*float(any(v["order"]=="conflict" for v in (c["conflict_order"] or []))),
               stall_progress=.25*max(0.,known) if obs["stalled_s"]>=1.5 else 0.)
    missing=[k for k,v in risks.items() if v is None]
    missing += [k for k,v in dict(local_goal=alignment,verified_progress=forward,direction=c["direction_min4_m"]).items() if v is None]
    return dict(value=sum(terms.values()),terms=terms,progress_interval=progress_interval,coverage=coverage,
                goal_alignment=alignment,risk=risks,missing=missing)


def plan(physical, anchor_slot, distinct, protected=False):
    anchor=physical_key(anchor_slot)
    if anchor not in physical["binding"]:
        raise ValueError("current-state anchor absent from original pool")
    # Both arms use these exact finite precision facts. Exact values and array digests remain in physical.
    obs=compact(physical["shared"]);facts=compact(physical["candidates"])
    scores={key:numerical(obs,c) for key,c in facts.items()}
    gate={}
    for key,row in physical["binding"].items():
        c=facts.get(key);why=[]
        if c is None or not row["native_admitted"]:why.append("native_admission")
        if c is not None:
            if c["collision_pass"]!=1. or c["drivable_pass"]!=1.:why.append("native_collision_or_surface")
            if c["route_prefix"]["legality"]=="violated":why.append("verified_map_violation")
            if c["first_overlap_s"] is not None and c["first_overlap_s"]<=1.:why.append("next_interval_overlap")
            if c["clearance_1s_m"] is None or c["clearance_1s_m"]<=0.:why.append("next_interval_clearance")
        gate[key]=why
    eligible=[k for k in scores if not gate[k]]
    base=dict(anchor=anchor,shared=obs,candidates=facts,scores=scores,gate=gate,eligible=eligible)
    if protected or not eligible:
        return dict(base,numeric=anchor,pair=[],event="active_numeric_protection" if protected else "no_verified_alternative",
                    requires_immediate_numeric=True)
    def ranking(k):return scores[k]["value"], k==anchor, -physical["binding"][k]["slot"]
    best=max(eligible,key=ranking)
    delta=scores[best]["value"]-scores[anchor]["value"] if anchor in scores else None
    if anchor in eligible and best!=anchor and (not distinct(best,anchor) or delta<.10):
        best=anchor
    others=[k for k in eligible if k!=best and distinct(k,best)]
    a=facts.get(anchor)
    prompt_emergency=bool(a and (gate[anchor] and anchor not in eligible or
        a["first_overlap_s"] is not None and a["first_overlap_s"]<=1.))
    if not others or prompt_emergency:
        why="immediate_numeric_risk" if prompt_emergency else "one_physical_action"
        return dict(base,numeric=best,pair=[],event=why,requires_immediate_numeric=prompt_emergency)
    other=anchor if anchor in others and facts[anchor]["route_prefix"]["task_compatibility"] in ("supported","partial") else max(others,key=ranking)
    keys=sorted((best,other))
    u,v=(facts[k] for k in keys)
    route_conflict=(u["route_prefix"]["task_compatibility"]!=v["route_prefix"]["task_compatibility"] or
                    abs((u["route_prefix"]["known_forward_m"] or 0.)-(v["route_prefix"]["known_forward_m"] or 0.))>=2.)
    alternatives=(abs(u["move1_m"]-v["move1_m"])>=.4 or abs(u["speed1_mps"]-v["speed1_mps"])>=.5 or
                  math.dist(u["end_relative_m"],v["end_relative_m"])>=1.5)
    kind="observed_stall" if obs["stalled_s"]>=1.5 else "route_tradeoff" if route_conflict else "motion_tradeoff" if alternatives else "no_material_task_tradeoff"
    return dict(base,numeric=best,pair=keys,event=kind,requires_immediate_numeric=False)


def presentations(keys, full=False):
    keys=tuple(sorted(keys))
    if len(keys)==2:
        orders=(keys,keys[::-1]); flips=((0,0),(1,1),(1,0),(0,1)) if full else ((0,0),(1,1))
        return [(orders[label],orders[order]) for label,order in flips]
    if len(keys)==3 and full:
        # All six physical presentation orders. Each of the three letters is used twice
        # for each physical candidate, independently of its position in the list.
        return [(keys[j%3:]+keys[:j%3], order) for j,order in enumerate(itertools.permutations(keys))]
    raise ValueError("unsupported presentation arity")


def render(menu, label_order, display_order, task=True):
    if set(label_order)!=set(display_order) or len(set(label_order))!=len(label_order):
        raise ValueError("presentation does not permute the same physical keys")
    labels=dict(zip(label_order,LETTERS)); mapping={letter:k for k,letter in labels.items()}
    shared=dict(menu["shared"]);rows=[]
    for key in display_order:
        c=dict(menu["candidates"][key])
        if not task:c.pop("route_prefix",None)
        rows.append(dict(id=labels[key],**c))
    if task:
        shared.update(numeric_default_id=labels.get(menu["numeric"]),anchor_candidate_id=labels.get(menu["anchor"]))
    else:
        shared.pop("task",None)
        shared["actors"]=[{k:v for k,v in a.items() if k not in ("history_s","frames","motion_supported","same_track_speed_mps","speed_difference_mps","velocity_unavailable")} for a in shared["actors"]]
    return dict(shared,candidates=rows),mapping


def consensus(replies, default):
    if len(replies)!=2 or any(k is None for k in replies):
        return default,"unavailable_reply"
    if replies[0]!=replies[1]:
        return default,"presentation_disagreement"
    return replies[0],"physical_agreement"
