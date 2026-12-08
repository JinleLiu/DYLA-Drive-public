"""One shared physical menu, numeric formula and candidate ID binding for both arms."""
import math
import numpy as np
from options32 import packet,utility,clip
from observable31 import round_fields

def delta(a,b,steps=11):
    a=a[:steps];b=b[:steps]
    return float(np.linalg.norm(a[:,:2]-b[:,:2],axis=1).max()),float(np.linalg.norm(a[:,3:5]-b[:,3:5],axis=1).max())

def distinct(a,b):
    dx,dv=delta(a,b)
    return dx>=.2 or dv>=.3

def evaluate(observation,c):
    value,terms=utility(observation,c)
    predicted=c.get('direction_min4_m')
    risk=max(0.,-predicted-2.) if predicted is not None else 0.
    terms['occupied_lane_direction']=-.8*clip(risk/4.)
    obligations=c.get('conflict_order') or []
    terms['visible_conflict_order']=-.45*float(any(v['order']=='conflict' for v in obligations))
    return sum(terms.values()),terms

def reasons(c,geo):
    missing=[]
    if c is None:return ['not_in_native_eligible_set']
    if c['collision_pass']<1.:missing.append('PDM_collision')
    if c['drivable_pass']<1.:missing.append('PDM_drivable_area')
    if geo['body_all_drivable'] is False:missing.append('body_leaves_drivable_area')
    # A protected baseline is always available; replacements cannot introduce a predicted immediate box overlap.
    if c['first_overlap_s'] is not None and c['first_overlap_s']<=1.:missing.append('visible_box_overlap_within_first_second')
    if c['clearance_1s_m']<=0.:missing.append('nonpositive_first_cycle_separation')
    return missing

def build(event,previews,quality):
    rows=event['rows'];q=int(quality)
    lookup={int(m):r for m,r in rows.items()}
    view=event['observations'];deltas={};gate={}
    for m,r in lookup.items():
        why=reasons(r['facts'],r['geometry'])
        if event['protected'] and m!=q:why.append('active_right_of_way_or_brake')
        if not r['eligible'] and 'not_in_native_eligible_set' not in why:why.append('not_native_eligible')
        if m!=q and not distinct(previews[m],previews[q]):why.append('same_first_cycle_motion')
        gate[m]=why
        deltas[m]=delta(previews[m],previews[q])
    options=[m for m in lookup if m!=q and not gate[m]]
    # Prefer verifiable route coverage. Retain a physically different second alternative with a different balance
    # of progress and stopping room. Candidate selection never uses the eventual closed-loop score.
    obs,_=packet(view,[(q,lookup[q]['facts'])],q)
    def rank(m):
        v,_=evaluate(obs,lookup[m]['facts'])
        return (v,-m)
    chosen=[q]
    if options:
        first=max(options,key=rank);chosen.append(first)
        other=[m for m in options if m!=first and distinct(previews[m],previews[first])]
        if other:
            chosen.append(max(other,key=lambda m:(min(delta(previews[m],previews[x])[0] for x in chosen),rank(m))))
    obs,mapping=packet(view,[(m,round_fields(lookup[m]['facts'])) for m in chosen],q)
    scores={c['id']:evaluate(obs,c) for c in obs['candidates']}
    winner=max(scores,key=lambda i:(scores[i][0],mapping[i]==q,i))
    return obs,mapping,winner,scores,gate,deltas
