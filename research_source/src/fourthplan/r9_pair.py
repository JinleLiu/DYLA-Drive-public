"""Common blinded candidate measurements and an inexpensive deterministic teacher."""
import math
import numpy as np
from .r8_schema import NAMES
from .r9_facts import FACT_KEYS

REL=('following','crossing','merging','clear','unknown')
OUT=('collision','ttc','progress','comfort','speed','none')
PREF=('left','right','tie','unknown')
ORDER=('actor_first','ego_first','together','missing')
KEYS=('current_speed','current_acc','current_jerk','limit','red_ahead','lead_gap','lead_speed','conflict_entry_s',
      'pdm_ttc','progress_m','early_clear_m','early_timegap_s','early_peak_jerk','acc_margin','speed_recovery','first_overlap_s','turn_angle')
def fields(action):
    base=dict(zip(NAMES,action['base'])); rel=dict(zip(FACT_KEYS,action['relations']))
    return {**{k:round(float(base[k]),3) for k in KEYS},**{k:round(float(v),3) for k,v in rel.items()},'actor_slot':action['actor_slot']}

def relation(x):
    if not x['critical_present'] or x['distance_m']>40:return 'clear'
    if abs(x['lateral_mps'])>1.0 and abs(x['lateral_mps'])>abs(x['forward_mps'])*.65:return 'crossing'
    if abs(x['lat_m'])<3.2 and x['long_m']>0:return 'following'
    if abs(x['lateral_mps'])>.35:return 'merging'
    return 'unknown'

def order(x):
    if min(x['ego_arrival_s'],x['actor_arrival_s'])<0:return 'missing'
    gap=x['arrival_gap_s']
    return 'together' if abs(gap)<=.3 else ('actor_first' if gap<0 else 'ego_first')

def rule(left,right):
    # Hard commitments are made only for an observed gap or a numerically large comfort/progress difference.
    a,b=fields(left),fields(right)
    r=relation(min((a,b),key=lambda x:x['closest_separation_m']))
    def merit(x):
        safety=min(1,max(0,x['early_clear_m'])/3)+min(1,max(0,x['early_timegap_s'])/1.5)+x['pdm_ttc']
        return np.array([safety, -max(0,x['early_peak_jerk']-4)/8, x['progress_m']/max(4,4*x['limit'])])
    d=merit(b)-merit(a)
    if abs(d[0])>.14:ix=0;component='ttc'
    elif abs(d[1])>.22:ix=1;component='comfort'
    elif abs(d[2])>.07:ix=2;component='progress'
    else:ix=None;component='none'
    chosen='tie' if ix is None else ('right' if d[ix]>0 else 'left')
    obj=min((a,b),key=lambda x:x['closest_separation_m'])['actor_slot']
    return dict(relation=r,object=int(obj),preference=chosen,component=component,left_order=order(a),right_order=order(b),confidence=.5 if ix is None else .75)

def vector(action):
    x=fields(action)
    # Actor-slot integers serve only as within-frame identifiers and never enter the learner.
    return np.array([x[k] for k in (*KEYS,*FACT_KEYS)],dtype=np.float32)
