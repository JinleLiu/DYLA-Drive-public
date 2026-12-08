"""Anonymous candidate packets and a deterministic current-information comparison."""
import hashlib
import json
import math

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def as_rows(v):
    return [dict(zip(v['fields'],row)) for row in v['rows']] if isinstance(v,dict) else v

def clip(x):
    return min(1.,max(0.,x))

def utility(observation, c):
    speed=observation['speed_mps']
    forward=c['goal_forward_m']
    # Unknown geometry retains the unchanged native preview but supplies no verified map progress.
    scale=max(8.,4.*speed+8.)
    progress=clip(forward/scale) if forward is not None else 0.
    signed=c['signed_1s_m']
    direction=clip(-signed/2.) if signed is not None else 0.
    live_wrong=observation.get('past_wrongway_m') or 0.
    stop=speed+speed*speed/4.+2.
    first=c['first_overlap_s']
    early_risk=0. if first is None else clip((4.-first)/3.)
    margin=clip((1.5-c['clearance_1s_m'])/1.5)
    residual=0.
    for a in observation['actors']:
        gap=a.get('route_ahead_m')
        if gap is not None and 0.<gap<stop and (a.get('speed_mps') or 0.)<1.:
            residual=max(residual,clip((c['move1_m']-max(gap-2.,0.))/max(stop,2.)))
    comfort=float(c['comfort_pass'])
    clear_improvement=.15*clip(c['clearance_4s_m']/4.)
    stall_bonus=.25*progress if observation['stall_s']>=1.5 else 0.
    terms=dict(native=.65*c['native_score'],legal_progress=.65*progress,stall_recovery=stall_bonus,
               direction=-(.7+min(live_wrong,4.)/4.)*direction,observable_conflict=-.9*early_risk,
               immediate_clearance=-.55*margin,exit_space=-.5*residual,comfort=.12*comfort,
               separation=clear_improvement,jerk=-.04*clip(c['early_jerk']/5.))
    return sum(terms.values()),terms

def packet(facts, candidates, q):
    actors=[]
    for a in as_rows(facts['actors']):
        actors.append({k:a.get(k) for k in ('ref','type','long_m','lat_m','speed_mps','route_ahead_m','bumper_gap_m','reported_velocity_in_ego_axes_mps')})
    base=dict(speed_mps=facts['speed_mps'],stall_s=max(facts['history_stalled_s'],facts['prior_stall_s']),
              past_wrongway_m=facts.get('past_wrongway_m'),route_signal_red=facts['red'],actors=actors,
              stopping_distance_m=round(facts['speed_mps']+facts['speed_mps']**2/4.+2.,4))
    entries=[]
    for mode,c in candidates:
        r={key:value for key,value in c.items() if key not in ('id','existing_choice','numeric_value')}
        entries.append((digest(r),mode,r))
    entries.sort(key=lambda z:(z[0],z[1]))
    if not 1<=len(entries)<=3:raise ValueError('menu arity')
    mapping={};options=[]
    for letter,(_,mode,r) in zip('ABC',entries):
        mapping[letter]=int(mode)
        options.append(dict(id=letter,**r))
    return dict(base,candidates=options),mapping

def choose(observation, mapping, q):
    scores={c['id']:utility(observation,c) for c in observation['candidates']}
    key=max(scores,key=lambda id:(scores[id][0],mapping[id]==q,id))
    return key,scores

def attributes(c, geom):
    return dict(move1_m=c['dist1_m'],move4_m=c['dist4_m'],speed1_mps=c['speed1_mps'],
                end_relative_m=c['local_endpoint'],goal_forward_m=geom.get('goal_forward_m'),
                signed_1s_m=geom.get('signed_1s_m'),corridor=geom['status'],
                max_lateral_m=geom.get('max_lateral_m'),past_terminal=geom.get('at_terminal'),
                native_score=c['native_score'],comfort_pass=c['pdm_comfort'],early_jerk=c['early_jerk'],
                ttc_s=c['ttc_s'],pdm_ttc=c['pdm_ttc'],collision_pass=c['pdm_collision'],
                direction_pass=c['direction'],drivable_pass=c['dac'],first_overlap_s=c['first_overlap_s'],
                overlap_actor=c.get('overlap_ref'),clearance_1s_m=c['clearance_1s_bound_m'],
                clearance_4s_m=c['clearance_4s_bound_m'])
