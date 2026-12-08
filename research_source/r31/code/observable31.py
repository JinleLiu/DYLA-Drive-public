"""Common online observation and finite behavior interface for paired numerical and language arms."""
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'peer_numeric31'))
from facts31 import actor_facts,topo
from behaviors31 import proposals,summarize,compile_choice,allowed_pool,protections,numeric_behavior

def pack(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def hash_object(obj):
    return hashlib.sha256(pack(obj)).hexdigest()
def round_fields(value):
    if isinstance(value, dict):return {k:round_fields(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [round_fields(v) for v in value]
    if isinstance(value,(np.bool_,bool)):return bool(value)
    if isinstance(value,(np.integer,int)):return int(value)
    if isinstance(value,(np.floating,float)):
        v=float(value)
        if not math.isfinite(v):return None
        return round(v,4)
    return value

def current_packet(inp):
    h=inp.history
    def seen(obs):
        return [(str(o.track_token),o.tracked_object_type.name,*o.center.serialize(),float(o.box.length),
                  float(o.box.width),list(o.velocity.array) if hasattr(o,'velocity') else None)
                for o in obs.tracked_objects.tracked_objects]
    return dict(clocks=[int(v.time_us) for v in h.ego_states],
                ego=[[*v.rear_axle.serialize(),float(v.dynamic_car_state.speed),float(v.tire_steering_angle)] for v in h.ego_states],
                objects=[seen(v) for v in h.observations],
                lights=sorted((str(v.lane_connector_id),v.status.name) for v in (inp.traffic_light_data or [])))

def clone_initial(pl):
    initial=pl.rpc.init;m=initial.map_api
    return dataclasses.replace(initial,map_api=type(m)(m._maps_db,m.map_name))

class Observer:
    def __init__(self):
        self.alias={};self.initial=None
    def observe(self,pl,event,features,state):
        if self.initial is None:self.initial=clone_initial(pl)
        inp=pl.r9_input;packet=current_packet(inp);vehicle=inp.history.current_state[0].car_footprint.vehicle_parameters
        actors=actor_facts(packet,vehicle)
        # Six surrounding actors plus any actor in a current conflict zone, bounded by eight.
        involved={z.get('actor') or z.get('track') for z in event.get('zones',[])}
        selected=sorted(actors,key=lambda a:(a['track'] not in involved,math.hypot(a['lat_m'],a['long_m']),a['type']))[:8]
        for a in selected:
            track=a['track']
            if track not in self.alias:self.alias[track]='A'+str(1+len(self.alias))
            a['ref']=self.alias[track]
        topo_info=topo(self.initial,packet['ego'][-1],selected)
        pool=proposals(event,features,pl.r9_preview,packet,selected,vehicle)
        facts=round_fields(summarize(packet,selected,topo_info,pool,event,state))
        facts['safety_lock']=bool(protections(facts) or event.get('r30',{}).get('protected'))
        facts['candidate_count']=len(event['modes'])
        facts['q_mode']=int(event['selected'])
        # Current route projection uses metric arc with bounded, continuous advancement.
        # Imported progress_m is the online preview score, not an official terminal or expert future.
        for c in facts['pool']:
            path=event.get('r29',{}).get('paths',{}).get(c['mode'])
            if path:
                c['local_forward_m']=round(float(path['forward']),4)
                c['cross_track_m']=round(float(path['cross']),4)
        bindings={a['ref']:dict(track=a['track'],first_in_observation=a['first_in_input_us']) for a in selected}
        selected_tracks={a['track'] for a in selected}
        source=dict(clocks=packet['clocks'],ego=packet['ego'],lights=packet['lights'],
                    actor_history=[[row for row in frame if row[0] in selected_tracks] for frame in packet['objects']],
                    local_topology=topo_info)
        return facts,dict(actor_bindings=bindings,current_route_edges=topo_info['current_lanes'],goal_lanes=topo_info['goal_lanes'],
            mapping_sha256=hash_object(round_fields(topo_info)),history_sha256=hash_object(round_fields(packet)),
            source_current_and_history=len(packet['clocks']),route_ref_is_currently_reachable=facts['forward_route_to_goal'],
            retained_direct_inputs=round_fields(source))
def input_view(f):
    # Lossless column layout of the same rounded facts received by both selectors.
    d=dict(f)
    for name in ('actors','pool'):
        values=d.pop(name);fields=sorted(set().union(*(v.keys() for v in values))) if values else []
        d[name]=dict(fields=fields,rows=[[v.get(key) for key in fields] for v in values])
    return d
def priority_actors(f):
    actors=f['actors']
    return sorted(actors,key=lambda a:(a['route_ahead_m'] is None or a['route_ahead_m'] < -2,
                  a['route_ahead_m'] if a['route_ahead_m'] is not None and a['route_ahead_m']>=-2 else math.hypot(a['lat_m'],a['long_m'])))[:2]

def choices(f):
    targets=[a['ref'] for a in priority_actors(f)] or [None]
    menu=[]
    for behavior in ('FOLLOW','YIELD','RELEASE'):
        refs=targets if behavior=='YIELD' else [None]
        for ref in refs:
            for hold in (1.0,3.0):
                cont='actor_visible+plan_feasible' if ref else ('route_available+plan_feasible' if behavior=='RELEASE' else 'plan_feasible')
                end='actor_past_conflict_or_expiry' if ref else 'expiry'
                abort='signal_or_actor_loss' if ref else 'signal_or_path_loss' if behavior=='RELEASE' else 'signal'
                menu.append([behavior,ref,cont,end,abort,hold])
    return menu
def numerical(f,menu):
    b=numeric_behavior(f)
    matching=[row for row in menu if row[0]==b]
    if not matching:raise ValueError('unregistered numerical behavior')
    hold=3.0 if b in ('RELEASE','YIELD') and (f['history_stalled_s']>=.5 or f['prior_stall_s']>=.5 or bool(f['conflict_order'])) else 1.0
    return next(row for row in matching if row[-1]==hold)
def predicate(name,ref,negate=False,**args):
    item=dict(predicate=name,args=args,evidence_refs=[ref])
    if negate:item['negate']=True
    return item
def to_spec(choice,f):
    if choice not in choices(f):raise ValueError('contract is not grounded in current observations')
    behavior,actor,cont,end,abort,hold=choice
    conts=[predicate('plan_feasible','pool'),predicate('signal_allows','red')]
    finishes=[predicate('elapsed_ge','held_s',seconds=hold)]
    aborts=[predicate('signal_allows','red',True)]
    if actor:
        conts.append(predicate('actor_visible','actors',actor_ref=actor))
        finishes.append(predicate('actor_past_conflict','actors',actor_ref=actor))
        aborts.append(predicate('actor_visible','actors',True,actor_ref=actor))
    elif behavior=='RELEASE':
        conts.append(predicate('target_path_available','forward_route_to_goal'))
        aborts.append(predicate('target_path_available','forward_route_to_goal',True))
    return dict(schema_version='R31.1',behavior=behavior,actor_refs=[actor] if actor else [],target_lane_ref=None,
                continue_when=conts,finish_when=finishes,abort_when=aborts,max_hold_s=hold,
                evidence_refs=['actors','pool','red','forward_route_to_goal','held_s'])
def truth(p,f):
    key=p['predicate'];args=p['args'];ref=args.get('actor_ref')
    actors={a['ref']:a for a in f['actors']}
    if key=='signal_allows':v=not f['red']
    elif key=='actor_visible':v=ref in actors
    elif key=='actor_past_conflict':v=ref in actors and actors[ref]['long_m'] < -3.
    elif key=='elapsed_ge':v=f['held_s']+1.e-6>=args['seconds']
    elif key=='target_path_available':v=f['forward_route_to_goal']
    elif key=='plan_feasible':v=bool(allowed_pool(f,f['q_mode']))
    else:raise ValueError(key)
    return not v if p.get('negate') else bool(v)
def resolve(spec,f,tail):
    if f['safety_lock']:return tail,'current_safety_lock',True
    if any(truth(p,f) for p in spec['abort_when']):return tail,'abort',True
    if any(truth(p,f) for p in spec['finish_when']):return tail,'finish',True
    if not all(truth(p,f) for p in spec['continue_when']):return tail,'not_feasible',True
    mode,why=compile_choice(spec['behavior'],f,tail)
    return mode,why,why!='compiled_existing_candidate'
