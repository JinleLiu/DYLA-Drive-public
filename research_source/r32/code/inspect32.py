"""Read the immutable Q31 native run at registered clocks and record legal-map inputs."""
from pathlib import Path
import hashlib
import math
import numpy as np
import torch
from common import arrays,input_record
from behavior_v2_core31 import array_sha,rng
from observable31 import Observer,clone_initial,current_packet,round_fields,hash_object,pack
from facts31 import actor_facts
from behaviors31 import proposals
from quality31 import make_audit as quality_audit
from observe19 import write_gz
from policy29 import local_path_motion
from corridor32 import LocalMap,Projection
from options32 import attributes
from paths32 import read

def all_semantics(view,all_actors,e):
    fids={a['ref']:a for a in view['actors']}
    refs={a['track']:a['ref'] for a in all_actors}
    return dict(aliases=refs,represented_actor_count=len(fids),total_observed=len(all_actors))

class Inspect:
    def __init__(self,audit,out,settings,arm):
        self.audit=audit;self.out=Path(out);self.settings=settings;self.arm=arm
        self.observer=Observer();self.map=None;self.maps={};self.events=[];self.calls=[]
        self.registry=None;self.windows=set();self.prefix=hashlib.sha256();self.history_cache={}
        self.start=None;self.last_clock=None;self.slow_since=None;self.current=None;self.history_record=None
        self.step=None;self.last_map=None;self.projector=None
    def configure(self,spec):
        if spec is None:return
        marker='/'.join([self.out.parts[-4],str(int(self.out.parts[-3])),self.out.parts[-2]])
        self.windows=set(spec['windows'][marker])
    def capture(self,pl,e,features,q):
        inp=pl.r9_input;scene,geo=self.audit.data[:2]
        if self.map is None:self.map=LocalMap(clone_initial(pl))
        packet=current_packet(inp);vehicle=inp.history.current_state[0].car_footprint.vehicle_parameters
        dims=[vehicle.length,vehicle.width,vehicle.rear_axle_to_center]
        physical=pl.r9_preview[:,:41]
        origin=np.asarray(packet['ego'][-1][:2])
        radius=max(12.,np.linalg.norm(physical[:,:,:2]-origin,axis=2).max()+vehicle.length+1,
                   max(np.linalg.norm(np.asarray(s[:2])-origin) for s in packet['ego'])+vehicle.length+1)
        tile=self.map.snapshot(origin,radius)
        if tile is not self.last_map:
            self.last_map=tile;self.projector=Projection(tile);self.tile_key=hash_object(tile)
        self.maps[self.tile_key]=tile
        state=dict(prior_stall_s=self.stall_s,held=None,held_s=0.,elapsed=(e['clock']-self.start)*1e-6)
        facts,binding=self.observer.observe(pl,e,features,state)
        all_actors=actor_facts(packet,vehicle)
        # Resolve current conflict aliases identically to the common observer before adding distant actors.
        aliases={v['track']:k for k,v in binding['actor_bindings'].items()}
        for n,a in enumerate(all_actors):a['ref']=aliases.get(a['track'],'U'+str(n+1))
        all_options=proposals(e,features,physical,packet,all_actors,vehicle)
        by_mode={c['mode']:c for c in all_options}
        previous=self.projector.trace(packet['ego'][-11:],dims)
        facts['past_wrongway_m']=None if previous['signed_backwards_sum_m'] is None else -previous['signed_backwards_sum_m']
        rows={}
        for mode in e['modes']:
            idx=e['modes'].index(mode)
            preview=physical[idx]
            geometry=self.projector.trace(preview,dims)
            old=local_path_motion(geo,preview)
            rows[mode]=dict(eligible=mode in e['eligible'],geometry=geometry,old=old,record=e['hashes'][mode],
                    facts=attributes(by_mode[mode],geometry) if mode in by_mode else None)
        s=np.asarray(geo.s);xy=np.asarray(geo.xy)
        state=self.history_record
        event=dict(k=int(e['k']),clock=int(e['clock']),start=int(self.start),map_sha256=self.tile_key,
              ego=packet['ego'][-1],vehicle=dims,retained_history=packet['ego'][-11:],past_map=previous,
              old_reference=dict(xy=xy_rows(xy),s=xy_rows(s),length=float(s[-1]-s[0])),
              quality=q,protected=bool(e['r30']['protected']),groups=e['groups'],eligible=e['eligible'],modes=e['modes'],
              prefix_sha256=self.prefix.hexdigest(),state_record=state,rng=rng(),pool_sha256=e['pool_hash'],
              original_motion_sha256=array_sha(physical),history_sha256=hash_object(packet),
              bindings=binding['actor_bindings'],all_actor_count=len(all_actors),rows=rows,
              observations={k:v for k,v in facts.items() if k!='pool'},quality_trace=e['r31'],
              original_recovery=e['r29'],duration_s=pl.recipe['option_period_seconds'])
        return event
    def event(self,pl,e,features,q):
        if int(e['k']) not in self.windows:return q
        item=self.capture(pl,e,features,q);item['selected']=q
        self.events.append(item)
        return q
    def attach(self,pl):
        self.audit.attach(pl)
        choose=self.audit.decide
        def select(old,features,method):
            q,gains=choose(old,features,method)
            e=self.audit.now
            mode=self.event(pl,e,features,int(q))
            e['selected']=mode
            if mode!=q:self.audit.changed_cycle=True
            return mode,gains
        self.audit.decide=select
        original=pl.compute_trajectory
        def step(inp):
            ego=inp.history.current_state[0];now=int(ego.time_us)
            if self.start is None:self.start=now
            if ego.dynamic_car_state.speed<=.5:
                if self.slow_since is None:self.slow_since=now
            else:self.slow_since=None
            self.stall_s=(now-self.slow_since)*1e-6 if self.slow_since is not None else 0.
            state=input_record(inp,self.history_cache)
            self.history_record=state
            result=original(inp)
            times,motion=arrays(result)
            self.prefix.update(pack([state['hash'],array_sha(times),array_sha(motion)]))
            self.last_clock=now
            return result
        pl.compute_trajectory=step
    def save(self):
        write_gz(self.out/'events32.json.gz',self.events)
        write_gz(self.out/'maps32.json.gz',self.maps)
        write_gz(self.out/'calls32.json.gz',self.calls)

def xy_rows(a):return np.asarray(a,dtype=float).tolist()

def wrap_audit(arm,out,settings,cls=Inspect):
    config=read(settings);torch.manual_seed(config['planner_torch_seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(config['planner_torch_seed'])
    audit=quality_audit(config['Q_method'],out,settings)
    view=cls(audit,out,config,arm)
    finish=audit.finish;attach=audit.attach
    def bind(pl):
        audit.attach=attach
        view.attach(pl)
    def complete():
        finish();view.save()
    audit.attach=bind;audit.finish=complete;audit.configure_run=view.configure
    return audit
def make_audit(arm,out,settings):
    if arm!='Q31-MapTrace':raise ValueError(arm)
    return wrap_audit(arm,out,settings)
