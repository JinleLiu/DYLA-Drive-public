"""A common Q tail, finite physical alternatives, and paired one-cycle interventions."""
import hashlib
import os
import socket
import time
from pathlib import Path
import numpy as np
import torch
from inspect32_compat import Inspect
from quality31 import make_audit as quality_audit
from behavior_v2_core31 import make_audit as numeric_audit, B1 as NUM31
from observable31 import round_fields,hash_object
from policy29 import value
from geometry32 import integrate
from direction32 import predict
from choices32 import build,reasons
from options32 import attributes
from decoder32 import request,WEIGHT
from paths32 import read

Q='R32-Q'
NUM='R32-Numeric'
LANG='R32-Language'
ALT='R32-AltA'
ALT2='R32-AltB'
REF='R32-Anchor'
GEO='R32-Geo'
DIR='R32-Direction'
BOTH='R32-GeoDirection'
ACTIVE=(GEO,DIR,BOTH)

def bin_direction(x):
    return -1 if x is None else 0 if x < -6. else 1 if x < -2. else 2

class Candidate(Inspect):
    def __init__(self,audit,out,settings,arm):
        super().__init__(audit,out,settings,arm)
        self.held_first=False;self.geo_left=0;self.highs_seen=0;self.last_intervention=None
        self.branch=None
    def configure(self,spec):
        self.branch=spec
        if spec and 'steps' in spec:self.windows=set(spec['steps'])
        elif spec and 'windows' in spec:super().configure(spec)
    def enhanced(self,pl,e,feat,q):
        item=self.capture(pl,e,feat,q)
        now=pl.r9_input.history
        poses=[s.rear_axle.serialize() for s in now.ego_states]
        times=[int(s.time_us) for s in now.ego_states]
        previews={m:np.asarray(pl.r9_preview[e['modes'].index(m)])[:41] for m in e['modes']}
        directions=predict(self.map.maps,times,poses,previews,item['vehicle'][2])
        observations=item['observations']
        aliases={v['track']:k for k,v in item['bindings'].items()}
        for m,row in item['rows'].items():
            geom=integrate(self.projector,row['geometry'])
            row['geometry']=geom;d=directions[m];row['occupied_direction']=d
            if row['facts'] is None:continue
            c=row['facts']
            c.update(goal_forward_m=geom['goal_forward_m'],signed_1s_m=geom['signed_1s_m'],corridor=geom['status'],
                     direction_min4_m=d['four_second_min_m'],direction_min1_m=d['next_one_second_min_m'],
                     known_direction_fraction=d['known_fraction'],verified_body=geom['body_all_drivable'],
                     conflict_order=[dict(actor=aliases.get(z.get('actor') or z.get('track'),'visible_other'),order=z['options'][m]['order'])
                                     for z in e.get('zones',[]) if m in z['options']])
            row['early_clear']=value(feat[m],'early_clear_m');row['early_timegap']=value(feat[m],'early_timegap_s')
        observations['past_wrongway_m']=max(0.,-directions[q]['past_one_second_m'])
        return item,previews
    def fix_quality(self,item,e,q,which):
        if not which or item['protected']:self.geo_left=0;return q,'unchanged_quality'
        p=self.settings['recovery'];r=e['r29'];rows=item['rows'];base=rows[q]
        if which in (DIR,BOTH) and e['r30']['base_reason']=='observed_utility' and q==e['r30']['base']:
            guarded=e['r30']['after_guard']
            if guarded!=q and guarded in rows and rows[guarded]['eligible']:
                other=rows[guarded];risk=bin_direction(base['facts']['direction_min4_m']);safer=bin_direction(other['facts']['direction_min4_m'])
                if risk in (0,1) and safer>risk and not reasons(other['facts'],other['geometry']):
                    return guarded,'direction_loss_during_controller_preview'
        if which not in (GEO,BOTH):return q,'unchanged_quality'
        if not r['normal'] or r['wait']['objects'] or e['r26']['joint'] or r['speed']>p['exit_speed_mps']:
            self.geo_left=0;return q,'recovery_blocked_or_moving'
        history=r['high_interval_mps']
        ready=len(history)==p['window_high_intervals'] and max(history)<=p['entry_max_high_mean_speed_mps'] and r['speed']<=p['entry_instant_speed_mps']
        if not ready and not self.geo_left:return q,'motion_feedback'
        base_gain=base['geometry']['goal_forward_m']
        if base_gain is None:self.geo_left=0;return q,'unknown_Q_corridor'
        pool=[]
        for m,row in rows.items():
            c=row['facts'];g=row['geometry']
            if m==q or c is None or reasons(c,g) or g['status']!='verified_forward' or g['body_all_drivable'] is not True:continue
            if min(c['direction_pass'],c['pdm_ttc'],c['comfort_pass'])<1.:continue
            if row['early_clear']<p['min_object_clearance_m'] or row['early_timegap']<p['min_early_headway_s']:continue
            if g['goal_forward_m']<base_gain+p['min_forward_gain_m'] or row['old']['straight']<p['min_displacement_to_arc']:continue
            if c['direction_min1_m'] is not None and c['direction_min1_m'] < -2.:continue
            pool.append(m)
        if not pool:self.geo_left=0;return q,'no_legal_recovery_gain'
        mode=max(pool,key=lambda m:(rows[m]['geometry']['goal_forward_m'],rows[m]['facts']['native_score'],-m))
        self.geo_left=self.geo_left-1 if self.geo_left else p['hold_high_updates']-1
        return mode,'legal_corridor_recovery'
    def event(self,pl,e,feat,q):
        self.highs_seen+=1
        protected=bool(e['r30']['protected'])
        settings=self.settings
        family=self.arm if self.arm in ACTIVE else settings.get('quality_family')
        branch=self.branch or {}
        specified=e['k'] in self.windows
        held=branch.get('first_eligible_before_s')
        within_held=held is not None and (e['clock']-self.start)*1e-6<=float(held) and not self.held_first
        quality_trigger=(family in (GEO,BOTH) and (self.geo_left or (e['r29']['normal'] and e['r29']['speed']<=settings['recovery']['entry_instant_speed_mps']))) or (family in (DIR,BOTH) and e['r30']['base_reason']=='observed_utility')
        if protected:self.geo_left=0
        continuous=branch.get('continuous_candidates',False)
        opportunity=(continuous and not protected and len(e['groups'])>1 and
                     (self.last_intervention is None or self.stall_s>=2. and (e['clock']-self.last_intervention)*1e-6>=3.))
        if not (specified or within_held or opportunity or quality_trigger):
            self.events.append(dict(k=int(e['k']),clock=int(e['clock']),quality=q,selected=q,protected=protected,
                eligible_count=len(e['eligible']),group_count=len(e['groups']),context='outside_registered_intervention',map_sha256=None))
            return q
        item,previews=self.enhanced(pl,e,feat,q)
        base,why=self.fix_quality(item,e,q,family)
        item['original_quality']=q;item['quality']=base;item['quality_reason']=why
        selected=base
        if specified or within_held or opportunity:
            obs,mapping,numeric,scores,gates,deltas=build(item,previews,base)
            allowed=len(mapping)>1
            item.update(observation_packet=obs,packet_sha256=hash_object(obs),id_to_slot=mapping,numeric=numeric,
                        numerical_terms=scores,gates=gates,first_cycle_deltas=deltas,alternative_available=allowed)
            item['sample_role']='fixed_k' if specified else 'first_available' if within_held else 'continuous'
            if allowed:
                if within_held:self.held_first=True
                self.last_intervention=e['clock']
                if self.arm==NUM:selected=mapping[numeric]
                elif self.arm in (ALT,ALT2):
                    others=[v for k,v in mapping.items() if v!=base]
                    others.sort(key=lambda m:(-scores[next(k for k,v in mapping.items() if v==m)][0],m))
                    choice=0 if self.arm==ALT else 1
                    selected=others[choice] if choice<len(others) else base
                elif self.arm==LANG:
                    payload=dict(op='infer',format='id',observation=obs)
                    stamp=time.time()
                    try:
                        response=request(payload)
                        valid=response.get('ok') and response.get('valid') and response.get('weight')==WEIGHT and response.get('parsed') in mapping
                        if not valid:raise ValueError(response.get('error','invalid decoder result'))
                        selected=mapping[response['parsed']];reason=None
                    except (OSError,ValueError,KeyError,TimeoutError) as ex:
                        response=locals().get('response',{});valid=False;reason=type(ex).__name__+': '+str(ex)
                    self.calls.append(dict(k=int(e['k']),clock=int(e['clock']),frozen_Q=settings.get('Q_sha256'),
                        simulation_host=socket.gethostname(),started_epoch=stamp,elapsed_s=time.time()-stamp,
                        packet_sha256=item['packet_sha256'],request=payload,response=response,valid=bool(valid),
                        id_to_slot=mapping,selected=selected,fallback=reason))
        item['selected']=selected
        self.events.append(item)
        return selected

def make_audit(arm,out,settings):
    config=read(settings);torch.manual_seed(config['planner_torch_seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(config['planner_torch_seed'])
    audit=(numeric_audit(NUM31,out,settings) if config.get('parent_kind')=='R31-Behavior-Numeric'
           else quality_audit(config['Q_method'],out,settings))
    view=Candidate(audit,out,config,arm)
    previous_attach=audit.attach;previous_end=audit.finish;parent_configure=getattr(audit,'configure_run',None)
    def attach(pl):
        audit.attach=previous_attach
        view.attach(pl)
    def end():
        previous_end();view.save()
    def configure(s):
        if parent_configure:parent_configure(None)
        view.configure(s)
    audit.attach=attach;audit.finish=end;audit.configure_run=configure
    return audit

def install_frozen(simulation,planner,out,method,selection):
    from r9_student import install
    from policy30 import bind_edges
    audit=make_audit(method,out,selection)
    audit.bind_controller(simulation);install(planner,'DirectRule');audit.attach(planner)
    bind_edges(audit,planner,out)
    return audit
