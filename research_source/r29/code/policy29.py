"""Select solely among the current native pool, using completed vehicle motion and visible context."""
from collections import deque
from time import perf_counter
import numpy as np
from common import arrays
from observe19 import hashed,write_gz
from policy26 import Guard
from fourthplan.r8_schema import NAMES

Y='DYLA-YieldGuard'
SIMPLE='Continuous-PDM-Score'
RECOVERY='Recovery-A'
STATELESS='Recovery-NoMemory'
IDX={s:i for i,s in enumerate(NAMES)}
def value(fields,name):return float(fields[IDX[name]])

def local_path_motion(geo,preview):
    xy=preview[:41,:2]
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    arc=float(lengths.sum())
    # Only the initial connected length of the current local route is eligible.
    # Bound movement at each sample by its physical step; this avoids jumping between nearby pieces.
    route=np.asarray(geo.xy);edges=np.diff(route,axis=0);s=np.asarray(geo.s)
    limit=np.searchsorted(s,arc+2)+1
    left=route[:max(2,limit)-1];edges=edges[:len(left)];sq=(edges*edges).sum(axis=1)
    along=0.;off=0.;initial=0.
    for j,p in enumerate(xy):
        near=np.maximum(0.,along-1.)<=s[1:len(left)+1]
        near &= s[:len(left)]<=along+(float(lengths[j-1]) if j else 0.)+1.
        ix=np.flatnonzero(near)
        if not len(ix):return dict(forward=0.,arc=arc,cross=1e6,straight=0.)
        f=np.clip(((p-left[ix])*edges[ix]).sum(1)/np.maximum(sq[ix],1e-12),0,1)
        ds=np.linalg.norm(p-left[ix]-f[:,None]*edges[ix],axis=1)
        jx=int(ds.argmin());edge=ix[jx]
        proj=float(s[edge]+f[jx]*(s[edge+1]-s[edge]))
        if j:along=float(np.clip(proj,along-lengths[j-1]-.1,along+lengths[j-1]+.1))
        else:along=proj;initial=proj
        off=max(off,float(ds[jx]))
    return dict(forward=along-initial,arc=arc,cross=off,straight=float(np.linalg.norm(xy[-1]-xy[0]))/max(arc,1e-6))

class Selector(Guard):
    def __init__(self,arm,out,params):
        super().__init__(Y,out)
        self.name29=arm
        self.params=params
        self.highs=deque(maxlen=int(params['window_high_intervals'])+1)
        self.ticks=0
        self.last_wait=None
        self.changed_cycle=False
        self.low_checks=[]
    def choose(self,base,event,features):
        p=self.params
        scene,geo=self.data[:2]
        protected=event['protected'] or event['native_brake'] or (base==4 and event['pluto_brake'])
        allowed=event['eligible']
        self.highs.append((int(scene.timestamp),scene.ego.rear_axle.point.array.copy()))
        epochs=list(self.highs)
        rates=[float(np.linalg.norm(b[1]-a[1])/max(1.e-6,(b[0]-a[0])*1e-6)) for a,b in zip(epochs[:-1],epochs[1:])]
        speed=float(geo.v0)
        # Object relationships are computed using only this planner's current observation and route.
        blockers=[]
        for obj,along,half,mask,cos in geo.actors:
            first=int(np.flatnonzero(mask)[0])
            gap=float(along[first]-half[first]-scene.ego.car_footprint.vehicle_parameters.front_length)
            if first<=10 and -.5<=gap<=max(3.,speed*1.2) and (abs(cos[first])<.65 or float(np.linalg.norm(obj['vel']))<1.):
                blockers.append(obj['id'])
        wait=dict(red=bool(event['r25']['route_red_now']),objects=sorted(set(blockers)))
        prior=self.last_wait;self.last_wait=wait
        normal=not protected and not wait['red']
        scored={m:value(features[m],'native_score') for m in allowed}
        best=lambda choices:max(choices,key=lambda m:(scored[m],m==base,-m))
        info=dict(old=base,normal=normal,speed=speed,high_interval_mps=rates,wait=wait,prior_wait=prior,
                  released_object_ids=sorted(set(prior['objects'])-set(wait['objects'])) if prior else [],before=self.ticks,paths={},scores=scored)
        chosen=base;reason='no_change'
        if not normal:
            self.ticks=0;reason='existing_protection'
        elif self.name29==SIMPLE:
            chosen=best(allowed);reason='native_score'
        elif self.name29 in (RECOVERY,STATELESS):
            paths={m:local_path_motion(geo,self.pl.r9_preview[event['modes'].index(m)]) for m in allowed}
            info['paths']=paths
            history_low=len(rates)==p['window_high_intervals'] and max(rates)<=p['entry_max_high_mean_speed_mps']
            low=speed<=p['entry_instant_speed_mps'] and (history_low or self.name29==STATELESS)
            if self.name29==STATELESS:self.ticks=0
            if wait['objects'] or event['r26']['joint'] or speed>p['exit_speed_mps']:
                self.ticks=0;reason='current_block_or_exit'
            elif low or self.ticks:
                eligible=[]
                for m in allowed:
                    v=features[m];path=paths[m]
                    compliant=all(value(v,k)>=1. for k in ('collision','dac','direction','pdm_ttc','pdm_comfort'))
                    clear=value(v,'early_clear_m')>=p['min_object_clearance_m'] and value(v,'early_timegap_s')>=p['min_early_headway_s']
                    if compliant and clear and path['straight']>=p['min_displacement_to_arc'] and path['cross']<=p['max_candidate_cross_track_m'] and path['forward']>=paths[base]['forward']+p['min_forward_gain_m']:
                        eligible.append(m)
                if eligible:
                    chosen=max(eligible,key=lambda m:(paths[m]['forward'],scored[m],-m))
                    reason='continue_recovery' if self.ticks else 'enter_recovery'
                    if self.name29==RECOVERY:
                        self.ticks=(self.ticks-1) if self.ticks else p['hold_high_updates']-1
                else:self.ticks=0;reason='no_safe_forward_gain'
            else:reason='movement_history'
        info.update(reason=reason,after=self.ticks)
        return chosen,info
    def decide(self,original,features,method):
        base,gains=super().decide(original,features,method);event=self.now
        t=perf_counter()
        chosen,detail=self.choose(base,event,features)
        assert chosen in event['eligible']
        self.changed_cycle=chosen!=base
        event.update(selected=chosen,policy=self.name29,r29=dict(detail,selected=chosen,triggered=self.changed_cycle,select_ms=(perf_counter()-t)*1000.))
        return chosen,gains
    def attach(self,pl):
        super().attach(pl)
        compute=pl.compute_trajectory
        def checked(inp):
            fresh=compute(inp)
            k=int(inp.iteration.index);record=pl.ticklog[-1];e=self.now
            if record['stage']=='high' and e is None:self.changed_cycle=False;self.ticks=0
            if record['stage']!='low' or not self.changed_cycle:return fresh
            if record['option']==0:
                self.low_checks.append(dict(k=k,reason='native_reference',extra_native_calls=0));return fresh
            # The actual native brake remains able to preempt during an added selection.
            # This protective probe does not add a selectable candidate; its cost is recorded.
            scene=self.current_scene;ego=inp.history.current_state[0];begin=perf_counter()
            assert int(ego.time_us)==int(scene.timestamp)
            fallback,_=pl.native_ready(ego)
            red=False
            if scene.red:
                try:
                    geo,_=pl._geometry(scene);red=bool(geo.stop<geo.s[-1]-.05)
                except ValueError:red=True
            brake=bool(self.native_brake)
            own_brake=bool(record['option']==4 and pl.rpc.last_profile.get('native_braking'))
            veto=brake or red
            why='native_brake' if brake else 'route_red' if red else 'selected_native_brake' if own_brake else 'clear'
            self.low_checks.append(dict(k=k,reason=why,extra_native_calls=1,probe_ms=(perf_counter()-begin)*1000))
            if own_brake:self.ticks=0
            if not veto:return fresh
            tt,aa=arrays(fallback)
            self.ticks=0;self.changed_cycle=False;pl.active=0;pl.until=k+1;pl.warm=None;pl.rpc.end();pl.previous=(int(tt[0]),aa.copy())
            record.update(option=0,status=why)
            self.trace[-1].update(mode=0,reason=why,effective=[hashed(tt),hashed(aa)],effective_clock=int(tt[0]))
            self.states[-1]['after_effective_previous']=dict(clock=int(tt[0]),raw=hashed(aa))
            return fallback
        pl.compute_trajectory=checked
    def finish(self):
        super().finish()
        write_gz(self.out/'protection29.json.gz',self.low_checks)
