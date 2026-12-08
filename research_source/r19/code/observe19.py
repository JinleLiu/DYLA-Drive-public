"""Instrument the real five-option planner just before commit, then return one admissible ID."""
import gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from common import arrays
from register19 import sha
from selection19 import Rule,distinct,pairwise
from zones19 import MapCells
from fourthplan.r9_facts import capture
from fourthplan.r8_option_policy import trajectory
from fourthplan.r8_quality import selectable_modes
from fourthplan.r9_pair import rule
from nuplan.common.actor_state.ego_state import EgoState
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array

def hashed(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()
def packed(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def typed(x):
    if isinstance(x,np.ndarray):return dict(dtype=str(x.dtype),shape=list(x.shape),sha=hashed(x))
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,EgoState):return dict(t=int(x.time_us),state=hashed(ego_states_to_state_array([x])))
    if isinstance(x,(list,tuple)):return [typed(v) for v in x]
    if isinstance(x,dict):return {str(k):typed(v) for k,v in x.items()}
    if x is None or isinstance(x,(str,int,float,bool)):return x
    return dict(type=type(x).__name__)
def write_gz(path,data):
    path.write_bytes(gzip.compress(json.dumps(data,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist(),allow_nan=False,separators=(',',':')).encode(),compresslevel=3,mtime=0))
def snapshot(pl,rpc):
    return dict(active=int(pl.active),until=int(pl.until),parent=typed(pl.parent),warm=typed(pl.warm),previous=typed(pl.previous),
                lights=typed(pl.last_lights),iteration=int(pl._iteration),rpc=rpc.copy())

class Audit:
    def __init__(self,stage,arm,out,cfg,fork):
        self.stage,self.arm,self.out,self.cfg,self.fork=stage,arm,out,cfg,fork
        self.map=MapCells(cfg['geometry']);self.rule=Rule(cfg['hold_max_native_cycles'])
        self.log=[];self.states=[];self.bank={};self.now=None;self.data=None;self.used=False;self.ended=False
        self.rpc=dict(epoch=0,step=0,active=False,last_kind=None,last_response=None)
        self.controller=None
    def bind_controller(self,sim):
        ctl=sim._setup.ego_controller
        def state():
            result={}
            for name in ('_current_state','_tracker','_motion_model'):
                obj=getattr(ctl,name,None)
                if obj is None or name=='_current_state':
                    result[name]=typed(obj);continue
                result[name]={k:typed(v) for k,v in vars(obj).items() if k not in ('_scenario','_map_api')}
            return result
        self.controller=state
    def attach(self,pl):
        import fourthplan.r8_option_policy as mod
        self.pl=pl
        evaluate=mod.evaluate_executable
        def observed(planner,scene,geo,pool,native,identity):
            began=time.perf_counter()
            ret=evaluate(planner,scene,geo,pool,native,identity)
            self.data=(scene,geo,pool,native,identity,1000*(time.perf_counter()-began))
            return ret
        mod.evaluate_executable=observed
        original=pl.select_option
        pl.select_option=lambda features,method:self.decide(original,features,method)
        orig_brake=pl._emergency_brake.brake_if_emergency
        def brake(*a,**kw):
            v=orig_brake(*a,**kw);self.native_brake=v is not None;return v
        pl._emergency_brake.brake_if_emergency=brake
        call=pl.rpc.request
        def request(cmd,*args):
            if cmd=='begin':
                self.rpc.update(epoch=self.rpc['epoch']+1,step=0,active=True,last_kind='begin',last_response=None)
            try:v=call(cmd,*args)
            except ValueError:
                self.rpc.update(step=self.rpc['step']+int(cmd=='step'),last_kind='empty',last_response=None)
                raise
            if cmd=='step':
                self.rpc.update(step=self.rpc['step']+1,last_kind='ok',
                                last_response=hashed(np.asarray(v[1])),last_clock=hashed(np.asarray(v[0])),brake=bool(v[2].get('native_braking')) if len(v)>2 else None)
            elif cmd=='end':self.rpc.update(active=False,last_kind='end')
            return v
        pl.rpc.request=request
        original_tick=pl._get_closed_loop_trajectory
        def tick(inp):
            k=int(pl._iteration);self.now=None;self.data=None;self.native_brake=False
            before=snapshot(pl,self.rpc);ctl=self.controller() if self.controller is not None else None
            out=original_tick(inp)
            tt,aa=arrays(out);own=pl.ticklog[-1]
            if self.now is not None:
                event=self.now
                actual=int(own['option']);event['executed']=actual
                event['delivered']=dict(state=hashed(aa),clock=hashed(tt))
                if actual==event['selected']:
                    scene,_,pool,native,_,_=self.data
                    expected=native if actual==0 else trajectory(pool[actual],scene.ego)
                    et,ea=arrays(expected)
                    assert np.array_equal(tt,et) and np.array_equal(aa,ea),(k,actual,'submitted candidate mismatch')
                    event['selected_submission_exact']=True
            if self.rule.held and (own['option']!=own['requested'] or (own['option']==0 and self.native_brake) or (own['option']==4 and pl.rpc.last_profile.get('native_braking')) or (own['stage']=='high' and self.now is None)):
                self.rule.reset()
                if self.now is not None:self.now['release_after']='execution protection or fallback'
            self.states.append(dict(k=k,clock=int(tt[0]),before=before,after=snapshot(pl,self.rpc),controller=ctl,
                                    native_brake=self.native_brake,pluto_brake=bool(pl.rpc.last_profile.get('native_braking')),
                                    high=own['stage']=='high',eligible_data=self.now is not None,timing={q:v for q,v in own.items() if q.endswith('_s') or q.startswith('pluto_')}))
            return out
        pl._get_closed_loop_trajectory=tick
    def decide(self,original,features,method):
        pl=self.pl;k=int(pl._iteration);scene,geo,pool,native,identity,preview_ms=self.data
        native_id,gains=original(features,method)
        origin=pl.r9_decisions[-1];ref=int(origin['reference']);eligible=list(map(int,origin['eligible']))
        actions=origin.get('facts');actors=origin.get('actor_slots')
        if actions is None:actions,actors=capture(pl.r9_input,features,pl.r9_preview)
        preview={int(m):pl.r9_preview[idx,:41] for idx,m in enumerate(features) if m in eligible}
        started=time.perf_counter()
        groups,deltas=distinct(preview,eligible,self.cfg['physical_difference'])
        ranking,net,pairs=pairwise(actions,eligible,native_id)
        numeric_ms=1000*(time.perf_counter()-started)
        started=time.perf_counter()
        zones=self.map.measure(pl,scene,preview,self.rule.held) if len(eligible)>=2 or self.rule.held else []
        geom_ms=1000*(time.perf_counter()-started)
        def difference(a,b):return deltas[min(a,b),max(a,b)]['distinct']
        beating=[int(m) for m,v in gains.items() if m!=ref and v>0]
        multi=any(difference(a,b) for j,a in enumerate(beating) for b in beating[j+1:])
        shared=False;order_diff=False
        for z in zones:
            for a,b in deltas:
                qa=z['options'][a];qb=z['options'][b]
                if not difference(a,b) or qa['ego'] is None or qb['ego'] is None:continue
                shared=True
                if qa['order']!=qb['order'] and {qa['order'],qb['order']}<={'before','after','conflict'}:order_diff=True
        trigger=len(groups)>=2 and (multi or order_diff)
        protected=(native_id==0 and self.native_brake) or (native_id==4 and bool(pl.rpc.last_profile.get('native_braking'))) or (bool(scene.red) and geo.stop < geo.s[-1]-.05)
        num=ranking[0] if trigger and not protected else native_id
        realmethod=self.arm;override=None;open_new=True
        if self.stage in ('fork','alternative'):
            at=int(self.fork['k'])
            if k<at:realmethod='D-0'
            elif self.arm.startswith('A-'):
                realmethod='D-0'
                if k==at:
                    challenge=int(self.arm.split('-')[1]);assert challenge in eligible
                    if not protected:override=challenge
            else:
                realmethod={'F-Num':'D-Num','F-1':'D-Rel-1','F-H':'D-Rel-H','F-0':'D-0'}[self.arm]
                open_new=k==at
                if k>at and not self.rule.held and realmethod!='D-0':realmethod='D-Num'
        chosen,reason,prior,cycles=self.rule.evaluate(realmethod,native_id,num,ranking,zones,trigger,protected,open_new)
        if override is not None:chosen=override;reason='design_forced_admissible'
        if self.arm=='Sham':chosen=int([m for m in eligible if m==native_id][0]);reason='explicit_reselect'
        assert chosen in eligible
        labels=list(map(int,pool));rt,ra=arrays(native)
        clocks={m:rt if m==0 else int(rt[0])+np.arange(81,dtype=np.int64)*100000 for m in labels}
        tag=f'k{k:03}'
        self.bank[tag+'_modes']=np.asarray(labels,dtype=np.int16)
        self.bank[tag+'_raw']=np.stack([pool[m] for m in labels]);self.bank[tag+'_clock']=np.stack([clocks[m] for m in labels])
        self.bank[tag+'_lqr']=np.asarray(pl.r9_preview).copy()
        originals={m:dict(clock=hashed(clocks[m]),raw=hashed(pool[m]),lqr=hashed(pl.r9_preview[idx])) for idx,m in enumerate(labels)}
        if self.stage in ('fork','alternative') and k==self.fork['k']:
            assert self.fork['pool_hash']==packed(originals) and int(native_id)==self.fork['native'] and int(rt[0])==self.fork['clock']
            self.used=True
        self.now=dict(k=k,clock=int(rt[0]),modes=labels,eligible=eligible,fixed=ref,native=int(native_id),selected=int(chosen),num=int(num),
                     num_ranking=ranking,net=net,gains=gains,native_beats=beating,actions=actions,actors=actors,pairwise=pairs,
                     groups=groups,differences=[dict(a=a,b=b,**v) for (a,b),v in deltas.items()],hashes=originals,pool_hash=packed(originals),
                     route=identity,vehicle=[float(scene.ego.car_footprint.vehicle_parameters.length),float(scene.ego.car_footprint.vehicle_parameters.width),float(scene.ego.car_footprint.vehicle_parameters.rear_axle_to_center)],
                     zones=zones,shared=shared,multi=multi,order_diff=order_diff,trigger=trigger,protected=protected,
                     native_brake=self.native_brake,pluto_brake=bool(pl.rpc.last_profile.get('native_braking')),red=[str(z[0]) for z in scene.red],
                     reason=reason,held_before=prior,cycles_before=cycles,held_after=list(self.rule.held),cycles_after=self.rule.cycles,consumed_after=list(self.rule.consumed),stop_distance=float(geo.stop),
                     native_components=features,
                     preview_ms=preview_ms,numeric_ms=numeric_ms,geometry_ms=geom_ms)
        self.log.append(self.now);return chosen,gains
    def finish(self):
        if self.stage in ('fork','alternative'):assert self.used
        write_gz(self.out/'decisions.json.gz',self.log);write_gz(self.out/'state.json.gz',self.states)
        np.savez_compressed(self.out/'pool.npz',**self.bank)
