"""Actual C8 runs first. A different RPC process, LQR and scorer evaluate the warm challenger."""
import os,time,types
from multiprocessing.connection import Client
from types import SimpleNamespace
from shared import *
from common import Persistent,arrays,acceptable,error,InterpolatedTrajectory
from fourthplan.r8_option_policy import trajectory,PDMSimulator,PDMScorer
from fourthplan.r8_quality import evaluate_executable,selectable_modes
from release_gate import decision,relationship

def grid4(t,a,clock):
    grid=clock+100000*np.arange(41,dtype=np.int64)
    if np.any(np.diff(t)<=0) or t[0]>grid[0] or t[-1]<grid[-1]:return None
    loc=np.searchsorted(t,grid)
    if np.array_equal(t[loc],grid):return np.array(a[loc],copy=True)
    res=np.column_stack([np.interp(grid,t,np.unwrap(a[:,j]) if j==2 else a[:,j]) for j in range(a.shape[1])])
    res[:,2]=np.arctan2(np.sin(res[:,2]),np.cos(res[:,2]));return res

class Observer:
    def __init__(self,inc,row,arm,c):
        self.inc=inc;self.arm=arm;self.c=c;self.cap=None;self.started=None;self.ended=None;self.interrupt=None
        self.actual=[];self.released=None;self.common_counts=0;self.warm_calls=0;self.common_elapsed=0.;self.safety_checks=0
        self.shadow=Persistent(row,inc.rpc.init);self.shadow.need_exact=True
        self.shadow.connection=Client(read(os.environ['R13_SHADOW_INFO'])['address'],family='AF_UNIX')
        self.sim=PDMSimulator(inc._proposal_sampling);self.scorer=PDMScorer(inc._proposal_sampling)
        self.last_sim=None;original_sim=self.sim.simulate_proposals
        def retain(*args):
            self.last_sim=original_sim(*args);return self.last_sim
        self.sim.simulate_proposals=retain
        original=inc._get_closed_loop_trajectory.__func__
        def tap(pl,scene,geo,pool,native,identity):
            result=evaluate_executable(pl,scene,geo,pool,native,identity)
            self.cap=(scene,geo,{m:np.copy(a) for m,a in pool.items()},native,dict(identity))
            return result
        env=dict(original.__globals__,evaluate_executable=tap)
        inc._get_closed_loop_trajectory=types.MethodType(types.FunctionType(original.__code__,env,original.__name__,original.__defaults__,original.__closure__),inc)

    def original_hashes(self):
        return {str(m):layer_hash(a) for m,a in self.cap[2].items()} if self.cap is not None else {}
    def before(self,inp,k):
        self.cap=None;self.shadow.update(inp,'history_shadow')
        packet=self.shadow.packet
        assert self.shadow.calls[-1]['tick']==k
        self.warm_calls+=self.shadow.calls[-1]['forwards']
        self.force_fallback=False
        if self.started is not None and self.ended is None and (k>=self.started+self.c['max_steps'] or packet['kind']!='ok'):
            self.ended=k;self.inc.rpc.end();self.inc.warm=None
            if k<self.started+self.c['max_steps']:
                self.interrupt=packet['kind'];self.force_fallback=True
                # The historical unavailable-active-4 fallback executes native PDM for one tick.
                self.inc.active=0;self.inc.until=k+1
            else:self.inc.until=-1

    def view(self,b,base,base_array,clock):
        packet=self.shadow.packet
        record=dict(base_mode=b,eligible=False,reason='no_geometry',original_order=[],common_order=[],original_pool={},background_sha={},same_source=b==4,same_geometry=None,
            base_hash=digest(*base_array),challenger_hash=None,base_score=None,pluto_score=None)
        if self.cap is not None:
            scene,geo,pool,native,identity=self.cap
            record.update(original_order=list(pool),original_pool={str(m):layer_hash(a) for m,a in pool.items()})
        if packet['kind']!='ok':record['reason']='challenger_empty';return record
        orig=(packet['stamps'],packet['array']);record['challenger_hash']=digest(*orig)
        record['same_geometry']=acceptable(error(base_array,orig),self.c['tolerance'])
        if self.cap is None:return record
        record['reason']='same_source' if b==4 else 'same_geometry' if record['same_geometry'] else 'unverified'
        if b==4 or record['same_geometry'] or b not in pool:return record
        # All unchanged slots preserve original order and numeric arrays. b and challenger are actual outgoing trajectories.
        entered={m:np.array(a[:41],copy=True) for m,a in pool.items()}
        actual0=grid4(*base_array,clock);actual4=grid4(*orig,clock)
        if actual0 is None or actual4 is None:record['reason']='clock_does_not_cover_window';return record
        entered[b]=actual0;entered[4]=actual4
        viewpl=SimpleNamespace(recipe=self.inc.recipe,preview_sim=self.sim,preview_score=self.scorer,_observation=self.inc._observation,
            _centerline=self.inc._centerline,_route_lane_dict=self.inc._route_lane_dict,_drivable_area_map=self.inc._drivable_area_map,_map_api=self.inc._map_api)
        tic=time.perf_counter()
        features,_=evaluate_executable(viewpl,scene,geo,entered,native,identity)
        self.common_counts+=len(entered);self.common_elapsed+=time.perf_counter()-tic
        order=list(entered);allowed=selectable_modes(features,self.inc.enforce_gates)
        verified=lambda m:m in allowed and all(x>0 for x in features[m][:3])
        record.update(common_order=order,common_input_sha={str(m):layer_hash(a) for m,a in entered.items()},background_sha={str(m):layer_hash(a) for m,a in entered.items() if m not in (b,4)},background_unchanged=all(np.array_equal(a,pool[m][:41]) for m,a in entered.items() if m not in (b,4)),
            mapping=dict(incumbent_slot=b,challenger_slot=4,original_four_present=4 in pool),common_allowed=allowed,base_verified=verified(b),pluto_verified=verified(4),
            base_score=features[b][6],pluto_score=features[4][6],base_d1=features[b][-1],pluto_d1=features[4][-1],base_ttc=features[b][7],pluto_ttc=features[4][7],
            evidence_time_us=clock,base_grid=layer_hash(actual0),challenger_grid=layer_hash(actual4))
        assert record['background_unchanged']
        if verified(b) and verified(4):
            sim=self.last_sim[[order.index(b),order.index(4)]]
            record.update(eligible=True,reason='eligible',relation=relationship(scene,self.inc._centerline,sim,self.c['veto']))
        return record

    def after(self,inp,k,base,base_array,b,high,oe,physical,pre):
        packet=self.shadow.packet;ev=None
        if high:
            v=self.view(b,base,base_array,inp.history.current_state[0].time_us)
            old,veto,why=decision(v,self.c);is_open=k>0 and self.started is None
            common=v['eligible'] and v['pluto_score']>v['base_score']+self.c['score_epsilon']
            targeted=self.arm.startswith('at_')
            request=is_open and (common if self.arm=='common' else old if self.arm=='old' else old and not veto if self.arm=='veto' else v['eligible'] and k==int(self.arm[3:]) if targeted else False)
            if request:self.started=k
            ev=dict(k=k,history=physical,prefix_hash=pre,original=oe,view=v,budget_open=is_open,proposal=old,veto=veto,common_preferred=common,mechanism_reason=why,
                request=bool(request),requested_steps=self.c['max_steps'] if request else 0,reason='initial_history' if k==0 else 'budget_spent' if not is_open else 'accepted' if request else why if self.arm=='veto' else 'observe' if self.arm=='silent' else 'no_request')
        active=self.started is not None and self.ended is None
        if active:
            assert packet['kind']=='ok'
            output=InterpolatedTrajectory(packet['states']);ts,a=arrays(output)
            assert np.array_equal(ts,packet['stamps']) and np.array_equal(a,packet['array'])
            if k==self.started:assert ev['view']['challenger_hash']==digest(ts,a)
            self.safety_checks+=1;self.actual.append(k);self.inc.previous=(inp.history.current_state[0].time_us,np.copy(a));self.inc.warm=None
            actual=4
        else:output=base;actual=b
        if self.ended==k:self.released=dict(k=k,actual=actual,base=b,clock_us=int(base_array[0][0]),trajectory=digest(*base_array),physical=physical,interruption=self.interrupt)
        if ev:ev.update(actual=actual,actual_hash=digest(*arrays(output)) if active else digest(*base_array))
        return output,actual,ev

    def summary(self,n):
        return dict(admitted=self.started,end=self.ended if self.ended is not None else n if self.started is not None else None,actual_ticks=self.actual,interruption=self.interrupt,
            truncated=self.started is not None and self.ended is None and len(self.actual)<self.c['max_steps'],release=self.released,challenger_forwards=self.warm_calls,
            native_emergency_count=sum(sum(bool(x) for x in call['brake']) for call in self.shadow.calls),empty_ticks=[call['tick'] for call in self.shadow.calls if call['kind']!='ok'],
            challenger_native_compute_s=sum(call['device_seconds'] for call in self.shadow.calls),common_evaluated=self.common_counts,common_wall_s=self.common_elapsed,safety_checks=self.safety_checks)
    def close(self):self.shadow.close()
