"""One-shot yield preservation followed by an optional absolute-clock output hold."""
import time
import numpy as np
from common import arrays
from observe19 import hashed,write_gz
from policy25 import Release
from yield_guard import choose
from fourthplan.r8_context import MODES
from fourthplan.r8_schema import BASE_NAMES
TTC=BASE_NAMES.index('pdm_ttc')
YIELD=MODES.index('YIELD')
PLUTO=MODES.index('PLUTO')
assert (TTC,YIELD,PLUTO)==(4,3,4)
Y='DYLA-YieldGuard'
H=Y+'-Hold'
SHAM='Hold-1'
YO='YIELD-only'
TO='TTC-only'
PREFIX='Prefix-R'
class EndPrefix(Exception):pass

def decision(event,proposed):
    native=event['native']
    def bit(mode):
        v=event['native_components'].get(mode,event['native_components'].get(str(mode)))
        if v is not None and len(v)>TTC and v[TTC] in (0.,1.):return int(v[TTC])
        return None
    a,b=bit(native),bit(proposed)
    first=bool(event['r24']['first'])
    result=choose(first_opportunity=first,protected=event['protected'],native_mode=native,proposed_mode=proposed,yield_mode=YIELD,native_pdm_ttc=a,proposed_pdm_ttc=b)
    different=first and not event['protected'] and proposed!=native
    return dict(native=native,intended=int(proposed),native_ttc=a,intended_ttc=b,first=first,spent=event['r25']['spent'],protected=event['protected'],red_release=event['r25']['release'],mode=int(result.mode),reason=result.reason,joint=bool(different and result.mode==native),yield_only=bool(different and native==YIELD),ttc_only=bool(different and a==1 and b==0),invalid_ttc=bool(different and (a is None or b is None)))

class Guard(Release):
    def __init__(self,arm,out):
        super().__init__(out)
        self.arm26=arm;self.cache=None;self.trace=[];self.commands=[];self.extra={}
    def decide(self,original,features,method):
        proposed,gains=super().decide(original,features,method)
        e=self.now;g=decision(e,proposed)
        mode=g['mode']
        if self.arm26 in (PREFIX,'J1-Release'):mode=proposed
        if self.arm26==YO:mode=e['native'] if g['yield_only'] else proposed
        if self.arm26==TO:mode=e['native'] if g['ttc_only'] else proposed
        e.update(r26=g,selected=int(mode),policy=self.arm26)
        return mode,gains
    def bind_controller(self,sim):
        super().bind_controller(sim)
        tracker=sim._setup.ego_controller._tracker
        self.lookahead=round(tracker._tracking_horizon*tracker._discretization_time*1e6)
        track=tracker.track_trajectory
        def record(cur,nxt,initial,traj):
            command=track(cur,nxt,initial,traj)
            self.commands.append([int(cur.time_point.time_us),int(nxt.time_point.time_us),float(command.rear_axle_acceleration_2d.x),float(command.tire_steering_rate)])
            return command
        tracker.track_trajectory=record
    def attach(self,pl):
        super().attach(pl)
        import fourthplan.r8_option_policy as native
        make_scene=native.build_context
        def observe_scene(*a,**kw):
            self.current_scene=make_scene(*a,**kw)
            return self.current_scene
        native.build_context=observe_scene
        original=pl.compute_trajectory
        def submit(inp):
            k=int(inp.iteration.index);ego=inp.history.current_state[0];clock=int(ego.time_us)
            fresh=original(inp)
            t0=time.perf_counter()
            st=pl.ticklog[-1];mode=int(st['option']);e=self.now
            triggered=e is not None and e['r24']['first'] and not e['r25']['release'] and mode==PLUTO
            tf,af=arrays(fresh);effective=fresh;reason='fresh'
            anchor=None;until=None;bound=False
            if (self.arm26 in (H,SHAM)) and (triggered or self.cache is not None):
                if triggered:
                    assert self.cache is None
                    self.cache=(k,int(pl.until),fresh,pl.previous)
                anchor,until,fixed,prior_output=self.cache
                if k>anchor and st['stage']=='high':reason='new_high'
                elif k>=until:reason='cycle_end'
                elif self.arm26==SHAM and k>anchor:reason='one_step_end'
                elif mode!=PLUTO or st['requested']!=PLUTO:reason='unavailable'
                elif self.native_brake or pl.rpc.last_profile.get('native_braking'):reason='emergency'
                elif int(fixed.end_time.time_us)<clock+self.lookahead or int(fixed.start_time.time_us)>clock:reason='horizon'
                else:
                    if k==anchor:bound=e['protected']
                    elif self.current_scene.red:
                        scene=self.current_scene
                        assert scene.timestamp==clock
                        try:
                            geo,_=pl._geometry(scene)
                            bound=bool(scene.red and geo.stop<geo.s[-1]-.05)
                        except ValueError:bound=True
                    if bound:reason='route_protection'
                    else:
                        effective=fixed;pl.previous=prior_output
                        reason='anchor' if k==anchor else 'held'
                if reason not in ('anchor','held'):self.cache=None
            te,ae=(tf,af) if effective is fresh else arrays(effective)
            if effective is not fresh:
                self.extra['k%03d_t'%k]=tf.copy();self.extra['k%03d_a'%k]=af.copy()
                assert int(te[0])==int(pl.previous[0]) and int(te[0])<clock
                self.states[-1]['after_effective_previous']=dict(clock=int(pl.previous[0]),raw=hashed(pl.previous[1]))
            self.trace.append(dict(k=k,clock=clock,mode=mode,stage=st['stage'],first=bool(e and e['r24']['first']),eligible_anchor=bool(triggered),anchor=anchor,until=until,reason=reason,red_binding=bound,fresh=[hashed(tf),hashed(af)],effective=[hashed(te),hashed(ae)],fresh_clock=int(tf[0]),effective_clock=int(te[0]),output_adapter_ms=1000*(time.perf_counter()-t0)))
            if self.arm26==PREFIX and e and e['r24']['first']:raise EndPrefix()
            return effective
        pl.compute_trajectory=submit
    def finish(self):
        super().finish()
        write_gz(self.out/'adapter.json.gz',self.trace)
        write_gz(self.out/'commands.json.gz',self.commands)
        if self.extra:np.savez_compressed(self.out/'fresh_held.npz',**self.extra)
