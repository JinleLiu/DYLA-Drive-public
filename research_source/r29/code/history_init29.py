"""Initialize only the movement history from the planner's own past observations at episode start."""
from pathlib import Path
import numpy as np
from policy29 import Selector,RECOVERY
from variants29 import H

class HistoryInit(Selector):
    def __init__(self,arm,out,params):
        assert arm==H
        super().__init__(RECOVERY,out,params)
        self.initialized_history=False
        self.observed_history=None

    def attach(self,pl):
        super().attach(pl)
        compute=pl.compute_trajectory
        def observe(inp):
            if not self.initialized_history:
                self.observed_history=inp.history.ego_states
            return compute(inp)
        pl.compute_trajectory=observe

    def initial_positions(self,scene):
        observed=self.observed_history or []
        now=int(scene.timestamp)
        clock=np.array([int(ego.time_us) for ego in observed],dtype=np.int64)
        result=dict(source='PlannerInput.history.ego_states before first scored high',now=now,selected_samples=[],available=len(clock))
        if len(clock)<3 or clock[-1]!=now or np.any(np.diff(clock)<=0):
            result['reason']='insufficient_ordered_history';return [],result
        # Use the same nominal high period as the frozen five-slot planner.
        # The observed sample spacing bounds the timestamp-matching tolerance only.
        step_us=float(np.median(np.diff(clock)))
        period_us=float(self.pl.recipe['option_period_seconds'])*1.e6
        result.update(source_start_us=int(clock[0]),source_end_us=int(clock[-1]),sample_period_us=step_us,nominal_high_period_us=period_us)
        seeded=[]
        for previous in (2,1):
            target=now-previous*period_us
            ix=int(np.argmin(np.abs(clock-target)))
            if abs(float(clock[ix])-target)>step_us*.5 or clock[ix]>=now or (seeded and clock[ix]<=seeded[-1][0]):
                result['reason']='nominal_history_unavailable';return [],result
            pos=observed[ix].rear_axle.point.array.copy()
            seeded.append((int(clock[ix]),pos))
            result['selected_samples'].append(dict(target=float(target),clock=int(clock[ix]),rear_xy=[float(v) for v in pos]))
        result['reason']='two_actual_prior_positions'
        return seeded,result

    def choose(self,base,event,features):
        evidence=None
        if not self.initialized_history:
            assert not self.highs
            seed,evidence=self.initial_positions(self.data[0])
            self.highs.extend(seed)
            self.initialized_history=True
            self.observed_history=None
        action,detail=super().choose(base,event,features)
        if evidence is not None:detail['initial_history']=evidence
        return action,detail

    def decide(self,original,features,method):
        v=super().decide(original,features,method)
        self.now['policy']=H
        return v
