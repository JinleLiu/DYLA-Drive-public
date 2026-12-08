"""Forecast ablation. Use a copy of the currently supplied observations, never the traffic model."""
from common33 import put
from physics33 import speeds
from risk_policy33 import EventRisk

class HistorySpeed(EventRisk):
    def __init__(self,*args):
        self.context=None
        self.velocity_log=[]
        super().__init__(*args)
    @property
    def current_rows(self):
        return self._current
    @current_rows.setter
    def current_rows(self,reported):
        self._current=reported
        if self.context is None:return
        k,clocks,history=self.context
        corrected,changes=speeds(reported,history,clocks,True)
        if changes:
            active=self.method=="EventStop-PedHistory"
            if active:self._current=corrected
            self.velocity_log.append(dict(k=k,clock=clocks[-1],records=changes,applied=active))
    def attach(self,pl):
        super().attach(pl)
        compute=pl.compute_trajectory
        def before(inp):
            h=inp.history
            clocks=[int(state.time_us) for state in h.ego_states]
            assert len(clocks)==len(h.observations)
            history=[]
            for t,obs in zip(clocks,h.observations):
                dt=(clocks[-1]-t)*1.e-6
                frame=[]
                if .5<=dt<=1.000001:
                    for obj in obs.tracked_objects.tracked_objects:
                        if obj.tracked_object_type.name=="PEDESTRIAN":
                            frame.append((str(obj.track_token),"PEDESTRIAN",float(obj.center.x),float(obj.center.y)))
                history.append(frame)
            self.context=(int(inp.iteration.index),clocks,history)
            return compute(inp)
        pl.compute_trajectory=before
    def save(self):
        super().save()
        put(self.out/"velocity33.json.gz",self.velocity_log)

