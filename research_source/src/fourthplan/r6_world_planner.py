"""Optional nuPlan integration of the frozen per-actor CoordiWorld provider on fixed Uniform quotas."""
import numpy as np
from .r6_kinematics import GeometryPlanner
from .r6_prediction import PredictionProvider
from .r6_candidates import actor_rows
class WorldUniformPlanner(GeometryPlanner):
    def __init__(self):
        super().__init__('Uniform');self.provider=PredictionProvider(True);self.last_coverage=None
    def state(self,inputs):
        st=super().state(inputs)
        prediction,valid,learned,ids=self.provider(inputs.history)
        _,obs=inputs.history.current_state;actors=actor_rows(obs)
        near=np.linalg.norm(actors[:,:2]-st['rear'][:2],axis=1)<140
        st['predicted']=[p[near&v] for p,v in zip(prediction,valid)]
        self.last_coverage=dict(observed_near=int(near.sum()),independently_predicted=int((near&learned).sum()),cv_fallback=int((near&~learned).sum()))
        return st
    def compute_planner_trajectory(self,current_input):
        result=super().compute_planner_trajectory(current_input)
        self.ledger[-1].update(self.last_coverage)
        return result
