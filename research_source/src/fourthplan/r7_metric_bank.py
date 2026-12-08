"""Raw causal components; normalize anew for each actual pool, stable first maximum."""
import numpy as np
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PROGRESS_DISTANCE_THRESHOLD,WEIGHTED_METRICS_WEIGHTS
def capture(scorer):
    return np.column_stack((scorer._multi_metrics.T,scorer._progress_raw,scorer._weighted_metrics[1:].T,scorer._collision_time_idcs,scorer._ttc_time_idcs)).copy()
def scores(raw):
    m=raw[...,:3].prod(-1);d=m*raw[...,3];maximum=d.max(-1,keepdims=True)
    progress=np.where(maximum>PROGRESS_DISTANCE_THRESHOLD,d/np.maximum(maximum,1e-12),(m!=0).astype(float))
    return m*(progress*WEIGHTED_METRICS_WEIGHTS[0]+raw[...,4]*WEIGHTED_METRICS_WEIGHTS[1]+raw[...,5]*WEIGHTED_METRICS_WEIGHTS[2])/WEIGHTED_METRICS_WEIGHTS.sum()
def parents(raw,score):
    feasible=raw[:,:3].prod(1)>0
    winners=[]
    for ix in np.arange(15).reshape(3,5):
        use=ix[feasible[ix]]
        if len(use):winners.append(int(use[np.argmax(score[use])]))
    return sorted(winners,key=lambda i:-score[i])[:2] or [4]
class BrakeTimes:
    def __init__(self,raw,dt):self.raw=raw;self.dt=dt
    def time_to_at_fault_collision(self,i):return self.raw[i,6]*self.dt
    def time_to_ttc_infraction(self,i):return self.raw[i,7]*self.dt
