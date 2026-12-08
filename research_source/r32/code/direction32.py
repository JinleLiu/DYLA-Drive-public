"""Use the official occupied-lane direction calculation on causal controller predictions."""
import math
import numpy as np
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.planning.metrics.utils.route_extractor import get_route
from nuplan.planning.metrics.evaluation_metrics.common.driving_direction_compliance import DrivingDirectionComplianceStatistics

def centers(poses,offset):
    return [Point2D(float(x+offset*math.cos(h)),float(y+offset*math.sin(h))) for x,y,h in np.asarray(poses)[:,:3]]

def predict(maps,clocks,poses,predictions,offset):
    times=np.asarray(clocks);now=times[-1]
    wanted=now-np.arange(10,-1,-1)*100000
    i=np.unique(np.maximum(0,np.searchsorted(times,wanted,side='right')-1))
    past=centers(np.asarray(poses)[i],offset)
    def evaluate(points):
        occupied=get_route(maps,points)
        values=DrivingDirectionComplianceStatistics._extract_metric(points,occupied,10)
        return occupied,[float(v) for v in values]
    occupied,historical=evaluate(past)
    result={}
    for mode,path in predictions.items():
        points=past+centers(path[1:41],offset)
        edges,values=evaluate(points)
        known=[bool(v) for v in edges[len(past)-1:]]
        future=values[len(past)-1:]
        result[mode]=dict(past_one_second_m=historical[-1],previous_min_m=min(historical),
             next_one_second_min_m=min(future[:11]) if any(known[:11]) else None,
             four_second_min_m=min(future) if any(known) else None,
             known_fraction=sum(known)/len(known),per_step_m=future,
             assigned_edges=[[str(o.id) for o in v] for v in edges[len(past)-1:]],
             historical_center_xy=[[p.x,p.y] for p in past],history_clocks=[int(times[n]) for n in i])
    return result
