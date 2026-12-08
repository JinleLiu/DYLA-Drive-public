"""Preserve the frozen selector/poses and publish rear-axle derivatives of the realized geometry."""
import time
import numpy as np
from .r6_planner import DylaPlanner,trajectory
def geometric_profile(pose,ego):
    xy=pose[:,:2]
    secants=np.linalg.norm(np.diff(xy,axis=0),axis=1)/.1
    v=np.r_[ego.dynamic_car_state.speed,(secants[:-1]+secants[1:])*.5,max(0.,1.5*secants[-1]-.5*secants[-2])]
    a=np.gradient(v,.1,edge_order=2);a[0]=ego.dynamic_car_state.rear_axle_acceleration_2d.x
    return v,a
class GeometryPlanner(DylaPlanner):
    def __init__(self,method):
        super().__init__(method)
    def compute_planner_trajectory(self,inp):
        original=super().compute_planner_trajectory(inp);start=time.perf_counter()
        states=original.get_sampled_trajectory();pose=np.array([[p.rear_axle.x,p.rear_axle.y,p.rear_axle.heading] for p in states])
        v,a=geometric_profile(pose,states[0]);tr=trajectory(states[0],pose,v,a)
        self.ledger[-1]['times_s'][-1]+=time.perf_counter()-start
        return tr

