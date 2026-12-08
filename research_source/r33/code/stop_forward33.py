"""Clamp the inherited straight stopping reference at the current pose before it asks the car to reverse."""
import numpy as np
from common import arrays
from physics33 import native_trajectory
from risk_policy33 import EventRisk,assemble
from common33 import put
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_emergency_brake import PDMEmergencyBrake

class ForwardStop:
    def __init__(self):
        self.source=PDMEmergencyBrake(trajectory_sampling=TrajectorySampling(num_poses=80,interval_length=.1),
                                      max_long_accel=2.40,min_long_accel=-8.)
        self.records=[]
    def _generate_trajectory(self,ego):
        original=self.source._generate_trajectory(ego);ts,a=arrays(original)
        heading=float(ego.rear_axle.heading);front=np.array([np.cos(heading),np.sin(heading)])
        displacement=(a[:,:2]-a[0,:2])@front
        negative=displacement < -1.e-7
        self.records.append(dict(clock=int(ego.time_us),current_speed_mps=float(ego.dynamic_car_state.speed),
            original_min_signed_reference_m=float(displacement.min()),clamped_points=int(negative.sum())))
        if not negative.any():return original
        # The documented source is rectilinear. Preserve its clock, original pose, orientation and zero target velocity.
        corrected=a.copy();corrected[negative,:2]=a[0,:2]
        return native_trajectory(corrected,ts,ego.car_footprint.vehicle_parameters)

class ForwardEvent(EventRisk):
    def attach(self,pl):
        self.stop_source=ForwardStop()
        pl._r33_stop_generator=self.stop_source
        super().attach(pl)
    def save(self):
        super().save()
        put(self.out/"forward_stop33.json.gz",self.stop_source.records)

def make_audit(arm,out,settings):
    if arm!="ForwardEventStop":raise ValueError(arm)
    return assemble(arm,out,settings,ForwardEvent)
