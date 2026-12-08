"""CPU reference for R24. Pure selection on current LQR previews and realized past only."""
import numpy as np
from scipy.signal import savgol_filter


def predicted_peak(previous_center_acceleration, preview, rear_axle_to_center):
    """Filter as nuPlan's longitudinal jerk metric, replacing unknown future with a 4 s forecast.

    previous_center_acceleration contains only realized samples since planner initialize, up
    to but excluding this frame. preview has 41 rows on 0.1 s spacing starting now. The
    first eleven forecast readings (0...1 s) are scored even if a later protection/state
    interrupts at a different frame. Inputs in SI units. Return the maximum absolute jerk.
    """
    states = np.asarray(preview, dtype=float)
    if states.shape != (41,11) or not np.isfinite(states).all():
        raise ValueError("Expected 41 finite LQR states of width 11")
    past = np.asarray(previous_center_acceleration, dtype=float)[-24:]
    if past.ndim != 1 or not np.isfinite(past).all():
        raise ValueError("Invalid realized acceleration history")
    center = states[:,5] - rear_axle_to_center*states[:,9]**2
    trajectory = np.concatenate([past, center])
    acc = np.round(savgol_filter(trajectory,8,2,mode='interp'),8)
    jerk = savgol_filter(acc,15,2,deriv=1,delta=.1,mode='interp')
    return float(np.max(np.abs(jerk[len(past):len(past)+11])))


def choose(native, eligible, groups, protected, consumed, no_added_contact, distinct, peaks):
    if consumed or protected or len(groups)<2:
        return native, consumed
    admitted=[m for m in eligible if m==native or (no_added_contact[m] and distinct[m])]
    return min(admitted, key=lambda m:(peaks[m],m!=native,m)), True
