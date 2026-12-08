"""Optional speed reserve on a directed turn, using only observations and controller forecasts."""
import numpy as np

from peer_facts33 import physical_key


# Magnitude threshold from the common ego_lat_acceleration_statistics configuration.
# The instantaneous v * yaw rate is a preview proxy, distinct from filtered official comfort.
LAT_LIMIT_MPS2=4.89


def peak_load(trace):
    assert trace.shape==(41,11)
    series=np.abs(trace[:,3]*trace[:,9])
    tick=int(np.argmax(series))
    return dict(peak_mps2=float(series[tick]),peak_tick=tick,speed_after_one_s=float(trace[10,3]))


def follows_clear_turn(candidate):
    task=candidate["tracker_clock_and_exit"]
    return (task["unique_goal_connector_and_exit"] and task["entry_s"] is not None and
            task["follows_connector_then_exit"] and task["whole_box_on_drivable"] and
            candidate["route_prefix"]["legality"]=="verified" and
            candidate["collision_pass"]==candidate["drivable_pass"]==candidate["direction_pass"]==1. and
            candidate["clearance_4s_m"] is not None and candidate["clearance_4s_m"]>0. and
            candidate["first_overlap_s"] is None and
            not any(x["order"]=="conflict" for x in candidate["conflict_order"] or ()))


def approach(menu, paths, anchor, blocked):
    ref=physical_key(anchor)
    if (menu["requires_immediate_numeric"] or ref not in menu["eligible"] or
        not follows_clear_turn(menu["candidates"][ref])):
        return anchor,None
    base=peak_load(paths[anchor])
    if base["peak_mps2"]<=LAT_LIMIT_MPS2:
        return anchor,None
    options=[]
    details={}
    for mode,trace in paths.items():
        key=physical_key(mode)
        load=peak_load(trace)
        current=menu["candidates"][key]
        accepted=(mode!=anchor and key in menu["eligible"] and not menu["gate"][key] and
                  not blocked.get(mode) and follows_clear_turn(current) and
                  0.<load["speed_after_one_s"]<base["speed_after_one_s"] and
                  load["peak_mps2"]<=LAT_LIMIT_MPS2)
        details[mode]=dict(load,accepted=bool(accepted))
        if accepted:
            options.append((load["peak_mps2"],-current["native_score"],mode))
    selected=min(options)[2] if options else anchor
    return selected,dict(limit_mps2=LAT_LIMIT_MPS2,original=anchor,selected=selected,
        assessed=details,eligible_options=[m for _,_,m in sorted(options)])

