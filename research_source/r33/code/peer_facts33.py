"""Physical identities, task facts and tracked-prefix evidence for the R33 comparison.

Inputs are the public planner initialization, current/past observations and executable
controller previews on the same state. The post-hoc scorer is outside this module.
"""
import hashlib
import json
import math


def digest(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def physical_key(mode):
    # The original native pool has one deterministic sample per enumerated generator slot.
    if type(mode) is not int or mode not in range(5):
        raise ValueError("unregistered native generator slot")
    return "original-five/slot-%d/sample-0" % mode


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [compact(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite value in physical observation")
        return round(value, 3)
    return value


def supported_prefix(geometry, dt=.1):
    points = geometry["rows"]
    increments = geometry["measurement_ds_m"]
    if not points or len(increments) + 1 != len(points):
        raise ValueError("incomplete tracked preview")
    last = -1
    distance = signed = 0.
    reason = None
    for j, point in enumerate(points):
        if point.get("body_on_drivable") is False:
            reason = "body_outside_drivable_area"
        elif point.get("body_on_drivable") is None:
            reason = "body_coverage_unavailable"
        elif point.get("ambiguous"):
            reason = "multiple_plausible_lanes"
        elif point.get("edge") is None:
            reason = "no_unique_goal_connected_route_edge"
        elif j and increments[j - 1] is None:
            reason = "disconnected_or_unmeasured_seam"
        elif point.get("heading_error") is None:
            reason = "unknown_lane_direction"
        elif abs(point["heading_error"]) > math.pi / 2:
            reason = "opposes_supported_lane_direction"
        if reason:
            break
        if j:
            distance += math.dist(points[j - 1]["center"], point["center"])
            signed += increments[j - 1]
        last = j
    full = last == len(points) - 1
    # A later provable violation still matters even if connectivity became uncertain earlier.
    bad_body = any(p.get("body_on_drivable") is False for p in points)
    opposed = any(p.get("edge") is not None and not p.get("ambiguous") and
                  p.get("heading_error") is not None and abs(p["heading_error"]) > math.pi/2 for p in points)
    status = "violated" if bad_body or opposed else "verified" if full else "unknown"
    next_j = last + 1
    return dict(legality=status, body_all=geometry.get("body_all_drivable"),
                task_compatibility="contrary" if opposed else "supported" if full else "partial" if last>0 else "unknown",
                known_s=max(0, last)*dt, known_distance_m=distance if last>=0 else None,
                known_forward_m=signed if last>=0 else None, unknown_or_invalid_from_s=None if full else next_j*dt,
                boundary_reason=reason, total_s=(len(points)-1)*dt,
                lane_hypotheses_at_boundary=None if full else len(points[next_j].get("occupants", [])),
                verified_body_violation=bad_body, supported_opposite_heading=opposed)


def task_observation(observed, topology=None):
    actors = observed["actors"]
    if isinstance(actors,dict):
        actors = [dict(zip(actors["fields"], row)) for row in actors["rows"]]
    kept = []
    for actor in actors:
        n = actor.get("history_frames")
        span = actor.get("history_span_s")
        motion = actor.get("observed_displacement_speed_mps")
        velocity = actor.get("reported_velocity_in_ego_axes_mps")
        measured = math.hypot(*velocity) if velocity is not None else None
        support = n is not None and n >= 2 and span is not None and span>0 and motion is not None
        kept.append(dict(ref=actor["ref"], kind=actor["type"], xy_m=[actor["long_m"],actor["lat_m"]],
                         gap_m=actor.get("bumper_gap_m"), route_ahead_m=actor.get("route_ahead_m"),
                         reported_xy_mps=velocity, same_track_speed_mps=motion,
                         history_s=span, frames=n, motion_supported=support,
                         velocity_unavailable=velocity is None,
                         speed_difference_mps=abs(measured-motion) if measured is not None and support else None))
    return dict(speed_mps=observed["speed_mps"], stalled_s=max(observed["history_stalled_s"],observed["prior_stall_s"]),
                red_protection=observed.get("red"), past_wrongway_m=observed.get("past_wrongway_m"),
                task=dict(goal_relative_m=observed.get("goal_relative_m"), forward_route_to_goal=observed.get("forward_route_to_goal"),
                          occupied_route_edges=observed.get("current_route_edges"), forward_depth=observed.get("route_depth_edges"),
                          adjacent_route_lanes=observed.get("adjacent_route_lanes"), local_connections=topology),
                actors=kept)


def anonymous_connections(tile, geometries):
    """Describe occupied public map edges at the common start; retain ambiguous hypotheses."""
    if tile is None:
        return None
    edges = {edge["id"]:edge for edge in tile["edges"]}
    first = next(iter(geometries))["rows"][0]
    alternatives = []
    for key in first["occupants"]:
        edge = edges.get(key)
        if edge is None:
            continue
        successors = [edges.get(x) for x in edge["successors"]]
        alternatives.append(dict(on_route=edge["in_route"], goal_reachable=edge["goal_reachable"],
                                 known_successors=len([x for x in successors if x]),
                                 route_goal_successors=len([x for x in successors if x and x["in_route"] and x["goal_reachable"]]),
                                 unmapped_successors=successors.count(None)))
    return dict(occupied_hypotheses=sorted(alternatives, key=lambda x:tuple(x.values())),
                goal_pose_available=tile["goal"] is not None, goal_graph_complete=tile["goal_search_complete"])


def candidate_facts(row):
    f = row["facts"]
    if f is None:
        return None
    physical_fields = ("move1_m","move4_m","speed1_mps","end_relative_m","signed_1s_m","native_score",
                       "comfort_pass","early_jerk","ttc_s","pdm_ttc","collision_pass","drivable_pass","direction_pass",
                       "direction_min1_m","direction_min4_m","first_overlap_s","overlap_actor",
                       "clearance_1s_m","clearance_4s_m","conflict_order")
    return dict({k:f.get(k) for k in physical_fields}, route_prefix=supported_prefix(row["geometry"]),
                first_cycle_timegap_s=row.get("early_timegap"))


def event_facts(event, tile=None):
    rows = {int(k):v for k,v in event["rows"].items()}
    topology = anonymous_connections(tile, (v["geometry"] for v in rows.values()))
    shared = task_observation(event["observations"],topology)
    candidates, binding = {}, {}
    for mode, row in sorted(rows.items()):
        key = physical_key(mode)
        candidate = candidate_facts(row)
        if candidate is not None:
            candidates[key] = candidate
        binding[key] = dict(slot=mode,feature_sha256=digest(candidate),trajectory_sha256=row["record"]["raw"],
                            tracking_sha256=row["record"]["lqr"],clock_sha256=row["record"]["clock"],
                            native_admitted=bool(row["eligible"]))
    return dict(shared=shared, candidates=candidates, binding=binding)
