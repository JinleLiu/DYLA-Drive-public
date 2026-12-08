"""Pure numerical gate shared by the planner and the post-run audit."""


def route_comparison(menu):
    q, n = menu["anchor"], menu["numeric"]
    if (q == n or menu["requires_immediate_numeric"] or menu["event"] != "route_tradeoff"
            or set(menu["pair"]) != {q,n} or not {q,n} <= set(menu["eligible"])):
        return None
    original = menu["candidates"][q]
    option = menu["candidates"][n]
    route = option["route_prefix"]
    goal = option["goal_entry"]
    clocks = option["tracker_clock_and_exit"]
    if not (route["legality"] == "verified" and route["task_compatibility"] == "supported"
            and route["body_all"] and goal["current_goal_lane"] and goal["route_graph_complete"]
            and goal["terminal_on_goal_directed_lane"] and goal["whole_body_measured_drivable"]):
        return None
    # Compare only supported distances. An unassociated suffix is unknown and can
    # physically travel farther. Do not treat this comparison as a speed increase.
    q_prefix = original["route_prefix"]
    old, new = q_prefix["known_forward_m"], route["known_forward_m"]
    if old is None or new is None or new - old < 2.:
        return None
    if any(option[name] != 1. for name in ("direction_pass","collision_pass","drivable_pass","comfort_pass")):
        return None
    if (option["first_overlap_s"] is not None or option["clearance_4s_m"] is None
            or option["clearance_4s_m"] <= 0. or clocks["first_cycle_min_local_eta_s"] < 1.
            or clocks["earliest_tangent_from_now_s"] < 1.
            or any(r["order"] == "conflict" for r in option["conflict_order"] or [])):
        return None
    return dict(known_forward_m=[old,new], body_displacement_m=[original["move4_m"],option["move4_m"]],
                original_boundary=q_prefix["boundary_reason"], original_known_s=q_prefix["known_s"],
                proposed_known_s=route["known_s"], numerical_utility=[menu["scores"][key]["value"] for key in (q,n)])
