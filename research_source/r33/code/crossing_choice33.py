"""A current-state, one-cycle task preference on a unique directed connector.

No route change, crossing permission or traffic clearance is inferred from the
predicted endpoint. Both alternatives must pass the incumbent screening.
"""
from copy import deepcopy
from peer_facts33 import digest


def evidence(reach, risk):
    """Render an anonymous clock and connector summary from one controller forecast."""
    edges=reach["links"]
    unique=(reach["start_has_unique_observed_lane"] and reach["destination_search_complete"]
            and len(edges)==1 and len(edges[0]["exits"])==1)
    link=edges[0] if unique else None
    nearest=risk["minimum_local_eta"]
    def seconds(field):
        value=link[field] if link else None
        return None if value is None else .1*value
    return dict(unique_goal_connector_and_exit=unique,entry_s=seconds("entry"),
        center_on_receiving_lane_s=seconds("center_exit"),
        rear_and_body_clear_of_connector_s=seconds("cleared_link"),
        full_box_in_receiving_lane_s=seconds("whole_box_in_receiver"),
        follows_connector_then_exit=link["continuously_goal_aligned_after_entry"] if link else None,
        whole_box_on_drivable=link["whole_body_measured_drivable"] if link else None,
        tracker_min_local_closing_eta_s=None if nearest is None else nearest["local_eta_s"],
        local_eta_measured_at_preview_s=None if nearest is None else nearest["sample_start_s"],
        earliest_tangent_from_now_s=risk["earliest_tangent_from_now_s"],
        first_cycle_min_local_eta_s=risk["first_cycle_min_local_eta_s"])


def attach(physical, facts):
    enriched=deepcopy(physical)
    assert set(facts)==set(physical["candidates"])
    for key,measurements in facts.items():
        candidate=enriched["candidates"][key]
        candidate["tracker_clock_and_exit"]=measurements
        enriched["binding"][key]["feature_sha256"]=digest(candidate)
    return enriched


def supported(c):
    e=c["tracker_clock_and_exit"]
    return (e["unique_goal_connector_and_exit"] and e["entry_s"] is not None
            and e["follows_connector_then_exit"] is True and e["whole_box_on_drivable"] is True
            and e["first_cycle_min_local_eta_s"]>=1. and e["earliest_tangent_from_now_s"]>=1.
            and c["collision_pass"]==c["drivable_pass"]==c["direction_pass"]==1.
            and c["first_overlap_s"] is None and c["clearance_4s_m"] is not None
            and c["clearance_4s_m"]>0. and c["route_prefix"]["legality"]!="violated"
            and not any(v["order"]=="conflict" for v in c["conflict_order"] or []))


def prefer(menu):
    """Preserve the pair and all emergency gates, changing only a genuine exit trade-off."""
    result=dict(menu,pre_exit_numeric=menu["numeric"],exit_choice="unchanged")
    pair=result["pair"]
    if (len(pair)!=2 or result["requires_immediate_numeric"] or
        result["event"]=="no_material_task_tradeoff" or result["shared"]["red_protection"] is not False):
        return result
    options=result["candidates"]
    if not all(m in result["eligible"] and not result["gate"][m] and supported(options[m]) for m in pair):
        return result
    through=[m for m in pair if options[m]["tracker_clock_and_exit"]["rear_and_body_clear_of_connector_s"] is not None]
    if len(through)==1:
        result.update(numeric=through[0],event="unique_directed_exit_tradeoff",
                      exit_choice="one_forecast_clears_the_connector")
    return result
