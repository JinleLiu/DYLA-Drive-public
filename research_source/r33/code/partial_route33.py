"""Extend the frozen recovery only where it lacks a unique directed route beyond a usable prefix."""
from pathlib import Path
from joint_recovery33 import ObservedRecovery
from risk_policy33 import assemble

ARM = "Partial-Route-Recovery"
ROUTE_BOUNDARIES = {
    "multiple_plausible_lanes",
    "no_unique_goal_connected_route_edge",
    "disconnected_or_unmeasured_seam",
}

class PartialRoute(ObservedRecovery):
    def new_decision(self, pl, event, features, anchor):
        # An intervention earns at most the next high interval. A subsequent
        # intervention needs new evidence of a stall, route, and executable stop.
        mode = super().new_decision(pl, event, features, anchor)
        self.confirmed_left = 0
        if not self.probes or self.probes[-1]["k"] != event["k"]:
            return anchor
        row = self.probes[-1]
        row["rechecks_remaining"] = 0
        row["before_route_contract"] = mode
        if mode == anchor:
            return anchor
        candidate = row["rows"][mode]
        prefix = candidate["prefix"]
        snapshot = self.events[-1]
        assert snapshot["k"] == event["k"] and snapshot["clock"] == event["clock"]
        crossing = snapshot.get("crossing_release", {}).get("blocked", {}).get(mode)
        row["observed_unreleased_crossing"] = crossing
        if (prefix["legality"] != "unknown" or prefix["task_compatibility"] != "partial"
                or prefix["boundary_reason"] not in ROUTE_BOUNDARIES or prefix["body_all"] is not True):
            candidate["rejected"].append("no_partial_directed_route_to_complete")
        if crossing:
            candidate["rejected"].append("observed_crossing_not_cleared")
        if candidate["rejected"]:
            row["selected"] = anchor
        return row["selected"]

def make_audit(arm, out, settings):
    if arm != ARM:
        raise ValueError(arm)
    return assemble(arm, out, settings, PartialRoute)

def install(simulation, planner, out, arm, settings="r32/registration/common_settings.json", options=None):
    from r9_student import install as native
    from policy30 import bind_edges
    audit = make_audit(arm, Path(out), settings)
    audit.bind_controller(simulation)
    native(planner, "DirectRule")
    audit.attach(planner)
    bind_edges(audit, planner, Path(out))
    audit.configure_run(options or {})
    return audit

