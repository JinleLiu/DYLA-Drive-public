"""Directed exit and approach-speed arbitration on a shared observation and tracker pass."""
from pathlib import Path
from time import perf_counter
import numpy as np

from behavior_v2_core31 import rng
from confirmed_risk33 import ConfirmedRisk
from mission_exit33 import tracked_facts
from observe19 import write_gz
from peer_facts33 import physical_key
from risk_policy33 import assemble
from turn_load33 import approach

ARM = "Clearance-Exit-Recovery"


class ClearanceExit(ConfirmedRisk):
    def __init__(self, audit, out, settings, arm):
        super().__init__(audit, out, settings, arm)
        self.exit_checks = []
        self.exit_traces = {}

    def new_decision(self, pl, event, features, anchor):
        current = super().new_decision(pl, event, features, anchor)
        if current != anchor or len(event["eligible"]) < 2:
            return current
        rec = event["r29"]
        if event["r30"]["protected"] or event["r26"]["joint"] or not rec["normal"] or rec["wait"]["objects"]:
            return current
        t0 = perf_counter()
        before = rng()
        item = self.events[-1]
        if "rows" not in item:
            item, _ = self.enhanced(pl, event, features, anchor)
        k = int(event["k"])
        assert item["k"]==k and item["clock"]==event["clock"] and item["pool_sha256"]==event["pool_hash"]
        # A change needs one unambiguous approach lane and a goal-connected connector.
        # Screen before new tracker work. Full footprint and receiving lane are checked on every preview.
        ego = pl.r9_input.history.current_state[0].center
        locations = self.projector.candidates([ego.x,ego.y],ego.heading)
        tile = self.maps[item["map_sha256"]]
        if len(locations)!=1 or not locations[0][0].startswith("l/") or not tile["goal_search_complete"]:
            return current
        edges = self.projector.edges
        links = [l for l in edges[locations[0][0]]["successors"] if l in edges and l.startswith("c/")
                 and edges[l]["in_route"] and edges[l]["goal_reachable"]]
        if len(links)!=1:
            return current
        result = tracked_facts(self, pl, event, item, anchor)
        if result is None:
            return current
        physical, menu, paths, controls, proof = result
        assert rng()==before
        q = physical_key(anchor)
        exit_tradeoff = menu["exit_choice"]=="one_forecast_clears_the_connector" and q in menu["pair"]
        proposed = int(physical["binding"][menu["numeric"]]["slot"]) if exit_tradeoff else anchor
        exclusions = item.get("crossing_release",{}).get("blocked",{})
        blocked = exclusions.get(proposed)
        if blocked:
            proposed = anchor
        turn = None
        # If the incumbent has only entered a connector by the horizon, the
        # geometry of the exit is unresolved. Recheck on the next observation.
        incumbent = menu["candidates"][q]["tracker_clock_and_exit"]
        has_exit = incumbent["rear_and_body_clear_of_connector_s"] is not None
        if proposed==anchor and not blocked and has_exit:
            proposed, turn = approach(menu, paths, anchor, exclusions)
        save = dict(k=k, clock=event["clock"], anchor=anchor, selected=proposed,
            pool=event["pool_hash"], history=item["history_sha256"], map_sha256=item["map_sha256"],
            connector=links[0], pair=menu["pair"], choice=menu["exit_choice"], blocked=blocked,
            elapsed_ms=(perf_counter()-t0)*1000, preceding_issued=self.issued_prefix.hexdigest())
        save.update(turn=turn,incumbent_exit_s=incumbent["rear_and_body_clear_of_connector_s"],unreleased=list(exclusions))
        if exit_tradeoff or turn is not None:
            save.update(physical=physical, menu=menu, grounding=proof)
            for m, path in paths.items():
                self.exit_traces[f"k{k:03}_{m}_tracker"] = path
                self.exit_traces[f"k{k:03}_{m}_commands"] = controls[m]
        self.exit_checks.append(save)
        return proposed

    def save(self):
        super().save()
        write_gz(self.out/"exit33.json.gz", self.exit_checks)
        np.savez_compressed(self.out/"exit_tracking33.npz", **self.exit_traces)


def make_audit(arm, out, settings):
    if arm != ARM:
        raise ValueError(arm)
    return assemble(arm, out, settings, ClearanceExit)


def install(simulation, planner, out, arm, settings="r32/registration/common_settings.json", options=None):
    from r9_student import install as native
    from policy30 import bind_edges
    audit = make_audit(arm, Path(out), settings)
    audit.bind_controller(simulation)
    native(planner,"DirectRule")
    audit.attach(planner)
    bind_edges(audit,planner,Path(out))
    audit.configure_run(options or {})
    return audit



