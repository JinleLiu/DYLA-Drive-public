"""One qualified route choice alongside the previously tested exit and risk rules."""
from pathlib import Path
from time import perf_counter

import numpy as np

from behavior_v2_core31 import rng
from clearance_exit33 import ClearanceExit
from mission_exit33 import tracked_facts
from observe19 import write_gz
from risk_policy33 import assemble
from route_preference33 import route_comparison
from turn_load33 import LAT_LIMIT_MPS2, peak_load

ARM = "Route-Commit-Recovery"


class RouteCommit(ClearanceExit):
    def __init__(self, audit, out, settings, arm):
        super().__init__(audit, out, settings, arm)
        self.route_checks = []
        self.route_traces = {}
        self.consumed = False

    def new_decision(self, pl, event, features, anchor):
        current = super().new_decision(pl, event, features, anchor)
        if self.consumed or current != anchor or len(event["eligible"]) < 2:
            return current
        past = event["r29"]
        if event["r30"]["protected"] or event["r26"]["joint"] or not past["normal"] or past["wait"]["objects"]:
            return current
        k = int(event["k"])
        if self.exit_checks and self.exit_checks[-1]["k"] == k and self.exit_checks[-1]["turn"] is not None:
            return current
        before = rng()
        start = perf_counter()
        item = self.events[-1]
        if "rows" not in item:
            item, _ = self.enhanced(pl,event,features,anchor)
        assert (item["k"], item["clock"], item["pool_sha256"]) == (k, event["clock"], event["pool_hash"])
        data = tracked_facts(self,pl,event,item,anchor)
        assert rng() == before
        if data is None:
            return current
        physical, menu, paths, controls, proof = data
        qualified = route_comparison(menu)
        proposed = int(physical["binding"][menu["numeric"]]["slot"])
        record = dict(k=k,clock=event["clock"],anchor=anchor,numeric=proposed,selected=current,event=menu["event"],
                      qualified=qualified,pool=event["pool_hash"],history=item["history_sha256"],
                      elapsed_ms=(perf_counter()-start)*1000)
        self.route_checks.append(record)
        if qualified is None:
            return current
        load = peak_load(paths[proposed])
        blocked = item.get("crossing_release",{}).get("blocked",{}).get(proposed)
        if not blocked and load["peak_mps2"] <= LAT_LIMIT_MPS2:
            current = proposed
            self.consumed = True
        record.update(physical=physical,menu=menu,load=load,blocked=blocked,grounding=proof,selected=current,
                      preceding_issued=self.issued_prefix.hexdigest())
        for m in (anchor, proposed):
            self.route_traces[f"k{k:03}_{m}_tracker"] = paths[m]
            self.route_traces[f"k{k:03}_{m}_commands"] = controls[m]
        return current

    def save(self):
        super().save()
        write_gz(self.out/"route33.json.gz",self.route_checks)
        np.savez_compressed(self.out/"route_tracking33.npz",**self.route_traces)


def make_audit(arm,out,settings):
    if arm != ARM:
        raise ValueError(arm)
    return assemble(arm,out,settings,RouteCommit)


def install(simulation, planner, out, arm, settings="r32/registration/common_settings.json", options=None):
    from r9_student import install as native
    from policy30 import bind_edges
    audit = make_audit(arm,Path(out),settings)
    audit.bind_controller(simulation)
    native(planner,"DirectRule")
    audit.attach(planner)
    bind_edges(audit,planner,Path(out))
    audit.configure_run(options or {})
    return audit

