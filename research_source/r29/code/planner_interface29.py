"""Attach the frozen cross-protocol policy to the initialized planner of an actual simulation."""
from pathlib import Path
import json
def install_frozen(simulation,planner,out,method,selection):
    # The caller owns the scenario, goal, route, server session and modified PlannerInput stream.
    # Never reconstruct a scenario or shorten a modified variant id here.
    from r9_student import install
    from policy26 import Guard
    from policy29 import Selector,Y,SIMPLE,RECOVERY
    from variants29 import H
    assert method in (Y,SIMPLE,RECOVERY,H)
    settings=json.loads(Path(selection).read_bytes())['recovery']
    if method==H:
        from history_init29 import HistoryInit
        audit=HistoryInit(method,Path(out),settings)
    else:audit=Guard(Y,Path(out)) if method==Y else Selector(method,Path(out),settings)
    audit.bind_controller(simulation)
    install(planner,'DirectRule');audit.attach(planner)
    return audit
