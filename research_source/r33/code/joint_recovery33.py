"""Combine the bounded stop/route rule with the observed-velocity ablation on each arm's own history."""
from pathlib import Path
from prefix_recovery33 import PrefixRecovery
from observed_speed33 import HistorySpeed
from risk_policy33 import assemble,EventRisk

class ObservedRecovery(HistorySpeed,PrefixRecovery):
    """The history selector and route recovery share a single actor projection and a single R32 audit."""
    @HistorySpeed.current_rows.setter
    def current_rows(self,rows):
        # Reuse the tested history computation, while preserving the registered method name for every decision.
        if self.context is None:
            self._current=rows
            return
        from physics33 import speeds
        k,clocks,history=self.context
        self._current,records=speeds(rows,history,clocks,True)
        if records:self.velocity_log.append(dict(k=k,clock=clocks[-1],records=records,applied=True))

def make_audit(arm,out,settings):
    policies={"Corridor-Feedback":ObservedRecovery,"PrefixEventStop":PrefixRecovery,"EventStop":EventRisk}
    return assemble(arm,out,settings,policies[arm])

def install(simulation,planner,out,arm,settings="r32/registration/common_settings.json"):
    from r9_student import install as native
    from policy30 import bind_edges
    audit=make_audit(arm,Path(out),settings)
    audit.bind_controller(simulation)
    native(planner,"DirectRule")
    audit.attach(planner)
    bind_edges(audit,planner,Path(out))
    audit.configure_run({})
    return audit

