"""Separate first-choice utility from the priority of current, observed protection."""
from pathlib import Path
from time import perf_counter
import json
import policy29
from policy26 import Guard
from history_init29 import HistoryInit
from variants29 import H
from policy30 import utility_decision, bind_edges

H_ORDER = 'Q31-HOrderGate'
RELEASE_ONLY = 'Q31-ReleaseRecheck'
FEEDBACK = 'Q31-FeedbackRelease'
METHODS = (H_ORDER, RELEASE_ONLY, FEEDBACK)


class Quality31(HistoryInit):
    def __init__(self, method, out, settings):
        super().__init__(H, Path(out), settings)
        if method not in METHODS:
            raise ValueError(method)
        self.method31 = method

    def decide(self, original, features, method):
        guarded, gains = Guard.decide(self, original, features, method)
        e = self.now
        begin = perf_counter()
        native = e['native']
        route_red = bool(e['r25']['route_red_now'])
        release = bool(e['r25']['release'])
        joint = bool(e['r26']['joint'])
        own_braking = bool(guarded == 4 and e['pluto_brake'])
        live_lock = bool(e['protected'] or e['native_brake'] or own_braking or route_red or joint)
        prior_controls = len(self.commands)
        feedback = bool(prior_controls and int(self.commands[-1][1]) <= int(e['clock']))
        # A prior red light still consumes the inherited first opportunity.
        # A currently clear route can re-enter recovery only on this arm's fresh history and safeguards.
        base = guarded
        reason = 'inherited_guard'
        details = None
        can_compare = not live_lock and not release and e['r24']['first'] and guarded != native
        if can_compare and (self.method31 != FEEDBACK or feedback):
            geo = self.data[1]
            paths = {m: policy29.local_path_motion(geo, self.pl.r9_preview[e['modes'].index(m)])
                     for m in (native, guarded)}
            veto, details = utility_decision(native, guarded, features, paths, e['zones'],
                                            float(self.pl.recipe['option_period_seconds']))
            if veto:
                base, reason = native, 'observed_utility'
        elif can_compare:
            reason = 'awaiting_first_executed_control'
        proposed, info = self.choose(base, e, features)
        selected = proposed
        if self.method31 != H_ORDER and live_lock:
            selected = guarded
            self.ticks = 0
            info['after'] = 0
        assert selected in e['eligible']
        self.changed_cycle = selected != base
        trace = dict(d0=native, shadow_j1=e['r25']['j1'], after_release=e['r26']['intended'],
                     after_guard=guarded, joint=joint, first_spent=e['r25']['spent'], protected=live_lock,
                     base=base, base_reason=reason, utility=details, recovery_proposal=proposed, selected=selected)
        e.update(policy=self.method31, selected=int(selected), r30=trace,
                 r29=dict(info, selected=selected, triggered=self.changed_cycle, select_ms=(perf_counter()-begin)*1000),
                 r31=dict(method=self.method31, prior_controller_steps=prior_controls, feedback_ready=feedback,
                          past_route_red_release=release, current_route_red=route_red, live_lock=live_lock,
                          hard_yield=joint, prior_red_recovery=bool(release and not live_lock and selected!=guarded),
                          recovery_before_lock=proposed, final=selected))
        return selected, gains


def make_audit(method, out, settings):
    params=json.loads(Path(settings).read_bytes())['recovery']
    if method==H:
        return HistoryInit(H, Path(out), params)
    return Quality31(method, out, params)


def install_frozen(simulation, planner, out, method, selection):
    from r9_student import install
    audit=make_audit(method,out,selection)
    audit.bind_controller(simulation)
    install(planner,'DirectRule')
    audit.attach(planner)
    bind_edges(audit,planner,out)
    return audit
