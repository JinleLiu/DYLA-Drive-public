"""Confirm an early interrupt on an already-observed track with the installed tracking model."""
from pathlib import Path
from time import perf_counter

from common import arrays
from observe19 import hashed, write_gz
from partial_route33 import PartialRoute
from physics33 import actors, aligned, risk, stop_trajectory
from recovery_choice32 import RecoveryChoice
from risk_policy33 import EMERGENCY, assemble

ARM = "Confirmed-Risk-Recovery"


def history_context(inp):
    current = inp.history
    clocks = [int(ego.time_us) for ego in current.ego_states]
    assert len(clocks) == len(current.observations)
    history = []
    for t, obs in zip(clocks, current.observations):
        frame = []
        if .5 <= (clocks[-1] - t) * 1.e-6 <= 1.000001:
            for obj in obs.tracked_objects.tracked_objects:
                if obj.tracked_object_type.name == "PEDESTRIAN":
                    frame.append((str(obj.track_token), "PEDESTRIAN", float(obj.center.x), float(obj.center.y)))
        history.append(frame)
    return int(inp.iteration.index), clocks, history


class ConfirmedRisk(PartialRoute):
    def attach(self, pl):
        # Install the frozen anchor once. This loop replaces the early refresh
        # scheduler, retaining the complete tracked arbitration at each refresh.
        RecoveryChoice.attach(self, pl)
        compute = pl.compute_trajectory
        self.previous_reference = None
        self.previous_tracks = set()
        self.confirmations = []

        def step(inp):
            self.context = history_context(inp)
            k = int(inp.iteration.index)
            ego, observation = inp.history.current_state
            self.pending_stop = None
            start = perf_counter()
            self.current_rows = actors(observation)
            vehicle = ego.car_footprint.vehicle_parameters
            projected = aligned(self.actual_prev, ego)
            alarm = risk(projected, self.current_rows, vehicle) if projected is not None else None
            hazards = {h["track"] for h in (alarm or {}).get("contacts", []) if h["t_s"] <= 3.}
            cheap_ms = (perf_counter() - start) * 1000
            due = bool(hazards - self.last_seen_risk) or (bool(hazards) and k >= self.next_refresh)
            if due and pl.until > k and not (hazards - self.previous_tracks):
                hazards = self.confirm(ego, vehicle, k, hazards)
            self.hazard = bool(hazards)
            early = due and self.hazard
            self.forced_high = bool(early and pl.until > k)
            if self.forced_high:
                pl.until = k
            if early:
                self.next_refresh = k + self.cooldown
            self.previous_tracks = {row[0] for row in self.current_rows}
            self.last_seen_risk = hazards
            before = perf_counter()
            raw = compute(inp)
            mode = int(pl.ticklog[-1]["option"])
            selected = self.pending_stop is not None
            held = k < self.keep_stop
            actual = self.pending_stop if selected else stop_trajectory(ego, pl) if held else raw
            times, states = arrays(actual)
            if selected or held:
                pl.rpc.end()
                pl.previous = (int(times[0]), states.copy())
                pl.active = 0
                pl.warm = None
                pl.until = self.keep_stop
                pl.ticklog[-1]["option"] = EMERGENCY
            self.actual_prev = (int(times[0]), states)
            self.previous_reference = actual
            prior = self.issued_prefix.hexdigest()
            self.issued_prefix.update(bytes.fromhex(hashed(times)))
            self.issued_prefix.update(bytes.fromhex(hashed(states)))
            self.dispatch.append(dict(k=k, clock=int(ego.time_us), alarm=alarm, early_high=self.forced_high,
                cheap_monitor_ms=cheap_ms, total_monitor_ms=(before-start)*1000, native_returned_mode=mode,
                submitted=EMERGENCY if selected or held else mode, holding_stop=held,
                submitted_sha256=hashed(states), reference_start=int(times[0]), observed_count=len(self.current_rows),
                issued_prefix_sha256=prior))
            return actual

        pl.compute_trajectory = step

    def confirm(self, ego, vehicle, k, hazards):
        previous = self.previous_reference
        remaining = (previous.end_time.time_us - int(ego.time_us)) * 1.e-6
        # If the old reference is too short to preflight, keep the original interrupt.
        required = 3. + .1 * self.forecast.settings["lookahead_steps"]
        entry = dict(k=k, clock=int(ego.time_us), prior_issue=self.dispatch[-1]["submitted_sha256"],
                     polyline_tracks=sorted(hazards), remaining_s=remaining, required_s=required)
        if remaining < required:
            entry.update(reason="reference_too_short", tracked=None, interrupt=True)
        else:
            trajectory, commands = self.forecast.trace(ego, previous, k, n=30)
            contacts = risk(trajectory, self.current_rows, vehicle)
            hazards = {hit["track"] for hit in contacts["contacts"]}
            entry.update(reason="same_absolute_reference_under_controller", tracked=contacts, interrupt=bool(hazards),
                         forecast_sha256=hashed(trajectory), control_sha256=hashed(commands))
            self.bank33[f"k{k:03}_confirm_tracker"] = trajectory
            self.bank33[f"k{k:03}_confirm_commands"] = commands
        self.confirmations.append(entry)
        return hazards

    def save(self):
        super().save()
        write_gz(self.out/"interrupt33.json.gz", self.confirmations)


def make_audit(arm, out, settings):
    if arm != ARM:
        raise ValueError(arm)
    return assemble(arm, out, settings, ConfirmedRisk)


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

