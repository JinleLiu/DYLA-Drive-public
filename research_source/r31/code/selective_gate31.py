"""Admit a behavior change only on a current physical or route relation; retain the existing pool."""
import math

from observable31 import Observer, allowed_pool, resolve

class RelationObserver(Observer):
    def observe(self, planner, event, features, state):
        facts, bindings = super().observe(planner, event, features, state)
        topology = bindings['retained_direct_inputs']['local_topology']
        edges = [topology['lanes'][key] for key in topology['current_lanes']]
        # A 45-degree forward cone separates crossing roads from simultaneously plausible continuations.
        forward = [e for e in edges if abs(e['tangent_error_rad']) <= math.pi / 4]
        reachable = [e for e in forward if e['part_of_route'] and e['directed_goal']['status'] == 'forward_path']
        facts['aligned_observed_corridors'] = len(forward)
        facts['aligned_legal_goal_corridors'] = len(reachable)
        facts['unique_observed_approach'] = len(forward) == len(reachable) == 1
        return facts, bindings

class EvidenceGate:
    def __init__(self, recovery):
        self.recovery = recovery
        self.handled_actors = set()

    def __call__(self, spec, facts, tail):
        proposed, reason, closed = resolve(spec, facts, tail)
        if closed:
            return tail, reason, True
        pool = {c['mode']: c for c in facts['pool']}
        passing = {c['mode']: c for c in allowed_pool(facts, tail)}
        base = pool[tail]
        behavior = spec['behavior']
        if behavior == 'RELEASE':
            native = next((c for c in passing.values() if c['reference']), None)
            if native is None or tail == native['mode']:
                return tail, 'native_already_selected_or_unavailable', True
            v = facts['speed_mps']
            # Exclude objects already in stopping distance. The common numerical selector uses the same
            # 1 s reaction time and 2 m/s^2 comfortable deceleration for stationary approaches.
            stop = v + v*v/4. + 3.
            observed = {a['ref'] for a in facts['actors'] if a['type'] == 'VEHICLE'
                        and a['route_ahead_m'] is not None and a['route_ahead_m'] > stop
                        and a['long_m'] > 0. and a['speed_mps'] is not None and a['speed_mps'] < 1.}
            if not facts['unique_observed_approach'] or v < self.recovery['exit_speed_mps']:
                return tail, 'no_unique_moving_approach', True
            if not observed or observed & self.handled_actors:
                return tail, 'no_new_stationary_route_encounter', True
            if (native['dist4_m'] - base['dist4_m'] < self.recovery['min_forward_gain_m']
                    or native['native_score'] < base['native_score']
                    or native['pdm_comfort'] < base['pdm_comfort']):
                return tail, 'native_does_not_improve_feasible_motion', True
            self.handled_actors.update(observed)
            return native['mode'], 'native_once_for_observed_stationary_approach', True
        if proposed == tail:
            return tail, reason, closed
        alt = passing[proposed]
        if behavior == 'FOLLOW' and alt['pdm_comfort'] > base['pdm_comfort']:
            return proposed, 'current_comfort_class_improvement', False
        if behavior == 'YIELD':
            refs = set(spec['actor_refs'])
            overlap = (base['overlap_ref'] in refs and base['first_overlap_s'] is not None)
            improves_order = any(zone['actor_ref'] in refs and zone['options'].get(str(tail)) == 'conflict'
                                 and zone['options'].get(str(proposed)) in ('after','yield')
                                 for zone in facts['conflict_order'])
            if overlap or improves_order:
                return proposed, 'visible_referent_conflict_resolved', False
        return tail, 'no_observed_remedy_for_quality_action', True
