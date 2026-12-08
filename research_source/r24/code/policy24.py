"""Run the two frozen selectors before the native high-level action is committed."""
from collections import deque
from time import perf_counter

from episode16 import actor_rows
from observe19 import Audit
from register19 import read
from rules24 import select


class Policy(Audit):
    def __init__(self, arm, out):
        super().__init__('development', 'D-0', out, read('r20/registration/contract.json'), None)
        self.policy = arm
        self.spent = False
        self.prior = deque(maxlen=24)

    def attach(self, planner):
        super().attach(planner)
        original_tick = planner._get_closed_loop_trajectory

        def remember(inp):
            ego = inp.history.current_state[0]
            result = original_tick(inp)
            self.prior.append(float(ego.dynamic_car_state.center_acceleration_2d.x))
            return result

        planner._get_closed_loop_trajectory = remember

    def decide(self, original, features, method):
        native, gains = super().decide(original, features, method)
        event = self.now
        begin = perf_counter()
        first = not self.spent and not event['protected'] and len(event['groups']) >= 2
        details = {}
        selected = native
        if first:
            previews = {m: self.pl.r9_preview[i, :41] for i, m in enumerate(event['modes']) if m in event['eligible']}
            choices, details = select(self.policy, event, previews, actor_rows(self.pl.r9_input), list(self.prior))
            self.spent = True
            if self.policy != 'Shadow':
                selected = choices[self.policy]
        event.update(selected=selected, policy=self.policy, r24=dict(first=first, spent=self.spent,
                     details=details, elapsed_ms=1000 * (perf_counter() - begin)))
        return selected, gains

