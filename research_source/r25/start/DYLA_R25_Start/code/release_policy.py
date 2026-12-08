"""R25 J1-Release. Invoke once per chronological high-level decision, reset at initialization.
The caller performs original J1 admissibility and selection on the current unmodified pool.
All clocks, real future and episode identifiers are outside this interface.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class HighLevelMemory:
    previous_route_red: bool = False
    spent: bool = False


def select(memory, *, protected, physically_distinct_group_count, route_red_now,
           native_mode, frozen_j1_mode=None):
    first = not memory.spent and not protected and physically_distinct_group_count >= 2
    if route_red_now and not protected:
        raise ValueError("An active route-red condition must be protected under the frozen contract")
    mode = native_mode
    if first and not memory.previous_route_red:
        if frozen_j1_mode is None:
            raise ValueError("A normal opportunity requires the frozen J1 result")
        mode = frozen_j1_mode
    return mode, HighLevelMemory(bool(route_red_now), memory.spent or first)
