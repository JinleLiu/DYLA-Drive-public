"""R16 reference decision arithmetic, standard library. Run this file for synthetic unit checks.

The planner computes the inputs from current geometry. This module is not a simulator,
motion matcher or trajectory admission test. Fields are already in the common [0,1] scale.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Optional


@dataclass(frozen=True)
class Proposal:
    lineage: str
    native_rank: int
    gate_pass: bool
    reliable: bool
    progress: float
    ttc: float
    comfort: float
    progress_after_clear: float
    temporal_clearance: float

    def __post_init__(self):
        values = (self.progress, self.ttc, self.comfort,
                  self.progress_after_clear, self.temporal_clearance)
        if any(not isfinite(v) or not 0.0 <= v <= 1.0 for v in values):
            raise ValueError("invalid normalized quantity")
        if self.native_rank < 0 or not self.lineage:
            raise ValueError("candidate identity or rank missing")


def value(p: Proposal, relation: bool, conflict_zone: bool) -> float:
    if relation and conflict_zone:
        return p.temporal_clearance * (5 * p.progress_after_clear + 5 * p.ttc + 2 * p.comfort) / 12
    return (5 * p.progress + 5 * p.ttc + 2 * p.comfort) / 12


def nominate(shortlist: Iterable[Proposal], relation: bool, conflict_zone: bool) -> Optional[Proposal]:
    """Input has already passed per-candidate processing, native-winner exclusion and physical dedup."""
    shortlist = list(shortlist)
    if len(shortlist) > 4:
        raise ValueError("the registered shortlist contains at most four alternates")
    valid = [p for p in shortlist if p.reliable and p.gate_pass]
    if not valid:
        return None
    if relation:
        return min(valid, key=lambda p: (-value(p, True, conflict_zone), p.native_rank, p.lineage))
    return min(valid, key=lambda p: (p.native_rank, p.lineage))


def accept(anchor: Proposal, alternate: Optional[Proposal], relation: bool, conflict_zone: bool,
           cycle_available: bool = True) -> bool:
    """Use new measurements from matched control previews here. False executes the unchanged anchor."""
    if not cycle_available or not anchor.reliable or alternate is None:
        return False
    if not alternate.reliable or not alternate.gate_pass or alternate.lineage == anchor.lineage:
        return False
    if not anchor.gate_pass:
        return True
    return value(alternate, relation, conflict_zone) > value(anchor, relation, conflict_zone) + 1e-9


def run_checks() -> None:
    from dataclasses import replace
    a = Proposal("anchor", 0, True, True, .8, .8, .7, .2, .25)
    b = Proposal("native_second", 1, True, True, .9, .6, .8, .1, .2)
    c = Proposal("yield_then_go", 2, True, True, .7, .7, .8, .65, 1.)
    assert nominate([b, c], False, True) == b
    assert nominate([b, c], True, True) == c
    assert accept(a, c, True, True) and not accept(a, c, False, True)
    assert not accept(a, c, True, True, cycle_available=False)
    assert not accept(a, replace(c, gate_pass=False), True, True)
    assert not accept(replace(a, reliable=False), c, True, True)
    assert not accept(a, replace(a, lineage="duplicate_geometry"), True, False)
    assert accept(replace(a, gate_pass=False), c, True, True)
    assert nominate([replace(c, gate_pass=False)], True, True) is None
    assert value(a, True, False) == value(a, False, False)
    print("R16 arithmetic checks passed (synthetic inputs).")


if __name__ == "__main__":
    run_checks()
