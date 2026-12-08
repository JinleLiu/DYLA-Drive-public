"""Pure R26 decision overlay. The caller owns the R25 first-use and release state."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Decision:
    mode: int
    reason: str


def choose(*, first_opportunity: bool, protected: bool, native_mode: int,
           proposed_mode: int, yield_mode: int, native_pdm_ttc: Optional[float],
           proposed_pdm_ttc: Optional[float]) -> Decision:
    """Inputs are current executable actions after R25 protection and light release."""
    if not first_opportunity or protected or proposed_mode == native_mode:
        return Decision(proposed_mode, "unchanged")
    if native_mode != yield_mode:
        return Decision(proposed_mode, "native_not_yield")
    if native_pdm_ttc not in (0, 1) or proposed_pdm_ttc not in (0, 1):
        return Decision(proposed_mode, "missing_or_invalid_ttc")
    if native_pdm_ttc == 1 and proposed_pdm_ttc == 0:
        return Decision(native_mode, "preserve_yield")
    return Decision(proposed_mode, "ttc_no_downgrade")
