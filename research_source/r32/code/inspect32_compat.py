"""Look up the active R29 terminal-edge compatibility function at the measurement time."""
import policy29
import inspect32

def old_reference(geometry,preview):
    return policy29.local_path_motion(geometry,preview)

# The parent configures the active compatibility wrapper on entering each low-level tick.
inspect32.local_path_motion=old_reference
from inspect32 import Inspect,wrap_audit,make_audit
