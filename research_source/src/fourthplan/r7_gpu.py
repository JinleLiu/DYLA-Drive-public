"""Serialize external GPU inference and teacher calls across the R7 workers."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
@contextmanager
def gpu_slot():
    directory=Path('r7/resources')
    directory.mkdir(exist_ok=True,parents=True)
    with (directory/'gpu_inference.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(fp,fcntl.LOCK_UN)
