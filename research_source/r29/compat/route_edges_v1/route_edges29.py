"""Route-end compatibility for the frozen candidate, confined to the original failing expression."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json

import numpy as np

import bounded_edges29

ORIGINAL_SHA = "411bde7da28ab65a52529cb160188a26a4c999c07368bc39596e3b78e6e1c09f"
state = ContextVar("r29_route_edge_record", default=None)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def at_terminal_mask(error, original):
    tb = error.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    if tb.tb_frame.f_code is not original.__code__:
        return False
    data = tb.tb_frame.f_locals
    if not all(k in data for k in ("s", "route", "left", "edges", "near", "limit")):
        return False
    n = len(data["s"])
    return (n >= 3 and data["route"].shape == (n, 2) and data["left"].shape == (n, 2)
            and data["edges"].shape == (n-1, 2) and data["near"].shape == (n-1,)
            and data["limit"] == n+1 and "broadcast" in str(error))


class Evidence:
    def __init__(self, folder, check_success=False):
        self.folder = Path(folder)
        self.check_success = check_success
        self.unchanged = 0
        self.examples = []
        self.step = None

    def evaluate(self, original, geometry, preview):
        try:
            value = original(geometry, preview)
        except ValueError as error:
            if not at_terminal_mask(error, original):
                raise
            value = bounded_edges29.local_path_motion(geometry, preview)
            event = dict(step=self.step, vertices=len(geometry.s), edges=len(geometry.s)-1, result=value)
            if len(self.examples) < 2:
                self.folder.mkdir(parents=True, exist_ok=True)
                path = self.folder / ("route_edge_input_%02d.npz" % len(self.examples))
                np.savez_compressed(path, xy=geometry.xy, s=geometry.s, preview=preview)
                event.update(file=path.name, sha256=digest(path))
            self.examples.append(event)
            return value
        if self.check_success:
            assert bounded_edges29.local_path_motion(geometry, preview) == value
        self.unchanged += 1
        return value

    def finish(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        data = dict(build="route-edges-v1", owner_source_sha=ORIGINAL_SHA,
                    wrapper_sha256=digest(__file__), projection_sha256=digest(bounded_edges29.__file__),
                    successful_original_calls=self.unchanged, dual_success_check=self.check_success,
                    former_dimension_errors=len(self.examples), corrected_calls=self.examples)
        p=self.folder / "route_edge_execution.json"
        tmp=p.with_suffix(".writing")
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        tmp.replace(p)


def enable():
    import policy29
    if getattr(policy29.local_path_motion, "_r29_route_edges", False):
        return
    assert digest(policy29.__file__) == ORIGINAL_SHA
    original = policy29.local_path_motion
    def evaluate(geometry, preview):
        record = state.get()
        if record is None:
            return original(geometry, preview)
        return record.evaluate(original, geometry, preview)
    evaluate._r29_route_edges = True
    policy29.local_path_motion = evaluate


@contextmanager
def recording(record):
    enable()
    token=state.set(record)
    try:
        yield
    finally:
        state.reset(token)


def install_frozen(simulation, planner, out, method, selection):
    """Same interface as PATCH_READY, including the original audit.finish() call."""
    from planner_interface29 import install_frozen as install_original
    from variants29 import H
    audit = install_original(simulation, planner, out, method, selection)
    if method != H:
        return audit
    record = Evidence(out)
    normal_step = planner.compute_trajectory
    normal_finish = audit.finish
    def step(inp):
        record.step = int(inp.iteration.index)
        with recording(record):
            return normal_step(inp)
    def finish():
        try:
            normal_finish()
        finally:
            record.finish()
    planner.compute_trajectory = step
    audit.finish = finish
    return audit
