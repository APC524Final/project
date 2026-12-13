"""Fixtures shared by the GUI tests."""

import multiprocessing
import multiprocessing.connection
import time

import pytest


@pytest.fixture
def assert_processes_end():
    """Return a function that checks worker processes have ended.

    Do not use ``process.join(timeout)`` followed by ``process.is_alive()``
    for this. A process pool's manager thread polls and joins the same
    ``Process`` objects while it shuts down. ``Popen.poll`` treats the
    ``ECHILD`` error from a second ``waitpid`` as "still running", so
    ``is_alive()`` can report a process that has already exited as alive.

    A process's ``sentinel`` becomes ready when the process exits. Waiting on
    it asks the operating system directly, so it does not depend on which
    thread reaped the child.
    """
    def check(processes, timeout=10):
        processes = list(processes)
        sentinels = {p.sentinel: p for p in processes}
        pending = set(sentinels)
        # wait() returns whichever sentinels are ready; keep waiting for the
        # rest until the timeout runs out.
        end = time.monotonic() + timeout
        while pending:
            remaining = end - time.monotonic()
            ready = (multiprocessing.connection.wait(list(pending), max(remaining, 0))
                     if remaining > 0 else [])
            if not ready:
                alive = [sentinels[s].pid for s in pending]
                raise AssertionError(f"processes still running after {timeout} s: {alive}")
            pending -= set(ready)
    return check
