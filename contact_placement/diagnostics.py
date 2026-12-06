"""
Why a Hall / Ring placement failed, for the GUI's device preview.

place_hall / place_ring return None when a flake can't take a device; that
is all the pipeline needs. Inside `collect_failures()` each of those exits
also records a one-line reason (naming the config field involved). Outside
it note() does nothing, so the pipeline's behaviour and speed are unchanged.
Thread-local, so a preview running in a worker thread never sees another
thread's reasons.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

_local = threading.local()


@contextmanager
def collect_failures():
    """with collect_failures() as reasons: ... -> reasons is a list[str]."""
    previous = getattr(_local, 'reasons', None)
    _local.reasons = []
    try:
        yield _local.reasons
    finally:
        _local.reasons = previous


def note(reason: str) -> None:
    reasons = getattr(_local, 'reasons', None)
    if reasons is not None:
        reasons.append(reason)
