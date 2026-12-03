"""Bounded calls: how a local adapter keeps its `timeout_s` over blocking code it wraps (P04).

Today's local code (`objects.put`, `fetch_asset`, file reads) blocks and takes no time limit. `BoundedCalls`
runs one such call in a daemon worker thread and waits for it at most `timeout_s`; when the limit passes, it
sets the call's `stop` event and raises `PortTimeout` (the outcome is unknown: the call may still finish).

What it cannot do: Python cannot interrupt a thread, so a call that does not look at `stop` keeps running
after the timeout (a `put` may still publish its object afterwards, atomically). Each adapter says what its
call does with `stop`.

It is also the seam where a conformance harness injects transport faults (stall, late answer, lost answer):
a harness passes a subclass to the adapter. The product uses this class only.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable

from mlops_factory.ports.errors import PortTimeout


def check_timeout(op: str, timeout_s: float) -> None:
    """Every port operation takes a finite `timeout_s` > 0 (`ports.common.TimeoutSeconds`)."""
    if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError(f"{op}: timeout_s must be a finite number > 0, got {timeout_s!r}")


class BoundedCalls:
    """Runs one blocking call of a local adapter within its time limit."""

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        """Run `fn(stop)` in a worker thread; return its result or raise its exception, or raise `PortTimeout`
        (after setting `stop`) when it has not answered within `timeout_s`."""
        check_timeout(op, timeout_s)
        stop = threading.Event()
        results: list[T] = []
        errors: list[BaseException] = []

        def work() -> None:
            try:
                results.append(fn(stop))
            except BaseException as exc:  # noqa: BLE001 - handed to the caller (or dropped after a timeout)
                errors.append(exc)

        worker = threading.Thread(target=work, name=f"local-adapter-{op}", daemon=True)
        worker.start()
        worker.join(timeout_s)
        if worker.is_alive() or not (results or errors):
            stop.set()
            raise PortTimeout(f"{op}: no answer within {timeout_s} s; it may still finish (re-send it)")
        if errors:
            raise errors[0]
        return results[0]
