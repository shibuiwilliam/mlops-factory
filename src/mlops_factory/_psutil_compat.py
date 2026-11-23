"""psutil compatibility: an unreadable process is AccessDenied, never a SystemError (H02-R2).

psutil 7.2.2 on macOS sometimes raises `SystemError: <built-in function proc_environ> returned a
result with an exception set` (and the same from `proc_cmdline`) for a process whose
`sysctl(KERN_PROCARGS2)` fails with errno 0: the C extension sets a PermissionError but still returns
a value. Every process scan in the Factory (runtime ownership, slot records, the Claude adapter, the
MLflow server, the executor, and the tests' own scans) catches `psutil.Error` for processes it may
not read; the SystemError escaped all of them (an L03 verify, then an M4 full-suite run).

`install()` wraps the two `psutil.Process` methods that read KERN_PROCARGS2 so that this error
becomes `psutil.AccessDenied` for that pid. Nothing else changes: a readable process returns what
psutil returns, and any other exception propagates. It is installed when the package is imported.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

PATCHED = "_factory_systemerror_as_access_denied"
METHODS = ("environ", "cmdline")


def install() -> bool:
    """Wrap the methods once; False when psutil is not importable (nothing to do)."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a locked dependency
        return False
    if getattr(psutil.Process, PATCHED, False):
        return True
    for name in METHODS:
        original: Callable[..., Any] = getattr(psutil.Process, name)

        @functools.wraps(original)
        def wrapper(self: Any, *args: Any, __original: Callable[..., Any] = original, **kwargs: Any) -> Any:
            try:
                return __original(self, *args, **kwargs)
            except SystemError as exc:
                raise psutil.AccessDenied(self.pid, msg=f"unreadable process ({exc})") from exc

        setattr(psutil.Process, name, wrapper)
    setattr(psutil.Process, PATCHED, True)
    return True
