"""The sacrificial child of `io.probe_in_child`: load verified bytes from stdin, predict once.

Run as `python -I -m mlops_factory.tabular._probe <library>`. Prints `probe_ok` on success. If the
native library crashes, hangs or runs out of memory, only this process dies. Core dumps are disabled
and the CPU time is limited; an address-space limit is attempted (macOS may ignore it).
"""

from __future__ import annotations

import contextlib
import os
import resource
import sys


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    seconds = int(os.environ.get("MLOPS_PROBE_CPU_SECONDS", "65"))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    with contextlib.suppress(ValueError, OSError):  # not enforced everywhere; the parent watches RSS
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in ("xgboost", "lightgbm"):
        return 64
    _limits()
    data = sys.stdin.buffer.read()
    import numpy as np

    from mlops_factory.tabular.io import _native_load

    library = argv[0]
    model = _native_load(library, data)  # type: ignore[arg-type]
    if library == "xgboost":
        import xgboost

        rows = np.zeros((1, int(model.num_features())))
        model.predict(xgboost.DMatrix(rows, nthread=1))
    else:
        model.predict(np.zeros((1, int(model.num_feature()))), num_threads=1)
    sys.stdout.write("probe_ok\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
