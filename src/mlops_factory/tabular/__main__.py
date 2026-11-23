"""`python -m mlops_factory.tabular check`: explicit availability and process-safety diagnosis.

Prints one JSON line with a reason code and exits nonzero when tabular models cannot be used
(70: group or OpenMP library missing; 71: torch was imported before the boosters). It never installs
anything and never substitutes another model; the remedy is text for a human.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence

from mlops_factory.tabular.process import (
    EXIT_UNAVAILABLE,
    EXIT_UNSAFE_PROCESS,
    TabularProcessError,
    TabularUnavailable,
    booster_versions,
    ensure_safe_process,
)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args != ["check"]:
        print("usage: python -m mlops_factory.tabular check", file=sys.stderr)
        return 64
    try:
        ensure_safe_process()
    except TabularUnavailable as exc:
        print(json.dumps({"ok": False, "reason": exc.reason, "remedy": exc.remedy, "detail": exc.detail}))
        return EXIT_UNAVAILABLE
    except TabularProcessError as exc:
        print(json.dumps({"ok": False, "reason": exc.reason, "remedy": exc.remedy, "detail": exc.detail}))
        return EXIT_UNSAFE_PROCESS
    print(json.dumps({"ok": True, "reason": "ok", "versions": booster_versions()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
