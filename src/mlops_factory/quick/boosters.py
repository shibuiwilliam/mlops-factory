"""Which gradient-boosting libraries Quick modeling may use (design 18 sections 7.1 and 10).

`available_boosters()` NEVER raises. It answers one question: may this process fit LightGBM and XGBoost?
It says no, with a reason code, when

- `FACTORY_QUICK_DISABLE_BOOSTERS=1` is set (the switch is read first and nothing is imported),
- the libraries are not installed (`group_missing`) or do not import (`import_failed`, which includes the
  `ImportError` the pytest tripwire in `tests/conftest.py` raises for xgboost and lightgbm),
- the OpenMP runtime is missing (`libomp_missing`),
- torch entered the process before the boosters (`torch_before_booster`: fitting would crash it).

The answer comes from `mlops_factory.tabular`, which is imported FIRST and imports both libraries before
anything can pull in torch (the repository rule, `tabular/process.py`). The import happens inside the
function, never at module level, so importing this module costs nothing and stays safe in a process that
must not load the boosters. A caller that gets `available=False` drops the booster families from the
candidates, keeps going, and records one `booster_unavailable` warning per family (`status.warnings()`).
Nothing here installs a package or substitutes another model.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field

from mlops_factory.quick.errors import WarningCode
from mlops_factory.quick.results import StepWarning

DISABLE_ENV = "FACTORY_QUICK_DISABLE_BOOSTERS"
BOOSTER_FAMILIES: tuple[str, ...] = ("lightgbm", "xgboost")

REASON_DISABLED = "disabled"
_REASON_DEFAULT = "import_failed"
# the codes `mlops_factory.tabular` can carry (tabular/process.py); anything else is `import_failed`
KNOWN_REASONS: frozenset[str] = frozenset(
    {"group_missing", "libomp_missing", "import_failed", "torch_before_booster", "torch_after_booster"}
)


@dataclass(frozen=True)
class BoosterStatus:
    """The answer of `available_boosters()`.

    `families` are the booster families that can be fitted (all of `BOOSTER_FAMILIES` or none: the tabular
    package imports both libraries or fails as a whole). `reason` is a reason code when unavailable.
    """

    available: bool
    families: tuple[str, ...] = ()
    reason: str | None = None
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def unavailable_families(self) -> tuple[str, ...]:
        return tuple(f for f in BOOSTER_FAMILIES if f not in self.families)

    def warnings(self) -> tuple[StepWarning, ...]:
        """One `booster_unavailable` warning per family that is not available (which family, why)."""
        return tuple(
            StepWarning(
                code=WarningCode.booster_unavailable, detail=f"{family} {self.reason or _REASON_DEFAULT}"
            )
            for family in self.unavailable_families
        )


def _disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "").strip() == "1"


def available_boosters() -> BoosterStatus:
    """The booster families this process may fit. Never raises (see the module text)."""
    if _disabled():
        return BoosterStatus(False, (), REASON_DISABLED)
    try:
        # the repository rule: import `mlops_factory.tabular` before anything that could pull in torch
        tabular = importlib.import_module("mlops_factory.tabular")

        tabular.ensure_safe_process()
        versions = dict(tabular.booster_versions())
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - every failure means "unavailable"; a library
        # that calls `sys.exit` while loading is one too. KeyboardInterrupt is never swallowed.
        return BoosterStatus(False, (), _reason_of(exc))
    if not all(name in versions for name in BOOSTER_FAMILIES):
        return BoosterStatus(False, (), _REASON_DEFAULT)
    return BoosterStatus(True, BOOSTER_FAMILIES, None, versions)


def _reason_of(exc: BaseException) -> str:
    """A reason code for an exception: the tabular package's own code when it is a KNOWN one, else
    `import_failed`.

    The exception text is never kept (a library message can carry paths or content), and neither is an
    unknown `reason` attribute (it is free text for all this module knows).
    """
    reason = getattr(exc, "reason", None)
    if isinstance(reason, str) and reason in KNOWN_REASONS:
        return reason
    return _REASON_DEFAULT
