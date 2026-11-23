"""The torch-before-booster guard and the explicit "group missing" failure (M7, M01).

Facts (docs/dev/report/m7-spike.md S2-33, S2-35, S2-47..52): a process that imported `torch` BEFORE it
used xgboost or lightgbm (fit, load or predict) dies with SIGSEGV (exit 139); `KMP_DUPLICATE_LIB_OK`,
`torch.set_num_threads` and the skops helper do not avoid it. Importing xgboost and lightgbm first
survived a booster fit and a small matmul when torch was imported afterwards, but see the later
measurement below: that order is not safe either.

So importing `mlops_factory.tabular` imports both boosters first, before anything in this package can
pull in torch, and `ensure_safe_process()` turns the dangerous order into an explicit refusal.
`sys.modules` is insertion-ordered, so the order of first import is read from it, not guessed.

2026-11-21 measurement (docs/dev/report/m7-spike.md, order check): the collision is not only "torch first".
After xgboost and lightgbm were imported, running torch with 2 or more threads (a Conv2d forward and
backward) also SEGFAULTS (1 thread works). Both sides ship their own OpenMP runtime and two of them cannot
share a process. So a process that uses a booster must never use torch, in either order. The first order is
refused by `ensure_safe_process` (`torch_before_booster`). The second is refused here: once a booster
library is imported, a `torch` import raises `TorchAfterBooster` (reason `torch_after_booster`, an
ImportError, so `try: import torch / except ImportError` code degrades) instead of crashing later. The
blocker is a meta-path finder installed only when a booster library really entered `sys.modules`; a process
that never imports a booster (the pytest process, v1 serving, the CLI help) is not affected.

If a booster library cannot be imported the failure is `TabularUnavailable` with a reason code and the
remedy a human runs. Nothing is installed here and no other model is ever substituted.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from types import ModuleType
from typing import Any, Final

REASON_GROUP_MISSING: Final = "group_missing"
REASON_LIBOMP_MISSING: Final = "libomp_missing"
REASON_IMPORT_FAILED: Final = "import_failed"
REASON_TORCH_BEFORE_BOOSTER: Final = "torch_before_booster"
REASON_TORCH_AFTER_BOOSTER: Final = "torch_after_booster"

REMEDY_GROUP: Final = "uv sync --group tabular"
REMEDY_LIBOMP: Final = "brew install libomp"
REMEDY_AFTER: Final = (
    "run torch (vision, nlp, training with torch) and the tabular boosters (xgboost, lightgbm) in separate "
    "processes: their OpenMP runtimes collide and crash a shared process"
)
REMEDY_ORDER: Final = (
    "run tabular models in a process that never imported torch before them (a separate "
    "subprocess), or import mlops_factory.tabular before torch"
)

EXIT_UNAVAILABLE: Final = 70
EXIT_UNSAFE_PROCESS: Final = 71

BOOSTER_MODULES: Final = ("xgboost", "lightgbm")


class TabularUnavailable(RuntimeError):
    """xgboost or lightgbm cannot be imported. Carries a reason code and the human remedy."""

    def __init__(self, reason: str, remedy: str, detail: str) -> None:
        self.reason = reason
        self.remedy = remedy
        self.detail = detail
        super().__init__(f"tabular models unavailable [{reason}]: {detail}. Remedy: {remedy}")

    def __reduce__(self) -> tuple[Any, ...]:  # copy / pickle (e.g. across a process boundary) keep the fields
        return (type(self), (self.reason, self.remedy, self.detail))


class TabularProcessError(RuntimeError):
    """The process state makes a booster call unsafe (it would crash). Carries a reason code."""

    def __init__(self, reason: str, remedy: str, detail: str) -> None:
        self.reason = reason
        self.remedy = remedy
        self.detail = detail
        super().__init__(f"unsafe process [{reason}]: {detail}. Remedy: {remedy}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.reason, self.remedy, self.detail))


class TorchAfterBooster(TabularProcessError, ModuleNotFoundError):
    """`import torch` refused because xgboost or lightgbm is already imported in this process (it would
    crash it). A ModuleNotFoundError (so also an ImportError, `name == "torch"`): optional-torch code, whether
    it catches `ImportError` or `ModuleNotFoundError`, falls back as if torch were not installed."""

    def __init__(self) -> None:
        TabularProcessError.__init__(
            self,
            REASON_TORCH_AFTER_BOOSTER,
            REMEDY_AFTER,
            "xgboost/lightgbm are imported in this process; torch with 2 or more threads crashes it "
            "(SIGSEGV, OpenMP runtimes collide)",
        )
        self.name = "torch"

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), ())


class _TorchBlockLoader(importlib.abc.Loader):
    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: Any) -> None:
        raise TorchAfterBooster()


class _TorchBlocker:
    """Meta-path finder: `find_spec("torch")` returns a spec (torch IS installed, so availability probes
    such as `importlib.util.find_spec("torch")` keep answering "installed" and do not raise: a probe that
    then imports gets the refusal); executing the import raises `TorchAfterBooster`."""

    @staticmethod
    def find_spec(fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "torch" and any(name in sys.modules for name in BOOSTER_MODULES):
            return importlib.machinery.ModuleSpec("torch", _TorchBlockLoader())
        return None


def _install_torch_blocker() -> None:
    if "torch" in sys.modules or any(isinstance(f, _TorchBlocker) for f in sys.meta_path):
        return
    if any(name in sys.modules for name in BOOSTER_MODULES):
        sys.meta_path.insert(0, _TorchBlocker())


def _first_loaded_index(name: str) -> int | None:
    for index, module in enumerate(sys.modules):
        if module == name:
            return index
    return None


def _boosters_before_torch() -> bool:
    """True when torch is absent, or both booster libraries entered `sys.modules` before it."""
    torch_index = _first_loaded_index("torch")
    if torch_index is None:
        return True
    for name in BOOSTER_MODULES:
        index = _first_loaded_index(name)
        if index is None or index > torch_index:
            return False
    return True


# Recorded before the imports below: was the dangerous order already in place when this package loaded?
TORCH_LOADED_BEFORE_BOOSTERS: Final[bool] = not _boosters_before_torch()

_MODULES: dict[str, ModuleType] = {}
_IMPORT_FAILURE: TabularUnavailable | None = None


def _classify(name: str, exc: BaseException) -> TabularUnavailable:
    text = str(exc)
    missing_module = isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == name
    if missing_module:
        return TabularUnavailable(
            REASON_GROUP_MISSING,
            REMEDY_GROUP,
            f"the {name} package is not installed (dependency group `tabular`)",
        )
    if "libomp" in text or "OpenMP" in text or "Library not loaded" in text:
        return TabularUnavailable(
            REASON_LIBOMP_MISSING,
            REMEDY_LIBOMP,
            f"{name} was installed but its OpenMP runtime could not be loaded",
        )
    return TabularUnavailable(
        REASON_IMPORT_FAILED,
        f"{REMEDY_GROUP}; make doctor",
        f"importing {name} failed with {type(exc).__name__}",
    )


def _import_boosters() -> None:
    global _IMPORT_FAILURE
    for name in BOOSTER_MODULES:
        try:
            _MODULES[name] = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - classified into a reason code, never swallowed
            _IMPORT_FAILURE = _classify(name, exc)
            return


_import_boosters()
_install_torch_blocker()


def require_boosters() -> None:
    """Raise `TabularUnavailable` (with a reason code) unless xgboost and lightgbm imported."""
    if _IMPORT_FAILURE is not None:
        raise _IMPORT_FAILURE


def ensure_safe_process() -> None:
    """Refuse, explicitly, any booster use that would segfault the process.

    Raises `TabularUnavailable` when a library is missing, `TabularProcessError` with reason
    `torch_before_booster` when torch was imported ahead of the boosters.
    """
    require_boosters()
    if not _boosters_before_torch():
        raise TabularProcessError(
            REASON_TORCH_BEFORE_BOOSTER,
            REMEDY_ORDER,
            "torch is already imported and xgboost/lightgbm were not imported before it; "
            "using a booster now crashes the process (SIGSEGV, spike S2-35)",
        )


def xgboost_module() -> Any:
    ensure_safe_process()
    return _MODULES["xgboost"]


def lightgbm_module() -> Any:
    ensure_safe_process()
    return _MODULES["lightgbm"]


def booster_versions() -> dict[str, str]:
    """Versions of the imported libraries (empty when unavailable)."""
    return {name: str(getattr(mod, "__version__", "unknown")) for name, mod in _MODULES.items()}
