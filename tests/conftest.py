"""Shared pytest setup: offline guard and quiet third-party hints."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# mlflow 3.18 decides telemetry at import time; tests must never create a telemetry client
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

# H07 (ADR-0058): under pytest-xdist every worker would otherwise let numpy/scikit-learn/torch use all
# cores, so 8 workers oversubscribed an 18-core Mac many times over. Each worker gets an equal share
# of the cores (set before any numeric library is imported; a value the user set is kept). Pipeline
# subprocesses inherit it; their profile limits (profiles.py) still apply on top.
_XDIST_WORKERS = os.environ.get("PYTEST_XDIST_WORKER_COUNT")
if _XDIST_WORKERS and _XDIST_WORKERS.isdigit() and int(_XDIST_WORKERS) > 0:
    _SHARE = str(max(1, (os.cpu_count() or 1) // int(_XDIST_WORKERS)))
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_var, _SHARE)

from mlops_factory.testing import netguard  # noqa: E402  (after the environment defaults above)

netguard.install()


# M7 (ADR-0070, docs/dev/report/m7-spike.md S2-35 and the 2026-11-21 order check): xgboost/lightgbm and
# multi-threaded torch cannot share a process, in EITHER order (their OpenMP runtimes collide: a process that
# imported the boosters and then runs torch with 2+ threads segfaults; the reverse crashes the booster fit).
# A pytest worker runs many files in turn, so a booster import in the pytest process silently poisons the
# torch tests that follow (xdist gives each worker OMP_NUM_THREADS > 1). Tests must therefore run anything
# that imports or fits a booster in a FRESH SUBPROCESS (`python -I`, like test_m01_boosters.py).
# This tripwire makes a violation explicit and deterministic instead of a random crash in another file.
import importlib.abc  # noqa: E402
import sys  # noqa: E402

_BOOSTER_LIBS = frozenset({"xgboost", "lightgbm"})


class _BoosterTripwire(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):  # type: ignore[no-untyped-def]
        allowed = os.environ.get("FACTORY_TEST_ALLOW_BOOSTER_IMPORT")
        if fullname.split(".", 1)[0] in _BOOSTER_LIBS and not allowed:
            raise ImportError(
                f"{fullname}: xgboost/lightgbm may not be imported in the pytest process (they cannot "
                "share a process with multi-threaded torch; see tests/conftest.py). Run the code in a fresh "
                "`python -I` subprocess."
            )
        return None


if not any(isinstance(f, _BoosterTripwire) for f in sys.meta_path):
    sys.meta_path.insert(0, _BoosterTripwire())


_TIERS = {
    "unit": "fast",
    "property": "fast",
    "integration": "process",
    "scenarios": "scenario",
    "security": "security",
}


# Tests that cost money or need the real network run only when a `-m` expression selects them (e.g.
# `pytest -m real_claude tests/integration/test_real_claude.py`). Without `-m`, a plain `pytest tests`
# used to call the real Claude CLI (M4, 2026-11-17: twice, about 0.75 USD estimated, unapproved).
EXPLICIT_ONLY = ("real_claude", "network", "isolated")  # isolated: Docker containers (Q02, ADR-0059)
# Other coding agents (G06, ADR-0080): a call costs money and sends source to a provider. A test marked with
# one is deselected unless that marker is what makes the `-m` expression select it (`-m real_codex`): an
# offline expression written before the marker existed (`not network and not real_claude and not isolated`),
# one that selects `isolated`, and one that selects it for another reason (`fast or not (real_codex)`) never
# run it. Decided with pytest's own expression evaluator, not a text match (G06 review: `not (real_codex)`).
# Equal to `contracts.tasks.REAL_AGENT_MARKERS` minus `real_claude` (tests/unit/test_g06_agent_markers.py).
NAMED_ONLY = ("real_codex", "real_opencode")


def agent_marker_selects(markexpr: str, marks: set[str]) -> bool:
    """Whether a test carrying `marks` may be collected: it has no NAMED_ONLY marker, or the expression is
    true for its marks and false once its NAMED_ONLY markers are removed."""
    agent = marks & set(NAMED_ONLY)
    if not agent:
        return True
    if not markexpr.strip():
        return False
    from _pytest.mark.expression import Expression

    try:
        expr = Expression.compile(markexpr)
    except Exception:  # noqa: BLE001 - pytest reports the bad expression itself; never select on it
        return False
    rest = marks - agent
    return bool(expr.evaluate(lambda name, **_kw: name in marks)) and not expr.evaluate(
        lambda name, **_kw: name in rest
    )


def explicit_only_reason(markexpr: str, markers: set[str]) -> str | None:
    """Why a test is skipped: it carries an explicit-only marker and no `-m` expression was given."""
    if markexpr.strip():
        return None  # an expression decides (it selects or deselects them itself)
    hit = sorted(m for m in EXPLICIT_ONLY if m in markers)
    if not hit:
        return None
    why = "they cost money, need the network or start containers"
    return f"{'/'.join(hit)} tests run only when selected explicitly with -m ({why})"


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Tier markers follow the directory, so `-m fast` etc. select a test layer (H03); tests marked
    `real_claude` or `network` are skipped unless a `-m` expression is given."""
    import pytest

    markexpr = str(config.getoption("markexpr", default="") or "")
    kept, dropped = [], []
    for item in items:
        parts = item.nodeid.split("/")
        if len(parts) > 1 and parts[0] == "tests" and parts[1] in _TIERS:
            item.add_marker(getattr(pytest.mark, _TIERS[parts[1]]))
        marks = {m.name for m in item.iter_markers()}
        if not agent_marker_selects(markexpr, marks):
            dropped.append(item)  # G06: a real coding agent runs only when selected by name (cost, source)
            continue
        kept.append(item)
        reason = explicit_only_reason(markexpr, marks)
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


# I02 (ADR-0078, cause 1): pytest 9.2 + pytest-xdist 3.8 ignore `xdist_group` (xdist writes the group into
# `item._nodeid`, which pytest 9.2 no longer reads), and `-n N` alone is `--dist load`. tests/support/
# xdist_groups.py restores grouping without changing node ids and recovers from a crashed worker; `-n N` with
# no `--dist` becomes `loadgroup` here, not in addopts (`--dist` is unknown under `-p no:xdist`).
import pytest  # noqa: E402


def _xdist_groups():  # type: ignore[no-untyped-def]
    import importlib.util
    from pathlib import Path

    name = "factory_tests_support_xdist_groups"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).with_name("support") / "xdist_groups.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


@pytest.hookimpl(tryfirst=True)  # xdist's own is tryfirst too; a conftest's runs before it
def pytest_cmdline_main(config):  # type: ignore[no-untyped-def]
    _xdist_groups().default_to_loadgroup(config)


def pytest_configure(config):  # type: ignore[no-untyped-def]
    _xdist_groups().register(config)
