"""G06-S2: tests that call a real coding agent (`real_codex`, `real_opencode`) are never selected by
`make test`, `factory check`, a task's verification or the dev loop checks (ADR-0080, design 20 §5).

The canaries at the end of this file carry the markers and fail if they ever run. The checks collect this file
(`--collect-only` never runs a test) under the marker expression each entry point passes, so no check here can
call an agent.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_factory.contracts.tasks import (
    EXPLICIT_ONLY_MARKERS,
    OFFLINE_MARKER_EXPR,
    REAL_AGENT_MARKERS,
    VerifyCommand,
)

ROOT = Path(__file__).resolve().parents[2]
THIS = "tests/unit/test_g06_agent_markers.py"
NEW = ("real_codex", "real_opencode")
OLD_OFFLINE = "not network and not real_claude and not isolated"

PROBE = """
import json, sys
import pytest


class Probe:
    rows = []

    def pytest_collection_finish(self, session):
        Probe.rows = [i.nodeid.split("::")[-1] for i in session.items]


rc = pytest.main(["--collect-only", "-q", "-p", "no:xdist", *sys.argv[1:]], plugins=[Probe()])
print(json.dumps({"rc": int(rc), "rows": Probe.rows}))
"""


def _collected(markexpr: str | None) -> list[str]:
    """Names of the tests of this file that pytest selects under `-m markexpr` (None: no `-m`)."""
    args = [THIS] if markexpr is None else ["-m", markexpr, THIS]
    out = subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    last = out.stdout.strip().splitlines()[-1]
    data = json.loads(last)
    assert data["rc"] in (0, 5), out.stdout[-2000:] + out.stderr[-2000:]  # 5: nothing selected
    return list(data["rows"])


def _canaries(rows: list[str]) -> list[str]:
    return [r for r in rows if r.startswith("test_canary_")]


# ------------------------------------------------------------------ the markers and their one definition


def test_markers_are_registered_and_explicit_only() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    registered = {m.split(":", 1)[0].strip() for m in cfg["tool"]["pytest"]["ini_options"]["markers"]}
    assert "--strict-markers" in cfg["tool"]["pytest"]["ini_options"]["addopts"]
    for marker in NEW:
        assert marker in registered
        assert marker in REAL_AGENT_MARKERS
        assert marker in EXPLICIT_ONLY_MARKERS
        assert f"not {marker}" in OFFLINE_MARKER_EXPR.split(" and ")
    # the offline expression still excludes what it excluded before
    assert set(OLD_OFFLINE.split(" and ")) <= set(OFFLINE_MARKER_EXPR.split(" and "))


def test_conftest_gate_names_every_new_agent_marker() -> None:
    import importlib.util

    path = ROOT / "tests" / "conftest.py"
    spec = importlib.util.spec_from_file_location("factory_tests_conftest_g06", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.NAMED_ONLY) == set(REAL_AGENT_MARKERS) - {"real_claude"}
    sel = mod.agent_marker_selects
    codex = {"real_codex", "fast"}
    assert sel("real_codex", codex)
    assert sel("real_codex or real_opencode", codex)
    assert sel("real_codex and fast", codex)
    assert not sel("", codex)
    assert not sel("not real_codex", codex)
    assert not sel(OFFLINE_MARKER_EXPR, codex)
    assert not sel(OLD_OFFLINE, codex)
    assert not sel("isolated", {"real_codex", "isolated"})
    # selected for another reason than the agent marker (G06 review)
    assert not sel("fast or not (real_codex)", codex)
    assert not sel("not (real_claude or real_codex) or fast", codex)
    assert not sel("fast or real_codex", codex)
    assert not sel("not(real_codex)", codex)
    assert not sel("real_codex_x", codex)
    assert not sel("(((", codex)  # an expression pytest rejects selects nothing
    # a test without an agent marker is left to pytest
    assert sel("", {"fast"}) and sel(OFFLINE_MARKER_EXPR, {"fast"})


# ------------------------------------------------------------------ every entry point's expression


def _makefile_test_expr() -> str:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    block = text.split("\ntest:", 1)[1].split("\n\n", 1)[0]
    found = re.findall(r'-m "([^"]+)" tests', block)
    assert len(found) == 1, block
    return found[0]


def test_every_entry_point_uses_the_one_offline_expression(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.harness import failures
    from mlops_factory.harness.tasks import _argv
    from mlops_factory.loops import checks

    # make test
    assert _makefile_test_expr() == OFFLINE_MARKER_EXPR
    # a task's verification (pytest kind, no explicit markers)
    argv = _argv(VerifyCommand(name="t", kind="pytest", args=["tests/unit/x.py"]), None)
    assert argv[argv.index("-m", 3) + 1] == OFFLINE_MARKER_EXPR
    # the dev loop checks
    assert checks.OFFLINE_MARKERS == OFFLINE_MARKER_EXPR
    # the failure-regression runner (static: the expression is in its argv builder)
    assert "OFFLINE_MARKER_EXPR" in Path(failures.__file__).read_text(encoding="utf-8")
    # `factory check`: the pytest step it issues (the steps are recorded, not run)
    import typer

    from mlops_factory.cli import main as cli

    issued: list[list[str]] = []

    def fake(name: str, argv: list[str], _root: Path) -> tuple[str, int, float, str]:
        issued.append(list(argv))
        return (name, 0, 0.0, "")

    monkeypatch.setattr(cli, "_run_check", fake, raising=True)
    with pytest.raises(typer.Exit):
        cli.check(workers="2", fast=True, static=False)
    pytest_steps = [a for a in issued if "pytest" in a]
    assert pytest_steps, issued
    for a in pytest_steps:
        assert a[a.index("-m", 3) + 1] == OFFLINE_MARKER_EXPR


def test_a_task_cannot_select_a_real_agent_marker() -> None:
    for marker in (*NEW, "real_claude", "network"):
        with pytest.raises(ValidationError):
            VerifyCommand(name="t", kind="pytest", args=["tests"], explicit_markers=[marker])  # type: ignore[list-item]
    # `-m` itself is a forbidden argument of a verify command, also attached or in a cluster (G06 review)
    for args in (["-m", "real_codex"], ["-mreal_codex"], ["-qmreal_codex"], ["-m=real_codex"], ["-kcanary"]):
        with pytest.raises(ValidationError):
            VerifyCommand(name="t", kind="pytest", args=[*args, "tests"])
    for ok in (["-n", "4"], ["-n4"], ["-q"], ["-vv"], ["-rA"], ["-Wignore"]):
        VerifyCommand(name="t", kind="pytest", args=[*ok, "tests"])


# ------------------------------------------------------------------ real collection


@pytest.mark.parametrize(
    "expr",
    [
        None,  # plain `pytest tests`
        OFFLINE_MARKER_EXPR,  # make test, factory check, verify, dev loop
        OLD_OFFLINE,  # an expression written before the markers existed
        "isolated",  # a task's explicit_markers
        "not network",
        "fast",
        "real_claude",
        "not real_codex",
        "fast or not (real_codex)",
        "not (real_claude or real_codex or real_opencode) or fast",
        "fast or real_codex",
    ],
)
def test_real_agent_canaries_are_never_collected(expr: str | None) -> None:
    rows = _collected(expr)
    assert _canaries(rows) == []
    if expr in (None, OFFLINE_MARKER_EXPR, OLD_OFFLINE, "not network", "fast"):
        assert "test_markers_are_registered_and_explicit_only" in rows  # the file itself was collected


def test_naming_a_marker_selects_only_its_canary() -> None:
    assert _canaries(_collected("real_codex")) == ["test_canary_real_codex_never_runs"]
    assert _canaries(_collected("real_opencode")) == ["test_canary_real_opencode_never_runs"]
    assert sorted(_canaries(_collected("real_codex or real_opencode"))) == [
        "test_canary_real_codex_never_runs",
        "test_canary_real_opencode_never_runs",
    ]


# ------------------------------------------------------------------ canaries (never run)


@pytest.mark.real_codex
def test_canary_real_codex_never_runs() -> None:
    pytest.fail("a real_codex test ran without `-m real_codex` (G06)")


@pytest.mark.real_opencode
def test_canary_real_opencode_never_runs() -> None:
    pytest.fail("a real_opencode test ran without `-m real_opencode` (G06)")
