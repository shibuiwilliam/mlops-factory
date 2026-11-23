"""Q01-S1/S2: crash points of the code -> recovery tests, failure scenarios -> runnable tests, and the
recovery evidence of a run (`harness.crash_matrix`, docs/dev/adr/0061-crash-matrix.md).

The repository checks (S1) read the real source and test tree. Two independent oracles back the static
scanner there: a plain text search for `crash_point(` calls (every one must be a site of the matrix) and
the failure table of docs/dev/plan/failure-scenarios.md (the catalog must list exactly its scenario ids);
pytest itself (`--collect-only`) says which tests exist. The scanner's rules are pinned on synthetic
projects in a temporary directory (a name only in a docstring or comment, a test that only checks the exit
code, a skipped variant, an in-process simulation, an unresolvable point). The evidence test (S2) runs a
synthetic catalog (passed, skipped, xfailed, failed, missing, pending, partial) and a small real subset
(X01, X04, X12) into temporary evidence roots; the full catalog run is a tool (`factory scenarios matrix
--run`), not part of this check.
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.harness.crash_matrix import (
    catalog_matrix,
    collect_node_ids,
    crash_matrix,
    load_catalog,
    run_scenarios,
    scan_crash_points,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def collected() -> set[str]:
    """Node ids pytest collects for every catalog entry file and every test file that injects a crash."""
    files = {str(t).partition("::")[0] for s in load_catalog(REPO).values() for t in (s.get("tests") or [])}
    files |= {
        p.relative_to(REPO).as_posix()
        for p in (REPO / "tests").rglob("test_*.py")
        if "FACTORY_CRASH_AT" in p.read_text(encoding="utf-8") or "crash" in p.name
    }
    return collect_node_ids(REPO, sorted(files))


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [
            s for v in value.values() for s in _strings(v)
        ]  # values: the key `exactly_once` is the denial
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


# ----------------------------------------------------------------------------- S1 (repository)


def test_every_crash_point_has_a_recovery_test(collected: set[str]) -> None:
    m = crash_matrix(REPO, collected=collected)
    sites = {(s.file, s.line) for pc in m.points for s in pc.point.sites}

    # oracle 1: every `crash_point(` call written in the code is a site of the matrix
    calls = set()
    for path in (REPO / "src" / "mlops_factory").rglob("*.py"):
        rel = path.relative_to(REPO).as_posix()
        if rel.endswith("control/crash.py"):
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.match(r"\s*crash_point\(", line) or re.search(r"environ\.get\(\"FACTORY_CRASH_AT", line):
                calls.add((rel, i))
    assert calls, "the text search found no crash point at all"
    assert calls <= sites, sorted(calls - sites)

    # the points of the M4 subsystems are there (release, slots, ops loop, experiment loop) besides W04/S0x
    files = {f for f, _ in sites}
    for part in (
        "control/dispatch.py",
        "control/executor.py",
        "serving/records.py",
        "batch/run.py",
        "evaluation/acceptance.py",
        "release/controller.py",
        "release/slots.py",
        "loops/operations/loop.py",
        "loops/experiment/controller.py",
    ):
        assert any(f.endswith(part) for f in files), part

    # no point the scanner could not read, no test that kills at a point no code defines
    assert m.unresolved == []
    assert m.unknown == [], sorted({f"{i.nodeid} -> {i.key}" for i in m.unknown})

    # every point has at least one collected, non-skipped test that kills a process there and checks the
    # restart; in-process simulations are listed but never count
    assert m.gaps == [], m.gaps
    for pc in m.points:
        assert pc.recovery_tests, pc.point.key
        for t in pc.recovery_tests:
            assert any(n == t or n.startswith(t + "[") for n in collected), t
            assert t not in pc.simulated_tests or t in pc.recovery_tests
    # the points this task closed are killed in a process by its cross-component scenarios
    q01 = "tests/scenarios/test_q01_cross_component.py::"
    for key in (
        "release_before_switch",
        "release_after_record",
        "rollback_after_record",
        "ops_effect_started",
        "ops_after_effect",
    ):
        cov = m.coverage(key)
        assert cov is not None and any(t.startswith(q01) for t in cov.recovery_tests), key


def test_every_failure_scenario_maps_to_runnable_tests(collected: set[str]) -> None:
    table = (REPO / "docs" / "dev" / "plan" / "failure-scenarios.md").read_text(encoding="utf-8")
    ids = re.findall(r"^\| (X\d\d) \|", table, flags=re.M)
    assert len(ids) == 30 and ids == sorted(ids)  # X01-X22, and X23-X30 (M7, Q05)
    scenarios = catalog_matrix(REPO, collected=collected)
    assert [s.id for s in scenarios] == ids  # the catalog lists exactly the table's scenarios

    pending = {}
    for s in scenarios:
        if not s.entries:  # pending: reported with its owner, never as runnable or passed
            assert s.status == "pending", (s.id, s.status, s.problems)
            assert s.owner_task and s.owner_status != "done", (s.id, s.owner_task, s.owner_status)
            pending[s.id] = s.owner_task
            continue
        assert s.status in ("mapped", "partial") and s.problems == [], (s.id, s.problems)
        for e in s.entries:
            assert e.exists and e.skip is None, (s.id, e.entry, e.skip)
            assert e.collected is not None and e.collected >= 1, (s.id, e.entry)
            # the collected ids really are under the entry (oracle: pytest's own node ids)
            assert any(n == e.entry or n.startswith((e.entry + "::", e.entry + "[")) for n in collected)
    # X16 and X20 belong to Q02; while they are pending they name it
    for sid in ("X16", "X20"):
        if sid in pending:
            assert pending[sid] == "Q02"
    assert set(pending) <= {"X16", "X20"}, pending


# ----------------------------------------------------------------------------- S1 (scanner rules)

CRASH_MODULE = '''
"""The mechanism (as in the real tree)."""
import os


def crash_point(name):
    if os.environ.get("FACTORY_CRASH_AT") == name:
        os._exit(137)
'''

DEMO_MODULE = '''
"""Crash points: `doc_only_point` is only named in this docstring."""
import os

from mlops_factory.control.crash import crash_point

CRASH_B = "beta"


def work():
    # crash_point("comment_only")
    crash_point("alpha")
    crash_point(CRASH_B)
    crash_point("gamma")
    crash_point("delta")
    crash_point("epsilon")
    crash_point("zeta")


def write(data, *, crash_mid=None):
    if crash_mid:
        crash_point(crash_mid)


def caller():
    write(b"", crash_mid="eta")


def broken(name):
    crash_point(name)


def child():
    crash = os.environ.get("FACTORY_CRASH_AT_CHILD")
    if crash == "theta":
        os._exit(9)
'''

DEMO_TESTS = '''
import os
import subprocess
import sys

import pytest

from mlops_factory.demo import CRASH_B


def _run(crash=None, child=None):
    env = dict(os.environ)
    if crash:
        env["FACTORY_CRASH_AT"] = crash
    if child:
        env["FACTORY_CRASH_AT_CHILD"] = child
    return subprocess.run([sys.executable, "-c", "pass"], env=env)


def _state():
    return 1


def test_alpha_recovers():
    first = _run(crash="alpha")
    assert first.returncode == 137
    _run()
    assert _state() == 1


@pytest.mark.parametrize("point", [CRASH_B, pytest.param("gamma", marks=pytest.mark.skip)])
def test_param(point):
    _run(crash=point)
    _run()
    assert _state() == 1


def test_delta_exit_code_only():
    r = _run(crash="delta")
    assert r.returncode == 137
    assert "x" not in r.stderr.decode()


@pytest.mark.skip(reason="not now")
def test_epsilon_skipped():
    _run(crash="epsilon")
    _run()
    assert _state() == 1


def test_epsilon_runtime_skip():
    if os.environ.get("NO_SUCH_VARIABLE"):
        pytest.skip("maybe")
    _run(crash="epsilon")
    _run()
    assert _state() == 1


def test_zeta_named_only_in_docs_and_messages():
    """Kills at zeta."""
    _run()
    _run()
    assert _state() == 1, "zeta"  # zeta


def test_zeta_simulated(monkeypatch):
    import mlops_factory.demo as demo

    monkeypatch.setattr(demo, "crash_point", lambda name: None)
    demo.work()
    assert "zeta" != demo.CRASH_B


def test_eta_set_in_the_test():
    env = {**os.environ, "FACTORY_CRASH_AT": "eta"}
    subprocess.run([sys.executable, "-c", "pass"], env=env)
    _run()
    assert _state() == 1


def test_theta_child():
    _run(child="theta")
    _run()
    assert _state() == 1


def test_unknown_point():
    _run(crash="no_such_point")
    _run()
    assert _state() == 1
'''


def test_scanner_counts_only_process_kills_followed_by_a_restart_check(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "src/mlops_factory/__init__.py": "",
            "src/mlops_factory/control/__init__.py": "",
            "src/mlops_factory/control/crash.py": CRASH_MODULE,
            "src/mlops_factory/demo.py": DEMO_MODULE,
            "tests/test_demo.py": DEMO_TESTS,
        },
    )
    points, unresolved = scan_crash_points(tmp_path)
    keys = {p.key for p in points}
    assert keys == {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "FACTORY_CRASH_AT_CHILD=theta",
    }  # not `doc_only_point` (docstring), not `comment_only` (comment), not the mechanism itself
    assert [(u.file, u.detail) for u in unresolved] == [
        ("src/mlops_factory/demo.py", "crash_point argument not resolvable")
    ]

    m = crash_matrix(tmp_path)
    t = "tests/test_demo.py::"
    covered = {pc.point.key: pc.recovery_tests for pc in m.points}
    assert covered == {
        "alpha": [t + "test_alpha_recovers"],
        "beta": [t + "test_param"],  # resolved through the imported constant in parametrize
        "gamma": [],  # its only variant is skipped
        "delta": [],  # the exit code alone is not a recovery check
        "epsilon": [],  # skipped statically / may skip at run time
        "zeta": [],  # named only in a docstring, a message and a comment; simulated in-process
        "eta": [t + "test_eta_set_in_the_test"],
        "FACTORY_CRASH_AT_CHILD=theta": [t + "test_theta_child"],
    }
    weak = {pc.point.key: dict(pc.weak_tests) for pc in m.points}
    assert weak["delta"] == {t + "test_delta_exit_code_only": "no restart and assertion after the crash"}
    assert set(weak["epsilon"]) == {t + "test_epsilon_skipped", t + "test_epsilon_runtime_skip"}
    assert weak["epsilon"][t + "test_epsilon_skipped"] == "marked skip"
    assert weak["epsilon"][t + "test_epsilon_runtime_skip"].startswith("may skip at run time")
    sim = {pc.point.key: pc.simulated_tests for pc in m.points}
    assert sim["zeta"] == [t + "test_zeta_simulated"] and sim["alpha"] == []
    line = DEMO_MODULE.lstrip("\n").splitlines().index("    crash_point(name)") + 1
    unresolved_gap = f"unresolved src/mlops_factory/demo.py:{line} (crash_point argument not resolvable)"
    assert sorted(m.gaps) == sorted(["gamma", "delta", "epsilon", "zeta", unresolved_gap])
    assert [(i.nodeid, i.key) for i in m.unknown] == [(t + "test_unknown_point", "no_such_point")]

    # with pytest's collection as the oracle, a test that is not collected does not count either
    m2 = crash_matrix(tmp_path, collected={t + "test_param[beta]"})
    assert {pc.point.key: pc.recovery_tests for pc in m2.points}["beta"] == [t + "test_param"]
    assert {pc.point.key: pc.recovery_tests for pc in m2.points}["alpha"] == []


def test_catalog_check_refuses_skipped_missing_and_overdue_entries(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "tests/test_c.py": """
                import pytest


                def test_ok():
                    assert True


                @pytest.mark.skip(reason="later")
                def test_skipped():
                    assert True


                @pytest.mark.isolated
                def test_containers():
                    assert True
                """,
            "tasks/T1.yaml": "id: T1\nstatus: done\n",
            "tasks/T2.yaml": "id: T2\nstatus: todo\n",
        },
    )
    catalog = {
        "schema_version": "factory.scenarios/v1",
        "scenarios": {
            "A1": {
                "title": "ok",
                "owner_task": "T1",
                "tier": "scenario",
                "tests": ["tests/test_c.py::test_ok"],
            },
            "A2": {
                "title": "s",
                "owner_task": "T1",
                "tier": "scenario",
                "tests": ["tests/test_c.py::test_skipped"],
            },
            "A3": {
                "title": "m",
                "owner_task": "T1",
                "tier": "scenario",
                "tests": ["tests/test_c.py::test_nope"],
            },
            "A4": {"title": "p", "owner_task": "T2", "tier": "scenario", "tests": []},
            "A5": {"title": "o", "owner_task": "T1", "tier": "scenario", "tests": []},
            "A6": {
                "title": "x",
                "owner_task": "T1",
                "tier": "scenario",
                "tests": ["tests/test_c.py::test_containers"],
            },
            "A7": {
                "title": "r",
                "owner_task": "T1",
                "tier": "s",
                "tests": ["tests/test_c.py"],
                "remaining": ["T2"],
            },
            "A8": {
                "title": "u",
                "owner_task": "T1",
                "tier": "scenario",
                "tests": ["tests/test_c.py::test_ok"],
            },
        },
    }
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    collected = {
        "tests/test_c.py::test_skipped",
        "tests/test_c.py::test_containers",
    }  # test_ok "not collected"
    got = {s.id: s for s in catalog_matrix(tmp_path, catalog=tmp_path / "catalog.yaml", collected=collected)}
    assert {k: s.status for k, s in got.items()} == {
        "A1": "broken",  # exists, but pytest did not collect it
        "A2": "broken",  # skipped
        "A3": "broken",  # no such test
        "A4": "pending",
        "A5": "pending_overdue",  # its owner is done but the scenario has no tests
        "A6": "mapped",  # explicit-only (isolated): runnable with -m, reported as such
        "A7": "partial",
        "A8": "broken",
    }
    assert got["A6"].entries[0].explicit_only == ("isolated",)
    assert "not collected" in got["A1"].problems[0] and "marked skip" in got["A2"].problems[0]
    full = {s.id: s.status for s in catalog_matrix(tmp_path, catalog=tmp_path / "catalog.yaml")}
    assert full["A1"] == "mapped" and full["A2"] == "broken"  # without collection, only static checks


# ----------------------------------------------------------------------------- S2 (evidence)

EVIDENCE_TESTS = """
import pytest


def test_ok(record_property):
    record_property("demo_recovery_s", 0.25)
    record_property("demo_requests", 3)
    assert 1 + 1 == 2


@pytest.mark.parametrize("p", ["a", "b"])
def test_param(p):
    assert p in "ab"


@pytest.mark.skip(reason="demo skip")
def test_skipped():
    assert False


@pytest.mark.xfail(reason="demo xfail", strict=False)
def test_xfailed():
    assert False


@pytest.mark.xfail(reason="demo xpass", strict=False)
def test_xpassed():
    assert True


def test_failed():
    assert 1 == 2
"""


def _check_document(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert path.name.endswith(f"-{digest[:12]}.json"), path.name  # content-addressed
    doc = json.loads(data)
    assert json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() == data
    assert doc["delivery"]["guarantee"] == "at-least-once" and doc["delivery"]["exactly_once"] is False
    assert not [s for s in _strings(doc) if "exactly" in s.lower()]  # never claimed, in any wording
    return dict(doc)


def test_recovery_evidence_is_recorded_per_scenario(tmp_path: Path) -> None:
    # (a) a synthetic catalog: every outcome pytest can report
    proj = tmp_path / "proj"
    _write(proj, {"tests/test_e.py": EVIDENCE_TESTS})
    f = "tests/test_e.py::"
    catalog = {
        "scenarios": {
            "S1": {"title": "ok", "owner_task": "T1", "tests": [f + "test_ok", f + "test_param"]},
            "S2": {"title": "skip", "owner_task": "T1", "tests": [f + "test_skipped"]},
            "S3": {"title": "xfail", "owner_task": "T1", "tests": [f + "test_xfailed"]},
            "S4": {"title": "fail", "owner_task": "T1", "tests": [f + "test_ok", f + "test_failed"]},
            "S5": {"title": "pending", "owner_task": "T9", "tests": []},
            "S6": {"title": "missing", "owner_task": "T1", "tests": [f + "test_ok", f + "test_missing"]},
            "S7": {"title": "partial", "owner_task": "T1", "tests": [f + "test_ok"], "remaining": ["T8"]},
            "S8": {"title": "xpass", "owner_task": "T1", "tests": [f + "test_xpassed"]},
        }
    }
    (proj / "catalog.yaml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    run = run_scenarios(proj, workers=1, catalog=proj / "catalog.yaml", evidence_root=tmp_path / "ev")
    out_dir = tmp_path / "ev" / ".factory" / "evidence" / "Q01"
    assert run.summary_path.parent == out_dir
    assert {sid: p.parent for sid, p in run.scenario_paths.items()} == {
        s: out_dir for s in catalog["scenarios"]
    }
    docs = {sid: _check_document(p) for sid, p in run.scenario_paths.items()}
    assert {sid: d["status"] for sid, d in docs.items()} == {
        "S1": "passed",
        "S2": "incomplete",  # a skipped test is never a pass
        "S3": "incomplete",  # nor an xfailed one
        "S4": "failed",
        "S5": "pending",
        "S6": "missing",
        "S7": "partial",
        "S8": "incomplete",  # nor an unexpected pass of an xfail test
    }
    s1 = docs["S1"]
    assert [(t["nodeid"], t["outcome"]) for t in s1["tests"]] == [
        (f + "test_ok", "passed"),
        (f + "test_param[a]", "passed"),
        (f + "test_param[b]", "passed"),
    ]
    assert s1["recovery_s"] == {f + "test_ok::demo_recovery_s": 0.25}  # a recovery time, not a count
    assert s1["tests"][0]["properties"] == {"demo_recovery_s": 0.25, "demo_requests": 3}
    assert all(isinstance(t["duration_s"], float) and t["duration_s"] >= 0 for t in s1["tests"])
    assert s1["duration_s"] == pytest.approx(sum(t["duration_s"] for t in s1["tests"]), abs=1e-3)
    assert s1["reproduce"][0] == f"uv run --frozen pytest -q {f}test_ok {f}test_param"
    assert s1["reproduce"][1] == "uv run --frozen factory scenarios matrix --run --scenario S1"
    assert [t["outcome"] for t in docs["S2"]["tests"]] == ["skipped"] and "demo skip" in docs["S2"]["tests"][
        0
    ]["reason"]
    assert [t["outcome"] for t in docs["S3"]["tests"]] == ["xfailed"]
    assert [t["outcome"] for t in docs["S8"]["tests"]] == ["xpassed"]
    assert {t["nodeid"]: t["outcome"] for t in docs["S4"]["tests"]}[f + "test_failed"] == "failed"
    assert docs["S5"]["pending_owner"] == "T9" and docs["S5"]["tests"] == [] and docs["S5"]["reproduce"] == []
    assert docs["S6"]["missing"] == [f + "test_missing"]
    summary = _check_document(run.summary_path)
    assert summary["counts"] == {
        "failed": 1,
        "incomplete": 3,
        "missing": 1,
        "partial": 1,
        "passed": 1,
        "pending": 1,
    }
    assert summary["pending"] == {"S5": "T9"}
    for sid, ref in summary["scenarios"].items():  # the run names each scenario's document by digest
        data = run.scenario_paths[sid].read_bytes()
        assert (
            ref["evidence"] == "sha256:" + hashlib.sha256(data).hexdigest()
            and ref["status"] == docs[sid]["status"]
        )
    assert (out_dir / summary["log"]).is_file()

    # (b) a small real subset of the catalog, through pytest-xdist like the full run
    real = run_scenarios(REPO, ["X01", "X04", "X12"], workers=2, evidence_root=tmp_path / "real")
    cat = load_catalog(REPO)
    for sid in ("X01", "X04", "X12"):
        d = _check_document(real.scenario_paths[sid])
        assert d["status"] == "passed", (sid, [(t["nodeid"], t["outcome"]) for t in d["tests"]])
        assert d["checks"] == cat[sid]["tests"] and d["title"] == cat[sid]["title"]
        assert d["tests_matched"] == d["tests_passed"] >= len(cat[sid]["tests"])
        assert d["reproduce"][0].endswith(" ".join(cat[sid]["tests"]))
    x01 = _check_document(real.scenario_paths["X01"])
    assert sorted(t["nodeid"] for t in x01["tests"]) == [
        "tests/scenarios/test_recovery.py::test_crash_before_the_child_starts[after_reserve]",
        "tests/scenarios/test_recovery.py::test_crash_before_the_child_starts[after_token]",
    ]
    assert real.summary["run"]["pytest_exit"] == 0 and real.summary["counts"] == {"passed": 3}


def test_matrix_command_runs_a_scenario_and_reports_pending_ones_as_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The function `factory scenarios matrix` is registered with: exit code, JSON, evidence location."""
    import typer
    from typer.testing import CliRunner

    from mlops_factory.harness.crash_matrix import matrix_cmd

    monkeypatch.chdir(REPO)
    monkeypatch.delenv("FACTORY_PROJECT_ROOT", raising=False)
    app = typer.Typer()
    app.command()(matrix_cmd)
    res = CliRunner().invoke(
        app, ["--run", "-s", "X12", "-n", "1", "--json", "--no-collect", "--evidence-root", str(tmp_path)]
    )
    out = json.loads(res.stdout)
    assert res.exit_code == (1 if out["crash_matrix"]["gaps"] else 0), res.stdout[-500:]
    assert out["delivery"]["exactly_once"] is False
    assert out["run"]["counts"] == {"passed": 1} and list(out["run"]["scenarios"]) == ["X12"]
    assert Path(out["run"]["summary_file"]).parent == tmp_path / ".factory" / "evidence" / "Q01"
    assert not (REPO / ".factory" / "evidence" / "Q01" / Path(out["run"]["summary_file"]).name).exists()
    ids = {s["id"]: s["status"] for s in out["catalog"]}
    assert ids["X12"] == "mapped" and set(ids) == {f"X{i:02d}" for i in range(1, 31)}
