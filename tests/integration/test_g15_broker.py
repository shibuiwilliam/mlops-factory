"""G15-S2: a change outside the declared scope is found by the controller and refused before completion.

A claim records the source as it was (G15); `factory task done` compares the source now against it. A change
inside the task's own claim, in a shared integration file (the orchestrator's), in another active claim, or in
the bookkeeping is explained; any other change refuses completion and is named.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mlops_factory.harness import parallel
from mlops_factory.harness.tasks import TaskError, complete, load_task
from mlops_factory.testing.kits import loops as tk


@pytest.fixture
def root(tmp_path: Path) -> Path:
    other = tk.task_spec("T02", allowed_paths=["src/other/**"], title="other")
    return tk.make_project(tmp_path, tk.task_spec(), other)


def _claim(root: Path, task_id: str = "T01") -> dict[str, object]:
    return parallel.claim(root, load_task(root, task_id), f"impl-{task_id}")


def test_a_claim_records_the_source_it_started_from(root: Path) -> None:
    rec = _claim(root)
    baseline = rec["baseline"]
    assert isinstance(baseline, dict) and "tasks/T01.yaml" in baseline and "tests/test_t.py" in baseline
    assert not any(p.startswith(".factory/") for p in baseline)


def test_concurrent_overlapping_claims_never_both_succeed(root: Path) -> None:
    import threading

    from mlops_factory.harness.parallel import ClaimError

    spec = load_task(root, "T01")
    dup = spec.model_copy(update={"id": "T09"})
    outcome: list[str] = []

    def take(task: object, owner: str) -> None:
        try:
            parallel.claim(root, task, owner)  # type: ignore[arg-type]
            outcome.append("ok")
        except ClaimError:
            outcome.append("refused")

    threads = [threading.Thread(target=take, args=(t, f"o{i}")) for i, t in enumerate((spec, dup))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcome) == ["ok", "refused"]


def test_changes_inside_the_claim_or_explained_elsewhere_pass(root: Path) -> None:
    _claim(root)
    _claim(root, "T02")
    (root / "src/impl/core.py").write_text(tk.core())  # the task's own path
    (root / "src/other").mkdir(parents=True)
    (root / "src/other/x.py").write_text("x = 1\n")  # another active claim
    (root / "pyproject.toml").write_text((root / "pyproject.toml").read_text() + "\n")  # shared
    (root / "docs/dev/plan").mkdir(parents=True, exist_ok=True)
    (root / "docs/dev/plan/status.md").write_text("status\n")  # bookkeeping
    assert parallel.scope_violations(root, "T01") == []
    assert set(parallel.scope_report(root, "T01").shared) == {"pyproject.toml", "docs/dev/plan/status.md"}


@pytest.mark.parametrize("rel", ["docs/notes.md", "src/mlops_factory/new.py", "tests/test_other.py"])
def test_a_change_outside_the_scope_refuses_completion(root: Path, rel: str) -> None:
    _claim(root)
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("outside\n")
    assert parallel.scope_violations(root, "T01") == [rel]
    with pytest.raises(TaskError, match="changed outside its claim"):
        complete(root, "T01")
    assert load_task(root, "T01").status == "todo"


def test_a_deleted_file_outside_the_scope_is_found(root: Path) -> None:
    _claim(root)
    (root / "CLAUDE.md").unlink() if (root / "CLAUDE.md").exists() else None
    (root / "tests/test_t.py").unlink()  # inside the claim: explained
    assert parallel.scope_violations(root, "T01") in ([], ["CLAUDE.md"])  # CLAUDE.md is shared: explained
    victim = next(p for p in root.rglob("*.md") if "docs/dev/plan" in str(p))
    victim.unlink()  # a plan file outside the claim, not bookkeeping
    assert victim.relative_to(root).as_posix() in parallel.scope_violations(root, "T01")


def test_an_acknowledged_outside_change_is_recorded(root: Path) -> None:
    _claim(root)
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/notes.md").write_text("outside\n")
    with pytest.raises(TaskError, match="--acknowledge-outside"):
        complete(root, "T01")
    with pytest.raises(TaskError) as exc:  # acknowledged: the scope passes, the evidence check refuses next
        complete(root, "T01", acknowledge_outside=True)
    assert "changed outside its claim" not in str(exc.value) and "evidence" in str(exc.value)


def test_a_release_is_recorded_with_what_was_outside(root: Path) -> None:
    _claim(root)
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/notes.md").write_text("outside\n")
    assert parallel.release(root, "T01")
    rel = [e for e in _ledger(root) if e["entity"] == "task_claim" and e["kind"] == "released"]
    assert rel and rel[-1]["detail"]["outside"] == ["docs/notes.md"]


def _ledger(root: Path) -> list[dict[str, object]]:
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.paths import FactoryPaths

    with Ledger(FactoryPaths(root).control_db) as led:
        return list(led.events())


def test_the_second_done_of_a_batch_is_not_refused(root: Path) -> None:
    """G15 review: a claim released by an earlier `done` in the same batch still explains its paths."""
    _claim(root)
    _claim(root, "T02")
    (root / "src/other").mkdir(parents=True)
    (root / "src/other/x.py").write_text("x = 1\n")
    parallel.release(root, "T02")  # what `done T02` does after completing
    assert parallel.scope_violations(root, "T01") == []


def test_code_the_snapshot_does_not_see_is_still_found(root: Path) -> None:
    import subprocess

    (root / ".gitignore").write_text("env/\nbuild/\n*.csv\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=root,
        check=True,
    )
    _claim(root)
    for rel in ("src/mlops_factory/env/evil.py", "build/hook.pth", "src/mlops_factory/evil.so"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x\n")
    found = parallel.scope_violations(root, "T01")
    assert {"src/mlops_factory/env/evil.py", "build/hook.pth", "src/mlops_factory/evil.so"} <= set(found)


def test_an_edited_baseline_refuses_completion(root: Path) -> None:
    import json

    _claim(root)
    path = parallel.claims_dir(root) / "T01.json"
    rec = json.loads(path.read_text())
    rec["baseline"] = None
    path.write_text(json.dumps(rec))
    with pytest.raises(TaskError, match="baseline is missing"):
        complete(root, "T01")
    rec = json.loads(path.read_text())
    rec["baseline"] = {"tasks/T01.yaml": "sha256:" + "0" * 64}
    path.write_text(json.dumps(rec))
    with pytest.raises(TaskError, match="does not match the ledger"):
        complete(root, "T01")


def test_shared_changes_are_reported_apart(root: Path) -> None:
    _claim(root)
    (root / "pyproject.toml").write_text((root / "pyproject.toml").read_text() + "\n")
    report = parallel.scope_report(root, "T01")
    assert report.outside == [] and report.shared == ["pyproject.toml"]


def test_a_claim_made_before_g15_has_no_baseline_and_is_not_checked(root: Path) -> None:
    import json

    path = parallel.claims_dir(root) / "T01.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"task": "T01", "owner": "o", "paths": ["src/impl/**"], "claimed_at": "2026-11-01T00:00:00+00:00"}
    path.write_text(json.dumps(rec))  # the shape of a claim written before G15 (and no ledger record)
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/notes.md").write_text("outside\n")
    assert parallel.scope_violations(root, "T01") == []
