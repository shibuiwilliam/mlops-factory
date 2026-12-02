"""I07: verification tolerates records (hand-off, report, status page, evidence summaries), nothing else.

A verify run, `done` and the Stop hook compare the source digest. Writing a hand-off while the
commands run used to fail the run ("source changed during verification"). The tolerated set is an
explicit list of files that are only written as records (hand-off notes, the status page, evidence
summaries `tasks/evidence/*.json`, report TEXT `docs/dev/report/**/*.md`), narrower than
`layout.BOOKKEEPING`: other files under `report/` (jsonl, scripts, ...) are inputs of tests, and a task
definition (`tasks/<ID>.yaml`), code, other documents and configuration stay strict. No real suite runs here:
`subprocess.run` of the harness is replaced by a fake that writes the pytest report and, optionally,
touches files like a command would.
"""

from __future__ import annotations

import json
import subprocess
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

import mlops_factory.harness.tasks as ht
from mlops_factory.harness.evidence import latest_evidence
from mlops_factory.harness.tasks import (
    VERIFY_TOLERATED,
    TaskError,
    changed_files,
    complete,
    is_tolerated,
    strict_digest,
    sweep,
    verify,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

NODE = "tests/test_t.py::test_ok"
PREFIX = "source changed during verification ("

TOLERATED = [
    "docs/dev/plan/status.md",
    "docs/dev/handoff/x.md",
    "docs/dev/report/r.md",
    "tasks/evidence/T.json",
]
STRICT = [
    "tasks/T01.yaml",
    "src/a.py",
    "docs/dev/adr/x.md",
    "pyproject.toml",
    # under the report directory but not report text: tests read them as inputs (e.g. bench.jsonl)
    "docs/dev/report/m7-v03/bench.jsonl",
    "docs/dev/report/tool.py",
    "docs/dev/report/run.sh",
]


def _task() -> dict[str, object]:
    return {
        "schema_version": "factory.task/v1",
        "id": "T01",
        "title": "t",
        "milestone": "M0",
        "depends_on": [],
        "status": "todo",
        "owner_role": "agent",
        "allowed_paths": ["src/**"],
        "inputs": [],
        "outputs": ["x"],
        "acceptance_scenarios": [{"id": "T01-S1", "description": "d", "checks": [NODE]}],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/test_t.py"]}],
        "protected_digests": {},
    }


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    (root / "tasks").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs/dev/plan").mkdir(parents=True)
    (root / "docs/dev/plan/m0.md").write_text("# M0\n\n## T01: first\n")
    (root / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (root / "tests/test_t.py").write_text("def test_ok():\n    assert True\n")
    (root / "src").mkdir()
    (root / "src/a.py").write_text("A = 1\n")
    (root / "docs/dev/adr").mkdir(parents=True)
    (root / "docs/dev/adr/x.md").write_text("# adr\n")
    (root / "tasks/T01.yaml").write_text(yaml.safe_dump(_task(), sort_keys=False))
    return root


def _fake(monkeypatch: pytest.MonkeyPatch, action: Callable[[Path], None] | None = None) -> None:
    """The harness's child process: reports `NODE` as passed, after `action(cwd)` touched files."""

    def run(argv: list[str], *, cwd: Path, **_kw: Any) -> subprocess.CompletedProcess[str]:
        report = next(a for a in argv if a.startswith("--factory-report=")).split("=", 1)[1]
        if action is not None:
            action(Path(cwd))
        Path(report).write_text(json.dumps({"tests": {NODE: "passed"}}))
        return subprocess.CompletedProcess(argv, 0, "1 passed", "")

    monkeypatch.setattr(
        ht, "subprocess", types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    )


def _put(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _append(root: Path, rel: str) -> None:
    """A change that keeps the file valid (a comment line), existing or not."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((path.read_text() if path.exists() else "") + "\n# changed\n")


def _edit(rel: str, text: str = "changed\n") -> Callable[[Path], None]:
    return lambda root: _put(root, rel, text)


def _touch(rel: str) -> Callable[[Path], None]:
    return lambda root: _append(root, rel)


# ----------------------------------------------------------------------------- the tolerated set


@pytest.mark.parametrize("rel", TOLERATED)
def test_records_are_tolerated(rel: str) -> None:
    assert is_tolerated(rel)


@pytest.mark.parametrize("rel", [*STRICT, "tasks/T01.yml", "tasks/new.yaml", "docs/dev/plan/m13.md"])
def test_code_documents_configuration_and_task_definitions_are_not_tolerated(rel: str) -> None:
    assert not is_tolerated(rel)


@pytest.mark.parametrize("rel", ["docs/dev/report/a/b/c.md", "docs/dev/handoff/sub/dir/x.txt"])
def test_nested_report_text_and_handoff_files_are_tolerated(rel: str) -> None:
    assert is_tolerated(rel)


LITERAL = (
    "docs/dev/handoff/**",
    "docs/dev/plan/status.md",
    "tasks/evidence/*.json",
    "docs/dev/report/**/*.md",
)


def test_tolerated_set_is_the_explicit_literal() -> None:
    assert VERIFY_TOLERATED == LITERAL


def _sample(pattern: str) -> str:
    return pattern.replace("**", "a/b").replace("*", "x")


@pytest.mark.parametrize("pattern", LITERAL)
def test_every_tolerated_pattern_lies_inside_bookkeeping(pattern: str) -> None:
    """A change of `layout.BOOKKEEPING` that narrows it away from a tolerated pattern is noticed."""
    from mlops_factory.layout import BOOKKEEPING
    from mlops_factory.pathrules import match_any

    assert match_any(_sample(pattern), BOOKKEEPING)
    assert match_any(_sample(pattern).replace("a/b", "deep/er/still"), BOOKKEEPING)


@pytest.mark.parametrize(
    "rel",
    [
        "tasks/T01.yaml",
        "tasks/I07.yaml",
        "tasks/anything.yaml",
        "tasks/evidence/sub/x.json",
        "tasks/evidence/x.yaml",
        "src/mlops_factory/a.py",
        "tests/unit/test_a.py",
        "docs/dev/adr/0078-x.md",
        "pyproject.toml",
        "docs/dev/report/m7-v03/bench.jsonl",
        "docs/dev/report/x.py",
        "docs/dev/report/x.sh",
        "docs/dev/report/x.json",
        "docs/user/guides/x.md",
    ],
)
def test_no_task_definition_code_test_adr_or_config_path_matches(rel: str) -> None:
    assert not is_tolerated(rel)


@pytest.mark.parametrize(
    "rel",
    [
        "tasks/evidence/../I07.yaml",
        "docs/dev/handoff/../../../src/a.py",
        "docs/dev/handoff/../../../../etc/passwd",
        "./docs/dev/handoff/x.md",
        "/docs/dev/handoff/x.md",
        "docs/dev/handoff//x.md",
        "docs\\dev\\handoff\\x.py",  # one file name with backslashes at the project root
        "ta\u017fks/evidence/x.json",  # long s: case-folds into `tasks`
        "tasks/evidence/x.js\u017fon",
        "docs/dev/handoff/\u00e9.md",  # not ASCII
        "docs/dev/handoff/x\x00.md",
        "",
        "~/docs/dev/handoff/x.md",
    ],
)
def test_is_tolerated_refuses_paths_that_are_not_normal(rel: str) -> None:
    assert not is_tolerated(rel)


def test_strict_digest_ignores_records_only(project: Path) -> None:
    base = take_snapshot(project)
    for rel in TOLERATED:
        _put(project, rel, "record\n")
    with_records = take_snapshot(project)
    assert with_records.digest != base.digest
    assert strict_digest(with_records) == strict_digest(base)


@pytest.mark.parametrize("rel", STRICT)
def test_strict_digest_moves_with_a_strict_file(project: Path, rel: str) -> None:
    base = strict_digest(take_snapshot(project))
    _append(project, rel)
    assert strict_digest(take_snapshot(project)) != base


def test_changed_files_reports_added_removed_and_modified(project: Path) -> None:
    before = take_snapshot(project)
    _put(project, "docs/dev/handoff/new.md", "n\n")  # added
    (project / "docs/dev/adr/x.md").unlink()  # removed
    _put(project, "src/a.py", "A = 2\n")  # modified
    assert changed_files(before, take_snapshot(project)) == [
        "docs/dev/adr/x.md",
        "docs/dev/handoff/new.md",
        "src/a.py",
    ]
    assert changed_files(before, before) == []


# ----------------------------------------------------------------------------- I07-S1


@pytest.mark.parametrize("rel", TOLERATED)
def test_a_record_written_during_verification_keeps_the_pass_and_is_named(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _fake(monkeypatch, _edit(rel))
    rec = verify(project, "T01").record
    assert rec.status == "pass", rec.reasons
    assert rec.bookkeeping_changed == [rel]
    assert rec.verified_digest is not None
    summary = complete(project, "T01")  # `done` accepts it
    assert json.loads(summary.read_text())["bookkeeping_changed"] == [rel]


@pytest.mark.parametrize("rel", ["docs/dev/plan/status.md", "docs/dev/handoff/x.md", "docs/dev/report/r.md"])
def test_an_existing_record_rewritten_and_deleted_during_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _put(project, rel, "old\n")
    _fake(monkeypatch, _edit(rel, "new\n"))
    rec = verify(project, "T01").record
    assert rec.status == "pass" and rec.bookkeeping_changed == [rel]
    _fake(monkeypatch, lambda root: (root / rel).unlink())
    rec = verify(project, "T01").record
    assert rec.status == "pass" and rec.bookkeeping_changed == [rel]
    complete(project, "T01")


def test_several_records_are_recorded_sorted(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def action(root: Path) -> None:
        for rel in reversed(TOLERATED):
            _put(root, rel, "r\n")

    _fake(monkeypatch, action)
    rec = verify(project, "T01").record
    assert rec.status == "pass" and rec.bookkeeping_changed == sorted(TOLERATED)


def test_a_clean_run_records_no_bookkeeping_change(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch)
    rec = verify(project, "T01").record
    assert rec.status == "pass" and rec.bookkeeping_changed == [] and rec.verified_digest is not None


@pytest.mark.parametrize("rel", TOLERATED)
def test_done_accepts_a_record_written_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    _put(project, rel, "after\n")
    complete(project, "T01")
    assert yaml.safe_load((project / "tasks/T01.yaml").read_text())["status"] == "done"


def test_sweep_completes_a_task_whose_verification_wrote_a_handoff(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, _edit("docs/dev/handoff/x.md"))
    assert sweep(project, ["T01"], log=lambda *_a: None) == [("T01", "done")]


# ----------------------------------------------------------------------------- I07-S2


@pytest.mark.parametrize("rel", STRICT)
def test_a_strict_file_changed_during_verification_fails_with_the_old_prefix(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _fake(monkeypatch, _touch(rel))
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    reason = next(r for r in rec.reasons if r.startswith(PREFIX))
    assert rel in reason
    with pytest.raises(TaskError, match=r"latest evidence is fail"):
        complete(project, "T01")


def test_a_new_code_file_during_verification_fails(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, _edit("src/new.py", "B = 1\n"))
    rec = verify(project, "T01").record
    assert rec.status == "fail" and any(r.startswith(PREFIX) and "src/new.py" in r for r in rec.reasons)


def test_a_deleted_code_file_during_verification_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, lambda root: (root / "src/a.py").unlink())
    rec = verify(project, "T01").record
    assert rec.status == "fail" and any(r.startswith(PREFIX) and "src/a.py" in r for r in rec.reasons)


def test_a_record_does_not_excuse_a_code_change_in_the_same_run(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def action(root: Path) -> None:
        _put(root, "docs/dev/handoff/x.md", "h\n")
        _put(root, "src/a.py", "A = 2\n")

    _fake(monkeypatch, action)
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    reason = next(r for r in rec.reasons if r.startswith(PREFIX))
    assert "src/a.py" in reason and "handoff" not in reason  # only what is not tolerated is named
    assert rec.bookkeeping_changed == ["docs/dev/handoff/x.md"]


def test_many_changed_files_are_named_with_a_bound(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def action(root: Path) -> None:
        for i in range(12):
            _put(root, f"src/m{i:02d}.py", "x = 1\n")

    _fake(monkeypatch, action)
    rec = verify(project, "T01").record
    reason = next(r for r in rec.reasons if r.startswith(PREFIX))
    assert "src/m00.py" in reason and "src/m11.py" not in reason and "and 7 more" in reason


@pytest.mark.parametrize("rel", ["src/a.py", "docs/dev/adr/x.md", "pyproject.toml"])
def test_done_rejects_a_strict_change_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    _append(project, rel)
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")


def test_done_rejects_a_task_definition_edit_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    path = project / "tasks/T01.yaml"
    path.write_text(path.read_text() + "# a comment does not change the spec, but it is the definition\n")
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")
    path.write_text(path.read_text().replace("title: t", "title: other"))
    with pytest.raises(TaskError, match=r"task definition changed|source changed"):
        complete(project, "T01")


def test_done_rejects_a_code_change_even_with_records_changed_too(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    _put(project, "docs/dev/handoff/x.md", "h\n")
    _put(project, "src/a.py", "A = 3\n")
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")


def test_evidence_without_the_new_fields_is_compared_strictly(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evidence written before I07 has no `verified_digest`: a record written after it is a change."""
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    ev_path, _ev = latest_evidence(FactoryPaths(project).evidence / "T01") or pytest.fail("no evidence")
    data = json.loads(ev_path.read_text())
    data.pop("verified_digest")
    data.pop("bookkeeping_changed")
    ev_path.write_text(json.dumps(data))
    _put(project, "docs/dev/handoff/x.md", "after\n")
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")
    (project / "docs/dev/handoff/x.md").unlink()
    complete(project, "T01")  # unchanged sources: the old strict comparison passes


# ----------------------------------------------------------------------------- symlinks (review fix)


def _link(root: Path, rel: str, target: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


def test_a_link_to_a_tolerated_file_makes_the_target_count(project: Path) -> None:
    """The snapshot records only a link's text; without this the target's content would be unseen."""
    _put(project, "docs/dev/report/payload.md", "v1\n")
    _link(project, "src/link.py", "../docs/dev/report/payload.md")
    before = strict_digest(take_snapshot(project))
    _put(project, "docs/dev/report/payload.md", "v2\n")
    assert strict_digest(take_snapshot(project)) != before


def test_a_link_to_a_directory_with_tolerated_files_makes_them_count(project: Path) -> None:
    _put(project, "docs/dev/report/sub/payload.md", "v1\n")
    _put(project, "docs/dev/handoff/h.md", "h1\n")
    _link(project, "src/rep", "../docs/dev/report")
    _link(project, "src/hand", "../docs/dev/handoff")
    before = strict_digest(take_snapshot(project))
    _put(project, "docs/dev/report/sub/payload.md", "v2\n")
    mid = strict_digest(take_snapshot(project))
    assert mid != before
    _put(project, "docs/dev/handoff/h.md", "h2\n")
    assert strict_digest(take_snapshot(project)) != mid
    _put(project, "docs/dev/report/sub/new.md", "added\n")  # a file added below the linked directory
    assert strict_digest(take_snapshot(project)) != mid


def test_a_chain_of_links_and_a_link_to_the_project_root_count(project: Path) -> None:
    _put(project, "docs/dev/handoff/h.md", "h1\n")
    _link(project, "src/one", "../docs/dev/handoff/h.md")
    _link(project, "src/two", "one")
    _link(project, "src/everything", "..")
    base = strict_digest(take_snapshot(project))
    _put(project, "docs/dev/handoff/h.md", "h2\n")
    assert strict_digest(take_snapshot(project)) != base


def test_links_that_lead_nowhere_tolerated_do_not_change_the_digest(project: Path) -> None:
    _link(project, "src/outside", str(project.parent))
    _link(project, "src/dangling", "nowhere.md")
    _link(project, "src/code", "a.py")
    base = strict_digest(take_snapshot(project))
    _put(project, "docs/dev/handoff/h.md", "record\n")
    assert strict_digest(take_snapshot(project)) == base  # still tolerant of an unrelated record


def test_a_record_behind_a_link_written_during_verification_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _put(project, "docs/dev/report/payload.md", "v1\n")
    _link(project, "src/link.py", "../docs/dev/report/payload.md")
    _link(project, "src/rep", "../docs/dev/report")
    _fake(monkeypatch, _edit("docs/dev/report/payload.md", "v2\n"))
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    reason = next(r for r in rec.reasons if r.startswith(PREFIX))
    assert "src/link.py" in reason and "src/rep" in reason
    assert rec.bookkeeping_changed == ["docs/dev/report/payload.md"]


def test_a_tolerated_file_created_behind_a_dangling_link_during_verification_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _link(project, "src/link.py", "../docs/dev/report/later.md")
    _fake(monkeypatch, _edit("docs/dev/report/later.md", "x = 1\n"))
    rec = verify(project, "T01").record
    assert rec.status == "fail" and any(r.startswith(PREFIX) and "src/link.py" in r for r in rec.reasons)


def test_done_rejects_a_record_behind_a_link_changed_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _put(project, "docs/dev/report/payload.md", "v1\n")
    _link(project, "src/link.py", "../docs/dev/report/payload.md")
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    _put(project, "docs/dev/handoff/h.md", "unrelated record\n")  # still tolerated
    _put(project, "docs/dev/report/payload.md", "v2\n")
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")


def test_a_pass_with_a_link_and_unchanged_target_completes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _put(project, "docs/dev/report/payload.md", "v1\n")
    _link(project, "src/link.py", "../docs/dev/report/payload.md")
    _fake(monkeypatch, _edit("docs/dev/handoff/x.md"))
    assert verify(project, "T01").record.status == "pass"
    complete(project, "T01")


# ------------------------------------------------- the narrowing: report inputs are not records


@pytest.mark.parametrize(
    "rel", ["docs/dev/report/m7-v03/bench.jsonl", "docs/dev/report/tool.py", "docs/dev/report/run.sh"]
)
def test_done_rejects_a_report_input_changed_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    _put(project, rel, "{}\n")
    _fake(monkeypatch)
    assert verify(project, "T01").record.status == "pass"
    _put(project, rel, '{"changed": 1}\n')
    with pytest.raises(TaskError, match="source changed after verification"):
        complete(project, "T01")


# ------------------------------------------------- post-verification records in the summary


def _summary(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def test_done_records_what_changed_after_verification_in_the_summary(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _put(project, "docs/dev/handoff/old.md", "old\n")
    _put(project, "docs/dev/report/gone.md", "gone\n")
    _fake(monkeypatch, _edit("docs/dev/handoff/during.md"))  # written while the commands ran
    assert verify(project, "T01").record.status == "pass"
    _put(project, "docs/dev/plan/status.md", "page\n")  # added
    _put(project, "docs/dev/handoff/old.md", "newer\n")  # modified
    (project / "docs/dev/report/gone.md").unlink()  # deleted
    summary = _summary(complete(project, "T01"))
    assert summary["bookkeeping_changed"] == ["docs/dev/handoff/during.md"]  # during verification
    assert summary["bookkeeping_changed_after_verify"] == [
        "docs/dev/handoff/old.md",
        "docs/dev/plan/status.md",
        "docs/dev/report/gone.md",
    ]


def test_the_summary_says_none_changed_after_verification(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, _edit("docs/dev/handoff/during.md"))
    assert verify(project, "T01").record.status == "pass"
    assert _summary(complete(project, "T01"))["bookkeeping_changed_after_verify"] == []


def test_the_evidence_itself_is_not_rewritten_by_done(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch)
    out = verify(project, "T01")
    before = out.path.read_text()
    _put(project, "docs/dev/handoff/x.md", "after\n")
    complete(project, "T01")
    assert out.path.read_text() == before
    assert "bookkeeping_changed_after_verify" not in before


def test_the_summary_says_unknown_for_evidence_without_the_record_of_that_state(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch)
    out = verify(project, "T01")
    out.path.with_name(out.path.name + ".tolerated").unlink()  # as evidence written before I07
    assert _summary(complete(project, "T01"))["bookkeeping_changed_after_verify"] is None
