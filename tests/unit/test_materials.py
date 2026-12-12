"""K03 (ADR-0066): every file is classified (user, dev, shared, runtime, personal) and the map is current."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from mlops_factory.snapshot import take_snapshot
from mlops_factory.testing import materials

ROOT = Path(__file__).resolve().parents[2]
MAP = materials.load(ROOT)
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
PLAIN = re.compile(r"docs/dev/[\w./\-]*")
# a user document may point at these development documents as supplementary reading (rationale and results)
USER_MAY_LINK = ("docs/dev/adr/", "docs/dev/report/")
DEV_MARK = "開発者向け"
# the same marker in the English editions (K16-K18: README.en.md, docs/en/**), matched case-insensitively
DEV_MARK_EN = "for developers"


def _marked(line: str) -> bool:
    return DEV_MARK in line or DEV_MARK_EN in line.lower()


def _files() -> list[str]:
    snap = take_snapshot(ROOT)
    paths = sorted({str(f["path"]) for f in snap.files})
    # top-level entries that are not source (caches, environments, runtime state) are classified too
    for entry in sorted(ROOT.iterdir()):
        if entry.is_dir() and entry.name not in {p.split("/")[0] for p in paths}:
            paths.append(f"{entry.name}/_")
        elif entry.is_file() and entry.name not in paths:
            paths.append(entry.name)
    return paths


def test_every_file_is_classified() -> None:
    unclassified = [p for p in _files() if MAP.classify(p) is None]
    assert not unclassified, (
        "files with no rule in docs/dev/materials.yaml (decide: user, dev, shared, runtime or personal):\n"
        + "\n".join(unclassified[:30])
    )


def test_no_rule_is_unused() -> None:
    rules = (MAP.classify(p) for p in _files())
    decided = {r.path for r in rules if r is not None}
    unused = [r.path for r in MAP.rules if not r.optional and r.path not in decided]
    assert not unused, f"rules that decide no file (remove or fix them): {unused}"


def test_optional_rules_are_only_local_state() -> None:
    loose = [r.path for r in MAP.rules if r.optional and r.category not in {"runtime", "personal"}]
    assert not loose, f"only runtime/personal rules may be optional (they never fail a fresh clone): {loose}"


def test_categories_are_the_fixed_set(tmp_path: Path) -> None:
    assert set(MAP.categories) == {"user", "dev", "shared", "runtime", "personal"}
    bad = yaml.safe_load((ROOT / materials.MAP_PATH).read_text(encoding="utf-8"))
    bad["categories"]["other"] = "not allowed"
    (tmp_path / "docs/dev").mkdir(parents=True)
    (tmp_path / materials.MAP_PATH).write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    with pytest.raises(materials.MaterialsError):
        materials.load(tmp_path)
    bad["categories"].pop("other")
    bad["rules"][0]["category"] = "other"
    (tmp_path / materials.MAP_PATH).write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    with pytest.raises(materials.MaterialsError):
        materials.load(tmp_path)


def test_user_docs_do_not_depend_on_dev_docs() -> None:
    offenders = []
    user_docs = [p for p in _files() if p.endswith(".md") and MAP.category_of(p) == "user"]
    assert user_docs, "no user documents found"
    for rel in user_docs:
        for n, line in enumerate((ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            for target in LINK.findall(line):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (ROOT / rel).parent.joinpath(target).resolve().relative_to(ROOT).as_posix()
                if MAP.category_of(resolved) != "dev" and MAP.category_of(resolved + "/_") != "dev":
                    continue
                if f"{resolved}/".startswith(USER_MAY_LINK) or _marked(line):
                    continue
                offenders.append(f"{rel}:{n} -> {resolved}")
            for ref in PLAIN.findall(line):
                if f"{ref}/".startswith(USER_MAY_LINK) or _marked(line) or ref == "docs/dev/":
                    continue
                offenders.append(f"{rel}:{n} (text) -> {ref}")
    assert not offenders, (
        "user documents depend on development documents "
        f"(mark the line `{DEV_MARK}` if it is only a pointer):\n" + "\n".join(offenders)
    )


def test_the_human_table_matches_the_rules() -> None:
    committed = (ROOT / materials.TABLE_PATH).read_text(encoding="utf-8")
    assert committed == materials.render_markdown(MAP), (
        "docs/dev/materials.md is out of date; run `uv run python scripts/dev/render_materials.py`"
    )


@pytest.mark.parametrize(
    ("module", "category"),
    [
        ("mlops_factory.harness.tasks", "dev"),
        ("mlops_factory.harness", "dev"),
        ("mlops_factory.testing.kits.loops", "dev"),
        ("mlops_factory.loops.dev", "dev"),
        ("mlops_factory.loops.factory.cli", "dev"),
        ("mlops_factory.harness.claude_adapter", "shared"),
        ("mlops_factory.loops.refusals", "shared"),
        ("mlops_factory.loops.experiment.controller", "shared"),
        ("mlops_factory.loops.operations.loop", "shared"),
        ("mlops_factory.report.coverage", "shared"),
        ("mlops_factory.cases.anomaly_demo.pipeline", "shared"),
    ],
)
def test_module_classification(module: str, category: str) -> None:
    path = materials.module_path(ROOT, module)
    assert path is not None, module
    assert MAP.category_of(path) == category


def test_a_new_top_level_file_needs_a_rule() -> None:
    assert MAP.classify("SOME_NEW_NOTES.md") is None
    assert MAP.classify("docs/user/guides/new.md") is not None
