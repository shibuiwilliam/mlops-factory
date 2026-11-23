"""Q02-S1: the threat model maps every threat to a control and to tests that exist, and states what the
native profile does not guarantee.

`check_threat_model` is the checker; it runs on the real document (no problems) and on altered copies
(each alteration is found), so a checker that accepts everything cannot pass. A test node id counts
as existing only when its file defines that function (parsed, not imported); rows that claim an
isolated refusal must cite tests that carry the `isolated` marker, because only those start
containers.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from mlops_factory.isolation import native

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "design" / "14-threat-model.md"
OWN_TEST_FILES = (
    "tests/security/test_q02_threat_model.py",
    "tests/security/test_q02_isolated.py",
    "tests/security/test_q02_inputs_and_supply_chain.py",
    "tests/scenarios/test_x16_malicious_candidate.py",
    "tests/scenarios/test_x20_retention.py",
)
REQUIRED = {
    *(a.id for a in native.ATTACKS),
    "container_resource_exhaustion",
    "privilege_escalation",
    "container_config_not_applied",
    "path_traversal",
    "url_and_model_reference",
    "log_secrets",
    "prompt_injection",
    "dependency_drift",
    "retention_derived_copies",
    "restore_reexposure",
}
NODE = re.compile(r"`([^`]+\.py)(?:::([A-Za-z_][A-Za-z0-9_]*))?`")
STATUSES = {"refused", "not_guaranteed"}


def rows(text: str) -> list[list[str]]:
    section = text.split("## 2.", 1)[1].split("\n## ", 1)[0]
    out = []
    for line in section.splitlines():
        if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out[1:]  # the header


def functions(path: Path) -> dict[str, bool]:
    """Every top-level test function of `path` -> carries the `isolated` marker (itself or the module)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_marked = any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)
        and "isolated" in ast.unparse(n.value)
        for n in tree.body
    )
    return {
        n.name: module_marked or any("isolated" in ast.unparse(d) for d in n.decorator_list)
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    }


def check_threat_model(text: str, repo: Path) -> list[str]:
    problems: list[str] = []
    table = rows(text)
    ids = [r[0] for r in table]
    if len(ids) != len(set(ids)):
        problems.append("a threat id is repeated")
    missing = REQUIRED - set(ids)
    if missing:
        problems.append(f"threats without a row: {sorted(missing)}")
    cited: set[tuple[str, str]] = set()
    for r in table:
        if len(r) != 6:
            problems.append(f"row {r[0] if r else '?'} has {len(r)} cells, not 6")
            continue
        tid, threat, control, nat, iso, tests = r
        if not threat or not control:
            problems.append(f"{tid}: threat or control is empty")
        if nat not in STATUSES or iso not in STATUSES:
            problems.append(f"{tid}: native/isolated must be refused or not_guaranteed")
        refs = NODE.findall(tests)
        if not refs:
            problems.append(f"{tid}: no test is cited")
        marked = False
        for file, func in refs:
            path = repo / file
            if not path.is_file():
                problems.append(f"{tid}: {file} does not exist")
                continue
            if not func:
                problems.append(f"{tid}: {file} is cited without a test function")
                continue
            known = functions(path)
            if func not in known:
                problems.append(f"{tid}: {file}::{func} is not defined")
                continue
            cited.add((file, func))
            marked = marked or known[func]
        if iso == "refused" and tid in {a.id for a in native.ATTACKS} and not marked:
            problems.append(
                f"{tid}: an isolated refusal must cite a test that runs a container (marker isolated)"
            )
        attack = native.BY_ID.get(tid)
        if attack is not None:
            if (nat, iso) != (attack.native, attack.isolated):
                said = f"{attack.native}/{attack.isolated}"
                problems.append(f"{tid}: the table says {nat}/{iso}, isolation.native says {said}")
            if nat == "not_guaranteed" and not any(fn == native.NATIVE_TEST.split("::")[1] for _, fn in refs):
                problems.append(f"{tid}: a native gap must cite the native test that shows it succeeds")
    for file in OWN_TEST_FILES:
        for func in functions(repo / file):
            if (
                file,
                func,
            ) not in cited and func != "test_threat_model_maps_every_threat_to_a_control_and_a_test":
                problems.append(f"{file}::{func} is cited by no threat")
    for needle in ("同一UID", "native_logical", "## 5. 保証外", "実証した", "設定しただけ"):
        if needle not in text:
            problems.append(f"the document does not state {needle!r}")
    return problems


def test_threat_model_maps_every_threat_to_a_control_and_a_test() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert check_threat_model(text, REPO) == []
    table = rows(text)
    assert len(table) >= len(REQUIRED), "the table was parsed"

    # the table agrees with what the native profile reports about itself
    report = native.native_report()
    by_id = {r[0]: r for r in table}
    listed = {i for i, r in by_id.items() if r[3] == "not_guaranteed" and i in native.BY_ID}
    assert set(report["not_guaranteed"]) == listed  # type: ignore[arg-type]
    assert native.isolated_report()["not_guaranteed"] == [], "isolated refuses every listed attack"
    assert all(r[4] == "refused" for r in table), "no threat is left open in the isolated profile"
    assert report["isolation"] == "native_logical" and "same OS user" in str(report["statement"])

    # negative controls: each alteration of the document is found by the checker
    def altered(old: str, new: str) -> list[str]:
        assert old in text, old
        return check_threat_model(text.replace(old, new, 1), REPO)

    first_test = (
        "tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home"
    )
    assert any("not defined" in p for p in altered(first_test, first_test + "_typo"))
    assert any(
        "does not exist" in p
        for p in altered("tests/security/test_q02_isolated.py", "tests/security/nope.py")
    )
    assert any("without a row" in p for p in altered("| prompt_injection |", "| something_else |"))
    assert any("native/isolated" in p for p in altered("| refused | refused |", "| maybe | refused |"))
    weakened = text.replace("| not_guaranteed | refused |", "| refused | refused |", 1)
    assert any("table says" in p for p in check_threat_model(weakened, REPO))
    without_native = text.replace("同一UID", "same user")
    assert any("同一UID" in p for p in check_threat_model(without_native, REPO))
