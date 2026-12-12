"""I10 (M13): ty beside mypy, its diagnostics on `src` fixed, and the byte-pinned files kept as they are.

I10-S1  The pinned ty (the exact version of the dev group and uv.lock) reports nothing on `src` with the
        project configuration. Its baseline holds only files that may not be edited now (byte-pinned or an
        unapproved protected path), each with its reason in `ty-baseline-reasons.yaml`, and it equals what
        ty reports today: ty itself does not report a stale baseline entry, so the test regenerates the
        baseline into a temporary file and compares. The configuration keeps the strict rules (a zero must not
        come from a weakened rule set), and ruff's annotation rules ANN001-ANN003 and ANN2xx (not ANN401)
        are selected for `src` and report nothing there.
I10-S2  Small fixed programs show what mypy strict catches and ty 1.0.0 misses (cross-type `==` and `in`,
        an implicit re-export, a missing annotation) and the reverse (a possibly unbound name, a wrong
        Literal argument of a pydantic model, a return that is partly Any). I11 removed mypy (a human
        decision: the gaps are lost, not kept as a regression-only check), so mypy's findings are its
        recorded output (MYPY_RECORDED, mypy 2.4.1, the last locked version) and ty runs live: a ty release
        that closes a gap fails here and the list is updated. A missing annotation, which ty does not
        report, is caught by ruff's rules.
I10-S3  The byte-pinned files (every `code_deps`/`common_code_deps` path of `pipelines/*/pipeline.yaml`, the
        evaluator bundle members and `src/mlops_factory/cases/**`) have the SHA-256 of their bytes at commit
        0735158, read from git: a type fix there would invalidate the stage cache keys and the evaluator
        digest (M17 decides that). The one exception is uv.lock, changed for the ty pin under a human
        decision: it is pinned to its digest after I11 removed mypy (see LOCK_SHA256). A changed file is
        reported (checked on a modified read).

ty runs as a subprocess (a few seconds); nothing here edits the checkout.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.evaluation.bundle import evaluator_files
from mlops_factory.testing import accepted_pins

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
TYPECHECK = ROOT / "scripts" / "dev" / "typecheck"
BASELINE = TYPECHECK / "ty-baseline.json"
REASONS = TYPECHECK / "ty-baseline-reasons.yaml"
TY_VERSION = "1.0.0"
PINNED_AT = "073515897ab84878eeb911575a23e851791f40e8"  # 0735158, the commit before I10
# The protected paths of src (CLAUDE.md section 6) whose edit was not approved for I10. harness/ is protected
# too, but type-annotation-only fixes there were approved; src/mlops_factory/contracts/ is not protected (only
# the top-level contracts/ is).
PROTECTED_PREFIXES = {
    "src/mlops_factory/control/": "protected",
    "src/mlops_factory/evaluation/": "protected",
    "src/mlops_factory/policy/": "protected",
}
# uv.lock is a code_dep of every stage, but it is not compared with 0735158: the human accepted its change
# for the mypy -> ty migration, which invalidates the stage cache and the check of the fixed candidates'
# provenance (docs/dev/handoff/2026-12-01-m13-m14.md). I10 added `ty==1.0.0` (sha256 4afc549c...e26d1); I11
# removed mypy and the packages only it needed (ast-serialize, librt, pathspec) under the same decision: the
# digest below. Any other change fails.
LOCK = "uv.lock"
LOCK_SHA256_AT_0735158 = "49aad5e61778d1d90e0632a18c96bd3483351953452e3e485be3aae4f788aa1e"
# the ty migration's lock (I11) plus mcp for the agent broker (M15 G15, the user's decision of 2026-12-05;
# the invalidated stage caches and candidate provenance are recorded in tasks/G15.yaml)
# + V09: Linux arm64 added with no version change (M17, the user's decision of 2026-12-05; macOS resolution
# unchanged: tests/unit/test_i11_ty_gate.py::test_the_v09_lock_keeps_the_macos_resolution)
LOCK_SHA256 = "27750f715a7ec6043e267dadb81eb2543904e9430fb4384ef2bba879635ed8a2"
ANNOTATION_RULES = ("ANN001", "ANN002", "ANN003", "ANN2")
STRICT_TY_RULES = (
    "possibly-unresolved-reference",
    "possibly-missing-attribute",
    "possibly-missing-import",
    "missing-type-argument",
    "dynamic-function-decorator-return",
    "unsound-return",
    "redundant-cast",
    "unused-ignore-comment",
    "unused-type-ignore-comment",
)


def _tool(name: str) -> str:
    found = shutil.which(name, path=str(Path(sys.executable).parent))
    assert found is not None, f"{name} is not installed in the project environment (uv sync)"
    return found


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _run(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=240, check=False)


# ----------------------------------------------------------------------------------------- the pinned files


def pinned_files(root: Path = ROOT) -> set[str]:
    """Paths (relative to the root) whose bytes key the stage cache or the evaluator digest."""
    out: set[str] = set()
    for spec in sorted((root / "pipelines").glob("*/pipeline.yaml")):
        doc = yaml.safe_load(spec.read_text(encoding="utf-8"))
        out.update(doc.get("common_code_deps") or [])
        for stage in doc["stages"]:
            out.update(stage.get("code_deps") or [])
    for path in evaluator_files(root / "src" / "mlops_factory").values():
        out.add(path.relative_to(root).as_posix())
    for path in (root / "src" / "mlops_factory" / "cases").rglob("*"):
        rel = path.relative_to(root)
        if path.is_file() and "__pycache__" not in rel.parts and not path.name.startswith("."):
            out.add(rel.as_posix())
    return out


def reasons_of(rel: str, pinned: set[str]) -> list[str]:
    """Why a file may not be edited in I10 (empty: it may, so it does not belong in the baseline)."""
    reasons = ["pinned"] if rel in pinned else []
    reasons += sorted({r for prefix, r in PROTECTED_PREFIXES.items() if rel.startswith(prefix)})
    return reasons


# V16 (ADR-0086): the case packages and pipeline directories were renamed `<case>` -> `<case>_demo`. A renamed
# file is compared with the bytes of its predecessor at the baseline commit (a moved file with the same bytes
# is no change); the changed files are recorded in contracts/pins/accepted-changes.yaml under the new path.
_CASE_DIR = r"(src/mlops_factory/cases|pipelines)/(anomaly|fraud|forecast|recommendation|vision|nlp)"


def _predecessor(path: str) -> str:
    """The path a file had before the V16 rename (the path itself when it was not renamed)."""
    return re.sub(rf"^{_CASE_DIR}_demo/", r"\1/\2/", path)


def _successor(path: str) -> str:
    """The path a file of the baseline commit has since the V16 rename."""
    return re.sub(rf"^{_CASE_DIR}/", r"\1/\2_demo/", path)


def blobs_at(commit: str, paths: list[str]) -> dict[str, bytes | None]:
    """{path: bytes at `commit`} read from git in one process (None: the path is not in that commit)."""
    request = "".join(f"{commit}:{_predecessor(p)}\n" for p in paths).encode()
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "--batch"],
        input=request,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    out: dict[str, bytes | None] = {}
    data, at = proc.stdout, 0
    for path in paths:
        end = data.index(b"\n", at)
        header = data[at:end].decode()
        at = end + 1
        if header.endswith(" missing"):
            out[path] = None
            continue
        size = int(header.split()[2])
        out[path] = data[at : at + size]
        at += size + 1  # the blob is followed by a newline
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned_mismatches(paths: list[str], read: Callable[[str], bytes]) -> list[str]:
    """The pinned paths whose bytes differ from commit 0735158 (or that it does not have); uv.lock against
    LOCK_SHA256 instead."""
    sha = _sha
    problems = []
    if LOCK in paths:
        if sha(read(LOCK)) != LOCK_SHA256:
            problems.append(
                f"{LOCK}: sha256 {sha(read(LOCK))} != {LOCK_SHA256} (the lock of the ty migration)"
            )
        paths = [p for p in paths if p != LOCK]
    golden = blobs_at(PINNED_AT, paths)
    for path in paths:
        expected = golden[path]
        if expected is None:
            if not accepted_pins.accepted(path, read(path)):  # a new pinned file recorded as a decision (M17)
                problems.append(
                    f"{path}: not in {PINNED_AT[:7]} (a newly pinned file needs a human decision)"
                )
        elif sha(read(path)) != sha(expected) and not accepted_pins.accepted(path, read(path)):
            # a change recorded with its exact digest as a human decision (M17) is not a mismatch
            problems.append(f"{path}: sha256 {sha(read(path))} != {sha(expected)} at {PINNED_AT[:7]}")
    return problems


# ----------------------------------------------------------------------------------------------- the baseline


def _entries(baseline: Mapping[str, Any]) -> dict[str, list[tuple[str, int, int, int]]]:
    return {
        path: sorted((e["rule"], e["startColumn"], e["endColumn"], e["lineCount"]) for e in items)
        for path, items in baseline["files"].items()
        if items
    }


def baseline_problems(
    baseline: Mapping[str, Any], listed: Mapping[str, list[str]], pinned: set[str]
) -> list[str]:
    """A baseline file that may be edited, a file without its listed reason, or a reason that does not
    follow from the path."""
    files = set(_entries(baseline))
    problems = [f"{p}: in the baseline but not in the reasons" for p in sorted(files - set(listed))]
    problems += [f"{p}: listed with a reason but not in the baseline" for p in sorted(set(listed) - files)]
    for path in sorted(files):
        derived = reasons_of(path, pinned)
        if not derived:
            problems.append(f"{path}: may be edited (neither pinned nor protected): fix it instead")
        elif path in listed and sorted(listed[path]) != derived:
            problems.append(f"{path}: listed as {sorted(listed[path])}, its path says {derived}")
    return problems


# ======================================================================================================= S1


def test_ty_is_the_exact_version_of_the_dev_group_and_the_lock() -> None:
    version = _run([_tool("ty"), "--version"], ROOT)
    assert version.returncode == 0, version.stderr
    assert version.stdout.split()[:2] == ["ty", TY_VERSION]
    dev = _pyproject()["dependency-groups"]["dev"]
    assert f"ty=={TY_VERSION}" in dev, "ty must be pinned by an exact version (a beta without a stable API)"
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert re.search(rf'\[\[package\]\]\nname = "ty"\nversion = "{re.escape(TY_VERSION)}"\n', lock)


def test_the_configuration_checks_src_strictly_with_the_baseline() -> None:
    ty = _pyproject()["tool"]["ty"]
    assert ty["baseline"] == BASELINE.relative_to(ROOT).as_posix()
    assert ty["src"]["include"] == ["src"]
    assert ty["environment"]["python-version"] == "3.12"
    assert ty["terminal"]["error-on-warning"] is True
    assert {rule: ty["rules"].get(rule) for rule in STRICT_TY_RULES} == dict.fromkeys(
        STRICT_TY_RULES, "error"
    )
    assert "ignore" not in ty["rules"].values(), "no rule is switched off"
    # only libraries without type information are read as Any (as mypy's ignore_missing_imports does)
    for module in ty["analysis"]["replace-imports-with-any"]:
        top = module.split(".")[0]
        assert top in {"pandas", "pyarrow", "sklearn", "onnxruntime"}, module


def test_ty_reports_nothing_on_src() -> None:
    proc = _run([_tool("ty"), "check", "--output-format", "concise"], ROOT)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    assert "All checks passed" in proc.stdout


def test_the_baseline_is_what_ty_reports_now_and_nothing_stale(tmp_path: Path) -> None:
    fresh = tmp_path / "baseline.json"
    proc = _run([_tool("ty"), "check", "--baseline", str(fresh), "--update-baseline"], ROOT)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    committed = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert _entries(json.loads(fresh.read_text(encoding="utf-8"))) == _entries(committed)


def test_every_baseline_file_may_not_be_edited_and_has_its_reason() -> None:
    doc = yaml.safe_load(REASONS.read_text(encoding="utf-8"))
    assert set(doc["reasons"]) == {"pinned", "protected"}
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline_problems(baseline, doc["files"], pinned_files()) == []
    assert _entries(baseline), "the baseline is not expected to be empty before M17"


def test_the_baseline_check_refuses_an_editable_file_and_a_wrong_reason() -> None:
    pinned = pinned_files()
    entry = [{"rule": "unsound-return", "startColumn": 1, "endColumn": 2, "lineCount": 1}]
    editable = {"files": {"src/mlops_factory/quick/request.py": entry}}
    assert any("may be edited" in p for p in baseline_problems(editable, {}, pinned))
    not_protected = {"files": {"src/mlops_factory/contracts/experiment_diff.py": entry}}
    assert any("may be edited" in p for p in baseline_problems(not_protected, {}, pinned))
    wrong = {"files": {"src/mlops_factory/control/db.py": entry}}
    assert any(
        "its path says ['protected']" in p
        for p in baseline_problems(wrong, {"src/mlops_factory/control/db.py": ["pinned"]}, pinned)
    )
    unlisted = {"files": {"src/mlops_factory/cases/nlp_demo/encoder.py": entry}}
    assert baseline_problems(unlisted, {}, pinned) == [
        "src/mlops_factory/cases/nlp_demo/encoder.py: in the baseline but not in the reasons"
    ]


def test_ruff_selects_the_annotation_rules_for_src_and_they_report_nothing() -> None:
    lint = _pyproject()["tool"]["ruff"]["lint"]
    assert set(ANNOTATION_RULES) <= set(lint["select"])
    assert "ANN401" not in lint["select"] and "ANN" not in lint["select"]
    assert lint["per-file-ignores"].get("!src/**") == ["ANN"], "the annotation rules cover src"
    proc = _run(
        [
            _tool("ruff"),
            "check",
            "--no-cache",
            "--output-format",
            "json",
            "--select",
            ",".join(ANNOTATION_RULES),
            "src",
        ],
        ROOT,
    )
    assert json.loads(proc.stdout) == [], proc.stdout[-4000:]
    assert proc.returncode == 0


def test_every_suppression_in_src_names_its_rule() -> None:
    bare = []
    for path in sorted(SRC.rglob("*.py")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"#\s*ty:\s*ignore(?!\[)", line) or re.search(r"#\s*type:\s*ignore(?!\[)", line):
                bare.append(f"{path.relative_to(ROOT)}:{n}")
    assert bare == []


# ======================================================================================================= S2

MYPY_ONLY_PROGRAM = """\
from pkg.m import path


def cross_eq(x: int) -> bool:
    return x == "a"


def cross_in(x: int) -> bool:
    return x in ["a", "b"]


def untyped(x, y=1):
    return x


def use() -> str:
    return path.sep
"""

TY_ONLY_PROGRAM = """\
import sqlite3
from typing import Literal

from pydantic import BaseModel


class M(BaseModel):
    k: Literal["a", "b"]


def possibly_unbound(c: bool) -> int:
    if c:
        y = 1
    return y


def literal_arg() -> M:
    return M(k="zzz")


def partly_any(row: sqlite3.Row | None) -> bool:
    return row is not None and row["v"] == "1"
"""

# mypy's output on the two programs, recorded on 2026-12-02 before I11 removed mypy (MYPY_VERSION):
# `mypy --config-file mypy.ini ex_mypy_only.py ex_ty_only.py` with MYPY_INI, exit 1, summary line dropped.
MYPY_VERSION = "mypy 2.4.1 (compiled: yes)"
MYPY_INI = "[mypy]\nstrict = True\npython_version = 3.12\nplugins = pydantic.mypy\n"
MYPY_RECORDED = """\
ex_mypy_only.py:1: error: Module "pkg.m" does not explicitly export attribute "path"  [attr-defined]
ex_mypy_only.py:5: error: Non-overlapping equality check (left operand type: "int", right operand type: \
"Literal['a']")  [comparison-overlap]
ex_mypy_only.py:9: error: Non-overlapping container check (element type: "int", container item type: "str")  \
[comparison-overlap]
ex_mypy_only.py:12: error: Function is missing a type annotation  [no-untyped-def]
"""

# What mypy strict catches and ty 1.0.0 does not: (what, line, mypy code, what covers it once mypy is gone).
TY_MISSES = (
    ("cross-type ==", 5, "comparison-overlap", None),
    ("cross-type in", 9, "comparison-overlap", None),
    ("missing annotations", 12, "no-untyped-def", "ruff ANN001/ANN2xx"),
    ("implicit re-export", 1, "attr-defined", None),
)
# What ty catches and mypy strict (with the pydantic plugin, as configured) does not: (what, line, ty rule).
MYPY_MISSES = (
    ("possibly unbound name", 14, "possibly-unresolved-reference"),
    ("wrong Literal argument of a pydantic model", 18, "invalid-argument-type"),
    ("return that is partly Any", 22, "unsound-return"),
)


@pytest.fixture(scope="module")
def examples(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """mypy's recorded findings and a live ty run, configured like the project, on the two programs:
    ({code: lines} of each)."""
    d = tmp_path_factory.mktemp("i10-examples")
    (d / "pkg").mkdir()
    (d / "pkg" / "__init__.py").write_text("")
    (d / "pkg" / "m.py").write_text("from os import path\n")
    (d / "ex_mypy_only.py").write_text(MYPY_ONLY_PROGRAM)
    (d / "ex_ty_only.py").write_text(TY_ONLY_PROGRAM)
    tool = _pyproject()["tool"]
    assert "mypy" not in tool, "mypy was removed in I11: its findings here are the record (MYPY_RECORDED)"
    rules = "".join(f'{rule} = "{level}"\n' for rule, level in tool["ty"]["rules"].items())
    (d / "ty.toml").write_text(
        f'[environment]\npython-version = "3.12"\npython = "{sys.prefix}"\n\n'
        f"[terminal]\nerror-on-warning = true\n\n[rules]\n{rules}"
    )
    files = ["ex_mypy_only.py", "ex_ty_only.py"]
    ty = _run([_tool("ty"), "check", "--config-file", "ty.toml", "--output-format", "concise", *files], d)
    by_mypy: dict[str, set[int]] = {}
    for m in re.finditer(r"^(ex_\w+)\.py:(\d+): error: .*\[([a-z-]+)\]$", MYPY_RECORDED, re.M):
        by_mypy.setdefault(f"{m.group(1)}:{m.group(3)}", set()).add(int(m.group(2)))
    by_ty: dict[str, set[int]] = {}
    for m in re.finditer(r"^(ex_\w+)\.py:(\d+):\d+: \w+\[([a-z-]+)\]", ty.stdout, re.M):
        by_ty.setdefault(f"{m.group(1)}:{m.group(3)}", set()).add(int(m.group(2)))
    assert by_mypy and by_ty, ty.stdout + ty.stderr
    return by_mypy, by_ty


def _lines(found: dict[str, set[int]], program: str) -> set[int]:
    return {n for key, lines in found.items() if key.startswith(program + ":") for n in lines}


@pytest.mark.parametrize(("what", "line", "code", "cover"), TY_MISSES, ids=[m[0] for m in TY_MISSES])
def test_mypy_strict_catches_what_ty_misses(
    examples: tuple[dict[str, set[int]], dict[str, set[int]]],
    what: str,
    line: int,
    code: str,
    cover: str | None,
) -> None:
    by_mypy, by_ty = examples
    assert line in by_mypy.get(f"ex_mypy_only:{code}", set()), f"mypy no longer reports {what}"
    assert line not in _lines(by_ty, "ex_mypy_only"), f"ty now reports {what}: update TY_MISSES (I11)"


@pytest.mark.parametrize(("what", "line", "rule"), MYPY_MISSES, ids=[m[0] for m in MYPY_MISSES])
def test_ty_catches_what_mypy_strict_misses(
    examples: tuple[dict[str, set[int]], dict[str, set[int]]], what: str, line: int, rule: str
) -> None:
    by_mypy, by_ty = examples
    assert line in by_ty.get(f"ex_ty_only:{rule}", set()), f"ty no longer reports {what}"
    assert line not in _lines(by_mypy, "ex_ty_only"), f"mypy now reports {what}: update MYPY_MISSES"


def test_the_programs_have_no_other_findings(
    examples: tuple[dict[str, set[int]], dict[str, set[int]]],
) -> None:
    by_mypy, by_ty = examples
    assert _lines(by_ty, "ex_mypy_only") == set()
    assert _lines(by_mypy, "ex_ty_only") == set()
    assert _lines(by_mypy, "ex_mypy_only") == {m[1] for m in TY_MISSES}
    assert _lines(by_ty, "ex_ty_only") == {m[1] for m in MYPY_MISSES}


def test_a_missing_annotation_is_caught_by_the_ruff_rules(tmp_path: Path) -> None:
    covered = [m for m in TY_MISSES if m[3] is not None]
    assert [m[0] for m in covered] == ["missing annotations"]
    program = tmp_path / "ex.py"
    program.write_text(MYPY_ONLY_PROGRAM)
    proc = _run(
        [
            _tool("ruff"),
            "check",
            "--no-cache",
            "--isolated",
            "--output-format",
            "json",
            "--select",
            ",".join(ANNOTATION_RULES),
            str(program),
        ],
        tmp_path,
    )
    found = sorted(
        (d["code"], d["location"]["row"], d["location"]["column"]) for d in json.loads(proc.stdout)
    )
    line = covered[0][1]
    assert found == [("ANN001", line, 13), ("ANN001", line, 16), ("ANN201", line, 5)], found


# ======================================================================================================= S3


def test_the_pinned_set_is_derived_from_the_pipelines_the_evaluator_and_the_cases() -> None:
    pinned = pinned_files()
    assert LOCK in pinned  # a code_dep of every stage
    for member in (
        "src/mlops_factory/pipelines/stage.py",  # a code_dep of every stage
        "src/mlops_factory/evaluation/metrics.py",  # an evaluator member and a train code_dep
        "src/mlops_factory/interfaces/evaluation.py",  # an evaluator member
        "src/mlops_factory/cases/vision_demo/runtime.py",  # cases/**
    ):
        assert member in pinned
    assert all((ROOT / p).is_file() for p in pinned)


def test_the_pinned_files_have_their_bytes_of_0735158() -> None:
    paths = sorted(pinned_files())
    assert pinned_mismatches(paths, lambda p: (ROOT / p).read_bytes()) == []


def test_the_lock_differs_from_0735158_only_by_the_accepted_change() -> None:
    golden = blobs_at(PINNED_AT, [LOCK])[LOCK]
    assert golden is not None and _sha(golden) == LOCK_SHA256_AT_0735158
    assert _sha((ROOT / LOCK).read_bytes()) == LOCK_SHA256, (
        "uv.lock changed: only the mypy -> ty migration (I10, I11), mcp (G15) and Linux arm64 (V09) were "
        "accepted; another "
        "change needs a "
        "human decision and the invalidation recorded"
    )
    assert pinned_mismatches([LOCK], lambda p: golden) == [
        f"{LOCK}: sha256 {LOCK_SHA256_AT_0735158} != {LOCK_SHA256} (the lock of the ty migration)"
    ]


def test_a_changed_pinned_file_is_reported() -> None:
    paths = sorted(pinned_files())
    target = "src/mlops_factory/evaluation/metrics.py"

    def read(p: str) -> bytes:
        data = (ROOT / p).read_bytes()
        return data + b"# a type comment\n" if p == target else data

    problems = pinned_mismatches(paths, read)
    assert len(problems) == 1 and problems[0].startswith(target + ": sha256 ")
    new_file = "src/mlops_factory/cases/new_file.py"
    unknown = pinned_mismatches(
        [*paths[:3], new_file], lambda p: b"" if p == new_file else (ROOT / p).read_bytes()
    )
    assert unknown == [f"{new_file}: not in 0735158 (a newly pinned file needs a human decision)"]
