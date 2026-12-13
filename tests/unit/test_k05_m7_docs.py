"""K05 (M7 documentation): the written record matches the facts it names.

K05-S1  ADR-0067..0071 have a result section, and the status of every task they name equals `tasks/<ID>.yaml`
        (done, or todo/未実施 for T07 and the record's own task K05); nothing todo is called implemented.
K05-S2  every `factory ...` / `make ...` command in the user documents and the M7 record resolves to a real
        command, subcommand and option of the Typer app, and the command tables carry a ◎/○/△ mark; a ◎ is
        backed by a test or an evidence record that really ran the command.
K05-S3  the "(plan, not implemented)" labels are gone from what is done and still stand on what is not.

The helpers are small pure functions so that the tests below can show they fail on a synthetic document
(mutation-style self-checks). Nothing here uses the network or starts a process.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
import typer
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"

ADRS = {
    "0067": DOC / "dev/adr/0067-m7-plan.md",
    "0068": DOC / "dev/adr/0068-temporal-orchestration.md",
    "0069": DOC / "dev/adr/0069-optuna-tuning.md",
    "0070": DOC / "dev/adr/0070-tabular-models-and-serving-backends.md",
    "0071": DOC / "dev/adr/0071-management-console.md",
}
M7_PLAN = DOC / "dev/plan/m7.md"
RESULTS = DOC / "dev/report/m7-results.md"
HANDOFF = DOC / "dev/handoff/2026-11-22.md"
HANDOFF_T07 = DOC / "dev/handoff/2026-11-23.md"  # written when T07 ran; absent while T07 is todo
DESIGN = {
    n: DOC / f"design/{n}.md"
    for n in ("15-orchestration-and-tuning", "16-serving-backends", "17-management-console")
}
README = ROOT / "README.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
GUIDES = [DOC / "user/guides/console.md", DOC / "user/guides/tuning.md", DOC / "user/runbooks/temporal.md"]
CASE_GUIDES = sorted((DOC / "user/guides/cases").glob("*.md"))
USER_DOCS = sorted((DOC / "user").rglob("*.md"))

# ---- which task each ADR reports on (the ADR's own scope) -------------------------------------------------
ADR_SCOPE: dict[str, set[str]] = {
    "0068": {"J01", "J02", "J03", "J04", "J05", "V04", "Q05"},
    "0069": {"N01", "N02", "N03"},
    "0070": {"M01", "M02", "M03", "V01", "V02", "V03", "V04", "C03"},
    "0071": {"H09", "Y01", "Y02", "Y03", "Y04", "Y05", "Y06", "Y07"},
}
# the record's own task and the regression: their documented state may be todo while the YAML is already done
# (the record is dated 2026-11-22, before K05 is verified and before T07 runs)
RECORD_TASKS = {"K05", "T07"}


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def task_status(task: str) -> str:
    doc = yaml.safe_load(text(ROOT / "tasks" / f"{task}.yaml"))
    return str(doc["status"])


def m7_tasks() -> list[str]:
    ids = re.findall(r"^## ([A-Z]\d{2}):", text(M7_PLAN), re.M)
    assert len(ids) == len(set(ids)) == 28, "m7.md must define the 28 M7 tasks"
    return ids


# --- statuses (S1) ---
STATUS_WORDS = (("done", "done"), ("todo", "todo"), ("未実施", "todo"))
ID = re.compile(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d)")


def _norm_status(cell: str) -> str | None:
    word = cell.replace("*", "").replace("`", "").strip()
    for prefix, state in STATUS_WORDS:
        if word.startswith(prefix):
            return state
    return None


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


@dataclass(frozen=True)
class Claim:
    task: str
    state: str  # "done" | "todo" (未実施 is todo)
    where: str


def claimed_statuses(doc_text: str, name: str = "doc") -> list[Claim]:
    """Every (task, state) the document states in a table row or in the m7.md per-task lines."""
    claims: list[Claim] = []
    section = ""
    for no, line in enumerate(doc_text.splitlines(), 1):
        head = re.match(r"^## ([A-Z]\d{2}):", line)
        if head:
            section = head.group(1)
        elif line.startswith("## "):
            section = ""
        where = f"{name}:{no}"
        if line.lstrip().startswith("|"):
            cells = _cells(line)
            if len(cells) >= 2:
                first = _norm_status(cells[0])
                if first is not None:  # | done（26件） | Z01、H09 | ...   (ADR-0067)
                    claims += [Claim(i, first, where) for i in ID.findall(cells[1])]
                    continue
                lead = ID.match(cells[0].replace("*", ""))
                if lead:  # | J01（...） | done |   or   | Z01 | title | done | evidence |
                    for cell in cells[1:]:
                        state = _norm_status(cell)
                        if state is not None:
                            claims.append(Claim(lead.group(1), state, where))
                            break
        elif section:
            m = re.search(rf"状態：`tasks/{section}\.yaml`が正本（2026-11-2[23]時点：([^）（]+)", line)
            if m and _norm_status(m.group(1)):
                claims.append(Claim(section, _norm_status(m.group(1)) or "", where))
            m = re.match(r"^- 結果（2026-11-2[23]）：([^。（]+)", line)
            if m and _norm_status(m.group(1)):
                claims.append(Claim(section, _norm_status(m.group(1)) or "", where))
    return claims


def status_problems(claims: Iterable[Claim], actual: Mapping[str, str]) -> list[str]:
    """Claims that disagree with the task definitions. K05/T07 may be documented as todo while done."""
    out = []
    for c in claims:
        yaml_state = actual[c.task]
        if c.task in RECORD_TASKS and c.state == "todo" and yaml_state in ("todo", "done"):
            continue
        if c.state != yaml_state:
            out.append(
                f"{c.where}: {c.task} is written as {c.state} but tasks/{c.task}.yaml says {yaml_state}"
            )
    return out


POSITIVE = ("実装済み", "完了", "通過", "通った", "passed")
NEGATING = (
    *("未実施", "未実行", "todo", "作成中", "整備中", "ない", "ません", "書けな"),
    *("書かな", "前に", "後に", "予定", "未"),
)


def overstated_lines(doc_text: str, todo_tasks: Iterable[str], name: str = "doc") -> list[str]:
    """Lines that name a todo task together with a positive word and nothing that negates it."""
    ids = set(todo_tasks)
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        named = ids & set(ID.findall(line))
        if not named:
            continue
        if any(w in line for w in POSITIVE) and not any(w in line for w in NEGATING):
            out.append(f"{name}:{no}: {sorted(named)} is called finished: {line.strip()[:100]}")
    return out


REGRESSION_PASSED = re.compile(r"(全件回帰|T07)[^。\n]{0,30}(通った|通過|passed|成功)")
OTHER_REGRESSIONS = ("T06", "M6", "T05", "M5")  # earlier milestones: their regressions did pass


def regression_passed_lines(doc_text: str, name: str = "doc") -> list[str]:
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        if any(w in line for w in OTHER_REGRESSIONS):
            continue
        if REGRESSION_PASSED.search(line) and not any(w in line for w in NEGATING):
            out.append(f"{name}:{no}: {line.strip()[:100]}")
    return out


# --- commands (S2) ---
@dataclass(frozen=True)
class Node:
    children: dict[str, Node]
    options: frozenset[str]

    @property
    def is_group(self) -> bool:
        return bool(self.children)


def _node(cmd: object) -> Node:
    subs = getattr(cmd, "commands", None)
    if subs:
        return Node({n: _node(c) for n, c in subs.items()}, frozenset())
    opts: set[str] = set()
    for p in getattr(cmd, "params", []):
        opts.update(o for o in getattr(p, "opts", []) if o.startswith("-"))
        opts.update(o for o in getattr(p, "secondary_opts", []) if o.startswith("-"))
    return Node({}, frozenset(opts))


def command_tree() -> Node:
    from mlops_factory.cli.main import app

    return _node(typer.main.get_command(app))


def make_targets() -> set[str]:
    return set(re.findall(r"^([A-Za-z0-9_-]+):", text(ROOT / "Makefile"), re.M))


def _placeholder(token: str) -> bool:
    bare = token.strip("[]()`.,;")
    return (
        not bare
        or bare[0] in "<{\"'|>&\\…"
        or bare.startswith("...")
        or "=" in bare
        or "*" in bare
        or (bare.isalpha() and bare.isupper())
    )


def _split_alternatives(tokens: list[str]) -> list[list[str]]:
    """`temporal start｜stop｜status` -> three token lists."""
    for i, tok in enumerate(tokens):
        if "｜" in tok or ("|" in tok and not tok.startswith("|")):
            return [
                alt
                for a in re.split("[｜|]", tok)
                for alt in _split_alternatives([*tokens[:i], a, *tokens[i + 1 :]])
            ]
    return [tokens]


def command_from_span(span: str) -> list[str] | None:
    """The tokens after `factory` when `span` is a factory invocation (`[uv run [--frozen]] factory ...`)."""
    tokens = span.split()
    if tokens[:2] == ["uv", "run"]:
        tokens = tokens[2:]
        if tokens and tokens[0] == "--frozen":
            tokens = tokens[1:]
    if not tokens or tokens[0] != "factory":
        return None
    return tokens[1:]


def resolve(tokens: list[str], tree: Node) -> list[str]:
    """Problems of one factory invocation (empty list: the command and its options exist)."""
    problems: list[str] = []
    node = tree
    path: list[str] = []
    for raw in tokens:
        if raw == "--help":
            return problems
        tok = raw.strip("`,;")
        if tok.startswith("[") and tok.endswith("]"):
            tok = tok[1:-1]
        if tok.startswith("--"):
            name = tok.split("=", 1)[0]
            if node.is_group:
                problems.append(f"option {name} before a subcommand of 'factory {' '.join(path)}'")
            elif name not in node.options:
                problems.append(f"'factory {' '.join(path)}' has no option {name}")
            continue
        if tok.startswith("-"):
            continue  # a short option or a negative number
        if _placeholder(tok):
            break
        if node.is_group:
            if tok not in node.children:
                problems.append(f"'factory {' '.join(path)}' has no subcommand {tok!r}")
                return problems
            node = node.children[tok]
            path.append(tok)
        # a positional argument of a leaf command: not checked
    return (
        problems  # a group named without a subcommand ("`factory tune` runs ...") is a mention, not an error
    )


FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
INLINE = re.compile(r"`([^`\n]+)`")


def spans_of(doc_text: str) -> list[tuple[int, str]]:
    """(line, code) for every fenced line and inline code span (comments after ` #` are cut)."""
    out: list[tuple[int, str]] = []
    fenced: set[int] = set()
    for m in FENCE.finditer(doc_text):
        start = doc_text.count("\n", 0, m.start(1)) + 1
        for i, line in enumerate(m.group(1).splitlines()):
            fenced.add(start + i)
            out.append((start + i, re.split(r"\s#\s|\s#$", line.strip().removeprefix("$ "))[0].strip()))
    for no, line in enumerate(doc_text.splitlines(), 1):
        if no in fenced or line.startswith("```"):
            continue
        out += [(no, m.group(1)) for m in INLINE.finditer(line)]
    return out


def command_problems(doc_text: str, name: str, tree: Node, targets: set[str]) -> list[str]:
    out: list[str] = []
    for no, span in spans_of(doc_text):
        parts = span.split()
        if parts[:1] == ["make"] and len(parts) > 1 and not _placeholder(parts[1]):
            if parts[1] not in targets:
                out.append(f"{name}:{no}: no make target {parts[1]!r}")
            continue
        tokens = command_from_span(span)
        if not tokens:
            continue
        for alt in _split_alternatives(tokens):
            out += [f"{name}:{no}: `{span[:80]}`: {p}" for p in resolve(alt, tree)]
    return out


def command_paths(doc_text: str, tree: Node, *, fenced_only: bool = False) -> set[tuple[str, ...]]:
    """The leaf command paths a document cites (alternatives expanded)."""
    paths: set[tuple[str, ...]] = set()
    source = (
        [(0, line) for m in FENCE.finditer(doc_text) for line in m.group(1).splitlines()]
        if fenced_only
        else spans_of(doc_text)
    )
    for _no, span in source:
        span = re.split(r"\s#\s|\s#$", span.strip().removeprefix("$ "))[0].strip() if fenced_only else span
        tokens = command_from_span(span)
        for alt in _split_alternatives(tokens or []):
            node, path = tree, []
            for tok in alt:
                if tok.startswith("-") or _placeholder(tok) or not node.is_group or tok not in node.children:
                    break
                node = node.children[tok]
                path.append(tok)
            if path and not node.is_group:
                paths.add(tuple(path))
    return paths


# ------------------------------------------------------------------------------------------------- marks
MARKS = "◎○△"
MARK_HEADERS = ("確認", "印", "結果")


def tables(doc_text: str) -> list[tuple[list[str], list[tuple[int, list[str]]]]]:
    """(header cells, [(line, cells)]) of every pipe table."""
    out: list[tuple[list[str], list[tuple[int, list[str]]]]] = []
    lines = doc_text.splitlines()
    i = 0
    while i < len(lines):
        if (
            lines[i].lstrip().startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1])
        ):
            header = _cells(lines[i])
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append((j + 1, _cells(lines[j])))
                j += 1
            out.append((header, rows))
            i = j
        else:
            i += 1
    return out


def mark_problems(doc_text: str, name: str, tree: Node, targets: set[str]) -> list[str]:
    """Rows of a table that has a mark column, which name a command and carry no ◎/○/△."""
    out = []
    for header, rows in tables(doc_text):
        col = next((k for k, h in enumerate(header) if any(w in h for w in MARK_HEADERS)), None)
        if col is None:
            continue
        for no, cells in rows:
            if len(cells) <= col:
                out.append(f"{name}:{no}: row has no cell in the mark column")
                continue
            cites = False
            for cell in cells[:col]:
                for m in INLINE.finditer(cell):
                    span = m.group(1)
                    cites = cites or command_from_span(span) is not None or span.split()[:1] == ["make"]
            if cites and not any(ch in cells[col] for ch in MARKS):
                out.append(f"{name}:{no}: command row without a ◎/○/△ mark: {cells[0][:60]}")
    return out


def section_between(doc_text: str, title_part: str) -> str:
    """The text of the `##` section whose heading contains `title_part` ('' when there is none)."""
    parts = re.split(r"^## ", doc_text, flags=re.M)
    for part in parts[1:]:
        if title_part in part.splitlines()[0]:
            return part
    return ""


def status_section_problems(doc_text: str, name: str, tree: Node) -> list[str]:
    """The 確認状況 section exists, every row carries a mark, and every cited command is covered by it."""
    section = section_between(doc_text, "確認状況")
    if not section:
        return [f"{name}: no 確認状況 section"]
    out = []
    rows = [row for _h, rs in tables(section) for row in rs]
    if not rows:
        out.append(f"{name}: the 確認状況 section has no table")
    for _no, cells in rows:
        if len(cells) < 2 or not (cells[1].startswith(tuple(MARKS)) or cells[1] == "—"):
            out.append(f"{name}: 確認状況 row without a mark in its second cell: {cells[0][:60]}")
    for path in sorted(command_paths(doc_text, tree, fenced_only=True)):
        if path[-1] not in section:
            out.append(f"{name}: {' '.join(path)} is cited but not covered by the 確認状況 section")
    return out


# a ◎ must be backed by something that really ran the command: (file, regex that must be in it)
# a `.json` entry is an evidence record: the command ran there with exit code 0
BACKING: dict[tuple[str, ...], tuple[str, str]] = {
    ("temporal", "start"): ("tests/integration/test_j01_temporal_runtime.py", r'\["start"'),
    ("temporal", "status"): ("tests/integration/test_j01_temporal_runtime.py", r'\["status"'),
    ("temporal", "stop"): ("tests/integration/test_j01_temporal_runtime.py", r'\["stop"'),
    ("temporal", "worker"): ("tests/integration/test_j03_pipeline_workflow.py", r'"worker", "--detach"'),
    ("temporal", "run"): ("tests/integration/test_j03_pipeline_workflow.py", r'"temporal", "run", "fixture"'),
    ("temporal", "reconcile"): (
        "tests/integration/test_j03_pipeline_workflow.py",
        r'"temporal", "reconcile"',
    ),
    ("reconcile",): ("tests/scenarios/test_q05_m7_failures.py", r'cli\("reconcile"'),
    ("temporal", "workflow", "status"): (
        "tests/integration/test_j03_pipeline_workflow.py",
        r'"temporal", "workflow", "status"',
    ),
    ("tune", "status"): ("tests/integration/test_n02_tuning_loop.py", r'_cli\(root, "status"'),
    ("tune", "records"): ("tests/integration/test_n02_tuning_loop.py", r'_cli\(root, "records"'),
    ("tune", "report"): ("tests/integration/test_n03_tuning_evidence.py", r"report_command\("),
    ("batch", "submit"): ("tests/integration/test_j05_batch_workflow.py", r'"submit"'),
    ("console", "serve"): ("tests/integration/test_y01_console_app.py", r'\["serve"'),
    ("console", "openapi"): ("tests/integration/test_y01_console_app.py", r'\["openapi"'),
    ("console-check",): ("tasks/evidence/Y07.json", "factory console-check"),
    ("console-e2e",): ("tasks/evidence/Y07.json", "factory console-e2e"),
}


def backing_problems(
    path: tuple[str, ...], backing: Mapping[tuple[str, ...], tuple[str, str]], root: Path
) -> list[str]:
    name = " ".join(path)
    if path not in backing:
        return [f"◎ for 'factory {name}' has no registered backing"]
    rel_file, pattern = backing[path]
    target = root / rel_file
    if not target.is_file():
        return [f"◎ for 'factory {name}': {rel_file} does not exist"]
    if rel_file.endswith(".json"):
        ran = [c for c in json.loads(text(target))["commands"] if c["name"] == pattern]
        return (
            []
            if ran and all(c["exit_code"] == 0 for c in ran)
            else [f"◎ for 'factory {name}': {rel_file} has no passing {pattern!r}"]
        )
    if not re.search(pattern, text(target)):
        return [f"◎ for 'factory {name}': {rel_file} never runs it ({pattern})"]
    return []


def circle_problems(
    doc_text: str, name: str, tree: Node, backing: Mapping[tuple[str, ...], tuple[str, str]], root: Path
) -> list[str]:
    """Rows whose mark cell starts with ◎ must have every command backed by a real run."""
    out = []
    for header, rows in tables(doc_text):
        col = next((k for k, h in enumerate(header) if any(w in h for w in MARK_HEADERS)), None)
        if col is None:
            continue
        for no, cells in rows:
            if len(cells) <= col or not cells[col].startswith("◎"):
                continue
            cited = {p for c in cells[:col] for p in command_paths(c, tree)}
            for path in sorted(cited):
                out += [f"{name}:{no}: {p}" for p in backing_problems(path, backing, root)]
    return out


# --- S1: the record ---
ALL_RECORD_DOCS = [*ADRS.values(), M7_PLAN, RESULTS, HANDOFF]


def test_every_m7_adr_has_a_result_section_dated_and_listing_its_tasks() -> None:
    actual = {t: task_status(t) for t in m7_tasks()}
    for number, path in ADRS.items():
        body = text(path)
        assert re.search(r"^## 結果（2026-11-22）", body, re.M), f"ADR-{number} has no 結果 section"
        result = body[body.index("## 結果（2026-11-22）") :]
        named = {c.task for c in claimed_statuses(result, rel(path))}
        want = set(actual) if number == "0067" else ADR_SCOPE[number]
        assert want <= named, f"ADR-{number} result does not state the status of {sorted(want - named)}"
        for section in ("実装した範囲", "測定した値"):
            assert section in result, f"ADR-{number} result has no {section}"
        assert any(w in result for w in ("限界", "未解決", "実装しなかった範囲")), f"ADR-{number}: no limits"
        assert "計画との違い" in result, f"ADR-{number}: the result does not say how it differs from the plan"


def test_task_statuses_written_in_the_record_equal_the_task_definitions() -> None:
    actual = {t: task_status(t) for t in m7_tasks()}
    problems: list[str] = []
    seen = 0
    for path in ALL_RECORD_DOCS:
        claims = claimed_statuses(text(path), rel(path))
        seen += len(claims)
        problems += status_problems(claims, actual)
    assert seen > 100, "the parser must really find the statuses"
    assert problems == []


def test_every_m7_task_is_stated_in_the_plan_and_the_results_table() -> None:
    actual = {t: task_status(t) for t in m7_tasks()}
    for path in (M7_PLAN, RESULTS):
        named = {c.task for c in claimed_statuses(text(path), rel(path))}
        assert set(actual) <= named, f"{rel(path)} misses {sorted(set(actual) - named)}"


def test_only_k05_and_t07_are_not_done_and_the_counts_in_the_record_follow() -> None:
    """The count of done tasks is derived from tasks/*.yaml, never written here.

    Only K05 and T07 may be unfinished. A count in the record must equal the number of done tasks now;
    a line dated 2026-11-22 (the first record) may instead give the count without K05 and T07, which is
    what was done then.
    """
    tasks = m7_tasks()
    not_done = {t for t in tasks if task_status(t) != "done"}
    assert not_done <= RECORD_TASKS, f"unexpected unfinished M7 tasks: {sorted(not_done - RECORD_TASKS)}"
    done_now = sum(task_status(t) == "done" for t in tasks)
    snapshot = sum(task_status(t) == "done" for t in tasks if t not in RECORD_TASKS)
    assert snapshot >= 26 and done_now >= snapshot, "the derived counts must be real"
    for path in [*ALL_RECORD_DOCS, README, DEVELOPMENT]:
        for no, line in enumerate(text(path).splitlines(), 1):
            allowed = {done_now} | ({snapshot} if "2026-11-22" in line else set())
            for n in re.findall(r"(\d+)\s*件(?:が|は)?\s*done", line):
                assert int(n) in allowed, f"{rel(path)}:{no} says {n} done, tasks/*.yaml say {done_now}"
            for n in re.findall(r"(\d+)\s*タスクのうち\s*\**(\d+)", line) + re.findall(
                r"(\d+)件のうち(\d+)件", line
            ):
                assert int(n[0]) == len(tasks) and int(n[1]) in allowed, f"{rel(path)}:{no}: {n}"


# What the record must say about T07 depends on the task's state, which changes with time:
#   todo  -> every document says T07 is not run and none says the regression passed (strict);
#   done  -> the evidence is a passing record, and the documents that report the current state say so
#            (the 2026-11-22 snapshot documents are dated and may still say "not run").
# The todo rule is unchanged: it is only relaxed by a passing evidence record for T07.
STALE_T07 = re.compile(r"T07[^\n。]{0,40}(未実施|まだ実行していない)|未実施[^\n。]{0,40}T07")
HISTORY_WORDS = ("前夜", "初版", "当時", "以前", "時点", "それまで", "前の")
T07_EXIT_CODE = re.compile(r"終了コード\s*[0-9]")
T07_FIRST_RUN = re.compile(r"1回目|一回目|最初の実行|失敗")
T07_SAYS_DONE = re.compile(r"T07[^\n]{0,120}(done|通った|通過|完了|終了コード\s*0)")


def stale_t07_lines(doc_text: str, name: str = "doc") -> list[str]:
    """Lines that still say T07 is not run, without a word that dates the statement."""
    return [
        f"{name}:{no}: {line.strip()[:100]}"
        for no, line in enumerate(doc_text.splitlines(), 1)
        if STALE_T07.search(line) and not any(w in line for w in HISTORY_WORDS)
    ]


def t07_problems(
    state: str,
    evidence: Mapping[str, object] | None,
    docs: Mapping[str, str],
    current: Iterable[str],
    brief: Iterable[str] = (),
    optional: Iterable[str] = (),
) -> list[str]:
    """Problems of the way `docs` (name -> text) talk about T07, given the state of tasks/T07.yaml.

    `optional` names documents that need not mention T07 (K11: the README's only statement of T07 sat in the
    section 現在の状態, which was removed on purpose and now points to MLOPS_FACTORY.md chapter 6). They are
    still checked like every document: if one does name T07, it must state the current status correctly and
    must not claim the regression passed while T07 is not done.
    """
    out: list[str] = []
    optional = set(optional)
    if state != "done":  # strict: the regression is not run, so nothing may say it passed or leave it out
        for name, body in docs.items():
            out += regression_passed_lines(body, name)
            if "T07" not in body:
                if name not in optional:
                    out.append(f"{name}: does not mention T07")
            elif not re.search(r"T07[^\n]{0,60}(未実施|まだ実行していない)|未実施[^\n]{0,60}T07", body):
                out.append(f"{name}: must say T07 is not run")
        for name, body in docs.items():
            if name.endswith(("m7-results.md", "plan/m7.md")) and "未実施" not in body:
                out.append(f"{name}: must say what is 未実施")
        return out
    # done: a passing evidence record, and the current documents report it
    if evidence is None:
        out.append("tasks/T07.yaml is done but tasks/evidence/T07.json does not exist")
    elif evidence.get("status") != "pass" or evidence.get("reasons"):
        out.append(
            f"tasks/evidence/T07.json is not a pass: {evidence.get('status')} {evidence.get('reasons')}"
        )
    for name in current:
        if name not in docs:
            out.append(f"{name}: the document that reports T07's result does not exist")
            continue
        body = docs[name]
        if "T07" not in body:
            out.append(f"{name}: does not mention T07")
            continue
        if not T07_SAYS_DONE.search(body):
            out.append(f"{name}: does not say that T07 is done")
        if not (T07_EXIT_CODE.search(body) or T07_FIRST_RUN.search(body)):
            out.append(f"{name}: names neither the exit code nor the first (failed) run of T07")
        out += [f"{x} still says T07 is not run" for x in stale_t07_lines(body, name)]
    for name in (*brief, *sorted(optional)):  # documents that only state the current status
        if name not in docs:
            out.append(f"{name}: the document does not exist")
        elif "T07" not in docs[name]:
            if name not in optional:
                out.append(f"{name}: does not mention T07")
        else:
            if not T07_SAYS_DONE.search(docs[name]):
                out.append(f"{name}: does not say that T07 is done")
            out += [f"{x} still says T07 is not run" for x in stale_t07_lines(docs[name], name)]
    return out


def t07_docs() -> dict[str, str]:
    paths = [*ADRS.values(), M7_PLAN, RESULTS, HANDOFF, README, DEVELOPMENT]
    if HANDOFF_T07.is_file():
        paths.append(HANDOFF_T07)
    return {rel(p): text(p) for p in paths}


def t07_evidence() -> dict[str, object] | None:
    path = ROOT / "tasks/evidence/T07.json"
    return json.loads(text(path)) if path.is_file() else None


def t07_record_problems() -> list[str]:
    brief = [rel(p) for p in (*ADRS.values(), M7_PLAN, DEVELOPMENT)]
    return t07_problems(
        task_status("T07"),
        t07_evidence(),
        t07_docs(),
        (rel(RESULTS), rel(HANDOFF_T07)),
        brief,
        optional=[rel(README)],
    )


def test_t07_is_stated_as_not_run_and_no_document_says_the_regression_passed() -> None:
    """todo: strict (not run, never passed). done: passing evidence and the current documents report it."""
    assert t07_record_problems() == []


def todo_overstatement_problems(
    todo: Iterable[str], docs: Mapping[str, str], adr_status: Mapping[str, str]
) -> list[str]:
    """A todo task must not be called implemented/finished; the ADR status line says what is partial."""
    todo = list(todo)
    out: list[str] = []
    for name, body in docs.items():
        out += overstated_lines(body, todo, name)
    for name, status in adr_status.items():
        if "T07" in todo and not ("一部" in status and "T07" in status and "未実施" in status):
            out.append(f"{name}: the status line must say 一部 and that T07 is 未実施: {status}")
        if "T07" not in todo and not ("一部" in status and "T07" in status):
            out.append(f"{name}: the status line must say 一部 and name T07: {status}")
    return out


def test_nothing_that_is_todo_is_called_implemented_or_finished() -> None:
    todo = [t for t in m7_tasks() if task_status(t) != "done"]  # may be empty once everything is done
    paths = (*ADRS.values(), M7_PLAN, RESULTS, HANDOFF, README, DEVELOPMENT, *DESIGN.values(), *GUIDES)
    if HANDOFF_T07.is_file():
        paths = (*paths, HANDOFF_T07)
    adr_status = {
        rel(path): next(line for line in text(path).splitlines() if line.startswith("- 状態："))
        for path in ADRS.values()
    }
    assert todo_overstatement_problems(todo, {rel(p): text(p) for p in paths}, adr_status) == []


def test_the_record_does_not_claim_an_acceptance_evaluation_was_run() -> None:
    claim = re.compile(r"受入(評価)?を(実行|実施)(した|しました|済み)")
    for path in (*ALL_RECORD_DOCS, README, DEVELOPMENT, *DESIGN.values(), *USER_DOCS):
        for no, line in enumerate(text(path).splitlines(), 1):
            if claim.search(line) and not any(w in line for w in ("ない", "ません", "未", "しない")):
                pytest.fail(f"{rel(path)}:{no}: {line.strip()[:100]}")
    for path in (RESULTS, M7_PLAN, README):
        assert re.search(
            r"(受入評価|受入データ)[^。\n]{0,30}(実行していない|実行していません|読んでいない|実行しない)|新しい受入評価[をは]実行していない",
            text(path),
        )


def test_the_numbers_in_the_results_equal_the_evidence_and_the_measured_record() -> None:
    results = text(RESULTS)
    checked = 0
    for line in results.splitlines():
        m = re.match(r"\| ([A-Z]\d{2}) \|.*\| done \| pass、(.*?) \|", line)
        if not m:
            continue
        evidence = json.loads(text(ROOT / "tasks/evidence" / f"{m.group(1)}.json"))
        assert evidence["status"] == "pass" and evidence["reasons"] == []
        got = {s["id"]: (s["tests_passed"], s["tests_matched"]) for s in evidence["scenarios"]}
        for mm in re.finditer(r"S(\d)(?:〜S(\d))?\s*(?:各)?(\d+)/(\d+)", m.group(2)):
            for i in range(int(mm.group(1)), int(mm.group(2) or mm.group(1)) + 1):
                assert got[f"{m.group(1)}-S{i}"] == (int(mm.group(3)), int(mm.group(4))), line
                checked += 1
        if "console-check" in m.group(2):
            names = {c["name"]: c["exit_code"] for c in evidence["commands"]}
            assert names.get("factory console-check") == 0, line
        if "console-e2e" in m.group(2):
            assert {c["name"]: c["exit_code"] for c in evidence["commands"]}.get("factory console-e2e") == 0
    assert checked >= 70
    record = json.loads(text(ROOT / "tests/scenarios/q05-record/m7-resources.json"))
    mib = 1024 * 1024
    assert f"{record['sum_of_peaks_bytes'] / mib:.1f}" == "883.2" and "883.2" in results
    assert f"{record['concurrent_peak_bytes'] / mib:.1f}" == "767.1" and "767.1" in results
    assert (
        f"{100 * record['sum_of_peaks_bytes'] / record['target_bytes']:.1f}" == "43.1" and "43.1" in results
    )
    assert record["verdict"] == "partial_not_all_measured" and record["over_target"] is False
    for name, shown in (
        ("temporal_server", "144.1"),
        ("pipeline_worker", "246.2"),
        ("console", "236.1"),
        ("serving_worker", "256.8"),
    ):
        assert f"{record['components'][name]['peak_rss_bytes'] / mib:.1f}" == shown and shown in results


def test_the_caveats_are_all_in_the_results_and_not_softened() -> None:
    results = text(RESULTS)
    must = {
        "M5 candidates are pinned to code": ["candidate_code_changed", "M5の候補はcodeに固定"],
        "J04 differences": ["超集合", "再訓練", "基準は再生成できない", "per-code run cache"],
        "candidate.v2 provenance": ["fraudとforecastのbooster候補だけ", "candidate.v1"],
        "contract_digests": ["contract_digests", "experiment.yaml", "v1"],
        "stale audit exception": ["audit-exceptions.yaml", "diskcache", "2027-02-14"],
        "stale DVC text": ["ADR-0013", "03-stack.md", "CLAUDE.md"],
        "N02": ["case_not_supported", "study_cap", "RSS上限"],
        "N03": ["request idとrun id", "再学習はしない"],
        "Y05 running is the ledger": ["台帳の記録に基づく", "liveness"],
        "Y07 browser": ["chromium r1254", "Playwright 1.65.0", "macOS arm64"],
        "resources are partial": ["MLflow・router・supervisor", "未測定", "和"],
        "not run": ["T07", "未実施", "新しい受入評価を実行していない"],
        "x86_64 and MPS": ["x86_64", "MPS"],
    }
    for what, words in must.items():
        for word in words:
            assert word in results, f"m7-results lost the caveat '{what}': {word!r}"
    for n in range(1, 12):
        assert re.search(rf"^\| F{n} \|", results, re.M), f"finding F{n} is not in the results table"
    handoff = text(HANDOFF)
    for word in ("candidate_code_changed", "contract_digests", "audit-exceptions", "ADR-0013", "T07"):
        assert word in handoff, f"the hand-off lost {word}"
    t07_done = task_status("T07") == "done"
    for word in ("candidate_code_changed", "ADR-0013", "T07", "未実施"):
        assert word in text(DEVELOPMENT), f"DEVELOPMENT.md lost {word}"  # 未実施 also covers human review
    for number in ("0067", "0068", "0069", "0070", "0071"):
        body = text(ADRS[number])
        # todo: the ADR says T07 is 未実施. done: it names the date of the pass and keeps the dated history
        assert "T07" in body and ("2026-11-23" in body and "通過" in body if t07_done else "未実施" in body)
        assert not t07_done or "未実施" in body, f"ADR-{number} lost the history line of the first record"
    adr67 = text(ADRS["0067"])
    for word in ("candidate_code_changed", "883.2", "MLflow・router・supervisor", "serving framework"):
        assert word in adr67


def test_the_findings_and_the_measured_numbers_match_the_source_reports() -> None:
    results = text(RESULTS)
    spike = text(DOC / "dev/report/m7-spike.md")
    equivalence = text(DOC / "dev/report/m7-j04-equivalence.md")
    selection = text(DOC / "dev/report/m7-serving-selection.md")
    for number in ("118.5", "121.4", "6.92", "9375744", "0.17"):
        assert number in spike
    assert "9,375,744" in results and "118.5〜121.4" in results and "6.92" in results
    rows = re.findall(r"^\| \w+ \| (\d+) \| (\d+) \|", equivalence, re.M)
    assert sum(int(a) for a, _ in rows) == 132 and sum(int(b) for _, b in rows) == 56
    assert "計132件" in results and "56件" in results
    for value in ("0.033", "0.023", "1.0e-07", "1.8e-07", "2.1e-07", "2.2e-07", "3.8e-07"):
        assert value in selection, value
    for value in ("1.0e-07", "3.8e-07"):
        assert value in results, f"the ONNX parity range in the results must reach {value}"
    assert "1e-07〜2e-07" not in results


# --- S2: the commands ---
RECORD_AND_USER_DOCS = [README, DEVELOPMENT, *USER_DOCS, M7_PLAN, RESULTS, HANDOFF, *DESIGN.values()]


@pytest.fixture(scope="module")
def tree() -> Node:
    return command_tree()


def test_the_app_has_the_m7_commands_the_documents_describe(tree: Node) -> None:
    for path in (
        ("temporal", "start"), ("temporal", "stop"), ("temporal", "status"), ("temporal", "worker"),
        ("temporal", "run"), ("temporal", "reconcile"), ("temporal", "workflow", "status"),
        ("temporal", "workflow", "cancel"), ("pipeline", "run"), ("tune", "run"), ("tune", "status"),
        ("tune", "records"), ("tune", "report"), ("batch", "submit"), ("console", "serve"),
        ("console", "openapi"), ("console-check",), ("console-e2e",), ("permit", "verify"),
    ):  # fmt: skip
        node = tree
        for part in path:
            assert part in node.children, f"factory {' '.join(path)} does not exist"
            node = node.children[part]
    assert "status" not in tree.children["pipeline"].children, (
        "the documents must not promise pipeline status"
    )
    assert "cancel" not in tree.children["pipeline"].children
    assert "--case" in tree.children["pipeline"].children["run"].options


@pytest.mark.parametrize("path", RECORD_AND_USER_DOCS, ids=rel)
def test_every_factory_and_make_command_in_the_documents_exists(path: Path, tree: Node) -> None:
    assert command_problems(text(path), rel(path), tree, make_targets()) == []


def test_the_commands_are_really_found(tree: Node) -> None:
    """The extraction is not vacuous: the user documents cite many commands, the M7 ones among them."""
    cited: set[tuple[str, ...]] = set()
    for path in (README, *USER_DOCS):
        cited |= command_paths(text(path), tree)
    assert len(cited) >= 40
    for path in (
        ("temporal", "start"),
        ("tune", "report"),
        ("console", "serve"),
        ("pipeline", "run"),
        ("console-check",),
    ):
        assert path in cited, path
    assert "pipeline run --case all" not in " ".join(text(README).split())
    assert "--case all" not in text(DOC / "user/runbooks/temporal.md").replace(
        "`--case all` は使えません", ""
    )


@pytest.mark.parametrize("path", [README, *GUIDES], ids=rel)
def test_every_command_row_with_a_mark_column_carries_a_mark(path: Path, tree: Node) -> None:
    assert mark_problems(text(path), rel(path), tree, make_targets()) == []


@pytest.mark.parametrize("path", GUIDES, ids=rel)
def test_the_m7_guides_have_a_status_section_that_covers_every_command(path: Path, tree: Node) -> None:
    assert status_section_problems(text(path), rel(path), tree) == []
    assert "◎ 実行、○ 記録、△ 記述" in text(path)


@pytest.mark.parametrize("path", CASE_GUIDES, ids=rel)
def test_the_case_guides_mark_every_row_of_their_status_table(path: Path, tree: Node) -> None:
    body = text(path)
    if path.name == "README.md":
        for mark in MARKS:
            assert mark in body
        return
    section = section_between(body, "確認状況")
    assert section, f"{rel(path)} has no 確認状況 section"
    rows = [row for _h, rs in tables(section) for row in rs]
    assert len(rows) >= 5
    for no, cells in rows:
        assert cells[1].startswith(tuple(MARKS)), f"{rel(path)}:{no}: {cells[:2]}"


def test_a_circle_in_the_readme_is_backed_by_a_test_or_an_evidence_record(tree: Node) -> None:
    body = text(README)
    assert circle_problems(body, "README.md", tree, BACKING, ROOT) == []
    circled = [
        (no, cells)
        for header, rows in tables(body)
        if any("確認" in h for h in header)
        for no, cells in rows
        if cells[-1].startswith("◎")
    ]
    assert len(circled) >= 8
    for guide in GUIDES:
        assert circle_problems(text(guide), rel(guide), tree, BACKING, ROOT) == []


def test_the_user_documents_do_not_depend_on_the_development_documents_for_the_m7_steps() -> None:
    for path in GUIDES:
        for target in re.findall(r"\]\(([^)#\s]+)", text(path)):
            resolved = (path.parent / target).resolve()
            assert "docs/dev" not in str(resolved), f"{rel(path)} requires reading {target}"


# --- S3: the plan labels ---
LABELS = (
    "（計画・未実装）",
    "計画中（未実装）",
    "計画中(未実装)",
    "M7の計画（未実装）",
    "M7で加わるprocess（計画・未実装）",
)


def label_problems(doc_text: str, name: str) -> list[str]:
    return [
        f"{name}:{no}: {label}"
        for no, line in enumerate(doc_text.splitlines(), 1)
        for label in LABELS
        if label in line
    ]


def test_the_plan_labels_are_gone_from_what_is_done() -> None:
    problems: list[str] = []
    for path in (*DESIGN.values(), M7_PLAN, *ADRS.values(), README):
        problems += label_problems(text(path), rel(path))
    assert problems == []
    for name, path in DESIGN.items():
        head = text(path).splitlines()[2]
        assert "2026-11-22時点で実装済み" in head, f"{name}: the note must say implemented"
        ids = set(re.findall(r"[A-Z]\d{2}", head))
        assert ids and all(task_status(i) == "done" for i in ids), f"{name}: {sorted(ids)} must all be done"


def test_what_is_not_implemented_still_says_so() -> None:
    adr = text(ADRS["0069"])
    nine = next(line for line in adr.splitlines() if line.startswith("9. "))
    ten = next(line for line in adr.splitlines() if line.startswith("10. "))
    assert "未実装" in nine and "case_not_supported" in nine
    assert "未実装" in ten
    for path in (*DESIGN.values(), RESULTS):
        assert "未実装" in text(path) or "実装しなかった" in text(path), rel(path)
    design15, design16 = text(DESIGN["15-orchestration-and-tuning"]), text(DESIGN["16-serving-backends"])
    assert "探索の対象はanomaly_demoとforecast_demoだけ" in design15 and "並列trialは無い" in design15
    assert "TF-IDF" in design16 and "legacy" in design16 and "serving frameworkは採らない" in design16
    for body in (text(README), text(RESULTS)):
        assert "anomaly" in body and "forecast" in body and "case_not_supported" in text(RESULTS)
    assert "fraud_demo と forecast_demo" in text(
        README
    ) and "XGBoost・LightGBM の候補は `fraud_demo` と `forecast_demo` だけ" in text(README)
    plan = text(M7_PLAN)
    t07 = plan[plan.index("## T07:") :]
    assert ("2026-11-23" in t07 and "通過" in t07) if task_status("T07") == "done" else "未実施" in t07
    k05 = plan[plan.index("## K05:") : plan.index("## T07:")]
    assert "todo" in k05 or "done" in k05


def test_the_documents_outside_the_claim_that_still_describe_the_plan_are_named_in_the_record() -> None:
    """CLAUDE.md, ADR-0013 and 03-stack still describe DVC; K05 cannot edit them, so the record names them."""
    for path in (RESULTS, HANDOFF, DEVELOPMENT):
        body = text(path)
        assert "ADR-0013" in body and "03-stack.md" in body and "CLAUDE.md" in body, rel(path)


# --- mutation-style self-checks of the helpers ---
ACTUAL = {"Z01": "done", "T07": "todo", "K05": "todo"}


def test_selfcheck_a_task_written_with_the_wrong_status_is_found() -> None:
    wrong_row = "| Z01 | spike | todo | evidence |\n"
    assert status_problems(claimed_statuses(wrong_row), ACTUAL), "done task written as todo"
    assert status_problems(claimed_statuses("| T07 | regression | done | x |"), ACTUAL), (
        "todo task written as done"
    )
    assert status_problems(claimed_statuses("| done（1件） | Z01、T07 |"), ACTUAL), "multi-ID row"
    plan = "## Z01: spike\n\n- 依存：K04。状態：`tasks/Z01.yaml`が正本（2026-11-22時点：todo）。\n"
    assert status_problems(claimed_statuses(plan), ACTUAL)
    plan = "## Z01: spike\n\n- 結果（2026-11-22）：todo。\n"
    assert status_problems(claimed_statuses(plan), ACTUAL)
    good = "| Z01 | spike | done | x |\n| T07 | r | **未実施** | |\n| K05 | k | todo（作成中） | |\n"
    assert status_problems(claimed_statuses(good), ACTUAL) == []
    assert len(claimed_statuses(good)) == 3
    assert status_problems(claimed_statuses("| K05 | k | todo（作成中） | |"), {"K05": "done"}) == []


def test_selfcheck_implemented_for_a_todo_task_is_found() -> None:
    bad = "T07（全件回帰）は完了した。\n"
    assert overstated_lines(bad, ["T07"])
    assert overstated_lines("状態：実装済み。K05の整備は完了。", ["K05"])
    assert overstated_lines("T07は未実施。\nT07の後に編集すると再実行。", ["T07"]) == []
    assert overstated_lines("Z01は完了。", ["T07"]) == [], "only the todo tasks are checked"
    assert regression_passed_lines("全件回帰が通過した。")
    assert regression_passed_lines("M7の全件回帰が通った。")
    assert regression_passed_lines("全件回帰が通ったとは書けない。") == []
    assert regression_passed_lines("T07は未実施で、通過していない。") == []


def test_selfcheck_a_command_that_does_not_exist_is_found(tree: Node) -> None:
    targets = make_targets()
    assert command_problems("`uv run factory pipeline status`", "x", tree, targets)
    assert command_problems("`uv run factory nonexistent run`", "x", tree, targets)
    assert command_problems("`uv run factory tune run anomaly --no-such-flag`", "x", tree, targets)
    assert command_problems("`uv run factory temporal start｜stop｜restart`", "x", tree, targets)
    assert command_problems(
        "```bash\nuv run factory console serve --nope   # comment\n```", "x", tree, targets
    )
    assert command_problems("`make no-such-target`", "x", tree, targets)
    assert command_problems("`uv run factory temporal frobnicate`", "x", tree, targets)
    assert command_problems("`uv run factory temporal --port 1`", "x", tree, targets), (
        "options belong to a leaf"
    )
    assert command_problems("`factory temporal` and `factory tune ...`", "x", tree, targets) == []
    assert command_problems(
        "`factory mlflow start|status|stop` `factory mlflow start|nope`", "x", tree, targets
    )
    ok = (
        "`uv run factory tune run <case> --request <id>` "
        "`uv run --frozen factory temporal start｜stop｜status`"
    )
    assert command_problems(ok, "x", tree, targets) == []
    assert (
        command_problems(
            "```\nmake console-check\nuv run factory console serve --port 8310  # c\n```", "x", tree, targets
        )
        == []
    )
    assert command_problems("`npx playwright install chromium` and `factory` alone", "x", tree, targets) == []


def test_selfcheck_a_command_row_without_a_mark_is_found(tree: Node) -> None:
    targets = make_targets()
    table = "| 目的 | コマンド | 確認 |\n|---|---|---|\n| 起動 | `uv run factory console serve` | |\n"
    assert mark_problems(table, "x", tree, targets)
    assert mark_problems(table.replace("| |", "| ◎ 実行 |"), "x", tree, targets) == []
    prose = "| 目的 | 内容 | 確認 |\n|---|---|---|\n| 説明 | 文章だけ | |\n"
    assert mark_problems(prose, "x", tree, targets) == [], "a row without a command needs no mark"
    guide = (
        "## 手順\n\n```bash\nuv run factory tune run anomaly --request r\n```\n\n"
        "## 確認状況\n\n| 手順 | 印 | 根拠 |\n|---|---|---|\n| `tune status` | ◎ | x |\n"
    )
    assert status_section_problems(guide, "x", tree), (
        "tune run is cited but not covered; also a missing mark is caught"
    )
    covered = guide.replace("`tune status`", "`tune run`")
    assert status_section_problems(covered, "x", tree) == []
    assert status_section_problems(covered.replace("| ◎ |", "| |"), "x", tree)
    assert status_section_problems("## 手順\n\nno section\n", "x", tree)


def test_selfcheck_a_circle_without_a_backing_run_is_found(tree: Node) -> None:
    table = (
        "| 目的 | コマンド | 確認 |\n|---|---|---|\n| 探索 | `uv run factory tune run anomaly` | ◎ 実行 |\n"
    )
    assert circle_problems(table, "x", tree, BACKING, ROOT), (
        "tune run is not backed (it is a ◎ only for status, report)"
    )
    ok = table.replace("tune run anomaly", "tune status")
    assert circle_problems(ok, "x", tree, BACKING, ROOT) == []
    lie = {
        ("tune", "status"): ("tests/integration/test_n02_tuning_loop.py", r"this text is nowhere in the test")
    }
    assert circle_problems(ok, "x", tree, lie, ROOT)
    missing = {("tune", "status"): ("tests/integration/test_no_such_file.py", r"x")}
    assert circle_problems(ok, "x", tree, missing, ROOT)
    failing = {("console-check",): ("tasks/evidence/Y07.json", "factory console-nonexistent")}
    row = "| 検査 | `uv run factory console-check` | ◎ |\n"
    assert circle_problems(table.split("\n")[0] + "\n|---|---|---|\n" + row, "x", tree, failing, ROOT)
    assert (
        circle_problems(
            "| a | b | 確認 |\n|---|---|---|\n| x | `uv run factory tune run a` | △ 記述 |\n",
            "x",
            tree,
            BACKING,
            ROOT,
        )
        == []
    )


def test_selfcheck_a_plan_label_on_a_done_feature_is_found() -> None:
    assert label_problems("## 構成\n\nM7の計画（未実装）：Temporal。\n", "x")
    assert label_problems("**M7で加わるprocess（計画・未実装）**", "x")
    assert label_problems("実装済み。未実装の範囲は末尾。", "x") == []


GOOD_EVIDENCE = {"status": "pass", "reasons": []}


def test_selfcheck_t07_todo_branch_is_strict_and_done_branch_requires_the_record() -> None:
    not_run = {"a.md": "T07は未実施。", "b.md": "全件回帰（T07）はまだ実行していない。"}
    assert t07_problems("todo", None, not_run, ["b.md"]) == []
    assert t07_problems("todo", None, {"a.md": "全件回帰が通った。T07"}, [])  # says it passed
    assert t07_problems("todo", None, {"a.md": "T07の記述が無い文書の代わりに"}, [])  # does not say not run
    assert t07_problems("todo", None, {"a.md": "回帰の話だけ"}, []), "no mention of T07"
    assert t07_problems("in_progress", None, {"a.md": "T07は通過した"}, []), "only done relaxes the rule"
    assert (
        t07_problems(
            "todo", None, {"docs/dev/report/m7-results.md": "T07は未実施だが他は", "x.md": "T07は未実施"}, []
        )
        == []
    )
    assert t07_problems("todo", None, {"docs/dev/report/m7-results.md": "T07 のみ"}, [])
    ok = "T07（全件回帰）は通過した。1回目は失敗、2回目は終了コード0。"
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": ok}, ["r.md"]) == []
    assert t07_problems("done", None, {"r.md": ok}, ["r.md"]), "done without evidence"
    assert t07_problems("done", {"status": "fail", "reasons": ["x"]}, {"r.md": ok}, ["r.md"])
    assert t07_problems("done", GOOD_EVIDENCE, {}, ["r.md"]), "the reporting document is missing"
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": "T07は未実施。"}, ["r.md"]), "stale: not run"
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": ok + "\nT07は未実施。"}, ["r.md"]), "stale line"
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": ok + "\n前夜はT07が未実施だった。"}, ["r.md"]) == []
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": "T07は完了した。"}, ["r.md"]), (
        "no exit code or first run"
    )
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": "全件回帰の話"}, ["r.md"]), "T07 not mentioned"
    # a snapshot document that is not current may still say it was not run
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": ok, "old.md": "T07は未実施。"}, ["r.md"]) == []


def test_selfcheck_brief_documents_must_say_t07_is_done_and_nothing_stale() -> None:
    ok = "T07は2026-11-23に通過した。"
    docs = {"r.md": "T07は通過した。1回目は失敗。", "a.md": ok, "b.md": "前夜はT07が未実施だった。" + ok}
    assert t07_problems("done", GOOD_EVIDENCE, docs, ["r.md"], ["a.md", "b.md"]) == []
    assert t07_problems("done", GOOD_EVIDENCE, {**docs, "a.md": "T07は未実施。"}, ["r.md"], ["a.md"])
    assert t07_problems("done", GOOD_EVIDENCE, {**docs, "a.md": "回帰の話"}, ["r.md"], ["a.md"])
    assert t07_problems("done", GOOD_EVIDENCE, {**docs, "a.md": "T07の話だけ"}, ["r.md"], ["a.md"])
    assert t07_problems("done", GOOD_EVIDENCE, docs, ["r.md"], ["missing.md"])
    assert t07_problems("todo", None, {"a.md": "T07は未実施。"}, [], ["a.md"]) == [], "brief is for done only"


def test_selfcheck_optional_documents_need_not_name_t07_but_are_still_checked() -> None:
    """K11: an optional document (the README) may be silent about T07, never wrong about it."""
    ok = "T07は2026-11-23に通過した。"
    docs = {"r.md": "T07は通過した。1回目は失敗。", "readme.md": "回帰の話だけ"}
    assert t07_problems("done", GOOD_EVIDENCE, docs, ["r.md"], [], ["readme.md"]) == []
    assert t07_problems("done", GOOD_EVIDENCE, docs, ["r.md"], ["readme.md"]), (
        "a brief document must name T07"
    )
    assert t07_problems("done", GOOD_EVIDENCE, {**docs, "readme.md": ok}, ["r.md"], [], ["readme.md"]) == []
    stale = {**docs, "readme.md": "T07は未実施。"}
    assert t07_problems("done", GOOD_EVIDENCE, stale, ["r.md"], [], ["readme.md"]), "stale statement"
    assert t07_problems(
        "done", GOOD_EVIDENCE, {**docs, "readme.md": "T07の話だけ"}, ["r.md"], [], ["readme.md"]
    )
    assert t07_problems("done", GOOD_EVIDENCE, {"r.md": docs["r.md"]}, ["r.md"], [], ["readme.md"]), "missing"
    assert t07_problems("todo", None, {"readme.md": "回帰の話だけ"}, [], [], ["readme.md"]) == []
    assert t07_problems("todo", None, {"readme.md": "全件回帰が通った。T07"}, [], [], ["readme.md"])
    assert t07_problems("todo", None, {"readme.md": "T07の話だけ"}, [], [], ["readme.md"]), "says not run"
    assert t07_problems("todo", None, {"a.md": "回帰の話だけ"}, [], [], ["readme.md"]), "others are required"


def test_selfcheck_todo_overstatement_is_general_over_the_todo_set() -> None:
    status = {"adr": "- 状態：実装済み（一部）。一部のtask。T07は未実施"}
    assert (
        todo_overstatement_problems([], {"d": "K05は完了。T07も完了。"}, {"adr": "- 状態：一部。T07は完了"})
        == []
    )
    assert todo_overstatement_problems(["T07"], {"d": "T07は完了した。"}, status)
    assert todo_overstatement_problems(["T07"], {"d": "T07は未実施。"}, status) == []
    assert todo_overstatement_problems(["T07"], {"d": "x"}, {"adr": "- 状態：実装済み（一部）。T07"})
    assert todo_overstatement_problems(["K05"], {"d": "K05は実装済み。"}, {"adr": "- 状態：一部。T07"})
    assert (
        todo_overstatement_problems(["K05", "N01"], {"d": "N01は未実施。"}, {"adr": "- 状態：一部。T07"})
        == []
    )


def test_the_todo_branch_really_applies_when_t07_is_todo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `task_status` say T07 is todo: the strict rule must then reject the real, already-updated records
    (they say T07 passed), and the todo overstatement check must name T07 as todo."""
    import sys

    module = sys.modules[__name__]
    real = task_status
    monkeypatch.setattr(module, "task_status", lambda t: "todo" if t == "T07" else real(t))
    problems = t07_record_problems()
    assert problems, "with T07 todo, documents that say it passed must be rejected"
    assert any("m7-results.md" in p for p in problems)
    todo = [t for t in m7_tasks() if task_status(t) != "done"]
    assert todo == ["T07"]
    status_lines = {
        "x": next(line for line in text(ADRS["0067"]).splitlines() if line.startswith("- 状態："))
    }
    assert todo_overstatement_problems(todo, {"r": text(RESULTS)}, status_lines), (
        "T07 todo: RESULTS says it is done, which the todo rule must reject"
    )


def console_screens() -> tuple[str, ...]:
    """The English labels of the console's navigation, in order, DERIVED from the one declaration of the
    screens (`console/src/screens.json`, I08; I09 replaced the hand-written list of 18 labels that every new
    screen had to edit). A view added, removed, renamed or moved changes the declaration, and the guide must
    follow it (`screen_name_problems`)."""
    from mlops_factory.console import screens

    return tuple(s.label["en"] for s in screens.load(screens.disk_reader(ROOT)).screens)


def screen_name_problems(guide: str, labels: Iterable[str]) -> list[str]:
    """Every screen of the navigation is named in the console guide."""
    return [f"console.md does not name the screen {label!r}" for label in labels if label not in guide]


# --- the documents agree with the code on the facts the review found wrong or easy to get wrong ---
def test_the_documented_ports_exit_codes_and_node_range_are_the_codes() -> None:
    from mlops_factory.console.app import DEFAULT_PORT
    from mlops_factory.console.e2echeck import EXIT_CODES
    from mlops_factory.orchestration import runtime

    readme = text(README)
    assert DEFAULT_PORT == 8300 and f"{runtime.DEFAULT_GRPC_PORT} / {runtime.DEFAULT_UI_PORT}" in readme
    assert "127.0.0.1:8300" in readme and "8300" in text(GUIDES[0])
    for name, code in EXIT_CODES.items():
        if code >= 10:
            shown = re.search(rf"`{name}`（{code}[）。]", text(DEVELOPMENT))
            assert shown, f"DEVELOPMENT.md does not give {name} as {code}"
    guide = text(GUIDES[0])
    assert EXIT_CODES["browser_missing"] == 17 and re.search(r"\*\*17 は Chromium が無い", guide)
    assert "10〜19" in readme and "`console-check` は 10〜15、`console-e2e` は 16〜19" in readme
    engines = json.loads(text(ROOT / "console/package.json"))["engines"]["node"]
    assert engines == ">=22.13.0 <25"
    for body in (readme, text(DEVELOPMENT), guide):
        assert "22.13 以上・25 未満" in body


def test_the_console_screens_and_operations_in_the_guide_are_the_ones_in_the_code() -> None:
    guide = text(GUIDES[0])
    nav = re.findall(r'label: "([^"]+)"', text(ROOT / "console/src/nav.ts"))
    declared = console_screens()
    assert declared and tuple(nav) == declared, "nav.ts is the declaration's navigation (I08 generates it)"
    assert screen_name_problems(guide, declared) == []
    actions = text(ROOT / "src/mlops_factory/console/actions.py")
    decisions = re.search(r'action: Literal\[((?:"\w+",? ?)+)\]', actions)
    assert decisions and set(re.findall(r"\w+", decisions.group(1))) == {"hold", "reject"}
    for path in (README, GUIDES[0]):
        assert "訂正・保留・承認" not in text(path), rel(path)
    for path in (DESIGN["17-management-console"], ADRS["0071"], M7_PLAN):
        if "訂正・保留・承認" in text(path):  # the plan's words stay, with the implemented range beside them
            assert "保留と却下だけ" in text(path).replace("*", ""), rel(path)
    # M9 (ADR-0073): the guide says the review decision is hold or reject only, and where the audit is
    # verified;
    # the login and the token re-entry of M7 are gone (K07 checks the whole of it in test_k07_m9_docs.py)
    assert "保留（hold）か却下（reject）だけ" in guide and "permit verify" in guide
    assert "もう一度入力" not in guide and "再入力" not in guide
    assert "ログインはありません" in guide


def test_the_booster_freeze_and_the_stage_cache_limits_are_stated_while_the_code_has_them() -> None:
    import inspect

    from mlops_factory.cli.main import candidate_freeze

    wired = "pipeline=" in inspect.getsource(candidate_freeze)
    docs = [RESULTS, HANDOFF, DEVELOPMENT, ADRS["0070"], DESIGN["16-serving-backends"], README]
    docs += [DOC / "user/guides/cases/fraud.md", DOC / "user/guides/cases/forecast.md"]
    for path in docs:
        body = text(path)
        if not wired:
            assert "provenance_missing" in body, f"{rel(path)} must say the CLI refuses booster freezes"
        else:
            assert "provenance_missing で拒否" not in body, (
                f"{rel(path)} is stale: the CLI passes the provenance"
            )
    copies = text(ROOT / "src/mlops_factory/lifecycle/copies.py")
    stage_cache_scanned = "stage-cache" in copies or "stagecache" in copies or "paths.work" in copies
    retention = text(DOC / "user/runbooks/retention.md")
    assert stage_cache_scanned or "この削除の対象に入っていない" in retention
