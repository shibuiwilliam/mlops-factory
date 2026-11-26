"""K06 (M8 documentation), kept in step with M9 (ADR-0073): the record matches the implementation and the
states.

K06-S1  the documents say one thing about the scope of the console. Under M8 reading needed no login and
writing
        still needed the actor-token login (`--require-login` restored the old default deny). **M9 (Y20,
        Y22, K07)
        removed the login**: reading and the operations need no authentication, the operations run as the
        subject
        resolved at the start, `--require-login` is gone, and a document that says the writes need no
        authentication
        also says that any process on the Mac can operate. The M8 record (the plan, the results, the
        hand-off, the
        original text of ADR-0071 and ADR-0072) keeps what it said then, under a dated note. The checks, each
        failing on a wrong document:

        1. the task states written in the record equal `tasks/*.yaml` (done is done, todo is todo / 未実施 /
           作成中), and nothing says T08 (the full regression) passed while it is todo; once T08 is done the
           evidence record must exist and pass;
        2. the scope is the same everywhere (no login to read or to operate, the operating subject, no
           `--require-login`), and the open writes are never stated without the limit;
        3. no paragraph still says that reading needs a token, that the default start refuses without an actor
           (`no_actors`), or that the first thing a browser meets is a token wall -- unless it is about
           `--require-login` or is dated history;
        4. the tests, files and evidence the M8 text cites exist (the specs M9 removed with the login are
        named
           and must be gone); a ◎ cites a test of a task that is done; the relative links of
           `console/README.md`
           resolve;
        5. the limits and the human decisions are not dropped from the results;
        6. (self-checks) the helpers fail on synthetic wrong documents and accept the allowed forms.

The helpers are small pure functions so that the self-checks can show they fail on a synthetic
document. Nothing here uses the network or starts a process. No count is written here: states come from
`tasks/*.yaml`, numbers from `tasks/evidence/*.json`.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml

from mlops_factory.layout import BOOKKEEPING

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"

M8_PLAN = DOC / "dev/plan/m8.md"
RESULTS = DOC / "dev/report/m8-results.md"
ADR72 = DOC / "dev/adr/0072-console-open-read.md"
ADR71 = DOC / "dev/adr/0071-management-console.md"
HANDOFF = DOC / "dev/handoff/2026-11-23-m8.md"
DESIGN17 = DOC / "design/17-management-console.md"
DESIGN10 = DOC / "design/10-security.md"
DESIGN14 = sorted((DOC / "design").glob("14-*.md"))
GUIDE = DOC / "user/guides/console.md"
ADVANCED = DOC / "user/guides/advanced.md"
GETTING = DOC / "user/guides/getting-started.md"
OPERATIONS = DOC / "user/runbooks/operations.md"
README = ROOT / "README.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
CONSOLE_README = ROOT / "console/README.md"

ALL_DOCS = [
    ADR72,
    ADR71,
    DESIGN17,
    DESIGN10,
    *DESIGN14,
    CONSOLE_README,
    GUIDE,
    ADVANCED,
    GETTING,
    OPERATIONS,
    README,
    DEVELOPMENT,
    M8_PLAN,
    RESULTS,
    HANDOFF,
]
# the documents that state the scope of the change (open read, login to operate, --require-login)
SCOPE_DOCS = [README, GUIDE, ADR72, DESIGN17, CONSOLE_README]
# documents about M8 only: a bare "全件回帰が通った" there is a statement about T08
M8_ONLY = (ADR72, M8_PLAN, RESULTS, HANDOFF)
MIXED_DOCS = frozenset(str(p.relative_to(ROOT)) for p in ALL_DOCS if p not in M8_ONLY)
# K06 (the record's own task) and T08 (the regression) change state after the documents are written.
# Editing a document outside the bookkeeping set after T08 passed makes T08 stale (ADR-0064), so those
# documents must not assert their state: they point to `tasks/<ID>.yaml` and `tasks/evidence/<ID>.json`.
# The bookkeeping documents (the report and the hand-off) may follow the state.
VOLATILE_TASKS = frozenset({"K06", "T08"})
HANDOFF_NAME = str(HANDOFF.relative_to(ROOT))


def is_bookkeeping(path: Path) -> bool:
    """A document whose edit is not a change of the code under test (`mlops_factory.layout.BOOKKEEPING`)."""
    name = str(path.relative_to(ROOT))
    return any(fnmatch(name, pattern) for pattern in BOOKKEEPING)


EDITABLE_DOCS = [p for p in ALL_DOCS if is_bookkeeping(p)]  # may report the current state of K06 and T08
STABLE_DOCS = [p for p in ALL_DOCS if not is_bookkeeping(p)]  # must not assert it


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def task_status(task: str) -> str:
    return str(yaml.safe_load(text(ROOT / "tasks" / f"{task}.yaml"))["status"])


def known_task_status(task: str) -> str | None:
    path = ROOT / "tasks" / f"{task}.yaml"
    return task_status(task) if path.is_file() else None


@functools.cache
def _m8_ids() -> tuple[str, ...]:
    return tuple(_compute_m8_tasks())


def m8_tasks() -> list[str]:
    return list(_m8_ids())


def _compute_m8_tasks() -> list[str]:
    """The M8 tasks, from the task definitions; the plan must define exactly the same set."""
    ids = sorted(
        p.stem for p in (ROOT / "tasks").glob("*.yaml") if yaml.safe_load(text(p)).get("milestone") == "M8"
    )
    planned = re.findall(r"^## ([A-Z]\d{2}):", text(M8_PLAN), re.M)
    assert len(planned) == len(set(planned)) and set(planned) == set(ids), (planned, ids)
    assert "T08" in ids and "K06" in ids
    return ids


# ---------------------------------------------------------------------------------------------- 1. statuses
ID = re.compile(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d)")
STATUS_WORDS = (("done", "done"), ("todo", "todo"), ("未実施", "todo"), ("作成中", "todo"))
ST = r"(done|todo|未実施|作成中)"
ID_LIST = r"(?:[A-Z]\d{2}(?:（[^）]*）)?\s*[・、,]\s*)*[A-Z]\d{2}(?:（[^）]*）)?"
SENTENCE_CLAIM = re.compile(rf"(?<![A-Za-z0-9])({ID_LIST})\s*(?:は|が|：|:)\s*\**{ST}")
HISTORY_WORDS = ("前夜", "初版", "当時", "以前", "それまで", "前の", "直す前", "変更前")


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
    state: str  # "done" | "todo" (未実施 and 作成中 are todo)
    where: str
    line: str = ""


def claimed_statuses(doc_text: str, name: str = "doc") -> list[Claim]:
    """Every (task, state) the document states: table rows, `A・B はdone` sentences, m8.md task lines."""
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
            lead = ID.match(cells[0].replace("*", "")) if cells else None
            if lead:  # | H10（...） | done |   or   | K06 | title | 作成中 | evidence |
                for cell in cells[1:]:
                    state = _norm_status(cell)
                    if state is not None:
                        claims.append(Claim(lead.group(1), state, where, line))
                        break
            continue
        for m in SENTENCE_CLAIM.finditer(line):
            state = _norm_status(m.group(2)) or ""
            claims += [
                Claim(i, state, where, line) for i in ID.findall(re.sub(r"（[^）]*）", "", m.group(1)))
            ]
        if section:
            m2 = re.match(r"^- 結果（\d{4}-\d{2}-\d{2}）：\**" + ST, line)
            if m2:
                claims.append(Claim(section, _norm_status(m2.group(1)) or "", where, line))
    return claims


DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def status_problems(
    claims: Iterable[Claim],
    actual: Mapping[str, str],
    lenient: frozenset[str] = frozenset(),
    dated_ok: frozenset[str] = frozenset(),
) -> list[str]:
    """Claims that disagree with the task definitions.

    A todo claim for a `lenient` task is fine while the task is done (a dated snapshot). For a `dated_ok`
    task a todo claim is fine while the task is done only when the line carries a date (history). A claim
    on a line that dates itself as history ("以前"...) is a history line.
    """
    out = []
    for c in claims:
        if c.task not in actual:
            continue
        if any(w in c.line for w in HISTORY_WORDS):
            continue
        if c.task in lenient and c.state == "todo" and actual[c.task] in ("todo", "done"):
            continue
        if c.task in dated_ok and c.state == "todo" and actual[c.task] == "done" and DATE.search(c.line):
            continue
        if c.state != actual[c.task]:
            out.append(
                f"{c.where}: {c.task} is written as {c.state} but tasks/{c.task}.yaml says {actual[c.task]}"
            )
    return out


SENT = re.compile(r"[。\n|]|(?<=[.!?])\s+")
POSITIVE = ("実装済み", "完了", "通過", "通った", "passed")
NEGATING = (
    *("未実施", "未実行", "todo", "作成中", "整備中", "ない", "ません", "書けな"),
    *("書かな", "前に", "後に", "予定", "未", "たら", "場合", "とき", "かどうか"),
)


def overstated_sentences(doc_text: str, todo_tasks: Iterable[str], name: str = "doc") -> list[str]:
    """Sentences that name a todo task together with a positive word and nothing that negates it."""
    ids = set(todo_tasks)
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        for sentence in SENT.split(line):
            named = ids & set(ID.findall(sentence))
            if named and any(w in sentence for w in POSITIVE) and not any(w in sentence for w in NEGATING):
                out.append(f"{name}:{no}: {sorted(named)} is called finished: {sentence.strip()[:100]}")
    return out


REGRESSION_PASSED = re.compile(r"(?:T08|全件回帰)[^。\n]{0,30}(?:通った|通過|passed|成功)")
EARLIER_REGRESSIONS = ("T07", "T06", "M7", "M6", "T05", "M5")  # their regressions did pass


def regression_passed_sentences(doc_text: str, name: str = "doc", generic: bool = True) -> list[str]:
    """Sentences that say the M8 regression passed (conditionals and negations are not statements).

    `全件回帰` alone is the M8 regression only in a document about M8 (`generic`); in a mixed document
    (README...) the sentence must name T08 or M8, because the earlier milestones' regressions did pass.
    """
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        for sentence in SENT.split(line):
            m = REGRESSION_PASSED.search(sentence)
            if not m:
                continue
            if "T08" not in m.group(0):
                if any(w in sentence for w in EARLIER_REGRESSIONS):
                    continue
                if not generic and "M8" not in sentence and "T08" not in line:
                    continue
            if not any(w in sentence for w in NEGATING):
                out.append(f"{name}:{no}: {sentence.strip()[:100]}")
    return out


NOT_RUN = re.compile(r"T08[^\n]{0,60}(未実施|まだ実行していない)|未実施[^\n]{0,60}T08")
STALE_T08 = re.compile(r"T08[^\n。]{0,40}(未実施|まだ実行していない)|未実施[^\n。]{0,40}T08")
T08_SAYS_DONE = re.compile(r"T08[^\n]{0,120}(done|通った|通過|完了|終了コード\s*0)")


def stale_t08_lines(doc_text: str, name: str = "doc") -> list[str]:
    return [
        f"{name}:{no}: {line.strip()[:100]}"
        for no, line in enumerate(doc_text.splitlines(), 1)
        if STALE_T08.search(line) and not any(w in line for w in HISTORY_WORDS)
    ]


def t08_problems(
    state: str,
    evidence: Mapping[str, object] | None,
    must_say: Mapping[str, str],
    others: Mapping[str, str],
    current: Iterable[str],
) -> list[str]:
    """How the documents talk about T08, given the state of tasks/T08.yaml.

    todo: every document in `must_say` says it is not run; none of `must_say`/`others` says it passed.
    done: tasks/evidence/T08.json exists and passes; the `current` documents say it is done; none still says
    it is not run (a dated history line may).
    """
    out: list[str] = []
    everything = {**others, **must_say}
    if state != "done":
        for name, body in everything.items():
            out += regression_passed_sentences(body, name, generic=name not in MIXED_DOCS)
        for name, body in must_say.items():
            if "T08" not in body:
                out.append(f"{name}: does not mention T08")
            elif not NOT_RUN.search(body):
                out.append(f"{name}: must say T08 is not run")
        return out
    if evidence is None:
        out.append("tasks/T08.yaml is done but tasks/evidence/T08.json does not exist")
    elif evidence.get("status") != "pass" or evidence.get("reasons"):
        out.append(
            f"tasks/evidence/T08.json is not a pass: {evidence.get('status')} {evidence.get('reasons')}"
        )
    for name in current:
        if name not in everything:
            out.append(f"{name}: the document that reports T08's result does not exist")
        elif not T08_SAYS_DONE.search(everything[name]):
            out.append(f"{name}: does not say that T08 is done")
    for name, body in must_say.items():
        out += [f"{x} still says T08 is not run" for x in stale_t08_lines(body, name)]
    return out


def t08_evidence() -> dict[str, object] | None:
    path = ROOT / "tasks/evidence/T08.json"
    return json.loads(text(path)) if path.is_file() else None


STATE_ASSERT = re.compile(r"done|todo|未実施|作成中|通った|通過|完了|実装済み|passed|成功|未完")
POINTER_WORDS = ("正本", "断定しない", "断定しません", "主張しない", "主張しません")
CONDITIONAL_WORDS = ("たら", "場合", "とき", "かどうか", "前に", "後に", "予定", "ば、")
DATED_HISTORY = re.compile(r"\d{4}-\d{2}-\d{2}[^。\n|]{0,12}(?:の記録|時点)")


def volatile_assertion_problems(doc_text: str, name: str) -> list[str]:
    """Statements of the state of K06 / T08 (done, 未実施, 作成中, 通った ...) in a document that is not
    bookkeeping. Allowed: a pointer ("状態の正本は tasks/T08.yaml"), a condition ("通ったら"), dated history,
    and the other tasks (their state does not change)."""
    out: list[str] = []
    for claim in claimed_statuses(doc_text, name):
        if claim.task in VOLATILE_TASKS and not (
            any(w in claim.line for w in HISTORY_WORDS) or DATED_HISTORY.search(claim.line)
        ):
            out.append(f"{claim.where}: asserts the state of {claim.task} ({claim.state})")
    heading = ""
    for no, unit in units(doc_text):
        if re.match(r"^#{1,6}\s", unit):
            heading = unit
            continue
        for sentence in SENT.split(unit):
            named = VOLATILE_TASKS & set(ID.findall(sentence))
            if not named:
                continue
            if any(w in sentence for w in (*POINTER_WORDS, *CONDITIONAL_WORDS, *HISTORY_WORDS)):
                continue
            if DATED_HISTORY.search(sentence):
                continue
            if STATE_ASSERT.search(sentence):
                out.append(f"{name}:{no}: asserts the state of {sorted(named)}: {sentence.strip()[:80]}")
            elif re.search(r"未実施|作成中", heading):
                out.append(f"{name}:{no}: lists {sorted(named)} under '{heading.strip()[:30]}'")
    return out


def stable_problems(docs: Mapping[str, str], status_of: Callable[[str], str]) -> list[str]:
    """What is wrong in the documents outside the bookkeeping set, given the task states `status_of`.

    The tasks whose state does not change (H10, Y08...) must be written as they are. K06 and T08 must not be
    asserted at all, so the result does not depend on their state (nothing to edit when they change)."""
    out: list[str] = []
    for name, body in docs.items():
        claims = [c for c in claimed_statuses(body, name) if c.task not in VOLATILE_TASKS]
        out += status_problems(claims, _states(status_of, {c.task for c in claims}))
        out += volatile_assertion_problems(body, name)
    return out


def _states(status_of: Callable[[str], str], tasks: Iterable[str]) -> dict[str, str]:
    """The states of the M8 tasks among `tasks` (others are not this record's business)."""
    wanted = set(tasks) & set(m8_tasks())
    out: dict[str, str] = {}
    for task in sorted(wanted):
        try:
            out[task] = status_of(task)
        except KeyError:  # a synthetic state table that does not know the task
            continue
    return out


def record_problems(
    status_of: Callable[[str], str],
    evidence: Mapping[str, object] | None,
    editable: Mapping[str, str],
    stable: Mapping[str, str],
    current: Iterable[str] = (),
) -> list[str]:
    """What is wrong in the bookkeeping documents (the report and the hand-off), given the task states.

    Each task is written as its definition says. K06 todo is written as 作成中 and, once done, as done or as
    a dated history line. T08 todo is written as 未実施 and never as passed; T08 done needs a passing evidence
    record, and `current` documents that say it is done. Nothing in the other documents may say T08 passed.
    """
    out: list[str] = []
    for name, body in editable.items():
        claims = claimed_statuses(body, name)
        actual = _states(status_of, {c.task for c in claims})
        snapshot = name == HANDOFF_NAME  # a dated hand-off: later documents report the result
        lenient = VOLATILE_TASKS if snapshot else frozenset()
        out += status_problems(claims, actual, lenient, dated_ok=frozenset({"K06"}))
    must = {n: b for n, b in editable.items() if not (n == HANDOFF_NAME and status_of("T08") == "done")}
    out += t08_problems(status_of("T08"), evidence, must, stable, list(current))
    return out


def t08_record_problems() -> list[str]:
    editable = {rel(p): text(p) for p in EDITABLE_DOCS}
    stable = {rel(p): text(p) for p in STABLE_DOCS}
    return record_problems(task_status, t08_evidence(), editable, stable, (rel(RESULTS),))


def test_every_m8_task_is_stated_in_the_bookkeeping_documents_with_the_state_of_its_definition() -> None:
    actual = {t: task_status(t) for t in m8_tasks()}
    editable = {rel(p): text(p) for p in EDITABLE_DOCS}
    seen = 0
    for name, body in editable.items():
        claims = claimed_statuses(body, name)
        stated = {c.task for c in claims}
        assert stated >= set(actual), (name, sorted(set(actual) - stated))
        seen += len(claims)
    assert seen >= 2 * len(actual), "the parser must really find the statuses"
    assert t08_record_problems() == []


def test_the_stable_documents_state_the_finished_tasks_and_do_not_assert_k06_or_t08() -> None:
    """H10, Y08.. are done for good: ADR-0072 and the plan say so. K06 and T08 are only pointed at."""
    stable = {rel(p): text(p) for p in STABLE_DOCS}
    assert stable_problems(stable, task_status) == []
    settled = {t for t in m8_tasks() if t not in VOLATILE_TASKS}
    assert settled and all(task_status(t) == "done" for t in settled)
    for path in (ADR72, M8_PLAN):
        stated = {c.task for c in claimed_statuses(text(path), rel(path))}
        assert stated >= settled, (rel(path), sorted(settled - stated))
    found = sum(len([c for c in claimed_statuses(text(p), rel(p)) if c.task in settled]) for p in STABLE_DOCS)
    assert found >= len(settled), "the stable documents state the finished tasks"


def test_the_adr_status_line_points_at_k06_and_t08_without_asserting_them() -> None:
    line = next(x for x in text(ADR72).splitlines() if x.startswith("- 状態："))
    for task in sorted(VOLATILE_TASKS):
        assert task in line and f"tasks/{task}.yaml" in line, f"the status line names where {task} stands"
    assert volatile_assertion_problems(line, "adr") == []
    assert "tasks/evidence/" in line


def test_nothing_that_is_todo_is_called_implemented_or_finished() -> None:
    todo = [t for t in m8_tasks() if task_status(t) != "done"]  # K06 and T08 now; may become empty
    problems: list[str] = []
    for path in ALL_DOCS:
        problems += overstated_sentences(text(path), todo, rel(path))
    assert problems == []


def test_t08_is_reported_as_the_evidence_says_and_no_document_says_the_regression_passed() -> None:
    """todo: the bookkeeping documents say not run, no document says it passed. done: a passing evidence
    record and the report says so; the other documents need nothing."""
    assert t08_record_problems() == []
    evidence = t08_evidence()
    if task_status("T08") == "done":
        assert evidence is not None and evidence["status"] == "pass"
    elif evidence is not None:  # a failed run leaves a record while the task stays todo; a pass would not
        assert evidence["status"] != "pass", "T08.json passes but tasks/T08.yaml is not done"


def test_the_todo_branch_really_applies_when_t08_is_todo(monkeypatch: pytest.MonkeyPatch) -> None:
    """With T08 made todo and no evidence, a document that says it passed is rejected."""
    import sys

    module = sys.modules[__name__]
    real = task_status
    monkeypatch.setattr(module, "task_status", lambda t: "todo" if t == "T08" else real(t))
    assert module.task_status("T08") == "todo"
    assert t08_problems("todo", None, {"a.md": "T08は未実施。"}, {"b.md": "全件回帰が通った。"}, [])
    assert t08_problems("todo", None, {"a.md": "T08は未実施。"}, {}, []) == []


def test_the_numbers_in_the_record_equal_the_evidence() -> None:
    """`S1 13/13` and the wall seconds written for a done M8 task are what `tasks/evidence/<ID>.json` says."""
    done = [t for t in m8_tasks() if task_status(t) == "done" and t not in VOLATILE_TASKS]
    evidence = {t: json.loads(text(ROOT / "tasks/evidence" / f"{t}.json")) for t in done}
    for t, ev in evidence.items():
        assert ev["status"] == "pass" and ev["reasons"] == [], t
    checked = 0
    # ADR-0072 is left out on purpose: its counts are what was MEASURED when M8 was done. The evidence file is
    # overwritten each time a task is re-verified (the M9 sweep rewrote the login tests, so Y01-Y11 hold other
    # counts now), and the ADR's original text must not be rewritten (K07 pins it by SHA-256), so its numbers
    # are a dated record, not a claim about the current evidence.
    for path in (RESULTS, M8_PLAN, HANDOFF, GUIDE):
        problems, n = count_problems(text(path), rel(path), evidence)
        assert problems == []
        checked += n
    assert checked >= 2 * len(done), "the numbers must really be found"
    results = text(RESULTS)
    walls = re.findall(r"\b([HY]\d{2}) (\d+\.\d) s", results)
    assert walls, "the results give the wall seconds"
    for t, shown in walls:
        assert f"{evidence[t]['resources']['wall_seconds']:.1f}" == shown, (t, shown)


COUNT_ID = re.compile(r"(?<![A-Za-z0-9])([HYKT]\d{2})(?!\d)")
SCENARIO_COUNT = re.compile(r"S(\d)\s*(\d+)/(\d+)")


def count_problems(doc_text: str, name: str, evidence: Mapping[str, Any]) -> tuple[list[str], int]:
    """Every `S<n> a/b` that follows a task id must be the (tests_passed, tests_matched) of the evidence."""
    out: list[str] = []
    checked = 0
    for no, line in enumerate(doc_text.splitlines(), 1):
        current: str | None = None
        lead = re.match(
            r"\|\s*\**" + COUNT_ID.pattern, line
        )  # a table row speaks about its first cell's task
        fixed = lead.group(1) if lead else None
        for m in re.finditer(COUNT_ID.pattern + "|" + SCENARIO_COUNT.pattern, line):
            if m.group(1):
                current = fixed or m.group(1)
                continue
            if current is None or current not in evidence:
                continue
            scenarios = {
                s["id"]: (s["tests_passed"], s["tests_matched"]) for s in evidence[current]["scenarios"]
            }
            want = scenarios.get(f"{current}-S{m.group(2)}")
            checked += 1
            if want != (int(m.group(3)), int(m.group(4))):
                out.append(
                    f"{name}:{no}: {current} S{m.group(2)} {m.group(3)}/{m.group(4)} but evidence has {want}"
                )
    return out, checked


M9_REMOVED_SPECS = frozenset({"require-login"})


def test_the_commands_the_evidence_is_said_to_contain_are_in_it() -> None:
    """A results row that says `console-check` / `console-e2e` ran: the evidence ran it with exit 0."""
    rows = 0
    for line in text(RESULTS).splitlines():
        m = re.match(r"\| ([HYKT]\d{2}) \|", line)
        if not m or "| done |" not in line:
            continue
        evidence = json.loads(text(ROOT / "tasks/evidence" / f"{m.group(1)}.json"))
        names = {c["name"]: c["exit_code"] for c in evidence["commands"]}
        for word in ("console-check", "console-e2e"):
            if word in line:
                rows += 1
                assert names.get(f"factory {word}") == 0, (m.group(1), word, names)
    assert rows >= 2
    e2e = next(x for x in text(RESULTS).splitlines() if "| Y10の`console-e2e` |" in x)
    total = re.search(r"(\d+) spec（([^）]*)）", e2e)
    assert total, e2e
    parts = re.findall(r"([a-z-]+) (\d+)", total.group(2))
    assert parts and sum(int(n) for _s, n in parts) == int(total.group(1)), e2e
    for spec, _n in parts:
        if spec in M9_REMOVED_SPECS:  # the M8 record names it; the login it tested is gone (Y23)
            assert not (ROOT / f"console/e2e/{spec}.spec.ts").exists(), f"{spec} should be gone in M9"
        else:
            assert (ROOT / f"console/e2e/{spec}.spec.ts").is_file(), spec
    assert any(spec in M9_REMOVED_SPECS for spec, _n in parts), "the M8 record still names the removed spec"


# ------------------------------------------------------------------------------------------ 2. one scope
# M9 (ADR-0073, K07): the login is gone. The scope the documents state is: reading needs no login, the
# operations
# need no authentication either and run as the subject resolved at the start, `--require-login` no longer
# exists,
# and the limit (any process on the Mac can operate) is named wherever the open operations are.
READ_OPEN = re.compile(
    r"(?:ログイン|認証|token|トークン)\s*(?:なし|不要)|(?:ログイン|認証|token|トークン)[^。\n]{0,6}(?:要りません|要らない)"
    r"|without (?:a )?sign-?in|without signing in|no (?:session|sign-?in|login)|need(?:s)? no session"
    r"|ログイン(?:は|が)?(?:ありません|無い|廃止)",
    re.I,
)
OPERATE_OPEN = re.compile(
    r"(?:操作|書込み|書き込み|停止|operat\w+|writes?)[^。\n.]{0,40}"
    r"(?:認証なし|ログイン(?:なし|不要)|without authentication|no login|need no)"
    r"|認証なしで(?:操作|書込み|書き込み|行|実行)|(?:すべて|全て)認証なし",
    re.I,
)
SUBJECT = re.compile(r"操作の主体|operating subject|起動時に解決した主体|主体として", re.I)
REQUIRE_LOGIN = "--require-login"
REMOVED = re.compile(
    r"廃止|削除|無い|ありません|removed|no longer|gone|取り下げ|改め|M8時点の記述|もう|\bno\b", re.I
)
ANY_PROCESS = re.compile(
    r"任意の(?:ローカル)?\s*(?:プロセス|process)|any (?:local )?process|どのprocess", re.I
)


def scope_problems(doc_text: str, name: str, history: bool = False) -> list[str]:
    """The document says: reading needs no login, the operations need no authentication and run as the
    resolved
    subject, and `--require-login` (when it is named) is named as removed. A document that keeps the M8 text
    (`history`: ADR-0072) names it as a live option in its original lines, under the note that withdrew it."""
    out = []
    if not READ_OPEN.search(doc_text):
        out.append(f"{name}: does not say that reading needs no login")
    if not OPERATE_OPEN.search(doc_text):
        out.append(f"{name}: does not say that the operations need no authentication")
    if not SUBJECT.search(doc_text):
        out.append(f"{name}: does not say whose name the operations run in (the operating subject)")
    for no, line in enumerate(doc_text.splitlines(), 1):
        for sentence in SENT.split(line):
            if REQUIRE_LOGIN in sentence and not REMOVED.search(sentence) and not history:
                out.append(f"{name}:{no}: {REQUIRE_LOGIN} is named but not as removed")
    return out


WRITE_OPEN = (
    re.compile(
        r"(?:書込み|書き込み|操作|停止|解除|取消|review|kill switch)[^。\n]{0,25}"
        r"(?:認証|ログイン|token|トークン|セッション)(?:なし|不要|無し)(?:で|に)?(?:も)?"
        r"(?:できる|行える|実行できる|可能|通る|通ります|できます)"
    ),
    re.compile(
        r"(?:書込み|書き込み|操作)[^。\n]{0,25}(?:認証|ログイン|token|トークン)[^。\n]{0,6}(?:は|も)?"
        r"(?:要らない|要りません|不要|必要ありません|必要ない)"
    ),
    re.compile(r"認証なしで(?:書込み|書き込み|操作|停止)"),
    re.compile(r"writes? (?:need|require)s? no (?:session|sign-?in|login|token|authentication)", re.I),
)


ANYONE = re.compile(r"anyone who (?:can )?reach|届く誰でも|届く任意", re.I)


def open_write_without_the_limit_problems(doc_text: str, name: str) -> list[str]:
    """A section that says the writes need no authentication must also say what that means in the same
    section (any process on the Mac can operate; a quote of the limit elsewhere in the document does not
    count). Under the M8 contract this check forbade the sentence; the contract changed in M9."""
    out: list[str] = []
    sections = re.split(r"^#{1,6}\s.*$", doc_text, flags=re.M)
    for section in sections:
        says_open = any(p.search(section) for p in WRITE_OPEN)
        if says_open and not (ANY_PROCESS.search(section) or ANYONE.search(section)):
            first = next(x for p in WRITE_OPEN for x in [p.search(section)] if x)
            out.append(
                f"{name}: a section says the writes need no authentication without the limit: "
                f"{first.group(0)[:60]}"
            )
    return out


@pytest.mark.parametrize("path", SCOPE_DOCS, ids=rel)
def test_the_scope_documents_say_no_login_for_reading_and_operating_and_name_the_subject(path: Path) -> None:
    assert scope_problems(text(path), rel(path), history=path in HISTORICAL_DOCS) == []


@pytest.mark.parametrize("path", ALL_DOCS, ids=rel)
def test_a_document_that_says_the_writes_need_no_authentication_also_names_the_limit(path: Path) -> None:
    assert open_write_without_the_limit_problems(text(path), rel(path)) == []


def test_the_open_write_statement_is_really_found_in_the_scope_documents() -> None:
    for path in (README, GUIDE, DESIGN17, CONSOLE_README):
        assert any(p.search(text(path)) for p in WRITE_OPEN) or OPERATE_OPEN.search(text(path)), rel(path)
        assert ANY_PROCESS.search(text(path)), rel(path)


def test_the_scope_documents_keep_the_write_rules_next_to_the_open_operations() -> None:
    """Each scope document also names what still guards a write (not only that it needs no login)."""
    for path in (GUIDE, ADR72, DESIGN17, CONSOLE_README):
        body = text(path)
        assert re.search(r"CSRF", body), rel(path)
        assert re.search(r"Origin", body), rel(path)
        assert re.search(r"role|役割", body), rel(path)
    refusal = re.compile(r"403|no_operating_subject|subject_changed|read_only_role|bad_host")
    for path in (GUIDE, DESIGN17):
        assert refusal.search(text(path)), f"{rel(path)} names no refusal of a write"
    # ADR-0072 keeps the M8 text (401 for an anonymous write); the note says what replaced it
    assert "401" in text(ADR72) and "no_operating_subject" in text(ADR72)
    assert "401" in text(RESULTS) and re.search(
        r"actor|token", text(RESULTS)
    )  # the M8 result, kept as written


# ------------------------------------------------------------------------------------ 3. stale statements
HISTORY = re.compile(
    r"以前|旧|M7|直す前|変更前|当時|前夜|初版|それまで|分かった|見つか|解決|漏れ"
    r"|\d{4}-\d{2}-\d{2}[^。\n|]{0,12}(?:の記録|時点の|の時点|までは|より前|前の)"
)
_TEMPER_READ = r"(?:(?!書込み|書き込み|操作|ログイン)[^。\n|])"
STALE: tuple[tuple[str, re.Pattern[str], re.Pattern[str] | None], ...] = (
    ("no_actors at the default start", re.compile(r"no_actors"), None),
    (
        "the start needs an actor",
        re.compile(
            r"(?:起動(?:には|に)|起動する(?:には|ために))[^。\n]{0,30}actor[^。\n]{0,30}(?:必要|要ります|要る)"
            r"|actor[^。\n|]{0,15}1\s*件以上"
            r"|actor[^。\n|]{0,30}(?:1\s*件|1\s*つ|一つ)[^。\n|]{0,10}(?:も)?(?:無い|ない|未登録)(?:と|場合|とき)"
            r"[^。\n|]{0,30}(?:起動(?:しな|しま?せん|でき(?:な|ま?せん)|せず)|終了\s*4|拒否|止まる)"
        ),
        None,
    ),
    ("reading answers 401 not_authenticated", re.compile(r"not_authenticated"), None),
    (
        "reading is 401 by default",
        re.compile(rf"(?:閲覧|読取り|読み取り|GET){_TEMPER_READ}{{0,25}}(?:は|も|が)\s*401"),
        None,
    ),
    (
        "a token / login wall",
        re.compile(
            r"(?:ログイン|token|トークン)[^。\n|]{0,8}(?:の)?(?:壁|全面)|ログイン画面[^。\n|]{0,10}(?:だけ|のみ|が出)"
            r"|(?:sign-in|login|token) wall"
        ),
        re.compile(r"なくし|なくす|経ず|不要|ません|\b(?:no|not|without)\b"),
    ),
    (
        "the browser meets a token first",
        re.compile(
            r"(?:開くと|開けば|起動すると|アクセスすると)[^。\n|]{0,25}(?:ログイン|token|トークン)[^。\n|]{0,12}(?:入力|求め|要|画面)"
            r"|(?:まず|最初に|先に)[^。\n|]{0,8}(?:ログイン|token|トークン)[^。\n|]{0,10}(?:入力|画面|要|求め)"
            r"|ログインしな(?:いと|ければ)[^。\n|]{0,15}(?:見え|閲覧|表示|読め)"
            r"|(?:token|トークン)\s*なしでは[^。\n|]{0,10}(?:見え|開け|読め)"
        ),
        re.compile(r"なしで全|不要|要りません|要らない|せずに|ずに"),
    ),
    (
        "reading needs a login",
        re.compile(
            r"(?:閲覧|表示|見える|見られる|読取り|読み取り|既定)(?:(?!書込み|書き込み|操作|ログインなし|認証なし|ログイン不要)[^。\n|]){0,15}"
            r"(?:にも|には|に)(?:(?!操作)[^。\n|]){0,8}(?:ログイン|token|トークン|認証|セッション)[^。\n|]{0,6}(?:が|を)\s*"
            r"(?:要ります|要る|必要です|必要だ|必要(?!あり|ない|は)|要し)"
        ),
        None,
    ),
    (
        "reading needs a session (English)",
        re.compile(
            r"\breads?\s+(?:need|require)s?\s+(?:a\s+|an\s+|the\s+)?(?:session|sign-?in|login|token)"
            r"|(?:sign-?in|login)\s+(?:is\s+)?required\s+(?:to|for)\s+(?:read|view)",
            re.I,
        ),
        None,
    ),
)


def units(doc_text: str) -> list[tuple[int, str]]:
    """(line, text) of every paragraph, list item, table row, heading, quote paragraph and fenced line."""
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 0
    in_fence = False

    def flush() -> None:
        nonlocal buf
        if buf:
            out.append((start, " ".join(buf)))
        buf = []

    for no, raw in enumerate(doc_text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("```"):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            out.append((no, s))
            continue
        if s.startswith(">"):
            s = s.lstrip("> ").strip()
        if not s:
            flush()
        elif s.startswith("|") or re.match(r"^#{1,6}\s", s):
            flush()
            out.append((no, s))
        elif re.match(r"^(?:[-*+]|\d+\.)\s", s):
            flush()
            buf, start = [s], no
        else:
            if not buf:
                start = no
            buf.append(s)
    flush()
    return out


QUOTED = re.compile(
    r"「[^」]*」"
)  # a quoted phrase (the old behaviour named, not asserted) is not a statement


def stale_problems(doc_text: str, name: str) -> list[str]:
    """Statements of the old behaviour (read needs a token, default start needs an actor...) that are not
    about `--require-login` and are not dated history.

    A sentence (a whole table row) that dates itself as history ("以前", "M7", "直す前", a dated "の記録")
    is exempt; a date alone is not history. `--require-login` excuses
    a sentence only when it is in that sentence or the one before or after it, so a long list item cannot
    hide an old statement behind one mention of the option. A table row is one statement: the option may be in
    any of its cells. A section whose heading names `--require-login` is about that mode.
    """
    out = []
    under_option = False  # inside a section whose heading is about `--require-login`
    for no, unit in units(doc_text):
        if re.match(r"^#{1,6}\s", unit):
            under_option = REQUIRE_LOGIN in unit
            continue
        if under_option:
            continue
        row = unit.startswith("|")
        if row and HISTORY.search(unit):
            continue
        sentences = SENT.split(QUOTED.sub("", unit))
        for i, sentence in enumerate(sentences):
            if not row and HISTORY.search(sentence):
                continue
            near = unit if row else " ".join(sentences[max(0, i - 1) : i + 2])
            if REQUIRE_LOGIN in near:
                continue
            for label, pattern, negation in STALE:
                if pattern.search(sentence) and not (negation and negation.search(sentence)):
                    out.append(f"{name}:{no}: {label}: {sentence.strip()[:100]}")
    return out


@pytest.mark.parametrize("path", ALL_DOCS, ids=rel)
def test_no_stale_statement_that_reading_needs_a_token_or_the_default_start_needs_an_actor(
    path: Path,
) -> None:
    assert stale_problems(text(path), rel(path)) == []


def test_the_stale_check_really_scans_the_paragraphs_that_mention_the_old_behaviour() -> None:
    """Not vacuous: the documents do talk about `no_actors`, 401 and `--require-login`, in exempt units."""
    exempt = 0
    scanned = 0
    for path in ALL_DOCS:
        for _no, unit in units(text(path)):
            scanned += 1
            if any(p.search(unit) for _l, p, _n in STALE) and (REQUIRE_LOGIN in unit or HISTORY.search(unit)):
                exempt += 1
    assert scanned >= 500 and exempt >= 8, (scanned, exempt)


# -------------------------------------------------------------------------- 4. marks and citations that exist
NODE = re.compile(r"((?:[\w.\-]+/)*test_\w+\.py)(?:::(\w+))?(?:::(\w+))?")
BARE_TEST = re.compile(r"`(test_\w+)`")
SPEC = re.compile(r"`?([\w-]+)\.spec\.ts")
EVIDENCE_REF = re.compile(r"tasks/evidence/([A-Z]\d{2})\.json")


def citation_problems(doc_text: str, name: str, root: Path) -> list[str]:
    """Every test file, node id, spec and evidence file the text cites must exist (todo: no evidence)."""
    out: list[str] = []
    found = sorted((root / "tests").rglob("test_*.py"))
    all_defs = "\n".join(p.read_text(encoding="utf-8") for p in found)
    for m in NODE.finditer(doc_text):
        if "/" in m.group(1):
            path: Path | None = root / m.group(1)
        else:
            path = next((p for p in found if p.name == m.group(1)), None)
        if path is None or not path.is_file():
            out.append(f"{name}: cited test file {m.group(1)} does not exist")
            continue
        body = path.read_text(encoding="utf-8")
        for part in (m.group(2), m.group(3)):
            if part and not re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(part)}\b", body, re.M):
                out.append(f"{name}: {m.group(1)}::{part} does not exist")
    for m2 in BARE_TEST.finditer(doc_text):
        if not re.search(rf"def {re.escape(m2.group(1))}\b", all_defs):
            out.append(f"{name}: cited test {m2.group(1)} does not exist")
    for m3 in SPEC.finditer(doc_text):
        if not (root / "console/e2e" / f"{m3.group(1)}.spec.ts").is_file():
            out.append(f"{name}: cited spec {m3.group(1)}.spec.ts does not exist")
    for m4 in EVIDENCE_REF.finditer(doc_text):
        if (
            known_status_in(root, m4.group(1)) == "done"
            and not (root / f"tasks/evidence/{m4.group(1)}.json").is_file()
        ):
            out.append(f"{name}: {m4.group(1)} is done but its evidence file does not exist")
    return out


def known_status_in(root: Path, task: str) -> str | None:
    path = root / "tasks" / f"{task}.yaml"
    return str(yaml.safe_load(path.read_text(encoding="utf-8"))["status"]) if path.is_file() else None


@pytest.mark.parametrize("path", ALL_DOCS, ids=rel)
def test_every_test_spec_and_evidence_the_text_cites_exists(path: Path) -> None:
    assert citation_problems(text(path), rel(path), ROOT) == []


def test_the_citations_are_really_found() -> None:
    nodes = [m for p in ALL_DOCS for m in NODE.finditer(text(p)) if m.group(2)]
    specs = {m.group(1) for p in ALL_DOCS for m in SPEC.finditer(text(p))}
    assert len(nodes) >= 5, "documents cite node ids"
    assert {"open", "scan", "attack", "flow", "agent"} <= specs
    assert "require-login" not in specs, "no document cites the removed spec as a file that exists"


def circle_task_problems(
    doc_text: str, name: str, status_of: Callable[[str], str | None] = known_task_status
) -> list[str]:
    """A ◎ is backed by a run of a task that is done. The ids a ◎ names (and the task id of the test files it
    cites) must be done; a ◎ for a todo task would state a check that was never run."""
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        for seg in re.split(r"(?=[◎○△])", line):
            if not seg.startswith("◎"):
                continue
            ids = set(ID.findall(seg)) | {m.upper() for m in re.findall(r"test_([a-z]\d{2})_", seg)}
            for task in sorted(ids):
                state = status_of(task)
                if state is not None and state != "done":
                    out.append(f"{name}:{no}: ◎ cites {task}, which is {state}")
    return out


@pytest.mark.parametrize("path", ALL_DOCS, ids=rel)
def test_a_circle_cites_only_tasks_that_are_done(path: Path) -> None:
    assert circle_task_problems(text(path), rel(path)) == []


def test_the_circles_of_m8_are_really_found() -> None:
    segments = sum(
        seg.startswith("◎") for p in (GUIDE, README, ADR72) for seg in re.split(r"(?=[◎○△])", text(p))
    )
    assert segments >= 10
    cited = set()
    for p in (GUIDE, ADR72):
        for seg in re.split(r"(?=[◎○△])", text(p)):
            if seg.startswith("◎"):
                cited |= set(ID.findall(seg))
    assert {"Y08", "Y10", "Y11"} <= cited, "the ◎ rows cite the M8 tasks"


LINK = re.compile(r"\]\(([^)\s]+)\)")


def link_problems(doc_text: str, base: Path, root: Path) -> list[str]:
    """Relative links (not URLs, not bare anchors) that point to a file or directory that does not exist."""
    out = []
    for target in LINK.findall(doc_text):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue
        path = (base / target.split("#", 1)[0]).resolve()
        if not path.exists():
            out.append(f"{target}: {path.relative_to(root) if root in path.parents else path} does not exist")
    return out


def test_the_relative_links_of_the_console_readme_exist() -> None:
    body = text(CONSOLE_README)
    assert len(LINK.findall(body)) >= 2, "the readme links to the ADR and the design"
    assert link_problems(body, CONSOLE_README.parent, ROOT) == []
    for path in (HANDOFF, RESULTS, M8_PLAN, ADR72):
        assert link_problems(text(path), path.parent, ROOT) == [], rel(path)


def cli_tree() -> object:
    from mlops_factory.cli.main import app

    return typer.main.get_command(app)


def leaf_options(command: object, path: list[str]) -> frozenset[str] | None:
    node = command
    for part in path:
        subs = getattr(node, "commands", None) or {}
        if part not in subs:
            return None
        node = subs[part]
    opts: set[str] = set()
    for p in getattr(node, "params", []):
        opts.update(o for o in getattr(p, "opts", []) if o.startswith("-"))
        opts.update(o for o in getattr(p, "secondary_opts", []) if o.startswith("-"))
    return frozenset(opts)


SPAN = re.compile(r"`([^`\n]+)`")


def option_problems(doc_text: str, name: str, command: object) -> list[str]:
    """`factory console serve ...` spans must name real options; `--require-login` must be one of them."""
    out = []
    serve = leaf_options(command, ["console", "serve"]) or frozenset()
    for no, line in enumerate(doc_text.splitlines(), 1):
        for span in [*SPAN.findall(line), line.strip()]:
            tokens = span.split()
            if "factory" not in tokens:
                continue
            rest = tokens[tokens.index("factory") + 1 :]
            if rest[:2] != ["console", "serve"]:
                continue
            for tok in rest[2:]:
                if tok.startswith("--") and tok.split("=")[0].strip("`,;|") not in serve:
                    out.append(f"{name}:{no}: `factory console serve` has no option {tok}")
                if not tok.startswith("-") or tok.startswith("#"):
                    break
    return out


# the documents that keep the M8 (or M7) text: they may still name the option M9 removed, and only that one
HISTORICAL_DOCS = frozenset({ADR71, ADR72, M8_PLAN, RESULTS, HANDOFF})


def test_require_login_is_gone_and_the_documents_name_only_real_serve_options() -> None:
    command = cli_tree()
    serve = leaf_options(command, ["console", "serve"])
    assert serve == frozenset({"--host", "--port", "--as"}), (
        serve
    )  # M9: `--require-login` was removed, `--as` added
    cited = 0
    for path in ALL_DOCS:
        body = text(path)
        problems = option_problems(body, rel(path), command)
        if path in HISTORICAL_DOCS:  # the record of M8 says what M8 had
            problems = [x for x in problems if "--require-login" not in x]
        assert problems == [], rel(path)
        cited += sum(1 for line in body.splitlines() if "console serve" in line)
    assert cited >= 10


# ------------------------------------------------------------------------------- 5. limits and decisions
LIMIT_SECTIONS = ("限界", "未解決", "人の決定", "実装しなかった")
RESULT_LIMITS: dict[str, tuple[str, ...]] = {
    "the read opens to the other processes and users of the machine": (
        r"どのprocess",
        r"OSユーザー",
        r"--require-login",
    ),
    "no rate limit": (r"速度制限はない",),
    "reads are not audited": (r"監査に残らない",),
    "the registry check is stat then read": (r"`stat`の後に別に読む", r"uid"),
    "symlink": (r"symlink",),
    "the UI is English": (r"日本語化は未実施", r"英語"),
    "other browsers and OS are not checked": (r"Firefox・WebKit", r"Intel Mac", r"未確認"),
    "register_actor has no id rule": (r"`register_actor`", r"検証規則"),
    "the T08 deadline is a human decision": (r"T08の期限", r"1800秒", r"人の決定"),
    "the M5 candidates are pinned to code": (r"M5の候補", r"code固定"),
    "the absolute URI and static path limits": (r"絶対URI", r"%2e%2e"),
    "T08 is not run": (r"T08", r"未実施"),
}
DOC_LIMITS: dict[str, tuple[str, ...]] = {  # the ADR-0072 text, kept as written (M8)
    "the read opens to other processes and users": (r"OS\s*ユーザー", r"--require-login"),
    "no rate limit": (r"速度制限",),
    "the registry check is stat then read": (r"stat",),
    "symlink": (r"symlink",),
    "the UI is English": (r"日本語化",),
    "register_actor has no id rule": (r"検証規則",),
}
# M9: what the guide and design 17 state as limits (any process can operate; the hook is a hint; ...)
GUIDE_LIMITS: dict[str, tuple[str, ...]] = {
    "any process on the Mac can operate": (r"任意のプロセス", r"D-3"),
    "the hook is a hint, not a guarantee": (r"補助", r"保証ではありません"),
    "no rate limit": (r"速度制限",),
    "forwarding the port is out of scope": (r"転送",),
    "other browsers are not checked": (r"Firefox",),
    "the UI is English, no language switch": (r"言語の切替",),
}
DESIGN_LIMITS: dict[str, tuple[str, ...]] = {
    "any process can operate, D-3": (r"任意のプロセス|任意のローカルプロセス|どのプロセス", r"D-3"),
    "no self-approval protection": (r"自己承認", r"防げない"),
    "the registry check is stat then read": (r"stat",),
    "symlink": (r"symlink",),
    "no rate limit": (r"速度制限",),
}


def section_text(doc_text: str, parts: Iterable[str]) -> str:
    """The text of every `##` section whose title contains one of `parts`."""
    chunks = re.split(r"^## ", doc_text, flags=re.M)[1:]
    wanted = tuple(parts)
    return "\n".join(c for c in chunks if any(p in c.splitlines()[0] for p in wanted))


def limit_problems(body: str, name: str, required: Mapping[str, tuple[str, ...]]) -> list[str]:
    out = []
    for what, patterns in required.items():
        for pattern in patterns:
            if not re.search(pattern, body):
                out.append(f"{name}: lost the limit '{what}': {pattern}")
    return out


def test_the_results_keep_the_limits_and_the_decisions_that_are_a_humans() -> None:
    body = section_text(text(RESULTS), LIMIT_SECTIONS)
    assert len(body) > 1500, "the limit sections must be found"
    assert limit_problems(body, rel(RESULTS), RESULT_LIMITS) == []
    decisions = section_text(text(RESULTS), ("人の決定",))
    for word in ("actor idの検証規則", "T08の期限", "M5の候補", "Firefox"):
        assert word in decisions, f"the human decisions lost {word}"


def test_the_adr_and_the_guide_keep_the_limits() -> None:
    adr = section_text(text(ADR72), ("限界", "結果"))
    assert limit_problems(adr, rel(ADR72), DOC_LIMITS) == []
    guide = section_text(text(GUIDE), ("限界",))
    assert limit_problems(guide, rel(GUIDE), GUIDE_LIMITS) == []
    assert limit_problems(section_text(text(DESIGN17), ("限界",)), rel(DESIGN17), DESIGN_LIMITS) == []
    assert re.search(r"T08", adr) and re.search(r"M5|Firefox", adr)


def test_the_handoff_keeps_the_open_items() -> None:
    body = text(HANDOFF)
    for what in ("register_actor", "Firefox", "日本語化", "T08", "M5の候補"):
        assert what in body, f"the hand-off lost {what}"
    assert "人の決定" in body


def test_the_record_does_not_claim_an_acceptance_evaluation_was_run() -> None:
    claim = re.compile(r"受入(評価)?を(実行|実施)(した|しました|済み)")
    for path in ALL_DOCS:
        for no, line in enumerate(text(path).splitlines(), 1):
            if claim.search(line) and not any(w in line for w in ("ない", "ません", "未", "しない")):
                pytest.fail(f"{rel(path)}:{no}: {line.strip()[:100]}")
    assert re.search(r"受入評価を実行したか\s*\|\s*いいえ", text(RESULTS))


# ----------------------------------------------------------------------------- 6. mutation-style self-checks
ACTUAL = {"Z01": "done", "T08": "todo", "K06": "todo"}


def test_selfcheck_a_task_written_with_the_wrong_status_is_found() -> None:
    assert status_problems(claimed_statuses("| Z01 | spike | todo | evidence |"), ACTUAL)
    assert status_problems(claimed_statuses("| T08 | regression | done | x |"), ACTUAL)
    assert status_problems(claimed_statuses("T08（全件回帰）は done です。"), ACTUAL)
    assert status_problems(claimed_statuses("Z01・K06・T08は未実施。"), ACTUAL), "list: Z01 is done"
    assert status_problems(claimed_statuses("K06は done。"), ACTUAL), "todo task written as done"
    plan = "## Z01: spike\n\n- 結果（2026-11-23）：未実施。\n"
    assert status_problems(claimed_statuses(plan), ACTUAL)
    good = "| Z01 | spike | done | x |\n| T08 | r | **未実施** | |\n| K06 | k | 作成中 | |\n"
    assert status_problems(claimed_statuses(good), ACTUAL) == []
    assert len(claimed_statuses(good)) == 3
    assert status_problems(claimed_statuses("Z01は done、K06は作成中、T08（全件）は未実施。"), ACTUAL) == []
    k06 = frozenset({"K06"})
    assert status_problems(claimed_statuses("K06は作成中。"), {"K06": "done"}, k06) == [], "a dated snapshot"
    assert status_problems(claimed_statuses("K06は作成中。"), {"K06": "done"}), "not lenient: K06 is done"
    assert (
        status_problems(claimed_statuses("K06は作成中（2026-11-23）。"), {"K06": "done"}, dated_ok=k06) == []
    )
    assert status_problems(claimed_statuses("K06は作成中。"), {"K06": "done"}, dated_ok=k06), "undated"
    assert status_problems(claimed_statuses("T08は未実施。"), {"T08": "done"}), "T08 is done now"
    assert status_problems(claimed_statuses("前夜はT08は未実施だった。"), {"T08": "done"}) == [], "history"
    assert status_problems(claimed_statuses("T08は未実施。"), {"T08": "done"}, frozenset({"T08"})) == []


def test_selfcheck_a_todo_task_called_finished_is_found() -> None:
    assert overstated_sentences("T08（全件回帰）は完了した。", ["T08"])
    assert overstated_sentences("状態：実装済み。K06の整備は完了。", ["K06"])
    assert overstated_sentences("T08は未実施。", ["T08"]) == []
    assert overstated_sentences("T08が通ったら結果を更新する。", ["T08"]) == []
    assert overstated_sentences("Z01は完了。", ["T08"]) == [], "only the todo tasks are checked"
    assert overstated_sentences("実装済み。K06は作成中。", ["K06"]) == [], "another sentence"


def test_selfcheck_t08_todo_is_strict_and_done_requires_the_record() -> None:
    assert regression_passed_sentences("T08が通った。")
    assert regression_passed_sentences("M8の全件回帰が通過した。")
    assert regression_passed_sentences("全件回帰が通った。T08は未実施。"), (
        "another sentence still says it passed"
    )
    assert regression_passed_sentences("T08の全件回帰は成功した。")
    assert regression_passed_sentences("T08が通ったら、結果を更新する。") == []
    assert regression_passed_sentences("T08が通ったとは書けない。") == []
    assert regression_passed_sentences("T07の全件回帰は通過した。") == [], "T07 did pass"
    assert regression_passed_sentences("T08は未実施で、通過していない。") == []
    not_run = {"a.md": "T08は未実施。", "b.md": "全件回帰（T08）はまだ実行していない。"}
    assert t08_problems("todo", None, not_run, {}, []) == []
    assert t08_problems("todo", None, {"a.md": "T08は未実施。"}, {"o.md": "全件回帰が通った。"}, [])
    assert t08_problems("todo", None, {"a.md": "全件回帰が通った。T08は未実施。"}, {}, [])
    assert t08_problems("todo", None, {"a.md": "回帰の話だけ"}, {}, []), "T08 not mentioned"
    assert t08_problems("todo", None, {"a.md": "T08の記述はあるが別の話"}, {}, []), "does not say not run"
    assert t08_problems("in_progress", None, {"a.md": "T08は通過した"}, {}, []), "only done relaxes the rule"
    ok = {"status": "pass", "reasons": []}
    said = "T08は2026-11-23に通過した（終了コード0）。"
    assert t08_problems("done", ok, {"r.md": said}, {}, ["r.md"]) == []
    assert t08_problems("done", None, {"r.md": said}, {}, ["r.md"]), "done without evidence"
    assert t08_problems("done", {"status": "fail", "reasons": ["x"]}, {"r.md": said}, {}, ["r.md"])
    assert t08_problems("done", ok, {"r.md": said}, {}, ["missing.md"]), "the reporting document is missing"
    assert t08_problems("done", ok, {"r.md": "T08は未実施。"}, {}, ["r.md"]), "stale: not run"
    assert t08_problems("done", ok, {"r.md": said + "\nT08は未実施。"}, {}, ["r.md"]), "stale line"
    assert t08_problems("done", ok, {"r.md": said + "\n前夜はT08が未実施だった。"}, {}, ["r.md"]) == []
    assert t08_problems("done", ok, {"r.md": "回帰の話"}, {}, ["r.md"]), "T08 not said to be done"


def test_selfcheck_the_stale_statements_are_found_outside_require_login_and_history() -> None:
    bad = [
        "閲覧にもログインが要ります。",
        "ブラウザで開くと、まずトークンの入力画面が出ます。",
        "ブラウザを開くとまずトークン入力の壁が出る。",
        "既定で `no_actors` で拒否される。",
        "actor が 1 件も無いと、閲覧だけでも起動しません。",
        "actor が 1 件も無いと終了 4 で拒否されます。",
        "コンソールの起動には actor の登録が必要です。",
        "GET の読取りは 401 `not_authenticated` を返します。",
        "既定では閲覧も 401 になります。",
        "ログインしないと画面が見えません。",
        "Reads need a session.",
        "A sign-in wall is shown first.",
        "token なしでは何も見えない。",
    ]
    for sentence in bad:
        assert stale_problems(sentence, "x"), sentence
    allowed = [
        "`--require-login` のときだけ、actor が 1 件も無いと終了 4（`no_actors`）で拒否されます。",
        "`--require-login` では閲覧にもログインが要ります。",
        "以前は、actor が 1 件も無いと `no_actors` で起動しませんでした。",
        "M7 の記録は 401（`not_authenticated`）でした。",
        "2026-11-23 の記録では、閲覧に認証が要った（`no_actors`）。",
        "閲覧にはログインが要りません。",
        "閲覧は認証なしです。書込みは 401 です。",
        "ログイン画面の全面の壁をなくした。",
        "Reads need no session.",
        "`--require-login` restores the sign-in wall.",
        "書込みは認証なしでは 401 になる。",
    ]
    for sentence in allowed:
        assert stale_problems(sentence, "x") == [], sentence


def test_selfcheck_the_stale_check_judges_per_paragraph_and_row_not_per_document() -> None:
    """A unit that mentions `--require-login` or history does not excuse the next unit."""
    doc = (
        "| 理由 | 意味 |\n|---|---|\n"
        "| `no_actors` | `--require-login` で起動し actor が無い |\n"
        "| `no_actors` | 既定で起動に失敗する |\n"
    )
    problems = stale_problems(doc, "x")
    assert len(problems) == 1 and ":4:" in problems[0]
    paragraphs = "`--require-login` の説明。\n\n既定では `no_actors` で拒否される。\n"
    assert stale_problems(paragraphs, "x")
    items = "- `--require-login` で `no_actors`。\n- 既定で `no_actors`。\n"
    assert len(stale_problems(items, "x")) == 1
    fenced = (
        "```bash\nuv run factory console serve --require-login\n"
        "uv run factory console serve  # no_actors\n```\n"
    )
    assert len(stale_problems(fenced, "x")) == 1
    quote = "> 以前の記録（`not_authenticated`）\n>\n> 既定は `not_authenticated`\n"
    assert len(stale_problems(quote, "x")) == 1
    assert len(units("a\nb\n\n- c\n  d\n| e |\n")) == 3
    section = (
        "### 3.1 `--require-login`\n\n閲覧にもセッションが要ります。\n\n"
        "### 4. 画面\n\n閲覧にもセッションが要ります。\n"
    )
    assert len(stale_problems(section, "x")) == 1, "only the section about the option is exempt"
    dated = "2026-11-23 の記録では `no_actors` だった。既定では `no_actors` で拒否される。"
    assert len(stale_problems(dated, "x")) == 1, "history excuses its own sentence, not the next one"
    assert stale_problems("2026-11-23 に、既定では `no_actors` で拒否される。", "x"), (
        "a date alone is not history"
    )


def test_selfcheck_an_open_write_stated_without_the_limit_is_found() -> None:
    bad = [
        "書込みも認証なしでできる。",
        "停止・解除・取消は、ログイン不要でできます。",
        "操作にはログインが要りません。",
        "認証なしで操作できる。",
        "Writes need no session.",
    ]
    for sentence in bad:
        assert open_write_without_the_limit_problems(sentence, "x"), sentence
    limit = "このMacの任意のプロセスが操作できます。"
    for sentence in bad:
        assert open_write_without_the_limit_problems(sentence + limit, "x") == [], sentence
        far = f"## 操作\n\n{sentence}\n\n## 限界\n\n{limit}\n"
        assert open_write_without_the_limit_problems(far, "x"), f"the limit in another section: {sentence}"
    quiet = [
        "書込みを認証なしにしない。",  # a sentence that does not say writes need no authentication
        "閲覧にはログインが要りません。",
        "Writes always need a sign-in.",
        "メッセージ本文は表示しない。",
    ]
    for sentence in quiet:
        assert open_write_without_the_limit_problems(sentence, "x") == [], sentence


def test_selfcheck_the_scope_needs_the_no_login_statements() -> None:
    full = (
        "ログインはありません。閲覧も操作も認証なしです。操作は、起動時に決まる操作の主体として実行されます。"
        "`--require-login` は廃止しました。"
    )
    assert scope_problems(full, "x") == []
    assert scope_problems(full.replace("ログインはありません。", ""), "x") == [], (
        "`認証なし` says it for both"
    )
    no_open = full.replace("ログインはありません。閲覧も操作も認証なしです。", "")
    assert scope_problems(no_open, "x"), "no statement about reading or operating"
    assert scope_problems("ログインはありません。", "x"), (
        "reading only: the operations are not said to be open"
    )
    assert scope_problems(full + "\n`--require-login` で戻せます。", "x", history=True) == [], "M8 text"
    assert scope_problems(full.replace("操作は、起動時に決まる操作の主体として実行されます。", ""), "x")
    assert scope_problems(full.replace("廃止しました", "で従来の動きに戻せます"), "x"), (
        "the option as present"
    )
    assert scope_problems(full.replace("`--require-login` は廃止しました。", ""), "x") == [], (
        "unnamed is fine"
    )
    english = (
        "Reads need no session; operations are carried out without authentication as the operating subject. "
        "`--require-login` was removed."
    )
    assert scope_problems(english, "x") == []
    assert scope_problems("The console shows screens.", "x")
    assert scope_problems(full + "\n`factory console serve --require-login` で戻せます。", "x"), (
        "a second mention"
    )


def test_selfcheck_a_missing_citation_and_a_circle_for_a_todo_task_are_found() -> None:
    assert citation_problems("`tests/unit/test_no_such_file.py::test_x`", "x", ROOT)
    assert citation_problems("`tests/unit/test_k06_m8_docs.py::test_no_such_node`", "x", ROOT)
    assert citation_problems("`test_no_such_test_anywhere`", "x", ROOT)
    assert citation_problems("`nothing.spec.ts`", "x", ROOT)
    assert citation_problems("`test_no_such_file_at_all.py`", "x", ROOT)
    ok = (
        "`tests/unit/test_k06_m8_docs.py::test_selfcheck_the_scope_needs_the_no_login_statements`、`open.spec.ts`、"
        "`test_y08_console_open_read.py::test_the_get_routes_are_the_reviewed_allowlist`"
    )
    assert citation_problems(ok, "x", ROOT) == []
    status = {"Y08": "done", "T08": "todo", "K06": "todo"}.get
    assert circle_task_problems("| 手順 | ◎ | T08 の `make verify` |", "x", status)
    assert circle_task_problems("◎ `tests/unit/test_k06_m8_docs.py`（K06）", "x", status)
    assert circle_task_problems("◎ Y08 の `make verify`。○ T08 の記録", "x", status) == [], "a ○ is not a ◎"
    assert circle_task_problems("△ T08 の記述", "x", status) == []
    assert circle_task_problems("◎ Y08 の検査、C16 の記録", "x", status) == []
    broken = "[a](../nowhere/none.md) [b](https://example.com/x) [c](#anchor) [d](README.md#top)"
    assert len(link_problems(broken, CONSOLE_README.parent, ROOT)) == 1
    assert link_problems("[ok](../docs/README.md)", CONSOLE_README.parent, ROOT) == []
    command = cli_tree()
    assert option_problems("`uv run factory console serve --no-such-flag`", "x", command)
    assert option_problems("`uv run factory console serve --require-login --port 8310`", "x", command), (
        "removed"
    )
    assert option_problems("`uv run factory console serve --as <actor-id> --port 8310`", "x", command) == []


def test_selfcheck_a_lost_limit_is_found() -> None:
    body = "どのprocess OSユーザー --require-login 速度制限はない 監査に残らない"
    required = {"a": (r"速度制限はない",), "b": (r"symlink",)}
    assert limit_problems(body, "x", required) == ["x: lost the limit 'b': symlink"]
    assert limit_problems(body + " symlink", "x", required) == []
    sections = "## 1. 結論\n\nx\n\n## 5. 限界\n\n速度制限\n\n## 6. 未解決\n\nstat\n\n## 8. 次\n\ny\n"
    picked = section_text(sections, ("限界", "未解決"))
    assert "速度制限" in picked and "stat" in picked and "結論" not in picked and "次" not in picked


def test_selfcheck_the_numbers_of_the_evidence_are_compared() -> None:
    evidence = {"Y08": {"scenarios": [{"id": "Y08-S1", "tests_passed": 13, "tests_matched": 13}]}}
    assert count_problems("| Y08 | done | S1 13/13 |", "x", evidence) == ([], 1)
    problems, n = count_problems("| Y08 | done | S1 13/14 |", "x", evidence)
    assert problems and n == 1
    assert count_problems("Y08-S1 12/13", "x", evidence)[0]
    assert count_problems("Y99 S1 1/1", "x", evidence) == ([], 0), "no evidence to compare: not counted"
    assert count_problems("| Y08 | done | S2 1/1 |", "x", evidence)[0], "a count with no evidence is wrong"
    row = "| Y08 | backend（K06 で直した） | done | pass、S1 12/13 |"
    assert count_problems(row, "x", evidence)[0], "a later id in the row must not hide the mismatch"


# ----------------------------- the state of K06 and T08 is not asserted outside the bookkeeping documents
def test_selfcheck_a_stable_document_must_not_assert_the_state_of_k06_or_t08() -> None:
    bad = [
        "T08（M8の全件回帰）は未実施です。",
        "K06（文書）は作成中です。",
        "T08は done。",
        "T08（全件回帰）が通った。",
        "K06は完了した。",
        "| K06 | 文書の整備 | 作成中 |",
        "| T08 | 全件回帰 | **未実施** |",
        "### 未実施\n\n- T08（M8の全件回帰）。\n",
    ]
    for doc in bad:
        assert volatile_assertion_problems(doc, "x"), doc
    allowed = [
        "K06・T08の状態の正本は `tasks/K06.yaml`・`tasks/T08.yaml`、結果は `tasks/evidence/<ID>.json` です。",
        "この文書は T08 の結果を主張しない。",
        "T08が通ったら、結果は `tasks/evidence/T08.json` に残る。",
        "2026-11-23 時点の記録では、K06 は作成中だった。",
        "H10・Y08は done です。",
        "### 未実施\n\n- Firefox・WebKit。\n",
        "| K06（この文書の整備） | 状態は`tasks/K06.yaml`が正本 | 結果は`tasks/evidence/K06.json` |",
    ]
    for doc in allowed:
        assert volatile_assertion_problems(doc, "x") == [], doc
    assert stable_problems({"a.md": "T08は未実施。"}, {"T08": "todo", "K06": "todo"}.__getitem__)
    assert stable_problems({"a.md": "T08は未実施。"}, {"T08": "done", "K06": "done"}.__getitem__)
    assert stable_problems({"a.md": "| Y08 | x | todo |"}, {"Y08": "done"}.__getitem__), "a done task, wrong"
    assert stable_problems({"a.md": "| Y08 | x | done |"}, {"Y08": "done"}.__getitem__) == []


def test_selfcheck_the_bookkeeping_documents_follow_the_state_of_k06_and_t08() -> None:
    results = "| K06 | k | 作成中 |\n| T08 | t | **未実施** |\n| Y08 | y | done |\n"
    states = {"K06": "todo", "T08": "todo", "Y08": "done"}
    assert record_problems(states.__getitem__, None, {"r.md": results}, {}, current=()) == []
    done_k06 = {**states, "K06": "done"}
    assert record_problems(done_k06.__getitem__, None, {"r.md": results}, {}, current=()), (
        "K06 作成中, undated"
    )
    dated = results.replace("| K06 | k | 作成中 |", "| K06 | k | 作成中（2026-11-23の記録） |")
    assert record_problems(done_k06.__getitem__, None, {"r.md": dated}, {}, current=()) == []
    done_t08 = {**states, "T08": "done"}
    ok = {"status": "pass", "reasons": []}
    assert record_problems(done_t08.__getitem__, ok, {"r.md": results}, {}, current=("r.md",))
    fixed = results.replace("**未実施**", "done（終了コード0）")
    assert record_problems(done_t08.__getitem__, ok, {"r.md": fixed}, {}, current=("r.md",)) == []
    assert record_problems(done_t08.__getitem__, None, {"r.md": fixed}, {}, current=("r.md",)), "no evidence"
    assert record_problems(states.__getitem__, None, {"r.md": fixed}, {}, current=()), (
        "T08 todo, written done"
    )


def test_selfcheck_the_bookkeeping_set_comes_from_the_layout() -> None:
    assert is_bookkeeping(ROOT / "docs/dev/report/x.md") and is_bookkeeping(ROOT / "tasks/X01.yaml")
    assert is_bookkeeping(ROOT / "docs/dev/handoff/x.md")
    assert not is_bookkeeping(ROOT / "README.md") and not is_bookkeeping(ROOT / "docs/dev/plan/m8.md")
    assert not is_bookkeeping(ROOT / "docs/dev/adr/0072-console-open-read.md")


def test_the_stable_documents_need_no_edit_when_k06_or_t08_changes_state() -> None:
    """Whatever the state of K06 and T08 becomes, the documents outside the bookkeeping set stay right
    (editing them would make the T08 run stale, ADR-0064). The bookkeeping documents are the ones that
    move."""
    assert {RESULTS, HANDOFF} <= set(EDITABLE_DOCS)
    assert {README, DEVELOPMENT, DESIGN17, ADR72, M8_PLAN, GUIDE, CONSOLE_README} <= set(STABLE_DOCS)
    stable = {rel(p): text(p) for p in STABLE_DOCS}
    editable = {rel(p): text(p) for p in EDITABLE_DOCS}
    for k06 in ("todo", "done"):
        for t08 in ("todo", "done"):
            states = {t: task_status(t) for t in m8_tasks()} | {"K06": k06, "T08": t08}
            assert stable_problems(stable, states.__getitem__) == [], (k06, t08)
    now = {t: task_status(t) for t in m8_tasks()}
    flipped = now | {"T08": "done", "K06": "done"} if now["T08"] == "todo" else now | {"T08": "todo"}
    evidence = {"status": "pass", "reasons": []}
    assert record_problems(flipped.__getitem__, evidence, editable, stable, current=(rel(RESULTS),)), (
        "the bookkeeping documents are the ones that must follow a change of state"
    )
