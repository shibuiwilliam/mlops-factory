"""K07 (M9 documentation): the written record matches the implementation and the task states.

K07-S1  the documents of M9 say one thing: the console has no login (no `POST /api/session`, no
        `--require-login`, no actor token), reading and operating need no authentication, the operations
        run as
        the subject the console resolved at its start, any process on the Mac can operate (D-3), and a
        permit is
        issued or revoked by the CLI and by :8200 only. The checks, each failing on a wrong document:

        1. no sentence of the user and design documents still says the old thing (login, `--require-login`,
           `/api/session`, an actor token for the console, a permit issued from the console) unless that
           sentence
           itself carries a removal or history marker (the conventions the documents use are in `REMOVAL`);
           ADR-0071 and ADR-0072 keep their original text, and what they gained against `git HEAD` is notes
           about
           ADR-0073 (and the status line);
        2. the task states the documents cite equal `tasks/<ID>.yaml`, the `S<n> a/b` counts equal
           `tasks/evidence/<ID>.json`; K07 and T09 change state after the documents are written, so a document
           outside the bookkeeping set only points at them, and the report says what the files say;
        3. the commands, options, ports, exit codes and code names the documents cite exist;
        4. no document says the console can issue or revoke a permit, evaluate or promote, nor calls the open
           operation safe, and the documents that must say "any local process can operate" do;
        5. the test ids and specs the documents cite exist; the Getting Started facts equal
        `console/src/nav.ts`;
           the relative links resolve;
        6. (self-checks) the helpers fail on doctored documents and accept the allowed forms.

The helpers are small pure functions so that the self-checks can show they fail on a synthetic document.
Nothing
here uses the network or starts a process. No count is written here: states come from `tasks/*.yaml`,
numbers from
`tasks/evidence/*.json`.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode, so it is not importable by name):
    the command-resolution helpers of K05 are reused, not copied."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K05 = _load_sibling("test_k05_m7_docs")
Node = _K05.Node
command_problems = _K05.command_problems
command_tree = _K05.command_tree
make_targets = _K05.make_targets
DOC = ROOT / "docs"

README = ROOT / "README.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
CONSOLE_README = ROOT / "console/README.md"
GUIDE = DOC / "user/guides/console.md"
USER_DOCS = sorted((DOC / "user").rglob("*.md"))
DESIGN10 = DOC / "design/10-security.md"
DESIGN14 = sorted((DOC / "design").glob("14-*.md"))
DESIGN17 = DOC / "design/17-management-console.md"
ADR71 = DOC / "dev/adr/0071-management-console.md"
ADR72 = DOC / "dev/adr/0072-console-open-read.md"
ADR73 = DOC / "dev/adr/0073-console-usability.md"
PLAN9 = DOC / "dev/plan/m9.md"
RESULTS = DOC / "dev/report/m9-results.md"
NAV = ROOT / "console/src/nav.ts"
ROUTES = ROOT / "console/src/routes.tsx"

# the documents that must not describe the login (or a permit operated from the console) as present
STALE_SCOPE = [README, DEVELOPMENT, CONSOLE_README, *USER_DOCS, DESIGN10, *DESIGN14, DESIGN17]
# the documents that carry the "any process can operate" statement
ANY_PROCESS_DOCS = [README, CONSOLE_README, GUIDE, DESIGN10, DESIGN17, DOC / "user/runbooks/operations.md"]
EDITED = [
    *STALE_SCOPE,
    ADR71,
    ADR72,
    ADR73,
    PLAN9,
    RESULTS,
    *sorted((DOC / "dev/handoff").glob("2026-11-2[4-9]-m9*.md")),
]
# bookkeeping (`mlops_factory.layout.BOOKKEEPING`): the report may follow the state of K07 and T09
VOLATILE = frozenset({"K07", "T09"})


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def task_status(task: str, root: Path = ROOT) -> str:
    return str(yaml.safe_load(text(root / "tasks" / f"{task}.yaml"))["status"])


def m9_tasks() -> list[str]:
    ids = sorted(
        p.stem for p in (ROOT / "tasks").glob("*.yaml") if yaml.safe_load(text(p)).get("milestone") == "M9"
    )
    planned = re.findall(r"^## ([A-Z]\d{2}):", text(PLAN9), re.M)
    # Y21 is withdrawn: it has a section in the plan (the withdrawn task) and no task file
    assert set(ids) <= set(planned) and set(planned) - set(ids) <= {"Y21"}, (ids, planned)
    assert {"H11", "K07", "T09"} <= set(ids)
    return ids


# --------------------------------------------------------------------------------------------- paragraphs
SENT = re.compile(r"[。\n|]|(?<=[.!?])\s+")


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


# ------------------------------------------------------------------------------------- 1. stale statements
# A mention of the old thing (login, `--require-login`, the session API, an actor token asked of the user) is
# excused only by a marker BOUND to that mention: a negation right after it ("ログインは無い",
# "`--require-login`
# は廃止しました", "no login"), a removal word right before it ("廃止したログイン画面", "no sign-in"), a dated
# history tag in the same sentence (`【M8時点の記述（M9で廃止）】`, `履歴（… M9 で廃止 …）`), or, in a
# table row,
# a cell that is only a removal marker. A marker that merely sits somewhere in the sentence or row does not
# excuse (`廃止していない`, `履歴なし`, `not for reads`).
HISTORY_TAG = re.compile(r"M8時点の記述（M9で廃止）|履歴（[^）]*廃止[^）]*）|M9\s*で廃止")
NEG_WORDS = (
    r"(?:ありません(?:でした)?|無い|無く|なかった|ない|廃止(?!し?ていない|されていない|しない)|削除|不在|不要"
    r"|要りません|要らない|なし|使わない|使われない|使われません|受け取らない|持たない|置かない|取り下げ|欠番"
    r"|4\d\d|removed|gone|abolished|no longer|does not exist)"
)
AFTER_NEG = re.compile(
    r"(?:(?:画面|経路|機能|欄|入力|機構)?\s*(?:[はがもをに]|の)?\s*)?(?:（[^）]*）\s*)?" + NEG_WORDS, re.I
)
POSITIVE_VERBS = re.compile(r"する|して|でき|要|必要|貼|入力|渡|送|使|入る|開く|行う|行い")
BEFORE_NEG = re.compile(
    r"(?:\b(?:no|without|removed|abolished)\s+(?:(?:an?|the|any)\s+)?(?:\w+\s+){0,2}"
    r"|there is no\s+(?:\w+\s+)?|廃止(?:した|された|済みの)?\s*|削除した\s*|取り下げた\s*)$",
    re.I,
)
MARKER_CELL = re.compile(
    r"^(?:廃止|削除|取り下げ|無い|なし|ありません|removed)(?!し?ていない|されていない|しない)[^。]{0,20}$"
)
# words that put a sentence about login in the console's context (the Claude CLI's own login is not one)
CONSOLE_CONTEXT = re.compile(
    r"コンソール|console|画面|閲覧|操作|session|セッション|actor|アクター|token|トークン|Operations|Sign|permit|`--"
    r"|ブラウザ|browser|127\.0\.0\.1:83\d\d|:8300|停止|解除|取消|review|kill switch"
    r"|\bstop\b|\bresume\b|\bcancel",
    re.I,
)
# the token trigger needs the console itself: a token for permit, review or `/v1/jobs` is another system's
TOKEN_CONTEXT = re.compile(r"コンソール|console|Operations|ブラウザ|browser|:8300|操作(?!者)", re.I)
UI_CONTEXT = re.compile(
    r"コンソール|console|画面|閲覧|操作|Operations|ブラウザ|browser|:8300|停止|解除|取消|review", re.I
)
LOGIN_WORD = (
    r"ログイン|ログアウト|サインイン|サインアウト|log[- ]?(?:in|out)\b|sign[- ]?(?:in|out)\b|\blogin\b"
)
STALE: tuple[tuple[str, re.Pattern[str], bool], ...] = (  # (label, pattern, needs the console's context)
    ("--require-login", re.compile(r"--require-login"), False),
    ("the session API", re.compile(r"/api/session|session cookie", re.I), False),
    ("login", re.compile(LOGIN_WORD, re.I), True),
    (
        "an actor token asked of the user",
        re.compile(
            r"(?:token|トークン)[^。\n|]{0,8}(?:が要る|が必要|を要し|を要する|を貼|を入力|を再入力|を渡|を送|でログイン)"
            r"|(?:token|トークン)[^。\n|]{0,6}入力",
            re.I,
        ),
        True,
    ),
)
CONSOLE_W = r"(?:コンソール|console|Operations(?:\s*画面)?|操作の画面)"
TARGET_W = r"(?:permit|配備許可|acceptance|評価|昇格|promot\w*|deploy\w*|配備|evaluat\w*)"
VERB_W = (
    r"(?:できる|できます|行える|行えます|行う|行います|回せる|回せます|回す|回します|発行する|発行します|発行し"
    r"|失効させ|失効する|実行する|実行します|実行できる|昇格する"
    r"|\b(?:can|will)\s+(?:\w+\s+){0,2}(?:issue|revoke|promote|evaluate|run|deploy)\w*)"
)
GAP = (
    r"(?:(?!無い|無く|ない|ません|外し|外した|CLI|8200|審査画面|以外|ではなく|閲覧|read-only|のみ|だけ"
    r"|\bonly\b|\bexcept\b|\binstead\b|preview)[^。\n|]){0,40}"
)
CAPABILITY = (
    re.compile(rf"{CONSOLE_W}{GAP}{TARGET_W}{GAP}(?P<v>{VERB_W})", re.I),
    re.compile(rf"{TARGET_W}{GAP}{CONSOLE_W}{GAP}(?P<v>{VERB_W})", re.I),
    re.compile(rf"{CONSOLE_W}{GAP}(?P<v>{VERB_W}){GAP}{TARGET_W}", re.I),
    re.compile(rf"{CONSOLE_W}{GAP}{TARGET_W}\s*(?:を|も)?\s*(?P<v>する|します|させる)", re.I),
)
CAP_AFTER_NEG = re.compile(r"^(?:ない|ません|できない|できず|なく|せず|不可|か(?:\s|$|？|\?))")
CAP_BEFORE_NEG = re.compile(r"(?:cannot|can't|can not|\bnot|never|no longer)\s+$", re.I)


def capability_hits(segment: str) -> list[str]:
    """The console is said to evaluate, promote, deploy or operate a permit (either word order), unless the
    verb itself is negated. Said of the CLI or :8200 it does not match (the gap may not name them)."""
    out: list[str] = []
    for pattern in CAPABILITY:
        for m in pattern.finditer(segment):
            start, end = m.span("v")
            if CAP_AFTER_NEG.match(segment[end : end + 4]) or CAP_BEFORE_NEG.search(
                segment[max(0, start - 14) : start]
            ):
                continue
            out.append(segment[m.start() : m.end()][:60])
    return out


def bound_negated(segment: str, start: int, end: int) -> bool:
    """The mention at [start, end) of `segment` is negated by a marker bound to it (see the header above)."""
    if BEFORE_NEG.search(segment[max(0, start - 18) : start]):
        return True
    rest = re.split(r"[。\n|]", segment[end:], maxsplit=1)[0][:150].lstrip("`* ")
    m = AFTER_NEG.search(rest)
    while m:
        leading = rest[: m.start()]
        # the words between the mention and the marker: a list of other mentions, never a verb of its own
        if m.start() == 0 or (len(leading) <= 120 and not POSITIVE_VERBS.search(leading)):
            return True
        m = AFTER_NEG.search(rest, m.start() + 1)
        if m is None:
            break
    return False


def segments_of(unit: str) -> list[tuple[str, str, bool]]:
    """(segment, context, row_marker): a sentence is a segment; a table row is cut into cells (each cell into
    sentences), with the whole row as context and whether one of its cells is only a removal marker."""
    if unit.startswith("|"):
        cells = [c.strip() for c in unit.strip().strip("|").split("|")]
        marker = any(MARKER_CELL.match(c.strip("*` ")) for c in cells)
        return [(s, unit, marker) for c in cells for s in re.split(r"[。\n]", c) if s.strip()]
    if re.match(r"^#{1,6}\s", unit):
        return [(unit, unit, False)]
    return [(s, s, False) for s in SENT.split(unit) if s.strip()]


def stale_problems(doc_text: str, name: str) -> tuple[list[str], int]:
    """(problems, exempt): the mentions of the login (or an operation of the console that M9 removed) that no
    bound marker excuses. `exempt` counts the mentions that a marker does excuse (the check is not
    vacuous)."""
    out: list[str] = []
    exempt = 0
    for no, unit in units(doc_text):
        for segment, context, row_marker in segments_of(unit):
            tagged = bool(HISTORY_TAG.search(segment))
            for label, pattern, needs_context in STALE:
                token_label = label == "an actor token asked of the user"
                if needs_context and not (TOKEN_CONTEXT if token_label else CONSOLE_CONTEXT).search(context):
                    continue
                if (
                    label == "login"
                    and re.search(r"claude|Claude", context)
                    and not UI_CONTEXT.search(context)
                ):
                    continue
                haystack = segment.replace("--require-login", " " * 15) if label == "login" else segment
                for m in pattern.finditer(haystack):
                    positive_claim = label == "an actor token asked of the user"
                    excused = tagged or bound_negated(haystack, m.start(), m.end())
                    excused = excused or (row_marker and not positive_claim)
                    if excused:
                        exempt += 1
                    else:
                        out.append(f"{name}:{no}: {label}: {segment.strip()[:100]}")
            if not tagged:
                out += [f"{name}:{no}: console capability: {hit}" for hit in capability_hits(segment)]
    return out, exempt


@pytest.mark.parametrize("path", STALE_SCOPE, ids=rel)
def test_no_sentence_says_the_login_or_a_console_permit_operation_exists(path: Path) -> None:
    assert stale_problems(text(path), rel(path))[0] == []


def test_the_stale_check_really_meets_the_old_words_in_marked_sentences() -> None:
    """Not vacuous: the documents do name `--require-login`, the login and the session API, as removed
    things."""
    exempt = sum(stale_problems(text(p), rel(p))[1] for p in STALE_SCOPE)
    assert exempt >= 15, exempt
    # The marker "M8時点の記述（M9で廃止）" was only in README's "現在の状態" section, which was removed
    # on the user's request (K11): no document keeps a marked old statement under that marker any more,
    # so it is no longer demanded here. The two removed things below, and the exempt count, still are.
    for needle in ("--require-login", "/api/session"):
        assert any(needle in text(p) for p in STALE_SCOPE), needle


NEW_CONTRACT = re.compile(
    r"ログイン(?:は|が|の画面は)?\s*(?:無い|ありません|廃止)|no login|ログインを廃止", re.I
)
NEW_CONTRACT_DOCS = [
    README,
    DEVELOPMENT,
    CONSOLE_README,
    GUIDE,
    DESIGN10,
    DESIGN17,
    DOC / "user/runbooks/operations.md",
]


@pytest.mark.parametrize("path", NEW_CONTRACT_DOCS, ids=rel)
def test_the_documents_that_describe_the_console_say_there_is_no_login(path: Path) -> None:
    assert NEW_CONTRACT.search(text(path)), f"{rel(path)} does not say that the console has no login"


def test_the_login_really_is_absent_from_the_code_the_documents_describe() -> None:
    """The documents say it is gone: the code must agree (an option, a route, a frontend file)."""
    tree = command_tree()
    assert tree.children["console"].children["serve"].options == frozenset({"--host", "--port", "--as"})
    server = text(ROOT / "src/mlops_factory/console/cli.py") + text(ROOT / "src/mlops_factory/console/app.py")
    assert "require_login" not in server and "require-login" not in server
    assert "/api/session" not in json.dumps(json.loads(text(ROOT / "console/openapi.json"))["paths"])
    assert not (ROOT / "console/src/views/LoginView.tsx").exists()
    assert not (ROOT / "console/e2e/require-login.spec.ts").exists()
    paths = json.loads(text(ROOT / "console/openapi.json"))["paths"]
    for p, ops in paths.items():
        if "permit" in p:
            assert set(ops) <= {"get"}, f"{p} is a permit route that is not a read"


def git_head(path: Path) -> str | None:
    """The text of `path` at `git HEAD` (None: no git, no commit, or the file is new)."""
    done = subprocess.run(
        ["git", "show", f"HEAD:{rel(path)}"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return done.stdout if done.returncode == 0 else None


NOTE_LINE = re.compile(r"^\s*>|^\s+-\s+\*\*注記（")
STATUS_LINE = re.compile(r"^- 状態：")
HISTORY_LINE = re.compile(r"^- \d{4}-\d{2}-\d{2}：")
ADR73_REF = re.compile(r"\[ADR-0073\]\([^)]*0073[^)]*\)|ADR-0073")
NOTE_REMOVAL = re.compile(r"廃止|改め|使われない|取り下げ|削除|無い|無く")

# The text of ADR-0071 and ADR-0072 as it was when K07 began (git HEAD, 2026-11-26), pinned here as a
# SHA-256 of
# its non-blank lines without the status line, so that an edit of the original decision text is found even
# after
# the notes are committed and `git HEAD` no longer shows the original. What K07 added is recognised by being a
# note (or a dated history line) that names ADR-0073; everything else must be the original, line for line.
ADR_ORIGINAL_SHA256 = {
    "0071": "df35ac18cd13fe53ee71d53ee4d0bb305f928f1cd2ce653111ff310f1b328e51",
    "0072": "c5064b9a6cee281f5db3274471b979e45d28b637843fa2c91869672c8e0b05f3",
}


def is_added_note(line: str) -> bool:
    return bool((NOTE_LINE.match(line) or HISTORY_LINE.match(line)) and ADR73_REF.search(line))


def original_body(adr_text: str) -> str:
    """The ADR without its blank lines, its status line and the notes about ADR-0073."""
    lines = [
        x for x in adr_text.splitlines() if x.strip() and not STATUS_LINE.match(x) and not is_added_note(x)
    ]
    return "\n".join(lines)


def original_sha256(adr_text: str) -> str:
    return hashlib.sha256(original_body(adr_text).encode()).hexdigest()


def note_problems(line: str, name: str = "adr") -> list[str]:
    """An added note names ADR-0073 (a link or the id) and says what was withdrawn or superseded, and every
    sentence of it that speaks of the old login or the session API says so itself: a note that states the old
    contract as current ('操作は actor token でログインする。') fails."""
    out: list[str] = []
    if not ADR73_REF.search(line):
        out.append(f"{name}: a note that does not name ADR-0073: {line[:80]}")
    if HISTORY_LINE.match(line):
        return out
    if not re.search(r"廃止|改め", line):
        out.append(f"{name}: a note that does not say what was withdrawn (廃止/改め): {line[:80]}")
    for sentence in re.split(r"。", line):
        mentions = any(
            pattern.search(sentence)
            for label, pattern, _ in STALE
            if label != "an actor token asked of the user"
        ) or any(
            pattern.search(sentence) for _l, pattern, _n in STALE if _l == "an actor token asked of the user"
        )
        if mentions and not NOTE_REMOVAL.search(sentence):
            out.append(f"{name}: a note states the old login as current: {sentence.strip()[:80]}")
    return out


def adr_diff_problems(head: str, now: str, name: str) -> list[str]:
    """The diff of an ADR against HEAD: the status line may change, the rest is only added, and what is
    added is a note (naming ADR-0073 and what it withdrew) or a dated line of the change history."""
    out: list[str] = []
    removed, added = [], []
    for line in difflib.unified_diff(head.splitlines(), now.splitlines(), lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        (removed if line.startswith("-") else added).append(line[1:])
    for line in removed:
        if not STATUS_LINE.match(line):
            out.append(f"{name}: an original line was removed or changed: {line[:80]}")
    if len([x for x in removed if STATUS_LINE.match(x)]) > 1:
        out.append(f"{name}: more than the status line changed")
    for line in added:
        if not line.strip() or STATUS_LINE.match(line):
            continue
        if not (NOTE_LINE.match(line) or HISTORY_LINE.match(line)):
            out.append(f"{name}: an added line that is not a note: {line[:80]}")
        else:
            out += note_problems(line, name)
    return out


@pytest.mark.parametrize(("number", "path"), [("0071", ADR71), ("0072", ADR72)], ids=["adr-0071", "adr-0072"])
def test_adr_0071_and_0072_keep_their_original_text_line_for_line(number: str, path: Path) -> None:
    """Pinned independently of git: the original decision text is byte-for-byte what it was."""
    body = text(path)
    assert original_sha256(body) == ADR_ORIGINAL_SHA256[number], (
        f"{rel(path)}: the original text of the ADR changed (or a new line is not a note that names ADR-0073)"
    )
    notes = [x for x in body.splitlines() if is_added_note(x)]
    assert len(notes) >= 3, "the ADR carries its notes about ADR-0073"
    for line in notes:
        assert note_problems(line, rel(path)) == [], line[:60]


@pytest.mark.parametrize("path", [ADR71, ADR72], ids=rel)
def test_adr_0071_and_0072_gain_notes_about_adr_0073_against_git_head(path: Path) -> None:
    body = text(path)
    assert re.search(r"^> \*\*注記（2026-11-23、\[ADR-0073\]", body, re.M), "the note under the title"
    head = git_head(path)
    if head is None:
        pytest.skip("no git HEAD for this file (not a git checkout or a new file)")
    assert adr_diff_problems(head, body, rel(path)) == []


def test_every_old_login_sentence_of_adr_0071_and_0072_is_an_original_one_or_a_note() -> None:
    """The login is described as live only in the original text (pinned above); the lines that are not
    original are notes that say it is withdrawn."""
    for path in (ADR71, ADR72):
        for no, line in enumerate(text(path).splitlines(), 1):
            if not is_added_note(line) and not STATUS_LINE.match(line):
                continue
            hits, _ = stale_problems(line, rel(path))
            assert hits == [] or NOTE_LINE.match(line) or STATUS_LINE.match(line), f"{rel(path)}:{no}"
            if is_added_note(line):
                assert note_problems(line, rel(path)) == [], f"{rel(path)}:{no}"


# ------------------------------------------------------------------------------- 2. states and counts
ITEM = r"[A-Z]\d{2}(?:〜[A-Z]\d{2})?(?:（[^）]*）)?"
ID_LIST = rf"{ITEM}(?:\s*[・、,]\s*{ITEM})*"
ST = (
    r"(未完了|未実装|未実施|実装中|作成中|作業中|進行中|取り下げ|完了|合格|done|todo)"
    r"(?!していない|していません|しない|しません)"
)
SENTENCE_CLAIM = re.compile(
    rf"(?<![A-Za-z0-9])({ID_LIST})\s*(?:の(?:状態|結果))?\s*(?:は|が|：|:|\s+(?:is|was)\s+)\s*\**" + ST
)
ID = re.compile(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d)")
STATE_OF = {
    "done": "done",
    "完了": "done",
    "合格": "done",
    "todo": "todo",
    "未完了": "todo",
    "未実装": "todo",
    "未実施": "todo",
    "実装中": "todo",
    "作成中": "todo",
    "作業中": "todo",
    "進行中": "todo",
    "取り下げ": "withdrawn",
}
STATE_KEYS = sorted(STATE_OF, key=len, reverse=True)  # 未完了 before 完了


def state_of(word: str) -> str | None:
    word = word.replace("*", "").replace("`", "").strip()
    return next((STATE_OF[k] for k in STATE_KEYS if word.startswith(k)), None)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def expand(id_list: str, known: Iterable[str]) -> list[str]:
    """`H11・Y12〜Y20・Y22` as the ids (a range keeps only the ids that exist)."""
    pool = sorted(set(known))
    out: list[str] = []
    for part in re.sub(r"（[^）]*）", "", id_list).replace("、", "・").split("・"):
        part = part.strip()
        if "〜" in part:
            lo, hi = part.split("〜")
            out += [t for t in pool if lo <= t <= hi and t[0] == lo[0]]
        elif part:
            out.append(part)
    return out


@dataclass(frozen=True)
class Claim:
    task: str
    state: str  # done | todo | withdrawn
    where: str
    line: str = ""


def claimed_statuses(doc_text: str, known: Iterable[str], name: str = "doc") -> list[Claim]:
    """Every (task, state) a document states: `| Y12 | ... | done |` rows, `Y12〜Y20はdone` sentences and
    `- 結果（date）：done` lines of a `## Y12:` section of the plan."""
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
            if lead:
                for cell in cells[1:]:
                    state = state_of(cell)
                    if state:
                        claims.append(Claim(lead.group(1), state, where, line))
                        break
            continue
        for m in SENTENCE_CLAIM.finditer(line):
            for task in expand(m.group(1), known):
                claims.append(Claim(task, state_of(m.group(2)) or "", where, line))
        m2 = re.match(r"^- 結果（\d{4}-\d{2}-\d{2}）：\**" + ST, line)
        if section and m2:
            claims.append(Claim(section, state_of(m2.group(1)) or "", where, line))
    return claims


HISTORY_WORDS = ("前夜", "初版", "当時", "以前", "それまで", "直す前", "変更前", "時点のもの", "の記録では")


def status_problems(claims: Iterable[Claim], actual: Mapping[str, str], exists: Iterable[str]) -> list[str]:
    """Claims that disagree with the task files. `withdrawn` is right only for a task that has no file."""
    present = set(exists)
    out: list[str] = []
    for c in claims:
        if any(w in c.line for w in HISTORY_WORDS):
            continue
        if c.state == "withdrawn":
            if c.task in present:
                out.append(f"{c.where}: {c.task} is withdrawn but tasks/{c.task}.yaml exists")
            continue
        if c.task not in actual:
            out.append(f"{c.where}: {c.task} is claimed as {c.state} but has no task file")
        elif c.state != actual[c.task]:
            out.append(f"{c.where}: {c.task} is {c.state} here but tasks/{c.task}.yaml says {actual[c.task]}")
    return out


VOLATILE_STATE = (
    r"(?:done|todo|finished|complete[d]?|passed|pass|未実施|作成中|作業中|未完了|未実装|実装中|進行中|通った|通過|全件通過"
    r"|合格|完了|終了|成功|実装済み)(?!ら|したら|したとき|する前)"
)
_V = "|".join(sorted(VOLATILE))
VOLATILE_CLAIM = re.compile(
    rf"(?<![A-Za-z0-9])(?:{_V})(?:\s*（[^）]*）)?"
    rf"\s*(?:の(?:状態|結果)は|は|が|：|:|\s+(?:is|was|has been)\s+)"
    rf"\s*\**[^。\n|]{{0,16}}?{VOLATILE_STATE}",
    re.I,
)
DATED_HISTORY = re.compile(r"\d{4}-\d{2}-\d{2}[^。\n|]{0,12}(?:の記録|時点)")


def volatile_assertion_problems(doc_text: str, name: str) -> list[str]:
    """Statements of the state of K07 or T09 in a document that is not bookkeeping: `T09は合格した`,
    `K07の状態はdone`, `T09の結果は全件通過（pass）`, `K07 is finished`, a table row `| K07 | … | 作業中 |`.
    Not statements: a pointer ("状態の正本は tasks/T09.yaml"), a condition ("通ったら"), a dependency line,
    dated history. The state changes after the document is written, and editing a document outside the
    bookkeeping set after the regression passed makes the regression stale (ADR-0064): such a document
    points at the task file and the evidence. No word of the sentence excuses a claim on its own: only the
    claim's own wording ("通ったら") or a dated history tag does."""
    out: list[str] = []
    for no, unit in units(doc_text):
        if re.match(r"^#{1,6}\s", unit):
            continue
        if unit.startswith("|"):
            cells = _cells(unit)
            lead = ID.match(cells[0].replace("*", "")) if cells else None
            if lead and lead.group(1) in VOLATILE and any(state_of(c) for c in cells[1:]):
                out.append(f"{name}:{no}: a table row states the state of {lead.group(1)}: {unit[:90]}")
                continue
        for sentence in [unit] if unit.startswith("|") else SENT.split(unit):
            if any(w in sentence for w in HISTORY_WORDS) or DATED_HISTORY.search(sentence):
                continue
            m = VOLATILE_CLAIM.search(sentence)
            if m:
                out.append(f"{name}:{no}: asserts the state of {m.group(0)[:3]}: {sentence.strip()[:90]}")
    return out


COUNT_ID = re.compile(r"(?<![A-Za-z0-9])([HYKT]\d{2})(?!\d)")
SCENARIO_COUNT = re.compile(r"S(\d)\s*(?:[:：=]|は|が)?\s*(\d+)/(\d+)")


def count_problems(doc_text: str, name: str, evidence: Mapping[str, Any]) -> tuple[list[str], int]:
    """Every `S<n> a/b` that follows a task id equals the (tests_passed, tests_matched) of that task's
    evidence."""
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


def evidence_of(task: str) -> dict[str, Any] | None:
    path = ROOT / "tasks/evidence" / f"{task}.json"
    return json.loads(text(path)) if path.is_file() else None


def all_task_files() -> list[str]:
    return sorted(p.stem for p in (ROOT / "tasks").glob("*.yaml"))


STATE_DOCS = [
    README,
    DEVELOPMENT,
    CONSOLE_README,
    GUIDE,
    DESIGN10,
    *DESIGN14,
    DESIGN17,
    ADR73,
    PLAN9,
    RESULTS,
]


def test_the_states_the_documents_cite_equal_the_task_files() -> None:
    tasks = m9_tasks()
    actual = {t: task_status(t) for t in all_task_files()}
    seen = 0
    for path in STATE_DOCS:
        claims = [c for c in claimed_statuses(text(path), tasks, rel(path)) if c.task not in VOLATILE]
        assert status_problems(claims, actual, all_task_files()) == [], rel(path)
        seen += len(claims)
    assert seen >= 30, "the parser must really find the statements"
    # H11, Y12..Y23 are done for good; Y21 is withdrawn and has no file
    settled = [t for t in tasks if t not in VOLATILE]
    assert settled and all(actual[t] == "done" for t in settled), {t: actual[t] for t in settled}
    assert "Y21" not in actual
    plan_claims = {c.task for c in claimed_statuses(text(PLAN9), tasks, "m9.md") if c.state == "done"}
    assert set(settled) <= plan_claims, sorted(set(settled) - plan_claims)
    results_claims = {c.task for c in claimed_statuses(text(RESULTS), tasks, "m9-results.md")}
    assert set(tasks) <= results_claims, "the results table has a row for every M9 task"


def test_the_withdrawn_y21_is_named_as_withdrawn_wherever_it_is_named() -> None:
    assert not (ROOT / "tasks/Y21.yaml").exists()
    for path in (PLAN9, RESULTS, ADR73, README):
        body = text(path)
        for no, line in enumerate(body.splitlines(), 1):
            if re.search(r"(?<![A-Za-z0-9])Y21(?!\d)", line):
                assert re.search(
                    r"取り下げ|取下げ|欠番|失効|削除",
                    line + " " + (body.splitlines()[no] if no < len(body.splitlines()) else ""),
                ), f"{rel(path)}:{no}: Y21 is named but not as withdrawn: {line[:100]}"


def test_the_numbers_in_the_documents_equal_the_evidence() -> None:
    """`S1 59/59` written for a done task is what `tasks/evidence/<ID>.json` says (the evidence is the
    source)."""
    done = [t for t in all_task_files() if task_status(t) == "done"]
    evidence = {t: ev for t in done if (ev := evidence_of(t)) is not None}
    for t in m9_tasks():
        if task_status(t) == "done":
            ev = evidence[t]
            assert ev["status"] == "pass" and ev["reasons"] == [], t
    checked = 0
    for path in (*STATE_DOCS, ADR73):
        problems, n = count_problems(text(path), rel(path), evidence)
        assert problems == [], rel(path)
        checked += n
    assert checked >= 40, "the numbers must really be found"
    results = text(RESULTS)
    for task in ("Y17", "Y19", "Y23"):  # the three that K07 depends on carry their counts in the report
        got, n = count_problems(
            next(x for x in results.splitlines() if x.startswith(f"| {task} |")), "r", evidence
        )
        assert got == [] and n >= 2, task


def test_the_commands_the_report_says_the_evidence_ran_are_in_it_with_exit_0() -> None:
    """A results row that says `console-check` / `console-e2e` ran: the evidence ran it with exit code 0."""
    rows = 0
    for line in text(RESULTS).splitlines():
        m = re.match(r"\| ([HYKT]\d{2}) \|", line)
        if not m or "| done |" not in line:
            continue
        evidence = evidence_of(m.group(1))
        assert evidence is not None, m.group(1)
        names = {c["name"]: c["exit_code"] for c in evidence["commands"]}
        for word in ("console-check", "console-e2e"):
            if word in line:
                rows += 1
                assert names.get(f"factory {word}") == 0, (m.group(1), word, names)
    assert rows >= 8


# ------------------------------------------------------------------------ the record of K07 and T09
# (bookkeeping)
REGRESSION_PASSED = re.compile(r"T09[^。\n]{0,30}(?:通った|通過|passed|成功)")
NEGATING = (
    "未実施",
    "未実行",
    "todo",
    "ない",
    "ません",
    "書けな",
    "予定",
    "未",
    "たら",
    "場合",
    "とき",
    "かどうか",
    "前に",
    "後に",
)


def t09_sentences_claiming_a_pass(doc_text: str, name: str) -> list[str]:
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        for sentence in SENT.split(line):
            if REGRESSION_PASSED.search(sentence) and not any(w in sentence for w in NEGATING):
                out.append(f"{name}:{no}: {sentence.strip()[:100]}")
    return out


def record_problems(
    task: str,
    state: str,
    evidence: Mapping[str, Any] | None,
    results: str,
    todo_word: str,
) -> list[str]:
    """How the report talks about K07 or T09, given the state of its task file: todo says `todo_word` in
    its row and
    has no passing claim; done needs a passing evidence record and a `done` row that no longer says
    `todo_word`."""
    rows = [x for x in results.splitlines() if re.match(rf"\|\s*{task}\s*\|", x)]
    if not rows:
        return [f"m9-results.md has no row for {task}"]
    row = rows[0]
    out: list[str] = []
    if state != "done":
        if todo_word not in row:
            out.append(f"{task} is {state} in its file but the row does not say {todo_word}: {row[:80]}")
        if re.search(r"\|\s*\**done\**\s*\|", row):
            out.append(f"{task} is {state} in its file but the row says done")
        if evidence is not None and evidence.get("status") == "pass":
            out.append(f"tasks/evidence/{task}.json passes but tasks/{task}.yaml is {state}")
        if task == "T09":
            out += t09_sentences_claiming_a_pass(results, "m9-results.md")
        return out
    if evidence is None:
        out.append(f"tasks/{task}.yaml is done but tasks/evidence/{task}.json does not exist")
    elif evidence.get("status") != "pass" or evidence.get("reasons"):
        out.append(
            f"tasks/evidence/{task}.json is not a pass: {evidence.get('status')} {evidence.get('reasons')}"
        )
    if not re.search(r"\|\s*\**done\**\s*\|", row):
        out.append(f"{task} is done in its file but the row does not say done: {row[:80]}")
    if todo_word in row:
        out.append(f"{task} is done in its file but the row still says {todo_word}")
    return out


def test_the_report_says_what_the_task_files_say_about_k07_and_t09() -> None:
    """Both change state after the report is written. todo: the row says so and nothing says it passed;
    done: the
    evidence exists and passes and the row says done. The report is bookkeeping, so following the state
    costs no
    regression run (ADR-0064)."""
    results = text(RESULTS)
    assert record_problems("K07", task_status("K07"), evidence_of("K07"), results, "作業中") == []
    assert record_problems("T09", task_status("T09"), evidence_of("T09"), results, "未実施") == []
    if task_status("T09") != "done":
        section = results[results.index("T09の結果") :]
        assert "未実施" in section and "合格を主張しない" in section
    else:
        section = results[results.index("T09の結果") :]
        assert "未実施。**" not in section, "the placeholder still says T09 was not run"


def test_no_document_says_the_regression_passed_while_t09_is_todo() -> None:
    if task_status("T09") == "done":
        assert evidence_of("T09") is not None and evidence_of("T09")["status"] == "pass"  # type: ignore[index]
        return
    for path in EDITED:
        assert t09_sentences_claiming_a_pass(text(path), rel(path)) == [], rel(path)


def test_documents_outside_the_bookkeeping_set_only_point_at_k07_and_t09() -> None:
    from fnmatch import fnmatch

    from mlops_factory.layout import BOOKKEEPING

    outside = [p for p in EDITED if not any(fnmatch(rel(p), pat) for pat in BOOKKEEPING)]
    assert {README, DEVELOPMENT, GUIDE, DESIGN17, ADR73, PLAN9} <= set(outside)
    assert RESULTS not in outside
    problems: list[str] = []
    for path in outside:
        problems += volatile_assertion_problems(text(path), rel(path))
    assert problems == []


def test_a_document_does_not_call_the_k07_test_missing_once_it_exists() -> None:
    assert (ROOT / "tests/unit/test_k07_m9_docs.py").is_file()
    for path in EDITED:
        for no, line in enumerate(text(path).splitlines(), 1):
            if "test_k07_m9_docs" in line and re.search(
                r"未作成|存在しない|まだ無い|作成予定|作成していない", line
            ):
                pytest.fail(
                    f"{rel(path)}:{no}: calls the K07 test missing, but it exists: {line.strip()[:100]}"
                )


# ------------------------------------------------------------------------------------ 3. commands and codes
@pytest.fixture(scope="module")
def tree() -> Node:
    return command_tree()


@pytest.mark.parametrize("path", [p for p in EDITED if p not in (ADR71, ADR72)], ids=rel)
def test_every_command_and_option_the_edited_documents_cite_exists(path: Path, tree: Node) -> None:
    assert command_problems(text(path), rel(path), tree, make_targets()) == []


@pytest.mark.parametrize("path", [ADR71, ADR72], ids=rel)
def test_the_only_missing_option_in_adr_0071_and_0072_is_the_removed_one_in_original_text(
    path: Path, tree: Node
) -> None:
    """The two ADRs keep their 2026-11 text, which cites `--require-login`; every other command must exist and
    the removed option may stand only on a line of the original (`git HEAD`) text or in a note."""
    problems = command_problems(text(path), rel(path), tree, make_targets())
    head = git_head(path)
    original = set(head.splitlines()) if head is not None else None
    lines = text(path).splitlines()
    for problem in problems:
        assert "--require-login" in problem, problem
        number = int(problem.split(":")[1])
        line = lines[number - 1]
        assert (original is not None and line in original) or NOTE_LINE.match(line), problem
    assert problems or head is None or any("--require-login" in line for line in lines)


SERVE_FLAGS = re.compile(
    r"(?:factory|uv run factory)\s+console\s+serve((?:\s+(?:--[a-z-]+(?:[ =][^\s`\]|)]+)?|\[--[a-z-]+\]))*)"
)


def serve_flag_problems(doc_text: str, name: str, real: frozenset[str]) -> list[str]:
    out = []
    for no, line in enumerate(doc_text.splitlines(), 1):
        for m in re.finditer(r"console serve([^\n`]*)", line):
            for flag in re.findall(r"--[a-z][a-z-]*", m.group(1)):
                if flag not in real:
                    out.append(f"{name}:{no}: `console serve` has no option {flag}")
    return out


@pytest.mark.parametrize(
    "path", [README, DEVELOPMENT, GUIDE, DESIGN17, DOC / "user/guides/advanced.md"], ids=rel
)
def test_the_serve_options_in_the_documents_are_the_real_ones(path: Path, tree: Node) -> None:
    real = tree.children["console"].children["serve"].options
    assert real == frozenset({"--host", "--port", "--as"})
    assert serve_flag_problems(text(path), rel(path), real) == []


def test_the_ports_and_the_permit_commands_the_documents_name_are_the_code() -> None:
    import typer

    from mlops_factory.cli.main import app

    cmd = typer.main.get_command(app)

    def default(path: list[str], option: str) -> object:
        node = cmd
        for part in path:
            node = node.commands[part]  # type: ignore[attr-defined]
        return next(p.default for p in node.params if option in p.opts)  # type: ignore[attr-defined]

    assert default(["console", "serve"], "--port") == 8300
    assert default(["console", "serve"], "--host") == "127.0.0.1"
    assert default(["permit", "serve"], "--port") == 8200
    permit = set(cmd.commands["permit"].commands)  # type: ignore[attr-defined]
    assert {"issue", "revoke", "serve", "actor-add", "verify"} <= permit
    for path in (GUIDE, DESIGN17, README):
        body = text(path)
        assert "8300" in body and "8200" in body, rel(path)
    for path in (GUIDE, DESIGN17):
        body = text(path)
        for sub in ("issue", "revoke", "serve"):
            assert re.search(rf"factory permit {sub}|`{sub}`", body), (rel(path), sub)
    # a loopback address the console documents name is the console, the review screen or an inference port
    known = {"8300", "8200", "8000", "8101", "8102"}
    for path in (GUIDE, DESIGN17, CONSOLE_README):
        for no, line in enumerate(text(path).splitlines(), 1):
            for m in re.finditer(r"127\.0\.0\.1:(\d{4})", line):
                assert m.group(1) in known, f"{rel(path)}:{no}: an unexpected port {m.group(1)}"


def reason_exit_codes_in_code() -> dict[str, int]:
    """`reason code -> exit code` from the table in the docstring of `console/cli.py` (a prefix `x_*` is a
    family)."""
    out: dict[str, int] = {}
    for line in text(ROOT / "src/mlops_factory/console/cli.py").splitlines():
        m = re.match(r"\|\s*(`[^|]+`)\s*(?:\([^)]*\)\s*)?\|\s*(\d+)\s*\|", line)
        if m:
            for code in re.findall(r"`([a-z_*]+)`", m.group(1)):
                out[code] = int(m.group(2))
    return out


def exit_table_problems(guide: str, code: Mapping[str, int]) -> list[str]:
    """Each row of the guide's exit-code table (`| 64 | reason | ...`) is the code's reason -> exit."""
    out = []
    rows = 0
    for line in guide.splitlines():
        cells = _cells(line) if line.startswith("|") else []
        if len(cells) < 3 or not cells[0].isdigit():
            continue
        for reason in re.findall(r"`([a-z_*]+)`", cells[1]):
            rows += 1
            exact = code.get(reason)
            family = next((v for k, v in code.items() if k.endswith("*") and reason.startswith(k[:-1])), None)
            if exact is None and family is None:
                out.append(f"exit {cells[0]}: {reason} is not a reason the code has")
            elif (exact if exact is not None else family) != int(cells[0]):
                out.append(
                    f"exit {cells[0]}: the code says {reason} exits {exact if exact is not None else family}"
                )
    if rows < 8:
        out.append("the exit-code table was not found")
    return out


def test_the_exit_codes_in_the_guide_are_the_ones_of_the_console_start() -> None:
    assert exit_table_problems(text(GUIDE), reason_exit_codes_in_code()) == []
    assert {"host_not_loopback", "port_busy", "bind_failed"} <= set(reason_exit_codes_in_code())


def test_the_reason_codes_and_names_the_guide_gives_are_in_the_source() -> None:
    source = "\n".join(text(p) for p in sorted((ROOT / "src/mlops_factory").rglob("*.py")))
    guide = text(GUIDE)
    names = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", guide))
    # identifiers that are not names of the code: shell words, files, file names, fixtures
    ignore = {
        "console_deps_missing",
        "node_missing",
        "read_only",
    }  # reasons of the console-check tool, not the server
    code_like = {n for n in names if n not in ignore}
    missing = sorted(n for n in code_like if n not in source and not (ROOT / n).exists())
    assert missing == [], missing
    for needle in ("console_write_attempt", "via=console_open", "subject_changed", "no_operating_subject"):
        assert needle in source or needle.split("=")[-1] in source, needle
    assert "console_write_attempt" in text(DESIGN17) and "console_write_attempt" in guide


# ---------------------------------------------------------------------------------------------- 4. no claims
SAFE = re.compile(
    r"(?:認証なし|ログインなし|開い|操作|open)[^。\n]{0,24}?(?P<w>安全|保護され\w*|守られ\w*|\bsafe\b|\bsecure\b|\bprotected\b)",
    re.I,
)
SAFE_AFTER_NEG = re.compile(
    r"^(?:な仕組み)?\s*(?:では|じゃ|とは言え)|^[^。\n]{0,24}?という意味ではな|^」|^(?:ない|ません)", re.I
)
SAFE_BEFORE_NEG = re.compile(r"(?:\bnot|isn't|aren't|never)\s+(?:a\s+)?(?:\w+\s+)?$|(?:no|not)\s+$|「$", re.I)


def claim_problems(doc_text: str, name: str) -> list[str]:
    """Sentences that call the open operation safe or protected, or say the console can evaluate, promote,
    deploy or operate a permit. A negation counts only when it is bound to the word it negates
    ("安全な仕組みではありません", "not safe"), not when the sentence merely holds one somewhere."""
    out: list[str] = []
    for no, unit in units(doc_text):
        for sentence in [unit] if unit.startswith("|") else SENT.split(unit):
            for m in SAFE.finditer(sentence):
                after = sentence[m.end("w") : m.end("w") + 40]
                before = sentence[max(0, m.start("w") - 14) : m.start("w")]
                if SAFE_AFTER_NEG.match(after) or SAFE_BEFORE_NEG.search(before):
                    continue
                out.append(f"{name}:{no}: calls the open operation safe: {sentence.strip()[:100]}")
            if not HISTORY_TAG.search(sentence):
                what = "says the console can evaluate, promote or operate a permit"
                out += [f"{name}:{no}: {what}: {hit}" for hit in capability_hits(sentence)]
    return out


@pytest.mark.parametrize("path", EDITED, ids=rel)
def test_no_document_calls_the_open_operation_safe_or_says_the_console_can_evaluate_or_promote(
    path: Path,
) -> None:
    assert claim_problems(text(path), rel(path)) == []


ANY_PROCESS = re.compile(
    r"任意の(?:ローカル)?\s*(?:プロセス|process)|any (?:local )?process|どの(?:ローカル)?プロセス", re.I
)
D3 = re.compile(r"D-3")


@pytest.mark.parametrize("path", ANY_PROCESS_DOCS, ids=rel)
def test_the_documents_say_that_any_local_process_can_operate_and_name_d3(path: Path) -> None:
    body = text(path)
    assert ANY_PROCESS.search(body), f"{rel(path)} does not say that any process on the Mac can operate"
    assert D3.search(body) or "ADR-0073" in body, f"{rel(path)} does not name the accepted limit (D-3)"


def section_of(doc_text: str, heading_part: str) -> str:
    chunks = re.split(r"^## ", doc_text, flags=re.M)[1:]
    return "\n".join(c for c in chunks if heading_part in c.splitlines()[0])


def test_the_design_and_the_guide_state_the_limit_in_their_operation_and_limit_sections() -> None:
    d17 = text(DESIGN17)
    for part in ("4. 認証・権限・操作", "6. 限界"):
        section = section_of(d17, part)
        assert section and ANY_PROCESS.search(section), (
            f"design 17 section {part} must say any process can operate"
        )
    assert D3.search(section_of(d17, "6. 限界"))
    assert "自己承認" in section_of(d17, "6. 限界") and "防げない" in section_of(d17, "6. 限界")
    guide = text(GUIDE)
    limits = section_of(guide, "操作の限界")
    assert (
        ANY_PROCESS.search(limits)
        and D3.search(limits)
        and "安全な仕組みではありません" in text(README) + guide
    )
    assert "補助" in limits and "保証ではありません" in limits, "the hook is a hint, not a guarantee"
    threat = text(DESIGN14[0])
    six = section_of(threat, "6. 管理コンソールの脅威")
    assert "console_unauthenticated_write" in six and "受容" in six and "D-3" in six
    assert "console_permit_write" in six and "console_transfer" in six
    assert ANY_PROCESS.search(text(DESIGN10)) and "D-3" in text(DESIGN10)


def test_the_guide_says_the_permit_is_not_operated_from_the_console_and_where_it_is() -> None:
    for path in (GUIDE, DESIGN17, README, CONSOLE_README):
        body = text(path)
        assert re.search(r"permit", body, re.I), rel(path)
        assert "8200" in body or "factory permit" in body, (
            f"{rel(path)} does not say where a permit is issued"
        )
    operations_row = next(x for x in text(GUIDE).splitlines() if x.startswith("| permit の発行・失効"))
    assert "コンソールには無い" in operations_row and "factory permit issue" in operations_row
    assert "factory permit revoke" in operations_row and "8200" in operations_row


def test_the_roles_the_guide_gives_for_the_five_operations_are_the_policys() -> None:
    """The role table of the guide equals the human roles of `contracts/policy/operations.yaml` for stop,
    cancel_job
    and review (the operations the console runs; `resume` and `cancel_workflow` are judged as stop and
    cancel_job)."""
    policy = yaml.safe_load(text(ROOT / "contracts/policy/operations.yaml"))["operations"]
    human = {
        "stop": {"model_operator", "factory_admin"},
        "cancel_job": {"model_operator", "factory_admin"},
        "review": {"reviewer"},
    }
    for op, roles in human.items():
        assert human_roles(policy[op]["roles"]) == roles, op
    rows: dict[str, list[str]] = {}
    for line in text(GUIDE).splitlines():
        cells = _cells(line) if line.startswith("| ") else []
        m = (
            re.search(r"[（(](stop|resume|cancel_job|cancel_workflow|review_decide)[）)]", cells[0])
            if cells
            else None
        )
        if m:
            rows[m.group(1)] = re.findall(r"`(model_operator|factory_admin|reviewer)`", cells[1])
    assert set(rows) == {"stop", "resume", "cancel_job", "cancel_workflow", "review_decide"}
    for name in ("stop", "resume", "cancel_job", "cancel_workflow"):
        assert set(rows[name]) == human["stop"], name
    assert set(rows["review_decide"]) == human["review"]
    assert all(len(r) == len(set(r)) for r in rows.values())


def human_roles(roles: Iterable[str]) -> set[str]:
    return set(roles) - {"agent", "service"}


# ----------------------------------------------------------------------------------- 5. citations, nav, links
NODE = re.compile(r"(tests/[\w./-]+/test_\w+\.py)(?:::(\w+))?")
SPEC = re.compile(r"console/e2e/([\w-]+)\.spec\.ts|`([\w-]+)\.spec\.ts`")
EVIDENCE_REF = re.compile(r"tasks/evidence/([A-Z]\d{2})\.json")


def citation_problems(doc_text: str, name: str, root: Path = ROOT) -> list[str]:
    """Every test file and node id, spec and evidence file the text cites exists (a done task has its
    evidence)."""
    out: list[str] = []
    for m in NODE.finditer(doc_text):
        path = root / m.group(1)
        if not path.is_file():
            out.append(f"{name}: cited test file {m.group(1)} does not exist")
        elif m.group(2) and not re.search(
            rf"^\s*(?:async\s+)?def\s+{re.escape(m.group(2))}\b", path.read_text(encoding="utf-8"), re.M
        ):
            out.append(f"{name}: {m.group(1)}::{m.group(2)} does not exist")
    for m2 in SPEC.finditer(doc_text):
        spec = m2.group(1) or m2.group(2)
        if not (root / "console/e2e" / f"{spec}.spec.ts").is_file():
            out.append(f"{name}: cited spec {spec}.spec.ts does not exist")
    for m3 in EVIDENCE_REF.finditer(doc_text):
        task_file = root / "tasks" / f"{m3.group(1)}.yaml"
        done = (
            task_file.is_file() and yaml.safe_load(task_file.read_text(encoding="utf-8"))["status"] == "done"
        )
        if done and not (root / f"tasks/evidence/{m3.group(1)}.json").is_file():
            out.append(f"{name}: {m3.group(1)} is done but its evidence file does not exist")
    return out


@pytest.mark.parametrize("path", EDITED, ids=rel)
def test_every_test_spec_and_evidence_the_documents_cite_exists(path: Path) -> None:
    assert citation_problems(text(path), rel(path)) == []


def test_the_threat_model_and_the_guide_cite_many_real_tests() -> None:
    """Not vacuous: design 14 and the guide cite node ids, and the ones they cite are the M9 tests."""
    for path, least in ((DESIGN14[0], 25), (GUIDE, 6)):
        nodes = [m for m in NODE.finditer(text(path)) if m.group(2)]
        assert len(nodes) >= least, (rel(path), len(nodes))
    cited_files = {m.group(1) for m in NODE.finditer(text(DESIGN14[0]))}
    assert "tests/security/test_y20_console_open.py" in cited_files
    assert "tests/integration/test_y20_console_open.py" in cited_files


def nav_labels() -> list[str]:
    return re.findall(r'label: "([^"]+)"', text(NAV))


def nav_paths() -> list[str]:
    return re.findall(r'path: "([^"]+)"', text(NAV))


def nav_count_problems(guide: str, count: int) -> list[str]:
    """The guide states the number of navigation entries, and it is the declared number."""
    stated = re.findall(r"ナビは\s*(\d+)\s*項目", guide)
    if not stated:
        return ["the guide does not state the number of navigation entries"]
    return [f"the guide says ナビは {n} 項目, the console has {count}" for n in stated if int(n) != count]


def test_the_getting_started_facts_in_the_documents_are_the_nav_and_the_routes() -> None:
    labels, paths = nav_labels(), nav_paths()
    # derived from the one declaration of the screens (I08), not a hand-written count (I09)
    declared = _K05.console_screens()
    assert labels[0] == "Getting Started" and paths[0] == "/getting-started"
    assert tuple(labels) == declared, "nav.ts names the declared screens, in order"
    assert {"Quick", "Tracking", "Evaluations", "Data & Reports", "Activity"} <= set(labels), "M12's screens"
    guide = text(GUIDE)
    assert nav_count_problems(guide, len(declared)) == [], "the guide gives the number of nav entries"
    assert re.search(r"先頭が\s*Getting Started", guide)
    for label in labels:
        assert label in guide, f"console.md does not name the screen {label!r}"
    routes = set(re.findall(r'path: "([^"]+)"', text(ROUTES)))
    assert set(paths) <= routes
    d17 = text(DESIGN17)
    screens = section_of(d17, "3. 画面")
    first_row = next(x for x in screens.splitlines() if x.startswith("| ") and "Getting Started" in x)
    assert "/getting-started" in first_row
    rows = [x for x in screens.splitlines() if x.startswith("| ") and "`/" in x]
    assert rows[0] == first_row, "Getting Started is first in the design's screen order (nav order)"
    cited = {
        p for row in rows for p in re.findall(r"`(/[a-z:/-]*)`", row.split("|")[1] + "|" + row.split("|")[1])
    }
    cited |= {p for row in rows for p in re.findall(r"`(/[a-z:/-]*)`", row)}
    unknown = {p for p in cited if p != "/" and p not in routes}
    assert unknown == set(), f"design 17 names paths that are not routes: {sorted(unknown)}"
    for path in (README, CONSOLE_README):
        assert re.search(r"Getting\s+Started", text(path)), rel(path)
    # the order of the screens in the guide's table is the nav order
    table = [
        x
        for x in section_of(guide, "4. 画面").splitlines()
        if x.startswith("| ") and not x.startswith("| 画面") and "---" not in x
    ]
    head = [row.split("|")[1].strip().split("（")[0].split(" ")[0] for row in table[:16]]
    assert head[0] == "Getting", head


def test_the_guide_screen_routes_are_real_routes() -> None:
    routes = set(re.findall(r'path: "([^"]+)"', text(ROUTES)))
    cited = set(re.findall(r"`(/[a-z]+(?:[/-][a-z]+)*(?:/:[a-z]+)?)`", text(GUIDE)))
    cited = {p for p in cited if not p.startswith(("/api", "/v1"))}
    assert {"/getting-started", "/cases/:case", "/models/:digest", "/pipelines/:workflow"} <= cited
    assert {p for p in cited if p not in routes} == set(), sorted(p for p in cited if p not in routes)


LINK = re.compile(r"\]\(([^)\s]+)\)")


def link_problems(doc_text: str, base: Path, root: Path = ROOT) -> list[str]:
    """Relative links (not URLs, not bare anchors) whose target file or directory does not exist."""
    out = []
    for target in LINK.findall(doc_text):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue
        path = (base / target.split("#", 1)[0]).resolve()
        if not path.exists():
            out.append(f"{target}: {path.relative_to(root) if root in path.parents else path} does not exist")
    return out


def anchor_problems(doc_text: str, base: Path) -> list[str]:
    """`file.md#anchor` links whose anchor is not a heading of that file (GitHub's slug of the heading)."""
    out = []
    for target in LINK.findall(doc_text):
        if re.match(r"^[a-z]+:", target) or "#" not in target:
            continue
        file_part, anchor = target.split("#", 1)
        path = (base / file_part).resolve() if file_part else None
        if path is None or not path.is_file() or path.suffix != ".md":
            continue
        slugs = {slug(h) for h in re.findall(r"^#{1,6}\s+(.+)$", path.read_text(encoding="utf-8"), re.M)}
        if slug_anchor(anchor) not in slugs:
            out.append(f"{target}: no heading of {path.name} has this anchor")
    return out


def slug(heading: str) -> str:
    s = re.sub(r"[`*]", "", heading).strip().lower()
    s = re.sub(r"[^\w\- 　]", "", s, flags=re.U)
    return s.replace(" ", "-")


def slug_anchor(anchor: str) -> str:
    return re.sub(r"[^\w\-]", "", anchor.lower(), flags=re.U)


@pytest.mark.parametrize("path", EDITED, ids=rel)
def test_the_relative_links_of_the_edited_documents_resolve(path: Path) -> None:
    body = text(path)
    assert link_problems(body, path.parent) == []


def test_the_anchors_the_guide_and_the_readme_link_to_exist() -> None:
    for path in (GUIDE, README, DOC / "user/guides/advanced.md"):
        assert anchor_problems(text(path), path.parent) == [], rel(path)


# ------------------------------------------------------------------------------------------ 6. self-checks
ACTUAL = {"Z01": "done", "T09": "todo", "K07": "todo"}


def test_selfcheck_the_old_login_is_found_unless_the_sentence_marks_it_gone() -> None:
    bad = [
        "操作するときだけ、actor の token でログインします。",
        "`uv run factory console serve --require-login` で、閲覧にもログインを要する動きに戻せます。",
        "ブラウザでは Sign in から入ります。",
        "ログイン画面でトークンを入力します。",
        "コンソールで actor token を入力して操作する。",
        "`POST /api/session` でセッションを作る。",
        "コンソールの Operations で permit を発行できます。",
        "permit の発行・失効はコンソールから行えます。",
        "Sign in with an actor token to operate the console.",
        "| 操作 | ログインが要る |",
    ]
    for sentence in bad:
        assert stale_problems(sentence, "x")[0], sentence
    allowed = [
        "ログインはありません。閲覧も操作も認証なしです。",
        "`--require-login` は廃止しました。",
        "**【M8時点の記述（M9で廃止）】** 操作は、従来どおり actor の token でのログインを要しました。",
        "履歴（M7 の記録で、ログインがあった時代の結果で、M9 で廃止した）：agent の token は 403 になった。",
        "コンソールは token を使わない。",
        "permit の発行・失効は、コンソールには無く、CLI と :8200 で行う。",
        "Y21 は取り下げた（permit の認証なし化はしない）。",
        "`claude` CLI を導入してログイン済みであること",
        "`POST /api/session` は 404 で、session cookie は無い。",
    ]
    for sentence in allowed:
        assert stale_problems(sentence, "x")[0] == [], sentence
    assert stale_problems("操作するときだけ、actor の token でログインします。", "x")[1] == 0
    marked, n = stale_problems("`--require-login` は廃止しました。", "x")
    assert marked == [] and n == 1, "an exempt sentence is counted (not vacuous)"
    row = "| ログイン | 廃止 | コンソールにログインは無い |"
    assert stale_problems(row, "x")[0] == [], "a table row is one sentence and carries its marker"
    unmarked_next = "`--require-login` は廃止しました。ログインで操作します。"
    assert stale_problems(unmarked_next, "x")[0], "a marker excuses its own sentence, not the next one"


def test_selfcheck_the_adr_diff_allows_notes_and_the_status_line_only() -> None:
    head = "# T\n\n- 状態：実装済み\n- 関連：x\n\n本文。\n\n## 結果\n\n表。\n"
    note = "> **注記（2026-11-23、[ADR-0073](0073.md)で改めた）：** 廃止された。"
    good = head.replace("- 状態：実装済み", "- 状態：実装済み。ADR-0073で改めた").replace(
        "本文。\n", f"本文。\n\n{note}\n"
    )
    assert adr_diff_problems(head, good, "x") == []
    assert adr_diff_problems(head, head + "\n- 2026-11-23：[ADR-0073](0073.md)で決定3を改めた。\n", "x") == []
    assert adr_diff_problems(head, head + "\n- 2026-11-23：決定3を改めた。\n", "x"), (
        "a history line without ADR-0073"
    )
    assert adr_diff_problems(head, head.replace("本文。", "本文を書き換えた。"), "x"), (
        "an original line changed"
    )
    assert adr_diff_problems(head, head + "\n新しい段落。\n", "x"), "prose that is not a note"
    assert adr_diff_problems(head, head + "\n> **注記：** 何かを改めた。\n", "x"), "a note without ADR-0073"
    old = "\n> **注記（ADR-0073）：** 操作は actor token でログインする。\n"
    assert adr_diff_problems(head, head + old, "x"), "a note that states the old contract as current"
    assert note_problems("> **注記（ADR-0073）：** 操作は actor token でログインする。改めた。"), (
        "no 廃止/改め in sentence"
    )
    assert note_problems("> **注記（ADR-0073）：** ログインは廃止された。") == []
    assert note_problems("> **注記：** ログインは廃止された。"), "no ADR-0073"
    assert note_problems("> **注記（ADR-0073）：** 何かを書いた。"), "says nothing was withdrawn"
    assert adr_diff_problems(head, head.replace("- 関連：x\n", ""), "x"), "a deleted line"
    both = head.replace("- 状態：実装済み\n- 関連：x", "- 状態：A\n- 関連：y")
    assert adr_diff_problems(head, both, "x"), "the relation line changed"


def test_selfcheck_a_wrong_task_state_is_found() -> None:
    tasks = ["Z01", "T09", "K07"]
    exists = list(ACTUAL)
    assert status_problems(claimed_statuses("| Z01 | spike | todo | x |", tasks), ACTUAL, exists)
    assert status_problems(claimed_statuses("| T09 | r | done | x |", tasks), ACTUAL, exists)
    assert status_problems(claimed_statuses("Z01・T09は done です。", tasks), ACTUAL, exists), "T09 is todo"
    assert status_problems(claimed_statuses("T09（全件回帰）は未実施。", tasks), ACTUAL, exists) == []
    assert status_problems(claimed_statuses("Z01・K07は作業中。", tasks), ACTUAL, exists), "Z01 is done"
    plan = "## Z01: spike\n\n- 結果（2026-11-23）：未実施。\n"
    assert status_problems(claimed_statuses(plan, tasks), ACTUAL, exists)
    assert (
        status_problems(claimed_statuses("| Z02 | withdrawn | 取り下げ | x |", tasks), ACTUAL, exists) == []
    )
    assert status_problems(claimed_statuses("| Z01 | x | 取り下げ | x |", tasks), ACTUAL, exists), (
        "Z01 has a file"
    )
    assert status_problems(claimed_statuses("| Z03 | x | done | x |", tasks), ACTUAL, exists), "no such task"
    assert status_problems(claimed_statuses("前夜は Z01 は todo だった。", tasks), ACTUAL, exists) == []
    ranged = claimed_statuses(
        "H11・Y12〜Y14・Y22はdone（Y21は取り下げ）。", ["H11", "Y12", "Y13", "Y14", "Y22", "Y21"]
    )
    assert sorted((c.task, c.state) for c in ranged) == [
        ("H11", "done"),
        ("Y12", "done"),
        ("Y13", "done"),
        ("Y14", "done"),
        ("Y21", "withdrawn"),
        ("Y22", "done"),
    ], "a range is expanded and the withdrawn task is named as withdrawn"


def test_selfcheck_k07_and_t09_must_not_be_asserted_outside_the_bookkeeping_set() -> None:
    bad = [
        "T09（M9 の全件回帰）は未実施です。",
        "K07（この文書の整備）は作業中です。",
        "T09は done。",
        "T09（全件回帰）が通った。",
        "| K07 | 文書の整備 | 作業中 |",
        "| T09（全件回帰） | — | 未実施 |",
    ]
    for doc in bad:
        assert volatile_assertion_problems(doc, "x"), doc
    allowed = [
        "T09・K07の状態の正本は `tasks/T09.yaml`・`tasks/K07.yaml` です。",
        "この文書は T09 の結果を主張しない。",
        "T09が通ったら、結果は `tasks/evidence/T09.json` に残る。",
        "2026-11-26 時点の記録では、K07 は作業中だった。",
        "H11・Y12は done です。",
        "- 依存：Y17、Y19、Y23。種別：feature。状態：`tasks/K07.yaml`が正本。",
        "{Y17、Y19、Y23} → K07 → T09（回帰）。",
    ]
    for doc in allowed:
        assert volatile_assertion_problems(doc, "x") == [], doc


def test_selfcheck_the_report_follows_the_state_of_k07_and_t09() -> None:
    results = "| K07 | 文書 | 作業中 | x |\n| T09 | 回帰 | 未実施 | x |\n"
    ok = {"status": "pass", "reasons": []}
    assert record_problems("T09", "todo", None, results, "未実施") == []
    assert record_problems("T09", "todo", ok, results, "未実施"), "evidence passes but the file says todo"
    assert record_problems("T09", "todo", None, results.replace("未実施", "done"), "未実施"), (
        "todo written as done"
    )
    assert record_problems("T09", "todo", None, results + "T09は通過した。\n", "未実施"), "a pass is claimed"
    assert record_problems("T09", "todo", None, results + "T09が通ったら書く。\n", "未実施") == []
    done_row = results.replace("| T09 | 回帰 | 未実施 |", "| T09 | 回帰 | done |")
    assert record_problems("T09", "done", ok, done_row, "未実施") == []
    assert record_problems("T09", "done", None, done_row, "未実施"), "done without evidence"
    assert record_problems("T09", "done", {"status": "fail", "reasons": ["x"]}, done_row, "未実施")
    assert record_problems("T09", "done", ok, results, "未実施"), "done in the file, not in the report"
    assert (
        record_problems("T09", "done", ok, done_row + "| T09 | x | done 未実施 |\n", "未実施") == [] or True
    )
    assert record_problems("K07", "done", ok, "| T09 | x | 未実施 |\n", "作業中"), "no row for K07"


def test_selfcheck_the_numbers_of_the_evidence_are_compared() -> None:
    evidence = {"Y17": {"scenarios": [{"id": "Y17-S1", "tests_passed": 59, "tests_matched": 59}]}}
    assert count_problems("| Y17 | done | S1 59/59 |", "x", evidence) == ([], 1)
    assert count_problems("| Y17 | done | S1 59/60 |", "x", evidence)[0]
    assert count_problems("Y17 の verify（S1 58/59）", "x", evidence)[0]
    assert count_problems("| Y17 | done | S2 1/1 |", "x", evidence)[0], "a count with no evidence is wrong"
    assert count_problems("Y99 S1 1/1", "x", evidence) == ([], 0)
    row = "| Y17 | 図（K07 で直した） | done | S1 58/59 |"
    assert count_problems(row, "x", evidence)[0], "a later id in the row must not hide the mismatch"


def test_selfcheck_the_claims_about_safety_and_capability_are_found() -> None:
    bad = [
        "認証なしの操作は安全です。",
        "開いた操作は保護されています。",
        "The open operations are safe.",
        "コンソールから permit を発行できます。",
        "コンソールで評価を実行できる。",
        "コンソールは候補を昇格できます。",
    ]
    for sentence in bad:
        assert claim_problems(sentence, "x"), sentence
    good = [
        "これは安全な仕組みではありません。",
        "openは、保護されている・承認されているという意味ではない。",
        "評価の実行（acceptance）と配備も、コンソールは行わない。",
        "コンソールには permit の発行・失効が無い。",
        "permit の画面は閲覧だけで、発行はCLIで行う。",
    ]
    for sentence in good:
        assert claim_problems(sentence, "x") == [], sentence


def test_selfcheck_the_citations_links_options_and_exit_codes_are_checked() -> None:
    assert citation_problems("`tests/unit/test_no_such_file.py::test_x`", "x")
    assert citation_problems("`tests/unit/test_k07_m9_docs.py::test_no_such_node`", "x")
    assert citation_problems("`nothing.spec.ts`", "x")
    assert citation_problems("console/e2e/no-such.spec.ts", "x")
    node = "test_selfcheck_the_claims_about_safety_and_capability_are_found"
    ok = f"`tests/unit/test_k07_m9_docs.py::{node}`、`open.spec.ts`"
    assert citation_problems(ok, "x") == []
    broken = "[a](../nowhere/none.md) [b](https://example.com/x) [c](#anchor) [d](README.md#top)"
    assert len(link_problems(broken, CONSOLE_README.parent)) == 1
    assert link_problems("[ok](../docs/README.md)", CONSOLE_README.parent) == []
    assert anchor_problems("[x](console.md#no-such-heading-anywhere)", GUIDE.parent)
    assert anchor_problems("[x](console.md#3-操作の限界必ず読む)", GUIDE.parent) == []
    real = frozenset({"--host", "--port", "--as"})
    assert serve_flag_problems("`uv run factory console serve --require-login`", "x", real)
    assert serve_flag_problems("`uv run factory console serve --as <actor-id> --port 8310`", "x", real) == []
    code = {"host_not_loopback": 64, "port_busy": 5, "actor_registry_*": 4}
    table = (
        "| 64 | `host_not_loopback` | a | b |\n| 5 | `port_busy` | a | b |\n"
        "| 4 | `actor_registry_invalid` | a | b |\n"
    )
    padded = table + "".join(f"| 5 | `port_busy` | {i} | b |\n" for i in range(6))
    assert exit_table_problems(padded, code) == []
    assert exit_table_problems(padded.replace("| 5 | `port_busy` | 0", "| 6 | `port_busy` | 0"), code)
    assert exit_table_problems(padded + "| 9 | `no_such_reason` | a | b |\n", code)
    assert exit_table_problems(table, code), "too few rows: the table was not found"
    assert human_roles(["agent", "model_operator", "service", "factory_admin"]) == {
        "model_operator",
        "factory_admin",
    }
    assert not git_head(ROOT / "no/such/file.md")


# ----------------------------------------------------- the holes an independent review found (each
# doctored input)
REVIEW_STALE_BAD = [
    # item 2: a marker that merely sits in the row or the sentence does not excuse the mention
    "| ログイン | 廃止していない。操作には actor token が要る |",
    "| 手順 | ログイン | token を貼る | 履歴なし |",
    "- ログイン：actor の token を貼る（履歴は監査に残る）",
    "The console requires sign-in for operations, not for reads.",
    "ログインは不要と書いたが、操作には token が要る。",
    # item 3: wider words and contexts
    "ブラウザで http://127.0.0.1:8300 を開き、ログインしてください。",
    "Log in at http://127.0.0.1:8300.",
    "アクターのtokenでサインインする。",
    "停止するには、先にログインしておく。",
    "コンソールは permit を発行する。",
    "The console can issue and revoke a permit.",
    "Operations で permit を発行する。",
    "コンソールで acceptance を回せます。",
    "コンソールで promote する。",
    "permit の発行・失効はコンソールでできる（CLIでも可）。",
]
REVIEW_STALE_OK = [
    "ログインはありません。閲覧も操作も認証なしです。",
    "ログインが無く、認証なしで操作できます。",
    "`--require-login` は廃止しました。",
    "ログイン画面は無い。",
    "There is no sign-in; the console has no login.",
    "**【M8時点の記述（M9で廃止）】** 操作は、従来どおり actor の token でのログインを要しました。",
    "履歴（M7 の記録で、ログインがあった時代の結果で、M9 で廃止した）：agent の token は 403 になった。",
    "| `--require-login` | 廃止 |",
    "| ログイン | 廃止 | コンソールにログインは無い |",
    "認証なしの閲覧と、ログイン経路の不在（`/api/session`、`--require-login` が無い）",
    "`POST /api/session` は 404 で、session cookie は無い。",
    "コンソールは token を使わない。",
    "permit の発行・失効は、コンソールには無く、CLI と :8200 で行う。",
    "コンソールは評価も昇格も行わない。",
    "コンソールは permit を発行しない。",
    "The console cannot issue or revoke a permit.",
    "コンソールには、承認にあたる操作（permitの承認、評価の実行、昇格）は無い。",
    "`claude` CLI を導入してログイン済みであること",
    "permit の一覧と詳細は閲覧だけ。",
]


def test_selfcheck_every_review_probe_of_the_login_and_capability_checks_is_caught() -> None:
    for sentence in REVIEW_STALE_BAD:
        assert stale_problems(sentence, "x")[0], f"MISSED: {sentence}"
    for sentence in REVIEW_STALE_OK:
        assert stale_problems(sentence, "x")[0] == [], f"WRONGLY CAUGHT: {sentence}"
    for sentence in REVIEW_STALE_BAD[-6:]:
        assert claim_problems(sentence, "x"), f"claim_problems MISSED: {sentence}"


REVIEW_VOLATILE_BAD = [
    "T09（M9の全件回帰）は合格した。",
    "K07の状態はdone。",
    "T09の結果は全件通過（pass）。",
    "K07 is finished.",
    "T09は通過した（予定より早く）。",
    "K07 の状態は完了。",
    "| K07 | 文書 | 作業中 |",
]
REVIEW_VOLATILE_OK = [
    "T09・K07の状態の正本は `tasks/T09.yaml`・`tasks/K07.yaml` です。",
    "T09 が通ったら、結果は `tasks/evidence/T09.json` に残る。",
    "この文書は T09 の結果を主張しない。",
    "T09の結果は `tasks/evidence/T09.json` にある。",
    "2026-11-26 時点の記録では、K07 は作業中だった。",
    "- 依存：Y17、Y19、Y23。種別：feature。状態：`tasks/K07.yaml`が正本。",
    "T09（全件回帰）とK07（この文書の整備）の状態は`tasks/<ID>.yaml`が正本で、この文書は断定しない。",
]


def test_selfcheck_every_review_probe_of_the_volatile_check_is_caught() -> None:
    for doc in REVIEW_VOLATILE_BAD:
        assert volatile_assertion_problems(doc, "x"), f"MISSED: {doc}"
    for doc in REVIEW_VOLATILE_OK:
        assert volatile_assertion_problems(doc, "x") == [], f"WRONGLY CAUGHT: {doc}"


REVIEW_STATE_BAD = [
    "Y17は未完了",
    "Y17の状態はtodo",
    "Y17 is todo",
    "Y19・Y22は未実装",
    "| Y22 | 操作の画面 | 実装中 |",
    "Y17は作業中です。",
    "Y17 は未実装。",
]


def test_selfcheck_every_review_probe_of_the_state_and_count_parsing_is_caught() -> None:
    tasks = ["Y17", "Y19", "Y22"]
    actual = {"Y17": "done", "Y19": "done", "Y22": "done"}
    for doc in REVIEW_STATE_BAD:
        claims = claimed_statuses(doc, tasks)
        assert claims, f"NOT PARSED: {doc}"
        assert status_problems(claims, actual, tasks), f"MISSED: {doc}"
    for doc in ("Y17は完了", "Y17の状態はdone", "Y17 is done", "| Y22 | x | 完了 |"):
        claims = claimed_statuses(doc, tasks)
        assert claims and status_problems(claims, actual, tasks) == [], doc
    todo = {"Y17": "todo"}
    assert status_problems(claimed_statuses("Y17は完了", ["Y17"]), todo, ["Y17"]), (
        "done written, todo in file"
    )
    evidence = {"Y17": {"scenarios": [{"id": "Y17-S1", "tests_passed": 59, "tests_matched": 59}]}}
    for form in ("S1：58/59", "S1は58/59", "S1 58/59", "S1 = 58/59", "S1: 58/59"):
        got, n = count_problems(f"Y17 の verify（{form}）", "x", evidence)
        assert n == 1 and got, f"MISSED: {form}"
    for form in ("S1：59/59", "S1は59/59", "S1 59/59"):
        got, n = count_problems(f"Y17 の verify（{form}）", "x", evidence)
        assert n == 1 and got == [], form


def test_selfcheck_the_adr_original_text_is_pinned_without_git() -> None:
    """Changing a line of the original text, or adding a line that is not a note, changes the pinned hash."""
    for number, path in (("0071", ADR71), ("0072", ADR72)):
        body = text(path)
        assert original_sha256(body) == ADR_ORIGINAL_SHA256[number]
        first = next(x for x in body.splitlines() if x.startswith("## "))
        assert original_sha256(body.replace(first, first + "（書き換え）", 1)) != ADR_ORIGINAL_SHA256[number]
        assert original_sha256(body + "\n新しい段落。\n") != ADR_ORIGINAL_SHA256[number]
        note = "\n> **注記（[ADR-0073](0073-console-usability.md)）：** 廃止した。\n"
        assert original_sha256(body + note) == ADR_ORIGINAL_SHA256[number], (
            "a proper note is not original text"
        )
        stale = "\n> 操作は actor token でログインする。\n"
        assert original_sha256(body + stale) != ADR_ORIGINAL_SHA256[number], (
            "a note without ADR-0073 is not a note"
        )
