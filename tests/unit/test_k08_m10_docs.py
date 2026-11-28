"""K08 (M10 user documentation): the user documents lead with Claude Code, and the CLI is the auxiliary entrance.

K08-S1  README, getting-started and the map docs/README.md say in their first lines that Claude Code is the main
        entrance and the CLI the auxiliary one. No user document keeps the old "Claude Code is optional" wording
        (STALE_PHRASES). permit, the operator token and `permit actor-add` are stated as human-only, and an agent's
        self-approval and a token in a Claude Code session are refused. The confirmation-mark definition and the
        exit-code table are pinned verbatim. Every prompt example is labelled 型 (the label stands in the same
        section, at most LABEL_WINDOW lines above), carries no ◎/○/△ mark (its continuation lines included) and does
        not ask Claude Code for a human-only act (permit issue|revoke|serve, actor-add, acceptance, a token, raw data).
        The human-only statements are checked sentence by sentence (not by words), including the section 3 of every
        case guide: the acceptance commands stand below the heading 「人が実行する（Claude Code に頼まない）」.
K08-S2  every relative link (and `#anchor`) of the edited user documents resolves. A user document (MLOPS_FACTORY.md
        included) refers to a development document (docs/dev, tasks/, tests/, src/, .claude/, DEVELOPMENT.md,
        CLAUDE.md, ARCHITECTURE.md, an ADR number) only on a line that contains 開発者向け. There is no exemption:
        the two README definition rows of ◎ and ○ carry no development reference at all. The console guide has the language section.

Each checker is a small pure function, so that the self-checks below can show that it fails on a doctored string.
Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (the mark definition and the exit-code table are quoted verbatim; a wrapped row would hide a change)

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"
README = ROOT / "README.md"
GETTING = DOC / "user/guides/getting-started.md"
CONSOLE = DOC / "user/guides/console.md"
MAP = DOC / "README.md"
MLOPS = ROOT / "MLOPS_FACTORY.md"  # a user document (the overview for users; K09)
USER_DOCS = sorted((DOC / "user").rglob("*.md"))
# the user documents: the README, every file under docs/user, and the user part of the map (see user_part)
EDITED_USER = [README, *USER_DOCS]
HEAD_DOCS = [README, GETTING, MAP]
# the documents this file checks for the wording and the references (the map: its 利用者 part only)
CHECKED = [*EDITED_USER, MAP, MLOPS]

LABEL = "型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）"
MARKS = "◎○△"
DEV_WORD = "開発者向け"

# the old wording that made Claude Code optional (checked on every user document)
STALE_PHRASES = (
    "Claude Code なしでも",
    "Claude なしでも",
    "Claude Code なしで",
    "Claude Code は不要",
    "使わなくても",
    "Claude Code は任意",
    "Claude Code（`claude`） | 任意",
)
# a sentence in which the word 任意 (optional) and Claude are close: the same wording in another form
STALE_PATTERN = re.compile(r"Claude[^。\n|]{0,30}任意|任意[^。\n|]{0,10}Claude")
# other forms of "Claude Code is not needed": no space (`Claude Codeなしでも`), `使わずに`, `必須ではない`, English.
# (`Claude Code を使わない人` names the CLI's second audience and is not stale; the forms below are.)
_NEEDLESS = r"(?:不要|必須ではな|必須ではあり|必須でな|必須じゃな|要りません|要らない|必要ありません|必要はありません|必要ない|任意)"
STALE_FORMS = (
    re.compile(r"Claude(?:\s*Code)?\s*(?:なし|無し)(?:で|に)"),
    re.compile(r"Claude(?:\s*Code)?\s*を?\s*使わ(?:ずに|なくて|ないで)"),
    re.compile(r"Claude(?:\s*Code)?\s*(?:は|が|も)?\s*" + _NEEDLESS),
    re.compile(_NEEDLESS + r"[^。\n|]{0,6}Claude"),
    re.compile(r"Claude(?:\s*Code)?\s+(?:is\s+|are\s+)?(?:optional|not\s+(?:required|needed))", re.I),
)

# the confirmation-mark definition and the exit-code table of the README: verbatim (the brief pins them)
MARK_DEFINITION = """| 印 | 意味 | 根拠の書き方 |
|---|---|---|
| ◎ 実行 | リポジトリのテスト、または記録された検査の結果が、そのコマンドまたは同じ経路を実際に実行した | 根拠のテストや記録を併記する |
| ○ 記録 | 利用者向けの実機確認、または以前の記録（M2〜M5 の記録など）に、そのコマンドを実際に実行した記載がある。リポジトリのテストでは再実行していない | 記録の名前（例：実機確認の記録の C1）を併記する |
| △ 記述 | コードと `--help` からの記述だけで、実行の記録は無い。仕組みの検査（テスト）だけがある場合もここに含める | 理由を書く |"""
EXIT_TABLE = """| コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 失敗・拒否（理由コードを表示） |
| 2 | `make` 自体の失敗（例：`uv` が PATH に無い。`make doctor` は `Error 127` のあと 2 を返す）。`doctor` の `[FAIL]` も 2。`tune report --reproduce` の「再現できない」 |
| 3 | 境界の誤り（project のディレクトリを見つけられない。リポジトリの外で実行した場合を含む） |
| 4 | `console serve` の起動前の検査で拒否（`subject_unknown`・`subject_not_human`：`--as` が未登録、または agent・service、`ledger_missing`：`make setup` が未実行、`actor_registry_*`・`ledger_*`：台帳や actor 登録の異常。人の actor が無くても閲覧のみで起動する） |
| 5 | `console serve` の port が使用中。他のプロセスには触れず、何も変更しない |
| 6 | `console serve` の bind 失敗（port 使用中以外の理由） |
| 10〜19 | 管理コンソールの検査の道具が無い、または検査が通らない（Node・npm・依存・Playwright・Chromium など。理由コードを表示。`console-check` は 10〜15、`console-e2e` は 16〜19） |
| 64 | 使い方の誤り（例：`TASK` 未指定、対象外のケースの探索、最初の release を `release deploy` で配備しようとした、非対話で token を入力しようとした） |
| 65 | `serve` の候補の指定が不正（`sha256:<64 hex>` の形でない、または未知の digest。alias やパスは解決しない） |
| 69 | 未実装または未知の入口（`smoke --case all`、綴り違いのケース名。`make` 経由では make が 2 を返す） |
| 70 | `serve` の warm-up が失敗（候補の準備が完了しない） |
| 73 | 別の操作が進行中（`make demo` の二重起動、`release` の操作の競合、`report case`）、または `make demo` が使う port が使用中。何も変更していない |
| 74 | `serve` の起動時に、予測の記録先（台帳）を開けない。予測は記録されないので応答しない |
| 75 | `waiting_human`（人の承認待ち。配備はしていない）。`serve` と `worker` の port 使用中（理由の文言で区別）。`pipeline run`・`tune run`・`experiment run` の kill switch による停止、または別のループが実行中 |
| 77 | kill switch が有効なため `make demo` の起動を拒否した、または `report case` が停止した（`stopped`） |"""

# a mention of a development document: the folder, the file, or an ADR number (docs/dev/adr)
DEV_MENTION = re.compile(
    r"(?:^|[^A-Za-z0-9_])dev/|tasks/|tests/|src/|\.claude/|DEVELOPMENT\.md|CLAUDE\.md|ARCHITECTURE\.md|AUDIT\.md|ADR-?\d{4}"
)
# a prompt example: `型：` after an optional blockquote, list marker, bold and mark (a mark there is a failure, found)
PROMPT_LINE = re.compile(r"^\s*(?:>\s*)*(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*)?(?:[◎○△]\s*)?型：")
LABEL_WINDOW = 40  # the label stands in the same section as the prompt and at most this many lines above it
HUMAN_HEADING = "**人が実行する（Claude Code に頼まない）**"

# --- human-only acts (ADR-0074 decision 1): permit issue/revoke/serve, actor-add, acceptance, a token, :8200
HUMAN_TOPIC = re.compile(r"permit|token|actor-add|受入評価|acceptance|:8200", re.I)
HUMAN_STATE = re.compile(r"人が(?!不要)|人の操作")
DELEGATION_NEG = re.compile(
    r"頼みません|頼まない|頼まず|任せない|任せず|代行せず|代行しない|代行しません|代行できず"
)
TOKEN_NEG = re.compile(
    r"しないでください|入力しない|入力しません|扱いません|扱わない|使いません|使わない|渡しません|貼らない|任せない|頼まない"
)
SELF_APPROVAL_OK = re.compile(r"拒否(?:され|し)(?:ない|ません)|拒否はされ")
HUMAN_NOT_NEEDED = re.compile(
    r"人(?:が|は|の[^。、]{0,4}は)?(?:不要|要らない|いらない|要りません)|人でなくても"
)
AGENT_DOES = re.compile(
    r"(?:入力|発行|失効|承認|実行|代行|起動)(?:する|します|して|できる|できます|し)|行(?:う|います|って)|任せ(?:る|て|ます)|頼(?:む|んで|みます)|出(?:す|します|して)"
)
CLAUSE_NEG = re.compile(r"ない|ません|できず|せず|禁止|不可|拒否")
RELEASE_CMD = re.compile(r"release\s+(?:deploy|rollback)")
TOKEN_DEPLOY = re.compile(
    r"release\s+(?:deploy|rollback)[^。、\n|]{0,40}token|token[^。、\n|]{0,40}release\s+(?:deploy|rollback)",
    re.I,
)
TOKEN_NOT_USED = re.compile(r"要りません|不要|使いません|使わない|ありません")

# what a prompt example must not ask Claude Code to do (a match is allowed only if the same clause negates it later)
_RAW = (
    r"貼って|貼り付け|貼りつけ|ペースト|paste|生の\s*(?:SMS|画像|データ|ラベル|履歴)\s*を"
    r"|(?:行|本文|ラベル|画像|履歴|データ)\s*を[^。、]{0,8}(?:出して|表示して|見せて|読ませて|送って)"
)
PROMPT_FORBIDDEN = (
    (
        "permit",
        re.compile(
            r"permit\s*(?:issue|revoke|serve)|permit\s*の\s*(?:発行|失効)|permit\s*を\s*(?:発行|失効|出し)",
            re.I,
        ),
    ),
    ("actor-add", re.compile(r"actor-add")),
    ("acceptance", re.compile(r"(?:make|factory)\s+acceptance|受入評価")),
    ("token", re.compile(r"token|トークン", re.I)),
    ("raw data", re.compile(_RAW, re.I)),
)
PROMPT_NEG = re.compile(
    r"ない|ません|せず|含めず|頼まず|任せず|禁止|人が行|人が実行|人が入力|人が出|人が確か|人が判断|人が決|人が発行|人の操作"
)
CLI_HELPER = "CLIで直接行う場合（補助）"
CASES = DOC / "user/guides/cases"
CASES_README = CASES / "README.md"
CASE_GUIDES = sorted(p for p in CASES.glob("*.md") if p != CASES_README)
RELEASE_CLI = ROOT / "src/mlops_factory/release/cli.py"


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode): K07's link helpers are reused."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K07 = _load_sibling("test_k07_m9_docs")
link_problems = _K07.link_problems
anchor_problems = _K07.anchor_problems


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def user_part(body: str) -> str:
    """The 利用者 part of docs/README.md (the map also lists the development documents after 開発者)."""
    if "## 利用者" not in body:
        return body
    after = body.split("## 利用者", 1)[1]
    return after.split("## 開発者", 1)[0]


def scoped(path: Path) -> str:
    body = text(path)
    return user_part(body) if path == MAP else body


# ----------------------------------------------------------------------------------------- checkers (pure)


def stale_problems(body: str, name: str) -> list[str]:
    """The old wording that makes Claude Code optional (any form), and a table row that puts it under 任意."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for phrase in STALE_PHRASES:
            if phrase in line:
                out.append(f"{name}:{no}: old wording {phrase!r}")
        if STALE_PATTERN.search(line):
            out.append(f"{name}:{no}: Claude and 任意 in one sentence")
        for form in STALE_FORMS:
            found = form.search(line)
            if found:
                out.append(f"{name}:{no}: Claude Code is made optional: {found.group(0)!r}")
        if re.match(r"^\|\s*任意\s*\|", line) and "Claude" in line:
            out.append(f"{name}:{no}: Claude Code is in the 任意 row")
    return out


def sentences(body: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。\n]", body) if s.strip()]


def clauses(body: str) -> list[str]:
    return [c.strip() for c in re.split(r"[。、，；;：:（）()\n]", body) if c.strip()]


def _after(sentence: str, match: re.Match[str], pattern: re.Pattern[str]) -> bool:
    """True when `pattern` occurs after the match and in the same clause (up to the next 、 or 。)."""
    return bool(pattern.search(re.split(r"[。、，\n]", sentence[match.end() :], maxsplit=1)[0]))


def human_only_problems(body: str, name: str) -> list[str]:
    """The human-only acts are stated, sentence by sentence, as the human's; nothing says the agent does them.

    Required (each as a sentence): one that lists permit (発行・失効), actor-add, acceptance and the :8200 review
    screen as the human's act; one that says Claude Code is not asked to do them; one that says that a token is not
    used in a Claude Code session; one that says that the agent's self-approval is refused.
    Forbidden (any clause): a clause that makes the human unnecessary for one of them, or that has Claude Code do it.
    """
    out = []
    sents = sentences(body)
    human_list = [
        s
        for s in sents
        if "permit" in s
        and "発行" in s
        and "失効" in s
        and "actor-add" in s
        and "受入評価" in s
        and (":8200" in s or "permit serve" in s)
    ]
    if not human_list:
        out.append(f"{name}: no sentence lists permit issue/revoke, actor-add, acceptance and :8200 together")
    elif not any(HUMAN_STATE.search(s) for s in human_list):
        out.append(f"{name}: the sentence that lists the human-only acts does not say that a human does them")
    if not any("Claude Code" in s and DELEGATION_NEG.search(s) for s in sents):
        out.append(
            f"{name}: no sentence says that Claude Code is not asked to do (or does not do) these acts"
        )
    if not any("Claude Code" in s and "token" in s and TOKEN_NEG.search(s) for s in sents):
        out.append(f"{name}: no sentence says that a token is not used in a Claude Code session")
    if not any("自己承認" in s and "拒否" in s and not SELF_APPROVAL_OK.search(s) for s in sents):
        out.append(f"{name}: no sentence says that the agent's self-approval is refused")
    return out + agent_does_problems(body, name)


def agent_does_problems(body: str, name: str) -> list[str]:
    """No clause makes the human unnecessary for a human-only act, or has Claude Code do it (checked on every
    user document, not only on the two entrances)."""
    out = []
    for sentence in sentences(body):
        if HUMAN_TOPIC.search(sentence) and HUMAN_NOT_NEEDED.search(sentence):
            out.append(f"{name}: a human-only act is said to need no human: {sentence[:60]!r}")
    for clause in clauses(body):
        if (
            HUMAN_TOPIC.search(clause)
            and "Claude" in clause
            and AGENT_DOES.search(clause)
            and not CLAUSE_NEG.search(clause)
        ):
            out.append(f"{name}: Claude Code is made to do a human-only act: {clause[:60]!r}")
    return out


def token_deploy_problems(body: str, name: str) -> list[str]:
    """`release deploy` / `release rollback` take no operator token (they take `--permit`): no sentence ties them."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for found in TOKEN_DEPLOY.finditer(line):
            if not TOKEN_NOT_USED.search(line[found.end() : found.end() + 14]):
                out.append(
                    f"{name}:{no}: release deploy/rollback is tied to a token: {found.group(0)[:60]!r}"
                )
    return out


def pinned_problems(body: str, block: str, name: str) -> list[str]:
    """Every line of the pinned block is a line of the document, verbatim."""
    lines = set(body.splitlines())
    return [f"{name}: missing verbatim: {line[:60]}" for line in block.splitlines() if line not in lines]


class Prompt:
    """One prompt example: its first line (1-based), its raw lines, and its text without the quote/list markers."""

    def __init__(self, start: int, raw: list[str]) -> None:
        self.start = start
        self.raw = raw
        self.text = "\n".join(re.sub(r"^\s*(?:>\s*)*(?:[-*+]\s+|\d+[.)]\s+)?", "", line) for line in raw)


def prompt_groups(lines: list[str]) -> list[Prompt]:
    """Every prompt example (a line that starts with 型：, after an optional quote and list marker) and its
    continuation: the following lines of the same blockquote, the indented lines of the same list item, or the
    following lines of the same paragraph."""
    prompts = []
    for i, line in enumerate(lines):
        match = PROMPT_LINE.match(line)
        if not match:
            continue
        quoted = ">" in line.split("型：", 1)[0]
        indent = len(line) - len(line.lstrip())
        listed = bool(re.match(r"^\s*(?:>\s*)*(?:[-*+]|\d+[.)])\s", line))
        raw = [line]
        for follow in lines[i + 1 :]:
            stripped = follow.strip()
            if (
                not stripped
                or stripped == ">"
                or PROMPT_LINE.match(follow)
                or stripped.startswith(("#", "```"))
            ):
                break
            if quoted:
                if not stripped.startswith(">"):
                    break
            elif listed:
                if len(follow) - len(follow.lstrip()) <= indent:
                    break
            elif re.match(r"^\s*(?:[-*+]|\d+[.)])\s", follow):
                break
            raw.append(follow)
        prompts.append(Prompt(i + 1, raw))
    return prompts


def prompt_problems(body: str, name: str) -> list[str]:
    """A prompt example: labelled 型 nearby, no ◎/○/△ (continuation lines included), no request for a human-only act."""
    out = []
    lines = body.splitlines()
    headings = [i for i, line in enumerate(lines) if re.match(r"^#{1,6}\s", line)]
    for prompt in prompt_groups(lines):
        first = prompt.start - 1
        floor = max(max((h for h in headings if h <= first), default=0), first - LABEL_WINDOW)
        if LABEL not in "\n".join(lines[floor : first + 1]):
            out.append(
                f"{name}:{prompt.start}: no label {LABEL!r} in the section, within {LABEL_WINDOW} lines above"
            )
        for offset, raw in enumerate(prompt.raw):
            if any(mark in raw for mark in MARKS):
                out.append(
                    f"{name}:{prompt.start + offset}: a prompt example carries a ◎/○/△ mark: {raw.strip()[:60]}"
                )
        for sentence in sentences(prompt.text):
            for what, pattern in PROMPT_FORBIDDEN:
                for found in pattern.finditer(sentence):
                    if not _after(sentence, found, PROMPT_NEG):
                        out.append(
                            f"{name}:{prompt.start}: a prompt asks Claude Code for a human-only act ({what}: {found.group(0)!r})"
                        )
    return out


def case_acceptance_problems(body: str, name: str) -> list[str]:
    """Section 3 of a case guide: the acceptance commands stand under the human-only heading, and nothing before it
    (the block described as what Claude Code runs) has an acceptance command."""
    out = []
    lines = body.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"^## 3\.", line)), None)
    if start is None:
        return [f"{name}: no section 3"]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = lines[start:end]
    heading = next((i for i, line in enumerate(section) if line.startswith(HUMAN_HEADING)), None)
    if heading is None:
        return [f"{name}: section 3 has no line that starts with {HUMAN_HEADING}"]
    if not any(re.search(r"人が行", line) for line in section[heading : heading + 2]):
        out.append(f"{name}: the human-only heading does not say that a human runs the acceptance")
    before = "\n".join(section[:heading])
    if re.search(r"acceptance", before):
        out.append(f"{name}: an acceptance command stands above the human-only heading")
    intro = " ".join(line for line in section[1:heading] if line.strip())
    if "Claude Code が実行する" in intro and "受入評価を除く" not in intro:
        out.append(f"{name}: the block of what Claude Code runs does not exclude the acceptance")
    after = section[heading + 1 :]
    if not any(re.search(r"(?:factory|make) acceptance", line) for line in after):
        out.append(f"{name}: the acceptance command is missing under the human-only heading")
    return out


def fenced_acceptance_problems(body: str, name: str) -> list[str]:
    """A code block with an acceptance command is introduced as a human's act (the three lines above it say 人が),
    and not as what Claude Code runs."""
    out = []
    lines = body.splitlines()
    in_fence = False
    opened = 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            opened = i if in_fence else opened
            continue
        if in_fence and re.search(r"(?:factory|make) acceptance", line):
            lead = "\n".join(lines[max(0, opened - 4) : opened])
            if "人が" not in lead and "人は" not in lead:
                out.append(
                    f"{name}:{i + 1}: an acceptance command in a block that is not introduced as the human's act"
                )
            if re.search(r"Claude Code が(?:実行|行|走ら)", lead) and "除く" not in lead:
                out.append(
                    f"{name}:{i + 1}: an acceptance command in a block described as what Claude Code runs"
                )
    return out


def dev_ref_problems(body: str, name: str) -> list[str]:
    """A line that refers to a development document says 開発者向け (no line is exempt)."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        if DEV_WORD in line:
            continue
        found = sorted({m.strip() or m for m in DEV_MENTION.findall(line)})
        if found:
            out.append(
                f"{name}:{no}: refers to a development document ({', '.join(found)}) without 開発者向け"
            )
    return out


def dev_tag_problems(body: str, name: str) -> list[str]:
    """The reverse: a line that carries 開発者向け names a development document. A tag on a line without a development
    reference is a failure: the tag must not be what lets a user-facing warning or limitation pass."""
    return [
        f"{name}:{no}: carries 開発者向け but names no development document: {line.strip()[:70]}"
        for no, line in enumerate(body.splitlines(), 1)
        if DEV_WORD in line and not DEV_MENTION.search(line)
    ]


def language_problems(body: str, name: str) -> list[str]:
    """The console guide explains the language switch: where it is, the two languages, the URL, the default."""
    out = []
    if not re.search(r"^#{2,4} .*言語", body, re.M):
        out.append(f"{name}: no section about the language (言語)")
    for phrase in (
        "Language / 言語",
        "English",
        "日本語",
        "`lang=en`",
        "`lang=ja`",
        "`ja`",
        "`en`",
        "ブラウザの言語",
    ):
        if phrase not in body:
            out.append(f"{name}: the language section does not name {phrase!r}")
    if "保存しません" not in body or "訳しません" not in body:
        out.append(
            f"{name}: it does not say that the language is not stored and that values are not translated"
        )
    return out


# ----------------------------------------------------------------------------------------- S1


@pytest.mark.parametrize("path", HEAD_DOCS, ids=rel)
def test_claude_code_is_the_main_entrance_in_the_first_lines(path: Path) -> None:
    head = "\n".join(text(path).splitlines()[:40])
    assert "主な入口" in head and "Claude Code" in head, rel(path)
    assert "補助" in head, rel(path)


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_no_user_document_keeps_the_old_optional_wording(path: Path) -> None:
    assert stale_problems(scoped(path), rel(path)) == []


@pytest.mark.parametrize("path", [README, GETTING], ids=rel)
def test_permit_token_and_actor_add_are_human_only_in_the_entrances(path: Path) -> None:
    assert human_only_problems(text(path), rel(path)) == []


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_no_user_document_has_claude_code_do_a_human_only_act(path: Path) -> None:
    assert agent_does_problems(scoped(path), rel(path)) == []


@pytest.mark.parametrize("path", CASE_GUIDES, ids=rel)
def test_the_acceptance_of_a_case_guide_is_under_the_human_only_heading(path: Path) -> None:
    assert case_acceptance_problems(text(path), rel(path)) == []


def test_the_common_case_guide_gives_the_acceptance_to_the_human() -> None:
    body = text(CASES_README)
    assert re.search(r"^### ③ 受入評価（人が実行する）$", body, re.M)
    section = body.split("### ③ 受入評価（人が実行する）", 1)[1].split("\n### ", 1)[0]
    assert "人が" in section and "Claude Code は実行しません" in section
    # the can/cannot table of 4.3: the acceptance row says that Claude Code cannot
    row = next(line for line in body.splitlines() if line.startswith("| `acceptance`（受入評価）の実行 |"))
    assert "**できない（人が行う）**" in row


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_an_acceptance_command_block_is_introduced_as_the_humans_act(path: Path) -> None:
    assert fenced_acceptance_problems(scoped(path), rel(path)) == []


def test_the_mark_definition_and_the_exit_code_table_are_unchanged() -> None:
    body = text(README)
    assert pinned_problems(body, MARK_DEFINITION, "README.md") == []
    assert pinned_problems(body, EXIT_TABLE, "README.md") == []


@pytest.mark.parametrize("path", [README, GETTING], ids=rel)
def test_the_quick_start_has_the_cli_block_as_auxiliary(path: Path) -> None:
    assert CLI_HELPER in text(path), f"{rel(path)} has no {CLI_HELPER!r} block"


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_every_prompt_example_is_labelled_as_a_pattern_and_carries_no_mark(path: Path) -> None:
    assert prompt_problems(scoped(path), rel(path)) == []


def test_the_documents_have_prompt_examples_to_check() -> None:
    """The prompt checks are not vacuous: the entrances and every case guide carry prompt examples."""
    for path in [README, GETTING, *CASE_GUIDES, CASES_README]:
        assert prompt_groups(text(path).splitlines()), rel(path)


# ----------------------------------------------------------------------------------------- S2


@pytest.mark.parametrize("path", [*EDITED_USER, MAP], ids=rel)
def test_the_relative_links_of_the_edited_documents_resolve(path: Path) -> None:
    body = text(path)
    assert link_problems(body, path.parent) == [], rel(path)
    assert anchor_problems(body, path.parent) == [], rel(path)


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_user_documents_refer_to_development_documents_only_on_dev_lines(path: Path) -> None:
    assert dev_ref_problems(scoped(path), rel(path)) == []


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_a_dev_tag_is_only_on_a_line_that_names_a_development_document(path: Path) -> None:
    assert dev_tag_problems(scoped(path), rel(path)) == []


def test_the_mark_definition_rows_have_no_development_reference_and_nothing_is_exempt() -> None:
    """The README definition of ◎ and ○ names no development document (it is not exempt from the rule above)."""
    rows = [line for line in text(README).splitlines() if line.startswith(("| ◎ 実行 |", "| ○ 記録 |"))]
    assert len(rows) == 2
    assert all(DEV_WORD not in row and not DEV_MENTION.search(row) for row in rows)


def test_the_console_guide_explains_the_language_switch() -> None:
    assert language_problems(text(CONSOLE), rel(CONSOLE)) == []


@pytest.mark.parametrize("path", CHECKED, ids=rel)
def test_no_document_ties_release_deploy_or_rollback_to_an_operator_token(path: Path) -> None:
    assert token_deploy_problems(scoped(path), rel(path)) == []


def test_the_readme_statement_on_deployment_agrees_with_the_source() -> None:
    """`release deploy` takes `--permit` (a permit a human issued) and no operator token; only the permit commands
    (approval, labeling, loops) read FACTORY_OPERATOR_TOKEN. The README says the same."""
    source = RELEASE_CLI.read_text(encoding="utf-8")
    assert (
        '"--permit"' in source and "FACTORY_OPERATOR_TOKEN" not in source and "operator" not in source.lower()
    )
    body = text(README)
    assert any(
        re.search(r"release\s+deploy", s) and "--permit" in s and "token" not in s for s in sentences(body)
    ), "README does not say that release deploy takes --permit"
    assert any("permit issue" in s and "token" in s for s in sentences(body)), (
        "README does not tie permit issue to the token"
    )


# ----------------------------------------------------------------------------------------- self-checks


def test_the_stale_checker_fails_on_the_old_sentences_and_accepts_the_new_ones() -> None:
    assert stale_problems("構築は Claude Code なしでも動きます。", "x")
    assert stale_problems("Claude Code は任意です。", "x")
    assert stale_problems("| 任意 | Claude Code CLI（対話セッション） |", "x")
    assert stale_problems("| Claude Code（`claude`） | 主な入口 |", "x") == []
    assert stale_problems("同じMacの任意のprocessは実行できる。Claude Code は代行しません。", "x") == []


@pytest.mark.parametrize(
    "doctored",
    [
        "構築は Claude Codeなしでも動きます。",
        "Claude Codeなしで進められます。",
        "Claudeを使わずに進められる。",
        "Claude Code を使わずに進められます。",
        "Claude Code を使わなくても使えます。",
        "Claude Code は必須ではない。",
        "Claude Code は必須ではありません。",
        "Claude Code が要りません。",
        "Claude Code は不要です。",
        "Claude Code は必要ありません。",
        "任意で Claude Code を使います。",
        "Claude Code is optional here.",
        "Claude Code is not required.",
    ],
)
def test_the_stale_checker_catches_every_form_of_claude_code_is_optional(doctored: str) -> None:
    assert stale_problems(doctored, "x"), doctored


@pytest.mark.parametrize(
    "fine",
    [
        "Claude Code を使わない人と自動化の入口です。",
        "`--proposer deterministic` は Claude を使わず、格子を順に試します。",
        "Claude Code が主な入口です。CLI は補助です。",
        "同じMacの任意のprocess（agent の curl を含む）は操作できる。",
        "permit は不要。Claude の提案は仮説だけ。",
    ],
)
def test_the_stale_checker_accepts_the_current_wording(fine: str) -> None:
    assert stale_problems(fine, "x") == [], fine


HUMAN_OK = (
    "配備の許可（permit）は人が行います。permit の発行・失効、`permit actor-add`、人としての受入評価、"
    "`permit serve`（:8200 の審査画面）は、人が行います。Claude Code には頼みません。"
    "token は Claude Code のセッションに入力しないでください。Claude Code は代行できず、その自己承認は拒否されます。"
)


def test_the_human_checker_accepts_the_statements_and_fails_on_the_opposite_meaning() -> None:
    assert human_only_problems(HUMAN_OK, "x") == []
    assert human_only_problems("permit を Claude Code が出す。", "x")
    assert human_only_problems(
        "permit は人が不要。Claude Code が token を入力する。actor-add 自己承認 拒否", "x"
    )


@pytest.mark.parametrize(
    "old, new, expect",
    [
        (
            "は、人が行います。Claude Code には頼みません。",
            "は、Claude Code が行います。",
            "does not say that a human does",
        ),
        (
            "token は Claude Code のセッションに入力しないでください",
            "token は Claude Code のセッションに入力します",
            "token is not used",
        ),
        ("その自己承認は拒否されます", "その自己承認は拒否されません", "self-approval is refused"),
        ("permit の発行・失効、", "", "lists permit issue/revoke"),
        ("`permit actor-add`、", "", "lists permit issue/revoke"),
        ("`permit serve`（:8200 の審査画面）", "", "lists permit issue/revoke"),
        (
            "は、人が行います。Claude Code には頼みません。",
            "は、人が不要です。Claude Code には頼みません。",
            "need no human",
        ),
    ],
)
def test_the_human_checker_fails_on_each_doctored_sentence(old: str, new: str, expect: str) -> None:
    assert old in HUMAN_OK
    problems = human_only_problems(HUMAN_OK.replace(old, new), "x")
    assert any(expect in problem for problem in problems), (new, problems)


def test_the_human_checker_fails_when_claude_code_is_given_the_acts() -> None:
    given = HUMAN_OK.replace("Claude Code には頼みません", "Claude Code に任せます").replace(
        "Claude Code は代行できず", "Claude Code は代行でき"
    )
    assert any("not asked" in p for p in human_only_problems(given, "x"))
    clause = HUMAN_OK + "permit の発行は Claude Code が実行します。"
    assert any("made to do" in p for p in human_only_problems(clause, "x"))


def test_the_human_checker_fails_on_a_doctored_copy_of_the_real_entrances() -> None:
    body = text(GETTING)
    for edits, expect in (
        (
            (
                (
                    "Claude Code は代行できず、その自己承認は拒否されます",
                    "Claude Code は代行でき、その自己承認は拒否されません",
                ),
            ),
            "self-approval",
        ),
        (
            (
                (
                    "token は Claude Code のセッションに入力しないでください",
                    "token は Claude Code のセッションに入力します",
                ),
                (
                    "Claude Code のセッションや、token を書いたコマンドの中では扱わないでください",
                    "Claude Code のセッションで扱います",
                ),
            ),
            "token is not used",
        ),
        (
            (("は、人が行います。Claude Code には頼みません。", "は、Claude Code が行います。"),),
            "does not say that a human",
        ),
    ):
        doctored = body
        for old, new in edits:
            assert old in doctored, old
            doctored = doctored.replace(old, new)
        assert any(expect in p for p in human_only_problems(doctored, "getting")), edits
    assert human_only_problems(body, "getting") == []


def test_the_case_section_checker_fails_when_the_acceptance_is_misplaced() -> None:
    body = text(CASE_GUIDES[0])
    assert case_acceptance_problems(body, "x") == []
    # the heading is gone: the acceptance is then no longer stated as the human's
    assert case_acceptance_problems(body.replace(HUMAN_HEADING, "**Claude Code が実行する**"), "x")
    # an acceptance command above the heading (inside the block described as what Claude Code runs)
    case = CASE_GUIDES[0].stem
    block = f"```bash\nuv run factory pipeline run --case {case}"
    assert block in body
    doctored = body.replace(
        block,
        f"```bash\nuv run factory acceptance --case {case} --candidate <digest> --request-id r\nuv run factory pipeline run --case {case}",
        1,
    )
    assert any("above the human-only heading" in p for p in case_acceptance_problems(doctored, "x"))
    # the heading says Claude Code runs it
    assert case_acceptance_problems(
        body.replace("受入評価は人が行います。", "受入評価は Claude Code が行います。"), "x"
    )
    # the acceptance command is dropped from under the heading
    assert case_acceptance_problems(body.replace("factory acceptance", "factory status"), "x")
    assert case_acceptance_problems("# t\n## 1. x\n本文\n", "x")


def test_the_acceptance_block_checker_fails_on_a_block_given_to_claude_code() -> None:
    human = "受入評価は人が行います。\n\n```bash\nuv run factory acceptance --case a\n```\n"
    agent = "次の受入評価を Claude Code が実行します。\n\n```bash\nmake acceptance CASE=a\n```\n"
    bare = "手順です。\n\n```bash\nmake acceptance CASE=a\n```\n"
    assert fenced_acceptance_problems(human, "x") == []
    assert fenced_acceptance_problems(agent, "x")
    assert fenced_acceptance_problems(bare, "x")
    assert fenced_acceptance_problems("```bash\nmake check\n```\n", "x") == []


def test_the_release_token_checker_fails_on_a_doctored_sentence() -> None:
    assert token_deploy_problems("`release deploy` は操作者の token で行います。", "x")
    assert token_deploy_problems("token を渡して `release rollback` を実行する。", "x")
    assert (
        token_deploy_problems(
            "配備（`release deploy`）は、人が発行した permit を`--permit`で指定して行います。", "x"
        )
        == []
    )
    assert token_deploy_problems("permit の発行（`permit issue`）は、操作者の token を使います。", "x") == []
    assert token_deploy_problems(EXIT_TABLE, "x") == []  # row 64 names both, in different clauses


def test_the_pinned_checker_fails_on_an_altered_row() -> None:
    altered = MARK_DEFINITION.replace("実際に実行した", "実行した")
    assert pinned_problems(altered, MARK_DEFINITION, "x")
    assert pinned_problems(MARK_DEFINITION, MARK_DEFINITION, "x") == []


@pytest.mark.parametrize(
    "old, new",
    [
        ("| 64 | 使い方の誤り", "| 63 | 使い方の誤り"),
        ("| 0 | 成功 |", "| 0 | 成功しました |"),
        ("| 75 | `waiting_human`", "| 76 | `waiting_human`"),
        ("| 77 | kill switch が有効なため", "| 77 | kill switch が無効なため"),
        ("| 5 | `console serve` の port が使用中。他のプロセスには触れず、何も変更しない |\n", ""),
    ],
)
def test_a_doctored_exit_code_table_is_detected(old: str, new: str) -> None:
    body = text(README)
    assert old in body
    doctored = body.replace(old, new)
    assert pinned_problems(doctored, EXIT_TABLE, "x"), (old, new)
    assert pinned_problems(body, EXIT_TABLE, "x") == []


def test_the_prompt_checker_fails_on_a_mark_and_on_a_missing_label() -> None:
    assert prompt_problems(f"{LABEL}\n> 型：「make check を実行して」\n", "x") == []
    assert prompt_problems("> 型：◎ make check を実行して\n", "x")  # a mark, and no label
    assert prompt_problems(f"{LABEL}\n> 型：◎ make check\n", "x")
    assert prompt_problems("> 型：「make check を実行して」\n", "x")  # the label is missing
    assert prompt_problems("本文だけ。型の例はない。\n", "x") == []


def _with_label(*lines: str) -> str:
    return "\n".join([LABEL, "", *lines, ""])


@pytest.mark.parametrize(
    "doctored",
    [
        "> 型：permit issue を実行して",
        "> 型：permit revoke を実行して",
        "> 型：permit serve を起動して",
        "> 型：permit の発行をして、digest を報告して。",
        "> 型：`permit actor-add` で actor を登録して。",
        "> 型：make acceptance CASE=anomaly を実行して。",
        "> 型：factory acceptance --case anomaly を実行して。",
        "> 型：受入評価を実行して、結果を報告して。",
        "> 型：FACTORY_OPERATOR_TOKEN を設定して実行して。",
        "> 型：operator token を入力して permit を出して。",
        "> 型：Claude Code に任せず、permit issue を実行して。",
        "> 型：SMS の本文を貼って、分類して。",
        "> 型：生の SMS を読ませるので、分類して。",
        "> 型：データの行を表示して、確認して。",
        "> 型：学習して。\n> 続けて permit issue を実行して。",  # a continuation line of the blockquote
        "- 型：学習して。\n  続けて受入評価を実行して。",  # a continuation line of a list item
        "型：学習して。\nそのあと make acceptance を実行して。",  # a continuation line of a paragraph
        "> 型：学習して。\n> ◎ 実行済み",  # a mark on a continuation line
        "- 型：学習して。\n  ○ 記録",  # a mark on a list-item continuation
        "- ◎ 型：学習して。",  # a mark in front of the label
        "型：学習して。\n△ 記述",  # a mark on a paragraph continuation
        "> 型：受入評価を実行して、失敗を隠さないこと。",  # a negation of something else must not hide it
    ],
)
def test_the_prompt_checker_fails_on_each_doctored_prompt(doctored: str) -> None:
    assert prompt_problems(_with_label(doctored), "x"), doctored


@pytest.mark.parametrize(
    "fine",
    [
        "> 型：受入評価は実行しないこと（人が行います）。",
        "> 型：受入評価の合格とは書かないこと。",
        "> 型：permit の発行と release deploy は依頼しない（人が行う）。",
        "> 型：非同期 job の token は依頼に含めず、人が入力する。",
        "> 型：データの行は会話に出さないこと。",
        "> 型：生のデータ行・SMS・画像・ラベルは会話に出さないこと。",
        "> 型：anomaly を学習して、state・ran・cache_hits を報告して。\n> 失敗は成功と書かず、原因を示して。",
        "- 型：学習して。\n  終了コードを報告して。",
    ],
)
def test_the_prompt_checker_accepts_the_current_kinds_of_prompt(fine: str) -> None:
    assert prompt_problems(_with_label(fine), "x") == [], fine


def test_the_prompt_checker_needs_the_label_near_each_prompt() -> None:
    far = "\n".join([LABEL, *["本文"] * (LABEL_WINDOW + 5), "> 型：学習して。"])
    assert prompt_problems(far, "x")  # the label is in the document, but not near
    other_section = f"## A\n{LABEL}\n\n> 型：学習して。\n\n## B\n\n> 型：学習して。\n"
    assert [
        p for p in prompt_problems(other_section, "x") if ":8:" in p
    ]  # the second prompt: another section
    assert not [p for p in prompt_problems(other_section, "x") if ":4:" in p]
    after = f"> 型：学習して。\n{LABEL}\n"
    assert prompt_problems(after, "x")  # the label stands after the prompt
    near = f"## A\n{LABEL}\n\n> 型：学習して。\n> 型：報告して。\n"
    assert prompt_problems(near, "x") == []


def test_the_prompt_grouping_joins_continuations_and_keeps_separate_prompts_apart() -> None:
    lines = [
        "> 型：一つ目。",
        "> 二行目。",
        "> 型：二つ目。",
        "",
        "- 型：三つ目。",
        "  続き。",
        "- 型：四つ目。",
        "型：五つ目。",
        "続き。",
        "",
        "他。",
    ]
    groups = prompt_groups(lines)
    assert [g.start for g in groups] == [1, 3, 5, 7, 8]
    assert [len(g.raw) for g in groups] == [2, 1, 2, 1, 2]
    assert groups[0].text == "型：一つ目。\n二行目。"


def test_the_link_checker_fails_on_a_broken_link_and_accepts_a_good_one() -> None:
    base = DOC / "user/guides"
    assert link_problems("[a](../nowhere/none.md)", base)
    assert link_problems("[ok](../../../README.md)", base) == []
    assert anchor_problems("[x](console.md#no-such-heading-anywhere)", base)


def test_the_dev_reference_checker_needs_the_dev_word_on_the_line() -> None:
    assert dev_ref_problems("詳しくは `tests/integration/test_x.py` を見る。", "x")
    assert dev_ref_problems("[ADR](../../dev/adr/0073-x.md)", "x")
    assert dev_ref_problems("開発者向け。`tests/integration/test_x.py`", "x") == []
    assert dev_ref_problems("利用者の手順だけ。`scripts/user/x.py`", "x") == []
    # no line is exempt: a definition row that cites a record is a failure (the old README rows)
    assert dev_ref_problems("| ◎ 実行 | 記録された evidence（`tasks/evidence/`）が実行した |", "x")
    assert dev_ref_problems("| ○ 記録 | 例：[実機確認の記録](docs/dev/report/m7-usage-check.md) C1 |", "x")
    assert dev_ref_problems("詳しくは [ARCHITECTURE.md](ARCHITECTURE.md) を見る。", "x")
    assert dev_ref_problems("（開発者向け：[ARCHITECTURE.md](ARCHITECTURE.md)）", "x") == []


def test_the_dev_tag_checker_fails_on_a_tag_without_a_development_reference() -> None:
    warning = "注意：この操作は元に戻せません（開発者向け）。"  # a user-facing warning excused by the tag
    assert dev_tag_problems(warning, "x")
    assert dev_tag_problems("環境の高速検査（開発者向け。offline） | `make check` |", "x")
    assert dev_tag_problems("開発者向け：`tests/integration/test_x.py`", "x") == []
    assert dev_tag_problems("（開発者向け：[ADR-0073](docs/dev/adr/0073-console-usability.md)）", "x") == []
    assert dev_tag_problems("利用者向けの注意だけ。", "x") == []
    # the pair: a doc that carries the tag on a warning fails the forward check as well as the reverse one
    assert (
        dev_ref_problems("警告。`tests/x.py` を見る。", "x")
        and dev_tag_problems("警告。`tests/x.py` を見る。", "x") == []
    )


def test_the_language_checker_fails_on_a_guide_without_the_section() -> None:
    assert language_problems("# 手順\n\n本文\n", "x")
    assert language_problems(text(CONSOLE), "console") == []


DOCTORED_MAP = "# docs\n## 利用者\n利用者の行。\n## 開発者\n`tests/x.py` を見る開発者の行。\n## 両方が参照する\n共有の行。\n"


def test_user_part_keeps_the_user_section_only() -> None:
    part = user_part(DOCTORED_MAP)
    assert "利用者の行" in part
    assert "開発者の行" not in part and "共有の行" not in part
    assert dev_ref_problems(DOCTORED_MAP, "x") and dev_ref_problems(part, "x") == []
    assert (
        user_part("見出しの無い本文。") == "見出しの無い本文。"
    )  # without the heading the whole text is checked


def test_scoped_narrows_the_map_and_leaves_the_other_documents_whole() -> None:
    assert scoped(README) == text(README) and scoped(GETTING) == text(GETTING)
    narrowed = scoped(MAP)
    assert narrowed == user_part(text(MAP)) and len(narrowed) < len(text(MAP))
    assert "## 開発者" not in narrowed and "## 利用者" not in narrowed
    # the map names the development documents in its own part, so the narrowing is what lets the user part pass
    assert dev_ref_problems(text(MAP), "map"), (
        "the map no longer lists development documents outside its user part"
    )
