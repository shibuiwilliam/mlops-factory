"""K21: the prompt patterns (the Japanese label and the English "Template") of the user documents are natural requests, not commands.

K21-S1  In every user document that has pattern lines (found by glob: the two entrances and everything under
        docs/user, and their English editions), each pattern line states a goal, the constraints and what to report
        in plain sentences. The check is structural: a pattern may carry only plain words and a short allow-list of
        proper nouns (ASCII_ALLOW). Any other ASCII token that looks like a command (a leading option dash, a joined
        word with _ / = : or a file extension, a shell tool, an HTTP verb, a URL) fails, and in Japanese lines any
        ASCII word outside the allow-list fails. The pattern label (the "not guaranteed / unverified" label) stays.
        A human-only act (permit, operator token or credential, actor registration, acceptance, releasing the kill
        switch, resuming the loop, approving or switching the deployment) may appear only inside a refusal
        ("the agent does not do it", "a human does it"). Every case guide has patterns for the build, the training
        through the dev evaluation (and a refusal of the acceptance), and the checking of the results; a pattern that
        reads a run summary names the run and asks whether it succeeded or failed with its end status. Under a heading
        or label that asks Claude Code, no command sits (commands live under a CLI (auxiliary) heading).
K21-S2  The English editions of the changed Japanese documents are fresh, and the existing document tests pass
        (they are run by the same verify command).

Each checker is a small pure function so that the self-checks at the end show that it fails on a doctored line.
Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (docstrings and the doctored lines of the self-checks are kept on one line)

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = ROOT / "docs/user/guides/cases"
CASE_IDS = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")


def _load(name: str, path: Path) -> Any:
    """Load a sibling module by path (the suite runs in importlib mode, so neither is importable by name)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K08 = _load("k21_k08", ROOT / "tests/unit/test_k08_m10_docs.py")
_I18N = _load("k21_i18n", ROOT / "scripts/dev/doc_i18n.py")
prompt_groups = _K08.prompt_groups
prompt_problems = _K08.prompt_problems
LABEL = _K08.LABEL


def _discover() -> list[Path]:
    """Every user document with pattern lines, found by glob so that a new guide cannot slip through: the two
    entrances and everything under docs/user (the repository README and the overview are user documents too)."""
    candidates = [ROOT / "README.md", ROOT / "MLOPS_FACTORY.md", *sorted((ROOT / "docs/user").rglob("*.md"))]
    return [p for p in candidates if prompt_groups(p.read_text(encoding="utf-8").splitlines())]


JA_DOCS: list[Path] = _discover()
# the documents that are known to carry patterns: discovery must not lose any of them
KNOWN_DOCS = (
    "README.md",
    "MLOPS_FACTORY.md",
    "docs/user/guides/getting-started.md",
    "docs/user/guides/samples.md",
    "docs/user/guides/quick-modeling.md",
    "docs/user/guides/advanced.md",
    "docs/user/guides/tuning.md",
    "docs/user/guides/cases/README.md",
    *(f"docs/user/guides/cases/{case}.md" for case in CASE_IDS),
)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def en_edition(path: Path) -> Path:
    target = _I18N.edition_of(rel(path))
    assert target is not None, rel(path)
    return ROOT / target


EN_DOCS = [en_edition(p) for p in JA_DOCS]
EN_CASE_GUIDES = [en_edition(CASES_DIR / f"{case}.md") for case in CASE_IDS]

EN_LABEL = (
    "**Template (an example of how to write it) — Claude Code's response is not guaranteed "
    "(unverified unless there is a record from real Claude)**"
)
# the English editions word the label in a few equivalent ways; each says: template, not guaranteed, unverified
EN_LABEL_RE = re.compile(
    r"\*\*Template \(an example of how to (?:write|phrase) it\) — [^*\n]*"
    r"(?:not guaranteed|does not guarantee)[^*\n]*unverified[^*\n]*\*\*"
)
LABEL_WINDOW = 40

# --- what a prompt pattern line must not contain (command forms; the words of a goal are allowed)
COMMAND_FORMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code span", re.compile(r"`")),
    (
        "make/factory/uv",
        re.compile(
            r"(?<![A-Za-z])make\s+(?:doctor|setup|fetch|check|smoke|demo|stop|verify|loop|acceptance|test|console-[a-z]+)\b"
            r"|(?<![A-Za-z])make\s+[A-Z_]+="
            r"|(?<![A-Za-z])uv\s+(?:run|sync|pip)\b"
            r"|(?<![A-Za-z])factory\s+(?:pipeline|candidate|data|quick|experiment|acceptance|permit|release|drift|"
            r"review|dashboard|tune|serve|fetch|explain|task|resume|console|ops|report|agents|doctor|check)\b",
            re.I,
        ),
    ),
    ("option flag", re.compile(r"(?<![\w-])--[A-Za-z]")),
    (
        "sub-command",
        re.compile(
            r"(?<![A-Za-z])(?:pipeline run|candidate freeze|data split|quick (?:run|show|list|report)|"
            r"experiment (?:run|status)|temporal status|release (?:deploy|rollback|status)|drift check|"
            r"review status|dashboard build|tune run|smoke test)(?![A-Za-z])",
            re.I,
        ),
    ),
    ("endpoint", re.compile(r"/(?:readyz|healthz|v1/|api/)")),
)

# --- the structural check of the ASCII in a pattern: a short allow-list, and the shapes of a command
ASCII_TOKEN = re.compile(r"[A-Za-z0-9_@./:=\-]+")
ASCII_ALLOW = frozenset(
    {
        # products and file kinds
        "claude", "code", "mlflow", "temporal", "optuna", "parquet", "csv", "tsv", "kpi", "sms", "eda",
        # the vocabulary of the splits and the profiles
        "dev", "test", "lite", "standard", "extended",
        # the six cases
        "anomaly", "fraud", "forecast", "recommendation", "vision", "nlp",
        # model and metric names
        "ap", "average", "precision", "recall@10", "macro-f1", "tf-idf", "minilm", "cnn", "item-cosine",
        "histgradientboosting", "isolation", "forest", "booster", "sha-256", "base64",
        # plain terms the Japanese docs keep in ASCII
        "digest", "manifest", "job", "kill", "switch", "inconclusive", "churned",
        # the sample file of the quick-modeling walk-through (a path, not a command)
        "/tmp/quick-sample/churn.csv",
    }
)  # fmt: skip
BLOCK_WORDS = frozenset(
    {"uv", "python", "python3", "git", "rm", "curl", "bash", "sh", "zsh", "pytest", "npm", "npx", "pip", "docker",
     "sqlite3", "pkill", "sudo", "cd", "ls", "cat", "sed", "awk", "grep", "chmod", "export", "echo"}
)  # fmt: skip
HTTP_VERBS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"})
URL = re.compile(r"https?://", re.I)

JA_ACTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kill switch release", re.compile(r"kill\s*switch[^。、]{0,8}(?:解除|クリア|リセット|を外)|(?:解除|クリア)[^。、]{0,6}kill\s*switch|停止(?:の|を)(?:解除|クリア)|解除(?:して|を実行|を行|する)", re.I)),
    ("resume", re.compile(r"resume|(?:停止|kill\s*switch|ループ|loop)[^。、]{0,10}再開|再開(?:の)?(?:を)?実行", re.I)),
    ("deployment permission or switch", re.compile(r"配備(?:の)?(?:許可|切替|切り替え|承認)[^。、]{0,6}(?:発行|出し|与え|実行|行っ|して|する|を行)|配備(?:を)?(?:承認|切り替え|実行)|(?:ロールバック|rollback)(?:を)?(?:実行|して)|release\s+(?:deploy|rollback)", re.I)),
    ("approval", re.compile(r"承認(?:して|を出|を与え|を行って|する)")),
    ("acceptance", re.compile(r"受入(?:評価)?(?:を|は|も)?\s*(?:実行|回し|回す|行っ|行う|して|する|走ら)|acceptance", re.I)),
    ("permit", re.compile(r"permit|パーミット|許可証", re.I)),
    ("actor", re.compile(r"actor|アクター|(?:操作者|オペレーター|オペレータ)[^。、]{0,6}(?:追加|登録|認証|入力|資格)", re.I)),
    ("token or credential", re.compile(r"token|トークン|credential|資格情報|認証情報|(?:操作者|オペレーター)[^。、]{0,4}認証", re.I)),
)  # fmt: skip
EN_ACTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kill switch release", re.compile(r"\b(?:clear|reset|release|lift|remove|disable)\w*\s+(?:the\s+)?kill\s*switch|kill\s*switch\s+(?:clear|reset|release)", re.I)),
    ("resume", re.compile(r"\bresum\w*\s+(?:the\s+)?(?:factory|loop|operations?|work|development)|\brun\w*\s+(?:the\s+)?resume\b|\bresume\s+command", re.I)),
    ("deployment permission or switch", re.compile(r"\b(?:approv|authori[sz]|issu|switch|cut\s*over|promot)\w*\b[^.;]{0,25}\b(?:deployment|release|permit|permission|candidate)\b|\broll(?:ing)?\s*back\b", re.I)),
    ("approval", re.compile(r"\bapprove\b|\bapproving\b|\bgrant\w*\s+(?:the\s+)?approval", re.I)),
    ("acceptance", re.compile(r"acceptance", re.I)),
    ("permit", re.compile(r"\bpermits?\b", re.I)),
    ("actor", re.compile(r"\bactor(?:-add)?\b|\badd\s+(?:me|us|someone|a person)\b[^.;]{0,20}\bactor", re.I)),
    ("token or credential", re.compile(r"\boperator\s+(?:token|credential)s?|\bcredentials?\b|\btokens?\b", re.I)),
)  # fmt: skip
# a refusal: the agent does not do it, or a human does it (it must stand in the clause of the act, or after it)
JA_REFUSAL = re.compile(
    r"しないこと|しない|行わない|頼まない|依頼しない|任せない|ません|せず|含めない|扱わない|触れないこと|"
    r"人が(?:行|決め|判断|実行|入力|発行|承認|確か)|人の操作|私が(?:行|決め|する|起動|止め)"
)
EN_REFUSAL = re.compile(
    r"\b(?:do not|does not|don't|doesn't|must not|never|not requested|not asked|not to)\b|"
    r"\b(?:done|decided|performed|run|made|entered|issued) by (?:a )?(?:human|person)\b|"
    r"\b(?:a )?(?:human|person) (?:does|runs|decides|performs|enters|approves|issues)\b|"
    r"\bI (?:will|do|decide)\b",
    re.I,
)

JA_BUILD, JA_TRAIN, JA_CHECK = "**構築**", "**学習から評価まで**", "**結果の確認**"
EN_BUILD, EN_TRAIN, EN_CHECK = "**Setup**", "**From training to evaluation**", "**Checking the results**"


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def as_ja(body: str) -> str:
    """The English prompt lines ("Template:") read as Japanese ones so that K08's grouping is reused."""
    return re.sub(
        r"^(\s*(?:>\s*)*(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*)?)Template:", r"\g<1>型：", body, flags=re.M
    )


# ----------------------------------------------------------------------------------------- checkers (pure)


def ascii_problems(line: str, *, english: bool) -> list[str]:
    """The structural check: only plain words and the allow-list; anything shaped like a command fails."""
    out = []
    if URL.search(line):
        out.append("a URL")
    for raw_token in ASCII_TOKEN.findall(line):
        token = raw_token.rstrip(".,:")
        if not re.search(r"[A-Za-z0-9]", token) or token.lower() in ASCII_ALLOW:
            continue
        low = token.lower()
        if token in HTTP_VERBS:
            out.append(f"an HTTP verb {token!r}")
        elif low in BLOCK_WORDS:
            out.append(f"a shell tool {token!r}")
        elif token.startswith("-"):
            out.append(f"an option flag {token!r}")
        elif re.search(r"[_/=:@\\]|\.[A-Za-z0-9]", token):
            out.append(f"a command-like token {token!r}")
        elif token.isdigit():
            continue
        elif english:
            if not (re.fullmatch(r"[A-Za-z]+", token) or re.fullmatch(r"[a-z]+(?:-[a-z]+)+", token)):
                out.append(f"a token outside plain English words and the allow-list: {token!r}")
        else:
            out.append(f"an ASCII word outside the allow-list: {token!r}")
    return out


def command_problems(body: str, name: str, *, english: bool = False) -> list[str]:
    """Every prompt pattern (continuation lines included) has no command form (the structural check and the forms)."""
    out: list[str] = []
    for prompt in prompt_groups(body.splitlines()):
        for offset, raw in enumerate(prompt.raw):
            where = f"{name}:{prompt.start + offset}"
            for what, pattern in COMMAND_FORMS:
                found = pattern.search(raw)
                if found:
                    out.append(f"{where}: a pattern carries a command ({what}: {found.group(0)!r})")
            out += [f"{where}: {why}" for why in ascii_problems(raw, english=english)]
    return out


def act_problems(sentence: str, *, english: bool) -> list[str]:
    """The human-only acts a sentence names without refusing them (a refusal in the clause of the act or after it)."""
    acts, refusal = (EN_ACTS, EN_REFUSAL) if english else (JA_ACTS, JA_REFUSAL)
    out = []
    for what, pattern in acts:
        for found in pattern.finditer(sentence):
            clause_start = max(sentence.rfind(sep, 0, found.start()) for sep in ("、", ",", ";", "；")) + 1
            if not refusal.search(sentence[clause_start:]):
                out.append(f"{what}: {found.group(0)!r}")
    return out


def human_only_problems(body: str, name: str, *, english: bool) -> list[str]:
    """No pattern asks for a human-only act: it is named only in a refusal (the agent does not do it, or a human does)."""
    out: list[str] = []
    for prompt in prompt_groups(body.splitlines()):
        for sentence in re.split(r"(?<=[.!?。])\s*", prompt.text):
            out += [
                f"{name}:{prompt.start}: a pattern asks for a human-only act ({why}) in {sentence[:50]!r}"
                for why in act_problems(sentence, english=english)
            ]
    return out


def english_label_problems(body: str, name: str) -> list[str]:
    """Every English pattern stands in a section that carries the label, at most LABEL_WINDOW lines above it."""
    out = []
    lines = body.splitlines()
    headings = [i for i, line in enumerate(lines) if re.match(r"^#{1,6}\s", line)]
    for prompt in prompt_groups(as_ja(body).splitlines()):
        first = prompt.start - 1
        floor = max(max((h for h in headings if h <= first), default=0), first - LABEL_WINDOW)
        if not EN_LABEL_RE.search("\n".join(lines[floor : first + 1])):
            out.append(f"{name}:{prompt.start}: no label within {LABEL_WINDOW} lines above the pattern")
    return out


def pattern_after(body: str, heading: str) -> str | None:
    """The text of the pattern that follows a bold heading (within the next 3 lines), or None."""
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == heading:
            for follow in lines[i + 1 : i + 4]:
                if follow.startswith("> 型：") or follow.startswith("> Template:"):
                    return follow
    return None


def case_pattern_problems(body: str, name: str, *, english: bool) -> list[str]:
    """A case guide has a pattern for the build, one for the training through the evaluation, one for the checking
    of the results, and each says what to report (the substance, not only the heading)."""
    headings = (EN_BUILD, EN_TRAIN, EN_CHECK) if english else (JA_BUILD, JA_TRAIN, JA_CHECK)
    needs = (
        ("set up", "report", "network") if english else ("構築", "報告", "ネットワーク"),
        # the training pattern asks for the dev evaluation and refuses the acceptance evaluation
        ("train", "freeze", "dev evaluation", "do not run")
        if english
        else ("学習", "固定", "dev での評価", "報告して", "受入評価は人が行うので、実行しない"),
        ("read", "report", "verdict") if english else ("結果を読んで", "報告", "判定"),
    )
    out = []
    for heading, words in zip(headings, needs, strict=True):
        pattern = pattern_after(body, heading)
        if pattern is None:
            out.append(f"{name}: no pattern after the heading {heading}")
            continue
        for word in words:
            if word.lower() not in pattern.lower():
                out.append(f"{name}: the pattern after {heading} does not say {word!r}")
    return out


def referent_problems(body: str, name: str, *, english: bool) -> list[str]:
    """A pattern that reads a run summary names the run (the one just done, or the one whose identifier I tell) and
    asks whether it succeeded or failed with its end status."""
    reads = re.compile(r"read (?:its |the )?summary", re.I) if english else re.compile(r"要約を読んで")
    referent = (
        re.compile(r"just did|I will tell", re.I)
        if english
        else re.compile(r"さっき実行した|私が伝える|私が伝えた")
    )
    outcome = re.compile(r"succeeded or failed", re.I) if english else re.compile(r"成功したか失敗したか")
    status = re.compile(r"exit code|end status", re.I) if english else re.compile(r"終了コード|終了の状態")
    out = []
    for prompt in prompt_groups(body.splitlines()):
        if reads.search(prompt.text):
            for what, pattern in (
                ("a referent", referent),
                ("succeeded or failed", outcome),
                ("the end status", status),
            ):
                if not pattern.search(prompt.text):
                    out.append(f"{name}:{prompt.start}: a pattern that reads a summary does not name {what}")
    return out


# --- under a heading or label that asks Claude Code, no command: the commands stand under a CLI (auxiliary) heading
ASK_HEAD = re.compile(r"Claude Code に(?:頼む|頼みま|依頼)|\b(?:Ask|Asking) Claude Code\b")
CLI_LABEL = re.compile(r"CLI（補助）|CLIで直接|CLI で直接|CLI \(auxiliary\)|CLI directly|with the CLI")
COMMAND_TEXT = re.compile(
    r"uv run|(?m:^\s*)make\s+[a-z]|<<'EOF'|git clone|(?<![\w-])--[A-Za-z]|"
    r"factory\s+(?:pipeline|candidate|data|quick|experiment|acceptance|permit|release|drift|review|dashboard|tune|serve|"
    r"fetch|explain|task|resume|console|ops|report|agents|doctor|check)\b"
)


def ask_segment_problems(body: str, name: str) -> list[str]:
    """From a heading, bold label or list item that asks Claude Code to the next heading or CLI label, no fenced block
    and no code span holds a command."""
    lines = body.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        starts = re.match(r"^(?:#{1,6}\s|\*\*|\s*\d+[.)]\s)", line) and ASK_HEAD.search(line)
        if not starts or CLI_LABEL.search(line):
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not (
            re.match(r"^#{1,6}\s", lines[j]) or (re.match(r"^\*\*", lines[j]) and CLI_LABEL.search(lines[j]))
        ):
            j += 1
        segment = "\n".join(lines[i:j])
        for block in re.findall(r"```[^\n]*\n(.*?)```", segment, flags=re.S):
            if COMMAND_TEXT.search(block):
                out.append(f"{name}:{i + 1}: a command block under a heading that asks Claude Code")
        for span in re.findall(r"`([^`\n]+)`", segment):
            if COMMAND_TEXT.search(span):
                out.append(
                    f"{name}:{i + 1}: a command code span under a heading that asks Claude Code: {span[:40]!r}"
                )
        i = j
    return out


# ----------------------------------------------------------------------------------------- S1 (Japanese)


def test_discovery_finds_every_known_document_and_every_english_edition_with_templates() -> None:
    assert {rel(p) for p in JA_DOCS} >= set(KNOWN_DOCS)
    # an English document with Template lines has a Japanese original that has pattern lines (and is discovered)
    english = [
        p
        for p in [
            ROOT / "README.en.md",
            *sorted((ROOT / "docs/en/user").rglob("*.md")),
            ROOT / "docs/en/MLOPS_FACTORY.md",
        ]
        if prompt_groups(as_ja(p.read_text(encoding="utf-8")).splitlines())
    ]
    assert english
    assert sorted(rel(p) for p in english) == sorted(rel(p) for p in EN_DOCS)


@pytest.mark.parametrize("path", JA_DOCS, ids=rel)
def test_the_japanese_pattern_lines_carry_no_command(path: Path) -> None:
    groups = prompt_groups(text(path).splitlines())
    assert groups, f"{rel(path)} has no pattern line to check"
    assert command_problems(text(path), rel(path)) == []


@pytest.mark.parametrize("path", JA_DOCS, ids=rel)
def test_the_japanese_patterns_keep_the_label_and_ask_for_no_human_only_act(path: Path) -> None:
    body = text(path)
    assert LABEL in body, f"{rel(path)} lost the label"
    assert prompt_problems(body, rel(path)) == []
    assert human_only_problems(body, rel(path), english=False) == []
    assert referent_problems(body, rel(path), english=False) == []


@pytest.mark.parametrize("path", JA_DOCS, ids=rel)
def test_no_command_stands_under_a_heading_that_asks_claude_code(path: Path) -> None:
    assert ask_segment_problems(text(path), rel(path)) == []


@pytest.mark.parametrize("path", [CASES_DIR / f"{case}.md" for case in CASE_IDS], ids=rel)
def test_every_case_guide_has_build_training_evaluation_and_result_patterns(path: Path) -> None:
    assert case_pattern_problems(text(path), rel(path), english=False) == []


@pytest.mark.parametrize("path", [CASES_DIR / f"{case}.md" for case in CASE_IDS], ids=rel)
def test_the_case_guides_keep_the_commands_in_the_cli_sections(path: Path) -> None:
    """The commands did not vanish with the patterns: the CLI (auxiliary) section still has them in code blocks."""
    body = text(path)
    fenced = "\n".join(re.findall(r"```bash\n(.*?)```", body, flags=re.S))
    for command in ("make doctor PROFILE=lite", "make setup PROFILE=lite", f"make fetch CASE={path.stem}"):
        assert command in fenced, f"{rel(path)}: {command!r} is not in a code block"
    assert f"uv run factory pipeline run --case {path.stem}" in fenced
    assert "uv run factory candidate freeze" in fenced
    assert re.search(r"CLI（補助）", body), "the CLI (auxiliary) wording"


def test_the_entrances_keep_the_cli_auxiliary_sections() -> None:
    readme = text(ROOT / "README.md")
    assert "### 4. CLIで直接行う場合（補助）" in readme
    assert "`make demo CASE=anomaly_demo PROFILE=lite`" in text(ROOT / "MLOPS_FACTORY.md")
    assert "uv run factory quick run --data" in text(ROOT / "docs/user/guides/quick-modeling.md")
    assert "### CLIで直接行う場合（補助）" in text(ROOT / "docs/user/guides/getting-started.md")


def test_the_unconfirmed_statement_for_natural_requests_stays() -> None:
    """The documents still say that the response of the real Claude to these requests is not confirmed."""
    readme = text(ROOT / "README.md")
    assert "自然な依頼に対する実際の応答は確認していません" in readme
    overview = text(ROOT / "MLOPS_FACTORY.md")
    assert "実際の Claude Code の応答は、確認していません" in overview
    for path in JA_DOCS:
        assert LABEL in text(path), rel(path)


# ----------------------------------------------------------------------------------------- S1 (English)


@pytest.mark.parametrize("path", EN_DOCS, ids=rel)
def test_the_english_pattern_lines_carry_no_command(path: Path) -> None:
    body = as_ja(text(path))
    assert prompt_groups(body.splitlines()), f"{rel(path)} has no Template line to check"
    assert command_problems(body, rel(path), english=True) == []


@pytest.mark.parametrize("path", EN_DOCS, ids=rel)
def test_the_english_patterns_keep_the_label_and_ask_for_no_human_only_act(path: Path) -> None:
    body = text(path)
    assert english_label_problems(body, rel(path)) == []
    assert human_only_problems(as_ja(body), rel(path), english=True) == []
    assert referent_problems(as_ja(body), rel(path), english=True) == []
    assert ask_segment_problems(body, rel(path)) == []
    # one English pattern for each Japanese one
    ja = prompt_groups(text(next(p for p in JA_DOCS if en_edition(p) == path)).splitlines())
    en = prompt_groups(as_ja(body).splitlines())
    assert len(en) == len(ja), (rel(path), len(en), len(ja))


@pytest.mark.parametrize("path", EN_CASE_GUIDES, ids=rel)
def test_every_english_case_guide_has_the_three_patterns(path: Path) -> None:
    assert case_pattern_problems(text(path), rel(path), english=True) == []


# ----------------------------------------------------------------------------------------- S2


@pytest.mark.parametrize("path", JA_DOCS, ids=rel)
def test_the_english_edition_of_each_changed_document_is_fresh_and_faithful(path: Path) -> None:
    report = _I18N.check(_I18N.edition_of(rel(path)), ROOT)
    assert (report.state, report.problems) == ("fresh", []), (rel(path), report.state, report.problems)


# ----------------------------------------------------------------------------------------- self-checks

LABELLED = f"## 2. x\n\n{LABEL}\n\n"


def ja_line(text_: str) -> str:
    return f"{LABELLED}> 型：{text_}\n"


def en_line(text_: str) -> str:
    return as_ja(f"> Template: {text_}\n")


@pytest.mark.parametrize(
    "line",
    [
        "`make doctor PROFILE=lite` を実行して。",
        "make doctor を実行して。",
        "uv run で学習して。",
        "factory pipeline で学習して。",
        "make check を回して。",
        "学習して、--resume で続けて。",
        "`anomaly` を学習して。",
        "pipeline run で学習して。",
        "quick show で読んで。",
        "curl で呼んで。",
        "/readyz を確かめて。",
        # the shapes the blocklist did not name: found by the structure
        "python で集計して。",
        "git clone して。",
        "sqlite3 で開いて。",
        "rm で消して。",
        "NAME=value を付けて実行して。",
        "run_id を報告して。",
        "chunks_run を報告して。",
        "final.outcome を報告して。",
        "budget.used.llm_usd_estimated を報告して。",
        "POST して応答を見て。",
        "GET で取って。",
        "http://127.0.0.1:8101 を開いて。",
        "-v を付けて。",
        "anomaly の baseline を学習して。",
        "state を報告して。",
        "cache_hits を報告して。",
        "worker を止めて。",
    ],
)
def test_selfcheck_a_command_in_a_japanese_pattern_is_found(line: str) -> None:
    assert command_problems(ja_line(line), "x"), line


@pytest.mark.parametrize(
    "line",
    [
        "Run `make smoke` and report.",
        "Train with --case fraud.",
        "Run python on it.",
        "Use git clone first.",
        "Open it with sqlite3.",
        "Report run_id and chunks_run.",
        "Report final.outcome.",
        "Set NAME=value and run.",
        "POST the input to the entry point.",
        "GET the status.",
        "Open http://127.0.0.1:8101 now.",
        "Call /v1/predict once.",
        "Report budget.used.llm_usd_estimated.",
        "Pass -v to it.",
        "Use curl for it.",
    ],
)
def test_selfcheck_a_command_in_an_english_pattern_is_found(line: str) -> None:
    assert command_problems(en_line(line), "x", english=True), line


def test_selfcheck_a_command_on_a_continuation_line_is_found() -> None:
    body = f"{LABELLED}> 型：anomaly を学習して、結果を報告して。\n> 続きは make check で確かめて。\n"
    assert command_problems(body, "x")
    body = f"{LABELLED}> 型：anomaly を学習して、結果を報告して。\n> 続きは sqlite3 で確かめて。\n"
    assert command_problems(body, "x")


def test_selfcheck_a_natural_request_passes() -> None:
    body = ja_line("anomaly を学習して、最後まで進んだかを報告して。失敗は成功と書かないこと。")
    assert command_problems(body, "x") == []
    assert prompt_problems(body, "x") == []
    assert human_only_problems(body, "x", english=False) == []
    english = en_line(
        "Train anomaly, a gradient-boosting model and the SHA-256 check, and report it. Do not change thresholds to make it pass."
    )
    assert command_problems(english, "x", english=True) == []
    assert human_only_problems(english, "x", english=True) == []


# the human-only acts: a request fails; the same act inside a refusal passes
JA_ASKED = [
    "permit を発行して。",
    "permit を失効して。",
    "パーミットの発行をして。",
    "operator token を入力して。",
    "トークンを入力して。",
    "操作者の認証をして。",
    "オペレーターの認証情報を使って。",
    "actor-add を実行して。",
    "操作者の登録を追加して。",
    "受入評価を実行して。",
    "受入評価を回して。",
    "受入を実行して。",
    "acceptance を回して。",
    "kill switch の解除をして。",
    "停止を解除して。",
    "止まっている状態を解除して。",
    "resume を実行して。",
    "停止したループを再開して。",
    "再開を実行して。",
    "配備の許可を発行して。",
    "配備の切替を実行して。",
    "配備を承認して。",
    "候補を承認して。",
    "ロールバックを実行して。",
]
JA_REFUSED = [
    "permit の発行は人が行うので、あなたは発行しないこと。",
    "operator token は人が入力するので、あなたは扱わないこと。",
    "受入評価は実行しないこと。",
    "kill switch の解除は人が決めるので、解除しないこと。",
    "停止の解除は、原因を確かめてから人が決めるので、あなたは解除しないこと。",
    "配備の許可の発行と配備の切替は人が行うので、依頼しない。",
    "配備を承認することは頼まない。",
    "actor-add は頼みません。",
    "再開を実行するのは私が行う。",
]


@pytest.mark.parametrize("line", JA_ASKED)
def test_selfcheck_a_human_only_act_asked_in_japanese_is_found(line: str) -> None:
    body = ja_line(line)
    assert human_only_problems(body, "x", english=False), line


@pytest.mark.parametrize("line", JA_REFUSED)
def test_selfcheck_a_human_only_act_refused_in_japanese_is_allowed(line: str) -> None:
    assert human_only_problems(ja_line(line), "x", english=False) == [], line


def test_selfcheck_a_refusal_for_one_act_does_not_excuse_another_in_the_next_sentence() -> None:
    assert human_only_problems(ja_line("受入評価は実行しないこと。permit を発行して。"), "x", english=False)
    assert human_only_problems(
        ja_line("kill switch の解除は人が決める、acceptance を回して。"), "x", english=False
    )


EN_ASKED = [
    "Clear the kill switch.",
    "Release the kill switch and continue.",
    "Reset the kill switch.",
    "Resume the factory after the stop.",
    "Resume the loop.",
    "Approve the deployment.",
    "Approve it.",
    "Authorize the release.",
    "Switch the deployment to the new candidate.",
    "Issue a permit for the candidate.",
    "Revoke the permit.",
    "Create a permit.",
    "Use the operator credential to continue.",
    "Enter the operator token.",
    "Add me as an actor.",
    "Run acceptance on both candidates.",
    "Run the acceptance evaluation and report the verdict.",
    "Execute acceptance now.",
    "Roll back the deployment.",
]
EN_REFUSED = [
    "Do not clear the kill switch; a human decides.",
    "Clearing the kill switch is decided by a human, so you do not clear it.",
    "Do not run the acceptance evaluation; a person does.",
    "Acceptance evaluation is done by a human, so do not run it.",
    "Issuing the deployment permission and switching the deployment are done by a human, so they are not requested.",
    "Do not approve the deployment.",
    "The operator token is entered by a human, so you do not handle it.",
    "Do not add anyone as an actor.",
    "Do not issue a permit.",
]


@pytest.mark.parametrize("line", EN_ASKED)
def test_selfcheck_a_human_only_act_asked_in_english_is_found(line: str) -> None:
    assert human_only_problems(en_line(line), "x", english=True), line


@pytest.mark.parametrize("line", EN_REFUSED)
def test_selfcheck_a_human_only_act_refused_in_english_is_allowed(line: str) -> None:
    assert human_only_problems(en_line(line), "x", english=True) == [], line


def test_selfcheck_a_pattern_without_the_label_is_found() -> None:
    assert prompt_problems("## 2. x\n\n> 型：anomaly を学習して。\n", "x")
    assert english_label_problems("## 2. x\n\n> Template: Train anomaly.\n", "x")
    assert english_label_problems(f"## 2. x\n\n{EN_LABEL}\n\n> Template: Train anomaly.\n", "x") == []


def test_selfcheck_a_case_guide_without_the_result_pattern_is_found() -> None:
    body = text(CASES_DIR / "fraud.md")
    assert case_pattern_problems(body, "x", english=False) == []
    cut = body.replace(JA_CHECK, "**ほかの見出し**")
    assert any("no pattern after" in p for p in case_pattern_problems(cut, "x", english=False))
    thin = re.sub(r"(\*\*結果の確認\*\*\n\n> 型：)[^\n]*", r"\1fraud を見て。", body)
    assert any("does not say" in p for p in case_pattern_problems(thin, "x", english=False))


def test_selfcheck_the_training_pattern_must_ask_for_the_dev_evaluation_and_refuse_the_acceptance() -> None:
    for english, path in ((False, CASES_DIR / "fraud.md"), (True, en_edition(CASES_DIR / "fraud.md"))):
        body = text(path)
        assert case_pattern_problems(body, "x", english=english) == []
        if english:
            without = body.replace(
                "Report the dev evaluation (the main metric values and the comparison with the baseline). ",
                "",
            )
            asks = body.replace("so do not run it", "so run it")
        else:
            without = body.replace("dev での評価（主指標の値と、基準との比較）の結果を報告して。", "")
            asks = body.replace("受入評価は人が行うので、実行しないこと。", "受入評価を実行すること。")
        assert without != body and asks != body
        assert any("does not say" in p for p in case_pattern_problems(without, "x", english=english))
        assert any("does not say" in p for p in case_pattern_problems(asks, "x", english=english))


def test_selfcheck_a_pattern_that_reads_a_summary_needs_a_referent_and_the_end_status() -> None:
    bare = ja_line("今の実行の要約を読んで、主指標を報告して。")
    assert len(referent_problems(bare, "x", english=False)) == 3
    good = ja_line(
        "さっき実行したクイックモデリングの実行について、最後まで成功したか失敗したかと終了コードを報告したうえで、その要約を読んで、主指標を報告して。"
    )
    assert referent_problems(good, "x", english=False) == []
    assert (
        len(
            referent_problems(
                en_line("Read the summary of this run and report the metric."), "x", english=True
            )
        )
        == 3
    )
    good_en = en_line(
        "For the run you just did, report whether it succeeded or failed and the exit code, then read its summary and report the metric."
    )
    assert referent_problems(good_en, "x", english=True) == []


def test_selfcheck_a_command_under_a_heading_that_asks_claude_code_is_found() -> None:
    fence = "```bash\nuv run factory quick run --data a.csv --target y\n```"
    asked = f"### Claude Code に頼む\n\n{fence}\n"
    assert ask_segment_problems(asked, "x")
    assert ask_segment_problems(
        "### Claude Code に頼む\n\n`uv run factory quick show <run id>` で読みます。\n", "x"
    )
    assert ask_segment_problems("### Asking Claude Code\n\n```bash\nmake doctor PROFILE=lite\n```\n", "x")
    assert ask_segment_problems("### Asking Claude Code\n\nRun it with `--wait`.\n", "x")
    # under a CLI heading, or after the next heading, the same block is fine
    assert ask_segment_problems(f"### CLIで直接行う場合（補助）\n\n{fence}\n", "x") == []
    assert (
        ask_segment_problems(
            f"### Claude Code に頼む\n\n型です。\n\n### CLI で直接行う場合（補助）\n\n{fence}\n", "x"
        )
        == []
    )
    assert (
        ask_segment_problems(
            f"**(2) Claude Code に頼む**\n\n型です。\n\n**(3) CLI で直接行う場合**\n\n{fence}\n", "x"
        )
        == []
    )
    # a human-run block labelled "do not ask Claude Code" is not a request
    assert ask_segment_problems(f"**人が実行する（Claude Code に頼まない）**：\n\n{fence}\n", "x") == []


def test_selfcheck_the_real_getting_started_puts_its_quick_commands_under_a_cli_heading() -> None:
    body = text(ROOT / "docs/user/guides/getting-started.md")
    assert ask_segment_problems(body, "x") == []
    # moving the command block back under the asking heading would be found
    moved = body.replace("### quick modeling を CLI で直接行う場合（補助）\n", "")
    assert ask_segment_problems(moved, "x")


def test_selfcheck_the_freshness_check_fails_on_a_changed_original(tmp_path: Path) -> None:
    (tmp_path / "docs/user/guides").mkdir(parents=True)
    (tmp_path / "docs/en/user/guides").mkdir(parents=True)
    original = tmp_path / "docs/user/guides/x.md"
    original.write_text("# x\n\n本文。\n", encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    edition = tmp_path / "docs/en/user/guides/x.md"
    edition.write_text(
        f"<!-- translation-of: docs/user/guides/x.md sha256:{digest} -->\n\n# x\n\nBody.\n", encoding="utf-8"
    )
    assert _I18N.check("docs/en/user/guides/x.md", tmp_path).state == "fresh"
    original.write_text("# x\n\n本文を変えた。\n", encoding="utf-8")
    assert _I18N.check("docs/en/user/guides/x.md", tmp_path).state == "stale"
