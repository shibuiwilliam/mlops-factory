"""A13-S1 (M22, ADR-0088): the documents of goal-driven discovery say what the code does, and the example of
the guide runs end to end on synthetic data without claiming that a KPI improves.

A13-S1  What is checked, and against what:

        - the commands of the guide RUN: the fenced blocks of the guide (the synthetic-data snippet, the two
          options files, every `uv run factory discover ...` command) are taken out of the Japanese guide
          itself and executed in a real temporary project, in the order of the guide, for the tabular example
          and for the ranking example (real registered human actor and operator token for the person's
          `decide` step, real quick run, real MLflow store, no network). A command that is edited in the
          guide so that it no longer runs fails here;
        - every `uv run factory ...` command of the guide and of design 21 (Japanese and English) parses
          against the real Typer tree, and every `--option` named in a code span exists;
        - the reason codes of the tables are the codes of `discovery/errors.py` with its exit codes (the
          tables are complete), the codes of the approval layer are in `approval/tokens.py`, and the FAQ
          refusals of the guide happen for real with the stated code and exit;
        - the numbers of the documents (caps, the 70/15/15 split, k = 10, counts of options and links, text
          limits, trial ranges, file modes) are the constants of the source, not retyped here;
        - what the guide says is printed and stored is checked against the real outputs: the keys, the file
          names and modes, the audit events, no job row or budget reservation, and no column name, data
          path or goal word in any output line;
        - no document claims that a KPI improves, a cause, a pass or that anything may be deployed (a
          banned-phrase list, and the wording rules of `discovery/wording.py` on every sentence that is not
          a refusal);
        - the English editions are fresh by `scripts/dev/doc_i18n.py`, and the closing marker stands once;
        - the checkers are pure functions and the last tests doctor the documents (a wrong option name, a
          wrong reason code, a wrong number, a causal claim, a stale English edition, a command that no
          longer runs) to show that each doctored copy is caught.

No network is used and nothing is skipped. The pytest process never imports xgboost or lightgbm
(`FACTORY_QUICK_DISABLE_BOOSTERS=1`).
"""

# ruff: noqa: E501  (long literal rows of the document checks are kept on one line)

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.contracts.base import Role
from mlops_factory.control.ledger import Ledger
from mlops_factory.discovery import options as options_mod
from mlops_factory.discovery import profile as profile_mod
from mlops_factory.discovery import project as project_mod
from mlops_factory.discovery import ranking, ranking_core
from mlops_factory.discovery.errors import DEFAULT_EXIT, DiscoveryError, Reason
from mlops_factory.discovery.goal import LEVER_MAX as GOAL_LEVER_MAX
from mlops_factory.discovery.goal import LEVERS_MAX
from mlops_factory.discovery.goal import TEXT_MAX as GOAL_TEXT_MAX
from mlops_factory.discovery.wording import assertive_rule
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.limits import _SIZE_LIMITS, TRIALS_DEFAULT, TRIALS_MAX, TRIALS_MIN

ROOT = Path(__file__).resolve().parents[2]
ROOT_ENV = "FACTORY_PROJECT_ROOT"
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
DEMO = "/tmp/discover-demo"  # the directory the guide writes to; the test puts its own in its place

DESIGN_JA = "docs/design/21-discovery.md"
GUIDE_JA = "docs/user/guides/discovery.md"
DESIGN_EN = "docs/en/design/21-discovery.md"
GUIDE_EN = "docs/en/user/guides/discovery.md"
ALL_DOCS = (DESIGN_JA, GUIDE_JA, DESIGN_EN, GUIDE_EN)
EDITION_OF = {DESIGN_JA: DESIGN_EN, GUIDE_JA: GUIDE_EN}
END_MARKER = "<!-- A13:end -->"
CLI_SOURCES = ("src/mlops_factory/discovery/cli.py",)


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


I18N = _load("a13_doc_i18n", ROOT / "scripts/dev/doc_i18n.py")

# ================================================================================ the pure checkers

FENCE = re.compile(r"^```(\w*)\n(.*?)^```[ \t]*$", re.M | re.S)
SPAN = re.compile(r"`([^`\n]+)`")


def fenced(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in FENCE.finditer(text)]


def prose(text: str) -> str:
    """The text without fenced blocks."""
    return FENCE.sub(" ", text)


def factory_commands(text: str) -> list[str]:
    """Every `uv run factory ...` command of a text: the lines of code blocks (a backslash continues a line)
    and whole inline code spans."""
    out: list[str] = []
    for _lang, block in fenced(text):
        joined = re.sub(r"\\\n\s*", " ", block)
        out += [ln.strip() for ln in joined.splitlines() if ln.strip().startswith("uv run factory ")]
    out += [s for s in SPAN.findall(prose(text)) if s.startswith("uv run factory ")]
    return out


@pytest.fixture(scope="module")
def tree() -> Any:
    from mlops_factory.cli.main import app

    return typer.main.get_command(app)


class CommandProblem(Exception):
    pass


def _usage_error(exc: BaseException) -> bool:
    return any(c.__name__ in ("UsageError", "MissingParameter", "NoSuchOption") for c in type(exc).__mro__)


def parse_command(root: Any, line: str) -> str:
    """Parse a `uv run factory ...` line against the real command tree without running it. Returns the command
    path; a group with nothing after it (a span that names the group) is accepted."""
    tokens = shlex.split(re.sub(r"<[^>]+>", "X", line))
    assert tokens[:3] == ["uv", "run", "factory"], line
    args: list[str] = tokens[3:]
    cmd: Any = root
    path: list[str] = []
    while hasattr(cmd, "commands"):
        if not args:
            if path:
                return " ".join(path)
            raise CommandProblem("no command")
        if args[0] not in cmd.commands:
            raise CommandProblem(f"no such command in {' '.join(path) or 'factory'}: {args[0]}")
        path.append(args[0])
        cmd = cmd.commands[args[0]]
        args = args[1:]
    try:
        cmd.make_context(path[-1], args)
    except Exception as exc:
        if _usage_error(exc):
            raise CommandProblem(str(exc)) from exc
        raise
    return " ".join(path)


def command_problems(root: Any, texts: dict[str, str]) -> list[str]:
    out: list[str] = []
    for name, text in texts.items():
        for line in factory_commands(text):
            try:
                parse_command(root, line)
            except CommandProblem as exc:
                out.append(f"{name}: {line[:70]} -> {str(exc)[:80]}")
    return out


def known_options(root: Any) -> set[str]:
    """Every `--option` of `factory discover` and of `permit actor-add` (the only commands the documents use)."""
    names: set[str] = set()
    for group, subs in (("discover", None), ("permit", ["actor-add"])):
        cmds = root.commands[group].commands
        for sub, cmd in cmds.items():
            if subs is None or sub in subs:
                names |= {o for p in cmd.params for o in getattr(p, "opts", [])}
    return names


def option_problems(root: Any, texts: dict[str, str]) -> list[str]:
    """Every `--option` that a code span or a code block names exists on one of those commands."""
    known = known_options(root)
    out: list[str] = []
    for name, text in texts.items():
        spans = SPAN.findall(prose(text)) + [b for lang, b in fenced(text) if lang == "bash"]
        for span in spans:
            for opt in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", span):
                if opt not in known:
                    out.append(f"{name}: unknown option {opt}")
    return out


FIELD_NAMES = {"lever", "title"}
NOT_CODES = {
    "not_supported",
    *profile_mod.WARNING_CODES,
}  # a value of `option_support` and the profile cautions: no reason codes
APPROVAL_EXIT = {"token_unavailable": 64}  # the approval layer's other refusals exit 1
APPROVAL_CODES = (
    "inside_agent_session",
    "token_unavailable",
    "unauthenticated",
    "self_approval",
    "actor_mismatch",
)
CODE_EXIT_CELL = re.compile(r"`([a-z]+(?:_[a-z]+)*)`\s*[（(](\d+)[）)]")
CODE_ROW = re.compile(r"^\| `([a-z]+(?:_[a-z]+)+)` \| (\d+) \|", re.M)


def expected_exit(code: str) -> int | None:
    try:
        return DEFAULT_EXIT[Reason(code)]
    except ValueError:
        pass
    if code in APPROVAL_CODES:
        return APPROVAL_EXIT.get(code, 1)
    return None


def reason_problems(texts: dict[str, str]) -> list[str]:
    """The table of design 21 lists every reason code with its exit code; every code of every document is a
    real code with the exit the document states."""
    out: list[str] = []
    for name, text in texts.items():
        for code, exit_code in CODE_EXIT_CELL.findall(text) + CODE_ROW.findall(text):
            if code in FIELD_NAMES:  # `lever` (200): a limit of a field, not a code
                continue
            expected = expected_exit(code)
            if expected is None:
                out.append(f"{name}: {code} is no reason code")
            elif int(exit_code) != expected:
                out.append(f"{name}: {code} exits {expected}, the document says {exit_code}")
        if name.endswith("21-discovery.md"):
            rows = {code for code, _ in CODE_ROW.findall(text)}
            if rows != {r.value for r in Reason}:
                out.append(
                    f"{name}: the table misses {sorted({r.value for r in Reason} - rows)} / adds {sorted(rows - {r.value for r in Reason})}"
                )
        # every snake_case word in a code span that looks like a reason ('..._missing', '_invalid') is real
        for span in SPAN.findall(prose(text)):
            if (
                re.fullmatch(
                    r"[a-z]+(?:_[a-z]+)*_(?:missing|invalid|stale|corrupt|evaluated|supported|mismatch|unsuitable|profiled|changed|required|exceeded|unusable|found|busy|unverified)",
                    span,
                )
                and span not in {r.value for r in Reason} | set(APPROVAL_CODES) | NOT_CODES
            ):
                out.append(f"{name}: {span} looks like a reason code but is none")
    return out


def money(n: int) -> str:
    return f"{n:,}"


def number_pairs() -> list[tuple[str, str, str]]:
    """(where, a Japanese snippet, an English snippet) built from the constants of the source."""
    k = ranking_core.TOP_K
    train, valid, test = (round(s * 100) for s in ranking_core.SPLIT_SHARES)
    lite_file, lite_rows, lite_cols = _SIZE_LIMITS["lite"]
    pairs: list[tuple[str, str, str]] = []
    for profile, (events, users, items) in ranking.CAPS.items():
        pairs.append(
            (
                f"cap {profile}",
                f"| {profile} | {money(events)} | {money(users)} | {money(items)} |",
                f"| {profile} | {money(events)} | {money(users)} | {money(items)} |",
            )
        )
    pairs += [
        (
            "options count",
            f"{options_mod.OPTION_MIN}〜{options_mod.OPTION_MAX}件",
            f"{options_mod.OPTION_MIN} to {options_mod.OPTION_MAX}",
        ),
        (
            "chain",
            f"`assumption_chain`（{options_mod.CHAIN_MIN}〜{options_mod.CHAIN_MAX}件",
            f"`assumption_chain` ({options_mod.CHAIN_MIN} to {options_mod.CHAIN_MAX} links",
        ),
        (
            "title",
            f"`title`（{options_mod.TITLE_MAX}文字まで）",
            f"`title` (at most {options_mod.TITLE_MAX} characters)",
        ),
        ("lever", f"`lever`（{options_mod.LEVER_MAX}）", f"`lever` ({options_mod.LEVER_MAX})"),
        (
            "claim",
            f"各`claim`は{options_mod.CLAIM_MAX}文字まで",
            f"each `claim` at most {options_mod.CLAIM_MAX} characters",
        ),
        (
            "text",
            f"他の文は{options_mod.TEXT_MAX}文字まで",
            f"The other texts are at most {options_mod.TEXT_MAX} characters",
        ),
        (
            "options file",
            f"fileは{options_mod.OPTIONS_MAX_BYTES // 1024} KiBまで",
            f"The file is at most {options_mod.OPTIONS_MAX_BYTES // 1024} KiB",
        ),
        (
            "goal text",
            f"1項目{GOAL_TEXT_MAX}文字まで、打ち手は{LEVERS_MAX}件まで（各{GOAL_LEVER_MAX}文字）",
            f"A field has at most {GOAL_TEXT_MAX} characters, and there are at most {LEVERS_MAX} levers ({GOAL_LEVER_MAX} characters each)",
        ),
        (
            "split",
            f"train {train} %・validation {valid} %・test {test} %",
            f"train {train} %, validation {valid} % and test {test} %",
        ),
        ("metrics at k", f"Recall@{k}・NDCG@{k}", f"Recall@{k}, NDCG@{k}"),
        (
            "neighbours",
            f"類似の上位{ranking_core.NEIGHBORS} itemを保つ",
            f"keeps the {ranking_core.NEIGHBORS} most similar items",
        ),
        (
            "svd",
            f"成分は最大{ranking_core.SVD_COMPONENTS}",
            f"at most {ranking_core.SVD_COMPONENTS} components",
        ),
        (
            "bootstrap",
            f"{ranking.BOOTSTRAP_RESAMPLES}回、水準{round(ranking.BOOTSTRAP_LEVEL * 100)} %",
            f"{ranking.BOOTSTRAP_RESAMPLES} resamples, level {round(ranking.BOOTSTRAP_LEVEL * 100)} %",
        ),
        (
            "minimum events",
            f"使えるeventが{ranking.MIN_EVENTS}件以上、userが{ranking.MIN_USERS}以上、trainの窓のitemが{ranking.MIN_ITEMS}以上",
            f"at least {ranking.MIN_EVENTS} usable events, at least {ranking.MIN_USERS} users, at least {ranking.MIN_ITEMS} items in the train window",
        ),
        (
            "minimum windows",
            f"各窓で{ranking.MIN_EVAL_USERS}以上、trainが{ranking.MIN_TRAIN_EVENTS}event以上、各分割が{ranking.MIN_SPLIT_EVENTS}event以上",
            f"at least {ranking.MIN_EVAL_USERS} evaluable users in each of the validation and test windows, at least {ranking.MIN_TRAIN_EVENTS} events in train, and at least {ranking.MIN_SPLIT_EVENTS} events in each split",
        ),
        (
            "ranking minutes",
            f"時間の上限は既定{ranking.MINUTES_DEFAULT}分（最大{ranking.MINUTES_MAX}分）",
            f"The time limit is {ranking.MINUTES_DEFAULT} minutes by default (at most {ranking.MINUTES_MAX} minutes)",
        ),
        (
            "quick defaults",
            f"`trials` {TRIALS_DEFAULT}・`minutes` {project_mod.default_settings()['minutes']}",
            f"`trials` {TRIALS_DEFAULT}, `minutes` {project_mod.default_settings()['minutes']}",
        ),
        (
            "trials range",
            f"`--trials`は{TRIALS_MIN}〜{TRIALS_MAX}",
            f"`--trials` is {TRIALS_MIN} to {TRIALS_MAX}",
        ),
        (
            "profile lite",
            f"lite は{_SIZE_LIMITS['lite'][0] // (1024 * 1024)} MiB・{money(lite_rows)}行・{lite_cols}列",
            f"lite is {lite_file // (1024 * 1024)} MiB, {money(lite_rows)} rows and {lite_cols} columns",
        ),
        (
            "coarse profile",
            f"{profile_mod.DETAIL_MIN_ROWS}行未満の表は粗く",
            f"A table of fewer than {profile_mod.DETAIL_MIN_ROWS} rows is described coarsely",
        ),
        (
            "file modes",
            "directoryは0700、fileは0600",
            "The directory is created with mode 0700 and the files with mode 0600",
        ),
    ]
    return pairs


def number_problems(texts: dict[str, str]) -> list[str]:
    """Design 21 (both languages) holds every number built from the source; the guide holds the ones it
    repeats."""
    out: list[str] = []
    for where, ja, en in number_pairs():
        for name, snippet in ((DESIGN_JA, ja), (DESIGN_EN, en)):
            if snippet not in texts[name]:
                out.append(f"{name}: [{where}] does not contain {snippet!r}")
    lite = ranking.CAPS["lite"]
    std = ranking.CAPS["standard"]
    ext = ranking.CAPS["extended"]
    for name, snippet in (
        (
            GUIDE_JA,
            f"lite は {money(lite[0])} 行・{money(lite[1])} user・{money(lite[2])} item、standard は {money(std[0])}・{money(std[1])}・{money(std[2])}、extended は {money(ext[0])}・{money(ext[1])}・{money(ext[2])}",
        ),
        (
            GUIDE_EN,
            f"lite is {money(lite[0])} rows, {money(lite[1])} users and {money(lite[2])} items; standard is {money(std[0])}, {money(std[1])} and {money(std[2])}; extended is {money(ext[0])}, {money(ext[1])} and {money(ext[2])}",
        ),
        (
            GUIDE_JA,
            f"使える event が {ranking.MIN_EVENTS} 件未満、user が {ranking.MIN_USERS} 未満、train の窓にある item が {ranking.MIN_ITEMS} 未満",
        ),
        (
            GUIDE_EN,
            f"fewer than {ranking.MIN_EVENTS} usable events, fewer than {ranking.MIN_USERS} users or fewer than {ranking.MIN_ITEMS} items in the train window",
        ),
        (
            GUIDE_JA,
            f"train {round(ranking_core.SPLIT_SHARES[0] * 100)} %・validation {round(ranking_core.SPLIT_SHARES[1] * 100)} %・test {round(ranking_core.SPLIT_SHARES[2] * 100)} %",
        ),
        (
            GUIDE_EN,
            f"train {round(ranking_core.SPLIT_SHARES[0] * 100)} %, validation {round(ranking_core.SPLIT_SHARES[1] * 100)} % and test {round(ranking_core.SPLIT_SHARES[2] * 100)} %",
        ),
        (GUIDE_JA, f"Recall@{ranking_core.TOP_K}、NDCG@{ranking_core.TOP_K}"),
        (GUIDE_EN, f"Recall@{ranking_core.TOP_K}, NDCG@{ranking_core.TOP_K}"),
        (
            GUIDE_JA,
            f"`--trials`（{TRIALS_MIN}〜{TRIALS_MAX}、既定 {TRIALS_DEFAULT}）と`--minutes`（既定 {project_mod.default_settings()['minutes']}）",
        ),
        (
            GUIDE_EN,
            f"`--trials` ({TRIALS_MIN} to {TRIALS_MAX}, default {TRIALS_DEFAULT}) and `--minutes` (default {project_mod.default_settings()['minutes']})",
        ),
        (GUIDE_JA, f"{options_mod.OPTION_MIN}〜{options_mod.OPTION_MAX} 件"),
        (GUIDE_EN, f"{options_mod.OPTION_MIN} to {options_mod.OPTION_MAX} items"),
        (GUIDE_JA, "directory は 0700、file は 0600"),
        (GUIDE_EN, "mode 0700 and the files with mode 0600"),
    ):
        if snippet not in texts[name]:
            out.append(f"{name}: does not contain {snippet!r}")
    return out


def words_problems(texts: dict[str, str]) -> list[str]:
    """The codes the documents give for profile cautions, the roles and the kinds are the source's."""
    out: list[str] = []
    for name in (DESIGN_JA, DESIGN_EN):
        for code in profile_mod.WARNING_CODES:
            if f"`{code}`" not in texts[name]:
                out.append(f"{name}: the profile caution {code} is not named")
        for role in profile_mod.ROLES:
            if role not in texts[name]:
                out.append(f"{name}: the role {role} is not named")
        for kind in options_mod.KINDS:
            if f"`{kind}`" not in texts[name]:
                out.append(f"{name}: the option kind {kind} is not named")
    return out


OVERCLAIMS = (
    r"\bguaranteed?\b",
    r"\bproves?\b",
    r"\bcauses\b",
    r"\bcaused by\b",
    r"causal(ly)? (effect|impact)",
    r"\bready to deploy\b",
    r"\b100 ?%",
    r"\bwill (?:\w+ )?(?:increase|raise|improve|boost|lift|reduce)",
    r"\bincreases? (?:the )?sales\b",
    r"\bensures?\b",
    r"\bimproves\b",
    r"\braises? the [\w ]{0,30}\brate\b",
    r"保証され",
    r"因果(が|は)(ある|示)",
    r"確実",
    r"証明",
    r"合格(です|した)",
    r"配備(してよい|できます|可能です)",
    r"必ず(改善|向上|上が)",
    r"(上げ|改善し|向上し|増や)ます",
)
# The EXPLICIT refusal forms of the documents: a claim phrase is allowed only as part of one of these exact
# phrases (they are cut out of the text before the checks). Nothing else is exempt: a negation elsewhere in a
# sentence does not hide a claim in it. Every entry must occur in a document (a stale entry fails a test).
ALLOWED_REFUSALS = (
    "KPIが改善することを示さない",
    "KPIが改善するという断言",
    "KPIが改善すると断言する文を拒否する",
    "KPIが改善する・した、因果、合格・不合格、配備してよい",
    "「KPIが改善する」と断言する文があれば",
    "証明ではない",
    "証明ではありません",
    "KPI が改善することも、案が原因で何かが変わることも、示しません",
    "「合格」や「配備してよい」という判定も出ません",
    "KPI が改善すると断言する文は拒否されます",
    "does not show that the KPI improves",
    "An assertion that the KPI improves",
    "a sentence that asserts that the KPI improves is refused",
    'has a sentence that asserts that "the KPI improves"',
    "a sentence that asserts that the KPI will improve is refused",
    "that the KPI improves or improved, a cause, passing or failing, that it may go live",
    "does not mean that the KPI improves",
    "do not guarantee a response",
    "is not guaranteed",
    'No verdict such as "passed" or "ready to deploy" comes out',
    "it is not evidence that the KPI improves",
    "Do not treat it as a result that shows the KPI improves",
)
REPORT_REFUSALS: tuple[str, ...] = ()  # the report's own sentences need no exemption
SENTENCE = re.compile(r"(?<=[。！？])|(?<=\.)\s+|(?<=\?)\s+|\n")
CLAUSE = re.compile(r"[,、;；]|\band\b|\bbut\b|\bwhich\b|ただし|であり|が、|ので")


def normalise(text: str) -> str:
    return re.sub(r"[ \t]+", " ", SPAN.sub("X", prose(text)).replace("*", ""))


def claim_hits(text: str, allowed: tuple[str, ...] = ALLOWED_REFUSALS) -> list[str]:
    """Every clause of `text` that claims an improvement, a cause, a pass or deployability: a clause (a part
    between commas, `and`, `but`, `which`, ...) that matches an overclaim pattern or that the wording rules of
    `discovery/wording.py` flag. The only exemption is an exact refusal phrase of `ALLOWED_REFUSALS`."""
    body = normalise(text)
    for phrase in allowed:
        body = re.sub(re.escape(phrase), " ", body, flags=re.I)
    out: list[str] = []
    for sentence in SENTENCE.split(body):
        for clause in CLAUSE.split(sentence):
            clause = clause.strip()
            if not clause:
                continue
            hit = next((p for p in OVERCLAIMS if re.search(p, clause, re.I)), None)
            rule = assertive_rule(clause)
            if hit is not None or rule is not None:
                out.append(f"{hit or rule}: {clause[:90]!r}")
    return out


def claim_problems(texts: dict[str, str]) -> list[str]:
    """No clause of any document claims an improvement, a cause, a pass or deployability, except inside an
    enumerated refusal phrase; and every enumerated phrase is still used."""
    out = [f"{name}: {hit}" for name, text in texts.items() for hit in claim_hits(text)]
    joined = "\n".join(normalise(t) for t in texts.values())
    if len(texts) == len(ALL_DOCS):
        out += [f"stale refusal phrase: {p!r}" for p in ALLOWED_REFUSALS if p.lower() not in joined.lower()]
    return out


def marker_problems(texts: dict[str, str]) -> list[str]:
    out = []
    for name, text in texts.items():
        if text.count(END_MARKER) != 1 or not text.rstrip().endswith(END_MARKER):
            out.append(f"{name}: the closing marker must stand once, at the end")
    return out


def i18n_problems(root: Path) -> list[str]:
    """Each English edition is fresh by `doc_i18n` in `root`."""
    out = []
    for ja, en in EDITION_OF.items():
        report = I18N.check(en, root)
        if report.state != "fresh" or report.original != ja:
            out.append(f"{en}: {report.state} {report.problems}")
    return out


def all_texts() -> dict[str, str]:
    return {p: read(p) for p in ALL_DOCS}


# ================================================================================ the cheap document tests


def test_the_documents_name_real_commands_and_real_options(tree: Any) -> None:
    texts = all_texts()
    assert command_problems(tree, texts) == []
    assert option_problems(tree, texts) == []
    for name in ALL_DOCS:
        assert factory_commands(texts[name]), name
    # the Japanese guide and its edition hold the same commands (the edition keeps code byte for byte)
    assert factory_commands(texts[GUIDE_JA]) == factory_commands(texts[GUIDE_EN])
    assert factory_commands(texts[DESIGN_JA]) == factory_commands(texts[DESIGN_EN])
    # every stage's command is named in the guide
    for stage in ("init", "profile", "propose", "decide", "scaffold", "evaluate", "report"):
        assert any(f"discover {stage} " in c for c in factory_commands(texts[GUIDE_JA])), stage


def test_the_reason_code_tables_are_the_codes_of_the_source() -> None:
    texts = all_texts()
    assert reason_problems(texts) == []
    # design 21 lists every code of the source with its exit code, and the guide's FAQ names real ones
    for name in (GUIDE_JA, GUIDE_EN):
        cells = CODE_EXIT_CELL.findall(texts[name])
        assert len(cells) >= 15, name
    # the codes of the approval layer are in its source, as strings
    tokens_src = read("src/mlops_factory/approval/tokens.py")
    for code in APPROVAL_CODES:
        assert f'"{code}"' in tokens_src, code
    assert re.search(r'return EXIT_USAGE if self\.code == "token_unavailable" else EXIT_REFUSED', tokens_src)
    # a code of the quick intake that the design names comes out as quick's own code
    quick_src = read("src/mlops_factory/quick/errors.py")
    for code in ("path_refused", "too_few_rows"):
        assert f'"{code}"' in quick_src
    # the exit codes named in the output paragraph are the contract's
    cli_src = read(CLI_SOURCES[0])
    assert "Exit codes: 0 done, 1 refused or failed, 3 outside a project, 64 usage error." in cli_src
    for name in (DESIGN_JA, DESIGN_EN):
        assert re.search(
            r"0 完了、1 拒否または失敗、3 projectの外、64 使い方の誤り|0 done, 1 refused or failed, 3 outside a project, 64 usage error",
            texts[name],
        )


def test_every_number_of_the_documents_is_a_constant_of_the_source() -> None:
    assert number_problems(all_texts()) == []
    assert words_problems(all_texts()) == []
    # the constants are what the documents say they are (a guard against a source change that the documents miss)
    assert ranking_core.SPLIT_SHARES == (0.70, 0.15, 0.15)
    assert ranking_core.TOP_K == 10
    assert ranking.METRIC_CHOICES == ("ndcg_at_10", "recall_at_10") and ranking.DEFAULT_METRIC == "ndcg_at_10"
    assert tuple(ranking.CAPS) == ("lite", "standard", "extended")
    assert (options_mod.OPTION_MIN, options_mod.OPTION_MAX) == (3, 5)
    assert options_mod.KINDS[0] == "do_nothing" and "ml_search" in options_mod.KINDS
    store_src = read("src/mlops_factory/discovery/store.py")
    assert "_FILE_MODE = 0o600" in store_src
    assert "_PRIVATE_DIR = 0o700" in read("src/mlops_factory/discovery/ids.py")


def test_the_documents_close_with_the_marker_and_the_english_editions_are_fresh() -> None:
    assert marker_problems(all_texts()) == []
    assert i18n_problems(ROOT) == []
    # the whole repository's English editions have no problem either (a broken link or changed code)
    bad = [r for r in I18N.status(ROOT) if r.state == "problem"]
    assert bad == [], [(r.path, r.problems) for r in bad]


def test_no_document_claims_an_improvement_a_cause_a_pass_or_deployability() -> None:
    assert claim_problems(all_texts()) == []
    for name in (GUIDE_JA, GUIDE_EN, DESIGN_JA, DESIGN_EN):
        text = read(name)
        assert "未検証" in text or "unverified" in text
        assert "dev" in text
    # the plain statement of what the guide does not show is the second paragraph of each edition
    assert "KPI が改善することも、案が原因で何かが変わることも、示しません" in read(GUIDE_JA)
    assert "it does not show that the KPI improves, or that an option changes anything" in read(GUIDE_EN)
    # what has not been confirmed is said, and the human steps are named
    for name in (GUIDE_JA, DESIGN_JA):
        text = read(name)
        assert "実Claudeの記録が無い" in text or "実 Claude の記録がありません" in text
        assert "次の買物かご" in text
    for name in (GUIDE_EN, DESIGN_EN):
        text = read(name)
        assert "there is no record from real Claude" in text
        assert "next basket" in text.lower()
        assert "not built" in text or "not implemented" in text


def test_the_prompts_of_the_guide_ask_for_no_human_only_act() -> None:
    """K21 checks the structure of every pattern line; this checks what the guide's four patterns say: the person
    chooses the option, the agent stops, no token or acceptance is asked for, and the result is dev only."""
    ja = [ln for ln in read(GUIDE_JA).splitlines() if ln.startswith("> 型：")]
    en = [ln for ln in read(GUIDE_EN).splitlines() if ln.startswith("> Template:")]
    assert len(ja) == len(en) == 4
    assert "案から一つを選ぶのは私が行うので、あなたは実行せず、そこで止まって" in ja[0]
    assert "Choosing one option is my job, so do not run it, and stop there" in en[0]
    for line in ja + en:
        assert "`" not in line and "uv run" not in line and "--" not in line
        assert not re.search(r"token|トークン|permit|受入|acceptance|actor", line, re.I)
    assert "KPI の改善を示すものではない" in ja[1] and "does not show that the KPI improves" in en[1]
    assert "対応していない" in ja[2] and "not supported" in en[2]
    assert "未検証" in ja[3] and "unverified" in en[3]


# ================================================================================ the walkthrough


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out  # ONE line on stdout
        payload = json.loads(lines[0])
        assert isinstance(payload, dict)
        assert lines[0] == json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return payload


@pytest.fixture(autouse=True)
def _a_persons_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """No agent session marker and no token, whatever shell runs the tests (this one may be Claude Code)."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)


def sections(text: str) -> dict[int, str]:
    parts = re.split(r"^## (\d+)\. ", text, flags=re.M)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


class Step:
    def __init__(self, kind: str, **fields: Any) -> None:
        self.kind, self.fields = kind, fields


def steps_of(block: str) -> list[Step]:
    """The steps of a bash block of the guide: `mkdir -p`, a python heredoc, a `cat > file <<'JSON'` heredoc and
    `uv run factory ...` commands. Any other non-empty line is a line the test cannot run: the guide is then
    wrong (or this parser is)."""
    lines, i = block.split("\n"), 0
    out: list[Step] = []
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("mkdir -p "):
            out.append(Step("mkdir", path=line.split(" ", 2)[2]))
            i += 1
        elif line.startswith("uv run python - <<'PY'"):
            j = lines.index("PY", i)
            out.append(Step("python", source="\n".join(lines[i + 1 : j])))
            i = j + 1
        elif line.startswith("cat > ") and line.endswith("<<'JSON'"):
            j = lines.index("JSON", i)
            out.append(Step("write", path=line.split()[2], content="\n".join(lines[i + 1 : j]) + "\n"))
            i = j + 1
        elif line.startswith("uv run factory "):
            joined = line
            while joined.endswith("\\"):
                i += 1
                joined = joined[:-1].rstrip() + " " + lines[i].strip()
            out.append(Step("factory", line=joined))
            i += 1
        else:
            raise AssertionError(f"a line of the guide that the test cannot run: {line!r}")
    return out


def guide_steps(section_no: int) -> list[Step]:
    body = sections(read(GUIDE_JA))[section_no]
    out: list[Step] = []
    for lang, block in fenced(body):
        assert lang == "bash", lang
        out += steps_of(block)
    return out


class Project:
    """A temporary project with a registered human actor (the role of the guide's `permit actor-add` line) and the
    guide's commands run in it."""

    def __init__(self, tmp: Path) -> None:
        from mlops_factory.cli.main import app

        self.app = app
        self.root = tmp / "proj"
        (self.root / "contracts" / "policy").mkdir(parents=True)
        (self.root / "tasks").mkdir()
        (self.root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
        shutil.copy(ROOT / "contracts/policy/operations.yaml", self.root / "contracts/policy/operations.yaml")
        self.paths = FactoryPaths(self.root).ensure()
        self.demo = tmp / "discover-demo"
        # the person's actor: the role is the one the guide's own `permit actor-add` line names
        (role,) = re.findall(r"permit actor-add --actor-id <actor-id> --role (\w+)", read(GUIDE_JA))[:1]
        self.token = register_actor(self.paths, "alice", Role(role))
        self.seen: list[Result] = []
        self.id = ""
        self.digest = ""

    def invoke(self, *args: str, token: str | None = None) -> Result:
        env: dict[str, str | None] = {
            "FACTORY_NO_NETWORK": "1",
            "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
            ROOT_ENV: str(self.root),
            TOKEN_ENV: token,
        }
        run = CliRunner().invoke(self.app, list(args), env=env, catch_exceptions=False)
        result = Result(run.exit_code, run.stdout, run.stderr)
        self.seen.append(result)
        return result

    def subst(self, text: str) -> str:
        return text.replace(DEMO, str(self.demo)).replace("<ID>", self.id).replace("<DIGEST>", self.digest)

    def discover(self, *args: str, token: str | None = None) -> Result:
        return self.invoke("discover", *args, token=token)

    def command(self, line: str, *, token: str | None = None) -> Result:
        tokens = shlex.split(self.subst(line))
        assert tokens[:3] == ["uv", "run", "factory"], line
        return self.invoke(*tokens[3:], token=token)

    def run_step(self, step: Step) -> Result | None:
        if step.kind == "mkdir":
            Path(self.subst(step.fields["path"])).mkdir(parents=True, exist_ok=True)
        elif step.kind == "python":
            exec(compile(self.subst(step.fields["source"]), "<guide>", "exec"), {"__name__": "__guide__"})
        elif step.kind == "write":
            Path(self.subst(step.fields["path"])).write_text(
                self.subst(step.fields["content"]), encoding="utf-8"
            )
        else:
            return self.run_factory(step.fields["line"])
        return None

    def run_factory(self, line: str) -> Result:
        """Run a command of the guide. The person's `decide` takes the token from the environment, as the guide
        says for a run that is not at a terminal; the form without a digest is refused (not a terminal)."""
        is_decide = " discover decide " in line
        result = self.command(line, token=self.token if is_decide else None)
        if " discover init " in line and result.code == 0:
            self.id = result.json["discovery_id"]
        if " discover propose " in line and result.code == 0:
            self.digest = result.json["options_digest"]
        return result

    @property
    def directory(self) -> Path:
        return Path(self.root, ".factory", "discovery", self.id)

    def events(self) -> list[dict[str, Any]]:
        with Ledger(self.paths.control_db) as led:
            return [e for e in led.events(self.id) if e["entity"] == "discovery"]

    def counts(self) -> dict[str, int]:
        tables = ("jobs", "trials", "requests", "reservations", "reservation_scopes", "charges", "outbox")
        with Ledger(self.paths.control_db) as led:
            return {t: int(led.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def run_section(project: Project, section_no: int) -> dict[str, list[Result]]:
    """Run the guide's steps of a section in order; every command of the guide exits 0, except the person's
    `decide` without a digest, which is refused because the test is not at a terminal."""
    done: dict[str, list[Result]] = {}
    for step in guide_steps(section_no):
        result = project.run_step(step)
        if result is None:
            continue
        line = step.fields["line"]
        name = line.split()[4]
        done.setdefault(name, []).append(result)
        if name == "decide" and "--options-digest" not in line:
            assert result.code == 64 and result.json["reason"] == "options_digest_required", result.err
            assert result.err == "discover: options_digest_required\n"
            continue
        assert result.code == 0, (line, result.code, result.out, result.err)
    return done


@pytest.fixture(scope="module")
def walk(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The whole example of the guide, once: the synthetic data (chapter 4), the tabular example (5) and the
    ranking example (6), in a real temporary project."""
    with pytest.MonkeyPatch.context() as mp:  # a module fixture runs before the per-test shell fixture
        for var, _ in ENV_REFUSALS:
            mp.delenv(var, raising=False)
        mp.delenv(TOKEN_ENV, raising=False)
        project = Project(tmp_path_factory.mktemp("a13"))
        for step in guide_steps(4):
            assert project.run_step(step) is None
        assert sorted(p.name for p in project.demo.iterdir()) == ["customers.csv", "views.csv"]

        tabular = run_section(project, 5)
        tabular_id, tabular_digest = project.id, project.digest
        tabular_dir, tabular_events = project.directory, project.events()

        ranking_results = run_section(project, 6)
        ranking_dir = project.directory
    return {
        "project": project,
        "tabular": tabular,
        "tabular_id": tabular_id,
        "tabular_digest": tabular_digest,
        "tabular_dir": tabular_dir,
        "tabular_events": tabular_events,
        "ranking": ranking_results,
        "ranking_id": project.id,
        "ranking_dir": ranking_dir,
        "ranking_events": project.events(),
    }


def test_the_tabular_example_of_the_guide_runs_end_to_end(walk: dict[str, Any]) -> None:
    done = walk["tabular"]
    assert [len(done[s]) for s in ("init", "profile", "propose")] == [1, 1, 1]
    assert len(done["decide"]) == 2  # the form without a digest (refused: no terminal) and the form with one
    init = done["init"][0].json
    # the guide gives all seven fields, so none is unknown (the guide says what `confirmed` and `unknown` show)
    assert init["unknown"] == [] and len(init["confirmed"]) == 7
    assert {"goal", "confirmed", "unknown", "discovery_id"} <= set(init)
    profile = done["profile"][0].json
    assert "warning_counts" in profile and profile["n_columns"] == 7
    propose = done["propose"][0].json
    assert propose["option_count"] == 3 and propose["option_kinds"] == ["do_nothing", "non_ml", "ml_tabular"]
    assert {o["id"]: o["support"] for o in propose["option_support"]} == {
        "opt-1": "none",
        "opt-2": "none",
        "opt-3": "tabular",
    }
    assert propose["options_digest"].startswith("sha256:")
    # the guide says what option_support shows: the scaffold's name, `none`, or `not_supported`
    for name in (GUIDE_JA, GUIDE_EN):
        paragraph = next(ln for ln in read(name).splitlines() if "`option_support`" in ln and "`none`" in ln)
        assert all(f"`{v}`" in paragraph for v in ("tabular", "ranking", "none", "not_supported")), name

    decided = done["decide"][1].json
    assert decided["option_id"] == "opt-3" and decided["option_kind"] == "ml_tabular"
    assert decided["operator"] == "alice" and decided["options_digest"] == walk["tabular_digest"]

    scaffold = done["scaffold"][0].json
    assert (
        scaffold["template"] == "tabular" and scaffold["task"] == "auto" and scaffold["excluded_count"] == 1
    )

    ev = done["evaluate"][0].json
    for key in (
        "state",
        "primary_metric",
        "test_value",
        "dummy_value",
        "linear_value",
        "verdict_vs_dummy",
        "verdict_vs_linear",
        "quick_run_id",
    ):
        assert key in ev, key
    assert ev["state"] == "succeeded" and ev["evaluation_count"] == 1
    # the quick run is where the guide says, and the project links to it
    assert (walk["project"].root / ".factory" / "quick" / ev["quick_run_id"]).is_dir()
    project_doc = json.loads((walk["tabular_dir"] / "project.json").read_text(encoding="utf-8"))
    assert [e["run_id"] for e in project_doc["evaluations"]] == [ev["quick_run_id"]]
    report = done["report"][0].json
    assert report["dev_values_optimistic"] is True and report["quick_run_id"] == ev["quick_run_id"]


def test_the_ranking_example_of_the_guide_runs_end_to_end(walk: dict[str, Any]) -> None:
    done = walk["ranking"]
    init = done["init"][0].json
    assert init["confirmed"] == ["kpi_name", "direction", "levers"] and len(init["unknown"]) == 4
    propose = done["propose"][0].json
    support = {o["id"]: o["support"] for o in propose["option_support"]}
    assert support == {"opt-1": "none", "opt-2": "none", "opt-3": "ranking", "opt-4": "not_supported"}
    scaffold = done["scaffold"][0].json
    assert scaffold["template"] == "ranking" and scaffold["planned_strategy"] == "time_cutoff"
    assert scaffold["metric"] == ranking.DEFAULT_METRIC
    ev = done["evaluate"][0].json
    for key in (
        "chosen_method",
        "test_value",
        "popularity_value",
        "difference",
        "verdict_vs_popularity",
        "n_users_test",
        "catalog_size",
    ):
        assert key in ev, key
    assert ev["state"] == "succeeded" and ev["chosen_method"] in ("item_cosine", "svd")
    # the synthetic log has three clusters of products: a personalised method beats popularity, as designed
    assert ev["test_value"] > ev["popularity_value"] and ev["difference"] > 0
    assert ev["catalog_size"] == 45  # 3 groups of 15 products, all seen before the test window
    result = walk["ranking_dir"] / "ranking" / f"{ev['run_id']}.json"
    assert result.is_file() and ev["result"].endswith(f"{ev['run_id']}.json")
    report = done["report"][0].json
    assert report["run_id"] == ev["run_id"]


def test_the_files_the_guide_lists_exist_with_the_modes_it_states(walk: dict[str, Any]) -> None:
    guide = read(GUIDE_JA)
    table = sections(guide)[7]
    named = set(re.findall(r"`([a-z_]+\.(?:json|md))`", table))
    assert named == {
        "goal.json",
        "profile.json",
        "options.json",
        "decision.json",
        "project.json",
        "report.md",
        "report.json",
    }
    for directory, extra in ((walk["tabular_dir"], set()), (walk["ranking_dir"], {"ranking"})):
        present = {p.name for p in directory.iterdir() if not p.name.startswith(".")}
        assert (
            present
            == {
                "goal.json",
                "profile.json",
                "options.json",
                "decision.json",
                "project.json",
                "report.json",
                "report.md",
            }
            | extra
        )
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        for p in directory.iterdir():
            if p.is_file() and not p.name.startswith("."):
                assert stat.S_IMODE(p.stat().st_mode) == 0o600, p.name
    # the ranking result is the one file the guide names under `ranking/`
    assert len(list((walk["ranking_dir"] / "ranking").glob("*.json"))) == 1
    # untrusted_data in the files whose text comes from outside, as the guide says
    for name in ("goal.json", "options.json", "profile.json", "project.json", "report.json"):
        assert (
            json.loads((walk["tabular_dir"] / name).read_text(encoding="utf-8"))["untrusted_data"] is True
        ), name


def test_what_the_guide_says_about_the_content_of_the_files(walk: dict[str, Any]) -> None:
    project = walk["project"]
    demo = str(project.demo)
    profile_text = (walk["tabular_dir"] / "profile.json").read_text(encoding="utf-8")
    project_text = (walk["tabular_dir"] / "project.json").read_text(encoding="utf-8")
    assert demo not in profile_text  # profile.json holds no path
    doc = json.loads(project_text)
    assert (
        doc["data"]["path"].endswith("customers.csv") and doc["columns"]["target"] == "repeat_30d"
    )  # project.json does
    assert doc["columns"]["exclude"] == ["customer_id"] and doc["template"] == "tabular"
    decision = json.loads((walk["tabular_dir"] / "decision.json").read_text(encoding="utf-8"))
    for key in ("goal_digest", "profile_digest", "options_digest"):
        assert decision[key].startswith("sha256:")
    assert decision["operator"]["actor_id"] == "alice"
    # the profile holds aggregates: no cell of the synthetic table is in it
    for cell in ("C0001", "north", "south"):
        assert cell not in profile_text
    # the profile holds the digest, the size and the SHA-256 of the table that design 21 lists
    profile_doc = json.loads(profile_text)
    assert {"data_sha256", "n_rows", "n_columns", "goal_digest", "digest"} <= set(profile_doc)
    assert decision["operator"]["role"] == "business_owner" and decision["operator"]["actor_id"] == "alice"
    # the files that the documents say hold no column name, cell or path: the reports and the ranking result
    result_files = list((walk["ranking_dir"] / "ranking").glob("*.json"))
    assert len(result_files) == 1
    for path in (
        *result_files,
        walk["tabular_dir"] / "report.json",
        walk["tabular_dir"] / "report.md",
        walk["ranking_dir"] / "report.json",
        walk["ranking_dir"] / "report.md",
    ):
        text = path.read_text(encoding="utf-8")
        for secret in (
            demo,
            "customer_id",
            "visits_90d",
            "repeat_30d",
            "member_id",
            "product_id",
            "viewed_at",
            "M000",
            "P000",
            "C0001",
        ):
            assert secret not in text, (path.name, secret)
    # the id is the form the guide gives
    assert re.fullmatch(
        r"\d{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", walk["tabular_id"]
    )
    # the ranking project holds the three columns and the fixed design the guide describes
    rdoc = json.loads((walk["ranking_dir"] / "project.json").read_text(encoding="utf-8"))
    assert rdoc["ranking"]["top_k"] == ranking_core.TOP_K and rdoc["ranking"]["methods"] == list(
        ranking_core.METHODS
    )
    assert rdoc["split"]["target_ratios"] == list(ranking_core.SPLIT_SHARES)
    assert rdoc["baseline"]["kinds"] == ["popularity"]


def test_nothing_the_guide_says_is_never_printed_is_printed(walk: dict[str, Any]) -> None:
    project = walk["project"]
    secrets = (
        str(project.demo),
        "customers.csv",
        "views.csv",
        "customer_id",
        "visits_90d",
        "avg_spend",
        "coupon_used",
        "repeat_30d",
        "member_id",
        "product_id",
        "viewed_at",
        "M000",
        "P000",
        "C0001",
        "repeat purchase rate",
        "reminder e-mail",
        "products viewed per member",
        "recommended products",
        project.token,
    )
    assert len(project.seen) >= 15
    for r in project.seen:
        text = r.out + r.err
        for secret in secrets:
            assert secret not in text, (secret, text[:200])
        assert len(r.out.splitlines()) == 1 and len(r.err.splitlines()) <= 1, text


def test_audit_events_are_the_ones_the_guide_lists_and_no_job_or_budget_is_made(walk: dict[str, Any]) -> None:
    guide = read(GUIDE_JA)
    listed = {"initialized", "profiled", "proposed", "decided", "scaffolded", "evaluated", "reported"}
    for kind in listed | {"test_claimed"}:
        assert f"`{kind}`" in guide and f"`{kind}`" in read(GUIDE_EN) and f"`{kind}`" in read(DESIGN_JA), kind
    tab_kinds = [e["kind"] for e in walk["tabular_events"]]
    assert set(tab_kinds) == listed
    rank_kinds = [e["kind"] for e in walk["ranking_events"]]
    assert set(rank_kinds) == listed | {"test_claimed"}
    assert rank_kinds.index("test_claimed") < rank_kinds.index(
        "evaluated"
    )  # claimed before the result is recorded
    assert walk["project"].counts() == dict.fromkeys(
        walk["project"].counts(), 0
    )  # no job row, no reservation


def test_report_says_what_the_guide_says_it_says(walk: dict[str, Any]) -> None:
    for directory in (walk["tabular_dir"], walk["ranking_dir"]):
        md = (directory / "report.md").read_text(encoding="utf-8")
        assert "## Dev values" in md and "## Limits" in md and "## Next decision (a person's)" in md
        assert "(all unverified)" in md and "## To be checked online" in md
        assert "optimistic" in md.lower()
        assert "comparison group" in md  # the online plan
        assert "no change" in md.lower() or "including no change" in md.lower()
        # the report never says the KPI improves, a cause or a pass; its own sentences pass the wording rules
        body = md.split("## Chain of assumptions")[0] + md.split("## To be checked online")[1]
        assert claim_hits(body, REPORT_REFUSALS) == []
        for word in ("passed", "ready to deploy", "accepted"):
            assert word not in md.lower()
    # the five parts of the guide (chapter 8) are in the report
    for name in (GUIDE_JA, GUIDE_EN):
        plan = sections(read(name))[8]
        assert all(f"\n{n}. " in plan for n in range(1, 6)) and "\n6. " not in plan


# ================================================================================ the FAQ refusals happen for real


def fresh_discovery(project: Project) -> None:
    """A new discovery with the guide's tabular goal, profile and options (the guide's own commands)."""
    steps = guide_steps(5)
    commands = [s for s in steps if s.kind == "factory"]
    write = next(s for s in steps if s.kind == "write")
    project.run_step(commands[0])  # init
    project.run_step(commands[1])  # profile
    project.run_step(write)
    result = project.run_step(commands[2])  # propose
    assert result is not None and result.code == 0, result.err if result else ""


def doc_options(name: str) -> list[dict[str, Any]]:
    write = next(s for s in guide_steps(5 if name == "tabular" else 6) if s.kind == "write")
    loaded: list[dict[str, Any]] = json.loads(write.fields["content"])["options"]
    return loaded


def refused(r: Result, reason: str, code: int) -> None:
    assert r.code == code, (r.code, r.out, r.err)
    assert r.json["reason"] == reason and r.json["exit_code"] == code
    assert r.err == f"discover: {reason}\n"


def expected_cell(reason: str) -> tuple[str, int]:
    """The (code, exit) pair that the Japanese FAQ names for a reason, read from the guide."""
    faq = sections(read(GUIDE_JA))[9]
    pairs = {c: int(e) for c, e in CODE_EXIT_CELL.findall(faq)}
    assert reason in pairs, f"the FAQ does not name {reason}"
    return reason, pairs[reason]


def test_the_options_refusals_of_the_faq(tmp_path: Path, walk: dict[str, Any]) -> None:
    project: Project = walk["project"]
    base = doc_options("tabular")
    file = project.demo / "faq-options.json"

    def propose(options: list[dict[str, Any]]) -> Result:
        file.write_text(json.dumps({"options": options}), encoding="utf-8")
        return project.discover("propose", "--id", project.id, "--file", str(file))

    fresh_discovery(project)
    # a sentence that asserts an improvement (the title is a claim field): refused with the rule and the place
    asserted = [dict(o) for o in base]
    asserted[2] = {**asserted[2], "title": "The reminder will improve the repeat purchase rate"}
    r = propose(asserted)
    refused(r, *expected_cell("assertive_claim"))
    assert r.json["detail"]["fields"] == ["options.3.title"] and "will_effect" in r.json["detail"]["rules"]
    assert "improve" not in r.out  # the sentence is never echoed
    # the hedged hypothesis of the guide passes (the same field, written as a hypothesis)
    hedged = [dict(o) for o in base]
    hedged[2] = {**hedged[2], "title": "The reminder may improve the repeat purchase rate"}
    assert propose(hedged).code == 0
    # a link that is anything but unverified
    verified = [json.loads(json.dumps(o)) for o in base]
    verified[2]["assumption_chain"][0]["status"] = "verified"
    refused(propose(verified), *expected_cell("chain_not_unverified"))
    # the count of options, the do-nothing option and the non-ML option
    refused(propose(base[:2]), *expected_cell("options_invalid"))
    refused(
        propose([base[0], base[2], dict(base[2], title="Another", lever="Another lever")]),
        *expected_cell("options_invalid"),
    )
    # no profile yet: a discovery that only has its goal
    goal_only = project.discover("init", "--kpi-name", "x kpi", "--direction", "increase")
    pid = goal_only.json["discovery_id"]
    refused(project.discover("propose", "--id", pid, "--file", str(file)), *expected_cell("profile_missing"))


def test_the_gate_refusals_of_the_faq(walk: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    project: Project = walk["project"]
    base = doc_options("tabular")
    fresh_discovery(project)
    csv = str(project.demo / "customers.csv")
    discovery = project.id
    scaffold_args = ("scaffold", "--id", discovery, "--data", csv, "--target", "repeat_30d")

    # no decision yet
    refused(project.discover(*scaffold_args), *expected_cell("decision_missing"))
    # decide without a digest and without a terminal; then without a token; then with a wrong one; then in an agent session
    r = project.discover("decide", "--id", discovery, "--option", "opt-3", token=project.token)
    refused(r, *expected_cell("options_digest_required"))
    digest = project.digest
    args = ("decide", "--id", discovery, "--option", "opt-3", "--options-digest", digest)
    refused(project.discover(*args), *expected_cell("token_unavailable"))
    refused(
        project.discover(*args, token="fct_not-a-registered-token-0000"), *expected_cell("unauthenticated")
    )
    var, value = ENV_REFUSALS[0]
    monkeypatch.setenv(var, value)
    refused(project.discover(*args, token=project.token), *expected_cell("inside_agent_session"))
    monkeypatch.delenv(var)
    assert not (project.directory / "decision.json").exists()  # nothing was decided by any of them
    # a person decides (the guide's form with a digest), then the same decision again
    assert project.discover(*args, token=project.token).code == 0
    refused(project.discover(*args, token=project.token), *expected_cell("already_decided"))
    # options that changed after the decision: the decision is stale
    changed = [dict(o) for o in base]
    changed[2] = {**changed[2], "title": "Score customers and send a reminder to some of them"}
    f = project.demo / "changed.json"
    f.write_text(json.dumps({"options": changed}), encoding="utf-8")
    assert project.discover("propose", "--id", discovery, "--file", str(f)).code == 0
    refused(project.discover(*scaffold_args), *expected_cell("decision_stale"))
    assert not (project.directory / "project.json").exists()


def test_the_scaffold_refusals_of_the_faq(walk: dict[str, Any]) -> None:
    project: Project = walk["project"]
    csv = str(project.demo / "customers.csv")

    # an option that is not a machine-learning option: do nothing (opt-1)
    fresh_discovery(project)
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-1",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    refused(
        project.discover("scaffold", "--id", project.id, "--data", csv, "--target", "repeat_30d"),
        *expected_cell("option_not_ml"),
    )

    # a search idea (the guide's ranking options file, opt-4)
    ranking_options = doc_options("ranking")
    steps = [s for s in guide_steps(6) if s.kind == "factory"]
    project.run_step(steps[0])
    project.run_step(steps[1])
    f = project.demo / "ranking-options.json"
    f.write_text(json.dumps({"options": ranking_options}), encoding="utf-8")
    proposed = project.discover("propose", "--id", project.id, "--file", str(f))
    assert proposed.code == 0
    project.digest = proposed.json["options_digest"]
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-4",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    views = str(project.demo / "views.csv")
    refused(
        project.discover(
            "scaffold",
            "--id",
            project.id,
            "--data",
            views,
            "--template",
            "ranking",
            "--user-column",
            "member_id",
            "--item-column",
            "product_id",
            "--time-column",
            "viewed_at",
        ),
        *expected_cell("option_not_supported"),
    )

    # the tabular example, decided (opt-3): a table that was not profiled, a missing column, an unsuitable column
    fresh_discovery(project)
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-3",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    other = project.demo / "another.csv"
    other.write_text(
        (project.demo / "customers.csv").read_text(encoding="utf-8").replace("north", "northern"),
        encoding="utf-8",
    )
    refused(
        project.discover("scaffold", "--id", project.id, "--data", str(other), "--target", "repeat_30d"),
        *expected_cell("data_not_profiled"),
    )
    missing = project.discover("scaffold", "--id", project.id, "--data", csv, "--target", "no_such_column")
    refused(missing, *expected_cell("column_not_found"))
    assert "no_such_column" not in missing.out + missing.err  # the column is never named
    refused(
        project.discover("scaffold", "--id", project.id, "--data", csv, "--target", "customer_id"),
        *expected_cell("column_unsuitable"),
    )
    assert not (project.directory / "project.json").exists()


def test_the_evaluation_refusals_of_the_faq(walk: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    project: Project = walk["project"]
    # the tabular example was evaluated once: a second evaluation and a new scaffold are refused
    tab = walk["tabular_id"]
    csv = str(project.demo / "customers.csv")
    refused(project.discover("evaluate", "--id", tab), *expected_cell("already_evaluated"))
    refused(
        project.discover("scaffold", "--id", tab, "--data", csv, "--target", "repeat_30d"),
        *expected_cell("project_evaluated"),
    )
    # the ranking example: the caps of the guide are the ones in force (a smaller cap refuses, nothing is sampled)
    views = str(project.demo / "views.csv")
    rank = walk["ranking_id"]
    refused(project.discover("evaluate", "--id", rank), *expected_cell("already_evaluated"))
    # a table over a cap, on a discovery of its own
    steps = [s for s in guide_steps(6) if s.kind == "factory"]
    project.run_step(steps[0])
    project.run_step(steps[1])
    write = next(s for s in guide_steps(6) if s.kind == "write")
    project.run_step(write)
    project.run_step(steps[2])
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-3",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    scaffold = project.discover(
        "scaffold",
        "--id",
        project.id,
        "--data",
        views,
        "--template",
        "ranking",
        "--user-column",
        "member_id",
        "--item-column",
        "product_id",
        "--time-column",
        "viewed_at",
    )
    assert scaffold.code == 0, scaffold.err
    real_cap = ranking.CAPS["lite"]
    monkeypatch.setitem(ranking.CAPS, "lite", (100, 10, 10))
    refused(project.discover("evaluate", "--id", project.id), *expected_cell("ranking_limit_exceeded"))
    monkeypatch.setitem(ranking.CAPS, "lite", real_cap)
    # the kill switch stops the evaluation before the test split is used (design 21 chapter 11)
    from mlops_factory.quick import guard

    real_state = guard.kill_switch_state
    monkeypatch.setattr(guard, "kill_switch_state", lambda root: True)
    stopped = project.discover("evaluate", "--id", project.id)
    refused(stopped, "kill_switch_set", 1)
    assert stopped.json["detail"]["quick_exit"] == 75
    assert "test_claimed" not in [e["kind"] for e in project.events()]
    monkeypatch.setattr(guard, "kill_switch_state", real_state)
    # the time column in the form the guide says is refused: dd/mm/yyyy
    swapped = project.demo / "views-dmy.csv"
    lines = (project.demo / "views.csv").read_text(encoding="utf-8").splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        user, item, when = line.split(",")
        date = when.split(" ")[0].split("-")
        out.append(f"{user},{item},{date[2]}/{date[1]}/{date[0]} {when.split(' ')[1]}")
    swapped.write_text("\n".join(out) + "\n", encoding="utf-8")
    project.run_step(steps[0])
    assert project.discover("profile", "--id", project.id, "--data", str(swapped)).code == 0
    project.run_step(write)
    project.run_step(steps[2])
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-3",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    assert (
        project.discover(
            "scaffold",
            "--id",
            project.id,
            "--data",
            str(swapped),
            "--template",
            "ranking",
            "--user-column",
            "member_id",
            "--item-column",
            "product_id",
            "--time-column",
            "viewed_at",
        ).code
        == 0
    )
    r = project.discover("evaluate", "--id", project.id)
    refused(r, *expected_cell("ranking_data_unusable"))
    assert r.json["detail"]["why"] == "time_format_not_iso"
    # nothing is spent by a refusal before the claim: the project can still be evaluated once the table is fixed
    assert "test_claimed" not in [e["kind"] for e in project.events()]


def test_the_exit_codes_the_guide_states(
    walk: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit 0 done, 1 refused or failed, 3 outside a project, 64 usage error: the guide (chapter 4) and design 21."""
    project: Project = walk["project"]
    assert project.seen[0].code == 0 and project.seen[0].json["exit_code"] == 0
    refused(project.discover("evaluate"), "invalid_argument", 64)  # a required option is missing
    unknown = project.discover("profile", "--id", project.id, "--no-such-option", "x")
    assert unknown.code == 64 and unknown.json["reason"] == "invalid_argument"
    monkeypatch.chdir(tmp_path)  # a directory that is no project
    outside = CliRunner().invoke(
        project.app, ["discover", "init", "--kpi-name", "x kpi"], env={ROOT_ENV: None}, catch_exceptions=False
    )
    assert outside.exit_code == 3 and json.loads(outside.stdout)["reason"] == "outside_project"
    for name in (GUIDE_JA, GUIDE_EN):
        assert "64" in read(name) and "3" in read(name)
    assert "終了 0、拒否は終了 1（使い方の誤りは 64、プロジェクトの外は 3）" in read(GUIDE_JA)
    assert "Success is exit 0, a refusal is exit 1 (a usage error is 64, outside a project is 3)" in read(
        GUIDE_EN
    )


# ================================================================================ review of A13: what the documents must say


PLANTED = {
    GUIDE_JA: "**この例の信号は、作り物に仕込んだものです。** `repeat_30d`は`visits_90d`・`avg_spend`・`coupon_used`から生成していて、閲覧の履歴は商品の 3 つのまとまりを 90 % の確率で選ぶように作っています。この例の値や判定語は、実際のデータについて何も言いません。",
    GUIDE_EN: "**The signal in this example is planted.** `repeat_30d` is generated from `visits_90d`, `avg_spend` and `coupon_used`, and the view log is built so that members choose products from one of 3 clusters with a 90 % chance. The values and the verdict words of this example say nothing about real data.",
    DESIGN_JA: "**合成の例の信号は仕込んだもの**：手順書の例では、`repeat_30d`は`visits_90d`・`avg_spend`・`coupon_used`から生成し、閲覧の履歴は商品の3つのまとまりを90 %の確率で選ぶように作っている。例の値と判定語は、実際のデータについて何も言わない。",
    DESIGN_EN: "**The signal of the synthetic example is planted**: in the example of the guide, `repeat_30d` is generated from `visits_90d`, `avg_spend` and `coupon_used`, and the view log is built so that members choose products from one of 3 clusters with a 90 % chance. The values and the verdict words of the example say nothing about real data.",
}
TOKEN_ROUTE = {
    GUIDE_JA: "agent（Claude Code・Codex・OpenCode）は、`FACTORY_OPERATOR_TOKEN`と`.factory/operator`を読まず、設定せず、求めず、貼らず、`discover decide`も実行してはいけません。agent の session では拒否されますが、同じ OS のユーザーの別 process が迂回することは止められません",
    GUIDE_EN: "An agent (Claude Code, Codex, OpenCode) must never read, set, ask for or paste `FACTORY_OPERATOR_TOKEN` or `.factory/operator`, and must never run `discover decide`. It is refused in an agent session, but a different process of the same OS user that goes around the gate cannot be stopped",
    DESIGN_JA: "`FACTORY_OPERATOR_TOKEN`で渡す経路は、人が自分で書く自動化のためだけにある。agent（Claude Code・Codex・OpenCode）は、`FACTORY_OPERATOR_TOKEN`と`.factory/operator`を読まず、設定せず、求めず、貼らず、`discover decide`も実行してはいけない。agentのsessionでは拒否されるが、同じOSのユーザーの別processが迂回することは止められない",
    DESIGN_EN: "the route that passes the token in `FACTORY_OPERATOR_TOKEN` is only for a person's own automation. An agent (Claude Code, Codex, OpenCode) must never read, set, ask for or paste `FACTORY_OPERATOR_TOKEN` or `.factory/operator`, and must never run `discover decide`. It is refused in an agent session, but a different process of the same OS user that goes around the gate cannot be stopped",
}


def test_the_documents_say_that_the_signal_of_the_example_is_planted_and_it_is() -> None:
    texts = all_texts()
    for name, sentence in PLANTED.items():
        assert sentence in texts[name], name
    # the snippet of the guide really plants it: the target comes from visits, spend and the coupon, and the
    # view log has 3 groups that pick their own group's products with probability 0.9
    source = next(s.fields["source"] for s in guide_steps(4) if s.kind == "python")
    assert "score = 0.35 * (visits - 6) + 0.03 * (spend - 60) + 0.5 * coupon + rng.gauss(0, 1)" in source
    assert "int(score > 0)" in source
    assert (
        "for group in range(3):" in source
        and "home = group if rng.random() < 0.9 else rng.randrange(3)" in source
    )


def test_the_documents_say_that_an_agent_never_touches_the_operator_token() -> None:
    texts = all_texts()
    for name, sentence in TOKEN_ROUTE.items():
        assert sentence in texts[name], name
    # the names are the real ones: the env variable the token reader looks at, and the skill that forbids it
    assert TOKEN_ENV == "FACTORY_OPERATOR_TOKEN" and f'TOKEN_ENV = "{TOKEN_ENV}"' in read(
        "src/mlops_factory/approval/tokens.py"
    )
    skill = read(".claude/skills/discover-measures/SKILL.md")
    assert (
        "FACTORY_OPERATOR_TOKEN" in skill
        and ".factory/operator" in skill
        and "Never run this command yourself" in skill
    )


def _ranking_case(project: Project, name: str, rows: list[tuple[str, str, str]]) -> Result:
    """The guide's own ranking steps (init, profile, options, decide, scaffold) on a table of these rows; returns
    the result of `evaluate`."""
    path = project.demo / f"{name}.csv"
    path.write_text(
        "member_id,product_id,viewed_at\n" + "".join(f"{u},{i},{w}\n" for u, i, w in rows), encoding="utf-8"
    )
    factory = [s for s in guide_steps(6) if s.kind == "factory"]
    write = next(s for s in guide_steps(6) if s.kind == "write")
    project.run_step(factory[0])
    assert project.discover("profile", "--id", project.id, "--data", str(path)).code == 0
    project.run_step(write)
    project.run_step(factory[2])
    assert (
        project.discover(
            "decide",
            "--id",
            project.id,
            "--option",
            "opt-3",
            "--options-digest",
            project.digest,
            token=project.token,
        ).code
        == 0
    )
    columns = ("--user-column", "member_id", "--item-column", "product_id", "--time-column", "viewed_at")
    scaffold = project.discover(
        "scaffold", "--id", project.id, "--data", str(path), "--template", "ranking", *columns
    )
    assert scaffold.code == 0, scaffold.err
    return project.discover("evaluate", "--id", project.id)


def test_coarse_times_change_the_real_shares_and_the_example_keeps_70_15_15(walk: dict[str, Any]) -> None:
    from datetime import datetime

    # the example of the guide: minute resolution, so the shares are the documented ones
    frame = (walk["project"].demo / "views.csv").read_text(encoding="utf-8").splitlines()[1:]
    times = np.array(
        [datetime.strptime(line.split(",")[2], "%Y-%m-%d %H:%M:%S").timestamp() for line in frame]
    )
    shares = np.array(ranking_core.time_split(times).counts()) / len(times)
    assert np.allclose(shares, ranking_core.SPLIT_SHARES, atol=0.01), shares
    # coarse times: 100 events, 20 on each of 5 dates -> 80/20/0 (the cutoff's own time goes to the earlier split)
    dates = np.repeat(np.arange(5, dtype=float), 20)
    assert ranking_core.time_split(dates).counts() == (80, 20, 0)
    with pytest.raises(DiscoveryError) as err:
        ranking._check_split(ranking_core.time_split(dates))
    assert err.value.reason == "ranking_data_unusable" and err.value.detail["why"] == "split_too_small"
    # and the same table through the guide's commands is refused as the documents say
    rows = [(f"U{i % 25:02d}", f"P{i % 12:02d}", f"2024-01-{1 + i // 20:02d}") for i in range(100)]
    result = _ranking_case(walk["project"], "five-dates", rows)
    refused(result, "ranking_data_unusable", 1)
    assert result.json["detail"]["why"] == "split_too_small"
    assert "80/20/0" in read(DESIGN_JA) and "80/20/0" in read(DESIGN_EN)
    assert "70/15/15 からずれます" in read(GUIDE_JA) and "drift from 70/15/15" in read(GUIDE_EN)


def test_the_item_minimum_is_checked_on_the_train_catalog_and_the_metric_is_a_scaffold_option(
    walk: dict[str, Any], tree: Any
) -> None:
    # 12 items in the table, but only 5 of them before the train cutoff: refused with `too_few_items`
    rows = [
        (
            f"U{i % 60:02d}",
            f"P{i % 5:02d}" if i < 420 else f"P{i % 12:02d}",
            f"2024-01-01 {i // 60:02d}:{i % 60:02d}:00",
        )
        for i in range(600)
    ]
    result = _ranking_case(walk["project"], "late-items", rows)
    refused(result, "ranking_data_unusable", 1)
    assert result.json["detail"]["why"] == "too_few_items"
    for name, text in (
        (GUIDE_JA, "train の窓にある item が"),
        (GUIDE_EN, "fewer than 10 items in the train window"),
    ):
        assert text in read(name), name
    assert "trainの窓のitemが" in read(DESIGN_JA) and "10 items in the train window" in read(DESIGN_EN)
    # `--metric` is an option of `scaffold`, not of `evaluate`
    commands = tree.commands["discover"].commands
    assert "--metric" in {o for p in commands["scaffold"].params for o in getattr(p, "opts", [])}
    assert "--metric" not in {o for p in commands["evaluate"].params for o in getattr(p, "opts", [])}
    assert (
        "`scaffold`の`--metric ndcg_at_10`（既定）か`--metric recall_at_10`で選びます（`evaluate`には`--metric`がありません）"
        in read(GUIDE_JA)
    )
    assert (
        "`--metric ndcg_at_10` (the default) or `--metric recall_at_10` of `scaffold` (`evaluate` has no `--metric`)"
        in read(GUIDE_EN)
    )


def test_design_21_says_where_it_departs_from_adr_0088() -> None:
    assert (
        "basket"
        not in "".join(
            p.read_text(encoding="utf-8") for p in (ROOT / "src/mlops_factory/discovery").glob("*.py")
        ).lower()
    )
    assert profile_mod.ROLES == ("id", "time", "category", "numeric", "text", "boolean")
    assert "query" not in profile_mod.ROLES and "label" not in profile_mod.ROLES
    assert "**ADR-0088との差**" in read(DESIGN_JA) and "**Where this differs from ADR-0088**" in read(
        DESIGN_EN
    )
    for name in (DESIGN_JA, DESIGN_EN):
        assert "`id`" in read(name) and "`boolean`" in read(name)


# ================================================================================ doctored documents are caught


def doctored(old: str, new: str, names: tuple[str, ...] = (GUIDE_JA,)) -> dict[str, str]:
    texts = all_texts()
    for name in names:
        assert old in texts[name], (name, old)
        texts[name] = texts[name].replace(old, new)
    return texts


def test_a_wrong_option_name_is_caught(tree: Any) -> None:
    assert option_problems(tree, all_texts()) == []
    assert option_problems(tree, doctored("--exclude customer_id", "--exclud customer_id"))
    assert option_problems(tree, doctored("--options-digest <DIGEST>", "--option-digest <DIGEST>"))
    assert command_problems(tree, doctored("--target repeat_30d", "--targets repeat_30d"))


def test_a_wrong_reason_code_or_exit_code_is_caught() -> None:
    assert reason_problems(all_texts()) == []
    assert reason_problems(doctored("`assertive_claim`（64）", "`assertive_claims`（64）"))
    assert reason_problems(doctored("`assertive_claim`（64）", "`assertive_claim`（1）"))
    assert reason_problems(
        doctored("| `already_evaluated` | 1 |", "| `already_evaluated` | 64 |", (DESIGN_JA,))
    )
    assert reason_problems(
        doctored("| `ranking_time_limit` | 1 | 時間の上限が、testの前に来た |\n", "", (DESIGN_JA,))
    )  # an incomplete table
    assert reason_problems(doctored("`decision_stale` (1)", "`decision_old` (1)", (GUIDE_EN,)))
    assert reason_problems(doctored("`token_unavailable`（64）", "`token_unavailable`（1）"))


def test_a_wrong_number_is_caught() -> None:
    assert number_problems(all_texts()) == []
    assert number_problems(
        doctored("| lite | 200,000 | 20,000 | 3,000 |", "| lite | 200,000 | 20,000 | 4,000 |", (DESIGN_JA,))
    )
    assert number_problems(
        doctored(
            "train 70 %・validation 15 %・test 15 %", "train 80 %・validation 10 %・test 10 %", (DESIGN_JA,)
        )
    )
    assert number_problems(doctored("Recall@10・NDCG@10", "Recall@5・NDCG@5", (DESIGN_JA,)))
    assert number_problems(doctored("lite is 200,000 rows", "lite is 300,000 rows", (GUIDE_EN,)))
    assert number_problems(
        doctored("`--trials` (1 to 200, default 20)", "`--trials` (1 to 100, default 20)", (GUIDE_EN,))
    )
    assert number_problems(doctored("3〜5件", "3〜6件", (DESIGN_JA,)))


def test_a_causal_or_improvement_claim_is_caught() -> None:
    assert claim_problems(all_texts()) == []
    for sentence in (
        "\nこの案はKPIを確実に改善します。\n",
        "\nThe recommender will certainly raise the number of products viewed.\n",
        "\nThe reminder causes customers to buy again.\n",
        "\nThis result proves that the option works.\n",
        "\nこの案が原因でKPIが上がります。\n",
        "\n評価は合格です。\n",
        # a negation word elsewhere in the sentence must not hide the claim (review of A13)
        "\nThe model will increase repeat purchases, which is not in doubt.\n",
        "\nThis proves the lever works for no one else.\n",
        "\nThe reminder raises the repeat rate and does not need a test.\n",
        "\nリマインダーは再購入率を上げます。ただし他は変わりません。\n",
        "\nThe offer ensures more sales, never fewer.\n",
        "\nThe list improves the number of views without any risk.\n",
    ):
        for name in (GUIDE_JA, GUIDE_EN):
            assert claim_problems(doctored("\n## 9.", sentence + "\n## 9.", (name,))), (name, sentence)
    # an exact refusal phrase is still allowed, and so is a hedged hypothesis
    assert claim_hits("The guide does not show that the KPI improves.") == []
    assert claim_hits("A reminder to low scorers may change what they do.") == []
    # but a phrase of refusal does not shield a second claim in the same sentence
    assert claim_hits("The guide does not show that the KPI improves, and the offer ensures more sales.")


def test_a_stale_or_changed_english_edition_is_caught(tmp_path: Path) -> None:
    for rel in (*EDITION_OF, *EDITION_OF.values()):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(read(rel), encoding="utf-8")
    # the links of the copies resolve only if their neighbours exist: copy what the editions link to
    for rel in (
        "docs/design/18-quick-modeling.md",
        "docs/design/10-security.md",
        "docs/user/guides/quick-modeling.md",
        "docs/dev/adr/0088-goal-driven-discovery.md",
        "docs/dev/adr/0080-agent-neutral-operation.md",
        "docs/dev/plan/m22.md",
        "docs/en/design/18-quick-modeling.md",
        "docs/en/design/10-security.md",
        "docs/en/user/guides/quick-modeling.md",
        "docs/en/design/21-discovery.md",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(read(rel), encoding="utf-8")
    assert i18n_problems(tmp_path) == []
    # the original changes after the translation: stale
    original = tmp_path / GUIDE_JA
    original.write_text(original.read_text(encoding="utf-8") + "\n追記\n", encoding="utf-8")
    assert I18N.check(GUIDE_EN, tmp_path).state == "stale"
    assert i18n_problems(tmp_path)
    original.write_text(read(GUIDE_JA), encoding="utf-8")
    # the edition changes a command of the original: a problem (code must match byte for byte)
    edition = tmp_path / GUIDE_EN
    edition.write_text(
        edition.read_text(encoding="utf-8").replace("--trials 6 --minutes 3", "--trials 60 --minutes 3"),
        encoding="utf-8",
    )
    assert I18N.check(GUIDE_EN, tmp_path).state == "problem"
    # and a missing closing marker is caught
    assert marker_problems(doctored(END_MARKER, ""))


def test_a_command_that_no_longer_runs_is_caught(tree: Any) -> None:
    assert command_problems(tree, all_texts()) == []
    for old, new in (
        ("uv run factory discover profile --id <ID>", "uv run factory discover profil --id <ID>"),
        (
            "uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/customers.csv --target repeat_30d --exclude customer_id",
            "uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/customers.csv --targets repeat_30d --exclude customer_id",
        ),
        ("uv run factory discover report --id <ID>\n```", "uv run factory discover reports --id <ID>\n```"),
    ):
        assert command_problems(tree, doctored(old, new)), old
    # and a step the runner cannot read at all is not skipped silently
    with pytest.raises(AssertionError):
        steps_of("echo 'a line that is no command of the guide'")
    assert [
        s.kind
        for s in steps_of(
            'mkdir -p /x\nuv run factory discover init --kpi-name "a b" \\\n  --direction increase'
        )
    ] == ["mkdir", "factory"]
