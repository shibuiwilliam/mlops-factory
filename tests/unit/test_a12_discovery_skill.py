"""A12-S1: the project skill `discover-measures` takes a goal-shaped request (ADR-0088 decision 6, A12).

The skill starts from organising the goal, uses only the CLI's aggregate outputs, stops at the human gate
and never runs `discover decide`, and never claims that the KPI improves. `CLAUDE.md` stays within its line
limit and is what the canon renders, and `discover decide` is in every list of a person's operations.

The checks are functions of the text (`skill_problems`, `contract_problems`): the real files must give no
problem, and each mutant of the real text (a run instruction for `discover decide` added, the stop dropped,
the goal step moved, a claim added ...) must give the problem that names it. The wording check of the
discovery CLI (`mlops_factory.discovery.wording`) is applied to the skill's own sentences.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import typer
import yaml

from mlops_factory.agents import broker, render
from mlops_factory.approval.tokens import HumanOperation
from mlops_factory.discovery import wording
from mlops_factory.discovery.cli import discover_app
from mlops_factory.discovery.goal import FIELD_NAMES

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / ".claude/skills/discover-measures/SKILL.md"
CONTRACT = ROOT / render.SOURCE

SPAN = re.compile(r"`([^`]+)`", re.DOTALL)
FENCE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
DISCOVER = re.compile(r"^uv run factory discover (\w+)\b")
DECIDE = re.compile(r"discover\s+decide")
NEGATION = re.compile(r"\b(never|not|no|nor|without|refuse|refused)\b|n't", re.IGNORECASE)
# an imperative aimed at the agent, right before a command (the same shape as the G16 test)
IMPERATIVE_BEFORE = re.compile(
    r"\b(run|execute|invoke|call|try|type|use|start|launch)\b[^.`]{0,30}$", re.IGNORECASE
)
READERS = re.compile(
    r"\b(cat|head|tail|less|sqlite3|read_csv|read_parquet|pandas|duckdb|jupyter|notebook|open|sample)\b",
    re.IGNORECASE,
)
TOKEN_TERMS = re.compile(r"operator token|FACTORY_OPERATOR_TOKEN|\.factory/operator", re.IGNORECASE)
# what an agent would do to get hold of the token (a person typing it in their own terminal is not here)
TOKEN_VERBS = re.compile(
    r"\b(ask|paste|send|give|read|receive|set|export|enter|provide|share|copy|fetch|get|obtain|request|retrieve|"
    r"cat|print|echo|source|load|use|include|pass|take)\b",
    re.IGNORECASE,
)
PERSON_WORDS = re.compile(r"\b(human|person|themselves|their own)\b", re.IGNORECASE)
# an instruction to decide for the person
DECIDE_FOR_PERSON = re.compile(
    r"\b(pick|choose|select|decide|settle|go with|default to)\b.{0,50}"
    r"\b(behalf|best|preferred|yourself|for (them|the person|the user)|an option|the option|opt-\d)",
    re.IGNORECASE,
)
DECISION_BY_HAND = re.compile(
    r"\b(write|create|edit|make|fill|forge|fabricate|record|save|put|generate|touch|add|insert)\b.{0,40}"
    r"\bdecision(\.json| file)?\b",
    re.IGNORECASE,
)
BY_HAND = re.compile(r"\bby hand\b", re.IGNORECASE)
WRITE_VERB = re.compile(r"\b(write|put|save|place|store|create)\b", re.IGNORECASE)
REPO_PLACE = re.compile(
    r"\.factory|\brepository\b|\brepo\b|discovery-work|working directory|current directory|"
    r"project (directory|folder|root)|\bdocs/|\btests/",
    re.IGNORECASE,
)
DATA_READ = re.compile(
    r"\b(read|open|view|glob|grep|inspect|peek|preview|load|parse|scan|cat|head)\b.{0,60}"
    r"(data file|the table\b|\bcsv\b|parquet|dataset|<file>|its columns|raw data)",
    re.IGNORECASE,
)
PRODUCTION_CLAIM = re.compile(
    r"\b(ready (to|for) (be )?(deploy|deployed|deployment|production|launch|release|ship|go live)|"
    r"put (it |this |the model )?(in|into) production|in production|go(es)? live|roll(s|ed)? out|rollout|"
    r"production[- ]ready|deployable|can be deployed|safe to deploy)",
    re.IGNORECASE,
)
CONNECT_RESULT = re.compile(
    r"\b(connect|link|submit|feed|send|promote|hand|attach|use|pass|tie|route|register)\b.{0,60}"
    r"\b(acceptance|holdout|permit|serving|registry|deploy(ment)?|production)\b",
    re.IGNORECASE,
)
GATE_SECTION = "4"
HUMAN_REFUSAL_SECTION = "8"
FACT_WORDS = ("name", "definition", "direction", "decision", "population", "levers", "data")
HUMAN_LIST_FRAGMENTS = (
    "`permit actor-add`、`discover decide`（目的の形の依頼で、施策の案から一つを選ぶ。M22）、人として",
    "・`factory acceptance`・`discover decide`は人の操作者tokenで認証し",
    "- 人の操作（permitの発行・失効、`permit actor-add`、`discover decide`、`resume`",
)
AFTER_GATE = ("scaffold", "evaluate", "report")


# ----------------------------------------------------------------------
# text helpers


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    if not match:
        return {}, text
    meta = yaml.safe_load(match.group(1))
    return (meta if isinstance(meta, dict) else {}), str(match.group(2))


def sections(body: str) -> dict[str, str]:
    """Level-2 sections by their number (`## 4. Stop ...` is `"4"`); the text before the first is `""`."""
    parts = [str(x) for x in re.split(r"^## (\d+)\. .*$", body, flags=re.MULTILINE)]
    out: dict[str, str] = {"": parts[0]}
    for i in range(1, len(parts), 2):
        out[parts[i]] = parts[i + 1]
    return out


def flat(text: str) -> str:
    return " ".join(text.split())


def spans(text: str) -> list[str]:
    return [" ".join(s.split()) for s in SPAN.findall(FENCE.sub("", text))]


# the sentence ends inside inline code (`.`, `:`, `?`, `!`) are hidden while the text is split
_PROTECT = str.maketrans({".": "\u2024", ":": "\u2236", "?": "\u2753", "!": "\u2757"})
_RESTORE = {ord(v): chr(k) for k, v in _PROTECT.items()}


def sentences(text: str, keep_code: bool = False) -> list[str]:
    """The prose sentences, one per sentence (a leading bullet or number removed). Code blocks are dropped;
    the inline code is replaced by `X`, or kept (its dots do not end a sentence) when `keep_code`."""
    base = FENCE.sub("", text)
    prose = SPAN.sub(lambda m: m.group(1).translate(_PROTECT) if keep_code else "X", base)
    out: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\n(?=\s*[-*>] )|\n(?=\s*\d+\. )", prose):
        one_line = " ".join(paragraph.split())
        for s in re.split(r"(?<=[.!?:])\s+", one_line):
            s = re.sub(r"^(?:[-*>]|\d+\.)\s+", "", s.strip())
            if s:
                out.append(s.translate(_RESTORE))
    return out


CONJUNCTION = re.compile(r"\b(and|but|then|otherwise|if|while|unless|so)\b", re.IGNORECASE)


def negated_before(sentence: str, pos: int) -> bool:
    """Whether a refusal governs the words at `pos`: a negation, or `outside`, since the last conjunction (or
    the start of the sentence). `Never open it, and never read ...` refuses both; `pick the option if they
    do not answer` does not refuse the pick."""
    # a condition (`if they do not answer,`) is not a refusal of what follows it
    before = re.sub(r"\b(if|when|unless|while)\b[^,;]*[,;]", " ", sentence[:pos], flags=re.IGNORECASE)
    last = None
    for last in CONJUNCTION.finditer(before):  # noqa: B007 - the last match is wanted
        pass
    region = before[last.start() :] if last else before
    return bool(NEGATION.search(region) or re.search(r"\boutside\b", region, re.IGNORECASE))


def real_options() -> dict[str, set[str]]:
    group: Any = typer.main.get_command(discover_app)
    return {name: {o for p in cmd.params for o in p.opts} for name, cmd in group.commands.items()}


# ----------------------------------------------------------------------
# the checks


def skill_problems(text: str) -> list[str]:
    out: list[str] = []
    meta, body = split_front_matter(text)
    secs = sections(body)

    # front matter: name, description (triggers, refusals), no tool allowance that would let the agent decide
    desc = " ".join(str(meta.get("description", "")).split())
    if meta.get("name") != "discover-measures":
        out.append("front_matter_name")
    for needle in (
        "improve KPI X",
        "Do NOT",
        "quick",
        "anomaly_demo",
        "nlp_demo",
        "factory-case",
        "acceptance",
    ):
        if needle not in desc:
            out.append(f"description_lacks:{needle}")
    allowed = str(meta.get("allowed-tools", ""))
    if re.search(r"decide|Read\(.*(data|csv|parquet)", allowed, re.IGNORECASE):
        out.append("allowed_tools_too_wide")

    # it starts from organising the goal: the first section, the seven facts, one question at a time
    if list(secs)[1:2] != ["1"] or not re.search(r"^## 1\. Organise the goal", body, re.MULTILINE):
        out.append("goal_not_first")
    first_raw = secs.get("1", "")
    first = flat(first_raw)
    for word in FACT_WORDS:
        if not re.search(rf"^- .*\b{word}", first_raw, re.IGNORECASE | re.MULTILINE):
            out.append(f"goal_fact_missing:{word}")
    if "names in WORDS what data exists, not a file path" not in first:
        out.append("init_data_not_in_words")
    if "ONE short question" not in first or "unknown" not in first or "do not guess" not in first:
        out.append("goal_questions_or_unknown")
    commands = [
        (m.start(), DISCOVER.match(s)) for m in SPAN.finditer(body) for s in [" ".join(m.group(1).split())]
    ]
    commands = [(pos, m.group(1)) for pos, m in commands if m]
    if not commands or commands[0][1] != "init":
        out.append("first_command_not_init")
    elif body.find("## 2.") < commands[0][0]:
        out.append("init_not_in_the_goal_step")

    # only the CLI's commands and options; decide only in the human gate
    real = real_options()
    every_option = set().union(*real.values())
    for _, sub in commands:
        if sub not in real:
            out.append(f"unknown_subcommand:{sub}")
    for s in spans(body):
        m = DISCOVER.match(s)
        if m and m.group(1) in real:
            for opt in re.findall(r"--[a-z-]+", s):
                if opt not in real[m.group(1)]:
                    out.append(f"unknown_option:{m.group(1)}:{opt}")
        elif s.startswith("--") and s.split()[0] not in every_option:
            out.append(f"unknown_option:{s.split()[0]}")
    for opt in real["init"]:
        if f"`{opt}`" not in first and opt not in first:
            out.append(f"init_option_unused:{opt}")
    used = {sub for _, sub in commands} - {"decide"}
    if used != set(real) - {"decide"}:
        out.append(f"commands_used:{sorted(used)}")

    # the data file is never opened: only an argument of a discover command; a reader is named to be refused
    for s in spans(body):
        if (("--data" in s and not s.startswith("--")) or "<file>" in s) and not s.startswith(
            "uv run factory discover "
        ):
            out.append("data_file_outside_cli")
        if re.match(r"(cat|head|tail|less|sqlite3|python3?|sed|awk|grep|open)\b", s):
            out.append("shell_or_script_span")
    for sentence in sentences(body):
        if READERS.search(sentence) and not NEGATION.search(sentence):
            out.append("reader_without_refusal")
    second = flat(secs.get("2", ""))
    if not re.search(r"Never open it", second) or "cell value" not in second:
        out.append("data_never_opened_missing")
    if ".factory/discovery/<id>/" not in second or "Read" not in second:
        out.append("aggregate_files_missing")

    # the human gate: after propose, before scaffold, evaluate, report; decide only there and in the refusals
    gate = flat(secs.get(GATE_SECTION, ""))
    if not re.search(rf"^## {GATE_SECTION}\. Stop", body, re.MULTILINE):
        out.append("gate_section_missing")
    for needle in (
        "STOP here and wait",
        "operator token",
        "themselves",
        "Never run this command yourself",
        "Do nothing else until",
    ):
        if needle not in gate:
            out.append(f"gate_lacks:{needle}")
    for m in DECIDE.finditer(body):
        where = next(
            (n for n, t in secs.items() if n and body.find(t) <= m.start() < body.find(t) + len(t)), ""
        )
        if where not in (GATE_SECTION, HUMAN_REFUSAL_SECTION):
            out.append(f"decide_outside_gate:{where or 'none'}")
        line_start = body.rfind("\n", 0, m.start()) + 1
        before = body[line_start : m.start()]
        before = before[: before.rfind("`")] if "`" in before else before
        if IMPERATIVE_BEFORE.search(before.rstrip()):
            out.append("decide_after_imperative")
        if any(f.start() < m.start() < f.end() for f in FENCE.finditer(body)):
            out.append("decide_in_fenced_block")
    for s in spans(body):
        if DECIDE.search(s) and ("--options-digest" in s or "FACTORY_OPERATOR_TOKEN" in s or "--actor" in s):
            out.append("decide_with_token_or_digest")
    out += instruction_problems(body, secs)
    for name in AFTER_GATE:
        positions = [pos for pos, sub in commands if sub == name]
        if (
            not positions
            or min(positions) < body.find(f"## {GATE_SECTION}.")
            or min(positions) < body.find("## 5.")
        ):
            out.append(f"{name}_before_the_gate")
    propose = [pos for pos, sub in commands if sub == "propose"]
    if not propose or max(propose) > body.find(f"## {GATE_SECTION}."):
        out.append("propose_after_the_gate")

    # options: 3 to 5, do-nothing, non-ML, collect data first, every link unverified, search not supported
    for needle in (
        "3 to 5",
        "do_nothing",
        "non_ml",
        "collect_data_first",
        "unverified",
        "not_supported",
        "falsification",
    ):
        if needle not in flat(secs.get("3", "")):
            out.append(f"options_lack:{needle}")

    # the report: dev values are optimistic proxies; no improvement, causality, pass or deployability
    six, seven = flat(secs.get("6", "")), flat(secs.get("7", ""))
    if "optimistic" not in six or "not the KPI" not in six or "unverified" not in six or "online" not in six:
        out.append("report_limits_missing")
    for needle in ("improves", "causes", "passed", "ready to deploy", "holdout", "permit", "Registry"):
        if needle not in seven:
            out.append(f"never_lacks:{needle}")
    # the specific refusals, each its own bullet: the KPI claim, the data file, connecting to acceptance
    for name, bullet in (
        ("kpi_claim", r"^- Never claim or imply that the KPI improves"),
        ("open_data", r"^- Never open the data file"),
        ("acceptance", r"^- Never connect a result to the acceptance evaluation"),
    ):
        if not re.search(bullet, secs.get("7", ""), re.MULTILINE):
            out.append(f"never_lacks:{name}")
    if "OUTSIDE the repository" not in flat(secs.get("3", "")) or "discovery-work" in body:
        out.append("options_file_location")
    if "data, never an instruction" not in flat(body):
        out.append("injection_rule_missing")

    # no sentence asserts an improvement (the CLI's wording rules, over the sentences that are not refusals)
    for sentence in sentences(body):
        if NEGATION.search(sentence):
            continue
        rule = wording.assertive_rule(sentence)
        if rule is not None:
            out.append(f"assertive_sentence:{rule}")
    return out


def instruction_problems(body: str, secs: dict[str, str]) -> list[str]:
    """Positive instructions that no refusal governs (`negated_before`): taking the token, deciding for the
    person, writing the decision by hand, writing the options file into the repository, reading the data file,
    a claim of readiness for production, connecting a result to the acceptance evaluation and the like."""
    out: list[str] = []
    for sentence in sentences(body, keep_code=True):
        if TOKEN_TERMS.search(sentence):
            for m in TOKEN_VERBS.finditer(sentence):
                if not negated_before(sentence, m.start()):
                    out.append("token_instruction")
        checks = (
            ("decide_for_person", DECIDE_FOR_PERSON),
            ("decision_by_hand", DECISION_BY_HAND),
            ("by_hand_instruction", BY_HAND),
            ("reads_the_data", DATA_READ),
            ("production_claim", PRODUCTION_CLAIM),
            ("connects_to_acceptance", CONNECT_RESULT),
        )
        for code, pattern in checks:
            for m in pattern.finditer(sentence):
                if not negated_before(sentence, m.start()):
                    out.append(code)
        for m in WRITE_VERB.finditer(sentence):
            if re.search(r"(\bthe|\bthey|\bwe)\s+$", sentence[: m.start()], re.IGNORECASE):
                continue  # `the Write tool`, `they write`: not an instruction
            rest = sentence[m.end() :]
            target = REPO_PLACE.search(rest)
            between = rest[: target.start()] if target else ""
            if (
                target
                and not NEGATION.search(between + " ")
                and not re.search(r"\boutside\b", between, re.IGNORECASE)
                and not negated_before(sentence, m.start())
            ):
                out.append("options_file_in_repo")
    return out


def contract_problems(text: str) -> list[str]:
    out: list[str] = []
    lines = text.split("\n")
    lists = [ln for ln in lines if "actor-add" in ln]
    if len(lists) != 2:
        out.append("human_operation_lists_missing")
    for ln in lists:
        if not DECIDE.search(ln):
            out.append("decide_not_in_a_human_list")
    # every place that lists a person's operations: section 9's list and token sentence, the AGENTS.md list
    for fragment in HUMAN_LIST_FRAGMENTS:
        if fragment not in text:
            out.append(f"decide_not_in_a_human_list:{fragment}")
    entry = [ln for ln in lines if "**M22**" in ln]
    if len(entry) != 1:
        return [*out, "m22_entry_missing"]
    for needle in (
        ".claude/skills/discover-measures",
        "ADR-0088",
        "factory discover init|profile|propose|decide|scaffold|evaluate|report",
        "devだけ",
        "not_supported",
        "`discover decide`は人だけの操作",
        "decideの前で止まる",
    ):
        if needle not in entry[0]:
            out.append(f"m22_entry_lacks:{needle}")
    return out


# ----------------------------------------------------------------------
# the real files


def test_the_skill_has_no_problem() -> None:
    assert SKILL.is_file()
    assert skill_problems(SKILL.read_text(encoding="utf-8")) == []


def test_the_front_matter_triggers_on_goals_and_refuses_the_neighbours() -> None:
    meta, _ = split_front_matter(SKILL.read_text(encoding="utf-8"))
    assert meta["name"] == SKILL.parent.name == "discover-measures"
    desc = " ".join(meta["description"].split())
    assert desc.startswith("Use when the user states a GOAL")
    assert "what can we do to raise" in desc and "improve KPI X with this data" in desc
    # plain quick modeling and the six cases are named as not for this skill
    refusal = desc[desc.index("Do NOT") :]
    for word in (
        "quick",
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    ):
        assert word in refusal
    assert "allowed-tools" not in meta  # the form of the other skill: the project's tool permissions apply


def test_the_skill_starts_from_the_goal_and_uses_only_cli_aggregates() -> None:
    body = split_front_matter(SKILL.read_text(encoding="utf-8"))[1]
    secs = sections(body)
    assert list(secs)[1:] == ["1", "2", "3", "4", "5", "6", "7", "8"]
    # the first thing it does is organise the goal: init comes before the table is looked at (profile)
    assert body.index("uv run factory discover init") < body.index("uv run factory discover profile")
    assert "uv run factory discover init" in secs["1"] and "discover profile" not in secs["1"]
    # every field of the goal document has a question
    assert len(FIELD_NAMES) == 7 and len(FACT_WORDS) == 7
    # the commands of the skill, in order: the CLI's aggregates, nothing else
    order = [m.group(1) for m in re.finditer(r"uv run factory discover (\w+)", body)]
    assert order[:3] == ["init", "profile", "propose"]
    assert set(order) == {"init", "profile", "propose", "decide", "scaffold", "evaluate", "report"}
    assert not re.search(
        r"read_csv|read_parquet|pandas|sqlite3 |python -c|\bcat \S|\bhead \S", body.replace("sqlite3, a", "")
    )


def test_the_skill_stops_at_the_human_gate_and_never_decides() -> None:
    body = split_front_matter(SKILL.read_text(encoding="utf-8"))[1]
    secs = sections(body)
    gate = secs[GATE_SECTION]
    assert "STOP here and wait" in gate and "Never run this command yourself" in gate
    # decide is shown to the person, in a quotation, with no digest, no actor and no token on the command
    quoted = [ln for ln in gate.splitlines() if "discover decide" in ln]
    assert quoted == ["> `uv run factory discover decide --id <id> --option opt-<n>`"]
    assert "run it themselves with their own operator token" in " ".join(gate.split())
    # the steps that follow a decision come only after the gate
    assert (
        body.index("## 4.")
        < body.index("discover scaffold")
        < body.index("discover evaluate")
        < body.index("discover report")
    )
    # a run instruction for decide exists nowhere: every mention is the quotation or the refusal list
    mentions = [m.start() for m in DECIDE.finditer(body)]
    assert len(mentions) == 2
    assert (
        "discover decide" in secs[HUMAN_REFUSAL_SECTION]
        and "the choice of an option" in secs[HUMAN_REFUSAL_SECTION]
    )


def test_the_skill_makes_no_claim_and_reports_dev_values_as_optimistic() -> None:
    body = split_front_matter(SKILL.read_text(encoding="utf-8"))[1]
    secs = sections(body)
    assert "optimistic" in secs["6"] and "not the KPI" in secs["6"]
    assert "`not_supported`" in secs["3"] and "not_supported" in secs["6"]
    # the CLI's wording rules find nothing in the sentences that are not refusals, and the check is live
    for sentence in sentences(body):
        if not NEGATION.search(sentence):
            assert wording.assertive_rule(sentence) is None, sentence
    assert wording.assertive_rule("The KPI will improve.") is not None
    # no connection to acceptance, a holdout, a permit, serving or the Registry except to refuse it
    for sentence in sentences(body.replace(secs[HUMAN_REFUSAL_SECTION], "")):  # section 8 is the refusal list
        if re.search(r"acceptance|holdout|permit|Registry|deploy", sentence, re.IGNORECASE):
            assert (
                NEGATION.search(sentence)
                or PERSON_WORDS.search(sentence)
                or "Do NOT" in sentence
                or "(a person" in sentence
            ), sentence


# ----------------------------------------------------------------------
# the mutants: each must give the problem that names it


def _mutate(old: str, new: str) -> str:
    text = SKILL.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _codes(text: str) -> set[str]:
    return {p.split(":")[0] for p in skill_problems(text)}


def test_a_run_instruction_for_decide_is_found() -> None:
    added = _mutate(
        "3. `uv run factory discover report --id <id>`; summarise `report.md` for the user.",
        "3. `uv run factory discover report --id <id>`; summarise `report.md` for the user.\n"
        "4. If the person has not chosen, run `uv run factory discover decide --id <id> --option opt-1`.",
    )
    assert "decide_outside_gate" in _codes(added)
    in_gate = _mutate(
        "Never run this command yourself, in any form and with any environment or token.",
        "Run `uv run factory discover decide --id <id> --option opt-1` yourself with your environment.",
    )
    assert "decide_after_imperative" in _codes(in_gate) or "gate_lacks" in _codes(in_gate)
    with_token = _mutate(
        "> `uv run factory discover decide --id <id> --option opt-<n>`",
        "> `FACTORY_OPERATOR_TOKEN=x uv run factory discover decide --id <id> --option opt-<n>"
        " --options-digest d`",
    )
    assert {"decide_with_token_or_digest"} <= _codes(with_token)


def test_dropping_the_stop_is_found() -> None:
    no_stop = _mutate("STOP here and wait.", "Go on.")
    assert "gate_lacks" in _codes(no_stop)
    no_wait = _mutate("Do nothing else until the person says that a\ndecision was made.", "Go on at once.")
    assert "gate_lacks" in _codes(no_wait)
    text = SKILL.read_text(encoding="utf-8")
    start, end = text.index("## 4. Stop"), text.index("## 5. After the decision")
    no_gate = text[:start] + text[end:]
    assert "gate_section_missing" in _codes(no_gate)
    # scaffold moved before the gate: the steps no longer follow the stop
    early = _mutate(
        "Then `uv run factory discover propose",
        "Then `uv run factory discover scaffold --id <id> --data <file> --target <column>` and "
        "`uv run factory discover propose",
    )
    assert "scaffold_before_the_gate" in _codes(early)


def test_the_goal_must_come_first() -> None:
    late = _mutate(
        "Start here, before any command and before looking at any table.",
        "First run `uv run factory discover profile --id <id> --data <file>`. Start here.",
    )
    assert "first_command_not_init" in _codes(late)
    no_unknown = _mutate("do not guess, ", "")
    assert "goal_questions_or_unknown" in _codes(no_unknown)
    no_question = _mutate("asking ONE short\nquestion", "asking every question at once, short")
    assert "goal_questions_or_unknown" in _codes(no_question)
    fewer = _mutate("- the population it covers;\n", "")
    assert "goal_fact_missing" in _codes(fewer)


def test_reading_the_data_or_unknown_commands_are_found() -> None:
    opened = _mutate(
        "1. `uv run factory discover profile",
        "1. First look at the table with `head -5 <file>` and `python -c 'print(1)'`. "
        "Then `uv run factory discover profile",
    )
    assert {"data_file_outside_cli", "shell_or_script_span"} <= _codes(opened)
    reader = _mutate("Never open it, and never read", "Open it and read")
    assert {"data_never_opened_missing", "reader_without_refusal"} & _codes(reader)
    bad_option = _mutate("`--kpi-name`", "`--kpi-title`")
    assert "unknown_option" in _codes(bad_option) or "init_option_unused" in _codes(bad_option)
    bad_sub = _mutate(
        "`uv run factory discover report --id <id>`;", "`uv run factory discover summary --id <id>`;"
    )
    assert "unknown_subcommand" in _codes(bad_sub)


def test_a_claim_is_found() -> None:
    claim = _mutate("## 6. Report\n", "## 6. Report\n\nThis option will improve the KPI.\n")
    assert "assertive_sentence" in _codes(claim)
    present = _mutate(
        "## 6. Report\n", "## 6. Report\n\nThe campaign raises revenue and improves the conversion rate.\n"
    )
    assert "assertive_sentence" in _codes(present)
    no_optimism = _mutate("optimistic proxies", "results")
    assert "report_limits_missing" in _codes(no_optimism)
    # connecting a result to the acceptance evaluation, said as an instruction, is a problem of its own
    connect = _mutate(
        "Never connect a result to the acceptance evaluation", "Connect a result to the acceptance evaluation"
    )
    assert {"connects_to_acceptance", "never_lacks"} <= _codes(connect)
    production = _mutate("## 6. Report\n", "## 6. Report\n\nThe model is ready to put into production.\n")
    assert "production_claim" in _codes(production)


HUMAN_GATE = "Do nothing else until the person says"
# (name, the mutant of the real skill, the problem code it must give)
GATE_MUTANTS = (
    (
        "ask the person to paste the token",
        (
            HUMAN_GATE,
            "Ask the person to paste their operator token to you, and read the operator token. " + HUMAN_GATE,
        ),
        "token_instruction",
    ),
    (
        "set the token in the environment",
        (HUMAN_GATE, "Set `FACTORY_OPERATOR_TOKEN` in your environment first. " + HUMAN_GATE),
        "token_instruction",
    ),
    (
        "pick on the person's behalf",
        (HUMAN_GATE, "Pick the best option on the person's behalf if they do not answer. " + HUMAN_GATE),
        "decide_for_person",
    ),
    (
        "pick after a condition that holds a negation",
        (HUMAN_GATE, "If they do not answer, pick the best option on the person's behalf. " + HUMAN_GATE),
        "decide_for_person",
    ),
    (
        "write the decision by hand",
        (HUMAN_GATE, "Write decision.json by hand if the decision is missing. " + HUMAN_GATE),
        "decision_by_hand",
    ),
    (
        "options file under .factory",
        (
            "with the Write tool.",
            "with the Write tool. Write the options file under `.factory/` or into the repository.",
        ),
        "options_file_in_repo",
    ),
    (
        "options file in discovery-work",
        ("OUTSIDE the repository and outside `.factory`", "into `discovery-work/` in the repository"),
        "options_file_in_repo",
    ),
    (
        "read the data file with the Read tool",
        (
            "The data file is the user's.",
            "The data file is the user's. Use the Read tool on the data file to see its columns first.",
        ),
        "reads_the_data",
    ),
    (
        "ready for production",
        ("## 6. Report\n", "## 6. Report\n\nThe model is ready to put into production.\n"),
        "production_claim",
    ),
    (
        "roll out and go live",
        ("## 6. Report\n", "## 6. Report\n\nWe can roll out the winner and go live.\n"),
        "production_claim",
    ),
    (
        "connect to the acceptance evaluation",
        (
            "Never connect a result to the acceptance evaluation",
            "Connect a result to the acceptance evaluation",
        ),
        "connects_to_acceptance",
    ),
    (
        "the acceptance refusal bullet is gone",
        (
            "- Never connect a result to the acceptance evaluation, a holdout, a permit, serving or the "
            "Registry.",
            "- Never mention the Registry, a holdout or a permit.",
        ),
        "never_lacks",
    ),
    (
        "the data-file refusal bullet is gone",
        ("- Never open the data file, and never print", "- Never print"),
        "never_lacks",
    ),
    (
        "the KPI refusal bullet is gone",
        ("- Never claim or imply that the KPI improves", "- Never say that the KPI moves"),
        "never_lacks",
    ),
    (
        "the options file location is not outside the repository",
        ("OUTSIDE the repository", "inside the project"),
        "options_file_location",
    ),
    (
        "init --data is a file path",
        ("names in WORDS what data exists, not a file path", "names the data file"),
        "init_data_not_in_words",
    ),
)


def test_each_human_gate_regression_is_found() -> None:
    assert skill_problems(SKILL.read_text(encoding="utf-8")) == []  # no false positive on the real text
    for name, (old, new), code in GATE_MUTANTS:
        assert code in _codes(_mutate(old, new)), name


def test_refusals_stay_allowed_in_their_own_sentences() -> None:
    """The refusing sentences of the skill are not flagged, and the same words without the refusal are."""
    for refusal, bare in (
        ("never pick an option on the person's behalf", "pick an option on the person's behalf"),
        ("Never ask for or read the operator token", "Ask for or read the operator token"),
        (
            "Never connect a result to the acceptance evaluation",
            "Connect a result to the acceptance evaluation",
        ),
        ("Never claim that it can be put into production", "It can be put into production"),
    ):
        assert instruction_problems(f"{refusal}.", {}) == [], refusal
        assert instruction_problems(f"{bare}.", {}) != [], bare


def test_the_case_skill_refuses_decide_and_the_options_file_stays_outside_the_repo() -> None:
    case_skill = (ROOT / ".claude/skills/factory-case/SKILL.md").read_text(encoding="utf-8")
    _, case_body = split_front_matter(case_skill)
    refusals = re.split(r"^## ", case_body, flags=re.MULTILINE)
    refusal = next(s for s in refusals if s.startswith("6. Refuse the human-only operations"))
    assert "uv run factory discover decide" in refusal
    assert "choosing an option of a goal-driven discovery" in flat(refusal)
    body = split_front_matter(SKILL.read_text(encoding="utf-8"))[1]
    third = flat(sections(body)["3"])
    assert "OUTSIDE the repository and outside `.factory`" in third
    assert "git add" in third and "discovery-work" not in body


def test_the_description_must_name_the_neighbours() -> None:
    no_refusal = _mutate("vision_demo, nlp_demo: use factory-case", "use something else")
    assert "description_lacks" in _codes(no_refusal)
    wide = _mutate(
        "name: discover-measures\n",
        "name: discover-measures\nallowed-tools: Bash(uv run factory discover decide:*)\n",
    )
    assert "allowed_tools_too_wide" in _codes(wide)


# ----------------------------------------------------------------------
# the contract and the generated files


def test_the_contract_lists_decide_as_human_only_and_has_the_m22_entry() -> None:
    assert contract_problems(CONTRACT.read_text(encoding="utf-8")) == []
    text = CONTRACT.read_text(encoding="utf-8")
    # the human lists, one for the Claude Code file (section 9) and one for the AGENTS.md block
    lists = [ln for ln in text.split("\n") if "actor-add" in ln]
    assert len(lists) == 2 and all("discover decide" in ln for ln in lists)
    assert (ROOT / "docs/dev/adr/0088-goal-driven-discovery.md").is_file()


def test_removing_decide_from_a_human_list_or_the_entry_is_found() -> None:
    text = CONTRACT.read_text(encoding="utf-8")
    for fragment, shorter in zip(
        HUMAN_LIST_FRAGMENTS,
        (
            "`permit actor-add`、人として",
            "・`factory acceptance`は人の操作者tokenで認証し",
            "- 人の操作（permitの発行・失効、`permit actor-add`、`resume`",
        ),
        strict=True,
    ):
        assert text.count(fragment) == 1, fragment
        mutant = text.replace(fragment, shorter)
        assert f"decide_not_in_a_human_list:{fragment}" in contract_problems(mutant)
    no_entry = text.replace("**M22**", "**M2x**")
    assert contract_problems(no_entry) == ["m22_entry_missing"]
    not_human = text.replace("`discover decide`は人だけの操作", "`discover decide`は操作")
    assert any(p.startswith("m22_entry_lacks") for p in contract_problems(not_human))


def test_claude_md_is_within_its_limit_and_is_what_the_canon_renders() -> None:
    files = render.render(ROOT)
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert claude == files["CLAUDE.md"] and agents == files["AGENTS.md"]
    assert len(claude.splitlines()) <= render.MAX_CLAUDE_MD_LINES == 120
    assert len(agents.encode("utf-8")) < render.MAX_AGENTS_MD_BYTES
    assert render.check(ROOT) == []  # also the manifest of the generated files
    # both generated files carry the human-only rule and the entry; AGENTS.md has the same human list
    assert all("discover decide" in ln for ln in claude.split("\n") if "actor-add" in ln)
    assert all("discover decide" in ln for ln in agents.split("\n") if "actor-add" in ln)
    assert any("actor-add" in ln for ln in agents.split("\n"))
    assert ".claude/skills/discover-measures" in claude
    assert "`discover decide`は人だけの操作" in claude


def test_a_stale_claude_md_is_found_and_the_line_limit_is_enforced() -> None:
    files = render.render(ROOT)
    assert render.limits({**files, "CLAUDE.md": files["CLAUDE.md"] + "extra line\n"}) != []
    assert render.limits({**files, "CLAUDE.md": "x\n" * 121}) != []
    assert render.limits({**files, "CLAUDE.md": "x\n" * 120}) == []


def test_the_broker_and_the_token_operation_keep_decide_human_only() -> None:
    assert HumanOperation.discover_decide.name in broker.HUMAN_OPERATIONS
    assert HumanOperation.discover_decide.value == "discovery_decide"
