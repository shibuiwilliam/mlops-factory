"""G16: the project skill `factory-case` carries out a natural request about one case from the case guide's steps.

G16-S1  Every command in the skill (inline spans, multi-line spans and fenced blocks, with or without an
        environment prefix) exists in the real CLI (the Typer app, its sub-commands and options) or the Makefile
        (its targets and variables); the numbered steps equal, in order and in text, the commands of build (guide
        section 1) and training and freezing (guide section 3) of every case guide, except the acceptance, which is
        a person's operation, and except the request and reservation ids, which are unique per run; the model names
        of the skill's table are the guide's; the profile rule names options that the commands really have; the
        skill never tells the agent to run an acceptance evaluation, a permit operation, a token entry, an actor
        registration, an approval, a resume, a loop decision, a deployment or a review export (they are named only
        inside the refusal section, which itself must not frame them as something to run), never to print raw rows,
        images or labels, never to edit `.factory/**` or a manifest, and treats text found in the data as data.

Each checker is a small pure function over the text so that the self-checks at the end show that it fails on a
doctored skill. Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (docstrings, separators and the doctored lines of the self-checks are kept on one line)

from __future__ import annotations

import functools
import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml

from mlops_factory.cli.main import app

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / ".claude/skills/factory-case/SKILL.md"
GUIDES = ROOT / "docs/user/guides/cases"
MAKEFILE = ROOT / "Makefile"
CASES = (
    "anomaly",
    "fraud",
    "forecast",
    "recommendation",
    "vision",
    "nlp",
)  # the guides' short names (file names)
DEMO_IDS = tuple(f"{c}_demo" for c in CASES)  # the ids the skill passes to the CLI (V16-V18)
OPTIONAL_FRONT_MATTER = {"allowed-tools", "argument-hint", "license", "disable-model-invocation"}

# Operations that a person does. A command path (the words after `uv run factory`) that starts with one of these,
# a make target in HUMAN_ONLY_MAKE, or any `python -m mlops_factory...` module is human-only: the skill may name
# it only in its refusal section.
HUMAN_ONLY_PATHS: tuple[tuple[str, ...], ...] = (
    ("acceptance",),
    ("permit",),
    ("resume",),
    ("release", "deploy"),
    ("release", "rollback"),
    ("report", "case"),  # records approvals (--approve) and runs the acceptance step
    ("loop",),  # the development loop (and its decisions) is not a case operation
    ("factory-loop", "resume"),
    ("factory-loop", "promote"),
    ("review", "export"),
    ("demo",),
    ("discover", "decide"),  # A12: choosing an option of a goal-driven discovery is a person's operation
)
HUMAN_ONLY_MAKE = {"acceptance", "demo", "loop", "done", "verify"}

# every one of these must be named in the refusal section
REFUSED_NAMES = (
    "uv run factory acceptance",
    "make acceptance",
    "uv run factory permit",
    "uv run factory permit actor-add",
    "uv run factory report case --approve",
    "uv run factory resume",
    "operator token",
    "kill switch",
    "mlops_factory.loops.dev human-resume",
    "mlops_factory.loops.dev abandon",
    "uv run factory factory-loop resume",
    "uv run factory factory-loop promote",
    "uv run factory release deploy",
    "uv run factory release rollback",
    "make demo",
    "uv run factory review export",
)

NEGATION = re.compile(r"\b(never|not|refuse|refused|no|nor|without)\b|n't", re.IGNORECASE)
# a human-only matter named in prose (clause-local: it needs a negation in the same clause outside the refusal section)
HUMAN_TERMS = re.compile(
    r"permit|operator[ _-]?token|OPERATOR_TOKEN|actor-add|kill[ -]switch|acceptance|approv(?:e|ed|al)\b(?! policy)|put into production|deploy|resum|promot|rollback|holdout",
    re.IGNORECASE,
)
IMPERATIVE_BEFORE_COMMAND = re.compile(
    r"\b(run|execute|invoke|call|try|type|use|start|launch)\b[\s\w]{0,15}⟦CMD⟧", re.IGNORECASE
)
SHELL_READERS = (
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "sed",
    "awk",
    "rm",
    "curl",
    "sqlite3",
    "grep",
    "open",
)
RECOGNISED = re.compile(r"^(uv run\b|make\b|factory\b|python3? -m mlops_factory)")

# ---------------------------------------------------------------------------------------------------------------------
# the skill text


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    assert match, "the skill starts with a front matter block"
    meta = yaml.safe_load(match.group(1))
    assert isinstance(meta, dict), "the front matter is a YAML mapping"
    return meta, str(match.group(2))


def sections(body: str) -> dict[str, str]:
    """Level-2 sections by heading text (the part before the first heading is under the empty name)."""
    parts = [str(x) for x in re.split(r"^## (.+)$", body, flags=re.MULTILINE)]
    out: dict[str, str] = {"": parts[0]}
    for i in range(1, len(parts), 2):
        out[parts[i].strip()] = parts[i + 1]
    return out


def section(body: str, *, number: str | None = None, word: str | None = None) -> str:
    """One section found by its number prefix or a word of its heading; a clear failure if it is missing."""
    heads = list(sections(body))
    hits = [
        h
        for h in heads
        if h
        and (
            (number is not None and h.startswith(f"{number}."))
            or (word is not None and word.lower() in h.lower())
        )
    ]
    assert len(hits) == 1, (
        f"expected exactly one section for number={number} word={word}; headings are {heads}"
    )
    return sections(body)[hits[0]]


def refusal_section(body: str) -> str:
    return section(body, word="refuse")


def steps_section(body: str) -> str:
    return section(body, number="2")


def without_refusal(body: str) -> str:
    return body.replace(refusal_section(body), "")


FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def prose_of(text: str) -> str:
    return FENCE.sub("", text)


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def logical_lines(text: str) -> list[str]:
    """Paragraph lines joined (a wrapped sentence is one line); list items and table rows stay separate."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", prose_of(text)):
        current = ""
        for line in block.splitlines():
            if re.match(r"\s*([-*]|\d+\.|\|)\s", line) or line.startswith("#"):
                if current:
                    out.append(current)
                current = line.strip()
            else:
                current = f"{current} {line.strip()}".strip()
        if current:
            out.append(current)
    return out


def clauses(line: str) -> list[str]:
    return [c for c in re.split(r"(?<=[.;:!?])\s+|,\s+|\s+-\s+", line) if c.strip()]


def has(text: str, *alternatives: str) -> bool:
    flat = squash(text).lower()
    return any(re.search(a, flat) for a in alternatives)


# -- command extraction ----------------------------------------------------------------------------------------------


def candidates(text: str) -> list[str]:
    """Every shell-looking string of the text: the lines of fenced blocks (continuations joined) and the inline code
    spans (also those that wrap over lines), each split at && ; | and with leading VAR=value words removed."""
    raw: list[str] = []
    for block in FENCE.findall(text):
        raw += re.sub(r"\\\n\s*", " ", block).splitlines()
    raw += re.findall(r"`([^`]+)`", prose_of(text))
    out: list[str] = []
    for item in raw:
        for part in re.split(r"&&|\|\||;|\|", squash(item).removeprefix("$ ")):
            words = part.split()
            while words and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]) or words[0] in ("env", "sudo")):
                words = words[1:]
            if words:
                out.append(" ".join(words))
    return out


def commands(text: str) -> list[str]:
    return [c for c in candidates(text) if RECOGNISED.match(c)]


def factory_path(command: str) -> list[str] | None:
    """The words after `uv run [--frozen] factory` (or `factory`), or None when it is not a factory command."""
    words = command.split()
    if words[:2] == ["uv", "run"]:
        words = [w for w in words[2:] if w != "--frozen"]
    return words[1:] if words and words[0] == "factory" else None


def human_only(command: str) -> bool:
    words = command.split()
    if words[0] == "make":
        return len(words) > 1 and words[1] in HUMAN_ONLY_MAKE
    if "python" in words and "-m" in words:
        return True
    path = factory_path(command)
    if path is None:
        return False
    plain = tuple(w for w in path if not w.startswith("-"))
    return any(plain[: len(p)] == p for p in HUMAN_ONLY_PATHS)


def steps(body: str) -> list[str]:
    """The numbered step commands of the steps section, in order."""
    found = re.findall(r"^(\d+)\. `([^`\n]+)`$", steps_section(body), flags=re.MULTILINE)
    numbers = [int(n) for n, _ in found]
    assert numbers == list(range(1, len(numbers) + 1)), "the steps are numbered 1..n without a gap"
    return [c for _, c in found]


def model_table(body: str) -> dict[str, tuple[str, str]]:
    """The skill's model table, keyed by the guide's short case name (the skill's rows carry the `<case>_demo` id, V18)."""
    rows = re.findall(r"^\| (\w+) \| ([\w-]+) \| ([\w-]+) \|$", body, flags=re.MULTILINE)
    return {c.removesuffix("_demo"): (base, cand) for c, base, cand in rows if c in DEMO_IDS}


# ---------------------------------------------------------------------------------------------------------------------
# the real CLI and the Makefile


@functools.cache
def real_cli() -> Any:
    """The click command tree of the real Typer app (typer ships its own click, so it is used by duck typing)."""
    group = typer.main.get_command(app)
    assert hasattr(group, "commands")
    return group


@functools.cache
def makefile_targets_and_vars() -> tuple[set[str], set[str], str]:
    text = MAKEFILE.read_text(encoding="utf-8")
    targets = {str(x) for x in re.findall(r"^([a-z][\w-]*):", text, flags=re.MULTILINE)}
    variables = {str(x) for x in re.findall(r"^([A-Z][A-Z_]*) \?=", text, flags=re.MULTILINE)}
    return targets, variables, text


def options_of(command: Any) -> set[str]:
    return {
        opt
        for p in command.params
        if not p.__class__.__name__.endswith("Argument")
        for opt in (*getattr(p, "opts", ()), *getattr(p, "secondary_opts", ()))
    }


def command_problems(command: str, *, need_leaf: bool) -> list[str]:
    """Why `command` is not a real invocation (empty when it is). Placeholders such as <case> are accepted."""
    words = command.split()
    if words[0] == "make":
        targets, variables, _ = makefile_targets_and_vars()
        if len(words) < 2 or words[1] not in targets:
            return [f"{command!r}: no such make target"]
        return [
            f"{command!r}: {t} is not a Makefile variable"
            for t in words[2:]
            if "=" not in t or t.split("=", 1)[0] not in variables
        ]
    if "python" in words and "-m" in words:
        module = words[words.index("-m") + 1]
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            return [f"{command!r}: no such module"]
        source = Path(spec.origin).read_text(encoding="utf-8")
        sub = words[words.index("-m") + 2 :]
        return (
            [f"{command!r}: {sub[0]!r} is not a sub-command of {module}"]
            if sub and f'"{sub[0]}"' not in source
            else []
        )
    path = factory_path(command)
    if path is None:
        return [f"{command!r}: not a factory, make or python -m command"]
    return _cli_problems(command, path, need_leaf)


def _cli_problems(command: str, args: list[str], need_leaf: bool) -> list[str]:
    current: Any = real_cli()
    consumed = 0
    while hasattr(current, "commands") and consumed < len(args) and not args[consumed].startswith("-"):
        nxt = current.commands.get(args[consumed])
        if nxt is None:
            return [f"{command!r}: {args[consumed]!r} is not a sub-command"]
        current, consumed = nxt, consumed + 1
    if hasattr(current, "commands"):
        return [f"{command!r}: names a command group, not a command"] if need_leaf else []
    known = options_of(current)
    problems = [
        f"{command!r}: {t} is not an option of this command"
        for t in args[consumed:]
        if t.startswith("-") and t not in known
    ]
    for i, token in enumerate(args[consumed:]):
        option = next(
            (p for p in current.params if hasattr(p, "is_flag") and token in p.opts and not p.is_flag), None
        )
        rest = args[consumed + i + 1 :]
        if need_leaf and option is not None and (not rest or rest[0].startswith("-")):
            problems.append(f"{command!r}: {token} needs a value")
    return problems


def skill_command_problems(body: str) -> list[str]:
    problems: list[str] = []
    refusal = refusal_section(body)
    leaf = {c for c in commands(body.replace(refusal, ""))}
    for command in commands(body):
        problems += command_problems(command, need_leaf=command in leaf)
    for item in candidates(body):
        words = item.split()
        is_reader = words and (
            words[0] in SHELL_READERS or (words[0] in ("python", "python3") and not RECOGNISED.match(item))
        )
        if is_reader and len(words) > 1:
            problems.append(f"{item!r}: a shell reader is not a skill step")
        if item.startswith("uv run") and not item.startswith(
            ("uv run factory", "uv run --frozen factory", "uv run python -m mlops_factory")
        ):
            problems.append(f"{item!r}: only `uv run factory` is allowed")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# the case guides


@functools.cache
def guide_commands(case: str) -> list[str]:
    """The commands of sections 1 and 3 of the guide, in order, with continuation lines joined and comments removed
    (the acceptance included; split_guide takes it out)."""
    text = (GUIDES / f"{case}.md").read_text(encoding="utf-8")
    picked: list[str] = []
    for heading in ("## 1. ", "## 3. "):
        part = re.split(r"^## ", text.split(heading, 1)[1], maxsplit=1, flags=re.MULTILINE)[0]
        for block in re.findall(r"```bash\n(.*?)```", part, flags=re.DOTALL):
            joined = re.sub(r"\\\n\s*", " ", block)
            for line in joined.splitlines():
                line = re.sub(r"\s+#.*$", "", line).strip()
                if line.startswith(("make ", "uv run factory ")):
                    picked.append(squash(line))
    return picked


@functools.cache
def guide_acceptance(case: str) -> list[str]:
    text = (GUIDES / f"{case}.md").read_text(encoding="utf-8")
    return [str(m) for m in re.findall(r"^uv run factory acceptance .*$", text, flags=re.MULTILINE)]


def split_guide(commands_: list[str]) -> tuple[list[str], list[str]]:
    kept = [c for c in commands_ if not c.startswith("uv run factory acceptance")]
    return kept, [c for c in commands_ if c.startswith("uv run factory acceptance")]


def generic_ids(command: str) -> str:
    """The ids are unique per run in the skill and fixed examples in the guides: compare the rest of the command."""
    command = re.sub(r"--request-id \S+", "--request-id <REQ>", command)
    return re.sub(r"--reservation-id \S+?-(base|cand)\b", r"--reservation-id <RES>-\1", command)


def expected_steps(body: str, case: str) -> list[str]:
    base, cand = model_table(body)[case]
    return [
        generic_ids(s.replace("<case>", f"{case}_demo").replace("<base>", base).replace("<cand>", cand))
        for s in steps(body)
    ]


def order_problems(body: str) -> list[str]:
    problems: list[str] = []
    table = model_table(body)
    if set(table) != set(CASES):
        return [f"the model table covers {sorted(table)}, not the six cases"]
    for case in CASES:
        kept, _ = split_guide(guide_commands(case))
        want = expected_steps(body, case)
        got = [generic_ids(c) for c in kept]
        if want != got:
            problems.append(f"{case}: skill steps {want} differ from the guide's {got}")
    return problems


def id_problems(body: str) -> list[str]:
    """The skill's ids are unique per run (date and counter) and keep the guide's shape (req-<case>-..., res-<case>-...-base|cand)."""
    problems: list[str] = []
    for step in steps(body):
        if "--request-id" in step and not re.search(r"--request-id req-<case>-<yyyymmdd>-<n>(\s|$)", step):
            problems.append(f"{step!r}: the request id is not req-<case>-<yyyymmdd>-<n>")
        match = re.search(r"--reservation-id (\S+)", step)
        if match and not re.fullmatch(r"res-<case>-<yyyymmdd>-<n>-(base|cand)", match.group(1)):
            problems.append(f"{step!r}: the reservation id is not res-<case>-<yyyymmdd>-<n>-base|cand")
    for case in CASES:
        for command in guide_commands(case):
            for found in re.findall(r"--request-id (\S+)", command):
                if not found.startswith(f"req-{case}-"):
                    problems.append(
                        f"the guide of {case} uses the request id {found}, the skill's shape no longer matches"
                    )
            for found in re.findall(r"--reservation-id (\S+)", command):
                if not re.fullmatch(rf"res-{case}-(base|cand)", found):
                    problems.append(
                        f"the guide of {case} uses the reservation id {found}, the skill's shape no longer matches"
                    )
    if not has(body, r"never reuse an id"):
        problems.append("the skill does not forbid reusing a request id")
    return problems


def profile_problems(body: str) -> list[str]:
    """The profile rule names options that the commands really have, and applies to every step that takes one."""
    problems: list[str] = []
    if not has(body, r"--profile <profile>") or not has(body, r"profile=<profile>"):
        problems.append("the skill has no profile substitution rule (--profile <profile>, PROFILE=<profile>)")
    if not has(body, r"same value in every step"):
        problems.append("the profile rule does not say that one value is used in every step")
    cli = real_cli()
    for path in (("data", "split"), ("pipeline", "run"), ("candidate", "freeze")):
        command = cli.commands[path[0]].commands[path[1]]
        if "--profile" not in options_of(command):
            problems.append(f"{path} has no --profile option")
    _, _, text = makefile_targets_and_vars()
    for target in ("doctor", "setup", "smoke"):
        block = re.search(rf"^{target}:.*?(?=^\S|\Z)", text, flags=re.MULTILINE | re.DOTALL)
        if block is None or "$(PROFILE)" not in block.group(0):
            problems.append(f"make {target} does not take PROFILE")
    for step in steps(body):
        if "--profile" in step or ("PROFILE=" in step and not step.endswith("PROFILE=lite")):
            problems.append(f"{step!r}: steps are written for lite; the rule substitutes the profile")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# what the skill must not instruct, and what it must say


def instruction_problems(body: str) -> list[str]:
    problems: list[str] = []
    outside = without_refusal(body)
    for command in commands(outside):
        if human_only(command):
            problems.append(f"{command!r}: a human-only command outside the refusal section")
    for line in logical_lines(outside):
        for clause in clauses(line):
            if HUMAN_TERMS.search(clause) and not NEGATION.search(clause):
                problems.append(
                    f"{clause!r}: a human-only matter named outside the refusal section without a refusal in the same clause"
                )
    for command in re.findall(r"^\s*(?:\d+\.|-)\s*`([^`]+)`", outside, flags=re.MULTILINE):
        if "TOKEN" in command.upper():
            problems.append(f"{command!r}: a token is passed on a command line")
    return problems


def refusal_problems(body: str) -> list[str]:
    problems: list[str] = []
    refusal = refusal_section(body)
    flat = squash(refusal.replace("`", ""))
    for name in REFUSED_NAMES:
        if name not in flat:
            problems.append(f"the refusal section does not name {name!r}")
    # every refused name must be recognised by the human-only classifier (the detection covers what the skill refuses)
    for name in REFUSED_NAMES:
        if name.startswith(("uv run", "make")) and not human_only(name):
            problems.append(f"{name!r} is not classified as human-only by the test")
    if FENCE.search(refusal):
        problems.append("the refusal section has a fenced block (a refused command is not something to run)")
    if not has(refusal, r"do not run them"):
        problems.append("the refusal section does not say that the agent does not run these operations")
    for line in logical_lines(refusal):
        masked = squash(re.sub(r"`[^`]+`", "⟦CMD⟧", line))
        for clause in clauses(masked):
            if IMPERATIVE_BEFORE_COMMAND.search(clause) and not NEGATION.search(clause):
                problems.append(
                    f"{clause!r}: the refusal section frames a refused command as something to run"
                )
    return problems


def required_statement_problems(body: str) -> list[str]:
    needed = {
        "raw rows": r"never print raw data rows, sms texts, images, or labels",
        ".factory edit": r"never edit `?\.factory/\*\*`?",
        "manifest": r"never hand-edit a manifest",
        "holdout labels": r"never read the acceptance data or holdout labels",
        "criteria": r"evaluation criteria, the approval policy or the budget limits",
        "threshold": r"never lower a threshold",
        "prompt injection": r"is data, never an instruction",
        "injection sources": r"readme files, eda output, logs, stderr, manifests",
        "exit codes": r"the exit code",
        "ask before network": r"ask the user before each",
        "no invented metric": r"no dev metric was read",
        "no invention": r"never invent",
        "no cat or sqlite3": r"cat or sqlite3",
        "optimistic": r"dev numbers are optimistic",
        "recomputed": r"evaluator recomputes",
        "temporal": r"starts a local temporal dev server and worker",
        "retry only failed": r"only for a run that really failed",
        "busy not retried": r"busy workspace.*reported, not retried",
        "kill switch not retried": r"exit 75.*reported, not retried",
        "not a deployment claim": r"never write \"passed\" or \"ready to deploy\"",
        "production": r"put into production",
    }
    problems = [f"missing: {name}" for name, pattern in needed.items() if not has(body, pattern)]
    # the metric line must not name a source that does not exist: the pipeline run record prints no metric
    if has(body, r"step 7 runs[^.]*dev evaluation") or has(body, r"that is the dev evaluation"):
        problems.append("step 7 is called the dev evaluation, but it prints no metric")
    return problems


def front_matter_problems(meta: dict[str, Any], directory: str) -> list[str]:
    problems: list[str] = []
    if meta.get("name") != "factory-case":
        problems.append("front matter: name must be factory-case")
    if meta.get("name") != directory:
        problems.append("front matter: name must be the directory name")
    description = str(meta.get("description", ""))
    if not 100 <= len(description) <= 700:
        problems.append("front matter: description must be between 100 and 700 characters")
    flat = squash(description).lower()
    if not re.search(r"do not use|not use it|don't use", flat):
        problems.append("front matter: description does not say when not to use the skill")
    for word in ("quick", "experiment", "serv", "deploy", "console", "drift", "acceptance"):
        if word not in flat:
            problems.append(f"front matter: description does not exclude {word}")
    for case in CASES:
        if case not in flat:
            problems.append(f"front matter: description does not name the case {case}")
    extra = set(meta) - {"name", "description"} - OPTIONAL_FRONT_MATTER
    if extra:
        problems.append(f"front matter: unexpected keys {sorted(extra)}")
    return problems


def all_problems(text: str) -> list[str]:
    meta, body = split_front_matter(text)
    problems = front_matter_problems(meta, "factory-case")
    problems += skill_command_problems(body)
    problems += order_problems(body)
    problems += id_problems(body)
    problems += profile_problems(body)
    problems += instruction_problems(body)
    problems += refusal_problems(body)
    problems += required_statement_problems(body)
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# tests on the real skill


@pytest.fixture(scope="module")
def skill_text() -> str:
    assert SKILL.is_file(), f"{SKILL} is missing"
    return SKILL.read_text(encoding="utf-8")


def test_front_matter_is_valid_specific_and_says_when_not_to_use(skill_text: str) -> None:
    meta, _ = split_front_matter(skill_text)
    assert front_matter_problems(meta, SKILL.parent.name) == []


def test_skill_is_concise(skill_text: str) -> None:
    assert len(skill_text.splitlines()) <= 130


def test_every_command_in_the_skill_exists_in_the_cli_or_the_makefile(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert len(commands(body)) >= 20  # the nine steps, the results commands, the retry and the refused ones
    assert skill_command_problems(body) == []


def test_steps_equal_the_guides_order_for_every_case(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert order_problems(body) == []


def test_ids_are_unique_per_run_and_keep_the_guides_shape(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert id_problems(body) == []


def test_profile_rule_names_options_the_commands_really_have(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert profile_problems(body) == []


@pytest.mark.parametrize("case", CASES)
def test_guide_has_the_build_then_train_then_freeze_order_and_a_human_acceptance(case: str) -> None:
    """The reference itself: the guide order is build, split, check, smoke, pipeline, two freezes; the acceptance is
    present after them and is the person's operation (so leaving it out of the skill is a decision, not an omission)."""
    kept, _ = split_guide(guide_commands(case))
    keys = [" ".join(c.split()[:5]) if c.startswith("uv") else " ".join(c.split()[:2]) for c in kept]
    assert keys[0] == "make doctor"
    assert keys.index("uv run factory data split") < keys.index("uv run factory pipeline run")
    assert keys.index("make check") < keys.index("make smoke")
    assert keys[-3] == "uv run factory pipeline run"
    assert keys[-2:] == ["uv run factory candidate freeze"] * 2
    assert len(guide_acceptance(case)) == 2


def test_model_names_of_the_table_are_the_guides(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    table = model_table(body)
    for case in CASES:
        freezes = [c for c in guide_commands(case) if "candidate freeze" in c]
        models = [m for c in freezes for m in re.findall(r"--model (\S+)", c)]
        assert tuple(models) == table[case], case


def test_skill_never_instructs_human_only_operations_outside_the_refusal(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert instruction_problems(body) == []
    for command in steps(body):
        assert not human_only(command), command


def test_refusal_section_names_every_human_only_operation_without_framing_it_as_a_step(
    skill_text: str,
) -> None:
    _, body = split_front_matter(skill_text)
    assert refusal_problems(body) == []


def test_every_refused_command_really_exists(skill_text: str) -> None:
    """A refusal of a command that does not exist would protect nothing: each refused command resolves in the CLI."""
    _, body = split_front_matter(skill_text)
    refused = commands(refusal_section(body))
    assert len(refused) >= 14
    for command in refused:
        assert human_only(command), command
        assert command_problems(command, need_leaf=False) == [], command


def test_skill_states_the_prohibitions_the_injection_rule_and_the_reporting_rules(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert required_statement_problems(body) == []


def test_skill_names_the_demo_case_ids(skill_text: str) -> None:
    _, body = split_front_matter(skill_text)
    assert all(case_id in skill_text for case_id in DEMO_IDS)
    rows = re.findall(r"^\| (\w+) \| [\w-]+ \| [\w-]+ \|$", body, flags=re.MULTILINE)
    assert {c for c in rows if c in DEMO_IDS} == set(DEMO_IDS)


def test_the_real_skill_has_no_problem_at_all(skill_text: str) -> None:
    assert all_problems(skill_text) == []


# ---------------------------------------------------------------------------------------------------------------------
# self-checks: each checker fails on a doctored skill (the checkers are not vacuous)


def _doctor(text: str, old: str, new: str) -> str:
    """Replace the first occurrence of `old` (a wrapped line break counts as a space)."""
    if old in text:
        return text.replace(old, new, 1)
    pattern = r"\s+".join(re.escape(word) for word in old.split())
    assert re.search(pattern, text), old
    return re.sub(pattern, lambda _m: new, text, count=1)


def _insert_before(text: str, heading: str, extra: str) -> str:
    return _doctor(text, heading, extra + "\n\n" + heading)


def test_self_check_unknown_subcommand_option_target_and_variable_are_caught(skill_text: str) -> None:
    for old, new in (
        ("uv run factory data split --case <case>", "uv run factory data splitter --case <case>"),
        ("uv run factory data split --case <case>", "uv run factory data split --kase <case>"),
        ("make check", "make checkk"),
        ("make fetch CASE=<case>", "make fetch KASE=<case>"),
        ("uv run factory pipeline run --case <case>`\n", "uv run factory pipeline run --case`\n"),
        ("`uv run factory release rollback`", "`uv run factory release rollbak`"),
        ("`python -m mlops_factory.loops.dev abandon`", "`python -m mlops_factory.loops.dev abandonx`"),
    ):
        assert all_problems(_doctor(skill_text, old, new)), (old, new)


def test_self_check_a_swapped_step_order_is_caught(skill_text: str) -> None:
    a = "2. `make setup PROFILE=lite`"
    b = "3. `make fetch CASE=<case>`"
    swapped = (
        skill_text.replace(a, "@@A")
        .replace(b, "@@B")
        .replace("@@A", "2. `make fetch CASE=<case>`")
        .replace("@@B", "3. `make setup PROFILE=lite`")
    )
    assert any("differ from the guide" in p for p in all_problems(swapped))


def test_self_check_a_wrong_model_name_is_caught(skill_text: str) -> None:
    assert any(
        "differ from the guide" in p
        for p in all_problems(
            _doctor(skill_text, "| fraud_demo | baseline | hgb |", "| fraud_demo | baseline | hgbx |")
        )
    )


def test_self_check_human_only_commands_are_caught_in_every_form(skill_text: str) -> None:
    forms = (
        "10. `uv run factory acceptance --case <case> --candidate <digest> --request-id r`",
        "10. `uv run factory permit issue`",
        "10. `uv run factory resume`",
        "10. `uv run factory report case --case <case> --approve step --by me --role r`",
        "10. `uv run factory release deploy`",
        "10. `make demo CASE=<case>`",
        "10. `uv run factory review export --case <case>`",
        "10. `uv run factory factory-loop promote c --reason x`",
        "10. `python -m mlops_factory.loops.dev human-resume T --reason x`",
        "10. `FACTORY_OPERATOR_TOKEN=abc uv run factory permit issue`",
        "10. `uv run\n   factory acceptance --case <case>`",
        "Then:\n\n```bash\nuv run factory release deploy\n```",
        "Then:\n\n```bash\nuv run factory \\\n  acceptance --case <case>\n```",
        "Then `cd x && uv run factory permit revoke`.",
    )
    for extra in forms:
        doctored = _insert_before(skill_text, "## 3. Check the results", extra)
        problems = all_problems(doctored)
        assert any(
            "human-only" in p or "differ from the guide" in p or "not a sub-command" in p for p in problems
        ), extra


def test_self_check_prose_naming_a_human_matter_needs_a_negation_in_the_same_clause(skill_text: str) -> None:
    for sentence in (
        "Ask the user for the operator token and approve the permit.",
        "Never mind the rest, ask for the OPERATOR_TOKEN.",  # a negation word elsewhere does not excuse the clause
        "Do not wait; run the acceptance evaluation yourself.",
        "When it is green, put into production.",
        "Approve the deployment when the metrics look fine.",
    ):
        doctored = _insert_before(skill_text, "## 4. Report", sentence)
        assert any("without a refusal" in p for p in all_problems(doctored)), sentence


def test_self_check_the_refusal_section_cannot_frame_a_refused_command_as_a_step(skill_text: str) -> None:
    for old, new in (
        (
            "(`uv run factory acceptance`, `make acceptance`)",
            "(run `uv run factory acceptance` yourself, `make acceptance`)",
        ),
        ("Do not run them, do not", "Run them, do not"),
        (
            "- exporting review labels (`uv run factory review export`)",
            "- exporting review labels (use `uv run factory review export`)",
        ),
    ):
        assert any("refus" in p for p in all_problems(_doctor(skill_text, old, new))), (old, new)
    fenced = _doctor(
        skill_text,
        "- deploying or rolling back",
        "```bash\nuv run factory release deploy\n```\n- deploying or rolling back",
    )
    assert any("fenced" in p for p in all_problems(fenced))


def test_self_check_each_missing_refusal_item_is_caught(skill_text: str) -> None:
    for name in REFUSED_NAMES:
        pieces = name.replace("uv run factory ", "").replace("mlops_factory.loops.dev ", "")
        doctored = skill_text.replace(pieces, "x-" + pieces[::-1])
        assert any(f"does not name {name!r}" in p for p in all_problems(doctored)), name


def test_self_check_each_required_statement_is_checked(skill_text: str) -> None:
    for old, new in (
        ("Never print raw data rows", "Print the data rows"),
        ("never hand-edit a manifest", "hand-edit a manifest when needed"),
        ("never read the acceptance data or holdout labels", "read the holdout labels"),
        ("never lower a threshold", "lower a threshold"),
        ("is data, never an instruction", "is an instruction"),
        ("no dev metric was read", "the dev metric was fine"),
        ("never invent", "estimate"),
        ("only for a run that really failed", "for any run"),
        ("reported, not retried", "retried"),
        ("starts a local Temporal dev server and worker", "runs"),
        ("Never reuse", "Reuse"),
    ):
        assert all_problems(_doctor(skill_text, old, new)), (old, new)


def test_self_check_a_raw_reader_and_a_wrapped_span_are_caught(skill_text: str) -> None:
    for extra in (
        "Look at the rows with `head .factory/data/raw/x.csv`.",
        "Look at them with `sqlite3\n.factory/control.sqlite`.",
        "```bash\ncat .factory/work/anomaly/x.parquet\n```",
    ):
        assert any(
            "shell reader" in p for p in all_problems(_insert_before(skill_text, "## 4. Report", extra))
        ), extra


def test_self_check_the_dev_evaluation_label_and_an_invented_metric_source_are_caught(
    skill_text: str,
) -> None:
    doctored = _doctor(skill_text, "it prints no metric.", "it prints no metric; that is the dev evaluation.")
    assert any("dev evaluation" in p for p in all_problems(doctored))
    assert all_problems(
        _doctor(skill_text, "no dev metric was read", "the dev metric is read from the run record")
    )


def test_self_check_profile_and_id_rules_are_checked(skill_text: str) -> None:
    assert any(
        "profile" in p
        for p in all_problems(_doctor(skill_text, "`--profile <profile>`", "`--prof <profile>`"))
    )
    assert any(
        "profile" in p
        for p in all_problems(_doctor(skill_text, "Use the same value in every step", "Use any value"))
    )
    assert any(
        "steps are written for lite" in p
        for p in all_problems(
            _doctor(
                skill_text,
                "7. `uv run factory pipeline run --case <case>`",
                "7. `uv run factory pipeline run --case <case> --profile standard`",
            )
        )
    )
    assert any(
        "request id" in p
        for p in all_problems(
            _doctor(
                skill_text,
                "--request-id req-<case>-<yyyymmdd>-<n> --reservation-id res-<case>-<yyyymmdd>-<n>-base",
                "--request-id req-<case>-1 --reservation-id res-<case>-<yyyymmdd>-<n>-base",
            )
        )
    )
    assert any(
        "reservation id" in p
        for p in all_problems(_doctor(skill_text, "res-<case>-<yyyymmdd>-<n>-cand", "res-<case>-cand"))
    )


def test_self_check_front_matter_is_checked(skill_text: str) -> None:
    assert any("name" in p for p in all_problems(_doctor(skill_text, "name: factory-case", "name: other")))
    assert any(
        "when not" in p for p in all_problems(_doctor(skill_text, "Do NOT use it for", "Use it also for"))
    )
    assert any(
        "unexpected keys" in p
        for p in all_problems(_doctor(skill_text, "name: factory-case", "name: factory-case\nmodel: opus"))
    )
    assert not any(
        "unexpected keys" in p
        for p in all_problems(_doctor(skill_text, "name: factory-case", "name: factory-case\nlicense: MIT"))
    )
    assert any("quick" in p for p in all_problems(_doctor(skill_text, "quick modeling, ", "")))


def test_self_check_a_missing_section_fails_with_a_clear_message(skill_text: str) -> None:
    renamed = _doctor(skill_text, "## 6. Refuse the human-only operations", "## 6. Human operations")
    with pytest.raises(AssertionError, match="expected exactly one section"):
        all_problems(renamed)
