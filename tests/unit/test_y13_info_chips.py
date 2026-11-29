"""Y13-S1 / Y13-S2: the explanation chips of the console (ADR-0073 decision 1).

S1 (the chip): a chip is a native button named "Explain: <term>" that opens on a press (Enter and Space
press a native button), closes on Escape and returns the focus to its button, closes on a press outside
it or when the focus moves away, keeps one chip open at a time, and while open names its note with
`aria-describedby` and `aria-controls`; the note is `role="note"` and follows the button. It is never
opened by hover or focus alone. There is no inline style, no link and no colour outside the tokens, and
the chip and its note read at 4.5:1 on the surface they sit on. The Vitest files are run and asserted BY
NAME, then run again on COPIES of the source broken in the ways that matter (Escape ignored, no
`aria-describedby`, opening on hover, a press outside ignored, no source line): the tests must then
FAIL.

S2 (coverage), in two halves.
 * The names the backend can send are derived from the backend's own code and must all be in the
   glossary: the dimension names (`vocab.DIM_NAMES`), the sections, families, reasons and states of a
   value (`readmodels/models.py`), the metric names (read from the source of the dashboard and the read
   models with `ast`, plus the primary and secondary metrics of the case contracts), and the words of
   the states and vocabularies (`vocab.py`, the OpenAPI enums). A name a new backend change adds, with
   no entry, FAILS here. Every entry also has an owner: no entry names a backend name that does not
   exist.
 * Every screen is rendered from fixtures (Vitest, `chipCoverage.test.tsx`) and a checker looks for a
   heading, column header, label, state badge, metric name, form label or operation without its chip,
   and for a chip whose term has no entry. The checker is run on bad pages (it must find each fault) and
   the whole test is run on COPIES of the source with a chip removed (it must FAIL).

Without Node or `console/node_modules` the Vitest parts FAIL with that message (never skip).
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from filelock import FileLock

from mlops_factory.console.readmodels import models, vocab
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
ENTRIES = SRC / "glossary" / "entries"
GENERATED = SRC / "api" / "generated"
SUPPORT = {"testing.tsx", "testFixtures.ts", "setup.ts"}
Y13_FILES = [
    "src/components/InfoChip.test.tsx",
    "src/glossary/glossary.test.ts",
    "src/chipCoverage.test.tsx",
]
COVERAGE_FILE = "src/chipCoverage.test.tsx"
CHIP_FILE = "src/components/InfoChip.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y13 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def source(rel: str) -> str:
    return strip_comments((SRC / rel).read_text(encoding="utf-8"))


def app_files() -> list[Path]:
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in SUPPORT
    ]


def glossary_ids() -> set[str]:
    ids: set[str] = set()
    for path in sorted(ENTRIES.glob("*.json")):
        ids |= set(json.loads(path.read_text(encoding="utf-8")))
    return ids


# ----------------------------------------------------------------------------- vitest


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Y13 Vitest files of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y13-vitest-result.json"
    with FileLock(str(shared / "y13-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y13-vitest") / "report.json", Y13_FILES)
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


# ----------------------------------------------------------------------------- S1: the chip


def test_s1_vitest_the_chip_opens_closes_and_is_read_by_a_screen_reader(vitest: list[dict[str, str]]) -> None:
    for title in (
        "is a native button named 'Explain: <term>', closed at first, with nothing open",
        "opens on a press (Enter and Space press a native button) and the note is read with the button",
        "shows exactly what the glossary holds, and where it comes from, as text",
        "closes on Escape and puts the focus back on its button",
        "other keys do not close it",
        "closes when a press lands outside it, and stays open for a press inside its note",
        "closes when the keyboard focus moves away from it",
        "is never opened by hover or focus alone, and toggles shut when pressed again",
        "keeps one chip open at a time",
        "an operation says what happens, who can run it, whether it can be undone and what is audited",
        "an id with no entry is a visible chip that says so",
        "announces the explanation in a polite status region that exists while closed and is filled on open",
        "leaves nothing open when the open chip goes away",
    ):
        passed(vitest, "InfoChip.test.tsx", title)
    for title in (
        "lists what the table's marked cells say, announces it, and closes like any chip",
        "makes the words inside it chip-free (the legend is the one tab stop)",
    ):
        passed(vitest, "InfoChip.test.tsx", title)


def test_s1_the_chip_is_a_native_button_that_does_not_depend_on_hover() -> None:
    text = source("components/InfoChip.tsx")
    assert re.search(r'<button\s+type="button"', text)
    for hover in (
        r"onMouseEnter",
        r"onMouseOver",
        r"onPointerEnter",
        r"onMouseLeave",
        r"onFocus\b",
        r"\btitle=",
    ):
        assert not re.search(hover, text), f"the chip uses {hover}: it must not depend on hover or focus"
    # Enter and Space are the native button's: no key handler on the button itself
    assert "onKeyDown" not in text and "onKeyUp" not in text and "onKeyPress" not in text
    for needed in (
        "aria-expanded",
        "aria-describedby",
        "aria-controls",
        'role="note"',
        '"Escape"',
        "pointerdown",
        "focusin",
    ):
        assert needed in text, needed
    assert 'aria-label={t("chip.explain", { name })}' in text
    # the note follows the button in the reading order, and a screen reader reads it with the button
    assert re.search(r"onClick=\{[\s\S]*?\}\}\s*/>\s*\{open \?", text)


def test_s1_no_inline_style_no_link_and_no_html_in_the_chip_or_the_glossary() -> None:
    for rel in (
        "components/InfoChip.tsx",
        "components/Heading.tsx",
        "components/Col.tsx",
        "components/Fact.tsx",
        "glossary/index.ts",
        "glossary/types.ts",
    ):
        text = source(rel)
        assert not re.search(
            r"(?<![\w-])style\s*=|<a[\s>]|\bhref\b|innerHTML|dangerouslySetInnerHTML|\.setAttribute\(", text
        ), rel
    for path in sorted(ENTRIES.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        assert not re.search(r"<[a-zA-Z/]|https?://|javascript:", raw), (
            f"{path.name}: markup or a URL in the glossary"
        )


CSS = (SRC / "styles.css").read_text(encoding="utf-8")


def tokens(css: str) -> dict[str, str]:
    root = re.search(r":root\s*\{([^}]*)\}", css)
    assert root
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", root.group(1)))


def luminance(hex_colour: str) -> float:
    digits = hex_colour.strip().lstrip("#")
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    r, g, b = (int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4))

    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def rule(selector: str) -> dict[str, str]:
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert match, f"no rule for {selector}"
    return {k.strip(): v.strip() for k, v in (d.split(":", 1) for d in match.group(1).split(";") if ":" in d)}


def colour_token(value: str) -> str:
    match = re.fullmatch(r"var\((--[\w-]+)\)", value)
    assert match, f"{value!r} is not a token"
    return tokens(CSS)[match.group(1)]


def test_s1_the_chip_is_drawn_by_the_stylesheet_with_tokens_and_readable_colours() -> None:
    assert re.search(r'\.info-chip-button::before\s*\{\s*content:\s*"ⓘ";', CSS)
    assert ":focus-visible" in CSS and re.search(r"\.info-chip-button:focus-visible\s*\{[^}]*outline", CSS)
    surface = tokens(CSS)["--bg-panel"]
    button, popover = rule(".info-chip-button"), rule(".info-popover")
    assert (
        button["background-color"] == "var(--bg-panel)" and popover["background-color"] == "var(--bg-panel)"
    )
    pairs = {
        "the chip glyph": colour_token(button["color"]),
        "the note text": colour_token(popover["color"]),
        "a key of the note": colour_token(rule(".info-popover .info-key")["color"]),
        "the source line": colour_token(rule(".info-popover .info-source")["color"]),
        "the footer": colour_token(rule(".info-popover .info-footer")["color"]),
    }
    for label, colour in pairs.items():
        assert contrast(colour, surface) >= 4.5, f"{label}: {contrast(colour, surface):.2f} < 4.5"
    assert luminance(surface) >= 0.8
    # nothing outside the tokens in the Y13 block of the stylesheet
    block = CSS[CSS.index("/* Y13 explanation chips") :]
    assert not re.search(
        r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\burl\(", re.sub(r"/\*.*?\*/", "", block, flags=re.S)
    )
    # the note is above the page, out of the flow, and cannot be wider than the window
    assert popover["position"] == "absolute" and "max-width" in popover


# ----------------------------------------------------------------------------- S2: the names of the backend


NOT_METRICS = {
    "missing",
    "row",
    "section",
    "unobserved",
}  # arguments of helper calls that are not metric names


def _metric_arg_functions(trees: dict[Path, ast.Module]) -> dict[str, list[tuple[int, str]]]:
    """Functions that take a `metric` (or a `prefix`) parameter, and where it is."""
    found: dict[str, list[tuple[int, str]]] = {}
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                args = [a.arg for a in node.args.args]
                for key in ("metric", "prefix"):
                    if key in args:
                        found.setdefault(node.name, []).append((args.index(key), key))
    return found


def metric_names_of(files: list[Path]) -> set[str]:
    """Every metric name the dashboard and the read models give a `Measure` (from their calls)."""
    trees = {f: ast.parse(f.read_text(encoding="utf-8")) for f in files}
    functions = _metric_arg_functions(trees)

    def const(node: ast.AST) -> str | None:
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

    names: set[str] = set()
    prefixes: set[str] = set()
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr
                    if isinstance(func, ast.Attribute)
                    else ""
                )
                for index, key in functions.get(name, []):
                    value = const(node.args[index]) if len(node.args) > index else None
                    for kw in node.keywords:
                        if kw.arg == key:
                            value = const(kw.value)
                    if value:
                        (prefixes if key == "prefix" else names).add(value)
                for kw in node.keywords:
                    if kw.arg == "metric" and const(kw.value):
                        names.add(const(kw.value) or "")
            elif isinstance(node, ast.Dict):  # {"metric": "search_count"} (a copy with another name)
                for k, v in zip(node.keys, node.values, strict=True):
                    if k is not None and const(k) == "metric" and const(v):
                        names.add(const(v) or "")
    names |= {f"{p}_{q}" for p in prefixes for q in ("p50", "p95")}
    return {n for n in names if re.fullmatch(r"[a-z][a-z0-9_]*", n) and n not in NOT_METRICS}


def contract_metrics() -> set[str]:
    out: set[str] = set()
    for path in sorted((ROOT / "contracts" / "cases").glob("*/evaluation.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        out.add(doc["primary_metric"]["name"])
        out |= {m["name"] for m in doc.get("secondary_metrics", [])}
    return out


def openapi_words() -> set[str]:
    """The words of the status enums the screens print as badges (the generated OpenAPI document)."""
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    wanted = {
        ("AsyncJobItem", "status"),
        ("BatchJobItem", "status"),
        ("LoopItem", "status"),
        ("SearchItem", "status"),
        ("RunnerRecordItem", "status"),
        ("StageItem", "status"),
        ("TrialItem", "status"),
        ("TemporalInfo", "server"),
        ("StudyInfo", "db"),
        ("AsyncJobsResponse", "store"),
        ("WorkflowItem", "status"),
        ("CandidateItem", "integrity"),
        # the Quick screens (Y31): the run and step states and the four verdict words are shown as badges
        ("QuickRunItem", "run_state"),
        ("QuickRunItem", "verdict_vs_dummy"),
        ("QuickStepItem", "step_state"),
        # the Tracking screens (Y32): the state of an MLflow run is a badge
        ("TrackingRunItem", "run_state"),
        # the Evaluations screens (Y33): the verdict is a badge, a reason code a word with its chip
        ("EvaluationReportItem", "verdict"),
        ("EvaluationReportItem", "reason_codes"),
    }
    words: set[str] = set()
    for schema, field in wanted:
        prop = doc["components"]["schemas"][schema]["properties"][field]
        shapes = [prop, *prop.get("anyOf", [])]
        shapes += [a["items"] for a in shapes if "items" in a]  # a list of words (the reason codes)
        options = next(a["enum"] for a in shapes if "enum" in a)
        words |= set(options)
    return words


def ab_verdicts() -> set[str]:
    """The verdict words the A/B analysis emits: the literals of `Verdict` in abtest/report.py."""
    tree = ast.parse((ROOT / "src/mlops_factory/abtest/report.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "Verdict" for t in node.targets
        ):
            return {
                c.value
                for c in ast.walk(node.value)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
            }
    raise AssertionError("abtest/report.py has no `Verdict = Literal[...]`")


# Words the console's `VALUE_VOCAB["analysis_verdict"]` lists that the A/B analysis never emits
# (abtest/report.py).
# They have no glossary entry on purpose; the vocabulary is outside this task (requested change, see
# the report).
PHANTOM_VERDICTS = {"no_effect", "no_winner"}


def backend_terms() -> dict[str, set[str]]:
    files = sorted((ROOT / "src/mlops_factory/obs/dashboard").glob("*.py")) + sorted(
        (ROOT / "src/mlops_factory/console/readmodels").glob("*.py")
    )
    value_words = {w for words in vocab.VALUE_VOCAB.values() for w in words} - PHANTOM_VERDICTS
    signals = {k for k in vocab.VALUE_VOCAB if k.endswith("_signal")}
    states = {*vocab.JOB_STATES, *vocab.OP_STATES, *vocab.REQUEST_STATES, *vocab.PERMIT_STATUSES}
    return {
        "dimension": set(vocab.DIM_NAMES),
        "section": set(models.Section.__args__),  # type: ignore[attr-defined]
        "family": set(models.Family.__args__),  # type: ignore[attr-defined]
        "reason": set(models.Reason.__args__),  # type: ignore[attr-defined]
        "state": set(models.MeasureState.__args__),  # type: ignore[attr-defined]
        "metric": metric_names_of(files) | signals | contract_metrics(),
        "word": states
        | value_words
        | ab_verdicts()
        | set(vocab.DIM_VOCAB["provenance"])
        | openapi_words()
        | {"verified", "digest_mismatch", "simulated", "mixed", "estimated"},
    }


def missing_terms(terms: dict[str, set[str]], have: set[str]) -> list[str]:
    return sorted(
        f"{kind}.{name}" for kind, names in terms.items() for name in names if f"{kind}.{name}" not in have
    )


def test_s2_every_name_the_backend_can_send_has_a_glossary_entry() -> None:
    terms = backend_terms()
    # the derivation really finds the names (it is not an empty set that passes for nothing)
    assert len(terms["dimension"]) >= 60 and len(terms["metric"]) >= 100 and len(terms["word"]) >= 90
    assert {
        "average_precision",
        "recall_at_alert_rate",
        "route_generation",
        "inference_latency_p95",
        "waiting_age_p50",
        "search_count",
        "quality_signal",
        "label_prior_signal",
    } <= terms["metric"]
    assert {
        "running",
        "Operating",
        "routed",
        "pass",
        "xgboost",
        "tolerance_exceeded",
        "waiting_human",
    } <= terms["word"]
    assert (
        len(terms["section"]) == 17
        and len(terms["reason"]) == 10
        and terms["state"] == {"measured", "not_measured", "refused"}
    )
    missing = missing_terms(terms, glossary_ids())
    assert missing == [], f"{len(missing)} backend names have no glossary entry: {missing}"


def test_s2_a_new_backend_name_with_no_entry_fails_the_check() -> None:
    terms = backend_terms()
    grown = {kind: set(names) for kind, names in terms.items()}
    grown["metric"].add("a_metric_the_backend_gained_tomorrow")
    grown["dimension"].add("a_dimension_the_backend_gained_tomorrow")
    grown["word"].add("a_state_the_backend_gained_tomorrow")
    assert missing_terms(grown, glossary_ids()) == [
        "dimension.a_dimension_the_backend_gained_tomorrow",
        "metric.a_metric_the_backend_gained_tomorrow",
        "word.a_state_the_backend_gained_tomorrow",
    ]
    # and a glossary that lost an entry is found too
    have = glossary_ids() - {"metric.average_precision", "dimension.case"}
    assert missing_terms(terms, have) == ["dimension.case", "metric.average_precision"]


def test_s2_the_metric_extractor_finds_a_name_in_new_source(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        "def measured(metric, value): ...\n"
        "def pct_values(prefix, a): ...\n"
        "measured('a_new_metric', 1)\n"
        "measured(metric='kw_metric', value=1)\n"
        "pct_values('a_new_latency', 1)\n"
        "x = {'metric': 'copied_metric'}\n"
        "measured('not a name: SELECT 1', 1)\n",
        encoding="utf-8",
    )
    assert metric_names_of([probe]) == {
        "a_new_metric",
        "kw_metric",
        "a_new_latency_p50",
        "a_new_latency_p95",
        "copied_metric",
    }


def test_s2_no_entry_names_something_the_backend_does_not_have() -> None:
    """Every entry has an owner: a backend name, or a name that a screen uses (a `term=` of the sources)."""
    terms = backend_terms()
    used = set()
    for path in app_files():
        used |= set(re.findall(r'term(?:=|: )"([a-z_]+\.[A-Za-z0-9_]+)"', path.read_text(encoding="utf-8")))
    orphans = []
    for key in sorted(glossary_ids()):
        kind, _, name = key.partition(".")
        if kind in terms:
            if name not in terms[kind] and key not in used:
                orphans.append(key)
        elif key not in used:
            orphans.append(key)
    assert orphans == [], f"entries nothing refers to: {orphans}"


def test_s2_every_term_a_screen_names_has_an_entry() -> None:
    ids = glossary_ids()
    missing = []
    for path in app_files():
        for term in re.findall(r'term(?:=|: )"([a-z_]+\.[A-Za-z0-9_]+)"', path.read_text(encoding="utf-8")):
            if term not in ids:
                missing.append(f"{path.relative_to(SRC)}: {term}")
    assert missing == [], missing


def test_s2_every_chip_the_sources_place_is_a_chip_the_checker_knows() -> None:
    """The kinds of chip in the sources are the ones `chipProblems` looks at (a new kind needs a rule)."""
    placed = {
        p.relative_to(SRC).as_posix()
        for p in app_files()
        if re.search(r"<(?:InfoChip|NameChip|Heading|Col|Fact)\b", source(p.relative_to(SRC).as_posix()))
    }
    assert {
        "components/RowsTable.tsx",
        "components/ActionPanel.tsx",
        "views/Pipelines.tsx",
        "views/Operations.tsx",
    } <= placed
    checker = (SRC / "chipCoverage.test.tsx").read_text(encoding="utf-8")
    for rule_word in (
        "h2, h3, h4",
        "th:not([scope='row'])",
        '"dt"',
        ".badge, .measure-metric, .measure-reason, .flag",
        "legend-scope",
        "data-legend",
        '"label"',
        '".action-panel"',
        "button.danger",
        "operations-bar",
    ):
        assert rule_word in checker, rule_word


# ---------------------------------------------------------------- S2: the screens (Vitest, by name)


def test_s2_vitest_every_screen_is_rendered_and_checked(vitest: list[dict[str, str]]) -> None:
    nav = re.findall(r'\{ path: "([^"]+)", label: "([^"]+)"', (SRC / "nav.ts").read_text(encoding="utf-8"))
    assert len(nav) >= 12
    names = {t["name"]: t["status"] for t in vitest if t["file"] == "chipCoverage.test.tsx"}
    for path, label in nav:
        title = f"{label} ({path})"
        hits = [status for name, status in names.items() if name.endswith(title)]
        assert hits == ["passed"], f"{title}: {hits}"
    assert [
        s for n, s in names.items() if n.endswith("Candidate detail (/models/sha256:" + "a1b2c3d4" * 8 + ")")
    ] == ["passed"]
    for title in (
        "the Operations screen with a confirmation open on every panel, and with nobody resolved",
        "the Operations screen when nobody could be resolved (locked panels keep their chips)",
        "the Operations screen when the kill switch is set offers Resume with its chip",
        "the terms of a table's rows are listed by its ONE legend",
        "a term of a table that has no entry fails the check and is listed by the legend as having none",
        "rows add no tab stop: the chips of the page do not depend on the number of rows",
        "the same holds for a table of candidates",
    ):
        passed(vitest, "chipCoverage.test.tsx", title)


def test_s2_vitest_the_checker_is_not_blind(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "chipCoverage.test.tsx", "passes a page where everything has its chip")
    passed(vitest, "chipCoverage.test.tsx", "finds", at_least=20)
    passed(vitest, "chipCoverage.test.tsx", "does not ask a live region's term for a chip")
    passed(vitest, "chipCoverage.test.tsx", "does not ask a flag that is a plain sentence for a chip")


def test_s2_vitest_the_glossary_is_well_formed(vitest: list[dict[str, str]]) -> None:
    for title in (
        "holds many entries, all under a known namespace",
        "gives every entry a name, a meaning, a way of reading it, a caution and a source",
        "explains in Japanese (the names stay English)",
        "gives an operation its four facts, and gives nothing else one",
    ):
        passed(vitest, "glossary.test.ts", title)


def test_s2_the_screens_check_uses_real_backend_names_for_the_fixtures() -> None:
    """Fixtures with a test-only name are read under the backend's real name (and those exist)."""
    text = (SRC / "chipCoverage.test.tsx").read_text(encoding="utf-8")
    terms = backend_terms()
    block = re.search(r"const REAL_METRIC[^{]*\{(.*?)\};", text, re.S)
    assert block
    real_metrics = set(re.findall(r':\s*"([a-z_0-9]+)"', block.group(1)))
    assert real_metrics and real_metrics <= terms["metric"], real_metrics - terms["metric"]
    block = re.search(r"const REAL_DIMENSION[^{]*\{(.*?)\};", text, re.S)
    assert block
    assert set(re.findall(r':\s*"([a-z_0-9]+)"', block.group(1))) <= terms["dimension"]


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


ESCAPE_IGNORED = (
    "components/InfoChip.tsx",
    'if (event.key !== "Escape") return;',
    'if (event.key !== "F13") return;',
)
NO_DESCRIBEDBY = (
    "components/InfoChip.tsx",
    '{ "aria-controls": popoverId, "aria-describedby": popoverId }',
    '{ "aria-controls": popoverId }',
)
OPENS_ON_HOVER = (
    "components/InfoChip.tsx",
    "aria-expanded={open}",
    "aria-expanded={open}\n        onMouseEnter={() => {\n          setOpenChip(uid);\n        }}",
)
OUTSIDE_IGNORED = (
    "components/InfoChip.tsx",
    'document.addEventListener("pointerdown", onOutside);',
    "",
)
NO_SOURCE_LINE = (
    "components/InfoChip.tsx",
    '        <span className="info-key">{t("chip.key.source")}</span> '
    '<code>{entry.source.doc}</code> {t("chip.quote_open")}\n'
    '        <span data-i18n-skip="true">{entry.source.heading}</span>\n'
    '        {t("chip.quote_close")}\n',
    "",
)
NO_FOCUS_RETURN = ("components/InfoChip.tsx", "      button.current?.focus();\n", "")
COLUMN_WITHOUT_CHIP = ("components/Col.tsx", "      <InfoChip term={term} />\n", "")
BADGE_WITHOUT_CHIP = (
    "components/StatusBadge.tsx",
    '      <NameChip kind="word" name={word} />\n',
    "",
)
HEADING_WITHOUT_CHIP = ("components/Heading.tsx", "      <InfoChip term={term} />\n", "")
FACT_WITHOUT_CHIP = ("components/Fact.tsx", "        <InfoChip term={term} />\n", "")
METRIC_WITHOUT_CHIP = (
    "components/MeasureValue.tsx",
    '{chips ? <NameChip kind="metric" name={measure.metric} /> : null}{" "}',
    '{" "}',
)
CONFIRM_WITHOUT_CHIP = (
    "components/ActionPanel.tsx",
    '          <p className="hint" data-operation-chip="true">\n'
    '            {t("components.action.chip_lead")}\n'
    "            <InfoChip term={term} />\n"
    "          </p>\n",
    "",
)
KILL_BANNER_WITHOUT_CHIP = (
    "components/KillSwitchBanner.tsx",
    '      <span className="killswitch-chip">\n'
    '        <InfoChip term="concept.kill_switch" />\n'
    "      </span>\n",
    "",
)
PAGER_WITHOUT_CHIP = ("components/Pager.tsx", '      <InfoChip term="control.paging" />\n', "")
FILTER_LABEL_WITHOUT_CHIP = ("views/Candidates.tsx", '      <InfoChip term="control.case_filter" />\n', "")
DIMENSION_LABEL_UNMARKED = (
    "components/RowsTable.tsx",
    '<dt {...(isBlank(name) ? {} : legendMark(inLegend, termId("dimension", name)))}>',
    "<dt>",
)
STATE_BADGE_WITHOUT_CHIP = (
    "components/StateBadge.tsx",
    '      {chip ? <NameChip kind="state" name={state} /> : null}\n',
    "",
)
STATE_BADGE_UNMARKED = (
    "components/StateBadge.tsx",
    '        {...legendMark(inLegend && chip, termId("state", state))}\n',
    "",
)
FOCUS_AWAY_IGNORED = ("components/InfoChip.tsx", '    document.addEventListener("focusin", onOutside);\n', "")
LEGEND_CHIP_MISSING = ("components/InfoChip.tsx", "          <LegendChip scope={scope} />\n", "")
CELL_CHIPS_BACK = ("components/InfoChip.tsx", "  if (inLegend) return null;\n", "")
NOTHING_ANNOUNCED = (
    "components/InfoChip.tsx",
    '  announced = next === null ? "" : said;\n',
    '  announced = "";\n',
)
LEGEND_LISTS_NOTHING = ("components/InfoChip.tsx", '"[data-legend]"', '"[data-no-legend]"')


@pytest.mark.parametrize(
    ("old_new", "test_file", "must_fail"),
    [
        (ESCAPE_IGNORED, CHIP_FILE, "closes on Escape and puts the focus back on its button"),
        (NO_FOCUS_RETURN, CHIP_FILE, "closes on Escape and puts the focus back on its button"),
        (NO_DESCRIBEDBY, CHIP_FILE, "opens on a press"),
        (OPENS_ON_HOVER, CHIP_FILE, "is never opened by hover or focus alone"),
        (OUTSIDE_IGNORED, CHIP_FILE, "closes when a press lands outside it"),
        (NO_SOURCE_LINE, CHIP_FILE, "shows exactly what the glossary holds"),
        (COLUMN_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (BADGE_WITHOUT_CHIP, COVERAGE_FILE, "Pipelines ("),
        (HEADING_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (FACT_WITHOUT_CHIP, COVERAGE_FILE, "Candidate detail"),
        (METRIC_WITHOUT_CHIP, COVERAGE_FILE, "Cases ("),
        (CONFIRM_WITHOUT_CHIP, COVERAGE_FILE, "a confirmation open on every panel"),
        (KILL_BANNER_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (PAGER_WITHOUT_CHIP, COVERAGE_FILE, "Ledger ("),
        (FILTER_LABEL_WITHOUT_CHIP, COVERAGE_FILE, "Models ("),
        (DIMENSION_LABEL_UNMARKED, COVERAGE_FILE, "Inference ("),
        (STATE_BADGE_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (STATE_BADGE_UNMARKED, COVERAGE_FILE, "Inference ("),
        (FOCUS_AWAY_IGNORED, CHIP_FILE, "closes when the keyboard focus moves away from it"),
        (LEGEND_CHIP_MISSING, COVERAGE_FILE, "Inference ("),
        (CELL_CHIPS_BACK, COVERAGE_FILE, "rows add no tab stop"),
        (NOTHING_ANNOUNCED, CHIP_FILE, "announces the explanation in a polite status region"),
        (LEGEND_LISTS_NOTHING, CHIP_FILE, "lists what the table's marked cells say"),
    ],
    ids=[
        "escape-ignored",
        "focus-not-returned",
        "no-aria-describedby",
        "opens-on-hover",
        "outside-press-ignored",
        "no-source-line",
        "column-without-a-chip",
        "badge-without-a-chip",
        "heading-without-a-chip",
        "fact-without-a-chip",
        "metric-name-without-a-chip",
        "confirmation-without-an-operation-chip",
        "kill-switch-banner-without-a-chip",
        "pager-label-without-a-chip",
        "filter-label-without-a-chip",
        "dimension-label-unmarked-in-a-table",
        "state-badge-without-a-chip",
        "state-badge-unmarked-in-a-table",
        "focus-moving-away-ignored",
        "legend-chip-missing",
        "a-chip-in-every-cell-again",
        "nothing-announced",
        "legend-lists-nothing",
    ],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, old_new: tuple[str, str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    rel, old, new = old_new
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])


def test_the_screens_check_fails_when_an_entry_the_screens_use_is_deleted(tmp_path: Path) -> None:
    """A glossary that lost the entry of a term a screen uses: the chip says 'no entry', the check fails."""
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    metrics = copy / "src" / "glossary" / "entries" / "metrics.json"
    data = json.loads(metrics.read_text(encoding="utf-8"))
    assert "metric.profile" in data
    del data["metric.profile"]
    metrics.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [COVERAGE_FILE])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("Overview (" in name for name in failed), failed[:6]


def test_s2_the_ab_verdict_words_are_the_ones_the_analysis_emits() -> None:
    emitted = ab_verdicts()
    assert emitted == {"winner", "no_detectable_difference", "inconclusive", "invalid", "mechanism_checked"}
    ids = glossary_ids()
    assert [w for w in sorted(emitted) if f"word.{w}" not in ids] == []
    # the words the analysis never emits are not in the glossary as if it did
    assert PHANTOM_VERDICTS - emitted == PHANTOM_VERDICTS
    assert [w for w in PHANTOM_VERDICTS if f"word.{w}" in ids] == []
    entries = {
        k: json.loads(p.read_text(encoding="utf-8")) for p in ENTRIES.glob("metrics.json") for k in [p.name]
    }
    verdict = entries["metrics.json"]["metric.analysis_verdict"]
    text = verdict["meaning"]
    assert all(w in text for w in emitted) and not any(w in text for w in PHANTOM_VERDICTS)


def test_s2_the_words_of_a_value_and_of_a_state_dimension_are_the_backends() -> None:
    """The frontend's lists of which values are vocabulary words are the read model's own (so none
    is guessed)."""
    measure = source("components/measure.ts")
    block = re.search(r"WORD_METRICS[^=]*=\s*new Set\(\[(.*?)\]\)", measure, re.S)
    assert block
    ts_metrics = set(re.findall(r'"([a-z_]+)"', block.group(1)))
    assert ts_metrics == set(vocab.VALUE_VOCAB), ts_metrics ^ set(vocab.VALUE_VOCAB)
    rows = source("components/RowsTable.tsx")
    dims = re.search(r"STATE_DIMENSIONS[^=]*=\s*new Set\(\[(.*?)\]\)", rows, re.S)
    assert dims
    state_dims = set(re.findall(r'"([a-z_]+)"', dims.group(1)))
    assert state_dims <= set(vocab.DIM_VOCAB)
    ids = glossary_ids()
    for dim in (
        state_dims
    ):  # every word such a dimension can hold has an entry (a missing one would be a visible gap)
        missing = [w for w in sorted(vocab.DIM_VOCAB[dim]) if f"word.{w}" not in ids]
        assert missing == [], f"dimension {dim}: words with no entry: {missing}"
