"""K13 (M11): the user guide of Quick modeling and its pointers state facts that exist.

K13-S1  docs/user/guides/quick-modeling.md exists with its sections, has the Claude Code request examples with the
        label that says the answers are not guaranteed, and names the CLI (`factory quick run|list|show|report`),
        every option of `quick run`, the output keys, the exit codes, the locations of one run, the run id format,
        the independence of runs, the report sections and the verdict words. Each of these is compared with the code
        (the Typer app of quick/cli.py, quick/errors.py, quick/ids.py, quick/limits.py, quick/request.py,
        quick/report.py, quick/metrics.py, harness/hooks.py and .claude/settings.json), not with this file's own
        copy. The limits (dev evaluation only, no basis for acceptance, deployment or causes, optimistic searched
        values, the test used once, no claim about real data, no raw rows in the conversation, Claude Code's
        permissions are set by a person, the small-sample and metric cautions of design 18 section 6.4, `--minutes`
        bounds the search only) are present. Every command, path, module and `.factory` location the guide names
        exists (the checkers of K05, K07, K08, K09 are reused), the Mermaid block is accepted by the checker of K11,
        the prompt examples ask for no human-only act, and a user document names a development document only on a
        line that says 開発者向け. The guide states no task status, no test count and no duration; the few policy
        limits it states (rows, files, thresholds) are equal to the constants of the code. Every mark of the status
        table is backed: a ◎ row cites an existing test file whose task has a passing evidence file, and a □ row cites
        none.
K13-S2  the pointers (README, MLOPS_FACTORY, getting-started, docs/README, ARCHITECTURE, DEVELOPMENT, design 11 and
        design 18 section 13) lead to the guide, and what they say about the module list, the exit codes and the
        evidence files equals the code and the files. The K08..K11 document tests run next to this file.

Each checker is a small pure function so that the self-checks at the end show that it fails on a doctored input.
Nothing here uses the network or starts a process; the CLI checks run the Typer app in this process on an empty
temporary project.
"""

# ruff: noqa: E501  (prose lines of the docstring and the long literals of the self-checks)

from __future__ import annotations

import importlib.util
import json
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

import pytest
import typer.main
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/mlops_factory"
QUICK = SRC / "quick"
GUIDE = ROOT / "docs/user/guides/quick-modeling.md"
DESIGN18 = ROOT / "docs/design/18-quick-modeling.md"
DESIGN11 = ROOT / "docs/design/11-commands.md"
README = ROOT / "README.md"
MLOPS = ROOT / "MLOPS_FACTORY.md"
ARCH = ROOT / "ARCHITECTURE.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
DOCS_MAP = ROOT / "docs/README.md"
GETTING = ROOT / "docs/user/guides/getting-started.md"
M11_PLAN = ROOT / "docs/dev/plan/m11.md"
SETTINGS = ROOT / ".claude/settings.json"
DEV_WORD = "開発者向け"
LABEL_CORE = "Claude Codeの応答を保証しない"


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode, so it is not importable by name):
    the helpers of K05, K07, K08, K09 and K11 are reused, not copied."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K05 = _load_sibling("test_k05_m7_docs")
_K07 = _load_sibling("test_k07_m9_docs")
_K08 = _load_sibling("test_k08_m10_docs")
_K09 = _load_sibling("test_k09_overview_docs")
_K11 = _load_sibling("test_k11_doc_diagrams")

command_problems = _K05.command_problems
command_tree = _K05.command_tree
make_targets = _K05.make_targets
tables = _K05.tables
link_problems = _K07.link_problems
anchor_problems = _K07.anchor_problems
prompt_problems = _K08.prompt_problems
prompt_groups = _K08.prompt_groups
stale_problems = _K08.stale_problems
agent_does_problems = _K08.agent_does_problems
token_deploy_problems = _K08.token_deploy_problems
fenced_acceptance_problems = _K08.fenced_acceptance_problems
path_problems = _K09.path_problems
package_problems = _K09.package_problems
screen_problems = _K09.screen_problems
bare_command_problems = _K09.bare_command_problems
factory_component_problems = _K09.factory_component_problems
heading_problems = _K09.heading_problems
blank_fences = _K09.blank_fences
inline_spans = _K09.inline_spans
quantity_hits = _K09.quantity_hits
status_claim_problems = _K09.status_claim_problems
dev_ref_problems = _K09.dev_ref_problems
dev_link_problems = _K09.dev_link_problems
dev_tag_problems = _K09.dev_tag_problems
registry_patterns = _K09.registry_patterns
task_ids = _K09.task_ids
reach_problems = _K09.reach_problems
doc_problems = _K11.doc_problems
reader_problems = _K11.reader_problems
find_blocks = _K11.find_blocks


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


BODY = text(GUIDE) if GUIDE.is_file() else ""

HEADINGS = (
    "1. 何ができて、何ができないか",
    "2. Claude Code に依頼する",
    "3. CLI で直接行う（補助）",
    "4. 出力と終了コード",
    "5. 実行の流れ（10 手順）",
    "6. 結果の場所と再開",
    "7. レポートの読み方",
    "8. 限界と確認していないこと",
    "9. 確認状況",
)
TASK_LABELS = {"二値分類": "binary", "多クラス分類": "multiclass", "回帰": "regression"}
NEGATION = (
    "ではありません",
    "しません",
    "ありません",
    "ない",
    "しないで",
    "示しません",
    "なりません",
    "使いません",
    "ず",
)
SPAN = re.compile(r"`([^`\n]+)`")


# ----------------------------------------------------------------------------------------- helpers (pure)


def spans(cell: str) -> list[str]:
    return SPAN.findall(cell)


def section_of(body: str, number: int) -> str:
    """The text of the `## <number>. ...` section (up to the next `## `), fences included."""
    found = re.search(rf"^## {number}\. .*?$(.*?)(?=^## |\Z)", body, re.M | re.S)
    return found.group(1) if found else ""


def table_rows(body: str, first_header: str, second_header: str | None = None) -> list[list[str]]:
    """The cell rows of the (single) pipe table whose header starts with the given cells."""
    out: list[list[str]] = []
    for header, rows in tables(body):
        if header[0] == first_header and (second_header is None or header[1:2] == [second_header]):
            out += [cells for _no, cells in rows]
    return out


def is_ratio_text(weights: Sequence[int]) -> str:
    return f"train {weights[0]}%・valid {weights[1]}%・test {weights[2]}%"


def size_text(n_bytes: int) -> str:
    gib = 1024**3
    return f"{n_bytes // gib} GiB" if n_bytes % gib == 0 else f"{n_bytes // 1024**2} MiB"


def pass_claim_problems(body: str, name: str) -> list[str]:
    """A line that names a pass, a deployable result or a cause says so only to deny it."""
    out = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        if re.search(r"合格|配備可|配備してよい|因果が(?:ある|示)", line) and not any(
            w in line for w in NEGATION
        ):
            out.append(f"{name}:{no}: names a pass or a cause without denying it: {line.strip()[:60]}")
    return out


# ----------------------------------------------------------------------------------------- facts of the code


def quick_group() -> Any:
    from mlops_factory.quick.cli import quick_app

    return typer.main.get_command(quick_app)


def option_names(command: Any) -> set[str]:
    return {o for p in command.params for o in getattr(p, "opts", []) if o.startswith("--")} - {"--help"}


def code_facts() -> dict[str, Any]:
    from pydantic_core import PydanticUndefined

    from mlops_factory.profiles import PROFILES
    from mlops_factory.quick import (
        cli,
        errors,
        final,
        limits,
        manifest,
        metrics,
        pipeline,
        report,
        request,
        results,
        split,
    )
    from mlops_factory.quick import profile as quick_profile

    group = quick_group()
    run_opts = option_names(group.commands["run"])
    defaults: dict[str, str | None] = {}
    for opt in sorted(run_opts):
        field = request.QuickRequest.model_fields.get(opt[2:].replace("-", "_"))
        default = None if field is None or field.default is PydanticUndefined else field.default
        defaults[opt] = None if default in (None, ()) else str(default)
    limit_param = next(p for p in group.commands["list"].params if "--limit" in getattr(p, "opts", []))
    sections = re.findall(r'_section\(\s*"(\w+)",\s*"([^"]+)"', text(QUICK / "report.py"))
    reasons = {r.value: errors.DEFAULT_EXIT[r] for r in errors.Reason}
    reasons[cli.OUTSIDE_PROJECT] = cli.EXIT_ROOT
    reasons[pipeline.NOT_READY] = errors.EXIT_FAIL
    return {
        "commands": tuple(group.commands),
        "run_opts": run_opts,
        "list_opts": option_names(group.commands["list"]),
        "defaults": defaults,
        "limit_default": limit_param.default,
        "task_choices": set(get_args(request.TaskArg)),
        "profile_choices": set(get_args(request.ProfileName)),
        "trials_range": (limits.TRIALS_MIN, limits.TRIALS_MAX),
        "metrics": {k: tuple(v) for k, v in request.METRICS_BY_TASK.items()},
        "lower_better": set(request.LOWER_IS_BETTER),
        "output_keys": tuple(cli.OUTPUT_KEYS),
        "step_names": tuple(results.STEP_NAMES),
        "run_states": set(get_args(manifest.RunState)),
        "step_states": set(get_args(manifest.StepStateName)),
        "task_kinds": set(get_args(results.TaskKind)),
        "verdicts": tuple(get_args(results.Verdict)),
        "verdict_ja": dict(report.VERDICT_JA),
        "min_test_rows": metrics.MIN_TEST_ROWS,
        "min_minority": metrics.MIN_MINORITY,
        "caution_n": final.SMALL_SAMPLE_CAUTION_N,
        "min_rows": limits.MIN_ROWS,
        "warn_rows": limits.WARN_ROWS,
        "max_classes": quick_profile.MAX_CLASSES,
        "ratio_weights": tuple(split.RATIO_WEIGHTS),
        "sizes": {
            name: (
                size_text(limits.limits_for(name).max_file_bytes),
                f"{limits.limits_for(name).max_rows:,}",
                f"{limits.limits_for(name).max_columns:,}",
            )
            for name in PROFILES
        },
        "exit_codes": set(errors.EXIT_CODES),
        "reasons": reasons,
        "report_sections": tuple(sections),
        "limitation_sentences": len(report.LIMITATIONS_JA),
        "report_files": tuple(report.REPORT_FILES),
    }


def reason_codes_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    """Every `reason` written as `終了 N、`x`` or `理由 `x`、終了 N` has the exit code the code gives it, and a name the
    code knows; the exit code table lists exactly the codes of the code, each row with the codes of that exit."""
    out = []
    reasons: Mapping[str, int] = facts["reasons"]
    seen: list[tuple[str, int]] = []
    for code, name in re.findall(r"終了 (\d+)、`(\w+)`", body):
        seen.append((name, int(code)))
    for name, code in re.findall(r"理由 `(\w+)`、終了 (\d+)", body):
        seen.append((name, int(code)))
    # `metric_not_allowed` is 64 before the run exists and 1 when the task decided from the data disagrees (design 18 3.7)
    also = {"metric_not_allowed": {1}}
    for name, code in seen:
        if name not in reasons:
            out.append(f"unknown reason `{name}`")
        elif reasons[name] != code and code not in also.get(name, set()):
            out.append(f"`{name}` is written with exit {code}, the code gives {reasons[name]}")
    rows = table_rows(body, "終了コード")
    codes = {int(cells[0]) for cells in rows}
    if codes != facts["exit_codes"]:
        out.append(f"the exit code table has {sorted(codes)}, the code has {sorted(facts['exit_codes'])}")
    for cells in rows:
        for name in spans(
            re.sub(r"（[^）]*）", "", cells[2])
        ):  # a parenthesis explains one reason, it names none
            if name not in reasons:
                out.append(f"exit {cells[0]}: unknown reason `{name}`")
            elif reasons[name] != int(cells[0]):
                out.append(f"exit {cells[0]}: `{name}` has exit {reasons[name]} in the code")
    return out


def option_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "オプション")
    names = [spans(cells[0])[0] for cells in rows if spans(cells[0])]
    if set(names) != facts["run_opts"] or len(names) != len(set(names)):
        out.append(
            f"the option table has {sorted(names)}, `quick run --help` has {sorted(facts['run_opts'])}"
        )
    for cells in rows:
        opt = spans(cells[0])[0]
        expected = facts["defaults"].get(opt)
        cell = cells[1].replace("`", "").strip()
        if expected is None:
            if not cell.startswith(
                ("なし", "課題ごとの主指標")
            ):  # --metric: None in the request, the task's metric
                out.append(f"{opt}: the code has no default, the document says {cells[1]!r}")
        elif cell != expected:
            out.append(f"{opt}: the document says the default {cells[1]!r}, the code {expected!r}")
        if opt == "--task" and set(spans(cells[2])) != facts["task_choices"]:
            out.append(f"{opt}: the choices are not {sorted(facts['task_choices'])}")
        if opt == "--profile" and set(spans(cells[2])) != facts["profile_choices"]:
            out.append(f"{opt}: the choices are not {sorted(facts['profile_choices'])}")
        if opt == "--trials" and "{}〜{}".format(*facts["trials_range"]) not in cells[2]:
            out.append(f"{opt}: the range is not {facts['trials_range']}")
    allowed = facts["run_opts"] | facts["list_opts"] | {"--help", "--reason"}  # --reason: `factory resume`
    for flag in sorted(set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", body))):
        if flag not in allowed:
            out.append(f"the document names the option {flag}, which no command has")
    if f"`--limit` の既定は {facts['limit_default']}" not in body:
        out.append("the default of `--limit` is not the code's")
    return out


def command_set_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    if set(facts["commands"]) != {"run", "list", "show", "report"}:
        out.append(f"the quick app has {facts['commands']}")
    for name in facts["commands"]:
        if f"factory quick {name}" not in body:
            out.append(f"no `factory quick {name}` in the document")
    if (
        not re.search(r"`factory quick run\|list\|show\|report`|factory quick run\|list\|show\|report", body)
        and "factory quick" not in body
    ):
        out.append("the document does not name the CLI")
    return out


def metric_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "課題")
    if {c[0] for c in rows} != set(TASK_LABELS):
        return [f"the metric table has the tasks {[c[0] for c in rows]}"]
    for cells in rows:
        kind = TASK_LABELS[cells[0]]
        expected = facts["metrics"][kind]
        if spans(cells[1]) != [expected[0]]:
            out.append(f"{kind}: the default metric is {spans(cells[1])}, the code {expected[0]}")
        if tuple(spans(cells[2])) != expected:
            out.append(f"{kind}: the metrics are {spans(cells[2])}, the code {list(expected)}")
        lower = set(spans(cells[3].split("。")[0]))
        if lower != facts["lower_better"] & set(expected):
            out.append(
                f"{kind}: smaller-is-better is {sorted(lower)}, the code {sorted(facts['lower_better'] & set(expected))}"
            )
    return out


def limits_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = {spans(c[0])[0]: c[1:] for c in table_rows(body, "profile") if spans(c[0])}
    if set(rows) != set(facts["sizes"]):
        out.append(f"the limit table has the profiles {sorted(rows)}")
    for name, expected in facts["sizes"].items():
        if name in rows and tuple(rows[name]) != expected:
            out.append(f"{name}: the document says {rows[name]}, the code {list(expected)}")
    for phrase in (
        f"{facts['min_rows']} 行以上",
        f"{facts['warn_rows']} 行未満は警告",
        f"クラスは {facts['max_classes']} 以下",
        is_ratio_text(facts["ratio_weights"]),
        f"test が {facts['min_test_rows']} 行未満、または少数クラスが {facts['min_minority']} 件未満",
        f"test が {facts['caution_n']} 行未満",
    ):
        if phrase not in body:
            out.append(f"the document does not state {phrase!r}")
    return out


FIXED_QUANTITIES: dict[str, str] = {
    "1行": "the format of the output: one line of JSON on stdout, one line on stderr (quick/cli.py)",
}


def count_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    """A count, ratio or duration in the text is a fixed rule of the code (compared above) or a listed format."""
    allowed = {
        f"{facts['min_rows']}行",
        f"{facts['warn_rows']}行",
        f"{facts['min_test_rows']}行",
        f"{facts['caution_n']}行",
        f"{facts['min_minority']}件",
    }
    allowed |= {f"{sizes[1]}行" for sizes in facts["sizes"].values()}
    allowed |= set(FIXED_QUANTITIES)
    return [
        f"{no}: states a count or a duration: {hit!r}"
        for no, hit in quantity_hits(body)
        if re.sub(r"\s+", "", hit) not in allowed
    ]


def key_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "キー")
    keys = tuple(k for cells in rows for k in spans(cells[0]))
    if keys != facts["output_keys"]:
        out.append(f"the key table has {list(keys)}, the code {list(facts['output_keys'])}")
    by_key = {k: cells[1] for cells in rows for k in spans(cells[0])}
    if not facts["run_states"] <= set(spans(by_key.get("state", ""))):
        out.append("the `state` row does not name every run state of the manifest")
    if set(spans(by_key.get("task", ""))) != facts["task_kinds"]:
        out.append("the `task` row does not name exactly the task kinds")
    steps_row = by_key.get("steps", "")
    for state in facts["step_states"]:
        if f'"{state}"' not in steps_row:
            out.append(f"the `steps` row does not name the step state {state!r}")
    if f"{len(facts['step_names'])} 手順" not in steps_row:
        out.append("the `steps` row does not say how many steps there are")
    return out


def step_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "順", "手順")
    names = tuple(spans(c[1])[0] for c in rows)
    if names != facts["step_names"] or [c[0] for c in rows] != [str(i) for i in range(1, len(names) + 1)]:
        out.append(f"the step table has {list(names)}, the code {list(facts['step_names'])}")
    blocks = find_blocks(body)[0]
    drawn = tuple(re.findall(r's\d+\["\d+ (\w+) ', "\n".join("\n".join(b.lines) for b in blocks)))
    if drawn != facts["step_names"]:
        out.append(f"the diagram draws the steps {list(drawn)}, the code {list(facts['step_names'])}")
    return out


def verdict_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "判定")
    if tuple(spans(c[0])[0] for c in rows) != facts["verdicts"]:
        out.append("the verdict table does not have the verdict words of the code in order")
    for cells in rows:
        word = spans(cells[0])[0]
        if cells[1] != facts["verdict_ja"].get(word):
            out.append(
                f"`{word}`: the document says {cells[1]!r}, the report says {facts['verdict_ja'].get(word)!r}"
            )
    return out


def section_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    out = []
    rows = table_rows(body, "順", "節")
    titles = tuple(c[1] for c in rows)
    expected = tuple(title for _key, title in facts["report_sections"])
    if titles != expected or len(titles) != 13:
        out.append(f"the report section table has {list(titles)}, the report {list(expected)}")
    if "13 の節" not in body:
        out.append("the document does not say how many sections the report has")
    if f"{facts['limitation_sentences']} つの文" not in body:
        out.append("the number of limitation sentences is not the report's")
    return out


def location_problems(body: str) -> list[str]:
    """The locations of one run, from the layout helpers of quick/ids.py, written with `<run id>`."""
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.quick import ids, report

    root = Path("/project")
    run_id = ids.new_run_id(
        datetime(2026, 11, 29, 12, 0, 0), lambda: uuid.UUID("3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c")
    )
    paths = ids.QuickPaths(FactoryPaths(root), run_id)

    def shown(path: Path) -> str:
        return path.relative_to(root).as_posix().replace(run_id, "<run id>")

    out = []
    wanted = [
        f"{shown(paths.run_dir)}/",
        f"{shown(paths.report_dir)}/",
        f"{shown(paths.report_dir)}/report.md",
        f"{shown(paths.report_dir)}/charts/",
        f"`{ids.mlflow_experiment(run_id).replace(run_id, '<run id>')}`",
        shown(paths.factory_paths.control_db),
        "quick_run",
    ]
    wanted += [f"`{name}`" for name in report.REPORT_FILES if name != "report.md"]
    for item in wanted:
        if item not in body:
            out.append(f"the document does not name {item!r}")
    if "{YYYYMMDD}-{uuid4}" not in body:
        out.append("the run id format is not written as {YYYYMMDD}-{uuid4}")
    if not ids.RUN_ID_RE.fullmatch(run_id) or run_id != "20261129-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c":
        out.append("the run id of the code is not {YYYYMMDD}-{uuid4}")
    return out


def independence_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    """Two runs share no location (the guide says they are independent) and the guide names no command that deletes."""
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.quick import ids

    out = []
    root = Path("/project")
    a, b = (ids.new_run_id() for _ in range(2))
    if a == b:
        out.append("two run ids are equal")
    pa, pb = (ids.QuickPaths(FactoryPaths(root), r) for r in (a, b))
    for name in ("run_dir", "report_dir", "lock_path"):
        x, y = getattr(pa, name), getattr(pb, name)
        if x == y or x in y.parents or y in x.parents:
            out.append(f"the two runs share {name}")
    if ids.mlflow_experiment(a) == ids.mlflow_experiment(b):
        out.append("the two runs share the MLflow experiment")
    if "実行は互いに独立" not in body or "削除のコマンドはありません" not in body:
        out.append("the document does not say that runs are independent and that there is no delete command")
    if set(facts["commands"]) & {"delete", "remove", "purge", "clean", "rm", "prune"}:
        out.append("the quick app has a command that deletes, but the guide says there is none")
    return out


LIMIT_PHRASES: dict[str, str] = {
    "dev の評価だけ": r"dev の評価だけ",
    "not an acceptance evaluation": r"受入評価ではありません",
    "no basis for deployment or permit": r"配備や permit の根拠にはなりません",
    "not a cause or real-data effect": r"実データでの有効性は示しません",
    "causal": r"因果",
    "optimistic searched values": r"探索の値は楽観的",
    "test used once": r"test は 1 回だけ使います",
    "small sample": r"標本が小さいと判定できません",
    "no rows in the conversation": r"データの行を会話に出さないでください",
    "a person sets the permissions": r"許可は人が設定します",
    "minutes bound the search only": r"`--minutes` が切るのは探索だけ",
    "the AP caution": r"`average_precision` は、信号の無い表でも事前確率より高く出る",
    "the macro-F1 caution": r"`macro_f1` は、信号の無い表でも `dummy`",
    "read multiclass against linear": r"`linear` との比較を主に読みます",
    "linear is not tuned": r"`linear` は調整しません",
    "narrow determinism": r"決定性の主張は狭いです",
    "no real-Claude claim": r"Claude Code からの依頼に対する応答",
}


def limit_problems(body: str) -> list[str]:
    return [
        f"the limit is not stated: {name}"
        for name, pattern in LIMIT_PHRASES.items()
        if not re.search(pattern, body)
    ]


def design_caution_problems() -> list[str]:
    """The cautions the guide cites are the ones design 18 section 6.4 records (a link that goes nowhere is not enough)."""
    design = text(DESIGN18)
    found = re.search(r"^### 6\.4 .*?$(.*?)(?=^## )", design, re.M | re.S)
    if not found:
        return ["design 18 has no section 6.4"]
    sec = found.group(1)
    return [
        f"design 18 section 6.4 does not mention {w}"
        for w in ("Average Precision", "macro_f1", "dummy", "linear", "30 行未満")
        if w not in sec
    ]


def mark_problems(body: str, root: Path = ROOT) -> list[str]:
    """The status table: a ◎ row cites existing test files, each of a task with a passing evidence file; a □ row cites
    none; no ○ (the guide has no record of that kind); the cited tests carry what the row says."""
    out = []
    keywords: dict[str, tuple[str, ...]] = {
        "引数の検査": ("64",),
        "学習の排他": ("73", "75"),
        "`--resume`": ("resume",),
        "13 の節": ("結論", "限界"),
        "データの値を出さない": ("canary",),
        "`lightgbm`": ("lightgbm", "xgboost"),
        "`macro_f1`": ("macro_f1",),
        "`list`": ("list", "show", "report"),
        "`run` の 10 手順": ("report",),
        "入力の拒否": ("path_refused",),
    }
    rows = table_rows(body, "項目", "印")
    if not rows:
        return ["the status table has no rows"]
    for cells in rows:
        topic, mark, basis = cells[0], cells[1], cells[2]
        cited = [s for s in spans(basis) if s.startswith("tests/")]
        if mark not in ("◎", "△", "□"):
            out.append(f"{topic}: the mark {mark!r} is not ◎, △ or □")
        if mark == "□" and cited:
            out.append(f"{topic}: a □ row cites a test")
        if mark == "◎" and not cited:
            out.append(f"{topic}: a ◎ row cites no test")
        joined = ""
        for name in cited:
            path = root / name
            if not path.is_file():
                out.append(f"{topic}: the test {name} does not exist")
                continue
            joined += path.read_text(encoding="utf-8")
            task = re.match(r"test_(a\d\d|h\d\d)_", path.name)
            if task:
                evidence = root / "tasks/evidence" / f"{task.group(1).upper()}.json"
                if (
                    not evidence.is_file()
                    or json.loads(evidence.read_text(encoding="utf-8")).get("status") != "pass"
                ):
                    out.append(f"{topic}: no passing evidence file for {task.group(1).upper()}")
        if mark == "◎":
            for key, needles in keywords.items():
                if key in topic and not all(n in joined for n in needles):
                    out.append(f"{topic}: the cited tests do not contain {needles}")
    return out


def unverified_problems(body: str) -> list[str]:
    """What section 8 lists as not confirmed is what the □ rows say."""
    sec = section_of(body, 8)
    line = next((ln for ln in sec.splitlines() if ln.startswith("- **確認していないこと。**")), "")
    out = [
        f"section 8 does not list: {w}"
        for w in ("実データ", "Claude Code からの依頼", "許可")
        if w not in line
    ]
    squares = [c[0] for c in table_rows(body, "項目", "印") if c[1] == "□"]
    for word in ("実データ", "Claude Code からの依頼", "許可"):
        if not any(word in s for s in squares):
            out.append(f"the status table has no □ row for {word}")
    return out


# ---- hooks and settings (what Claude Code may read and run)


def hook_decision(root: Path, tool: str, tool_input: dict[str, Any], **extra: Any) -> dict[str, Any] | None:
    from mlops_factory.harness.hooks import pre_tool_use

    decision: dict[str, Any] | None = pre_tool_use(
        {"tool_name": tool, "tool_input": tool_input, "cwd": str(root), **extra}, root
    )
    return decision


def readability_problems(root: Path) -> list[str]:
    """What the guide says about the file tools: the report directory and a run's manifest.json are readable, the rest of
    a run directory and `.factory` is not; a CSV outside `.factory` and a Bash `cat` are not stopped by the hook."""
    run_id = "20261129-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c"
    quick = f".factory/quick/{run_id}"
    reports = f".factory/reports/quick/{run_id}"
    expect = {
        f"{reports}/report.md": True,
        f"{reports}/summary.json": True,
        f"{reports}/charts/final.png": True,
        f"{quick}/manifest.json": True,
        f"{quick}/request.json": False,
        f"{quick}/steps/final.json": False,
        f"{quick}/data/frame.parquet": False,
        f"{quick}/study.db": False,
        f"{quick}/models/final.skops": False,
        "data.csv": True,  # not under .factory: the hook does not stop it
    }
    out = []
    for relpath, readable in expect.items():
        for tool in ("Read", "Grep", "Glob"):
            denied = hook_decision(root, tool, {"file_path": str(root / relpath)}) is not None
            if denied == readable:
                out.append(
                    f"{tool} {relpath}: the hook {'denies' if denied else 'allows'} it, the guide says {'readable' if readable else 'not readable'}"
                )
    if hook_decision(root, "Bash", {"command": f"cat {quick}/data/frame.parquet"}) is not None:
        out.append("the hook stops a Bash cat, but the guide says Bash is not covered")
    return out


def reserved_word_problems(root: Path) -> list[str]:
    """`--target done` (one word) is refused in a subagent session and not in an interactive one; `start_date` is not."""
    out = []
    for word in ("start", "done", "verify", "release", "sweep"):
        cmd = f"uv run factory quick run --data a.csv --target {word}"
        if hook_decision(root, "Bash", {"command": cmd}, agent_id="a1") is None:
            out.append(f"a subagent may use the word {word}")
        if hook_decision(root, "Bash", {"command": cmd}) is not None:
            out.append(f"an interactive session is refused for {word}")
    if (
        hook_decision(
            root,
            "Bash",
            {"command": "uv run factory quick run --data a.csv --target start_date"},
            agent_id="a1",
        )
        is not None
    ):
        out.append("a column that only contains the word is refused")
    for word in ("start", "done", "verify", "release", "sweep"):
        if f"`{word}`" not in BODY and f"`{word}`" not in section_of(BODY, 2):
            out.append(f"section 2 does not name the word {word}")
    return out


def settings_problems(settings: Mapping[str, Any], body: str) -> list[str]:
    allow = [a for a in settings.get("permissions", {}).get("allow", []) if "factory quick" in a]
    deny = settings.get("permissions", {}).get("deny", [])
    expected = {f"Bash(uv run factory quick {name}:*)" for name in ("run", "list", "show", "report")}
    out = []
    if set(allow) != expected:
        out.append(
            f"the allow rules for quick are {sorted(allow)}, the guide says run, list, show and report only"
        )
    if any(".factory/quick" in d or ".factory/reports" in d for d in deny):
        out.append("a deny rule names the quick locations: the guide credits the hook only")
    for needle in (
        "`.claude/settings.json` の `permissions.allow`",
        "`uv run factory quick run`・`list`・`show`・`report` で始まるコマンドだけ",
    ):
        if needle not in body:
            out.append(f"the guide does not say: {needle}")
    return out


# ---- the guide and its pointers


def pointer_problems() -> list[str]:
    out: list[str] = []
    for path in (README, MLOPS, GETTING):
        out += reach_problems(rel(path), text(path), path.parent, GUIDE)
    out += reach_problems(rel(DOCS_MAP), text(DOCS_MAP), DOCS_MAP.parent, GUIDE, part="user")
    out += reach_problems(rel(DOCS_MAP), text(DOCS_MAP), DOCS_MAP.parent, M11_PLAN, part="dev")
    return out


def module_row_problems(body: str, prefix: str, name: str) -> list[str]:
    """The row that starts with `prefix` names exactly the Python files of src/mlops_factory/quick/."""
    row = next((ln for ln in body.splitlines() if ln.startswith(prefix)), "")
    named = {s for s in spans(row) if s.endswith(".py") and "/" not in s}
    actual = {p.name for p in QUICK.glob("*.py") if p.name != "__init__.py"}
    out = []
    if not row:
        return [f"{name}: no row starts with {prefix!r}"]
    if named != actual:
        out.append(
            f"{name}: the module list differs: missing {sorted(actual - named)}, invented {sorted(named - actual)}"
        )
    return out


def design12_problems(body: str) -> list[str]:
    found = re.search(r"^## 12\. .*?$(.*?)(?=^## )", body, re.M | re.S)
    if not found:
        return ["design 18 has no section 12"]
    named = {s for s in spans(found.group(1)) if s.endswith(".py") and "/" not in s}
    actual = {p.name for p in QUICK.glob("*.py")}
    return (
        []
        if named == actual
        else [
            f"design 18 section 12 differs from the files: missing {sorted(actual - named)}, invented {sorted(named - actual)}"
        ]
    )


def design13_problems(body: str, root: Path = ROOT) -> list[str]:
    found = re.search(r"^## 13\. .*?$(.*?)\Z", body, re.M | re.S)
    if not found:
        return ["design 18 has no section 13"]
    sec = found.group(1)
    out = []
    for n in range(1, 8):
        if not list((root / "tests").glob(f"*/test_a0{n}_quick_*.py")):
            out.append(f"no test file test_a0{n}_quick_* for the section that names the A0{n} tests")
        if not (root / f"tasks/A0{n}.yaml").is_file():
            out.append(f"the task file tasks/A0{n}.yaml does not exist")
    if "A01" not in sec or "A07" not in sec:
        out.append("section 13 does not name the tasks A01 to A07")
    out += status_claim_problems(sec, "design 18 section 13", task_ids())
    out += [f"design 18 section 13 states {h!r}" for _no, h in quantity_hits(sec)]
    if "合成のデータ" not in sec or "確認していないこと" not in sec:
        out.append("section 13 does not say the tests use synthetic data and what is unconfirmed")
    return out


def commands_paragraph_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    row = next((ln for ln in body.splitlines() if ln.startswith("**M11で追加した入口")), "")
    if not row:
        return ["design 11 has no M11 paragraph"]
    out = []
    names = re.search(r"`factory quick ([^`]+)`", row)
    if not names or set(names.group(1).split("｜")) != set(facts["commands"]):
        out.append("design 11 does not name the four commands of the quick app")
    for code, word in (
        (0, "成功"),
        (1, "入力の拒否"),
        (3, "project の外"),
        (64, "使い方の誤り"),
        (73, "学習の排他"),
        (75, "kill switch"),
    ):
        if not re.search(rf"{code} {word}", row):
            out.append(f"design 11 does not say exit {code} for {word}")
    for reason in ("outside_project", "not_ready"):
        if reason not in row or reason not in facts["reasons"]:
            out.append(f"design 11: unknown or missing reason {reason}")
    evidence = re.search(r"`(tasks/evidence/\w+\.json)`", row)
    if not evidence or not (ROOT / evidence.group(1)).is_file():
        out.append("design 11 names an evidence file that does not exist")
    return out


def user_doc_dev_problems(path: Path) -> list[str]:
    """A user document names a development document only on a line that says 開発者向け (README and the guide in full; the
    getting-started guide; the user part of the map)."""
    from mlops_factory.testing import materials

    body = text(path)
    scope = _K08.user_part(body) if path == DOCS_MAP else body
    m = materials.load(ROOT)
    out: list[str] = dev_ref_problems(scope, rel(path))
    out += dev_link_problems(scope, path.parent, rel(path), m.category_of)
    return out


# ----------------------------------------------------------------------------------------- S1: the guide


def test_the_guide_exists_with_its_sections() -> None:
    assert GUIDE.is_file(), rel(GUIDE)
    assert heading_problems(BODY, HEADINGS, rel(GUIDE)) == []
    assert BODY.startswith("# "), "the guide starts with its title"
    assert "tests/" not in blank_fences(section_of(BODY, 1)), (
        "the sections 1 to 8 name no test (only the status table does)"
    )


def test_the_prompt_examples_carry_the_label_and_ask_for_no_human_only_act() -> None:
    assert LABEL_CORE in BODY
    assert _K08.LABEL in BODY, "the exact label of K08 is used"
    groups = prompt_groups(BODY.splitlines())
    assert len(groups) >= 4, "the guide carries prompt examples to check"
    assert prompt_problems(BODY, rel(GUIDE)) == []
    assert stale_problems(BODY, rel(GUIDE)) == []
    assert agent_does_problems(BODY, rel(GUIDE)) == []
    assert token_deploy_problems(BODY, rel(GUIDE)) == []
    assert fenced_acceptance_problems(BODY, rel(GUIDE)) == []
    joined = "\n".join(BODY.splitlines()[g.start - 1] for g in groups)
    # the examples ask in natural language for the four operations of the CLI (run, show, resume, list; K21: they
    # carry no command), and the first one keeps rows out of the conversation
    for operation in ("クイックモデリング", "その要約を読んで", "続きから再開", "最近の実行を新しい順に"):
        assert operation in joined, f"no prompt example asks for: {operation}"
    first = BODY.splitlines()[groups[0].start - 1]
    assert "データの行や列の値は会話に出さないこと" in first
    assert "受入評価には使わないこと" in BODY and "配備の判断にも使わないこと" in BODY


def test_every_link_path_command_screen_and_runtime_location_exists() -> None:
    assert link_problems(BODY, GUIDE.parent) == []
    assert anchor_problems(BODY, GUIDE.parent) == []
    assert path_problems(BODY, rel(GUIDE), registry_patterns()) == []
    assert package_problems(BODY, rel(GUIDE)) == []
    assert screen_problems(BODY, rel(GUIDE)) == []
    tree = command_tree()
    assert command_problems(BODY, rel(GUIDE), tree, make_targets()) == []
    assert bare_command_problems(BODY, rel(GUIDE), tree) == []
    assert factory_component_problems(BODY, rel(GUIDE)) == []
    assert "quick" in tree.children and set(tree.children["quick"].children) == {
        "run",
        "list",
        "show",
        "report",
    }


def test_the_cli_the_options_and_their_defaults_are_those_of_the_typer_app() -> None:
    facts = code_facts()
    assert command_set_problems(BODY, facts) == []
    assert option_problems(BODY, facts) == []
    assert (
        facts["defaults"]["--trials"] == "20" and facts["defaults"]["--profile"] == "lite"
    )  # the facts are read, not empty


def test_the_output_keys_states_and_steps_are_those_of_the_code() -> None:
    facts = code_facts()
    assert key_problems(BODY, facts) == []
    assert step_problems(BODY, facts) == []
    assert len(facts["step_names"]) == 10


def test_the_metrics_and_their_directions_are_those_of_the_code() -> None:
    assert metric_problems(BODY, code_facts()) == []


def test_the_exit_codes_and_the_reason_codes_are_those_of_the_code() -> None:
    facts = code_facts()
    assert reason_codes_problems(BODY, facts) == []
    assert facts["exit_codes"] == {0, 1, 3, 64, 73, 75}


def test_the_locations_the_run_id_and_the_independence_of_runs_follow_the_layout_helpers() -> None:
    facts = code_facts()
    assert location_problems(BODY) == []
    assert independence_problems(BODY, facts) == []


def test_the_report_sections_and_the_verdict_words_are_those_of_the_report() -> None:
    facts = code_facts()
    assert section_problems(BODY, facts) == []
    assert verdict_problems(BODY, facts) == []


def test_the_policy_limits_the_guide_states_equal_the_constants_of_the_code() -> None:
    facts = code_facts()
    assert limits_problems(BODY, facts) == []
    assert count_problems(BODY, facts) == []
    unused = set(FIXED_QUANTITIES) - {re.sub(r"\s+", "", h) for _n, h in quantity_hits(BODY)}
    assert not unused, f"a whitelisted quantity that the guide does not state (remove it): {sorted(unused)}"
    assert all(FIXED_QUANTITIES.values()), "every allowed quantity carries a reason"


def test_the_limits_are_stated_and_cited_from_the_design() -> None:
    assert limit_problems(BODY) == []
    assert design_caution_problems() == []
    assert "6.4 章" in BODY and "design/18-quick-modeling.md" in BODY
    assert pass_claim_problems(BODY, rel(GUIDE)) == []


def test_the_guide_claims_no_task_status_no_test_count_and_no_duration() -> None:
    assert len(task_ids()) > 100, "the task ids are read from tasks/*.yaml"
    assert status_claim_problems(BODY, rel(GUIDE), task_ids()) == []
    assert not re.search(r"\d+\s*(?:passed|failed|skipped|tests?|テスト|秒|ms)\b", BODY)
    assert "実装済み" not in BODY


def test_the_mermaid_block_is_accepted_by_the_checker_of_k11() -> None:
    blocks = find_blocks(BODY)[0]
    assert len(blocks) >= 1, "the guide draws the ten steps"
    assert doc_problems(BODY, rel(GUIDE), 1) == []
    assert reader_problems(blocks, rel(GUIDE)) == []
    drawn = "\n".join(blocks[0].lines)
    assert "75" in drawn and "73" in drawn, "the diagram shows where a run stops before it starts"


def test_what_the_guide_says_about_reading_and_running_matches_the_hook_and_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    root = tmp_path.resolve()
    assert readability_problems(root) == []
    assert reserved_word_problems(root) == []
    assert settings_problems(json.loads(text(SETTINGS)), BODY) == []


def test_the_status_table_marks_are_backed_by_existing_tests_and_evidence() -> None:
    assert mark_problems(BODY) == []
    assert unverified_problems(BODY) == []
    rows = table_rows(BODY, "項目", "印")
    assert {c[1] for c in rows} >= {"◎", "△", "□"}, "the table carries the three kinds of rows it explains"
    assert "◎" in BODY and "□（未確認）" in BODY


def test_a_user_document_names_a_development_document_only_on_a_tagged_line() -> None:
    for path in (GUIDE, README, MLOPS, GETTING, DOCS_MAP):
        assert user_doc_dev_problems(path) == [], rel(path)
    assert dev_tag_problems(BODY, rel(GUIDE)) == []
    tagged = [ln for ln in BODY.splitlines() if DEV_WORD in ln]
    assert len(tagged) >= 3, "the guide cites development documents (tests, settings) on lines that say so"


# ----------------------------------------------------------------------------------------- the CLI, in this process


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from mlops_factory.paths import MARKER_FILE, ROOT_ENV

    root = tmp_path.resolve()
    (root / MARKER_FILE).write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    monkeypatch.delenv(ROOT_ENV, raising=False)
    monkeypatch.chdir(root)
    return root


def invoke(*args: str) -> tuple[int, dict[str, Any], str]:
    from mlops_factory.quick.cli import quick_app

    result = CliRunner().invoke(quick_app, list(args))
    stdout = result.stdout
    assert stdout.count("\n") == 1 and stdout.endswith("\n"), f"one line of JSON on stdout: {stdout!r}"
    return result.exit_code, json.loads(stdout), stdout


RUN_ID = "20261129-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c"


def test_the_exit_codes_the_guide_gives_for_usage_errors_are_those_of_the_running_cli(project: Path) -> None:
    from mlops_factory.quick.cli import OUTPUT_KEYS

    cases: list[tuple[tuple[str, ...], int, str]] = [
        (("run", "--resume", RUN_ID, "--data", "x.csv"), 64, "resume_with_args"),
        (("run", "--resume", "not-a-run-id"), 64, "run_not_found"),
        (("run", "--resume", RUN_ID), 64, "run_not_found"),
        (
            ("run", "--data", "x.csv", "--target", "y", "--time-column", "a", "--group-column", "b"),
            64,
            "time_group_conflict",
        ),
        (("run", "--data", "x.csv", "--target", "y", "--trials", "0"), 64, "invalid_argument"),
        (("run", "--data", "x.csv"), 64, "invalid_argument"),
        (("show", RUN_ID), 64, "run_not_found"),
        (("report", RUN_ID), 64, "run_not_found"),
    ]
    for args, code, reason in cases:
        exit_code, payload, _line = invoke(*args)
        assert (exit_code, payload["exit_code"], payload["reason"]) == (code, code, reason), args
        assert set(payload) == set(OUTPUT_KEYS), args  # the keys the guide lists, no other
        assert payload["run_created"] is False
    exit_code, payload, line = invoke("list")
    assert exit_code == 0 and payload == {"runs": [], "count": 0, "limit": 20, "exit_code": 0}
    assert json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n" == line, "sorted keys"


def test_outside_a_project_the_cli_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.paths import ROOT_ENV

    monkeypatch.delenv(ROOT_ENV, raising=False)
    monkeypatch.chdir(tmp_path.resolve())
    exit_code, payload, _line = invoke("list")
    assert (exit_code, payload["reason"], payload["exit_code"]) == (3, "outside_project", 3)
    assert payload["run_created"] is False and payload["state"] == "failed"


# ----------------------------------------------------------------------------------------- S2: the pointers


def test_the_pointers_lead_to_the_guide_and_the_plan() -> None:
    assert pointer_problems() == []


def test_the_module_lists_of_the_architecture_and_the_development_map_are_the_files_of_the_package() -> None:
    assert module_row_problems(text(ARCH), "| `src/mlops_factory/quick/`", "ARCHITECTURE.md") == []
    assert module_row_problems(text(DEVELOPMENT), "| `src/mlops_factory/quick/`", "DEVELOPMENT.md") == []
    assert design12_problems(text(DESIGN18)) == []


def test_design_18_section_13_and_design_11_state_what_the_code_and_the_files_have() -> None:
    assert design13_problems(text(DESIGN18)) == []
    assert commands_paragraph_problems(text(DESIGN11), code_facts()) == []
    assert link_problems(text(DESIGN18), DESIGN18.parent) == []
    assert anchor_problems(text(DESIGN18), DESIGN18.parent) == []
    # the tasks of M11 are read from tasks/*.yaml (I09), not a hand-written list: each done one has evidence
    from mlops_factory.harness.tasks import all_tasks

    m11 = {t.id: t.status for t in all_tasks(ROOT).values() if t.milestone == "M11"}
    assert {"H14", "A01", "A07"} <= set(m11), "the tasks design 18 is about are M11's"
    # design 18 section 13 describes M11 as implemented: every task of M11 is done and has its evidence
    # (a yaml flipped back to todo is a contradiction of the document, not a reason to skip the evidence)
    assert m11_state_problems(m11, ROOT / "tasks/evidence") == []


def m11_state_problems(states: Mapping[str, str], evidence_dir: Path) -> list[str]:
    """Each M11 task is done and has an evidence file (design 18 section 13 says M11 is implemented)."""
    out = [
        f"{t} is {s}, but design 18 section 13 describes M11 as implemented"
        for t, s in states.items()
        if s != "done"
    ]
    out += [f"{t} has no evidence file" for t in states if not (evidence_dir / f"{t}.json").is_file()]
    return out


def test_selfcheck_an_m11_task_not_done_or_without_evidence_is_found(tmp_path: Path) -> None:
    (tmp_path / "A01.json").write_text("{}", encoding="utf-8")
    assert m11_state_problems({"A01": "done"}, tmp_path) == []
    assert m11_state_problems({"A01": "todo"}, tmp_path) == [
        "A01 is todo, but design 18 section 13 describes M11 as implemented"
    ]
    assert m11_state_problems({"A01": "done", "A02": "done"}, tmp_path) == ["A02 has no evidence file"]


def test_the_exit_codes_the_readme_gives_for_a_stopped_quick_run_are_those_of_the_code() -> None:
    from mlops_factory.quick import errors

    row = next(ln for ln in text(README).splitlines() if ln.startswith("| `factory quick run` が終了"))
    assert f"終了 {errors.EXIT_BUSY} または {errors.EXIT_STOPPED}" in row
    assert f"{errors.EXIT_BUSY}：別の学習が実行中" in row and f"{errors.EXIT_STOPPED}：kill switch" in row
    assert "--resume <run id>" in row and "uv run factory resume --reason" in row


def test_the_overview_documents_carry_the_two_cautions_of_design_18_section_6_4() -> None:
    body = text(MLOPS)
    assert "二値の Average Precision は、信号が無くても事前確率より高く出て" in body
    assert "多クラスの macro-F1 は、dummy に対して `better` になりやすい" in body
    for path in (README, MLOPS):
        assert "dev の評価" in text(path) and "受入評価" in text(path)


# ----------------------------------------------------------------------------------------- self-checks


def lines_without(body: str, needle: str) -> str:
    return "\n".join(ln for ln in body.splitlines() if needle not in ln)


def test_selfcheck_every_checker_fails_on_a_doctored_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts = code_facts()
    doctored: dict[str, tuple[list[str], str]] = {}

    def add(name: str, problems: list[str], note: str = "") -> None:
        doctored[name] = (problems, note)

    # headings
    add("heading", heading_problems(BODY.replace("## 4. 出力と終了コード", "## 4. 出力"), HEADINGS, "g"))
    # options and defaults
    add("option removed", option_problems(BODY.replace("| `--seed` | 42 |", "| `--seeds` | 42 |"), facts))
    add("default changed", option_problems(BODY.replace("| `--trials` | 20 |", "| `--trials` | 25 |"), facts))
    add("range changed", option_problems(BODY.replace("（1〜200）", "（1〜100）"), facts))
    add("invented flag", option_problems(BODY + "\n`--dry-run` で試せます。\n", facts))
    add(
        "limit default",
        option_problems(BODY.replace("`--limit` の既定は 20", "`--limit` の既定は 10"), facts),
    )
    add(
        "a missing command",
        command_set_problems(BODY.replace("factory quick report", "factory quick export"), facts),
    )
    # keys, steps, metrics
    add("key renamed", key_problems(BODY.replace("| `best_family` |", "| `best_model` |"), facts))
    add(
        "a state missing",
        key_problems(
            BODY.replace("`succeeded`・`failed`・`stopped` のどれか", "`succeeded`・`failed` のどれか"), facts
        ),
    )
    add("step renamed", step_problems(BODY.replace("| 2 | `profile` |", "| 2 | `eda` |"), facts))
    add("diagram step renamed", step_problems(BODY.replace('s3["3 split ', 's3["3 divide '), facts))
    add(
        "metric changed",
        metric_problems(
            BODY.replace(
                "`mae`・`rmse`・`r2` | `mae`・`rmse` は小さいほど良い",
                "`mae`・`rmse`・`r2` | `mae` は小さいほど良い",
            ),
            facts,
        ),
    )
    add(
        "default metric changed",
        metric_problems(BODY.replace("| 回帰 | `mae` |", "| 回帰 | `rmse` |"), facts),
    )
    # exit codes and reasons
    add(
        "exit code changed",
        reason_codes_problems(BODY.replace("| 73 | 学習の排他", "| 72 | 学習の排他"), facts),
    )
    add(
        "reason moved",
        reason_codes_problems(
            BODY.replace("（終了 1、`not_resumable`）", "（終了 64、`not_resumable`）"), facts
        ),
    )
    add(
        "reason invented",
        reason_codes_problems(BODY.replace("`path_refused`・", "`path_denied`・", 1), facts),
    )
    # locations
    add(
        "location",
        location_problems(
            BODY.replace(".factory/reports/quick/<run id>/report.md", ".factory/reports/<run id>/report.md")
        ),
    )
    add("experiment", location_problems(BODY.replace("`quick/<run id>`", "`q/<run id>`")))
    add("run id format", location_problems(BODY.replace("{YYYYMMDD}-{uuid4}", "{date}-{uuid}")))
    add("independence", independence_problems(BODY.replace("実行は互いに独立", "実行は連動"), facts))
    # sections, verdicts
    add(
        "section title",
        section_problems(BODY.replace("| 10 | 特徴量の重要度（診断） |", "| 10 | 特徴量の重要度 |"), facts),
    )
    add("section order", section_problems(BODY.replace("| 1 | 結論 |", "| 1 | 限界 |", 1), facts))
    add("verdict sentence", verdict_problems(BODY.replace("差は検出できない", "差は無い"), facts))
    add(
        "verdict word",
        verdict_problems(BODY.replace("`inconclusive` | 標本が少なく", "`unknown` | 標本が少なく"), facts),
    )
    # limits and counts
    add(
        "file limit",
        limits_problems(
            BODY.replace("| `lite` | 100 MiB | 500,000 | 300 |", "| `lite` | 200 MiB | 500,000 | 300 |"),
            facts,
        ),
    )
    add("row limit", limits_problems(BODY.replace("2,000,000", "3,000,000"), facts))
    add("min rows", limits_problems(BODY.replace("50 行以上", "100 行以上"), facts))
    add(
        "threshold",
        limits_problems(BODY.replace("test が 30 行未満、または", "test が 40 行未満、または"), facts),
    )
    add("ratio", limits_problems(BODY.replace("train 70%", "train 80%"), facts))
    add("a count", count_problems(BODY + "\n探索には約 5 分かかります。\n", facts))
    add("a test count", count_problems(BODY + "\n試験は 120 件あります。\n", facts))
    # limits stated
    add("no limit", limit_problems(lines_without(BODY, "楽観的")))
    add(
        "no caution", limit_problems(BODY.replace("`macro_f1` は、信号の無い表でも `dummy`", "`macro_f1` は"))
    )
    add("a pass claim", pass_claim_problems(BODY + "\n結果は合格です。\n", "g"))
    # marks
    add(
        "a ◎ without a test",
        mark_problems(BODY.replace("試験（開発者向け：`tests/unit/test_a05_quick_report.py`）", "試験")),
    )
    add(
        "a missing test",
        mark_problems(
            BODY.replace("tests/unit/test_a05_quick_report.py", "tests/unit/test_a05_quick_reports.py")
        ),
    )
    add(
        "a □ with a test",
        mark_problems(
            BODY.replace(
                "| 実データ（利用者の CSV）での実行 | □ | 記録も試験も無い |",
                "| 実データ（利用者の CSV）での実行 | □ | `tests/unit/test_a06_quick_cli.py` |",
            )
        ),
    )
    add(
        "a ○",
        mark_problems(
            BODY.replace(
                "| 実データ（利用者の CSV）での実行 | □ |", "| 実データ（利用者の CSV）での実行 | ○ |"
            )
        ),
    )
    add("unverified", unverified_problems(BODY.replace("利用者の実データでの実行。", "")))
    add("tests missing under another root", mark_problems(BODY, tmp_path))
    # hook and settings claims
    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    add(
        "settings: an extra allow",
        settings_problems(
            {
                "permissions": {
                    "allow": [
                        "Bash(uv run factory quick run:*)",
                        "Bash(uv run factory quick list:*)",
                        "Bash(uv run factory quick show:*)",
                    ],
                    "deny": [],
                }
            },
            BODY,
        ),
    )
    add(
        "settings: a deny on quick",
        settings_problems(
            {
                "permissions": {
                    "allow": [f"Bash(uv run factory quick {n}:*)" for n in ("run", "list", "show", "report")],
                    "deny": ["Read(./.factory/quick/**)"],
                }
            },
            BODY,
        ),
    )
    add(
        "settings: the sentence",
        settings_problems(
            json.loads(text(SETTINGS)),
            BODY.replace(
                "`list`・`show`・`report` で始まるコマンドだけ", "`list`・`show`・`report` に加えて `make` も"
            ),
        ),
    )
    # pointers
    add(
        "module row",
        module_row_problems(
            "| `src/mlops_factory/quick/` | `cli.py`、`pipeline.py`、`ghost.py` |",
            "| `src/mlops_factory/quick/`",
            "g",
        ),
    )
    add("module row without the row", module_row_problems("nothing", "| `src/mlops_factory/quick/`", "g"))
    add("design 12", design12_problems("## 12. x\n\n| A01 | `ids.py` | x |\n\n## 13. y\n"))
    add("design 13", design13_problems("## 13. 実装状況\n\nH14 は完了。A01 と A07 を見る。\n"))
    add(
        "design 11",
        commands_paragraph_problems(
            "**M11で追加した入口（コードあり）**：`factory quick run｜list｜show` 0 成功", facts
        ),
    )
    # reused checkers on doctored text
    add("a dev reference", dev_ref_problems("設計は docs/dev/adr/0076-quick-modeling.md にあります。\n", "g"))
    add("a prompt without the label", prompt_problems("## x\n\n> 型：run して。\n", "g"))
    add(
        "a prompt asking for a human act",
        prompt_problems(f"## x\n\n**{_K08.LABEL}**\n\n> 型：permit issue を実行して。\n", "g"),
    )
    add("a status claim", status_claim_problems("A06 は完了した。\n", "g", task_ids()))
    add("a broken link", link_problems("[x](../../nothing-here.md)", GUIDE.parent))
    add("a missing path", path_problems("`src/mlops_factory/quick/ghost.py`", "g", registry_patterns()))
    add(
        "a missing command",
        command_problems("`uv run factory quick nothing`", "g", command_tree(), make_targets()),
    )
    add(
        "a mermaid block",
        doc_problems(
            "説明の文です。この図は十分に長い文章です。\n\n```mermaid\nflowchart TD\n  a --> b\n```\n", "g", 1
        ),
    )

    missed = sorted(name for name, (problems, _note) in doctored.items() if not problems)
    assert not missed, f"a checker accepted a doctored input: {missed}"


def test_selfcheck_the_hook_checker_notices_a_wrong_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The readability checker is not vacuous: with a hook that allowed a run's request.json it would report it."""
    import mlops_factory.agents.guard as guard  # the hook's rules live in the agent-neutral guard (G07)

    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    root = tmp_path.resolve()
    assert readability_problems(root) == []
    monkeypatch.setattr(guard, "FACTORY_READABLE", (*guard.FACTORY_READABLE, ".factory/quick/**"))
    problems = readability_problems(root)
    assert problems and any("request.json" in p for p in problems)
    assert reserved_word_problems(root) == [], (
        "an unrelated change of the allowlist does not touch the word rule"
    )


def test_selfcheck_the_marks_checker_reads_the_evidence_status(tmp_path: Path) -> None:
    (tmp_path / "tasks/evidence").mkdir(parents=True)
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "tests/unit/test_a06_quick_cli.py").write_text("64 list show report", encoding="utf-8")
    table = "| 項目 | 印 | 根拠 |\n|---|---|---|\n| 引数の検査 | ◎ | 試験（開発者向け：`tests/unit/test_a06_quick_cli.py`） |\n"
    assert any("evidence" in p for p in mark_problems(table, tmp_path))
    (tmp_path / "tasks/evidence/A06.json").write_text(json.dumps({"status": "fail"}), encoding="utf-8")
    assert any("evidence" in p for p in mark_problems(table, tmp_path))
    (tmp_path / "tasks/evidence/A06.json").write_text(json.dumps({"status": "pass"}), encoding="utf-8")
    assert mark_problems(table, tmp_path) == []
    (tmp_path / "tests/unit/test_a06_quick_cli.py").write_text("nothing", encoding="utf-8")
    assert any("do not contain" in p for p in mark_problems(table, tmp_path))


def test_selfcheck_the_pointer_and_dev_reference_checkers_use_the_real_documents() -> None:
    assert (
        reach_problems("x", "[g](quick-modeling.md)", GUIDE.parent, ROOT / "docs/user/guides/other.md") != []
    )
    assert reach_problems("x", "[g](quick-modeling.md)", GUIDE.parent, GUIDE) == []
    assert any(
        "開発者向け" in p
        for p in dev_ref_problems("[adr](../../dev/adr/0076-quick-modeling.md) を読む。\n", "g")
    )
    assert dev_ref_problems("ADR-0076 を読む（開発者向け）。\n", "g") == []
    assert dev_tag_problems("（開発者向け）だけ。\n", "g") != []


def test_selfcheck_iterables_are_not_empty() -> None:
    """The guards that read the guide are not vacuous: they find the tables and the blocks they compare."""
    for header, second in (
        ("オプション", None),
        ("課題", None),
        ("profile", None),
        ("キー", None),
        ("終了コード", None),
        ("判定", None),
        ("順", "手順"),
        ("順", "節"),
        ("項目", "印"),
        ("状態", None),
    ):
        assert table_rows(BODY, header, second), f"no table that starts with {header!r}"
    assert section_of(BODY, 8) and section_of(BODY, 2)
    assert len(code_facts()["report_sections"]) == 13
