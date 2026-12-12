"""Y43 (M19 documentation and the browser patrol): the specification and the guide say what the activity pane and the
links to MLflow and Temporal are, and the limits, and the browser checks look at them.

Y43-S1  Design 17 section 9 and the console guide section 4.10 (Japanese, canonical) and their English editions:
        (a) each part is there: the pane (what it shows, where the data comes from, "none" kept apart from "unknown",
            the refresh and what is stored), the rules common to external links (one component, loopback only, a new
            tab with noopener noreferrer, the backend's answer and its source), the MLflow links, the Temporal links
            (which kinds get none), the states in which no link is shown (stopped, stale, unreadable, unverified,
            each with its meaning), and the limits;
        (b) the limits are written the way they are: the MLflow UI and the Temporal UI have NO authentication and CAN
            write (delete runs, terminate or delete workflows), the console's read-only guarantee does not reach them,
            the address of a workflow without a run id is NOT confirmed to be the latest run's page, the server
            answers of the browser check are a stub (so no tool page was shown to open), the Japanese wording needs a
            person's review, and the document claims no result;
        (c) what the documents state of the code is what the code says: the files they name exist, the numbers
            (20 running items), the states (the literals of the backend), the record paths, the loopback address, the
            URL forms (read in `links/external.ts`) and the kinds that get a Temporal link (the views that use it);
        (d) the English editions are fresh (the digest header is the sha256 of the Japanese original, the code spans
            and links match) and carry the same limits.
        The e2e sources (`console/e2e/m19.spec.ts`, `m19checks.ts`) look at the pane and the links: every data
        attribute they read exists in the console's sources, the spec reads the three routes and never follows an
        external link, its stub is declared, it hides no check, and `factory console-e2e` runs it (its network records
        are those the check lists).

Each checker is a small pure function; the self-checks at the end feed it a document with a part removed or a limit
softened and require a problem, so that no check is vacuous. Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (prose lines and long Japanese literals)

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
JA_DESIGN = ROOT / "docs/design/17-management-console.md"
EN_DESIGN = ROOT / "docs/en/design/17-management-console.md"
JA_GUIDE = ROOT / "docs/user/guides/console.md"
EN_GUIDE = ROOT / "docs/en/user/guides/console.md"
CONSOLE = ROOT / "console"
SRC = ROOT / "src/mlops_factory"
E2E = CONSOLE / "e2e"


def _tool() -> Any:
    """scripts/dev/doc_i18n.py, the K16 checker (loaded by path: scripts/ is not a package)."""
    if "y43_doc_i18n" not in sys.modules:
        spec = importlib.util.spec_from_file_location("y43_doc_i18n", ROOT / "scripts/dev/doc_i18n.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["y43_doc_i18n"] = module
        spec.loader.exec_module(module)
    return sys.modules["y43_doc_i18n"]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def section(text: str, heading: str) -> str:
    """The part of `text` from the heading line that starts with `heading` to the next heading of the same or a higher level (empty when there is none)."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        return ""
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    end = len(lines)
    for i in range(start + 1, len(lines)):
        m = re.match(r"(#+) ", lines[i])
        if m and len(m.group(1)) <= level:
            end = i
            break
    return "\n".join(lines[start:end])


# ------------------------------------------------------------------------------------------- what each part must say

# (heading prefix, the words the part must hold). Words, not sentences: a rewording keeps them, a removed part loses them.
JA_DESIGN_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "### 9.1 ",
        (
            "`GET /api/activity/now`",
            "Temporalには問い合わせない",
            "stale",
            "unknown",
            "未測定",
            "最大20件",
            "ブラウザにもサーバにも保存しない",
            "Projectでは絞らない",
        ),
    ),
    (
        "### 9.2 ",
        (
            "components/ExternalLink.tsx",
            "links/external.ts",
            "loopback",
            '`rel="noopener noreferrer"`',
            "新しいタブ",
            "`GET /api/tracking/server`",
            "`GET /api/temporal/server`",
            "`.factory/mlflow/server.json`",
            "`.factory/temporal/server.json`",
            "サーバーを呼ばず",
            "所有の印",
        ),
    ),
    ("### 9.3 ", ("実験", "run", "登録モデルの版", "受入評価の記録はMLflowに無い", "`#/experiments/<id>`")),
    (
        "### 9.4 ",
        (
            "`/namespaces/default/workflows/<workflow id>`",
            "`pipeline-",
            "`inference-ij-",
            "quick・ケースの実行の手順・受入評価",
            "バッチjob",
            "確認済みと言わない",
        ),
    ),
    (
        "### 9.5 ",
        (
            "`running`",
            "`stopped`",
            "`stale`",
            "`unreadable`",
            "`unverified`",
            "リンクを出さない",
            "以前の答えの残り",
        ),
    ),
    (
        "### 9.6 ",
        (
            "認証が無く",
            "書き込みができる",
            "削除",
            "terminate",
            "読み取りだけ",
            "リンクの先には及ばない",
            "Temporalに問い合わせないので",
            "人の確認",
        ),
    ),
    (
        "### 9.7 ",
        (
            "`console/e2e/m19.spec.ts`",
            "`console/e2e/m19checks.ts`",
            "差し替え",
            "辿らない",
            "確認していない",
            "最新のrunの画面になること",
            "Firefox・WebKit",
            "`tasks/Y43.yaml`",
            "結果を主張しない",
        ),
    ),
)
EN_DESIGN_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "### 9.1 ",
        (
            "`GET /api/activity/now`",
            "does not ask Temporal",
            "stale",
            "unknown",
            "not measured",
            "at most 20",
            "never in the browser or on the server",
            "not filtered by Project",
        ),
    ),
    (
        "### 9.2 ",
        (
            "components/ExternalLink.tsx",
            "links/external.ts",
            "loopback",
            '`rel="noopener noreferrer"`',
            "new tab",
            "`GET /api/tracking/server`",
            "`GET /api/temporal/server`",
            "`.factory/mlflow/server.json`",
            "`.factory/temporal/server.json`",
            "does not call the server",
            "ownership marker",
        ),
    ),
    (
        "### 9.3 ",
        (
            "experiment",
            "run",
            "registered model version",
            "acceptance record is not in MLflow",
            "`#/experiments/<id>`",
        ),
    ),
    (
        "### 9.4 ",
        (
            "`/namespaces/default/workflows/<workflow id>`",
            "`pipeline-",
            "`inference-ij-",
            "Quick, case-run steps and acceptance evaluations",
            "Batch jobs",
            "does not say it is confirmed",
        ),
    ),
    (
        "### 9.5 ",
        (
            "`running`",
            "`stopped`",
            "`stale`",
            "`unreadable`",
            "`unverified`",
            "not shown",
            "An old answer is never kept",
        ),
    ),
    (
        "### 9.6 ",
        (
            "no authentication",
            "both can write",
            "delete",
            "terminate",
            "only reads",
            "does not extend beyond the link",
            "Temporal is not asked",
            "reviewed by a person",
        ),
    ),
    (
        "### 9.7 ",
        (
            "`console/e2e/m19.spec.ts`",
            "`console/e2e/m19checks.ts`",
            "stub",
            "no link is followed",
            "not been confirmed",
            "latest run",
            "Firefox and WebKit",
            "`tasks/Y43.yaml`",
            "claims no result",
        ),
    ),
)
JA_GUIDE_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "#### 実行状況の欄",
        (
            "記録に基づく",
            "Temporal には問い合わせない",
            "「無い」と「分からない」は別",
            "最大 20 件",
            "Project の選択では絞りません",
            "覚えません",
        ),
    ),
    ("#### MLflow へのリンク", ("トラッキング", "候補の学習の記録", "受入評価の記録は MLflow には無く")),
    (
        "#### Temporal へのリンク",
        (
            "パイプライン",
            "推論ジョブ",
            "quick の実行、ケースの実行の手順、受入評価、バッチ job",
            "確認していません",
        ),
    ),
    (
        "#### リンクが出ないとき",
        (
            "動いていません",
            "記録が古く",
            "記録を読めません",
            "確かめられません",
            "ループバック",
            "`uv run factory mlflow start`",
            "`uv run factory temporal start`",
        ),
    ),
    (
        "#### 必ず読む注意",
        (
            "認証なしで書き込めます",
            "削除",
            "terminate",
            "読み取りだけ",
            "は、リンクの先には及びません",
            "取り消せない",
        ),
    ),
)
EN_GUIDE_PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "#### The activity pane",
        (
            "based on records",
            "Temporal is not asked",
            '"None" and "unknown" are different',
            "At most 20",
            "not filtered by the Project",
            "not remembered",
        ),
    ),
    (
        "#### Links to MLflow",
        ("Tracking", "candidate's training record", "acceptance record is not in MLflow"),
    ),
    (
        "#### Links to Temporal",
        (
            "Pipelines",
            "asynchronous inference jobs",
            "quick runs, case-run steps, acceptance evaluations and batch jobs",
            "has not been confirmed",
        ),
    ),
    (
        "#### When no link is shown",
        (
            "It is not running",
            "stale",
            "cannot be read",
            "cannot be shown",
            "loopback",
            "`uv run factory mlflow start`",
            "`uv run factory temporal start`",
        ),
    ),
    (
        "#### Please read",
        (
            "without authentication",
            "delete",
            "terminate",
            "read only",
            "does not extend beyond the link",
            "cannot be undone",
        ),
    ),
)


def _merge(
    parts: tuple[tuple[str, tuple[str, ...]], ...], more: dict[str, tuple[str, ...]]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """`parts` with more required words per heading (a heading in `more` that `parts` lacks is an error of this file)."""
    assert set(more) <= {h for h, _ in parts}, set(more) - {h for h, _ in parts}
    return tuple((h, (*words, *more.get(h, ()))) for h, words in parts)


# The sentences a review found worth pinning: each is a limit or a correction, so deleting it must fail a test.
JA_DESIGN_PARTS = _merge(
    JA_DESIGN_PARTS,
    {
        "### 9.1 ": ("欄は実行を開始・停止・取消しない", "`final_cut`", "`results_complete`", "`stale`の行"),
        "### 9.3 ": ("存在を確かめるのはtracking runだけ", "404になりうる", "Registryには問い合わせない"),
        "### 9.5 ": (
            "環境は読めるが所有の印かHOMEが合わない",
            "LISTENしている接続が無い",
            "リンクか、その理由を出す場所には",
            "この一言も出ない",
        ),
        "### 9.7 ": (
            "見ていない画面",
            "MLflowの`/tracking`でだけ",
            "Temporalの理由は状態ごとには確かめていない",
        ),
    },
)
EN_DESIGN_PARTS = _merge(
    EN_DESIGN_PARTS,
    {
        "### 9.1 ": (
            "does not start, stop or cancel anything",
            "`final_cut`",
            "`results_complete`",
            "`stale` row",
        ),
        "### 9.3 ": (
            "Only the existence of the tracking run is checked",
            "open a 404",
            "MLflow's registry is not asked",
        ),
        "### 9.5 ": (
            "the ownership marker or HOME differs",
            "no LISTEN socket exists",
            "Wherever a link or its reason is shown",
            "this line is not shown either",
        ),
        "### 9.7 ": (
            "Screens not looked at",
            "only on the MLflow `/tracking`",
            "the Temporal reasons are not checked state by state",
        ),
    },
)
JA_GUIDE_PARTS = _merge(
    JA_GUIDE_PARTS,
    {
        "#### 実行状況の欄": ("留保つきの文",),
        "#### MLflow へのリンク": ("404",),
        "#### リンクが出ないとき": ("待ち受けている接続が無い",),
        "#### 必ず読む注意": (
            "共有の Mac や、port を外へ転送する構成では使わないでください",
            "リンクか、その理由が出る場所には",
            "どの画面にも必ず出るわけではありません",
        ),
    },
)
EN_GUIDE_PARTS = _merge(
    EN_GUIDE_PARTS,
    {
        "#### The activity pane": ("the sentence is hedged",),
        "#### Links to MLflow": ("(404)",),
        "#### When no link is shown": ("nothing is listening on the port",),
        "#### Please read": (
            "Do not use this on a shared Mac",
            "Wherever a link or its reason is shown",
            "it is not on every screen",
        ),
    },
)


def part_problems(
    text: str, top: str, parts: tuple[tuple[str, tuple[str, ...]], ...], where: str
) -> list[str]:
    """What is missing: the part `top` itself, each sub-part, and the words each must hold."""
    body = section(text, top)
    if not body:
        return [f"{where}: no part {top!r}"]
    out: list[str] = []
    for heading, words in parts:
        sub = section(body, heading)
        if not sub:
            out.append(f"{where}: no part {heading!r}")
            continue
        out += [f"{where}: {heading!r} does not say {w!r}" for w in words if w not in sub]
    return out


# ------------------------------------------------------------------------------------------- what the code says


def _constant(path: Path, name: str) -> str:
    m = re.search(rf'^{name}\s*=\s*"?([^"\n#]+?)"?\s*(?:#.*)?$', _text(path), re.M)
    assert m is not None, f"{name} is not set in {path}"
    return str(m.group(1)).strip()


def _literals(path: Path, name: str) -> set[str]:
    m = re.search(rf"^{name}\s*=\s*Literal\[(.*?)\]", _text(path), re.M | re.S)
    assert m is not None, f"{name} is not a Literal in {path}"
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def code_problems(design: str, guide: str, where: str) -> list[str]:
    """What the documents state of the code, compared with the code."""
    out: list[str] = []
    sec = section(design, "## 9 M19")
    # the files the section names exist
    for rel in re.findall(r"`((?:console|src)/[A-Za-z0-9_./-]+\.(?:tsx|ts|py))`", sec):
        if not (ROOT / rel).is_file():
            out.append(f"{where}: names {rel}, which does not exist")
    for rel in ("console/e2e/m19.spec.ts", "console/e2e/m19checks.ts"):
        if rel not in sec:
            out.append(f"{where}: does not name {rel}")
    # the number of running items listed is the backend's
    shown = _constant(SRC / "console/readmodels/activity_now.py", "RUNNING_SHOWN")
    if shown != "20" or not re.search(r"(?<!\d)20(?!\d)", section(sec, "### 9.1 ")):
        out.append(f"{where}: the number of listed running items is {shown} in the code and not 20 in 9.1")
    # the states of the table are the literals of both backends (and no other)
    states = _literals(SRC / "console/readmodels/tracking_models.py", "TrackingServerState")
    assert states == _literals(SRC / "console/readmodels/wf_models.py", "TemporalLinkState")
    table = section(sec, "### 9.5 ")
    named = set(re.findall(r"^\| `([a-z]+)` \|", table, re.M))
    if named != states:
        out.append(
            f"{where}: the states of the table {sorted(named)} are not those of the backend {sorted(states)}"
        )
    # the loopback address and the record paths
    host = _constant(SRC / "console/readmodels/tracking_server.py", "LOOPBACK_HOST")
    if f"`{host}`" not in section(sec, "### 9.2 "):
        out.append(f"{where}: 9.2 does not name the loopback address {host} the backend returns")
    for name, record in (("mlflow", "mlflow/server.json"), ("temporal", "temporal/server.json")):
        if f".factory/{record}" not in sec:
            out.append(f"{where}: does not name the {name} record .factory/{record}")
    if _constant(SRC / "console/readmodels/tracking_server.py", "RECORD_NAME") != "server.json":
        out.append(f"{where}: the record file is not server.json in the code")
    # the URL forms the section gives are the ones `external.ts` builds
    ext = _text(CONSOLE / "src/links/external.ts")
    for needle in (
        '"experiments"',
        '"runs"',
        '"models"',
        '"versions"',
        '"namespaces", "default", "workflows"',
        "pipeline-(?:",
        "inference-ij",
    ):
        if needle not in ext:
            out.append(f"{where}: external.ts no longer has {needle}, which the documents describe")
    for form in (
        "#/experiments/<id>",
        "#/runs/<run>",
        "#/models/<name>/versions/<n>",
        "/namespaces/default/workflows/<workflow id>",
    ):
        if f"`{form}`" not in sec and f"`{form}" not in sec and form not in sec:
            out.append(f"{where}: does not give the URL form {form}")
    return out


def temporal_users() -> set[str]:
    """The views that use the Temporal link component."""
    found = set()
    for path in (CONSOLE / "src/views").glob("*.tsx"):
        if path.name.endswith(".test.tsx"):
            continue
        if re.search(r'from "\.\./links/TemporalLink"', _text(path)):
            found.add(path.name)
    return found


# ------------------------------------------------------------------------------------------- the tests: documents


def test_the_design_section_says_each_part_in_japanese_and_english() -> None:
    assert part_problems(_text(JA_DESIGN), "## 9 M19", JA_DESIGN_PARTS, "design 17 (ja)") == []
    assert part_problems(_text(EN_DESIGN), "## 9 M19", EN_DESIGN_PARTS, "design 17 (en)") == []


def test_the_guide_says_the_pane_the_links_and_the_warning_in_japanese_and_english() -> None:
    assert part_problems(_text(JA_GUIDE), "### 4.10 ", JA_GUIDE_PARTS, "guide (ja)") == []
    assert part_problems(_text(EN_GUIDE), "### 4.10 ", EN_GUIDE_PARTS, "guide (en)") == []


def test_what_the_documents_state_of_the_code_is_what_the_code_says() -> None:
    assert code_problems(_text(JA_DESIGN), _text(JA_GUIDE), "ja") == []
    assert code_problems(_text(EN_DESIGN), _text(EN_GUIDE), "en") == []


def test_the_kinds_that_get_a_temporal_link_are_the_views_the_documents_name() -> None:
    # pipelines (list and detail card), tuning proposals of the experiment loop, asynchronous inference jobs, and the note of a workflow's own page
    assert temporal_users() == {"AsyncJobs.tsx", "LoopDetail.tsx", "Pipelines.tsx", "WorkflowDetail.tsx"}
    # no workflow id is recorded for these, so the documents say they get none: their views must not use it
    for name in (
        "QuickDetail.tsx",
        "Quick.tsx",
        "CaseDetail.tsx",
        "Cases.tsx",
        "Evaluations.tsx",
        "EvaluationDetail.tsx",
        "Data.tsx",
        "Inference.tsx",
    ):
        path = CONSOLE / "src/views" / name
        if path.is_file():
            assert "TemporalLink" not in _text(path), (
                f"{name} has a Temporal link, but the documents say this kind gets none"
            )
    # and the run kinds the backend knows: the workflow id shapes the link accepts are the two the documents name
    ext = _text(CONSOLE / "src/links/external.ts")
    [ids] = re.findall(r"const WORKFLOW_ID = new RegExp\(`([^`]*)`\)", ext)
    assert "pipeline-" in ids and "inference-ij" in ids
    assert not re.search(r"quick|batch|acceptance|case_run", ids)


def test_the_english_editions_are_fresh_and_have_no_problem() -> None:
    tool = _tool()
    for edition in ("docs/en/design/17-management-console.md", "docs/en/user/guides/console.md"):
        report = tool.check(edition)
        assert report.problems == [], report.problems
        assert report.state == "fresh", (
            f"{edition} is {report.state}: its digest header is not the sha256 of the Japanese original"
        )


def test_the_limits_are_written_in_every_document_and_the_documents_claim_no_result() -> None:
    for path, needles in (
        (JA_DESIGN, ("認証が無く", "書き込みができる", "リンクの先には及ばない", "結果を主張しない")),
        (
            JA_GUIDE,
            ("認証なしで書き込めます", "リンクの先には及びません", "確認していません", "結果を主張しない"),
        ),
        (
            EN_DESIGN,
            ("no authentication", "both can write", "does not extend beyond the link", "claims no result"),
        ),
        (
            EN_GUIDE,
            (
                "without authentication",
                "does not extend beyond the link",
                "has not been confirmed",
                "does not claim the result",
            ),
        ),
    ):
        text = _text(path)
        for needle in needles:
            assert needle in text, f"{path.name}: does not say {needle!r}"
    # the claims the sections must never make (an unimplemented or unrun thing said as done)
    for path in (JA_DESIGN, EN_DESIGN):
        sec = section(_text(path), "## 9 M19")
        assert not re.search(
            r"確認済みである|ブラウザの検査は通った|実行して通った|実ブラウザで確認した|passed in a real browser|was confirmed in a real browser",
            sec,
        ), path.name


# ------------------------------------------------------------------------------------------- the tests: the e2e sources

SPEC = E2E / "m19.spec.ts"
CHECKS = E2E / "m19checks.ts"
# the data attributes the e2e reads, with the console source that must still draw them
ATTRIBUTES = (
    "data-activity-pane",
    "data-pane-headline",
    "data-pane-basis",
    "data-pane-details",
    "data-pane-item",
    "data-latest",
    "data-no-detail",
    "data-external-link",
    "data-external-tool",
    "data-mlflow-links",
    "data-mlflow-server",
    "data-mlflow-write-note",
    "data-mlflow-candidate",
    "data-temporal-link-server",
    "data-temporal-write-note",
)


def e2e_problems(spec: str, checks: str, sources: str) -> list[str]:
    out: list[str] = []
    for attribute in ATTRIBUTES:
        if attribute not in spec + checks:
            out.append(f"the e2e does not look at {attribute}")
        if f"{attribute}" not in sources:
            out.append(f"the console no longer draws {attribute}, which the e2e reads")
    for route in ("/api/activity/now", "/api/tracking/server", "/api/temporal/server"):
        if route not in spec:
            out.append(f"the spec does not read {route}")
    for fn in ("paneProblems", "externalLinkProblems", "openLinks", "missingReasons"):
        if f"export async function {fn}" not in checks:
            out.append(f"m19checks.ts has no {fn}")
        if fn in ("paneProblems", "externalLinkProblems") and spec.count(f"await {fn}(") < 4:
            out.append(f"the spec uses {fn} fewer than 4 times")
    if "STUBS" not in spec or "does NOT show that either tool's own page opens" not in spec:
        out.append("the spec does not declare that its server answers are a stub")
    if re.search(r"\.(skip|fixme|fail|only)\(|test\.slow\(|retries", spec + checks):
        out.append("a check is hidden (skip, fixme, fail, only, slow or retries)")
    follows = [line for line in spec.split("\n") if "data-external" in line and ".click(" in line]
    if follows:
        out.append("the spec follows an external link (it must not: nothing outside the console is opened)")
    if re.search(r"count\(\)\)\s*(?:===|>)\s*0\)?\s*return|\.includes\(new URL\(", spec):
        out.append("the spec skips a check silently, or compares an origin by substring")
    if "new URL(u).origin !== origin" not in spec:
        out.append("the spec does not compare the origin of each request exactly")
    if "(self)" not in spec:
        out.append("the spec has no self-check that the checks fail on broken pages")
    for state in ("stopped", "stale", "unreadable", "unverified"):
        if f'"{state}"' not in spec:
            out.append(f"the spec does not try the state {state}")
    if "evil.example" not in spec:
        out.append("the spec does not try a base that is not the loopback")
    return out


def _console_sources() -> str:
    parts = []
    for path in (CONSOLE / "src").rglob("*.tsx"):
        if not path.name.endswith(".test.tsx"):
            parts.append(_text(path))
    return "\n".join(parts)


def test_the_browser_patrol_looks_at_the_pane_and_the_links() -> None:
    assert e2e_problems(_text(SPEC), _text(CHECKS), _console_sources()) == []


def test_the_spec_is_run_by_the_check_and_its_network_records_are_listed() -> None:
    from mlops_factory.console import e2echeck

    assert "m19.spec.ts" in e2echeck.SPECS, (
        "factory console-e2e would never run the M19 spec (a shared-file edit: e2echeck.SPECS)"
    )
    saved = tuple(re.findall(r'seen\.save\("([^"]+)"\)', _text(SPEC)))
    assert saved, "the spec saves no network record"
    assert saved == e2echeck.NET_LABELS["m19.spec.ts"], (
        "the network records the spec saves are not those the check lists"
    )
    on_disk = {p.name for p in E2E.glob("*.spec.ts")}
    assert on_disk == set(e2echeck.SPECS)


# ------------------------------------------------------------------------------------------- self-checks


def _drop(text: str, heading: str) -> str:
    body = section(text, heading)
    assert body, f"the self-check needs {heading!r}"
    return text.replace(body, "")


def test_the_part_check_fails_on_a_removed_part_a_softened_limit_and_a_missing_section() -> None:
    ja = _text(JA_DESIGN)
    assert part_problems(_drop(ja, "### 9.6 "), "## 9 M19", JA_DESIGN_PARTS, "x")
    assert part_problems(_drop(ja, "### 9.5 "), "## 9 M19", JA_DESIGN_PARTS, "x")
    assert part_problems(
        ja.replace("書き込みができる", "書き込みを制限している"), "## 9 M19", JA_DESIGN_PARTS, "x"
    )
    assert part_problems(ja.replace("## 9 M19", "## 9 M18"), "## 9 M19", JA_DESIGN_PARTS, "x")
    en = _text(EN_DESIGN)
    assert part_problems(en.replace("both can write", "both are read-only"), "## 9 M19", EN_DESIGN_PARTS, "x")
    assert part_problems(
        en.replace("does not extend beyond the link", "extends to the link"), "## 9 M19", EN_DESIGN_PARTS, "x"
    )
    guide = _text(JA_GUIDE)
    assert part_problems(
        guide.replace("認証なしで書き込めます", "保護されています"), "### 4.10 ", JA_GUIDE_PARTS, "x"
    )
    assert part_problems(_drop(guide, "#### Temporal へのリンク"), "### 4.10 ", JA_GUIDE_PARTS, "x")
    eng = _text(EN_GUIDE)
    assert part_problems(_drop(eng, "#### Please read"), "### 4.10 ", EN_GUIDE_PARTS, "x")


def test_the_code_check_fails_on_a_state_a_number_and_a_file_that_the_code_does_not_have() -> None:
    design = _text(JA_DESIGN)
    assert code_problems(design.replace("| `unverified` |", "| `unknown_state` |"), _text(JA_GUIDE), "x")
    assert code_problems(design.replace("最大20件", "最大50件"), _text(JA_GUIDE), "x")
    assert code_problems(
        design.replace(
            "`console/src/components/ExternalLink.tsx`", "`console/src/components/NoSuchLink.tsx`"
        ),
        _text(JA_GUIDE),
        "x",
    )
    assert code_problems(
        design.replace(".factory/mlflow/server.json", ".factory/mlflow/other.json"), _text(JA_GUIDE), "x"
    )


def test_the_e2e_check_fails_on_a_blind_a_hidden_and_a_link_following_spec() -> None:
    spec, checks, sources = _text(SPEC), _text(CHECKS), _console_sources()
    assert e2e_problems(spec, checks, sources) == []
    assert e2e_problems(
        spec.replace("data-activity-pane", "data-gone"),
        checks.replace("data-activity-pane", "data-gone"),
        sources,
    )
    assert e2e_problems(spec, checks, sources.replace("data-pane-item", "data-other"))
    assert e2e_problems(spec.replace("/api/temporal/server", "/api/other"), checks, sources)
    assert e2e_problems(spec.replace("STUBS", "uses"), checks, sources)
    assert e2e_problems(spec + "\ntest.skip(true);", checks, sources) or e2e_problems(
        spec + "\ntest.fixme();", checks, sources
    )
    assert e2e_problems(
        spec + "\nawait page.locator(\"a[data-external-link='open']\").first().click();", checks, sources
    )
    assert e2e_problems(spec.replace('"unverified"', '"x"'), checks, sources)
    assert e2e_problems(spec.replace("evil.example", "x.example"), checks, sources)
    assert e2e_problems(spec.replace("(self)", "(check)"), checks, sources)
    assert e2e_problems(spec + "\nif ((await link.count()) === 0) return;", checks, sources)
    assert e2e_problems(spec + "\nu.includes(new URL(page.url()).origin)", checks, sources)
    assert e2e_problems(spec.replace("new URL(u).origin !== origin", "u.startsWith(origin)"), checks, sources)
    assert e2e_problems(
        spec, checks.replace("export async function paneProblems", "async function paneProblems"), sources
    )
    # the Temporal-user check: a view that was not meant to use the component is found
    assert temporal_users() != set() and "QuickDetail.tsx" not in temporal_users()


@pytest.mark.parametrize(
    "heading", ["### 9.1 ", "### 9.2 ", "### 9.3 ", "### 9.4 ", "### 9.5 ", "### 9.6 ", "### 9.7 "]
)
def test_every_part_of_the_design_section_is_a_part_the_check_requires(heading: str) -> None:
    ja, en = _text(JA_DESIGN), _text(EN_DESIGN)
    for text, parts in ((ja, JA_DESIGN_PARTS), (en, EN_DESIGN_PARTS)):
        assert heading in {h for h, _ in parts}
        assert section(text, heading)
        assert part_problems(_drop(text, heading), "## 9 M19", parts, "x")
