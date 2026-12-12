"""The final verification report as Markdown (Q04).

Design (what the implementation is, from the coverage table and the cards) and measurement (what was
observed on the Mac: Q03's load and reproduction measurements, Q01's fault tests, Q02's isolation, the
per-case runs, the Claude spend) are kept in separate parts. A part with no evidence says `NOT_RUN`
(not run); it is never filled in. The report is not rendered at all when a mandatory limit is missing,
or when a coverage row claims more than its task checks support.

Evidence files of Q01-Q03 are JSON. Their format is theirs; this renderer shows the file's name and
SHA-256 and the scalar facts in it (numbers, booleans and short strings under identifier-shaped keys),
never a table it has not read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.report.cards import CaseCards
from mlops_factory.report.casedriver import CaseRun
from mlops_factory.report.coverage import CoverageReport
from mlops_factory.report.limits import MANDATORY_LIMITS, Limit, missing_in_text, require_limits

NOT_RUN = "**未実施**"
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]{0,47}$")
MAX_FACTS = 40
MAX_DEPTH = 4
MAX_STR = 80


class ReportRefused(ValueError):
    """The report would overstate or omit something it must state; nothing is rendered."""


@dataclass(frozen=True)
class EvidenceFile:
    title: str
    path: Path | None  # where the evidence is expected; None or absent file = not run
    produced_by: str  # the task that produces it


@dataclass
class ReportInputs:
    coverage: CoverageReport
    limits: Sequence[Limit] = MANDATORY_LIMITS
    cards: Mapping[str, CaseCards] = field(default_factory=dict)
    case_runs: Mapping[str, CaseRun] = field(default_factory=dict)
    measurements: EvidenceFile = EvidenceFile("負荷・資源・再現性の実測", None, "Q03")
    fault_tests: EvidenceFile = EvidenceFile("故障試験（crashと整合性）", None, "Q01")
    isolation: EvidenceFile = EvidenceFile("隔離・セキュリティ検査", None, "Q02")
    spend: Mapping[str, Any] | None = None
    environment: Mapping[str, str] = field(default_factory=dict)


# ----------------------------------------------------------------------------- evidence files


def _facts(value: Any, prefix: str, out: list[tuple[str, str]], depth: int) -> None:
    if len(out) >= MAX_FACTS or depth > MAX_DEPTH:
        return
    if isinstance(value, Mapping):
        for k in sorted(value, key=str):
            if _KEY.match(str(k)):
                _facts(value[k], f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(value, bool | int | float):
        out.append((prefix, repr(value)))
    elif isinstance(value, str) and len(value) <= MAX_STR and "\n" not in value:
        out.append((prefix, f"`{value.replace('`', '')}`"))


def evidence_section(ev: EvidenceFile, root: Path | None = None) -> list[str]:
    lines = [f"### {ev.title}（{ev.produced_by}）", ""]
    if ev.path is None or not ev.path.is_file():
        where = f"（期待する場所：`{ev.path}`）" if ev.path else ""
        return [*lines, f"{NOT_RUN}：証拠がない{where}。この節の内容は未確認である。"]
    data = ev.path.read_bytes()
    try:
        doc = json.loads(data)
    except ValueError:
        return [*lines, f"{NOT_RUN}：証拠を読めない（JSONではない）：`{ev.path.name}`。"]
    shown = ev.path.relative_to(root) if root and ev.path.is_relative_to(root) else ev.path
    lines += [f"証拠：`{shown}`（`{digest_bytes(data)}`）。値は証拠のscalarをそのまま写したもの。", ""]
    facts: list[tuple[str, str]] = []
    _facts(doc, "", facts, 0)
    if not facts:
        return [*lines, f"{NOT_RUN}：証拠にscalarの値がない。"]
    lines += ["| 項目 | 値 |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in facts]
    if len(facts) >= MAX_FACTS:
        lines.append(f"\n（先頭{MAX_FACTS}件。全体は証拠を参照）")
    return lines


# ----------------------------------------------------------------------------- sections


def _cards_section(inputs: ReportInputs) -> list[str]:
    lines = ["| case | 採否の結論 | Model Card | Data Card |", "|---|---|---|---|"]
    for case in CASES:
        c = inputs.cards.get(case)
        if c is None:
            lines.append(f"| {case} | {NOT_RUN} | — | — |")
        else:
            lines.append(f"| {case} | `{c.outcome.decision}` | `{c.model_card}` | `{c.data_card}` |")
    return lines


def _dash(value: object) -> str:
    return "—" if value is None else str(value)


def _runs_section(inputs: ReportInputs) -> list[str]:
    lines: list[str] = []
    for case in CASES:
        run = inputs.case_runs.get(case)
        lines += [f"#### {case}", ""]
        if run is None:
            lines += [f"{NOT_RUN}：縦断の実行記録がない。", ""]
            continue
        lines += [
            f"状態：**{run.state}**" + (f"（{run.reason}）" if run.reason else ""),
            "",
            "| step | 状態 | 試行 | exit | 秒 | RSS MiB | 出力のdigest |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in run.steps:
            cells = [
                s.step,
                s.state,
                str(s.attempts),
                _dash(s.exit_code),
                _dash(s.duration_seconds),
                _dash(s.peak_rss_mib),
                f"`{s.output_digest}`" if s.output_digest else "—",
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def _spend_section(spend: Mapping[str, Any] | None) -> list[str]:
    if spend is None:
        return [f"{NOT_RUN}：実Claudeのloopの費用記録がない。"]
    lines = [
        f"- 上限（見積り）：{spend.get('cap_usd_estimated')} USD、"
        f"予約または使用：{spend.get('held_or_used_usd_estimated')} USD、"
        f"上限内：**{spend.get('within_cap')}**",
        f"- 費用が不明の記録：{spend.get('unknown_cost') or 'なし'}",
        f"- {spend.get('note', '')}",
    ]
    runs = spend.get("runs") or []
    if not runs:
        lines.append(f"- 実行の記録：{NOT_RUN}（実Claudeのloopは記録されていない）")
    else:
        lines += ["", "| label | model | 実行の参照 | 使用（見積り USD） |", "|---|---|---|---|"]
        for r in runs:
            lines.append(
                f"| `{r.get('label')}` | `{r.get('model')}` | `{r.get('run_ref')}` | "
                f"{r.get('used_usd_estimated')} |"
            )
    return lines


def render_report(inputs: ReportInputs, *, root: Path | None = None) -> str:
    """The report text. Raises `ReportRefused` if a mandatory limit is missing or a row overstates."""
    from mlops_factory.report.limits import LimitsMissing

    try:
        require_limits(inputs.limits)
    except LimitsMissing as exc:
        raise ReportRefused(str(exc)) from exc
    bad = inputs.coverage.inconsistencies()
    if bad:
        raise ReportRefused("coverage rows claim more than their evidence: " + "; ".join(bad[:5]))
    cov = inputs.coverage
    open_rows = [r for r in cov.rows if r.status not in ("verified", "out_of_scope")]
    lines = [
        "# 検証報告",
        "",
        "> 設計（実装の事実）と実測を分ける。証拠が無い節は「未実施」と書く。生成物であり手で編集しない。",
        "",
    ]
    for k, v in inputs.environment.items():
        lines.append(f"- {k}：`{v}`")
    lines += [
        "",
        "## 1. 設計：実装の事実",
        "",
        "### 1.1 要求の充足状況（coverage）",
        "",
        "行がverifiedになるのは、taskがdoneで、`tasks/evidence/<ID>.json`が有効で、証拠のsource digestが"
        "現在のsourceと一致し、人の判断待ちが無いときだけである。",
        "",
        cov.markdown(),
        (
            "**この報告は全要求の完了を示さない**：verified以外の行が"
            f"{len(open_rows)}件ある（理由は表のとおり）。"
            if open_rows
            else "すべての要求がverifiedである（限界として明記したものを除く）。"
        ),
        "",
        "### 1.2 Model Card・Data Card",
        "",
        *_cards_section(inputs),
        "",
        "## 2. 実測",
        "",
        "### 2.1 caseごとの縦断（setup → doctor → fetch → check → demo → acceptance）",
        "",
        *_runs_section(inputs),
        *evidence_section(inputs.measurements, root),
        "",
        *evidence_section(inputs.fault_tests, root),
        "",
        *evidence_section(inputs.isolation, root),
        "",
        "### 2.5 実Claudeの費用",
        "",
        *_spend_section(inputs.spend),
        "",
        "## 3. 未達・未実施・人の判断待ち",
        "",
    ]
    if not open_rows:
        lines.append("なし（coverage表の範囲）。")
    for r in open_rows:
        lines.append(f"- **{r.status}** {r.requirement}：" + "；".join(r.reasons))
    lines += ["", "## 4. 限界（この検証から保証しないこと）", ""]
    lines += [f"- {x.text}" for x in inputs.limits]
    text = "\n".join(lines) + "\n"
    absent = missing_in_text(text)
    if absent:  # defence in depth: the section above is built from inputs.limits
        raise ReportRefused(f"the rendered report lacks mandatory limits: {', '.join(absent)}")
    return text
