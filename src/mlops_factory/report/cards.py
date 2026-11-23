"""Model Cards and Data Cards of the six cases, generated from evidence (Q04).

The Model Card is R02's card (`lineage.model_card`: metrics from the tracking run and the evaluation
report, counts from the manifests) followed by the outcome section written here: what the evaluation
decided, stated plainly, including the ordinary results of "no improvement", "inconclusive" and "keep
the current model", and the limits that bear on the case. The Data Card comes from the data contract,
the split manifest chain and the EDA profile.

No raw data reaches a card. The inputs are manifests, contracts, reports and EDA aggregates; a stored
EDA profile is read through a whitelist (integer, float and boolean values under identifier-shaped keys
of the train/dev sections), so a text, a row or a label that a profile should not hold is not copied.
Every number in a table is copied from the evidence it names.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory.contracts.manifests import EvaluationReport, MetricResult
from mlops_factory.lineage.docs import LineageError
from mlops_factory.lineage.model_card import CardEvidence, code, num, opt, render_model_card
from mlops_factory.paths import FactoryPaths
from mlops_factory.report.limits import card_limits

EDA_SPLITS = ("train", "dev")
_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
GENERATOR = "mlops_factory.report.cards"


class ReportCardError(LineageError):
    """The evidence cannot be turned into a card without risking a leak or an overstatement."""


@dataclass(frozen=True)
class Outcome:
    decision: str  # candidate_passed | rejected_keep_current | inconclusive_keep_current | not_evaluated
    statement: str


def outcome_of(evaluation: EvaluationReport | None) -> Outcome:
    """What the evaluation allows: a pass is not a release; anything else keeps the current model."""
    if evaluation is None:
        return Outcome(
            "not_evaluated",
            "**未実施**：この候補の受入評価がない。候補は昇格せず、現状維持（現行のモデルまたは基準を使い続ける）。",
        )
    if evaluation.verdict == "pass":
        return Outcome(
            "candidate_passed",
            "候補は受入評価を通過した。これは配備の許可ではない：配備には人のrelease permitが別に必要で、"
            "permitが無い間は現状維持である。",
        )
    if evaluation.verdict == "fail":
        return Outcome(
            "rejected_keep_current",
            "候補は受入評価で採用基準を満たさなかった（性能が上がらなかった場合を含む）。**現状維持**とし、"
            "候補は昇格しない。これは正常な結果であり、棄却の理由は下の評価の理由に記録されている。",
        )
    return Outcome(
        "inconclusive_keep_current",
        "受入評価は**判定保留（inconclusive）**：証拠が足りず、候補が良いとも悪いとも言えない。"
        "**現状維持**とし、候補は昇格しない。",
    )


def _primary(metrics: list[MetricResult], name: str) -> MetricResult | None:
    return next((m for m in metrics if m.name == name), None)


def decision_section(ev: CardEvidence) -> list[str]:
    e = ev.evaluation
    out = outcome_of(e)
    lines = ["## 採否と現状（Q04）", "", f"- 結論：`{out.decision}`", f"- {out.statement}"]
    if ev.search is not None:  # N03: a searched candidate's dev values are never the outcome
        proven = ev.search_link is not None and ev.search_link.basis == "run"
        who = (
            f"この候補はパラメータ探索（loop {code(ev.search.loop)}）で選ばれた。"
            if proven
            else f"この候補はパラメータ探索（loop {code(ev.search.loop)}）の産物かもしれない"
            "（結び付けは証明されていない）。"
        )
        lines.append(
            f"- 探索：{who}{ev.search.optimism_ja}。devの値を成果として単独で報告しない。"
            "効果は受入評価の結果だけで判断する。"
        )
        lines.append(
            "- 探索の回数とholdoutの使用回数は別の数であり、"
            "上の「Parameter search」と「Acceptance evaluation」に別々に載る。"
        )
    elif ev.search_link is not None and ev.search_link.basis == "not_tied":
        lines.append(
            "- 探索：この依頼には探索があるが、この候補を探索に結び付けられない"
            "（この候補はその探索の産物ではないかもしれない）。devの値は楽観的かもしれない。"
            "上の「Parameter search」に理由がある。"
        )
    if e is None:
        return lines
    lines += [
        f"- 評価報告：{code(e.content_digest())}（候補 {code(e.candidate)}）",
        f"- 判定：**{e.verdict}**、隔離：`{e.isolation}`",
    ]
    pm = ev.business.primary_metric
    m = _primary(e.metrics, pm.name)
    if m is None:
        lines.append(f"- 主指標 `{pm.name}`：評価報告に**値がない**（unknown）。")
    else:
        lines += [
            "",
            "| 主指標 | 値 | CI low | CI high | n |",
            "|---|---|---|---|---|",
            f"| {code(m.name)} ({pm.direction}) | {opt(m.value)} | {opt(m.ci_low)} | "
            f"{opt(m.ci_high)} | {num(m.n)} |",
        ]
    lines += ["", "評価の理由（評価報告から）：", ""] + [f"- {r}" for r in e.reasons]
    return lines


def limits_section(case: str) -> list[str]:
    return ["## 既知の限界（この検証で確認できないこと）", ""] + [f"- {x.text}" for x in card_limits(case)]


def render_case_model_card(ev: CardEvidence) -> str:
    base = render_model_card(ev).rstrip("\n")
    extra = "\n".join([*decision_section(ev), "", *limits_section(ev.candidate.case)])
    return f"{base}\n\n{extra}\n"


# ----------------------------------------------------------------------------- data card


def eda_aggregates(profile: Mapping[str, Any]) -> dict[str, dict[str, int | float | bool]]:
    """The numeric facts of a stored EDA profile (train/dev only), under identifier-shaped keys."""
    sections = profile.get("sections")
    if not isinstance(sections, Mapping):
        raise ReportCardError("EDA profile has no sections")
    if "acceptance" in sections or "acceptance" in (profile.get("splits") or []):
        raise ReportCardError("EDA profile covers the acceptance split; refusing to use it")
    out: dict[str, dict[str, int | float | bool]] = {}
    for split, sec in sections.items():
        if split not in EDA_SPLITS or not isinstance(sec, Mapping):
            continue
        facts: dict[str, int | float | bool] = {}
        for k, v in sec.items():
            if _KEY.match(str(k)) and isinstance(v, bool | int | float):
                facts[str(k)] = v
        prof = sec.get("profile")
        if isinstance(prof, Mapping):
            for k in ("rows", "duplicate_rows"):
                if isinstance(prof.get(k), int) and not isinstance(prof.get(k), bool):
                    facts[k] = prof[k]
            cols = prof.get("columns")
            if isinstance(cols, Mapping):
                missing = [c.get("missing") for c in cols.values() if isinstance(c, Mapping)]
                counts = [x for x in missing if isinstance(x, int) and not isinstance(x, bool)]
                if len(counts) == len(missing):
                    facts["missing_cells"] = sum(counts)
        out[str(split)] = facts
    return out


def render_data_card(ev: CardEvidence, eda: Mapping[str, Any] | None) -> str:
    c, d, split = ev.candidate, ev.data, ev.split
    lines = [
        f"# Data Card: {c.case}",
        "",
        f"> Generated by `{GENERATOR}` from the data contract, the manifests and the EDA aggregates.",
        "> It holds no row, text, image or label; every number is copied from the evidence it names.",
        "",
        "## Identity",
        "",
        "| item | value |",
        "|---|---|",
        f"| split manifest | {code(split.content_digest())} |",
        f"| candidate | {code(ev.digest)} |",
        f"| data contract | {code(d.content_digest())} |",
        f"| row id column | {code(d.row_id)} |",
        f"| label | {code(d.label.column)} ({d.label.source}) |",
        "",
        "## Sources and rights",
        "",
        "| dataset | kind | license | rows | manifest |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {code(m.asset_id)} | {m.kind} | {code(m.source.license)} | {num(m.row_count)} | "
        f"{code(m.content_digest())} |"
        for m in (*ev.roots, split)
    ]
    lines += [
        "",
        f"- Rights: {d.rights.license}; redistribution: {d.rights.redistribution}; "
        f"personal data: {d.rights.personal_data}.",
        "",
        "## Split",
        "",
    ]
    if split.split_counts:
        lines += ["| split | rows |", "|---|---|"]
        lines += [f"| {code(k)} | {num(v)} |" for k, v in sorted(split.split_counts.items())]
    else:
        lines.append("**unknown**: the split manifest records no counts.")
    if split.exclusions:
        lines += ["", "| exclusion reason | rows |", "|---|---|"]
        lines += [f"| {code(x.reason)} | {num(x.count)} |" for x in split.exclusions]
    forbidden = [x for x in d.columns if x.role == "forbidden"]
    lines += ["", "## Columns the model must not use", ""]
    lines += [f"- {code(x.name)}: {x.reason}" for x in forbidden] or ["- none declared"]
    lines += ["", "## Time and labels", ""]
    lines += [
        f"- Availability: {d.time.available_at_rule} (source timezone: {d.time.source_timezone})",
        "- Labels that have not arrived are never treated as negatives.",
    ]
    lines += ["", "## EDA (train/dev aggregates)", ""]
    if eda is None:
        lines.append("**未実施**：EDAのprofileがない（`factory data eda`）。")
    else:
        agg = eda_aggregates(eda)
        if not agg:
            lines.append("**未実施**：EDAのprofileにtrain/devの集計がない。")
        for sp, facts in sorted(agg.items()):
            lines += ["", f"{code(sp)}:", "", "| statistic | value |", "|---|---|"]
            lines += [f"| {code(k)} | {num(v)} |" for k, v in sorted(facts.items())]
    lines += ["", "## Known limits of the data", ""]
    lines += [f"- {x}" for x in d.known_limits] or ["- **unknown**: the data contract lists no known limits"]
    lines += [f"- {x.text}" for x in card_limits(c.case)]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- writing


@dataclass(frozen=True)
class CaseCards:
    case: str
    model_card: Path
    data_card: Path
    outcome: Outcome


def load_eda(paths: FactoryPaths, case: str) -> dict[str, Any] | None:
    p = paths.reports / "eda" / case / "profile.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportCardError(f"{p}: EDA profile is unreadable: {exc}") from exc
    if not isinstance(data, dict):
        raise ReportCardError(f"{p}: EDA profile is not an object")
    return data


def write_case_cards(paths: FactoryPaths, ev: CardEvidence, out_dir: Path) -> CaseCards:
    """Render both cards of a case into `out_dir/<case>/` (replaced atomically; never hand-edited)."""
    case = ev.candidate.case
    model = render_case_model_card(ev)
    data = render_data_card(ev, load_eda(paths, case))
    target = out_dir / case
    target.mkdir(parents=True, exist_ok=True)
    files = {"model-card.md": model, "data-card.md": data}
    for name, text in files.items():
        tmp = target / f".{name}.partial"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target / name)
    return CaseCards(case, target / "model-card.md", target / "data-card.md", outcome_of(ev.evaluation))


def find_evaluation(paths: FactoryPaths, candidate: str) -> EvaluationReport | None:
    """The newest evaluation report of `candidate` in the lineage store, or None (not evaluated)."""
    from mlops_factory.lineage.docs import DocStore

    found = [d for _, d in DocStore.for_paths(paths).iter() if isinstance(d, EvaluationReport)]
    mine = sorted((d for d in found if d.candidate == candidate), key=lambda d: d.created_at)
    return mine[-1] if mine else None
