"""The report of a Quick modeling run (design 18 section 9; task A05).

ONE in-memory report model is built from the stored step results (`build_report`), and the three files are
rendered from it, so that they carry the same content:

- `report.md`      the model as Markdown (`render_markdown`);
- `report.html`    the model as HTML (`render_html`): every string goes through `html.escape`, there is no
                   script and no external resource (a Content-Security-Policy allows only the same
                   directory's images and the inline style), no template engine;
- `summary.json`   the model itself plus the raw numbers (`render_summary`): sorted keys, `allow_nan=False`.

The report is a function of the stored results alone: nothing in it is a clock reading or a random value,
so the same results give the same bytes (the date shown is the date in the run id). The files and the
figures (`charts.py`) are written atomically below `.factory/reports/quick/<run id>/`, the figures first and
`summary.json` last (`write_report`). `quick report <run id>` calls it again: it is idempotent.

What is in it. Aggregates only: counts, rates, metrics, intervals, reason codes, digests, safe column names
(`^[A-Za-z0-9_.\\- ]{1,80}$`, else `col_<k>`: the stored results already hold only these), and the target's
class labels with their counts under the design's conditions (at most 20 classes, 40 characters, the label
pattern, else `class_<k>`). Never a feature value, a category name, an id, a row. The text is Japanese (the
design's wording) with the metric and the code names as they are. Every number shown is rounded to four
decimals; `summary.json` keeps the stored values.

What it says. The conclusion is a description of this one dev sample against the baselines: it never says
pass, fail, deployable or causal as a claim. The searched (valid) values are marked optimistic; the test
split was used once; the importance is a diagnostic of the search-stage model.
"""

from __future__ import annotations

import html
import json
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_bytes
from mlops_factory.quick import charts
from mlops_factory.quick.asset import AssetProvenance
from mlops_factory.quick.errors import SAFE_LABEL_RE, SAFE_NAME_RE, QuickError, Reason
from mlops_factory.quick.final import SMALL_SAMPLE_CAUTION_N
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.manifest import RunStore, atomic_write_bytes
from mlops_factory.quick.metrics import MIN_MINORITY, MIN_TEST_ROWS
from mlops_factory.quick.request import QuickRequest, default_metric
from mlops_factory.quick.results import (
    BaselineResult,
    FeatureResult,
    FinalResult,
    IntakeResult,
    PairedDifference,
    ProfileResult,
    ReportResult,
    ScreenResult,
    SplitResult,
    StepWarning,
    TuneResult,
)
from mlops_factory.quick.text_embed import TextEmbeddingProvenance

SCHEMA = "factory.quick.report/v1"
REPORT_FILES: tuple[str, ...] = ("report.md", "report.html", "summary.json")
MAX_LISTED_COLUMNS = 50
MAX_LISTED_IMPORTANCES = 20
MAX_TABLE_CLASSES = 20  # a confusion matrix of more classes stays in summary.json only
FEW_TRIALS_PER_FAMILY = 10  # fewer than this per family is close to a random search (design 18 section 7.2)

__all__ = [
    "REPORT_FILES",
    "SCHEMA",
    "ReportInputs",
    "build_report",
    "load_report_inputs",
    "render_html",
    "render_markdown",
    "render_summary",
    "write_report",
]


# ------------------------------------------------------------------------------------------ the inputs


@dataclass(frozen=True)
class ReportInputs:
    """The stored results a report is built from (and `record.record_run` reads). Nothing else is read."""

    run_id: str
    request: QuickRequest
    libraries: Mapping[str, str]
    intake: IntakeResult
    profile: ProfileResult
    split: SplitResult
    screen: ScreenResult
    features: FeatureResult
    baseline: BaselineResult
    tune: TuneResult
    final: FinalResult
    asset: AssetProvenance | None = None  # D06: the registered source of an `--asset` run (None for `--data`)
    # D07: the encoder and the plugin of a `--text-column` run (None without one)
    text_embedding: TextEmbeddingProvenance | None = None


def load_report_inputs(store: RunStore) -> ReportInputs:
    """The verified results of a run's store (each step against the digest in the manifest). A step that is
    not done is `internal_error` (`why=step_not_done`): the report needs every step up to `final`."""
    manifest = store.read_manifest()
    loaded: dict[str, Any] = {}
    for name, kind in (
        ("intake", IntakeResult),
        ("profile", ProfileResult),
        ("split", SplitResult),
        ("screen", ScreenResult),
        ("features", FeatureResult),
        ("baseline", BaselineResult),
        ("tune", TuneResult),
        ("final", FinalResult),
    ):
        state = manifest.steps[name]
        if state.state != "done" or state.result_digest is None:
            raise QuickError(Reason.internal_error, step=name, why="step_not_done")
        result = store.read_step(name, state.result_digest)
        if not isinstance(result, kind):
            raise QuickError(Reason.run_corrupt, step=name, why="wrong_type")
        loaded[name] = result
    return ReportInputs(
        run_id=manifest.run_id,
        request=store.read_request(),
        libraries=dict(manifest.libraries),
        asset=manifest.asset,
        text_embedding=manifest.text_embedding,
        **loaded,
    )


# ------------------------------------------------------------------------------------------ wording

VERDICT_JA: dict[str, str] = {
    "better": "ベースラインより良いことが示唆される",
    "worse": "ベースラインより悪い",
    "no_detectable_difference": "差は検出できない",
    "inconclusive": "標本が少なく判定できない",
}
STRATEGY_JA: dict[str, str] = {
    "time": "時間順",
    "group": "グループ",
    "stratified": "層化",
    "random": "無作為",
}
TASK_JA: dict[str, str] = {
    "binary": "二値分類",
    "multiclass": "多クラス分類",
    "regression": "回帰",
}
EXCLUSION_JA: dict[str, str] = {
    "user_excluded": "--exclude で指定された",
    "split_key": "時間列・グループ列（分割に使うため）",
    "high_missing": "欠損が60%を超える",
    "constant": "欠損を除いた異なる値が1以下",
    "id_like": "ID様の列",
    "text_like": "文章様の列",
    "datetime_unparsed": "日時らしいが日時として解釈できない",
    "target_reproduction": "目的変数と同一・単調・完全に決める（train で検査）",
}
WARNING_JA: dict[str, str] = {
    "leak_suspect": "1列の浅い木で指標が高すぎる列がある（列は残している）",
    "class_imbalance": "少数クラスの比が5%未満",
    "small_data": "行が200未満",
    "duplicate_rows": "特徴量と目的変数が完全に同じ行の比が1%以上",
    "numeric_as_class": "数値だが分類として扱った",
    "many_missing": "欠損が30%を超える列がある",
    "screen_time_cut": "screen の時間の上限で、残りの列の検査を打ち切った",
    "booster_unavailable": "ブースター族を使えず、候補から外した",
    "family_unavailable": "使えない族（plugin など）があり、候補から外した",
    "family_skipped_budget": "trial 数が族の数より少なく、後ろの族を探索しなかった",
    "trial_failed": "失敗した trial がある",
    "family_failed": "ある族の trial がすべて失敗し、その族を除いた",
    "no_trials_completed": "時間が尽きて完了した trial が無く、linear ベースラインを最終にした",
}
SKIPPED_CHART_JA: dict[str, str] = {
    "test_value_undefined": "test の値が未定義のため、図を省略した",
    "no_valid_trial_value": "valid の値を持つ trial が無いため、図を省略した",
    "no_importance": "重要度が未定義のため、図を省略した",
    "no_data": "データが未定義のため、図を省略した",
}
CHART_CAPTION_JA: dict[str, str] = {
    "baseline_vs_final": (
        "図：ベースラインと最終モデルの test の主指標（最終モデルの95%区間つき。未定義の値は描かない）"
    ),
    "search_progress": "図：探索の推移（valid の主指標。楽観的な値）",
    "feature_importance": "図：元の列ごとの重要度（探索の段階のモデル・train だけ。診断であり因果ではない）",
    "class_precision_recall": "図：クラスごとの precision と recall（test。未定義は n/a）",
    "confusion_matrix": "図：混同行列（test。件数）",
    "residual_quantiles": "図：残差の分位点（test。y − 予測）",
}
LIMITATIONS_JA: tuple[str, ...] = (
    "dev の評価だけで、受入評価ではない。",
    "配備・permit の根拠ではない。",
    "探索の値は楽観的（optimistic）である。",
    "test は1回だけ使った。",
    "実データでの有効性・因果・本番の性能を示さない。",
    "1つの標本の結果である。",
)
LIMITATION_NOTES_JA: tuple[str, ...] = (
    "分割の偶然に左右される。反復の hold-out は行っていない。",
    "選んだ調整済みのモデルと、調整しない linear の比較は、調整の差を含む。",
    "時系列の特性（季節・自己相関の特徴量）は作っていない。多クラスにはブースターを使っていない。",
    "決定性の主張は狭い：同じデータ（SHA-256）・引数・ライブラリの版・スレッド数で、時間に切られなければ、"
    "分割は同一で指標は浮動小数の誤差の範囲で同じ。",
)


def _num(value: float | None) -> str:
    """A number rounded to four decimals for display; `n/a` for an undefined value (never 0)."""
    if value is None:
        return "n/a"
    text = f"{float(value):.4f}"
    return "0.0000" if text == "-0.0000" else text


def _signed(value: float | None) -> str:
    if value is None:
        return "n/a"
    text = _num(value)
    return text if text.startswith("-") or text == "0.0000" else f"+{text}"


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _opt_int(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _safe_key(value: str) -> str:
    """A dict key from a result (a dtype name) as it may be shown."""
    return value if SAFE_NAME_RE.fullmatch(value) else "other"


def _name(value: str, position: int) -> str:
    return value if SAFE_NAME_RE.fullmatch(value) else f"col_{position}"


def _label(value: str, index: int) -> str:
    return value if SAFE_LABEL_RE.fullmatch(value) and len(value) <= 40 else f"class_{index}"


def _direction_ja(direction: str) -> str:
    return "小さいほど良い" if direction == "minimize" else "大きいほど良い"


def _date_of(run_id: str) -> str:
    return f"{run_id[0:4]}-{run_id[4:6]}-{run_id[6:8]}"


def _comparisons(final: FinalResult) -> list[PairedDifference]:
    """The comparisons against the baselines: the stored paired differences; when the result holds none, the
    stored verdicts alone (no difference or interval is shown for them: none was computed)."""
    if final.differences:
        return list(final.differences)
    return [
        PairedDifference(baseline="dummy", verdict=final.verdict_vs_dummy),
        PairedDifference(baseline="linear", verdict=final.verdict_vs_linear),
    ]


def _test_use(final: FinalResult) -> str:
    """What the stored `test_evaluations` says about the test split (never a fixed "once")."""
    if final.test_evaluations == 1:
        return "test は1回だけ使った（test_evaluations = 1）"
    return f"test は評価されていない（test_evaluations = {final.test_evaluations}）"


# ------------------------------------------------------------------------------------------ blocks


def _p(text: str) -> dict[str, Any]:
    return {"type": "paragraph", "text": text}


def _bullets(items: Sequence[str]) -> dict[str, Any]:
    return {"type": "bullets", "items": list(items)}


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], caption: str | None = None
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "table",
        "header": list(header),
        "rows": [list(r) for r in rows],
    }
    if caption is not None:
        block["caption"] = caption
    return block


def _section(key: str, title: str, blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"id": key, "title": title, "blocks": list(blocks)}


# ------------------------------------------------------------------------------------------ the model


def _all_warnings(inputs: ReportInputs) -> list[tuple[str, StepWarning]]:
    out: list[tuple[str, StepWarning]] = []
    for step, warnings in (
        ("intake", inputs.intake.warnings),
        ("profile", inputs.profile.warnings),
        ("screen", inputs.screen.warnings),
        ("baseline", inputs.baseline.warnings),
        ("tune", inputs.tune.warnings),
        ("final", inputs.final.warnings),
    ):
        out.extend((step, w) for w in warnings)
    return out


def _chart_blocks(
    name_to_block: Mapping[str, dict[str, Any]],
    skipped: Mapping[str, str],
    *names: str,
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for name in names:
        if name in name_to_block:
            blocks.append(name_to_block[name])
        elif name in skipped:
            blocks.append(_p(f"{name}：{SKIPPED_CHART_JA[skipped[name]]}（{skipped[name]}）。"))
    return blocks


def build_report(inputs: ReportInputs) -> dict[str, Any]:
    """The report model: a JSON-able dict, the single source of the three files.

    `{schema, run_id, title, facts, sections, charts, skipped_charts}`: `facts` holds the raw numbers, the
    `sections` hold the text and the (rounded) tables, `charts` lists the figures `charts.plan_charts` plans.
    """
    specs, skipped_specs = charts.plan_charts(final=inputs.final, tune=inputs.tune, task=inputs.profile.task)
    chart_entries = [
        {
            "name": s.name,
            "file": s.file,
            "title": s.title,
            "caption": CHART_CAPTION_JA[s.kind],
        }
        for s in specs
    ]
    chart_blocks = {c["name"]: {"type": "chart", **c} for c in chart_entries}
    skipped = {s.name: s.reason for s in skipped_specs}

    sections = [
        _conclusion(inputs),
        _run_info(inputs),
        _data_overview(inputs),
        _exclusions(inputs),
        _split(inputs),
        _features(inputs),
        _baselines(inputs),
        _search(inputs, chart_blocks, skipped),
        _final(inputs, chart_blocks, skipped),
        _importance(inputs, chart_blocks, skipped),
        _warnings(inputs),
        _reproduction(inputs),
        _limitations(inputs.final),
    ]
    return {
        "schema": SCHEMA,
        "run_id": inputs.run_id,
        "title": f"Quick modeling レポート（{inputs.run_id}）",
        "facts": _facts(inputs),
        "sections": sections,
        "charts": chart_entries,
        "skipped_charts": [{"name": s.name, "reason": s.reason} for s in skipped_specs],
    }


# 1 ---------------------------------------------------------------------------------- the conclusion


def _verdict_reason(final: FinalResult, diff: PairedDifference) -> str:
    if diff.verdict != "inconclusive":
        return ""
    if final.n_test < MIN_TEST_ROWS:
        return f"（test が{MIN_TEST_ROWS}行未満）"
    if final.minority_count is not None and final.minority_count < MIN_MINORITY:
        return f"（test の少数クラスが{MIN_MINORITY}件未満）"
    return "（指標または区間が未定義）"


def _conclusion(inputs: ReportInputs) -> dict[str, Any]:
    final, tune = inputs.final, inputs.tune
    metric = final.primary_metric
    interval = final.interval
    blocks: list[dict[str, Any]] = [
        _p(
            "この結論は、この1つのdev標本での、ベースライン（dummy・linear）との比較の記述である。"
            "実データでの有効性・配備の判断・因果を示すものではない。"
        )
    ]
    if interval.undefined or interval.lo is None or interval.hi is None:
        interval_text = f"95%区間は未定義（{interval.method}）"
    else:
        interval_text = (
            f"95%区間は [{_num(interval.lo)}, {_num(interval.hi)}]"
            f"（{interval.method}、再標本{interval.n_boot}回）"
        )
    blocks.append(
        _p(
            f"最終モデル（{final.best_family}。train+valid で再学習）の test の{metric}は"
            f" {_num(final.test_value)}（{_direction_ja(final.direction)}）。{interval_text}。"
        )
    )
    lines = []
    for diff in _comparisons(final):
        verdict = diff.verdict
        interval_part = (
            f"区間 [{_num(diff.lo)}, {_num(diff.hi)}]"
            if diff.lo is not None and diff.hi is not None
            else "区間は未定義"
        )
        lines.append(
            f"{diff.baseline} との比較（final − {diff.baseline} = {_signed(diff.diff)}、{interval_part}）："
            f"{VERDICT_JA[verdict]}（{verdict}）{_verdict_reason(final, diff)}"
        )
    blocks.append(_bullets(lines))
    notes = [
        f"{_test_use(final)}。この結論の数値は test の値で、探索の valid の値（楽観的）ではない。",
        "判定は、最終とベースラインとの対の差の信頼区間だけから決まる。",
    ]
    if final.n_test < SMALL_SAMPLE_CAUTION_N:
        notes.append(
            f"注意：test が{final.n_test}行（{SMALL_SAMPLE_CAUTION_N}行未満）で、"
            "区間が信号のないデータでも「ベースラインより良い」と言うことがある（Average Precision では"
            "n=100の模擬で名目2.5%に対して約11%）。結果は注意して読む。"
        )
    if final.best_family == "linear_baseline":
        notes.append("探索で調整したモデルは採用されず、最終は調整しない linear ベースラインである。")
    if final.time_cut or tune.time_cut:
        notes.append("探索が時間で切られた（time_cut）。この数値の再現は主張しない。")
    blocks.append(_bullets(notes))
    return _section("conclusion", "結論", blocks)


# 2 ---------------------------------------------------------------------------------- run info


def _run_info(inputs: ReportInputs) -> dict[str, Any]:
    final, request = inputs.final, inputs.request
    rows = [
        ["run id", inputs.run_id],
        ["日付", _date_of(inputs.run_id)],
        ["task", f"{inputs.profile.task}（{TASK_JA[inputs.profile.task]}）"],
        ["主指標", f"{final.primary_metric}（{_direction_ja(final.direction)}）"],
        ["seed", str(inputs.split.seed)],
        ["profile", request.profile],
        [
            "time_cut（探索が時間で切られたか）",
            "true" if (final.time_cut or inputs.tune.time_cut) else "false",
        ],
        ["trial 数（要求）", str(inputs.tune.trials_requested)],
        ["時間の上限（分）", str(request.minutes)],
    ]
    return _section("run_info", "実行の情報", [_table(["項目", "値"], rows)])


# 3 ---------------------------------------------------------------------------------- the data


def _data_overview(inputs: ReportInputs) -> dict[str, Any]:
    intake, profile = inputs.intake, inputs.profile
    # the screen takes columns out of the features after the profile: the overview follows `final_roles`
    screened_out = {c.position: c.reason.value for c in inputs.screen.target_reproduction}
    n_features = len([f for f in profile.roles.features if f.position not in screened_out])
    rows = [
        ["入力の形式", intake.input_format],
        ["行（取り込み）", str(profile.n_rows_in)],
        ["行（目的変数が欠損の行を除く）", str(profile.n_rows)],
        ["目的変数が欠損で除いた行", str(profile.target_missing_dropped)],
        ["列（ファイル）", str(intake.n_columns_file)],
        ["列（使用）", str(intake.n_columns_used)],
        ["特徴量にした元の列", str(n_features)],
        ["完全に同じ行の比", _pct(profile.duplicate_row_rate)],
    ]
    blocks: list[dict[str, Any]] = [_table(["項目", "値"], rows)]
    blocks.append(
        _table(
            ["型", "列数"],
            [[_safe_key(k), str(v)] for k, v in sorted(intake.dtype_counts.items())],
            caption="型の内訳",
        )
    )
    if profile.task == "regression":
        blocks.append(_p("目的変数は数値（回帰）。目的変数の値の分布は、このレポートには載せない。"))
    else:
        total = sum(c.count for c in profile.class_counts) or 1
        blocks.append(
            _table(
                ["クラス", "件数", "比"],
                [
                    [_label(c.label, k), str(c.count), _pct(c.count / total)]
                    for k, c in enumerate(profile.class_counts)
                ],
                caption="目的変数の分布（クラスごとの件数）",
            )
        )
        if profile.task == "binary" and profile.positive_label is not None:
            blocks.append(_p(f"二値の正例：{profile.positive_label}。"))
    columns = profile.columns
    shown = columns[:MAX_LISTED_COLUMNS]
    blocks.append(
        _table(
            ["列", "役割", "型", "欠損率", "異なる値の数", "処理"],
            [
                [
                    _name(c.name, c.position),
                    "excluded" if c.position in screened_out else c.role,
                    c.dtype_kind,
                    _pct(c.missing_rate),
                    str(c.n_unique),
                    f"除外：{screened_out[c.position]}"
                    if c.position in screened_out
                    else (c.treatment if c.excluded_reason is None else f"除外：{c.excluded_reason}"),
                ]
                for c in shown
            ],
            caption="列ごとの集計（列名は安全な形のものだけ）",
        )
    )
    if len(columns) > len(shown):
        blocks.append(_p(f"列は先頭の{len(shown)}列だけを表に示した（全{len(columns)}列）。"))
    return _section("data", "データの概要", blocks)


# 4 ---------------------------------------------------------------------------------- the exclusions


def _exclusions(inputs: ReportInputs) -> dict[str, Any]:
    profile, screen = inputs.profile, inputs.screen
    rows = [
        [_name(c.name, c.position), c.reason.value, EXCLUSION_JA[c.reason.value]]
        for c in profile.roles.excluded
    ]
    rows += [
        [_name(c.name, c.position), c.reason.value, EXCLUSION_JA[c.reason.value]]
        for c in screen.target_reproduction
    ]
    blocks: list[dict[str, Any]] = []
    if rows:
        blocks.append(_table(["列", "理由コード", "内容"], rows))
    else:
        blocks.append(_p("除外した列はない。"))
    if screen.leak_suspects:
        names = ", ".join(_name(c.name, c.position) for c in screen.leak_suspects)
        blocks.append(
            _p(f"leak_suspect（警告。列は残している。人が --exclude で次の実行の列を決める）：{names}。")
        )
    blocks.append(_p(f"screen（train だけで検査）で調べた列：{screen.columns_checked}。"))
    if screen.time_cut:
        blocks.append(_p("screen_time_cut：時間の上限で、残りの列の検査を打ち切った。"))
    return _section("exclusions", "除外した列と理由", blocks)


# 5 ---------------------------------------------------------------------------------- the split


def _split(inputs: ReportInputs) -> dict[str, Any]:
    split = inputs.split
    c = split.counts
    ratio_rows = [
        [
            "train",
            str(c.n_train),
            _pct(split.target_ratios[0]),
            _pct(split.realised_ratios[0]),
            _opt_int(split.minority_counts[0]),
        ],
        [
            "valid",
            str(c.n_valid),
            _pct(split.target_ratios[1]),
            _pct(split.realised_ratios[1]),
            _opt_int(split.minority_counts[1]),
        ],
        [
            "test",
            str(c.n_test),
            _pct(split.target_ratios[2]),
            _pct(split.realised_ratios[2]),
            _opt_int(split.minority_counts[2]),
        ],
    ]
    blocks: list[dict[str, Any]] = [
        _p(f"方針：{STRATEGY_JA[split.strategy]}（{split.strategy}）。seed = {split.seed}。"),
        _table(["分割", "件数", "目標の比", "実現した比", "少数クラスの件数"], ratio_rows),
    ]
    if split.n_groups is not None:
        blocks.append(_p(f"グループの数：{split.n_groups}。"))
    blocks.append(_p(f"割当の digest：{split.assignment_digest}。"))
    blocks.append(
        _p("分割のばらつきの注意：結果は1回の分割の偶然に左右される。反復の hold-out は行っていない。")
    )
    return _section("split", "分割", blocks)


# 6 ---------------------------------------------------------------------------------- the features


def _features(inputs: ReportInputs) -> dict[str, Any]:
    feats = inputs.features
    rows = [[_name(m.source.name, m.source.position), m.treatment, str(m.n_features)] for m in feats.mapping]
    last = f"f{feats.n_features:04d}" if feats.n_features else "なし"
    blocks = [
        _p(
            f"特徴量は {feats.n_features} 個。名前は番号（f0001〜{last}）で、カテゴリの値を名前に入れない。"
            "変換は train だけで fit した（最終の再学習は train + valid）。"
        ),
        _table(["元の列", "処理", "特徴量の数"], rows),
        _p(f"展開後の行列の大きさ（train の行 × 特徴量 × 8 バイト）：{feats.expanded_matrix_bytes} バイト。"),
    ]
    return _section("features", "特徴量の処理", blocks)


# 7 ---------------------------------------------------------------------------------- the baselines


def _baselines(inputs: ReportInputs) -> dict[str, Any]:
    base, final = inputs.baseline, inputs.final
    rows = [
        ["dummy", _num(base.dummy.valid_value), _num(final.dummy_value), _num(base.dummy.wall_seconds)],
        ["linear", _num(base.linear.valid_value), _num(final.linear_value), _num(base.linear.wall_seconds)],
    ]
    blocks: list[dict[str, Any]] = [
        _table(
            ["ベースライン", f"valid の{base.primary_metric}", f"test の{base.primary_metric}", "所要秒"],
            rows,
        ),
        _p(
            "dummy は事前確率（分類）または train の中央値（回帰）。"
            "linear はロジスティック回帰または Ridge で、"
            "調整しない。探索で選んだ調整済みのモデルとの比較は、調整の差を含む。"
            "test の値は、train + valid で再学習したモデルの値。"
        ),
    ]
    return _section("baselines", "ベースライン", blocks)


# 8 ---------------------------------------------------------------------------------- the search


def _search(
    inputs: ReportInputs, chart_blocks: Mapping[str, dict[str, Any]], skipped: Mapping[str, str]
) -> dict[str, Any]:
    tune, final = inputs.tune, inputs.final
    rows = []
    for fam in tune.families:
        notes = [
            n
            for n, flag in (
                ("budget のため探索せず", fam.skipped_budget),
                ("全 trial が失敗して除外", fam.dropped),
                ("時間で打ち切り", fam.time_cut),
            )
            if flag
        ]
        rows.append(
            [
                fam.family,
                str(fam.allocated_trials),
                str(fam.completed),
                str(fam.failed),
                _num(fam.best_value),
                "、".join(notes) if notes else "-",
            ]
        )
    blocks: list[dict[str, Any]] = [
        _p(
            f"探索の値は楽観的（optimistic）である：valid を選択に使っているため。"
            f"表の valid の値は、モデルの性能の推定として読まない。"
            f"最良：{tune.best_family if tune.best_family is not None else 'n/a'}、"
            f"valid の{final.primary_metric} = {_num(tune.best_value)}（楽観的）。"
        ),
        _table(
            ["族", "割当 trial", "完了", "失敗", "valid の最良（楽観的）", "注記"],
            rows,
        ),
        _p(
            f"trial：要求 {tune.trials_requested}、完了 {tune.trials_completed}、失敗 {tune.trials_failed}"
            f"（中断で残った trial を失敗として数えた数 {tune.stale_failed}）。"
        ),
    ]
    if tune.failure_types:
        text = "、".join(f"{k} ×{v}" for k, v in sorted(tune.failure_types.items()))
        blocks.append(_p(f"失敗した trial の例外のクラス（メッセージは載せない）：{text}。"))
    active = [f.allocated_trials for f in tune.families if f.allocated_trials > 0]
    if active and max(active) < FEW_TRIALS_PER_FAMILY:
        blocks.append(
            _p(
                f"1族あたりの trial が少ない（最大 {max(active)}）。探索は無作為探索に近い。"
                "--trials を増やすことを検討する。"
            )
        )
    codes = {w.code.value for w in tune.warnings}
    for code in ("family_skipped_budget", "trial_failed", "family_failed", "no_trials_completed"):
        if code in codes:
            blocks.append(_p(f"{code}：{WARNING_JA[code]}。"))
    blocks.extend(_chart_blocks(chart_blocks, skipped, "search_progress"))
    return _section("search", "探索", blocks)


# 9 ---------------------------------------------------------------------------------- the final result


def _final(
    inputs: ReportInputs, chart_blocks: Mapping[str, dict[str, Any]], skipped: Mapping[str, str]
) -> dict[str, Any]:
    final, base = inputs.final, inputs.baseline
    metric = final.primary_metric
    interval = final.interval
    blocks: list[dict[str, Any]] = [
        _p(
            f"{_test_use(final)}。"
            + (
                "モデルは train + valid で再学習し、test の使用を宣言してから、"
                "保存した予測から指標を計算した。"
                if final.test_evaluations == 1
                else ""
            )
            + f"test の行：{final.n_test}。"
        ),
        _table(
            ["モデル", f"valid の{metric}（楽観的）", f"test の{metric}"],
            [
                ["dummy", _num(base.dummy.valid_value), _num(final.dummy_value)],
                ["linear", _num(base.linear.valid_value), _num(final.linear_value)],
                [f"final（{final.best_family}）", _num(final.valid_value), _num(final.test_value)],
            ],
            caption="valid と test の主指標（valid の値は探索で選んだ値で楽観的）",
        ),
    ]
    if interval.undefined or interval.lo is None or interval.hi is None:
        blocks.append(
            _p(
                f"final の test の{metric}の95%区間：未定義（{interval.method}）。"
                "判定は inconclusive になる。"
            )
        )
    else:
        blocks.append(
            _p(
                f"final の test の{metric}の95%区間：[{_num(interval.lo)}, {_num(interval.hi)}]"
                f"（{interval.method}、percentile bootstrap、再標本{interval.n_boot}回）。"
            )
        )
    blocks.append(
        _table(
            [
                "比較",
                f"baseline の test の{metric}",
                "差（final − baseline）",
                "区間の下限",
                "区間の上限",
                "判定",
            ],
            [
                [
                    d.baseline,
                    _num(final.dummy_value if d.baseline == "dummy" else final.linear_value),
                    _signed(d.diff),
                    _num(d.lo),
                    _num(d.hi),
                    f"{d.verdict}：{VERDICT_JA[d.verdict]}",
                ]
                for d in _comparisons(final)
            ],
            caption="ベースラインとの対の差（同じ再標本の上で計算。判定は区間だけから決まる）",
        )
    )
    if final.n_test < SMALL_SAMPLE_CAUTION_N:
        blocks.append(
            _p(
                f"注意：test が{final.n_test}行（{SMALL_SAMPLE_CAUTION_N}行未満）。区間が信号のないデータでも"
                "「ベースラインより良い」と言うことがある。結果は注意して読む。"
            )
        )
    aux_names = sorted(set(final.auxiliary) | {k for v in final.baseline_auxiliary.values() for k in v})
    if aux_names:
        blocks.append(
            _table(
                ["補助の指標", "final", "dummy", "linear"],
                [
                    [
                        name,
                        _num(final.auxiliary.get(name)),
                        _num(final.baseline_auxiliary.get("dummy", {}).get(name)),
                        _num(final.baseline_auxiliary.get("linear", {}).get(name)),
                    ]
                    for name in aux_names
                ],
                caption="補助の指標（test。区間は主指標だけ）",
            )
        )
    if final.class_report:
        rows = []
        for c in sorted(final.class_report, key=lambda r: r.index):
            precision = c.true_positive / c.predicted if c.predicted > 0 else None
            recall = c.true_positive / c.support if c.support > 0 else None
            rows.append(
                [
                    _label(c.label, c.index),
                    str(c.support),
                    str(c.predicted),
                    str(c.true_positive),
                    _num(precision),
                    _num(recall),
                ]
            )
        blocks.append(
            _table(
                ["クラス", "件数（support）", "予測数", "正解数", "precision", "recall"],
                rows,
                caption="クラスごとの precision・recall（test。件数から計算。未定義は n/a）",
            )
        )
    if final.confusion:
        labels = [_label(c.label, c.index) for c in sorted(final.class_report, key=lambda r: r.index)]
        k = len(final.confusion)
        if len(labels) != k:
            labels = [f"class_{i}" for i in range(k)]
        if k <= MAX_TABLE_CLASSES:
            blocks.append(
                _table(
                    ["真＼予測", *labels],
                    [[labels[i], *[str(v) for v in row]] for i, row in enumerate(final.confusion)],
                    caption="混同行列（test。件数。行が真のクラス、列が予測のクラス）",
                )
            )
        else:
            blocks.append(
                _p(
                    f"混同行列（{k}クラス）の表は、クラスが{MAX_TABLE_CLASSES}を超えるため省略した"
                    "（summary.json に件数がある）。"
                )
            )
    if final.residual_quantiles:
        order = ("q05", "q25", "q50", "q75", "q95")
        blocks.append(
            _table(
                ["分位点", "残差（y − 予測）"],
                [
                    [q[1:] + "%", _num(final.residual_quantiles[q])]
                    for q in order
                    if q in final.residual_quantiles
                ],
                caption="残差の分位点（test）",
            )
        )
    blocks.extend(
        _chart_blocks(
            chart_blocks,
            skipped,
            "baseline_vs_final",
            "class_precision_recall",
            "confusion_matrix",
            "residual_quantiles",
        )
    )
    return _section("final", "最終の test の結果", blocks)


# 10 --------------------------------------------------------------------------------- the importance


def _importance(
    inputs: ReportInputs, chart_blocks: Mapping[str, dict[str, Any]], skipped: Mapping[str, str]
) -> dict[str, Any]:
    final = inputs.final
    blocks: list[dict[str, Any]] = [
        _p(
            "探索の段階のモデル（train だけ。train-only search-stage model）を valid で測った "
            "permutation importance"
            f"（再標本 {final.importance_repeats} 回、元の列ごと）。"
            "診断であり、因果や重要性の判断の根拠ではない"
            "（diagnostic, not causal）。最終モデル（train + valid で再学習）では計算していない。"
        )
    ]
    entries = sorted(
        (e for e in final.importances if e.importance is not None),
        key=lambda e: (-(e.importance or 0.0), e.source.position),
    )
    undefined = [e for e in final.importances if e.importance is None]
    shown = entries[:MAX_LISTED_IMPORTANCES]
    if shown:
        blocks.append(
            _table(
                ["元の列", f"valid の{final.primary_metric}の悪化量"],
                [[_name(e.source.name, e.source.position), _num(e.importance)] for e in shown],
                caption="重要度（大きいほど、並べ替えると指標が悪化する。診断）",
            )
        )
    if len(entries) > len(shown):
        blocks.append(_p(f"重要度は上位{len(shown)}列だけを表に示した（定義できた列は{len(entries)}）。"))
    if undefined:
        blocks.append(_p(f"重要度が未定義の列：{len(undefined)}（値を 0 として扱わない）。"))
    if not final.importances:
        blocks.append(_p("重要度は計算されていない。"))
    blocks.extend(_chart_blocks(chart_blocks, skipped, "feature_importance"))
    return _section("importance", "特徴量の重要度（診断）", blocks)


# 11 --------------------------------------------------------------------------------- the warnings


def _warnings(inputs: ReportInputs) -> dict[str, Any]:
    collected = _all_warnings(inputs)
    rows = [
        [
            w.code.value,
            step,
            _opt_int(w.count),
            w.detail if w.detail is not None else "-",
            WARNING_JA[w.code.value],
        ]
        for step, w in collected
    ]
    blocks: list[dict[str, Any]] = []
    if rows:
        blocks.append(_table(["警告", "手順", "件数", "詳細", "内容"], rows))
    else:
        blocks.append(_p("警告はない。"))
    return _section("warnings", "警告", blocks)


# 12 --------------------------------------------------------------------------------- reproduction


def _asset_blocks(asset: AssetProvenance | None) -> list[dict[str, Any]]:
    """The registered source of an `--asset` run (nothing for `--data`): what the allow-list entry says, not a
    check of the rights to the data and not a statement about the data's content."""
    if asset is None:
        return []
    rows = [
        ["asset", asset.asset],
        ["repo", asset.repo],
        ["commit", asset.commit],
        ["license（登録者の記録）", asset.license],
        ["承認者", asset.approver],
        ["承認日", asset.approved_on],
        ["登録の digest", asset.entry_digest],
        *([f"file {f.name}", f"{f.size} bytes, {f.sha256}"] for f in asset.files),
    ]
    return [
        _table(
            ["項目", "値"],
            rows,
            caption="データの出所（人が許可一覧に登録した内容。権利の確認ではない）",
        )
    ]


def _text_blocks(text: TextEmbeddingProvenance | None) -> list[dict[str, Any]]:
    """The encoder and the plugin of a `--text-column` run (nothing without one): what the allow-lists say and
    what was embedded as counts. The text and the embedding values are not recorded here."""
    if text is None:
        return []
    rows = [
        ["encoder", text.encoder],
        ["repo", text.repo],
        ["commit", text.commit],
        ["license（登録者の記録）", text.license],
        ["承認者", text.approver],
        ["承認日", text.approved_on],
        ["登録の digest", text.entry_digest],
        *([f"file {f.name}", f"{f.size} bytes, {f.sha256}"] for f in text.files),
        ["plugin", f"{text.plugin_id} {text.plugin_version}"],
        ["plugin の distribution digest（人が承認した値）", text.plugin_digest],
        ["埋め込み", "平均プーリング後にL2正規化（固定のencoder。学習はしない）"],
    ]
    if text.counts is not None:
        c = text.counts
        rows += [
            ["埋め込んだ文章の数", str(c.n_texts)],
            ["欠損の文章（空の文章として埋め込んだ数）", str(c.n_missing)],
            ["埋め込みの次元", str(c.dim)],
            ["最長のtoken数", str(c.max_tokens)],
            ["pluginの呼出し", str(c.n_calls)],
        ]
    return [
        _table(
            ["項目", "値"],
            rows,
            caption="文章の埋め込み（encoderは人が許可一覧に登録した内容。権利の確認ではない。文章と埋め込みの値は載せない）",
        )
    ]


def _text_column_arg(request: QuickRequest) -> list[list[str]]:
    if request.text_column is None or request.encoder is None:
        return []
    shown = request.text_column if SAFE_NAME_RE.fullmatch(request.text_column) else "（安全な形でない列名）"
    return [["--text-column", shown], ["--encoder", request.encoder]]


def _reproduction(inputs: ReportInputs) -> dict[str, Any]:
    intake, request, final = inputs.intake, inputs.request, inputs.final
    roles = inputs.profile.roles
    user_excluded = [_name(c.name, c.position) for c in roles.excluded if c.reason.value == "user_excluded"]
    args = [
        *([["--asset", request.asset]] if request.asset is not None else []),
        *_text_column_arg(request),
        ["--target", _name(roles.target.name, roles.target.position)],
        ["--task", request.task],
        [
            "--time-column",
            _name(roles.time_column.name, roles.time_column.position) if roles.time_column else "なし",
        ],
        [
            "--group-column",
            _name(roles.group_column.name, roles.group_column.position) if roles.group_column else "なし",
        ],
        ["--exclude", ", ".join(user_excluded) if user_excluded else "なし"],
        ["--metric", request.metric if request.metric is not None else default_metric(inputs.profile.task)],
        ["--trials", str(request.trials)],
        ["--minutes", str(request.minutes)],
        ["--seed", str(request.seed)],
        ["--profile", request.profile],
    ]
    digests = [["データ（元のバイト列）の SHA-256", intake.data_sha256]]
    if intake.frame_digest is not None:
        digests.append(["保存した使用列のコピーの digest", intake.frame_digest])
    digests += [[f"モデル {k} の digest", v] for k, v in sorted(final.model_digests.items())]
    if final.predictions_digest is not None:
        digests.append(["test の予測の digest", final.predictions_digest])
    blocks: list[dict[str, Any]] = [
        _table(
            ["引数", "値"], args, caption="コマンドの引数（データのパスと、安全な形でない列名は載せない）"
        ),
        *_asset_blocks(inputs.asset),
        *_text_blocks(inputs.text_embedding),
        _table(["項目", "値"], digests, caption="digest"),
        _table(
            ["ライブラリ", "版"],
            [[k, v] for k, v in sorted(inputs.libraries.items())],
            caption="ライブラリの版",
        ),
    ]
    if final.time_cut or inputs.tune.time_cut:
        blocks.append(_p("time_cut = true：探索が時間で切られたため、この結果の再現は主張しない。"))
    else:
        blocks.append(
            _p(
                "同じデータ・引数・ライブラリの版・スレッド数で、時間に切られなければ、分割は同一で、指標は浮動小数の誤差の範囲で同じ。"
            )
        )
    return _section("reproduction", "再現の情報", blocks)


# 13 --------------------------------------------------------------------------------- limitations


def _limitations(final: FinalResult) -> dict[str, Any]:
    sentences = [s if s != "test は1回だけ使った。" else f"{_test_use(final)}。" for s in LIMITATIONS_JA]
    return _section(
        "limitations",
        "限界",
        [
            _bullets(sentences),
            _bullets(list(LIMITATION_NOTES_JA)),
        ],
    )


# facts ------------------------------------------------------------------------------------------------


def _facts(inputs: ReportInputs) -> dict[str, Any]:
    final, tune, split = inputs.final, inputs.tune, inputs.split
    return {
        "run_id": inputs.run_id,
        "date": _date_of(inputs.run_id),
        "task": inputs.profile.task,
        "primary_metric": final.primary_metric,
        "direction": final.direction,
        "seed": split.seed,
        "profile": inputs.request.profile,
        "time_cut": bool(final.time_cut or tune.time_cut),
        "test_evaluations": final.test_evaluations,
        "test_split_used_once": final.test_evaluations == 1,
        "n_test": final.n_test,
        "small_sample_caution": final.n_test < SMALL_SAMPLE_CAUTION_N,
        "small_sample_caution_n": SMALL_SAMPLE_CAUTION_N,
        "best_family": final.best_family,
        "test_value": final.test_value,
        "dummy_value": final.dummy_value,
        "linear_value": final.linear_value,
        "valid_value": final.valid_value,
        "valid_value_optimistic": True,
        "interval": final.interval.model_dump(mode="json"),
        "differences": [d.model_dump(mode="json") for d in _comparisons(final)],
        "verdict_vs_dummy": final.verdict_vs_dummy,
        "verdict_vs_linear": final.verdict_vs_linear,
        "auxiliary": dict(final.auxiliary),
        "baseline_auxiliary": {k: dict(v) for k, v in final.baseline_auxiliary.items()},
        "class_report": [c.model_dump(mode="json") for c in final.class_report],
        "confusion": [list(r) for r in final.confusion],
        "residual_quantiles": dict(final.residual_quantiles),
        "importances": [
            {"position": e.source.position, "name": e.source.name, "importance": e.importance}
            for e in final.importances
        ],
        "importance_model": final.importance_model,
        "split": {
            "strategy": split.strategy,
            "counts": split.counts.model_dump(mode="json"),
            "realised_ratios": list(split.realised_ratios),
            "minority_counts": list(split.minority_counts),
        },
        "search": {
            "optimistic": True,
            "trials_requested": tune.trials_requested,
            "trials_completed": tune.trials_completed,
            "trials_failed": tune.trials_failed,
            "best_family": tune.best_family,
            "best_value": tune.best_value,
            "families": [f.model_dump(mode="json") for f in tune.families],
        },
        "n_features": inputs.features.n_features,
        "excluded": [
            {"position": c.position, "name": c.name, "reason": c.reason.value}
            for c in (*inputs.profile.roles.excluded, *inputs.screen.target_reproduction)
        ],
        "warnings": [
            {"code": w.code.value, "step": step, "count": w.count} for step, w in _all_warnings(inputs)
        ],
        "data_sha256": inputs.intake.data_sha256,
        "model_digests": dict(final.model_digests),
        "predictions_digest": final.predictions_digest,
        **({"asset": inputs.asset.model_dump(mode="json")} if inputs.asset is not None else {}),
        **(
            {"text_embedding": inputs.text_embedding.model_dump(mode="json")}
            if inputs.text_embedding is not None
            else {}
        ),
    }


# ------------------------------------------------------------------------------------------ renderers


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(model: Mapping[str, Any]) -> str:
    """`report.md` from the model."""
    out: list[str] = [f"# {model['title']}", ""]
    for section in model["sections"]:
        out += [f"## {section['title']}", ""]
        for block in section["blocks"]:
            kind = block["type"]
            if kind == "paragraph":
                out += [block["text"], ""]
            elif kind == "bullets":
                out += [f"- {item}" for item in block["items"]]
                out.append("")
            elif kind == "table":
                if "caption" in block:
                    out += [f"*{block['caption']}*", ""]
                out.append("| " + " | ".join(_md_cell(h) for h in block["header"]) + " |")
                out.append("|" + "|".join("---" for _ in block["header"]) + "|")
                out += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in block["rows"]]
                out.append("")
            elif kind == "chart":
                out += [f"![{block['title']}]({block['file']})", "", f"*{block['caption']}*", ""]
            else:  # pragma: no cover - the builder emits only the four kinds
                raise ValueError("unknown block type")
    return "\n".join(out).rstrip("\n") + "\n"


_CSS = (
    "body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:60rem;margin:2rem auto;"
    "padding:0 1rem;color:#222;line-height:1.55}"
    "table{border-collapse:collapse;margin:.5rem 0 1rem}"
    "th,td{border:1px solid #bbb;padding:.25rem .6rem;text-align:left}"
    "th{background:#f0f0f0}img{max-width:100%}figure{margin:1rem 0}"
    "figcaption,caption{color:#555;font-size:.9rem}"
)
# no script, no remote font or image: the page may load its own style and the images next to it (`file:`
# lets a page opened from disk show them), nothing else: no http(s) source
_CSP = "default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'"


def _e(text: object) -> str:
    return html.escape(str(text), quote=True)


def render_html(model: Mapping[str, Any]) -> str:
    """`report.html` from the model: escaped text, no script, no external resource."""
    out: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="ja">',
        "<head>",
        '<meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_e(_CSP)}">',
        f"<title>{_e(model['title'])}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        f"<h1>{_e(model['title'])}</h1>",
    ]
    for section in model["sections"]:
        out.append(f'<section id="{_e(section["id"])}">')
        out.append(f"<h2>{_e(section['title'])}</h2>")
        for block in section["blocks"]:
            kind = block["type"]
            if kind == "paragraph":
                out.append(f"<p>{_e(block['text'])}</p>")
            elif kind == "bullets":
                out.append("<ul>" + "".join(f"<li>{_e(i)}</li>" for i in block["items"]) + "</ul>")
            elif kind == "table":
                parts = ["<table>"]
                if "caption" in block:
                    parts.append(f"<caption>{_e(block['caption'])}</caption>")
                parts.append(
                    "<thead><tr>" + "".join(f"<th>{_e(h)}</th>" for h in block["header"]) + "</tr></thead>"
                )
                parts.append(
                    "<tbody>"
                    + "".join(
                        "<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in block["rows"]
                    )
                    + "</tbody>"
                )
                parts.append("</table>")
                out.append("".join(parts))
            elif kind == "chart":
                out.append(
                    f'<figure><img src="{_e(block["file"])}" alt="{_e(block["title"])}">'
                    f"<figcaption>{_e(block['caption'])}</figcaption></figure>"
                )
            else:  # pragma: no cover
                raise ValueError("unknown block type")
        out.append("</section>")
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"


def render_summary(model: Mapping[str, Any]) -> bytes:
    """`summary.json`: the model (text, rounded tables, facts with the raw values), sorted keys."""
    return (json.dumps(model, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode(
        "utf-8"
    )


# ------------------------------------------------------------------------------------------ the files


def _plain_dir(path: Path) -> None:
    """Create `path` (mode 0700) if missing; a symlink or a non-directory in its place is refused."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        os.mkdir(path, 0o700)
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError("a report location is not a plain directory")


def write_report(paths: QuickPaths, inputs: ReportInputs) -> ReportResult:
    """Write the figures, `report.md`, `report.html` and `summary.json` (in this order) atomically below
    `paths.report_dir`; returns the `ReportResult` (relative file names and the digest of `summary.json`).

    Idempotent: the same inputs give the same bytes. A figure from an earlier report that the plan no longer
    contains is removed. Nothing but the report files is touched.
    """
    model = build_report(inputs)
    report_dir = paths.create_report_dir()
    specs, _skipped = charts.plan_charts(final=inputs.final, tune=inputs.tune, task=inputs.profile.task)
    chart_dir = report_dir / "charts"
    _plain_dir(chart_dir)
    written: list[str] = []
    for spec in specs:
        atomic_write_bytes(report_dir / spec.file, charts.render_chart(spec))
        written.append(spec.file)
    for stale in sorted(chart_dir.glob("*.png")):
        if f"charts/{stale.name}" not in written and not stale.is_symlink():
            stale.unlink()
    summary = render_summary(model)
    atomic_write_bytes(report_dir / "report.md", render_markdown(model).encode("utf-8"))
    atomic_write_bytes(report_dir / "report.html", render_html(model).encode("utf-8"))
    atomic_write_bytes(report_dir / "summary.json", summary)  # last: the file that says the report is whole
    return ReportResult(files=(*REPORT_FILES, *sorted(written)), summary_digest=digest_bytes(summary))
