"""A05-S1 and A05-S2 (M11): the report of Quick modeling.

A05-S1  the report holds aggregates only: a canary planted in a feature value, a category name, an id, a
        column name and the data path never appears in any output (the inputs come from the real profile,
        split, screen and feature steps run on a frame that contains the canaries); an unsafe column name
        is `col_<k>`; a class label appears only with its count and under the design's conditions. The
        conclusion is a description of a dev sample against the baselines (never pass, fail, deployable or a
        causal claim), the searched values are marked optimistic, the test split is said to be used once,
        and a test smaller than `SMALL_SAMPLE_CAUTION_N` rows carries the small-sample caution (design 6.4).
        Metrics are shown rounded and stay raw in `summary.json`; an undefined value is `n/a`, never 0.
A05-S2  `report.md`, `report.html` and `summary.json` are rendered from ONE model and carry the same
        content; the HTML is escaped and loads nothing external (no script, no remote URL); the figures are
        drawn with matplotlib's Agg backend and are byte-deterministic; the same inputs give the same files;
        a chart whose data is undefined is skipped with a note and never drawn as 0; files are written
        atomically below `.factory/reports/quick/<run id>/`.

Inputs are built with the real `profile_frame`, `make_split`, `screen` and feature steps on a small frame;
the baseline, tune and final results are built by hand (their producers are A04's and are covered there).
"""

from __future__ import annotations

import html as html_lib
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.canonical import digest_file
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import charts, features, report
from mlops_factory.quick import profile as qprofile
from mlops_factory.quick import split as qsplit
from mlops_factory.quick.errors import SAFE_LABEL_RE, SAFE_NAME_RE
from mlops_factory.quick.final import SMALL_SAMPLE_CAUTION_N
from mlops_factory.quick.ids import QuickPaths, new_run_id
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.manifest import atomic_write_bytes, library_versions
from mlops_factory.quick.report import ReportInputs, build_report, write_report
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import (
    BaselineResult,
    BaselineScore,
    ClassReport,
    FamilyTune,
    FinalResult,
    ImportanceEntry,
    IntakeResult,
    MetricInterval,
    PairedDifference,
    StepWarning,
    TrialPoint,
    TuneResult,
)

D = "sha256:" + "ab" * 32
CANARY_CAT = "CANARYCAT7c1e"
CANARY_ID = "CANARYID5a90"
CANARY_COL = "CANARYCOL3b2d"
CANARY_PATH = "CANARYPATH8d44"
CANARIES = (CANARY_CAT, CANARY_ID, CANARY_COL, CANARY_PATH)
BANNED = ("合格", "不合格", "配備可", "deploy-ready", "deployable", "production-ready")


# ------------------------------------------------------------------------------------------ the inputs


def raw_frame(
    n: int = 600, *, classes: int = 2, regression: bool = False, seed: int = 0
) -> tuple[pd.DataFrame, str]:
    """A table with canary category values, canary ids, an unsafe column name (it holds a canary) and a
    column that copies the target. Returns the frame and the (unsafe) column's name."""
    rng = np.random.default_rng(seed)
    unsafe = f"{CANARY_COL}; <b>x</b>"
    if regression:
        signal = rng.normal(size=n)
        y: Any = signal * 2.0 + rng.normal(size=n)
    else:
        labels = np.array(["yes", "no"] if classes == 2 else [f"c{k}" for k in range(classes)], dtype=object)
        y = labels[rng.integers(0, classes, n)]
        signal = (y == labels[0]).astype(float) + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x1": signal,
            "x2": rng.normal(size=n),
            "cat": rng.choice([f"{CANARY_CAT}-a", f"{CANARY_CAT}-b", f"{CANARY_CAT}-c"], n),
            "rid": [f"{CANARY_ID}-{i}" for i in range(n)],
            unsafe: rng.normal(size=n),
            "const": 1,
            "leaky": y,
            "y": y,
        }
    )
    return frame, unsafe


def make_inputs(
    *,
    classes: int = 2,
    regression: bool = False,
    n: int = 600,
    final_update: dict[str, Any] | None = None,
    tune_update: dict[str, Any] | None = None,
    request_kw: dict[str, Any] | None = None,
) -> ReportInputs:
    frame, _unsafe = raw_frame(n, classes=classes, regression=regression)
    request = QuickRequest(data=f"/data/{CANARY_PATH}/table.csv", target="y", **(request_kw or {}))
    limits = limits_for("lite")
    profile_result, prepared = qprofile.profile_frame(frame, request, limits)
    split_result, assignment = qsplit.make_split(prepared, profile_result.roles, request, profile_result)
    screen_result = qprofile.screen(prepared, assignment, profile_result.roles, request, profile_result)
    roles = qprofile.final_roles(profile_result, screen_result)
    train = prepared[np.asarray(assignment) == "train"].reset_index(drop=True)
    plan = features.build_feature_plan(roles, train, for_linear=False)
    fitted, _x = features.fit_transform(plan, train)
    feature_result = features.feature_result(
        fitted, train_rows=len(train), limits=limits, transformer_digest=D
    )
    task = profile_result.task
    metric = "mae" if regression else ("average_precision" if task == "binary" else "macro_f1")
    direction = "minimize" if regression else "maximize"
    intake = IntakeResult(
        input_format="csv",
        file_bytes=12345,
        n_rows=len(frame),
        n_columns_file=frame.shape[1],
        n_columns_used=frame.shape[1],
        dtype_counts={"float64": 3, "int64": 1, "object": 4},
        data_sha256=D,
        frame_digest=D,
    )
    baseline = BaselineResult(
        primary_metric=metric,
        dummy=BaselineScore(name="dummy", valid_value=0.25, model_digest=D, wall_seconds=0.01),
        linear=BaselineScore(name="linear", valid_value=0.4, model_digest=D, wall_seconds=0.02),
    )
    tune = TuneResult(
        direction=direction,
        trials_requested=20,
        families=(
            FamilyTune(family="hgb", allocated_trials=5, completed=4, failed=1, best_value=0.55),
            FamilyTune(
                family="ridge" if regression else "logistic",
                allocated_trials=5,
                completed=5,
                failed=0,
                best_value=0.5,
            ),
            FamilyTune(family="lightgbm", allocated_trials=5, completed=5, failed=0, best_value=0.51),
            FamilyTune(family="xgboost", allocated_trials=5, completed=5, failed=0, best_value=0.49),
        ),
        best_family="hgb",
        best_value=0.55,
        best_params={"learning_rate": 0.1, "max_iter": 100},
        history=(
            TrialPoint(family="hgb", number=0, value=0.5),
            TrialPoint(family="hgb", number=1, value=0.55),
            TrialPoint(family="hgb", number=2, value=None, state="fail"),
            TrialPoint(family="logistic", number=0, value=0.52),
        ),
        optimistic=True,
        wall_seconds=3.5,
        trials_completed=19,
        trials_failed=1,
        failure_types={"ValueError": 1},
        warnings=(StepWarning(code="trial_failed", count=1),),
    )
    refs = roles.features
    importances = tuple(
        ImportanceEntry(source={"position": r.position, "name": r.name}, importance=0.1 * (k + 1))  # type: ignore[arg-type]
        for k, r in enumerate(refs)
    )
    interval = MetricInterval(metric=metric, value=0.6, lo=0.5, hi=0.7, method="paired_bootstrap")
    differences = (
        PairedDifference(baseline="dummy", diff=0.35, lo=0.2, hi=0.5, verdict="better"),
        PairedDifference(baseline="linear", diff=0.05, lo=-0.05, hi=0.15, verdict="no_detectable_difference"),
    )
    class_report: tuple[ClassReport, ...] = ()
    confusion: tuple[tuple[int, ...], ...] = ()
    residuals: dict[str, float] = {}
    if regression:
        residuals = {"q05": -2.0, "q25": -0.7, "q50": 0.01, "q75": 0.8, "q95": 2.1}
    else:
        labels = [c.label for c in profile_result.class_counts]
        k = len(labels)
        class_report = tuple(
            ClassReport(index=i, label=labels[i], support=30 + i, predicted=28 + i, true_positive=20 + i)
            for i in range(k)
        )
        confusion = tuple(tuple(20 if i == j else 1 for j in range(k)) for i in range(k))
    final = FinalResult(
        primary_metric=metric,
        direction=direction,
        best_family="hgb",
        n_test=split_result.counts.n_test,
        test_value=0.6,
        dummy_value=0.25,
        linear_value=0.55,
        valid_value=0.55,
        auxiliary={"roc_auc": 0.7, "log_loss": None} if not regression else {"rmse": 1.2},
        interval=interval,
        differences=differences,
        verdict_vs_dummy="better",
        verdict_vs_linear="no_detectable_difference",
        importances=importances,
        model_digests={"final": D, "dummy": D, "linear": D},
        predictions_digest=D,
        strategy=split_result.strategy,
        n_valid=split_result.counts.n_valid,
        minority_count=None if regression else 30,
        baseline_auxiliary={"dummy": {"roc_auc": 0.5}, "linear": {"roc_auc": 0.65}} if not regression else {},
        class_report=class_report,
        confusion=confusion,
        residual_quantiles=residuals,
        importance_model="search_stage_train_only",
        importance_repeats=5,
    )
    if final_update:
        final = final.model_copy(update=final_update)
    if tune_update:
        tune = tune.model_copy(update=tune_update)
    return ReportInputs(
        run_id=new_run_id(),
        request=request,
        libraries=library_versions(),
        intake=intake,
        profile=profile_result,
        split=split_result,
        screen=screen_result,
        features=feature_result,
        baseline=baseline,
        tune=tune,
        final=final,
    )


@pytest.fixture(scope="module")
def inputs() -> ReportInputs:
    return make_inputs()


@pytest.fixture(scope="module")
def model(inputs: ReportInputs) -> dict[str, Any]:
    return build_report(inputs)


def _paths(root: Path, run_id: str) -> QuickPaths:
    return QuickPaths(FactoryPaths(root), run_id)


def _texts(model: dict[str, Any]) -> list[str]:
    """Every string of the sections (paragraphs, bullets, headers, cells, captions)."""
    out: list[str] = [model["title"]]
    for section in model["sections"]:
        out.append(section["title"])
        for block in section["blocks"]:
            if block["type"] == "paragraph":
                out.append(block["text"])
            elif block["type"] == "bullets":
                out.extend(block["items"])
            elif block["type"] == "table":
                out.extend(block["header"])
                out.extend(c for row in block["rows"] for c in row)
                out.append(block.get("caption", ""))
            elif block["type"] == "chart":
                out.extend((block["title"], block["caption"], block["file"]))
    return [t for t in out if t]


def _section(model: dict[str, Any], key: str) -> dict[str, Any]:
    return next(s for s in model["sections"] if s["id"] == key)


def _section_text(model: dict[str, Any], key: str) -> str:
    return "\n".join(_texts({"title": "", "sections": [_section(model, key)]}))


def _written(tmp_path: Path, inputs: ReportInputs) -> tuple[Path, dict[str, str]]:
    result = write_report(_paths(tmp_path, inputs.run_id), inputs)
    directory = tmp_path / ".factory" / "reports" / "quick" / inputs.run_id
    return directory, {
        "md": (directory / "report.md").read_text(encoding="utf-8"),
        "html": (directory / "report.html").read_text(encoding="utf-8"),
        "json": (directory / "summary.json").read_text(encoding="utf-8"),
        "digest": result.summary_digest,
    }


# ======================================================================================= A05-S1


def test_s1_no_canary_in_any_output(tmp_path: Path, inputs: ReportInputs) -> None:
    directory, out = _written(tmp_path, inputs)
    everything = "\n".join((out["md"], out["html"], out["json"], repr(report.build_report(inputs))))
    for canary in CANARIES:
        assert canary not in everything, canary
    # the figures: every label on an axis is a safe name or a safe label
    specs, _skipped = charts.plan_charts(final=inputs.final, tune=inputs.tune)
    for spec in specs:
        blob = json.dumps(dict(spec.data), default=str) + spec.title + spec.xlabel + spec.ylabel
        assert not any(c in blob for c in CANARIES)
    for png in (directory / "charts").glob("*.png"):
        data = png.read_bytes()
        assert not any(c.encode() in data for c in CANARIES)


def test_s1_the_canaries_are_really_in_the_data(inputs: ReportInputs) -> None:
    """Guard of the test above: the frame behind the inputs holds the canaries (the report is not clean by
    construction), the unsafe column became `col_<k>`, and the id column left the features."""
    frame, unsafe = raw_frame()
    flat = frame.to_csv()
    assert CANARY_CAT in flat and CANARY_ID in flat and CANARY_COL in unsafe
    names = [c.name for c in inputs.profile.columns]
    assert unsafe not in names
    assert any(re.fullmatch(r"col_\d+", n) for n in names)
    reasons = {e.name: e.reason.value for e in inputs.profile.roles.excluded}
    assert reasons["rid"] == "id_like"
    assert any(c.reason.value == "target_reproduction" for c in inputs.screen.target_reproduction)


def test_s1_unsafe_column_names_are_col_k_everywhere(model: dict[str, Any], inputs: ReportInputs) -> None:
    unsafe_position = next(
        i for i, c in enumerate(inputs.profile.columns) if re.fullmatch(r"col_\d+", c.name)
    )
    assert f"col_{unsafe_position}" in "\n".join(_texts(model))
    for text in _texts(model):
        for token in re.findall(r"[A-Za-z0-9_.\- ]{1,80}", text):
            assert "<" not in token and ";" not in token
    # the axis helper repeats the rule for anything built by hand
    assert charts.safe_axis_name("bad name; <b>", 7) == "col_7"
    assert (
        charts.safe_axis_name("x" * 70, 0).endswith("...") and len(charts.safe_axis_name("x" * 70, 0)) == 40
    )
    assert charts.safe_axis_name("x" * 100, 0) == "col_0"  # longer than the 80 of the rule: not a safe name
    assert charts.safe_axis_name("a b", 3, label=True) == "a b"
    assert charts.safe_axis_name("lab<el>", 3, label=True) == "class_3"


def test_s1_class_labels_appear_with_counts_only_under_the_conditions(model: dict[str, Any]) -> None:
    data = _section(model, "data")
    table = next(
        b for b in data["blocks"] if b["type"] == "table" and b.get("caption", "").startswith("目的変数")
    )
    assert table["header"] == ["クラス", "件数", "比"]
    assert {r[0] for r in table["rows"]} == {"yes", "no"}
    assert all(r[1].isdigit() and int(r[1]) > 0 for r in table["rows"])
    # more than 20 classes: every label is `class_<k>` (the labels themselves never appear)
    many = make_inputs(classes=25, n=900)
    text = "\n".join(_texts(build_report(many)))
    assert "class_0" in text
    assert not re.search(r"\bc\d+\b", text.replace("class_", "")), "a raw class label of 25 classes appeared"
    for label in {c.label for c in many.profile.class_counts}:
        assert SAFE_LABEL_RE.fullmatch(label) and re.fullmatch(r"class_\d+", label)


def test_s1_no_verdict_pass_fail_or_causal_claim(
    model: dict[str, Any], tmp_path: Path, inputs: ReportInputs
) -> None:
    _directory, out = _written(tmp_path, inputs)
    wording = "\n".join(
        _texts(json.loads(out["json"]))
    )  # the words of the report (not the facts' field names)
    for text in (out["md"], html_lib.unescape(out["html"]), wording):
        for word in BANNED:
            assert word not in text.lower() if word.isascii() else word not in text
        found = re.search(r"\b(pass|passed|fail|failed|success|successful)\b", text, re.IGNORECASE)
        assert found is None, found
    # the word for causal (Japanese or English) only inside a sentence that denies it
    for text in _texts(model):
        for sentence in re.split(r"[。.]", text):
            if "因果" in sentence or re.search(r"\bcausal\b", sentence):
                assert any(neg in sentence for neg in ("ない", "not ", "ではない")), sentence


@pytest.mark.parametrize(
    ("dummy_verdict", "linear_verdict"),
    [
        ("better", "better"),
        ("worse", "no_detectable_difference"),
        ("inconclusive", "inconclusive"),
        ("no_detectable_difference", "worse"),
    ],
)
def test_s1_verdict_words_are_the_designs_and_never_a_grade(dummy_verdict: str, linear_verdict: str) -> None:
    base = make_inputs()
    diffs = (
        base.final.differences[0].model_copy(update={"verdict": dummy_verdict}),
        base.final.differences[1].model_copy(update={"verdict": linear_verdict}),
    )
    changed = make_inputs(
        final_update={
            "differences": diffs,
            "verdict_vs_dummy": dummy_verdict,
            "verdict_vs_linear": linear_verdict,
        }
    )
    text = _section_text(build_report(changed), "conclusion")
    for verdict in (dummy_verdict, linear_verdict):
        assert f"（{verdict}）" in text
        assert report.VERDICT_JA[verdict] in text
    others = set(report.VERDICT_JA) - {dummy_verdict, linear_verdict}
    for verdict in others:
        assert f"（{verdict}）" not in text


def test_s1_conclusion_is_a_dev_sample_description_and_states_the_limits(model: dict[str, Any]) -> None:
    conclusion = _section_text(model, "conclusion")
    assert "dev標本" in conclusion
    assert "ベースライン" in conclusion
    assert "実データでの有効性・配備の判断・因果を示すものではない" in conclusion
    assert "test は1回だけ使った" in conclusion
    assert "楽観的" in _section_text(model, "search")
    assert "optimistic" in _section_text(model, "search")
    final = _section_text(model, "final")
    assert "test は1回だけ使った" in final and "test_evaluations = 1" in final
    assert "楽観的" in final  # the valid column is labelled
    limits = _section_text(model, "limitations")
    for sentence in report.LIMITATIONS_JA:
        if sentence != "test は1回だけ使った。":
            assert sentence in limits
    assert "test は1回だけ使った（test_evaluations = 1）。" in limits  # derived from the stored value


def test_s1_importance_is_labelled_a_train_only_search_stage_diagnostic(model: dict[str, Any]) -> None:
    text = _section_text(model, "importance")
    assert "train-only search-stage model" in text
    assert "diagnostic, not causal" in text
    assert "診断であり" in text
    assert "最終モデル" in text and "計算していない" in text


@pytest.mark.parametrize("n_test", [29, 100, SMALL_SAMPLE_CAUTION_N - 1, SMALL_SAMPLE_CAUTION_N, 500])
def test_s1_small_sample_caution_appears_below_the_threshold(n_test: int) -> None:
    changed = make_inputs(final_update={"n_test": n_test})
    model = build_report(changed)
    conclusion = _section_text(model, "conclusion")
    final = _section_text(model, "final")
    expected = n_test < SMALL_SAMPLE_CAUTION_N
    assert ("注意：test が" in conclusion) is expected
    assert ("注意：test が" in final) is expected
    assert model["facts"]["small_sample_caution"] is expected
    assert model["facts"]["small_sample_caution_n"] == SMALL_SAMPLE_CAUTION_N
    if expected:
        assert "「ベースラインより良い」と言うことがある" in conclusion
        assert str(n_test) in conclusion


def test_s1_inconclusive_names_its_reason() -> None:
    small = make_inputs(
        final_update={
            "n_test": 20,
            "differences": (
                PairedDifference(baseline="dummy", verdict="inconclusive"),
                PairedDifference(baseline="linear", verdict="inconclusive"),
            ),
            "verdict_vs_dummy": "inconclusive",
            "verdict_vs_linear": "inconclusive",
            "interval": MetricInterval(metric="average_precision", method="paired_bootstrap", undefined=True),
        }
    )
    text = _section_text(build_report(small), "conclusion")
    assert "test が30行未満" in text
    assert "区間は未定義" in text


def test_s1_metrics_are_rounded_in_the_text_and_raw_in_summary(tmp_path: Path) -> None:
    raw = 0.123456789
    changed = make_inputs(final_update={"test_value": raw})
    _directory, out = _written(tmp_path, changed)
    assert "0.1235" in out["md"] and "0.1235" in out["html"]
    assert str(raw) not in out["md"] and str(raw) not in out["html"]
    facts = json.loads(out["json"])["facts"]
    assert facts["test_value"] == raw  # the stored value is not rounded


def test_s1_an_undefined_metric_is_n_a_never_zero() -> None:
    changed = make_inputs(final_update={"dummy_value": None, "valid_value": None})
    model = build_report(changed)
    final_table = next(b for b in _section(model, "final")["blocks"] if b["type"] == "table")
    row = next(r for r in final_table["rows"] if r[0] == "dummy")
    assert row[2] == "n/a"
    assert "0.0000" not in row[2]
    final_row = next(r for r in final_table["rows"] if r[0].startswith("final"))
    assert final_row[1] == "n/a"
    assert model["facts"]["dummy_value"] is None
    aux = next(b for b in _section(model, "final")["blocks"] if b.get("caption", "").startswith("補助"))
    log_loss = next(r for r in aux["rows"] if r[0] == "log_loss")
    assert log_loss[1] == "n/a"


def test_s1_the_sections_are_the_designs_thirteen_in_order(model: dict[str, Any]) -> None:
    assert [s["title"] for s in model["sections"]] == [
        "結論",
        "実行の情報",
        "データの概要",
        "除外した列と理由",
        "分割",
        "特徴量の処理",
        "ベースライン",
        "探索",
        "最終の test の結果",
        "特徴量の重要度（診断）",
        "警告",
        "再現の情報",
        "限界",
    ]
    assert model["schema"] == "factory.quick.report/v1"


def test_s1_exclusions_warnings_and_search_notes(model: dict[str, Any], inputs: ReportInputs) -> None:
    excl = _section(model, "exclusions")
    table = next(b for b in excl["blocks"] if b["type"] == "table")
    reasons = {r[0]: r[1] for r in table["rows"]}
    assert reasons["rid"] == "id_like" and reasons["const"] == "constant"
    assert reasons["leaky"] == "target_reproduction"
    warnings = next(b for b in _section(model, "warnings")["blocks"] if b["type"] == "table")
    assert any(r[0] == "trial_failed" and r[2] == "1" for r in warnings["rows"])
    search = _section_text(model, "search")
    assert "trial_failed" in search and "ValueError ×1" in search
    assert "無作為探索に近い" in search  # 10 trials per family at most: the design's note on few trials
    repro = _section_text(model, "reproduction")
    assert D in repro and "--seed" in repro
    assert CANARY_PATH not in repro


def test_s1_time_cut_withdraws_the_reproduction_claim() -> None:
    cut = make_inputs(tune_update={"time_cut": True}, final_update={"time_cut": True})
    model = build_report(cut)
    assert "再現は主張しない" in _section_text(model, "reproduction")
    assert "再現は主張しない" in _section_text(model, "conclusion")
    assert model["facts"]["time_cut"] is True
    plain = build_report(make_inputs())
    assert "再現は主張しない" not in _section_text(plain, "reproduction")


def test_s1_regression_report_has_residuals_and_no_class_tables() -> None:
    reg = make_inputs(regression=True)
    model = build_report(reg)
    final = _section(model, "final")
    captions = [b.get("caption", "") for b in final["blocks"] if b["type"] == "table"]
    assert any(c.startswith("残差の分位点") for c in captions)
    assert not any("混同行列" in c or "precision" in c for c in captions)
    assert {c["name"] for c in model["charts"]} >= {"baseline_vs_final", "residual_quantiles"}
    assert "confusion_matrix" not in {c["name"] for c in model["charts"]}
    assert "回帰" in _section_text(model, "run_info")


def test_s1_facts_hold_the_raw_numbers_and_the_flags(model: dict[str, Any]) -> None:
    facts = model["facts"]
    assert facts["test_split_used_once"] is True and facts["test_evaluations"] == 1
    assert facts["valid_value_optimistic"] is True
    assert facts["search"]["optimistic"] is True
    assert facts["verdict_vs_dummy"] == "better"
    assert facts["interval"]["lo"] == 0.5 and facts["interval"]["hi"] == 0.7


# ======================================================================================= A05-S2


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_s2_three_files_carry_the_same_content(tmp_path: Path, inputs: ReportInputs) -> None:
    _directory, out = _written(tmp_path, inputs)
    summary = json.loads(out["json"])
    assert summary == build_report(inputs)  # the summary IS the model
    md_lines = {_normalise(line) for line in out["md"].splitlines()}
    html_text = html_lib.unescape(re.sub(r"<[^>]+>", "\n", out["html"]))
    html_parts = {_normalise(p) for p in html_text.splitlines()}
    md_blob = out["md"]
    n_tables = n_charts = 0
    for section in summary["sections"]:
        assert f"## {section['title']}" in md_blob
        assert section["title"] in html_parts
        for block in section["blocks"]:
            if block["type"] == "paragraph":
                assert _normalise(block["text"]) in md_lines
                assert _normalise(block["text"]) in html_parts
            elif block["type"] == "bullets":
                for item in block["items"]:
                    assert f"- {_normalise(item)}" in md_lines
                    assert _normalise(item) in html_parts
            elif block["type"] == "table":
                n_tables += 1
                for cell in [*block["header"], *(c for r in block["rows"] for c in r)]:
                    assert _normalise(cell) in html_parts
                    assert _normalise(cell) in md_blob
                assert len(block["rows"]) + 2 <= sum(
                    1 for line in out["md"].splitlines() if line.startswith("|")
                )
            elif block["type"] == "chart":
                n_charts += 1
                assert f"]({block['file']})" in md_blob
                assert f'src="{block["file"]}"' in out["html"]
    assert out["html"].count("<table>") == n_tables == out["md"].count("\n|---")
    assert out["html"].count("<img ") == n_charts == out["md"].count("![")
    assert n_tables >= 10 and n_charts >= 3
    assert summary["run_id"] == inputs.run_id and inputs.run_id in out["md"] and inputs.run_id in out["html"]


def test_s2_html_is_escaped_and_loads_nothing_external(tmp_path: Path, inputs: ReportInputs) -> None:
    hostile = '<script>alert(1)</script> & "q" \'s\' <img src="http://evil.example/x.png">'
    evil_model = {
        "title": hostile,
        "sections": [
            {
                "id": 'a"><script>',
                "title": hostile,
                "blocks": [
                    {"type": "paragraph", "text": hostile},
                    {"type": "bullets", "items": [hostile]},
                    {"type": "table", "header": [hostile], "rows": [[hostile]], "caption": hostile},
                    {
                        "type": "chart",
                        "file": 'charts/x.png" onerror="alert(1)',
                        "title": hostile,
                        "caption": hostile,
                    },
                ],
            }
        ],
    }
    page = report.render_html(evil_model)
    assert "<script" not in page and '<img src="http' not in page
    assert 'onerror="alert' not in page
    assert html_lib.escape(hostile, quote=True) in page
    # the real page: no script, no remote resource, no stylesheet link, only the images next to the file
    _directory, out = _written(tmp_path, inputs)
    page = out["html"]
    assert "<script" not in page.lower()
    assert not re.search(r"https?://|//[a-z0-9.-]+\.[a-z]{2,}", page, re.IGNORECASE)
    assert not re.search(r"<link|@import|url\(|<iframe|<object|<embed|<form|javascript:", page, re.IGNORECASE)
    sources = re.findall(r'src="([^"]*)"', page)
    assert sources and all(re.fullmatch(r"charts/[a-z_]+\.png", s) for s in sources)
    unescaped = html_lib.unescape(page)
    assert (
        "default-src 'none'" in unescaped and "img-src 'self' file:" in unescaped
    )  # figures show from file://
    assert "http:" not in unescaped.split("<title>")[0] and "https:" not in unescaped.split("<title>")[0]
    assert page.startswith("<!DOCTYPE html>") and '<meta charset="utf-8">' in page


def test_s2_the_same_input_gives_the_same_bytes(tmp_path: Path, inputs: ReportInputs) -> None:
    first, _ = _written(tmp_path / "a", inputs)
    second, _ = _written(tmp_path / "b", inputs)
    names = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(second).as_posix() for p in second.rglob("*") if p.is_file())
    assert {"report.md", "report.html", "summary.json"} <= set(names)
    assert any(n.startswith("charts/") and n.endswith(".png") for n in names)
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    # and the model itself is a pure function of the inputs
    assert report.render_summary(build_report(inputs)) == report.render_summary(build_report(inputs))
    # nothing in the structural content is a clock reading
    text = (first / "summary.json").read_text(encoding="utf-8")
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text)
    assert json.loads(text) == json.loads(report.render_summary(build_report(inputs)))
    keys = json.loads(text)
    assert list(keys) == sorted(keys)


def test_s2_rewriting_is_idempotent_and_removes_a_stale_figure(tmp_path: Path, inputs: ReportInputs) -> None:
    directory, _ = _written(tmp_path, inputs)
    before = {p.name: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    write_report(_paths(tmp_path, inputs.run_id), inputs)
    after = {p.name: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    assert before == after
    stale = directory / "charts" / "old_chart.png"
    stale.write_bytes(b"\x89PNG stale")
    write_report(_paths(tmp_path, inputs.run_id), inputs)
    assert not stale.exists()
    assert not list(directory.rglob(".*.tmp")), "no temporary file is left"


def test_s2_the_files_are_where_the_layout_puts_them(tmp_path: Path, inputs: ReportInputs) -> None:
    paths = _paths(tmp_path, inputs.run_id)
    result = write_report(paths, inputs)
    assert paths.report_dir == tmp_path / ".factory" / "reports" / "quick" / inputs.run_id
    assert result.files[:3] == ("report.md", "report.html", "summary.json")
    assert all((paths.report_dir / f).is_file() for f in result.files)
    assert result.summary_digest == digest_file(paths.report_dir / "summary.json")
    assert set(result.files[3:]) == {f"charts/{p.name}" for p in (paths.report_dir / "charts").glob("*.png")}
    assert not (paths.run_dir).exists(), "the report writes nothing into the run directory"


def test_s2_a_failed_write_leaves_the_previous_summary_whole(
    tmp_path: Path, inputs: ReportInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, _ = _written(tmp_path, inputs)
    good = (directory / "summary.json").read_bytes()
    changed = make_inputs(final_update={"test_value": 0.9})
    changed = ReportInputs(**{**changed.__dict__, "run_id": inputs.run_id})
    real = atomic_write_bytes

    def boom(path: Path, data: bytes, **kw: Any) -> None:
        if path.name == "report.html":
            raise OSError("disk full")
        real(path, data, **kw)

    monkeypatch.setattr("mlops_factory.quick.report.atomic_write_bytes", boom)
    with pytest.raises(OSError, match="disk full"):
        write_report(_paths(tmp_path, inputs.run_id), changed)
    assert (directory / "summary.json").read_bytes() == good  # summary is written last
    assert not list(directory.rglob(".*.tmp"))


def test_s2_every_warning_code_has_a_sentence() -> None:
    from mlops_factory.quick.errors import WarningCode

    assert set(report.WARNING_JA) == {c.value for c in WarningCode}
    assert set(report.EXCLUSION_JA) >= {
        "user_excluded",
        "split_key",
        "high_missing",
        "constant",
        "id_like",
        "text_like",
        "datetime_unparsed",
        "target_reproduction",
    }
    assert set(report.VERDICT_JA) == {"better", "worse", "no_detectable_difference", "inconclusive"}


# ----------------------------------------------------------------------------------------- the figures


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _png_chunks(data: bytes) -> list[str]:
    assert data[:8] == PNG_MAGIC
    out, pos = [], 8
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        out.append(data[pos + 4 : pos + 8].decode("ascii"))
        pos += 12 + length
    return out


def test_s2_figures_use_the_agg_backend_and_are_deterministic(inputs: ReportInputs) -> None:
    import matplotlib

    specs, skipped = charts.plan_charts(final=inputs.final, tune=inputs.tune)
    kinds = {s.kind for s in specs}
    assert kinds == {
        "baseline_vs_final",
        "search_progress",
        "feature_importance",
        "class_precision_recall",
        "confusion_matrix",
    }
    assert skipped == []
    for spec in specs:
        first = charts.render_chart(spec)
        assert charts.render_chart(spec) == first, spec.name
        chunks = _png_chunks(first)
        assert "IHDR" in chunks and "IDAT" in chunks and chunks[-1] == "IEND"
        assert not {"tEXt", "iTXt", "zTXt", "tIME"} & set(chunks), "no Software or time metadata"
        assert int.from_bytes(first[16:20], "big") == 640 and int.from_bytes(first[20:24], "big") == 400
    assert matplotlib.get_backend().lower() == "agg"


def test_s2_every_figure_has_the_axis_names_of_the_design(inputs: ReportInputs) -> None:
    specs, _ = charts.plan_charts(final=inputs.final, tune=inputs.tune)
    by = {s.kind: s for s in specs}
    assert "optimistic" in by["search_progress"].ylabel and "optimistic" in by["search_progress"].title
    assert "not causal" in by["feature_importance"].title
    assert by["feature_importance"].ylabel == "source column"
    assert (
        by["confusion_matrix"].xlabel == "predicted class" and by["confusion_matrix"].ylabel == "true class"
    )
    assert by["class_precision_recall"].xlabel == "class"
    for spec in specs:
        for label in spec.data.get("labels", []):
            assert SAFE_NAME_RE.fullmatch(label) and len(label) <= 40
    assert set(by["feature_importance"].data["labels"]) <= {c.name for c in inputs.profile.columns}
    regression = charts.plan_charts(final=make_inputs(regression=True).final, tune=inputs.tune)[0]
    residual = next(s for s in regression if s.kind == "residual_quantiles")
    assert residual.ylabel == "residual (y - prediction)" and residual.data["levels"] == [5, 25, 50, 75, 95]


def test_s2_an_undefined_chart_is_skipped_with_a_note_and_never_drawn_as_zero(tmp_path: Path) -> None:
    base = make_inputs()
    undefined = make_inputs(
        final_update={
            "test_value": None,
            "importances": tuple(
                ImportanceEntry(source=e.source, importance=None) for e in base.final.importances
            ),
            "class_report": tuple(
                ClassReport(index=c.index, label=c.label, support=0, predicted=0, true_positive=0)
                for c in base.final.class_report
            ),
            "confusion": (),
        },
        tune_update={"history": (TrialPoint(family="hgb", number=0, value=None, state="fail"),)},
    )
    specs, skipped = charts.plan_charts(final=undefined.final, tune=undefined.tune)
    assert specs == []
    assert {(s.kind, s.reason) for s in skipped} == {
        ("baseline_vs_final", "test_value_undefined"),
        ("search_progress", "no_valid_trial_value"),
        ("feature_importance", "no_importance"),
        ("class_precision_recall", "no_data"),
        ("confusion_matrix", "no_data"),
    }
    model = build_report(undefined)
    assert model["charts"] == []
    assert {s["name"] for s in model["skipped_charts"]} == {s.name for s in skipped}
    text = "\n".join(_texts(model))
    for item in skipped:
        assert f"{item.name}：" in text and item.reason in text
    directory, out = _written(tmp_path, undefined)
    assert not list((directory / "charts").glob("*.png"))
    assert "<img" not in out["html"] and "![" not in out["md"]
    # a baseline with no value gets no bar: its slot is None (not 0.0), and the figure still draws
    partial = make_inputs(final_update={"dummy_value": None})
    spec = next(
        s
        for s in charts.plan_charts(final=partial.final, tune=partial.tune)[0]
        if s.kind == "baseline_vs_final"
    )
    assert spec.data["values"][0] is None and spec.data["values"][1:] == [0.55, 0.6]
    assert charts.render_chart(spec)[:8] == PNG_MAGIC
    # an undefined interval draws no whisker; an undefined recall is None, not 0
    no_interval = make_inputs(
        final_update={"interval": MetricInterval(metric="mae", method="paired_bootstrap", undefined=True)}
    )
    spec = next(
        s
        for s in charts.plan_charts(final=no_interval.final, tune=no_interval.tune)[0]
        if s.kind == "baseline_vs_final"
    )
    assert spec.data["interval"] is None
    zero_row = base.final.class_report[0].model_copy(
        update={"support": 0, "predicted": 5, "true_positive": 0}
    )
    prec = charts._class_precision_recall([zero_row])
    assert (
        not isinstance(prec, charts.SkippedChart)
        and prec.data["recall"] == [None]
        and prec.data["precision"] == [0.0]
    )


def test_s2_importing_the_report_modules_stays_light() -> None:
    code = textwrap.dedent(
        """
        import json, sys
        import mlops_factory.quick.report, mlops_factory.quick.record, mlops_factory.quick.charts
        banned = ("mlflow", "matplotlib", "matplotlib.pyplot", "xgboost", "lightgbm", "torch")
        print(json.dumps({m: (m in sys.modules) for m in banned}))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded["mlflow"] is False and loaded["matplotlib.pyplot"] is False
    assert loaded["xgboost"] is False and loaded["lightgbm"] is False and loaded["torch"] is False


def test_s2_the_modules_import_no_dev_module_and_no_pickle() -> None:
    root = Path(report.__file__).parent
    for name in ("report.py", "charts.py", "record.py"):
        source = (root / name).read_text(encoding="utf-8")
        for forbidden in (
            "mlops_factory.testing",
            "mlops_factory.harness",
            "import pickle",
            "joblib",
            "jinja2",
        ):
            assert forbidden not in source, (name, forbidden)
        assert "http://" not in source and "https://" not in source


# ---------------------------------------------------------------------------- review fixes (A05 round 2)


def _table_by_caption(model: dict[str, Any], key: str, prefix: str) -> dict[str, Any]:
    return next(
        b
        for b in _section(model, key)["blocks"]
        if b["type"] == "table" and b.get("caption", "").startswith(prefix)
    )


def test_s1_the_data_overview_agrees_with_the_screen_and_the_features_section() -> None:
    """A column the screen excluded (`target_reproduction`) is not counted as a feature and is listed as
    excluded with its reason code in the overview, like the Features and Exclusions sections say."""
    built = make_inputs(classes=5)
    model = build_report(built)
    assert [c.name for c in built.screen.target_reproduction] == ["leaky"]
    overview = next(b for b in _section(model, "data")["blocks"] if b["type"] == "table")
    counted = int(next(r[1] for r in overview["rows"] if r[0] == "特徴量にした元の列"))
    mapping = next(b for b in _section(model, "features")["blocks"] if b["type"] == "table")
    assert counted == len(mapping["rows"]) == len(qprofile.final_roles(built.profile, built.screen).features)
    assert counted == len(built.profile.roles.features) - 1
    assert "leaky" not in {r[0] for r in mapping["rows"]}
    columns = _table_by_caption(model, "data", "列ごと")
    row = next(r for r in columns["rows"] if r[0] == "leaky")
    assert row[1] == "excluded" and row[5] == "除外：target_reproduction"
    exclusions = next(b for b in _section(model, "exclusions")["blocks"] if b["type"] == "table")
    assert next(r[:2] for r in exclusions["rows"] if r[0] == "leaky") == ["leaky", "target_reproduction"]
    # every feature of the overview table is a row of the features table, and the summary says the same
    feature_rows = {r[0] for r in columns["rows"] if r[1] == "feature"}
    assert feature_rows == {r[0] for r in mapping["rows"]}
    assert json.loads(report.render_summary(model)) == model


def test_s1_a_result_without_paired_differences_still_states_the_verdicts() -> None:
    changed = make_inputs(
        final_update={"differences": (), "verdict_vs_dummy": "worse", "verdict_vs_linear": "inconclusive"}
    )
    model = build_report(changed)
    conclusion = _section(model, "conclusion")
    bullets = [b for b in conclusion["blocks"] if b["type"] == "bullets"]
    assert all(b["items"] for b in bullets), "no empty list"
    text = _section_text(model, "conclusion")
    assert "dummy との比較" in text and "（worse）" in text and "ベースラインより悪い" in text
    assert "linear との比較" in text and "（inconclusive）" in text
    assert "区間は未定義" in text and "+" not in text.split("dummy との比較")[1].split("\n")[0]
    table = _table_by_caption(model, "final", "ベースラインとの対の差")
    assert [(r[0], r[5].split("：")[0]) for r in table["rows"]] == [
        ("dummy", "worse"),
        ("linear", "inconclusive"),
    ]
    assert table["rows"][0][2] == "n/a"  # no difference was computed: never shown as 0
    assert {d["baseline"]: d["verdict"] for d in model["facts"]["differences"]} == {
        "dummy": "worse",
        "linear": "inconclusive",
    }


def test_s1_test_use_is_derived_from_the_stored_value() -> None:
    once = _section_text(build_report(make_inputs()), "conclusion")
    assert "test は1回だけ使った（test_evaluations = 1）" in once
    unused = build_report(make_inputs(final_update={"test_evaluations": 0}))
    for key in ("conclusion", "final", "limitations"):
        text = _section_text(unused, key)
        assert "1回だけ" not in text, key
        assert "test は評価されていない（test_evaluations = 0）" in text, key
    assert unused["facts"]["test_split_used_once"] is False and unused["facts"]["test_evaluations"] == 0
    assert "再学習し、test の使用を宣言" not in _section_text(unused, "final")


def test_s2_regression_without_residual_quantiles_records_a_skip_and_notes_it() -> None:
    reg = make_inputs(regression=True, final_update={"residual_quantiles": {}})
    specs, skipped = charts.plan_charts(final=reg.final, tune=reg.tune, task="regression")
    assert "residual_quantiles" not in {s.kind for s in specs}
    assert [(s.kind, s.reason) for s in skipped if s.kind == "residual_quantiles"] == [
        ("residual_quantiles", "no_data")
    ]
    model = build_report(reg)
    assert {"name": "residual_quantiles", "reason": "no_data"} in model["skipped_charts"]
    assert "residual_quantiles：" in _section_text(model, "final")
    # a classification with no class report skips both class charts the same way
    clf = make_inputs(final_update={"class_report": (), "confusion": ()})
    names = {s["name"] for s in build_report(clf)["skipped_charts"]}
    assert {"class_precision_recall", "confusion_matrix"} <= names
    # the charts that do not apply are not listed at all
    assert "residual_quantiles" not in names
