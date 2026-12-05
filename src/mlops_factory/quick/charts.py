"""The figures of a Quick modeling report (design 18 section 9.1, 9.4; task A05).

Two parts, so that the report and the figures agree on what exists:

- `plan_charts(...)` is a pure function of the stored results. It returns the `ChartSpec`s that can be drawn
  (every number in a spec is an aggregate: a metric, a count, a quantile) and the charts that are skipped
  with a reason code. A chart is skipped when its data is undefined; an undefined value is never drawn as
  zero (a bar with no value is left out and marked "n/a").
- `render_chart(spec)` draws one spec with matplotlib's `Agg` backend (selected before `pyplot` is imported)
  and returns PNG bytes. The bytes are a function of the spec alone: fixed figure size and dpi, the
  default bundled font, and no `Software` / time metadata in the file.

Axis names and tick labels follow the report's safe-name rule (design 18 section 9.4): a column name is shown
only if it matches `^[A-Za-z0-9_.\\- ]{1,80}$`, otherwise it is `col_<position>`; a class label only if it
matches the label rule, otherwise `class_<k>`. The labels in the stored results already passed those rules;
the drawing checks them again so that a spec built by hand cannot put anything else on an axis. The text on a
figure is English (the bundled font has no Japanese glyphs); the report's captions explain the figures.
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from mlops_factory.quick.errors import MAX_LABEL_CHARS, SAFE_LABEL_RE, SAFE_NAME_RE
from mlops_factory.quick.families import FAMILY_NAME_RE
from mlops_factory.quick.results import (
    ClassReport,
    FinalResult,
    ImportanceEntry,
    TaskKind,
    TrialPoint,
    TuneResult,
)

ChartKind = Literal[
    "baseline_vs_final",
    "search_progress",
    "feature_importance",
    "class_precision_recall",
    "confusion_matrix",
    "residual_quantiles",
]
SkipReason = Literal["test_value_undefined", "no_valid_trial_value", "no_importance", "no_data"]

FIGURE_SIZE = (6.4, 4.0)  # inches
DPI = 100
MAX_IMPORTANCE_BARS = 15
MAX_ANNOTATED_CLASSES = 12  # a confusion matrix of more classes is drawn without the numbers in the cells
_AXIS_LABEL_CHARS = 40
_FAMILY_RE = FAMILY_NAME_RE  # the shape of a family word (`families`); anything else is drawn as `other`

__all__ = [
    "DPI",
    "FIGURE_SIZE",
    "ChartSpec",
    "SkippedChart",
    "plan_charts",
    "render_chart",
    "safe_axis_name",
]


@dataclass(frozen=True)
class ChartSpec:
    """One figure: the file stem (`name`), the English figure title, and the aggregates to draw."""

    name: str
    kind: ChartKind
    title: str
    xlabel: str
    ylabel: str
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def file(self) -> str:
        return f"charts/{self.name}.png"


@dataclass(frozen=True)
class SkippedChart:
    """A chart whose data is undefined: it is not drawn, and the report says why."""

    name: str
    kind: ChartKind
    reason: SkipReason


# ------------------------------------------------------------------------------------------ the names


def safe_axis_name(name: object, index: int, *, label: bool = False) -> str:
    """The text of one tick label: a safe name (or class label) shortened to a few characters, else
    `col_<index>` (`class_<index>` for a class label). Never a part of an unsafe string."""
    if label:
        ok = isinstance(name, str) and len(name) <= MAX_LABEL_CHARS and SAFE_LABEL_RE.fullmatch(name)
        text = name if ok and isinstance(name, str) else f"class_{index}"
    else:
        text = name if isinstance(name, str) and SAFE_NAME_RE.fullmatch(name) else f"col_{index}"
    return text if len(text) <= _AXIS_LABEL_CHARS else text[: _AXIS_LABEL_CHARS - 3] + "..."


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _direction_phrase(direction: str) -> str:
    return "lower is better" if direction == "minimize" else "higher is better"


# ------------------------------------------------------------------------------------------ the plan


def plan_charts(
    *,
    final: FinalResult,
    tune: TuneResult,
    task: TaskKind | None = None,
) -> tuple[list[ChartSpec], list[SkippedChart]]:
    """The figures of a report, from the stored results only.

    The charts that do not apply to the task (a confusion matrix for a regression, the residual quantiles
    for a classification) are not listed at all; a chart that applies but has no defined data is skipped
    with a reason. Pass `task` (the report does): the task decides which family applies, so an empty
    class report or empty residual quantiles is a recorded skip and not a silent absence. The baseline
    values drawn are the TEST values of `final` (the baselines refitted on train + valid, like the final
    model).
    """
    specs: list[ChartSpec] = []
    skipped: list[SkippedChart] = []
    for spec in (
        _baseline_vs_final(final),
        _search_progress(final, tune),
        _feature_importance(final),
    ):
        if isinstance(spec, SkippedChart):
            skipped.append(spec)
        else:
            specs.append(spec)

    if task is not None:
        regression, classification = task == "regression", task != "regression"
    else:  # without the task: what the result holds decides
        regression = bool(final.residual_quantiles)
        classification = bool(final.class_report or final.confusion)
    if regression:
        res = _residual_quantiles(final)  # empty quantiles: skipped with a reason, like a classification
        (skipped if isinstance(res, SkippedChart) else specs).append(res)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    elif classification:
        rows = sorted(final.class_report, key=lambda c: c.index)
        for chart in (_class_precision_recall(rows), _confusion(rows, final.confusion)):
            (skipped if isinstance(chart, SkippedChart) else specs).append(chart)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    return specs, skipped


def _baseline_vs_final(final: FinalResult) -> ChartSpec | SkippedChart:
    kind: ChartKind = "baseline_vs_final"
    value = _finite(final.test_value)
    if value is None:
        return SkippedChart("baseline_vs_final", kind, "test_value_undefined")
    interval = final.interval
    lo = _finite(interval.lo)
    hi = _finite(interval.hi)
    has_interval = not interval.undefined and lo is not None and hi is not None
    return ChartSpec(
        name="baseline_vs_final",
        kind=kind,
        title=f"Test {final.primary_metric}: baselines vs final",
        xlabel="model (refitted on train + valid)",
        ylabel=f"test {final.primary_metric} ({_direction_phrase(final.direction)})",
        data={
            "labels": ["dummy", "linear", "final"],
            "values": [_finite(final.dummy_value), _finite(final.linear_value), value],
            "interval": {"lo": lo, "hi": hi, "method": interval.method} if has_interval else None,
        },
    )


def _search_progress(final: FinalResult, tune: TuneResult) -> ChartSpec | SkippedChart:
    kind: ChartKind = "search_progress"
    points: list[TrialPoint] = [
        p for p in tune.history if p.state == "complete" and _finite(p.value) is not None
    ]
    if not points:
        return SkippedChart("search_progress", kind, "no_valid_trial_value")
    values = [float(p.value) for p in points]  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    best: list[float] = []
    for v in values:
        if not best:
            best.append(v)
        else:
            best.append(min(best[-1], v) if tune.direction == "minimize" else max(best[-1], v))
    return ChartSpec(
        name="search_progress",
        kind=kind,
        title=f"Search progress: valid {final.primary_metric} per trial (optimistic)",
        xlabel="completed trial (search order)",
        ylabel=f"valid {final.primary_metric} (optimistic, {_direction_phrase(tune.direction)})",
        data={
            "families": [p.family if _FAMILY_RE.fullmatch(p.family) else "other" for p in points],
            "values": values,
            "best_so_far": best,
        },
    )


def _feature_importance(final: FinalResult) -> ChartSpec | SkippedChart:
    kind: ChartKind = "feature_importance"
    entries: list[ImportanceEntry] = [e for e in final.importances if _finite(e.importance) is not None]
    if not entries:
        return SkippedChart("feature_importance", kind, "no_importance")
    entries.sort(key=lambda e: (-float(e.importance or 0.0), e.source.position))
    top = entries[:MAX_IMPORTANCE_BARS]
    return ChartSpec(
        name="feature_importance",
        kind=kind,
        title="Permutation importance per source column (diagnostic, not causal)",
        xlabel=f"drop in valid {final.primary_metric} when the column is permuted",
        ylabel="source column",
        data={
            "labels": [safe_axis_name(e.source.name, e.source.position) for e in top],
            "values": [float(e.importance) for e in top],  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            "model": "search-stage model, train only",
        },
    )


def _class_precision_recall(rows: Sequence[ClassReport]) -> ChartSpec | SkippedChart:
    kind: ChartKind = "class_precision_recall"
    if not rows:
        return SkippedChart("class_precision_recall", kind, "no_data")
    precision = [r.true_positive / r.predicted if r.predicted > 0 else None for r in rows]
    recall = [r.true_positive / r.support if r.support > 0 else None for r in rows]
    if all(v is None for v in precision) and all(v is None for v in recall):
        return SkippedChart("class_precision_recall", kind, "no_data")
    return ChartSpec(
        name="class_precision_recall",
        kind=kind,
        title="Precision and recall per class (test)",
        xlabel="class",
        ylabel="score (0 to 1; n/a where undefined)",
        data={
            "labels": [safe_axis_name(r.label, r.index, label=True) for r in rows],
            "precision": precision,
            "recall": recall,
        },
    )


def _confusion(rows: Sequence[ClassReport], matrix: Sequence[Sequence[int]]) -> ChartSpec | SkippedChart:
    kind: ChartKind = "confusion_matrix"
    k = len(matrix)
    if k == 0 or any(len(r) != k for r in matrix):
        return SkippedChart("confusion_matrix", kind, "no_data")
    names = (
        [safe_axis_name(r.label, r.index, label=True) for r in rows]
        if len(rows) == k
        else [f"class_{i}" for i in range(k)]
    )
    return ChartSpec(
        name="confusion_matrix",
        kind=kind,
        title="Confusion matrix (test, counts)",
        xlabel="predicted class",
        ylabel="true class",
        data={"labels": names, "counts": [[int(c) for c in r] for r in matrix]},
    )


def _residual_quantiles(final: FinalResult) -> ChartSpec | SkippedChart:
    kind: ChartKind = "residual_quantiles"
    order = ("q05", "q25", "q50", "q75", "q95")
    levels = [int(q[1:]) for q in order if q in final.residual_quantiles]
    values = [final.residual_quantiles[q] for q in order if q in final.residual_quantiles]
    if not values:
        return SkippedChart("residual_quantiles", kind, "no_data")
    return ChartSpec(
        name="residual_quantiles",
        kind=kind,
        title="Residual quantiles (test)",
        xlabel="residual quantile (%)",
        ylabel="residual (y - prediction)",
        data={"levels": levels, "values": [float(v) for v in values]},
    )


# ------------------------------------------------------------------------------------------ drawing


@contextmanager
def _quiet_matplotlib() -> Generator[None]:
    """matplotlib logs "building the font cache" at WARNING on its first use after a fresh HOME, and an unset
    handler writes it to stderr. The CLI's stderr is a reason code at most (design 18 section 3.4), so the
    library logger is raised to ERROR while a chart is drawn and put back afterwards."""
    logger = logging.getLogger("matplotlib")
    previous = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(previous)


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")  # before pyplot: a headless, deterministic backend
    import matplotlib.pyplot as plt

    return plt


def render_chart(spec: ChartSpec) -> bytes:
    """The PNG bytes of one chart. The same spec gives the same bytes."""
    with _quiet_matplotlib():
        return _render(spec)


def _render(spec: ChartSpec) -> bytes:
    plt = _pyplot()
    drawers = {
        "baseline_vs_final": _draw_baseline_vs_final,
        "search_progress": _draw_search_progress,
        "feature_importance": _draw_feature_importance,
        "class_precision_recall": _draw_class_precision_recall,
        "confusion_matrix": _draw_confusion,
        "residual_quantiles": _draw_residual_quantiles,
    }
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    try:
        drawers[spec.kind](fig, ax, spec)
        ax.set_title(spec.title, fontsize=9)
        if spec.kind != "confusion_matrix":
            ax.set_xlabel(spec.xlabel, fontsize=8)
            ax.set_ylabel(spec.ylabel, fontsize=8)
        fig.tight_layout()
        buffer = io.BytesIO()
        # no `Software` entry and no time: the file is a function of the spec
        fig.savefig(buffer, format="png", dpi=DPI, metadata={"Software": None})
        return buffer.getvalue()
    finally:
        plt.close(fig)


def _draw_baseline_vs_final(fig: Any, ax: Any, spec: ChartSpec) -> None:
    labels: list[str] = list(spec.data["labels"])
    values: list[float | None] = list(spec.data["values"])
    colors = ["#9e9e9e", "#6f9fd8", "#2f6f3e"]
    for x, value in enumerate(values):
        if value is None:  # undefined: no bar (never a bar of height 0)
            ax.text(x, 0.0, "n/a", ha="center", va="bottom", fontsize=8, transform=ax.get_xaxis_transform())
            continue
        ax.bar(x, value, color=colors[x % len(colors)], width=0.6)
        ax.text(x, value, f"{value:.4f}", ha="center", va="bottom", fontsize=7)
    interval = spec.data.get("interval")
    final_value = values[-1]
    if interval is not None and final_value is not None:
        x = len(values) - 1
        ax.errorbar(
            x,
            final_value,
            yerr=[[max(0.0, final_value - interval["lo"])], [max(0.0, interval["hi"] - final_value)]],
            color="black",
            capsize=5,
            linewidth=1,
        )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0.0, color="#cccccc", linewidth=0.5)


def _draw_search_progress(fig: Any, ax: Any, spec: ChartSpec) -> None:
    families: list[str] = list(spec.data["families"])
    values: list[float] = list(spec.data["values"])
    best: list[float] = list(spec.data["best_so_far"])
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#7f7f7f"]
    names = sorted(set(families))
    for i, fam in enumerate(names):
        xs = [n + 1 for n, f in enumerate(families) if f == fam]
        ys = [v for v, f in zip(values, families, strict=True) if f == fam]
        ax.scatter(xs, ys, s=18, color=palette[i % len(palette)], label=fam)
    ax.plot(range(1, len(best) + 1), best, color="black", linewidth=1, label="best so far")
    ax.legend(fontsize=7)


def _draw_feature_importance(fig: Any, ax: Any, spec: ChartSpec) -> None:
    labels: list[str] = list(spec.data["labels"])
    values: list[float] = list(spec.data["values"])
    positions = list(range(len(labels)))
    ax.barh(positions, values, color="#6f9fd8")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()  # the largest at the top
    ax.axvline(0.0, color="#cccccc", linewidth=0.5)


def _draw_class_precision_recall(fig: Any, ax: Any, spec: ChartSpec) -> None:
    labels: list[str] = list(spec.data["labels"])
    precision: list[float | None] = list(spec.data["precision"])
    recall: list[float | None] = list(spec.data["recall"])
    width = 0.38
    for x, (p, r) in enumerate(zip(precision, recall, strict=True)):
        for offset, value, color in ((-width / 2, p, "#2f6f3e"), (width / 2, r, "#6f9fd8")):
            if value is None:
                ax.text(x + offset, 0.0, "n/a", ha="center", va="bottom", fontsize=6, rotation=90)
            else:
                ax.bar(x + offset, value, width=width, color=color)
    ax.bar([], [], color="#2f6f3e", label="precision")
    ax.bar([], [], color="#6f9fd8", label="recall")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        labels, fontsize=7, rotation=45 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center"
    )
    ax.legend(fontsize=7)


def _draw_confusion(fig: Any, ax: Any, spec: ChartSpec) -> None:
    labels: list[str] = list(spec.data["labels"])
    counts: list[list[int]] = list(spec.data["counts"])
    image = ax.imshow(counts, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax)
    k = len(labels)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, fontsize=7, rotation=45 if k > 6 else 0, ha="right" if k > 6 else "center")
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel(spec.xlabel, fontsize=8)
    ax.set_ylabel(spec.ylabel, fontsize=8)
    if k <= MAX_ANNOTATED_CLASSES:
        peak = max((max(row) for row in counts), default=0)
        for i, row in enumerate(counts):
            for j, c in enumerate(row):
                ax.text(
                    j,
                    i,
                    str(c),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if c > peak / 2 else "black",
                )


def _draw_residual_quantiles(fig: Any, ax: Any, spec: ChartSpec) -> None:
    levels: list[int] = list(spec.data["levels"])
    values: list[float] = list(spec.data["values"])
    ax.plot(levels, values, marker="o", color="#2f6f3e")
    ax.axhline(0.0, color="#cccccc", linewidth=0.5)
    ax.set_xticks(levels)
