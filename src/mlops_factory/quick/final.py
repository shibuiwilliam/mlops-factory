"""The final evaluation of Quick modeling: the test split is used ONCE (design 18 section 5.10, protocol B1).

`run_final(ctx, inputs)` is the body of the `final` step (A06 wraps it in a `StepSpec`). The order is the
design's, and `ctx` (a `steps.StepContext`) is what persists the claim:

1. refit the best configuration and the two baselines (dummy, linear) on TRAIN + VALID: new feature plans
   are built and fitted on the concatenated frame (tree-type and linear-type), nothing is taken from test;
2. save every model and both feature files atomically below `models/` (`final_model.*`, `final_dummy.skops`,
   `final_linear.*`, `final_features_tree.skops`, `final_features_linear.skops`) and take the digest of each
   FILE;
3. declare the test split: `models = {"final", "dummy", "linear"}`, each value
   `metrics.model_bundle_digest(model file digest, feature file digest)`. `ctx.test_claim_action(models)`
   decides the branch and
   `ctx.claim_test(models)` persists the claim BEFORE the test X or y is touched (the test arrives through
   `FinalInputs.test`, which may be a callable that is called only after the claim, so that the order is
   visible and testable);
   Before the claim, and without reading a test value: the inputs are checked (metric, class order, best
   family), the shapes and split keys of an in-memory test are checked (group ids / time keys present, one
   per row, no missing value; a callable test is checked right after it is called), and the feature
   importance (train and valid only) is computed. A failure there leaves no claim, so nothing is used up.
4. the saved models predict on test (they are loaded back from the files and checked against the CLAIM held by
   the manifest, bundle digest by bundle digest, so what is claimed is what predicts: other files are
   `test_already_used`, a missing one `run_corrupt`, and nothing is predicted); the scores go to
   `steps/final_predictions.npz` atomically (numeric scores only, written byte-deterministically) and
   `ctx.save_predictions_digest` records the digest;
5. every number is computed from the SAVED predictions: the primary metric and the auxiliary metrics, the
   confidence interval (`cluster_bootstrap` for a group split with the test group ids, `block_bootstrap`
   for a time split with the test rows' time keys, which are REQUIRED, `paired_bootstrap` otherwise), the
   differences final - dummy and final - linear on the same resamples, and the verdicts (`better`, `worse`,
   `no_detectable_difference`, `inconclusive`: never a pass or a fail);
6. the result is returned (the runner writes `steps/final.json`).

The verdict comes from the interval alone (design 18 section 6.3): `metrics.verdict` on the paired interval
of `final - baseline`, so `better` / `worse` / `no_detectable_difference` / `inconclusive` are exactly the
rules of the design (fewer than 30 test rows, a test minority class below 5, an undefined metric or interval:
`inconclusive`). Known limitation (design 18 section 6.4): a percentile bootstrap around a biased point value
can say `better` on pure noise. The average precision of random scores is above the prevalence at small n, and
the dummy's AP is the prevalence, so `final - dummy` said `better` on noise in about 11% of simulated datasets
at n_test = 100 (nominal one-sided level 2.5%). A test smaller than `SMALL_SAMPLE_CAUTION_N` rows deserves
caution; this is exposed as a constant, the text of the report is the report step's. A label-permutation guard
was tried and removed: it is not in the design and it is miscalibrated for rmse / mae / log_loss / r2, where
the shuffled-label null depends on the dispersion of the predictions and made `worse` / `better` unreachable.

Resume. The branch follows the manifest: no claim -> the models are refitted and saved again (nothing about
test exists yet); a claim for the models on disk and no saved predictions -> the SAME models predict again
(`RECOMPUTE`: identical, not an adaptation to test); a claim and saved predictions -> the predictions are
reused and no model is called (`REUSE_PREDICTIONS`); a claim whose digests are not the digests of the files in
`models/` -> `QuickError(test_already_used)` (exit 1, not resumable). With a claim the models are NOT
refitted: the saved files are the claimed models. A missing file is `run_corrupt`.

The pipeline must not record the `models` artifact before this step finishes: this step rewrites `models/`
until the claim exists, and the claim's own digests (checked by `verify_run` against the result) are what
pins these files afterwards.

Feature importance (a diagnostic, never a reason for a decision; computed BEFORE the claim): the best
configuration fitted on TRAIN only (the search-stage model, with feature plans fitted on train) scored on
VALID; for every SOURCE column the raw column of the valid frame is permuted, transformed with the
train-fit plan and scored (`importance_repeats` = 5, fixed seed); the entry is named by the column's safe
name and position, never by a category value. The final model (refitted on train + valid) is not used for
it, because it has seen valid.

Label contract: `encode_target` makes the integer labels (binary: positive -> 1, else 0; multiclass: the index
in `class_order`, which is the order of the classes by count, most frequent first, equal counts in the sorted
order of the values; regression: the float target). Call it once on the whole prepared target and slice by
split, so that every split uses one `class_order`.
"""

from __future__ import annotations

import contextvars
import io
import itertools
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.quick import features, metrics, models
from mlops_factory.quick.errors import QuickError, Reason, safe_class_labels
from mlops_factory.quick.families import FamilyContext, Purpose, run_context
from mlops_factory.quick.limits import Limits
from mlops_factory.quick.manifest import atomic_write_bytes
from mlops_factory.quick.results import (
    ClassReport,
    ColumnRef,
    ColumnRoles,
    FinalResult,
    ImportanceEntry,
    SplitResult,
    TaskKind,
    TuneResult,
)
from mlops_factory.quick.steps import StepContext, TestClaimAction

N_BOOT = metrics.N_BOOT
IMPORTANCE_REPEATS = 5
SMALL_SAMPLE_CAUTION_N = 200  # a test with fewer rows: `better` can be said on noise (design 18 section 6.4)
MEMBERS: tuple[str, ...] = ("final", "dummy", "linear")  # the keys of the claim, in this order
_MODEL_STEMS = {"final": "final_model", "dummy": "final_dummy", "linear": "final_linear"}
_FEATURE_STEMS = {"tree": "final_features_tree", "linear": "final_features_linear"}
_RESIDUAL_QUANTILES = ((0.05, "q05"), (0.25, "q25"), (0.5, "q50"), (0.75, "q75"), (0.95, "q95"))
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
# whether the last `_search_stage` of this context was cut by the run's time (V06, a plugin family only)
_IMPORTANCE_CUT: contextvars.ContextVar[bool] = contextvars.ContextVar("quick_importance_cut", default=False)

__all__ = [
    "IMPORTANCE_REPEATS",
    "MEMBERS",
    "SMALL_SAMPLE_CAUTION_N",
    "FinalInputs",
    "SplitData",
    "TestData",
    "encode_target",
    "run_final",
]


# ------------------------------------------------------------------------------------------ the labels


def _bad(why: str) -> QuickError:
    return QuickError(Reason.internal_error, step="final", why=why)


def encode_target(
    y_raw: Sequence[Any] | np.ndarray | pd.Series,
    task: TaskKind,
    positive_value: Any | None = None,
    class_order: Sequence[Any] | None = None,
) -> tuple[np.ndarray, tuple[Any, ...]]:
    """The label contract: the model-ready target and the class order.

    - regression: the float64 target (`class_order` is `()`); a non-finite value is an error.
    - binary: `positive_value` (the profile's `positive_label` value) -> 1, the other class -> 0; with a
      `class_order` it must be `(negative, positive)` and the positive value is its second item. Any value
      outside the two classes is an error. Returns `(negative, positive)` as the class order.
    - multiclass: the index of the label in `class_order`; without one, the classes by count, most frequent
      first, equal counts in the sorted order of the values (the profile's order). A label that is not in
      `class_order` is an error.

    A missing target is an error (the profile dropped those rows). Errors are `QuickError(internal_error)`
    and never contain a label.
    """
    series = pd.Series(
        np.asarray(y_raw, dtype=object) if not isinstance(y_raw, pd.Series) else y_raw.to_numpy()
    )
    if task == "regression":
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        if not bool(np.isfinite(values).all()):
            raise _bad("target_not_finite")
        return values, ()
    if bool(series.isna().any()):
        raise _bad("target_missing")
    if task == "binary":
        return _encode_binary(series, positive_value, class_order)
    return _encode_multiclass(series, class_order)


def _encode_binary(
    series: pd.Series, positive_value: Any | None, class_order: Sequence[Any] | None
) -> tuple[np.ndarray, tuple[Any, ...]]:
    if class_order is not None:
        if len(class_order) != 2:
            raise _bad("class_order_not_two")
        negative, positive = class_order
    elif positive_value is None:
        raise _bad("positive_value_required")
    else:
        positive = positive_value
        others = [v for v in pd.unique(series) if v != positive]
        if len(others) > 1:
            raise _bad("binary_has_more_than_two_classes")
        negative = others[0] if others else None
    is_positive = (series == positive).to_numpy()
    # a split that holds only the positive class has no value for the other class
    is_negative = np.zeros(len(series), dtype=bool) if negative is None else (series == negative).to_numpy()
    if not bool((is_positive | is_negative).all()):
        raise _bad("label_not_in_binary_classes")
    return is_positive.astype(np.int64), (negative, positive)


def _encode_multiclass(
    series: pd.Series, class_order: Sequence[Any] | None
) -> tuple[np.ndarray, tuple[Any, ...]]:
    if class_order is None:
        counts = series.value_counts().sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        order: tuple[Any, ...] = tuple(counts.index)
    else:
        order = tuple(class_order)
    if len(order) < 2 or len(set(order)) != len(order):
        raise _bad("class_order_invalid")
    index = pd.Index(list(order)).get_indexer(series)
    if bool((index < 0).any()):
        raise _bad("label_not_in_class_order")
    return np.asarray(index, dtype=np.int64), order


# -------------------------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class SplitData:
    """The rows of one split of the prepared frame (all its columns, so the roles' positions apply) and the
    encoded target of those rows."""

    frame: pd.DataFrame
    y: np.ndarray


@dataclass(frozen=True)
class TestData:
    """The test rows in prepared-frame order, their encoded target, and what the interval method needs:
    `groups` (the test rows' group ids; a group split) or `time_order` (their time sort keys; a time split,
    REQUIRED there; ties are fine)."""

    __test__ = False  # not a pytest class

    frame: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray | None = None
    time_order: np.ndarray | None = None


@dataclass(frozen=True)
class FinalInputs:
    """Everything `run_final` needs.

    `test` may be the `TestData` or a callable returning it: the callable is called only after the claim is
    persisted (the first moment the design allows the test split to be touched). `roles` are the final roles
    (`profile.final_roles`); `class_order` comes from `encode_target` (it names the classes of the report;
    its length must be `n_classes` for classification); `tune` is the `TuneResult` (best family and
    parameters, `time_cut`). `n_boot` and `importance_repeats` are the design's 1000 and 5 unless a test
    shrinks them. `run_dir` and `project_root` (V05) give every model call its `families.FamilyContext`;
    `boosters_ok` (the pipeline's answer of `boosters.available_boosters()`, None: ask the probe) and `gates`
    say whether the chosen family can still be used (a resume in another environment): one that cannot is
    `QuickError(no_model)` with `why=family_unavailable`, before the test split is claimed.
    `before_call` (V06; the pipeline's kill switch check) runs before each model call of this step: before
    each refit, the search-stage fit, each importance column or batch, and each test prediction; a
    `QuickError` it raises stops the step. `deadline` (V06; a `time.monotonic()` value, the end of the run's
    `--minutes`) bounds the permutation importance of a family whose backend scores many matrices in one call
    (`predict_many`, the plugin families): see `_search_stage`. The families scored in this process ignore it.
    """

    task: TaskKind
    n_classes: int | None
    metric: str
    seed: int
    limits: Limits
    roles: ColumnRoles
    split: SplitResult
    class_order: tuple[Any, ...]
    train: SplitData
    valid: SplitData
    test: TestData | Callable[[], TestData]
    tune: TuneResult
    n_boot: int = N_BOOT
    importance_repeats: int = IMPORTANCE_REPEATS
    run_dir: Path | None = None
    project_root: Path | None = None
    boosters_ok: bool | None = None
    gates: Mapping[str, bool] | None = None
    before_call: Callable[[], None] | None = None
    deadline: float | None = None


def _checkpoint(inputs: FinalInputs) -> None:
    """The kill switch check between model calls (nothing when the caller gave none)."""
    if inputs.before_call is not None:
        inputs.before_call()


# ------------------------------------------------------------------------------------------ the models


@dataclass
class _Member:
    name: str
    family: str
    features_kind: str  # "tree" or "linear"

    def model_path(self, directory: Path) -> Path:
        return models.model_path(directory, _MODEL_STEMS[self.name], self.family)

    def features_path(self, directory: Path) -> Path:
        return directory / f"{_FEATURE_STEMS[self.features_kind]}{features.FEATURES_SUFFIX}"


def _best_family(inputs: FinalInputs) -> str:
    chosen = inputs.tune.best_family
    if chosen is None:
        raise _bad("tune_has_no_best_family")
    return models.linear_family(inputs.task) if chosen == "linear_baseline" else str(chosen)


def _check_family_usable(inputs: FinalInputs) -> None:
    """The chosen family must be registered and usable in THIS process (a resume may run where a plugin is
    no longer allowed or the boosters do not load): otherwise `no_model`, named, before the claim."""
    family = _best_family(inputs)
    answer = models.family_usable(family, inputs.boosters_ok, gates=inputs.gates)
    if not answer.ok:
        raise QuickError(
            Reason.no_model, why="family_unavailable", family=family, cause=answer.reason or "unavailable"
        )


def _members(inputs: FinalInputs) -> list[_Member]:
    best = _best_family(inputs)
    linear = models.linear_family(inputs.task)
    return [
        _Member("final", best, "linear" if models.needs_scaling(best) else "tree"),
        _Member("dummy", "dummy", "tree"),
        _Member("linear", linear, "linear"),
    ]


def _context(inputs: FinalInputs, family: str, label: str, purpose: Purpose) -> FamilyContext:
    return run_context(
        seed=inputs.seed,
        family=family,
        label=label,
        purpose=purpose,
        run_dir=inputs.run_dir,
        project_root=inputs.project_root,
    )


def _fresh(
    inputs: FinalInputs, member_name: str, family: str, purpose: Purpose = "final"
) -> models.QuickModel:
    """An unfitted model: the best configuration (`final`) or an untuned baseline."""
    n_jobs = inputs.limits.cpu_threads
    label = f"{purpose}-{member_name}".replace("_", "-")
    kwargs: dict[str, Any] = {
        "n_classes": inputs.n_classes,
        "profile": inputs.limits.profile,
        "context": _context(inputs, "dummy" if member_name == "dummy" else family, label, purpose),
    }
    if member_name == "dummy":
        return models.make_baseline("dummy", inputs.task, inputs.seed, n_jobs, **kwargs)
    if member_name == "linear" or inputs.tune.best_family == "linear_baseline":
        return models.make_baseline("linear", inputs.task, inputs.seed, n_jobs, **kwargs)
    params = cast("dict[str, float | int]", dict(inputs.tune.best_params))
    return models.make_model(family, inputs.task, params, inputs.seed, n_jobs, **kwargs)


def _plans(inputs: FinalInputs, frame: pd.DataFrame) -> dict[str, tuple[features.FittedFeatures, np.ndarray]]:
    """Both feature plans fitted on `frame` (tree-type and linear-type) with their matrices."""
    out: dict[str, tuple[features.FittedFeatures, np.ndarray]] = {}
    for kind in ("tree", "linear"):
        plan = features.build_feature_plan(inputs.roles, frame, for_linear=kind == "linear")
        out[kind] = features.fit_transform(plan, frame)
    return out


def _refit_and_save(inputs: FinalInputs, directory: Path) -> None:
    """Steps 1 and 2: fit on train + valid, then write the files (atomic). Test is not read."""
    frame = pd.concat([inputs.train.frame, inputs.valid.frame], ignore_index=True)
    y = np.concatenate([np.asarray(inputs.train.y), np.asarray(inputs.valid.y)])
    fitted = _plans(inputs, frame)
    directory.mkdir(parents=True, exist_ok=True)
    wanted: set[Path] = set()
    for kind, (feats, _matrix) in fitted.items():
        path = directory / f"{_FEATURE_STEMS[kind]}{features.FEATURES_SUFFIX}"
        features.save_features(feats, path)
        wanted.add(path)
    for member in _members(inputs):
        matrix = fitted[member.features_kind][1]
        _checkpoint(inputs)
        model = _fresh(inputs, member.name, member.family).fit(matrix, y)
        path, _digest = models.save_model(model, directory, _MODEL_STEMS[member.name])
        wanted.add(path)
    # a file of an earlier attempt with another family's suffix would sit in models/ unused: remove it
    for stem in _MODEL_STEMS.values():
        for suffix in models.model_suffixes():
            stale = directory / f"{stem}{suffix}"
            if stale not in wanted and stale.exists() and not stale.is_symlink():
                stale.unlink()


def _claim_digests(inputs: FinalInputs, directory: Path) -> dict[str, str]:
    """The bundle digest of each member, from the FILES as they are on disk."""
    out: dict[str, str] = {}
    for member in _members(inputs):
        try:
            model_digest = digest_file(member.model_path(directory))
            features_digest = digest_file(member.features_path(directory))
        except OSError:
            raise QuickError(Reason.run_corrupt, file="models", why="final_models_missing") from None
        out[member.name] = metrics.model_bundle_digest(model_digest, features_digest)
    return out


def _load_member(
    inputs: FinalInputs, member: _Member, directory: Path, claimed_digest: str
) -> tuple[models.QuickModel, Any]:
    """The saved model and features of a member, loaded back and checked against the CLAIMED digest.

    `claimed_digest` is the bundle digest the manifest's claim holds for this member (never one taken from the
    files just now): files that are not the claimed pair are `test_already_used` (another model than the one
    declared), a missing file is `run_corrupt`. The file digests that matched the claim are then passed to the
    loaders, which hash the bytes they actually read, so a swap after this check is refused too.
    """
    model_path = member.model_path(directory)
    features_path = member.features_path(directory)
    try:
        model_digest = digest_file(model_path)
        features_digest = digest_file(features_path)
    except OSError:
        raise QuickError(Reason.run_corrupt, file="models", why="final_models_missing") from None
    if metrics.model_bundle_digest(model_digest, features_digest) != claimed_digest:
        raise QuickError(Reason.test_already_used)
    model = models.load_model(
        model_path,
        family=member.family,
        task=inputs.task,
        seed=inputs.seed,
        n_jobs=inputs.limits.cpu_threads,
        profile=inputs.limits.profile,
        n_classes=inputs.n_classes,
        expected_digest=model_digest,
        context=_context(inputs, member.family, f"load-{member.name}", "load"),
    )
    return model, features.load_features(features_path, expected_digest=features_digest)


# ------------------------------------------------------------------------------------ the predictions


def _npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """An `.npz` with a fixed time stamp, so that the same scores are the same bytes (and the same digest)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(
                member, np.ascontiguousarray(arrays[name], dtype=np.float64), allow_pickle=False
            )
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, member.getvalue())
    return buffer.getvalue()


def _load_predictions(
    path: Path, n_rows: int, task: TaskKind, n_classes: int | None
) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            loaded = {name: np.asarray(archive[name]) for name in archive.files}
    except Exception:  # noqa: BLE001 - the library text is never kept
        raise QuickError(Reason.run_corrupt, file="final_predictions", why="predictions_unreadable") from None
    width = None if task != "multiclass" else int(n_classes or 0)
    ok = set(loaded) == set(MEMBERS) and all(
        a.dtype == np.float64
        and a.shape[0] == n_rows
        and (a.ndim == 1 if width is None else (a.ndim == 2 and a.shape[1] == width))
        for a in loaded.values()
    )
    if not ok:
        raise QuickError(Reason.run_corrupt, file="final_predictions", why="predictions_shape")
    return loaded


def _validate_test(inputs: FinalInputs, data: TestData) -> TestData:
    """The structure of the test rows: shapes and the split's keys, never a feature or a label value.

    The group ids of a group split and the time keys of a time split are REQUIRED, one per row and without a
    missing value (a key that cannot be ordered or grouped would fail after the predictions were made).
    """
    n = len(data.frame)
    if n != len(np.asarray(data.y)) or n == 0:
        raise _bad("test_rows_not_aligned")
    strategy = inputs.split.strategy
    if strategy == "time":
        _check_key(data.time_order, n, "time_order")
    if strategy == "group":
        _check_key(data.groups, n, "test_groups")
    return data


def _check_key(key: np.ndarray | None, n: int, what: str) -> None:
    if key is None:
        raise _bad(f"{what}_required")
    values = np.asarray(key)
    if values.ndim != 1 or len(values) != n:
        raise _bad(f"{what}_required")
    if bool(pd.isna(values).any()):
        raise _bad(f"{what}_has_missing")


def _test_data(inputs: FinalInputs) -> TestData:
    """The first read of the test split (after the claim when `inputs.test` is a callable)."""
    return _validate_test(inputs, inputs.test if isinstance(inputs.test, TestData) else inputs.test())


# ----------------------------------------------------------------------------------------- the metrics


def _without(values: Mapping[str, float | None], primary: str) -> dict[str, float | None]:
    return {k: v for k, v in values.items() if k != primary}


def _class_report(
    inputs: FinalInputs, y: np.ndarray, scores: np.ndarray
) -> tuple[tuple[ClassReport, ...], tuple[tuple[int, ...], ...]]:
    k = 2 if inputs.task == "binary" else int(inputs.n_classes or 0)
    if len(inputs.class_order) != k:
        raise _bad("class_order_length")
    labels = safe_class_labels(list(inputs.class_order))
    hard = metrics.hard_labels(inputs.task, scores)
    truth = np.asarray(y).astype(np.int64)
    matrix = np.zeros((k, k), dtype=np.int64)
    np.add.at(matrix, (truth, hard), 1)
    report = tuple(
        ClassReport(
            index=i,
            label=labels[i],
            support=int(matrix[i, :].sum()),
            predicted=int(matrix[:, i].sum()),
            true_positive=int(matrix[i, i]),
        )
        for i in range(k)
    )
    return report, tuple(tuple(int(v) for v in row) for row in matrix)


def _residual_quantiles(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    residual = np.asarray(y, dtype=np.float64) - np.asarray(scores, dtype=np.float64)
    residual = residual[np.isfinite(residual)]
    if residual.size == 0:
        return {}
    return {name: float(np.quantile(residual, q)) for q, name in _RESIDUAL_QUANTILES}


# --------------------------------------------------------------------------------------- the importance


def _search_stage(inputs: FinalInputs) -> tuple[float | None, tuple[ImportanceEntry, ...]]:
    """The best configuration fitted on TRAIN only, scored on VALID, and the permutation importance of every
    source column on valid. Neither the test split nor the final (train + valid) model is used. Whether the
    run's time cut the importance is left in `_IMPORTANCE_CUT` for `run_final` (the return value keeps the
    shape of M11)."""
    value, entries, cut = _search_stage_timed(inputs)
    _IMPORTANCE_CUT.set(cut)
    return value, entries


def _search_stage_timed(inputs: FinalInputs) -> tuple[float | None, tuple[ImportanceEntry, ...], bool]:
    """`_search_stage` and whether the run's time cut the importance (only for a backend with
    `predict_many`; the families scored in this process are never cut)."""
    task, metric, k = inputs.task, inputs.metric, inputs.n_classes
    family = _best_family(inputs)
    linear_type = models.needs_scaling(family)
    plan = features.build_feature_plan(inputs.roles, inputs.train.frame, for_linear=linear_type)
    fitted, x_train = features.fit_transform(plan, inputs.train.frame)
    member = "linear" if inputs.tune.best_family == "linear_baseline" else "final"
    _checkpoint(inputs)
    model = _fresh(inputs, member, family, "search_stage").fit(x_train, inputs.train.y)
    valid_frame = inputs.valid.frame
    y_valid = np.asarray(inputs.valid.y)
    sign = 1.0 if metrics.direction(metric) == "maximize" else -1.0  # a bigger drop in quality = bigger value
    rng = np.random.default_rng(np.random.SeedSequence([int(inputs.seed), zlib.crc32(b"quick-importance")]))
    backend = model.descriptor.backend
    if callable(getattr(backend, "predict_many", None)) and callable(getattr(backend, "batch_size", None)):
        return _batched_importance(inputs, model, fitted, y_valid, sign, rng)

    def score(frame: pd.DataFrame) -> float | None:
        return metrics.compute(
            task, metric, y_valid, model.predict_scores(features.transform(fitted, frame)), n_classes=k
        )

    base = score(valid_frame)
    entries: list[ImportanceEntry] = []
    for ref in inputs.roles.features:
        _checkpoint(inputs)
        drops: list[float] = []
        for _ in range(max(0, inputs.importance_repeats)):
            permutation = rng.permutation(
                len(valid_frame)
            )  # drawn even when `base` is undefined: fixed stream
            if base is None:
                continue
            shuffled = _permuted(valid_frame, ref, permutation)
            value = score(shuffled)
            if value is not None:
                drops.append(sign * (base - value))
        importance = float(np.mean(drops)) if drops else None
        entries.append(
            ImportanceEntry(source=ColumnRef(position=ref.position, name=ref.name), importance=importance)
        )
    return base, tuple(entries), False


def _permuted(valid_frame: pd.DataFrame, ref: ColumnRef, permutation: np.ndarray) -> pd.DataFrame:
    shuffled = valid_frame.copy(deep=False)
    column = valid_frame.iloc[:, ref.position].iloc[permutation]
    column.index = valid_frame.index
    shuffled.isetitem(ref.position, column)
    return shuffled


def _batched_importance(
    inputs: FinalInputs,
    model: models.QuickModel,
    fitted: features.FittedFeatures,
    y_valid: np.ndarray,
    sign: float,
    rng: np.random.Generator,
) -> tuple[float | None, tuple[ImportanceEntry, ...], bool]:
    """The importance of a family whose backend scores many matrices in one call (V06: a plugin family, one
    process per batch instead of one per column and repeat). The same permutation stream, the same
    arithmetic and the same entries as the in-process path; the valid matrix and the permuted ones are
    scored in batches of `backend.batch_size(...)` matrices. Before each batch the kill switch is checked and
    the run's `deadline`: when it has passed (or a batch runs out of the time left), the remaining columns get
    no value (`importance` None, as an undefined one) and the step records `time_cut` (the same flag as a cut
    search; no other text). A column is given a value only when all its repeats were scored."""
    from mlops_factory.plugins.errors import PluginFailed

    task, metric, k = inputs.task, inputs.metric, inputs.n_classes
    valid_frame = inputs.valid.frame
    refs = list(inputs.roles.features)
    repeats = max(0, inputs.importance_repeats)
    backend: Any = model.descriptor.backend
    context = replace(model.call_context, deadline=inputs.deadline)
    base_matrix = features.transform(fitted, valid_frame)
    width = int(k or 0) if task == "multiclass" else 1
    size = backend.batch_size(base_matrix.shape[0], base_matrix.shape[1], width)

    def jobs() -> Iterator[tuple[int | None, np.ndarray | None]]:
        yield None, None
        for index in range(len(refs)):
            for _ in range(repeats):
                yield index, rng.permutation(len(valid_frame))  # the in-process path's stream

    base: float | None = None
    values: dict[int, list[float | None]] = {i: [] for i in range(len(refs))}
    cut = False
    pending = jobs()
    while True:
        batch = list(itertools.islice(pending, size))
        if not batch:
            break
        _checkpoint(inputs)
        if inputs.deadline is not None and time.monotonic() >= inputs.deadline:
            cut = True
            break
        matrices = [
            base_matrix
            if index is None or perm is None
            else features.transform(fitted, _permuted(valid_frame, refs[index], perm))
            for index, perm in batch
        ]
        try:
            scored = backend.predict_many(model, matrices, context)
        except PluginFailed as err:
            if err.code != "timeout" or inputs.deadline is None:
                raise
            cut = True
            break
        for (index, _perm), scores in zip(batch, scored, strict=True):
            value = metrics.compute(task, metric, y_valid, scores, n_classes=k)
            if index is None:
                base = value
            else:
                values[index].append(value)
    entries: list[ImportanceEntry] = []
    for index, ref in enumerate(refs):
        drops = [sign * (base - v) for v in values[index] if base is not None and v is not None]
        complete = len(values[index]) == repeats
        importance = float(np.mean(drops)) if drops and complete else None
        entries.append(
            ImportanceEntry(source=ColumnRef(position=ref.position, name=ref.name), importance=importance)
        )
    return base, tuple(entries), cut


# ------------------------------------------------------------------------------------------- the step


def _check_inputs(inputs: FinalInputs) -> None:
    if inputs.task != "regression" and (inputs.n_classes is None or inputs.n_classes < 2):
        raise _bad("n_classes_required")
    if len(inputs.train.frame) != len(inputs.train.y) or len(inputs.valid.frame) != len(inputs.valid.y):
        raise _bad("rows_not_aligned")
    if inputs.n_boot < 1 or inputs.importance_repeats < 0:
        raise _bad("bad_repetitions")
    # everything that can be known before the test split is declared is checked here: a failure after the
    # claim would use up the test split (resume reuses the claim, it cannot make another one)
    metrics.metric_fn(inputs.task, inputs.metric, n_classes=inputs.n_classes)
    if inputs.task != "regression":
        expected = 2 if inputs.task == "binary" else int(inputs.n_classes or 0)
        if len(inputs.class_order) != expected:
            raise _bad("class_order_length")
    _check_family_usable(inputs)


def run_final(ctx: StepContext, inputs: FinalInputs) -> FinalResult:
    """The final step (see the module text for the order and the resume rules).

    Everything that needs only train and valid, and every check that does not read the test split, happens
    BEFORE the claim: the claim is persisted last, right before the first read of the test rows.
    """
    _check_inputs(inputs)
    if not callable(inputs.test):
        _validate_test(inputs, inputs.test)  # an in-memory test: its shapes and keys only, no value is read
    directory = ctx.paths.models_dir
    if ctx.manifest.test_claim is None:
        _refit_and_save(inputs, directory)  # steps 1 and 2
    claimed = _claim_digests(inputs, directory)
    action = ctx.test_claim_action(claimed)  # test_already_used when another model was claimed
    _IMPORTANCE_CUT.set(False)
    valid_value, importances = _search_stage(inputs)  # train and valid only: never after the claim
    importance_cut = _IMPORTANCE_CUT.get()
    if action is TestClaimAction.CLAIM:
        ctx.claim_test(claimed)  # step 3: persisted before any test X or y is touched
    test = _test_data(inputs)  # the first read of the test split
    y = np.asarray(test.y)
    path = ctx.paths.artifact_path("final_predictions")
    if action is TestClaimAction.REUSE_PREDICTIONS:
        scores = _load_predictions(path, len(y), inputs.task, inputs.n_classes)
    else:
        scores = _predict_and_save(ctx, inputs, test, directory, path)  # step 4
    predictions_digest = ctx.manifest.test_claim.predictions_digest if ctx.manifest.test_claim else None
    return _evaluate(
        inputs, test, scores, claimed, predictions_digest, valid_value, importances, importance_cut
    )  # steps 5, 6


def _predict_and_save(
    ctx: StepContext, inputs: FinalInputs, test: TestData, directory: Path, path: Path
) -> dict[str, np.ndarray]:
    claim = ctx.manifest.test_claim
    if claim is None:  # cannot happen after `claim_test`; never predict without a claim
        raise QuickError(Reason.run_corrupt, file="final_predictions", why="no_claim")
    scores: dict[str, np.ndarray] = {}
    for member in _members(inputs):
        model, feats = _load_member(inputs, member, directory, claim.model_digests[member.name])
        _checkpoint(inputs)
        scores[member.name] = model.predict_scores(features.transform(feats, test.frame))
    atomic_write_bytes(path, _npz_bytes(scores))
    ctx.save_predictions_digest(digest_file(path))
    return {name: np.asarray(a, dtype=np.float64) for name, a in scores.items()}


def _evaluate(
    inputs: FinalInputs,
    test: TestData,
    scores: Mapping[str, np.ndarray],
    claimed: Mapping[str, str],
    predictions_digest: str | None,
    valid_value: float | None,
    importances: tuple[ImportanceEntry, ...],
    importance_cut: bool = False,
) -> FinalResult:
    task, metric, k = inputs.task, inputs.metric, inputs.n_classes
    y = np.asarray(test.y)
    final_scores = scores["final"]
    common: dict[str, Any] = {
        "strategy": inputs.split.strategy,
        "seed": inputs.seed,
        "n_classes": k,
        "groups": test.groups,
        "time_order": test.time_order,
        "n_boot": inputs.n_boot,
    }
    interval = metrics.interval(task, metric, y, final_scores, **common)
    differences = metrics.paired_differences(
        task, metric, y, final_scores, {"dummy": scores["dummy"], "linear": scores["linear"]}, **common
    )
    all_final = metrics.compute_all(task, y, final_scores, n_classes=k)
    class_report: tuple[ClassReport, ...] = ()
    confusion: tuple[tuple[int, ...], ...] = ()
    residuals: dict[str, float] = {}
    if task == "regression":
        residuals = _residual_quantiles(y, final_scores)
    else:
        class_report, confusion = _class_report(inputs, y, final_scores)
    if valid_value is None:
        valid_value = inputs.tune.best_value
    return FinalResult(
        primary_metric=metric,
        direction=metrics.direction(metric),
        best_family=cast("Any", inputs.tune.best_family),
        n_test=len(y),
        test_value=all_final[metric],
        dummy_value=metrics.compute(task, metric, y, scores["dummy"], n_classes=k),
        linear_value=metrics.compute(task, metric, y, scores["linear"], n_classes=k),
        valid_value=valid_value,
        auxiliary=_without(all_final, metric),
        interval=interval,
        differences=(differences["dummy"], differences["linear"]),
        verdict_vs_dummy=differences["dummy"].verdict,
        verdict_vs_linear=differences["linear"].verdict,
        importances=importances,
        model_digests=dict(claimed),
        predictions_digest=predictions_digest,
        test_evaluations=1,
        strategy=inputs.split.strategy,
        n_valid=len(inputs.valid.y),
        minority_count=metrics.minority_count(task, y, n_classes=k),
        baseline_auxiliary={
            name: _without(metrics.compute_all(task, y, scores[name], n_classes=k), metric)
            for name in ("dummy", "linear")
        },
        class_report=class_report,
        confusion=confusion,
        residual_quantiles=residuals,
        time_cut=inputs.tune.time_cut or importance_cut,
        valid_value_optimistic=True,
        importance_model="search_stage_train_only",
        importance_repeats=inputs.importance_repeats,
    )
