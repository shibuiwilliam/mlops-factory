"""What the Tracking screens may show of an MLflow store (Y32, ADR-0077 decision 2, design 17 section 8.2).

Every string of the store (an experiment, run, registry model or alias name, a parameter, tag or metric name,
a parameter or tag value) is untrusted: it is shown only when it is a word of a closed vocabulary or an
identifier of an exact shape that the factory writes. The rules, in one place:

* an **experiment** is shown when it is `Default`, a case or `quick/<run id>`; a **run** name when it is a
  factory trial key; a **registered model** when it is `<case>-<model of that case>`; an **alias** when it
  is one of the aliases the factory sets. Anything else is the marker `text-sha256:<16 hex>` of its bytes;
* a **parameter**, **tag** or **metric** is listed only when its name is on the allowlist below (the names
  the factory writes, plus a few prefix families whose suffix has the shape of a plain identifier). One with
  another name is not listed at all and is only counted;
* the **value** of a listed parameter or tag is shown when it is a number (at most 12 integer digits), a
  boolean, a digest, a word of the factory's vocabularies or an identifier of the shape its name expects;
  anything else is its marker. A metric's value is a number (never a string).

KNOWN LIMIT: the suffix of a prefix family (`hp.<name>`, `best_param.<name>`, `cleaning.<stage>.<reason>`) is
checked for shape, not for meaning: a name that looks like plain words is shown.

The words are copied from their owners (`cases.*`, `quick.*`, `contracts.manifests`); a test compares them.
The quick families are the exception (V05): a family is declared by a descriptor, so a quick family word is
accepted by its shape, the one definition `quick.families.FAMILY_NAME_BODY` (in a trial key, and as the value
of the parameters `family` and `best_family`); `QUICK_FAMILIES` stays as the words of M11.
"""

from __future__ import annotations

import math
import re

from mlops_factory.quick.families import FAMILY_NAME_BODY, FAMILY_NAME_MAX

from . import vocab
from .build import marker

CASES = vocab.CASE_RECORD_NAMES  # MLflow holds the names records were written with: the old and the new

MARK = r"text-sha256:[0-9a-f]{16}"
RUN_HEX = r"[0-9a-f]{32}"
QUICK_RUN = r"[0-9]{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
DIGEST = r"sha256:[0-9a-f]{64}"
_CASE_ALT = "|".join(CASES)

# ----------------------------------------------------------------------------- the factory's own words

# the model directories of the stages of each case (`cases.<case>.STAGE_MODELS`)
MODEL_DIRS: tuple[str, ...] = (
    "baseline",
    "cnn",
    "hgb",
    "iforest",
    "item-cosine",
    "lightgbm",
    "logreg",
    "minilm",
    "mobilenet",
    "svd-32",
    "tfidf",
    "xgboost",
)
# the families of the case models (`cases.<case>.models.FAMILIES`) and of quick modeling
FAMILY_WORDS: tuple[str, ...] = (
    "amount_threshold_rule",
    "class_weighted_hist_gradient_boosting",
    "class_weighted_logistic_regression",
    "frozen_minilm_logistic_regression",
    "frozen_mobilenetv3_small_head",
    "hgb",
    "hist_gradient_boosting_regressor_lags",
    "isolation_forest",
    "lightgbm",
    "lightgbm_classifier_native_booster",
    "lightgbm_regressor_native_booster",
    "linear_baseline",
    "logistic",
    "logistic_regression_pixels",
    "ridge",
    "robust_mahalanobis_distance",
    "seasonal_naive_168h",
    "small_cnn",
    "sparse_item_item_cosine",
    "tfidf_logistic_regression",
    "train_popularity",
    "truncated_svd_32",
    "xgboost",
    "xgboost_classifier_native_booster",
    "xgboost_regressor_native_booster",
)
QUICK_FAMILIES: tuple[str, ...] = ("logistic", "ridge", "hgb", "lightgbm", "xgboost", "linear_baseline")
QUICK_METRICS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "f1",
    "log_loss",
    "accuracy",
    "macro_f1",
    "mae",
    "rmse",
    "r2",
)
QUICK_VERDICTS: tuple[str, ...] = ("better", "worse", "no_detectable_difference", "inconclusive")
QUICK_TASKS: tuple[str, ...] = ("binary", "multiclass", "regression")
QUICK_STRATEGIES: tuple[str, ...] = ("time", "group", "stratified", "random")
QUICK_TRIAL_STATES: tuple[str, ...] = ("complete", "fail", "pruned")
STATUS_WORDS: tuple[str, ...] = (
    "approved",
    "derived_on_dev_from_the_proposed_review_cap",
    "ok",
    "pending",
    "proposal_pending_business_owner",
    "synthetic_assumption_pending_business_owner",
    "unknown",
)
FIXED_WORDS: tuple[str, ...] = (
    # score directions, policies, rules (the case packages' constants)
    "argmax_of_class_probabilities",
    "higher_is_more_anomalous",
    "higher_is_more_likely_fraud",
    "higher_is_more_likely_spam",
    "log1p_invoices",
    "score_desc,train_popularity_desc,stock_code_asc",
    "score_gte_threshold",
    "spam_if_spam_score_gte_threshold",
    # models, backbones, encoders and preprocessing
    "anomaly-features/1",
    "apache-2.0",
    "balanced",
    "forecast-features/1",
    "fraud-features/1",
    "mean",
    "mobilenetv3_small_100",
    "model-all-minilm-l6-v2",
    "model-mobilenetv3_small_100",
    "nlp-text/1",
    "none",
    "recommendation-history/1",
    "seasonal-naive/1",
    "squared_error",
    "timm",
    "train_only_hflip",
    "vision-mobilenet/1",
    "vision-mobilenet/2",
    "vision-pixels/1",
    # run, split and interval words
    "baseline",
    "block_bootstrap",
    "cluster_bootstrap",
    "cpu",
    "dummy",
    "extended",
    "final",
    "linear",
    "lite",
    "mps",
    "paired_bootstrap",
    "standard",
    "trial",
)
PARAM_WORDS: frozenset[str] = frozenset(
    (
        *FIXED_WORDS,
        *STATUS_WORDS,
        *FAMILY_WORDS,
        *MODEL_DIRS,
        *vocab.ALL_MODELS,
        *CASES,
        *QUICK_METRICS,
        *QUICK_TASKS,
        *QUICK_STRATEGIES,
    )
)
CI_WORDS: tuple[str, ...] = ("none", "cluster_bootstrap", "paired_bootstrap", "block_bootstrap")
STEP_WORDS: tuple[str, ...] = ("baseline", "trial", "final")
FAILURE_WORDS: tuple[str, ...] = (
    "spec_unclear",
    "data_violation",
    "implementation_bug",
    "dependency_environment",
    "compute_resource",
    "device_error",
    "no_statistical_improvement",
    "policy_denied",
    "timeout",
    "cancelled",
    "infrastructure_transient",
    "lost",
)
ALIASES: tuple[str, ...] = ("live", "champion", "challenger")

# ----------------------------------------------------------------------------- shapes

_DIR_ALT = "|".join(re.escape(m) for m in sorted(MODEL_DIRS, key=len, reverse=True))
_FAMILY_ALT = FAMILY_NAME_BODY  # V05: any quick family by its shape (the M11 words are of that shape)
QUICK_FAMILY_RX = re.compile(FAMILY_NAME_BODY)
QUICK_FAMILY_PARAMS: frozenset[str] = frozenset({"family", "best_family"})
TRIAL_KEYS: tuple[str, ...] = (
    rf"(?:{_CASE_ALT})-(?:{_DIR_ALT})-[0-9a-f]{{20}}",
    rf"quick-{QUICK_RUN}-(?:baseline-(?:dummy|linear)|final|(?:{_FAMILY_ALT})-trial-[0-9]{{3,5}})",
    r"trial-toy-[0-9]{1,4}",
)
TRIAL_KEY_RX = re.compile("|".join(TRIAL_KEYS))
RUN_HEX_RX = re.compile(RUN_HEX)
QUICK_RUN_RX = re.compile(QUICK_RUN)
DIGEST_RX = re.compile(DIGEST)
# a number: at most 12 integer digits and no leading zero (a longer run of digits is an identifier)
NUMBER_RX = re.compile(r"-?(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,20})?(?:[eE][+-]?[0-9]{1,3})?")
REVISION_RX = re.compile(r"[0-9a-f]{40}")
INT_LIST_RX = re.compile(r"[0-9]{1,5}(?:,[0-9]{1,5}){0,15}")
_SUFFIX = r"[A-Za-z_][A-Za-z0-9_]{0,40}"
MAX_PARAM_SETTING = 80  # the longest text a parameter's value may be shown as


def _plain_suffix(text: str) -> bool:
    """A suffix of a prefix family: it starts with a letter or `_`, is not digit-heavy (`vocab.digit_heavy`,
    the rule of every name that could come from data) and is not secret-shaped."""
    return (
        re.fullmatch(_SUFFIX, text) is not None
        and not vocab.digit_heavy(text)
        and vocab.SECRET_SHAPE.search(text) is None
        and vocab.SECRET_SHAPE.search(text.replace("_", "")) is None  # `api_key` is `apikey`
    )


# ----------------------------------------------------------------------------- the names of entities

DEFAULT_EXPERIMENT = "Default"
EXPERIMENT_NAME_PATTERN = rf"^(?:Default|{_CASE_ALT}|quick/{QUICK_RUN}|{MARK})$"
RUN_NAME_PATTERN = rf"^(?:{'|'.join(TRIAL_KEYS)}|{MARK})$"
_MODEL_NAMES: tuple[str, ...] = tuple(
    f"{name}-{model}"
    for case, models in vocab.CASE_MODELS.items()
    for name in vocab.case_names(case)
    for model in models
)
MODEL_NAME_PATTERN = rf"^(?:{'|'.join(re.escape(n) for n in _MODEL_NAMES)}|{MARK})$"
ALIAS_PATTERN = rf"^(?:{'|'.join(ALIASES)}|{MARK})$"


def shown_experiment(name: str) -> tuple[str, str, str | None, str | None]:
    """(the shown name, its kind, its case, its quick run id)."""
    if name == DEFAULT_EXPERIMENT:
        return name, "default", None, None
    if name in CASES:
        return name, "case", vocab.case_word(name), None
    if name.startswith("quick/") and QUICK_RUN_RX.fullmatch(name[len("quick/") :]):
        return name, "quick", None, name[len("quick/") :]
    return marker(name), "other", None, None


def shown_run_name(name: str) -> str:
    return name if TRIAL_KEY_RX.fullmatch(name) else marker(name)


def shown_model(name: str) -> tuple[str, str | None]:
    """(the shown name, the case it belongs to)."""
    if name in _MODEL_NAMES:
        return name, vocab.case_word(next(c for c in CASES if name.startswith(f"{c}-")))
    return marker(name), None


def shown_alias(name: str) -> str:
    return name if name in ALIASES else marker(name)


# ----------------------------------------------------------------------------- parameters

PARAM_NAMES: tuple[str, ...] = (
    "alert_rate_cap",
    "alert_rate_cap_status",
    "asof_probes",
    "asof_request_parity_rows",
    "assignment_digest",
    "augmentation.train",
    "best_family",
    "burn_in_days",
    "catalog_digest",
    "catalog_size",
    "chunk_size",
    "code_digest",
    "crossing_groups",
    "daily_review_cap",
    "data_sha256",
    "device",
    "excluded_burn_in",
    "excluded_label_after_cutoff",
    "excluded_missing_required_lags",
    "excluded_no_label_event",
    "excluded_train_failures",
    "fallback_rule",
    "family",
    "fit_groups",
    "fit_positives",
    "fit_rows",
    "fit_rows_digest",
    "ham_fpr_cap",
    "ham_fpr_cap_status",
    "history_hours",
    "horizon_hours",
    "interval_method",
    "k",
    "label_rule",
    "labels_corrected_after_cutoff",
    "loss_assumption_contract",
    "max_train_rows",
    "min_lag_hours",
    "missed_fraud_cost",
    "missed_fraud_cost_status",
    "model",
    "model_dir",
    "model_id",
    "n_boot",
    "n_test",
    "n_train",
    "n_valid",
    "params_digest",
    "policy",
    "predictions_digest",
    "preprocess_digest",
    "preprocess_version",
    "primary_metric",
    "profile",
    "quick_run_id",
    "repeat_weight",
    "required_lags_hours",
    "review_cap_contract",
    "review_cap_status",
    "review_share",
    "score_direction",
    "seed",
    "split_strategy",
    "subset_customers",
    "subset_customers_digest",
    "subset_max_customers",
    "subset_profile",
    "task",
    "test_evaluations",
    "threshold_status",
    "tie_break",
    "time_cut",
    "torch_threads",
    "train_baskets",
    "train_grid_hours",
    "train_lines",
    "train_missing_target_hours",
    "train_rows",
    "training_cutoff",
    "trial_number",
    "trials_requested",
    "tuned",
)
ARTIFACT_FILES: tuple[str, ...] = (
    "backbone.safetensors",
    "dev_report.json",
    "encoder.json",
    "fallback.json",
    "head.safetensors",
    "model.json",
    "model.npz",
    "model.safetensors",
    "model.skops",
    "model.txt",
    "model.ubj",
    "preprocess.json",
    "ranking.json",
    "threshold.json",
)
_PARAM_GROUPS: tuple[str, ...] = (
    rf"artifact\.(?:{'|'.join(re.escape(f) for f in ARTIFACT_FILES)})",
    r"backbone\.(?:architecture|asset|config_digest|license|manifest|publisher|revision|weights_digest)",
    r"encoder\.(?:asset_id|dim|frozen|identity_digest|manifest_digest|max_seq_length|pooling|revision"
    r"|source_url|weights_digest)",
    r"subset\.(?:complete|imbalance_ratio_limit|rows|rows_digest|seed|size|train_imbalanced)",
    r"model_digest\.(?:dummy|linear|final)",
    rf"hp\.{_SUFFIX}",
    rf"best_param\.{_SUFFIX}",
    rf"cleaning\.(?:train|d02)\.{_SUFFIX}",
)
_FAMILY_PREFIX_RX = re.compile(r"(?:hp|best_param|cleaning\.(?:train|d02))\.(.+)", re.DOTALL)
PARAM_NAME_PATTERN = rf"^(?:{'|'.join([*(re.escape(n) for n in PARAM_NAMES), *_PARAM_GROUPS])})$"
_PARAM_NAME_RX = re.compile(PARAM_NAME_PATTERN)


def param_listed(name: str) -> bool:
    if _PARAM_NAME_RX.fullmatch(name) is None:
        return False
    family = _FAMILY_PREFIX_RX.fullmatch(name)
    return family is None or _plain_suffix(family.group(1))


_WORD_ALT = "|".join(re.escape(w) for w in sorted(PARAM_WORDS, key=lambda w: (-len(w), w)))
# what a shown text value of a parameter may be: a digest, a marker, a quick run id, a revision, a list of
# integers or a word of the vocabulary
PARAM_VALUE_PATTERN = (
    rf"^(?:{DIGEST}|{MARK}|{QUICK_RUN}|[0-9a-f]{{40}}|{INT_LIST_RX.pattern}|true|false|{_WORD_ALT}"
    rf"|{FAMILY_NAME_BODY})$"
)


def number_of(text: str) -> int | float | None:
    """The number a stored string spells, when it has the shape of a shown number and is finite."""
    if len(text) > 40 or NUMBER_RX.fullmatch(text) is None:
        return None
    if re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    value = float(text)
    return value if math.isfinite(value) and abs(value) < 1e13 else None


def shown_param(name: str, value: str) -> tuple[int | float | str, str]:
    """(what is shown, its kind: number, boolean, digest, word or withheld) of a listed parameter's value."""
    if value in ("true", "false"):
        return value, "boolean"
    listed = name in ("hp.channels", "required_lags_hours") and len(value) <= MAX_PARAM_SETTING
    if listed and INT_LIST_RX.fullmatch(value):  # a longer list is withheld, not shown
        return value, "word"
    number = number_of(value)
    if number is not None:
        return number, "number"
    if DIGEST_RX.fullmatch(value):
        return value, "digest"
    if name == "quick_run_id" and QUICK_RUN_RX.fullmatch(value):
        return value, "word"
    if name in ("encoder.revision", "backbone.revision") and REVISION_RX.fullmatch(value):
        return value, "word"
    if name in QUICK_FAMILY_PARAMS and len(value) <= FAMILY_NAME_MAX and QUICK_FAMILY_RX.fullmatch(value):
        return value, "word"  # a quick family, by its shape (V05)
    if value in PARAM_WORDS:
        return value, "word"
    return marker(value), "withheld"


# ----------------------------------------------------------------------------- tags

PERFORMANCE: tuple[str, ...] = (
    "accuracy",
    "alert_rate",
    "assumed_loss_per_day",
    "average_precision",
    "catalog_coverage",
    "delta_mae",
    "f1",
    "ham_false_positive_rate",
    "macro_f1",
    "mae",
    "ndcg_at_10",
    "recall_at_10",
    "recall_at_alert_rate",
    "recall_at_daily_review_cap",
    "recall_at_threshold",
    "review_rate",
    "rmse",
    "spam_recall",
)
SLICES: tuple[str, ...] = ("cold_start", "known_customers", "long", "medium", "short")
_PERF = "|".join(sorted(PERFORMANCE, key=len, reverse=True))
_PERF_OR_CLASS = rf"(?:{_PERF}|recall\.class_[0-9]{{1,2}})"
_SLICE = "|".join(SLICES)
_DATASETS = (
    rf"(?:(?:{_CASE_ALT})-features|(?:{_CASE_ALT})-label-events)\.(?:train|dev)|quick-data|quick-frame"
)
_TAG_NAMES: tuple[str, ...] = (
    r"factory\.(?:trial_key|job_id|case_id|request_id|baseline|failure_class|signature_digest|duplicate_of)",
    rf"factory\.dataset\.(?:{_DATASETS})",
    "quick|task|split_strategy|step|trial_state|optimistic|verdict_vs_dummy|verdict_vs_linear",
    r"label\.selective_review_suspected|loss_assumption\.status",
    rf"dev\.{_PERF_OR_CLASS}\.(?:status|ci)",
    rf"dev\.slice\.(?:{_SLICE})\.{_PERF_OR_CLASS}\.status",
)
TAG_NAME_PATTERN = rf"^(?:{'|'.join(_TAG_NAMES)})$"
_TAG_NAME_RX = re.compile(TAG_NAME_PATTERN)
# the tags a registry version of the factory carries
VERSION_TAG_NAMES: tuple[str, ...] = ("factory.candidate_key", "factory.duplicate_of", "model_dir")
VERSION_TAG_NAME_PATTERN = rf"^(?:{'|'.join(re.escape(n) for n in VERSION_TAG_NAMES)})$"
_VERSION_TAG_RX = re.compile(VERSION_TAG_NAME_PATTERN)


# what a shown text value of a tag may be. An improvement request id (`factory.request_id`) is a name a person
# chose, so it is never shown: it is always the marker
TAG_VALUE_PATTERN = (
    rf"^(?:{DIGEST}|{MARK}|{RUN_HEX}|{'|'.join(TRIAL_KEYS)}|dvc-(?:{'|'.join(TRIAL_KEYS)})|job-[0-9a-f]{{16}}"
    rf"|true|false|[1-9][0-9]{{0,8}}"
    rf"|{'|'.join((*CASES, *MODEL_DIRS, *STATUS_WORDS, *CI_WORDS, *STEP_WORDS, *FAILURE_WORDS))}"
    rf"|{'|'.join((*QUICK_VERDICTS, *QUICK_TRIAL_STATES, *QUICK_TASKS, *QUICK_STRATEGIES))})$"
)


def tag_listed(name: str) -> bool:
    return _TAG_NAME_RX.fullmatch(name) is not None


def version_tag_listed(name: str) -> bool:
    return _VERSION_TAG_RX.fullmatch(name) is not None


def shown_tag(name: str, value: str) -> tuple[str, str]:
    """(what is shown, its kind) of the value of a listed run or version tag."""
    ok = False
    kind = "word"
    if name in ("factory.trial_key", "factory.candidate_key"):
        ok = TRIAL_KEY_RX.fullmatch(value) is not None
    elif name == "factory.job_id":
        ok = re.fullmatch(r"job-[0-9a-f]{16}", value) is not None or (
            value.startswith("dvc-") and TRIAL_KEY_RX.fullmatch(value[4:]) is not None
        )
    elif name == "factory.case_id":
        ok = value in CASES
    elif name in ("factory.baseline", "label.selective_review_suspected"):
        ok, kind = value in ("true", "false"), "boolean"
    elif name == "factory.failure_class":
        ok = value in FAILURE_WORDS
    elif name == "factory.signature_digest" or name.startswith("factory.dataset."):
        ok, kind = DIGEST_RX.fullmatch(value) is not None, "digest"
    elif name == "factory.duplicate_of":
        ok = RUN_HEX_RX.fullmatch(value) is not None
        if not ok and re.fullmatch(r"[1-9][0-9]{0,8}", value):
            return value, "number"
    elif name in ("quick", "optimistic"):
        ok = value == "1"
        if ok:
            return value, "number"
    elif name == "task":
        ok = value in QUICK_TASKS
    elif name == "split_strategy":
        ok = value in QUICK_STRATEGIES
    elif name == "step":
        ok = value in STEP_WORDS
    elif name == "trial_state":
        ok = value in QUICK_TRIAL_STATES
    elif name.startswith("verdict_vs_"):
        ok = value in QUICK_VERDICTS
    elif name == "loss_assumption.status":
        ok = value in STATUS_WORDS
    elif name == "model_dir":
        ok = value in MODEL_DIRS
    elif name.endswith(".status"):
        ok = value in ("ok", "inconclusive")
    elif name.endswith(".ci"):
        ok = value in CI_WORDS
    return (value, kind) if ok else (marker(value), "withheld")


# ----------------------------------------------------------------------------- metrics

_COUNTS = (
    "rows|labelled_rows|unlabelled_rows|subjects|known_customers|cold_start|outside_catalog_items"
    "|day_blocks|fallback_rows|ham_rows|spam_labelled|truncated|max_daily_reviews|daily_review_cap"
)
_QUICK_ALT = "|".join(sorted(QUICK_METRICS, key=len, reverse=True))
_COUNT_NAMES = (
    rf"dev\.(?:{_COUNTS})",
    rf"dev\.slice\.(?:{_SLICE})\.(?:rows|subjects)",
    r"train\.truncated",
    "n_features|trials_completed|trials_failed",
)
_SECONDS_NAMES = (r"resource\.(?:wall|cpu)_seconds", "tune_wall_seconds")
_MIB_NAMES = (r"resource\.peak_rss_mib", "peak_rss_mib_process")
_DEV_NAMES = (
    rf"dev\.{_PERF_OR_CLASS}(?:\.ci_(?:low|high))?",
    rf"dev\.slice\.(?:{_SLICE})\.{_PERF_OR_CLASS}",
    rf"valid_(?:{_QUICK_ALT})",
)
_TEST_NAMES = (
    rf"test_(?:{_QUICK_ALT})(?:_(?:lo|hi))?",
    r"diff_vs_(?:dummy|linear)(?:_(?:lo|hi))?",
)
_OTHER_NAMES = (
    r"dev\.(?:threshold|coverage|outside_catalog_rate|truncation_rate)",
    r"train\.truncation_rate",
    r"fit\.last_batch_loss|label\.max_coverage_gap|subset\.train_max_min_ratio",
)
_METRIC_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("count", _COUNT_NAMES),
    ("seconds", _SECONDS_NAMES),
    ("mib", _MIB_NAMES),
    ("dev_metric", _DEV_NAMES),
    ("score", _TEST_NAMES),
    ("value", _OTHER_NAMES),
)
METRIC_NAME_PATTERN = rf"^(?:{'|'.join(p for _unit, group in _METRIC_GROUPS for p in group)})$"
_METRIC_UNITS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (unit, re.compile("|".join(group))) for unit, group in _METRIC_GROUPS
)


def metric_unit(name: str) -> str | None:
    """The unit of a listed metric (`dev_metric`: a performance value on dev or valid data), or None for a
    name that is not listed."""
    return next((unit for unit, rx in _METRIC_UNITS if rx.fullmatch(name)), None)


def metric_optimistic(name: str) -> bool:
    """Whether a metric was recorded on dev or valid data (design 17 section 8.2): every `dev.` and `valid_`
    name, whatever its unit (a rate, a threshold and a count of dev rows too)."""
    return name.startswith(("dev.", "valid_"))


__all__ = [
    "ALIASES",
    "ALIAS_PATTERN",
    "ARTIFACT_FILES",
    "EXPERIMENT_NAME_PATTERN",
    "FAILURE_WORDS",
    "FAMILY_WORDS",
    "METRIC_NAME_PATTERN",
    "MODEL_DIRS",
    "MODEL_NAME_PATTERN",
    "PARAM_NAMES",
    "PARAM_NAME_PATTERN",
    "PARAM_VALUE_PATTERN",
    "PARAM_WORDS",
    "PERFORMANCE",
    "QUICK_FAMILIES",
    "QUICK_METRICS",
    "RUN_NAME_PATTERN",
    "TAG_NAME_PATTERN",
    "TAG_VALUE_PATTERN",
    "VERSION_TAG_NAMES",
    "VERSION_TAG_NAME_PATTERN",
    "metric_optimistic",
    "metric_unit",
    "number_of",
    "param_listed",
    "shown_alias",
    "shown_experiment",
    "shown_model",
    "shown_param",
    "shown_run_name",
    "shown_tag",
    "tag_listed",
    "version_tag_listed",
]
