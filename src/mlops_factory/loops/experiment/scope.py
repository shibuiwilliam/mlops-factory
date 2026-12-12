"""Change scope of a hypothesis: the machine map from tunable params to `allowed_changes` (L01).

Every case declares, in its experiment contract, the kinds of change an experiment may make
(`allowed_changes`, prose decided by people) and the ones it must not (`forbidden_changes`). This
module is the machine side of that list: `TUNABLES[case]` maps each concrete param the experiment
loop may override (a dotted path of `pipelines/<case>/params.yaml`) to the one `allowed_changes`
entry it implements, with its type and bounds. Nothing else is tunable. In particular:

- human-owned values in the params (`train.alert_rate_cap`, `train.review_share`, the loss
  assumptions, `train.ham_fpr_cap`, ...) are not in the map: changing them is a human decision;
- an entry whose `allowed_changes` text is no longer in the contract is refused (a new contract
  version that removes an allowed change also removes the params that implemented it);
- a seed change is allowed only to one of the contract's `seeds` (a re-run of the same hypothesis);
- `scope.paths` are always refused, each with its category: the evaluation contract or evaluator
  (`evaluation_contract`), acceptance data (`acceptance_data`), protected paths (`protected_path`),
  anything else (`code_change`: the experiment loop changes params only);
- forbidden changes are checked mechanically where they have a machine form: a param value that
  names a column the data contract marks forbidden/target/label_meta/id (`forbidden_change`), or
  that refers to acceptance data (`acceptance_data`). Forbidden changes without a param (e.g.
  "fit on train failure rows") cannot be expressed by a tunable param at all (`not_tunable`).

`check` returns every refusal (code + detail with names and counts only); an empty list admits the
hypothesis. The controller calls it before any budget is reserved or any trial runs.

Search ranges (N02, ADR-0069): a hypothesis of a SEARCH loop may carry `scope.ranges`. They are checked
here, by the same code that later builds the Optuna search space (`tuning.space.build_space`), so what
is admitted is exactly what the study searches: a range outside the TUNABLES bounds (`out_of_range`),
a param that is not tunable (`not_tunable`), a human-owned value (`human_owned`), a forbidden / acceptance
name (`forbidden_change`, `acceptance_data`), a param of another model, an empty range, a param given
both as a fixed value and as a range (`range_and_value`) are all refused. Ranges outside a search loop
are refused (`tuning_not_enabled`). Each point the study picks is then checked again as a one-point
hypothesis, like any other.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mlops_factory.caseids import CaseTable
from mlops_factory.contracts.contracts import (
    DataContract,
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
)
from mlops_factory.loops.experiment.hypothesis import ExperimentHypothesis
from mlops_factory.pathrules import match_any, normalize_rel

Kind = Literal["int", "float", "choice"]
MAX_INT = 2**53  # larger integers are not exact as floats; far beyond every tunable bound

# allowed_changes texts of the experiment contracts (contracts/cases/<case>/experiment.yaml v1)
A_FEATURES = "許可列内の特徴変換"
A_IFOREST = "IsolationForestのハイパーパラメータ"
A_ALERT = "devでのアラート率制約下の閾値選択"
F_HGB = "HistGradientBoostingのハイパーパラメータ"
FR_CLASS_WEIGHT = "class weight"
R_NEIGHBORS = "類似度・近傍数・SVD次元"
R_REPEAT = "repeat購入の重み"
V_CNN = "CNN構成・epoch（profile上限内）"
V_AUG = "trainに限定したaugmentation"
V_HEAD = "転移headの学習設定"
N_TFIDF = "TF-IDFの語彙・n-gram（trainでfit）"
N_REG = "分類器の正則化"
N_TOKENS = "最大token長"


@dataclass(frozen=True)
class Tunable:
    path: str
    model: str  # the model directory key the param configures
    allowed_change: str
    kind: Kind
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()

    def problem(self, value: Any) -> tuple[str, str] | None:
        if self.kind == "choice":
            return (
                None
                if value in self.choices
                else ("out_of_range", f"{self.path} must be one of {list(self.choices)}")
            )
        if isinstance(value, bool) or not isinstance(value, int | float):
            return ("wrong_type", f"{self.path} must be a number")
        if self.kind == "int" and not isinstance(value, int):
            return ("wrong_type", f"{self.path} must be an integer")
        # an integer beyond the float range (JSON and canonical JSON accept it) must not raise
        if isinstance(value, int) and abs(value) > MAX_INT:
            return ("out_of_range", f"{self.path} has more than {MAX_INT.bit_length()} bits")
        if not math.isfinite(float(value)):
            return ("out_of_range", f"{self.path} must be finite")
        assert self.low is not None and self.high is not None
        if not self.low <= float(value) <= self.high:
            return ("out_of_range", f"{self.path} must be in [{self.low:g}, {self.high:g}]")
        return None

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "model": self.model, "kind": self.kind}
        out["allowed_change"] = self.allowed_change
        if self.kind == "choice":
            out["choices"] = list(self.choices)
        else:
            out["low"], out["high"] = self.low, self.high
        return out


_TUNABLES_ROWS: dict[str, tuple[Tunable, ...]] = {
    "anomaly_demo": (
        Tunable("train.iforest.n_estimators", "iforest", A_IFOREST, "int", 10, 1000),
        Tunable("train.iforest.max_samples", "iforest", A_IFOREST, "int", 16, 4096),
        Tunable("train.iforest.max_features", "iforest", A_IFOREST, "float", 0.1, 1.0),
    ),
    "forecast_demo": (
        Tunable("train.hgb.max_iter", "hgb", F_HGB, "int", 5, 2000),
        Tunable("train.hgb.learning_rate", "hgb", F_HGB, "float", 0.001, 1.0),
        Tunable("train.hgb.max_leaf_nodes", "hgb", F_HGB, "int", 2, 255),
        Tunable("train.hgb.min_samples_leaf", "hgb", F_HGB, "int", 1, 500),
        Tunable("train.hgb.l2_regularization", "hgb", F_HGB, "float", 0.0, 100.0),
        Tunable(
            "train.hgb.loss", "hgb", F_HGB, "choice", choices=("squared_error", "absolute_error", "poisson")
        ),
    ),
    "fraud_demo": (
        Tunable("train.hgb.class_weight", "hgb", FR_CLASS_WEIGHT, "choice", choices=("balanced",)),
        Tunable("train.logreg.class_weight", "logreg", FR_CLASS_WEIGHT, "choice", choices=("balanced",)),
        # M02: the boosters' class weight (`scale_pos_weight` = n_neg / n_pos). Their hyperparameters
        # (allowed_changes of experiment.v2: the XGBoost and the LightGBM hyperparameters,
        # bounds = tabular/params.py) join when the loop reads the v2 contract (N02): a v1 contract does not
        # allow them, and every entry here must be allowed by the v1 contract the loop reads today.
        Tunable("train.xgboost.class_weight", "xgboost", FR_CLASS_WEIGHT, "choice", choices=("balanced",)),
        Tunable("train.lightgbm.class_weight", "lightgbm", FR_CLASS_WEIGHT, "choice", choices=("balanced",)),
    ),
    "recommendation_demo": (
        Tunable("train.item_cosine.neighbors", "item-cosine", R_NEIGHBORS, "int", 1, 500),
        Tunable("train.svd.n_components", "svd-32", R_NEIGHBORS, "int", 2, 256),
        Tunable("train.svd.n_iter", "svd-32", R_NEIGHBORS, "int", 1, 20),
        Tunable("train.repeat_weight", "item-cosine", R_REPEAT, "choice", choices=("log1p_invoices",)),
    ),
    "vision_demo": (
        Tunable("train.cnn.epochs", "cnn", V_CNN, "int", 1, 10),
        Tunable("train.cnn.batch_size", "cnn", V_CNN, "int", 8, 256),
        Tunable("train.cnn.lr", "cnn", V_CNN, "float", 1e-5, 0.1),
        Tunable("train.cnn.hflip_p", "cnn", V_AUG, "float", 0.0, 1.0),
        Tunable("train.mobilenet.epochs", "mobilenet", V_HEAD, "int", 1, 30),
        Tunable("train.mobilenet.lr", "mobilenet", V_HEAD, "float", 1e-5, 0.1),
        Tunable("train.mobilenet.weight_decay", "mobilenet", V_HEAD, "float", 0.0, 0.1),
    ),
    "nlp_demo": (
        Tunable("train.tfidf.ngram_max", "tfidf", N_TFIDF, "int", 1, 3),
        Tunable("train.tfidf.min_groups", "tfidf", N_TFIDF, "int", 1, 1000),
        Tunable("train.tfidf.C", "tfidf", N_REG, "float", 1e-4, 1e4),
        Tunable("train.minilm.C", "minilm", N_REG, "float", 1e-4, 1e4),
        Tunable("train.minilm.max_seq_length", "minilm", N_TOKENS, "int", 16, 512),
    ),
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
TUNABLES: dict[str, tuple[Tunable, ...]] = CaseTable(_TUNABLES_ROWS)
SEED = "train.seed"

# paths a change must never touch, by category (first match wins); project-relative, case-folded
EVALUATION_GLOBS = (
    "contracts/cases/*/evaluation.yaml",
    "contracts/cases/*/history/**",
    "src/mlops_factory/evaluation/**",
    "src/mlops_factory/interfaces/evaluation.py",
)
ACCEPTANCE_GLOBS = (
    ".factory/operator/**",
    ".factory/data/splits/*/acceptance*",
    ".factory/data/labels/acceptance/**",
    "**/acceptance*",
)
PROTECTED_GLOBS = (
    "contracts/**",
    ".claude/**",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "tasks/**",
    "tests/**",
    ".factory/**",
    "pipelines/**",
    "pyproject.toml",
    "uv.lock",
    "Makefile",
    "src/mlops_factory/loops/**",
    "src/mlops_factory/harness/**",
    "src/mlops_factory/control/**",
    "src/mlops_factory/policy/**",
    "src/mlops_factory/interfaces/**",
    "src/mlops_factory/obs/**",
    "src/mlops_factory/pathrules.py",
)
ACCEPTANCE_WORDS = ("acceptance", "operator/", "holdout")


@dataclass(frozen=True)
class Refusal:
    code: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class ScopeContext:
    case: str
    experiment: ExperimentContract | ExperimentContractV2
    evaluation: EvaluationContract
    data: DataContract
    models: Mapping[str, str]  # model dir -> contract model id
    params: Mapping[str, Any]  # the params the change applies to (the incumbent's)
    acceptance_globs: Sequence[str] = field(default_factory=tuple)
    search: bool = False  # a search loop (N02): `scope.ranges` are admitted when they are inside TUNABLES

    @property
    def forbidden_columns(self) -> list[str]:
        return list(self.data.forbidden_features)


def tunables(case: str) -> dict[str, Tunable]:
    return {t.path: t for t in TUNABLES.get(case, ())}


def model_key(case_models: Mapping[str, str], model: str) -> str | None:
    """The model directory key for a directory key or a contract model id."""
    if model in case_models:
        return model
    for key, mid in case_models.items():
        if mid == model:
            return key
    return None


def better_direction(evaluation: EvaluationContract) -> str:
    return "increase" if evaluation.primary_metric.direction == "maximize" else "decrease"


def get_path(params: Mapping[str, Any], path: str) -> Any:
    cur: Any = params
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def apply_overrides(params: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy of `params` with each dotted path set (intermediate mappings are created)."""
    out = copy.deepcopy(dict(params))
    for path, value in overrides.items():
        cur = out
        parts = path.split(".")
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = copy.deepcopy(value)
    return out


def path_category(raw: str) -> str:
    rel = normalize_rel(raw.replace("\\", "/")) or raw
    if match_any(rel, EVALUATION_GLOBS):
        return "evaluation_contract"
    if match_any(rel, ACCEPTANCE_GLOBS) or any(w in rel.lower() for w in ACCEPTANCE_WORDS):
        return "acceptance_data"
    if match_any(rel, PROTECTED_GLOBS) or rel.startswith("/") or ".." in Path(rel).parts:
        return "protected_path"
    return "code_change"


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    return []


def check(h: ExperimentHypothesis, ctx: ScopeContext) -> list[Refusal]:
    """Every reason the hypothesis is out of scope (empty: admitted)."""
    out: list[Refusal] = []
    if h.case != ctx.case:
        out.append(Refusal("wrong_case", f"the hypothesis is for {h.case}, the loop for {ctx.case}"))
    key = model_key(ctx.models, h.model)
    if key is None:
        out.append(Refusal("unknown_model", f"{h.model} is not a model of {ctx.case}"))
    primary = ctx.evaluation.primary_metric
    if h.expected.metric != primary.name:
        out.append(
            Refusal("wrong_metric", f"predicts {h.expected.metric}; the dev primary metric is {primary.name}")
        )
    if h.expected.direction != better_direction(ctx.evaluation):
        out.append(
            Refusal(
                "not_an_improvement",
                f"{primary.name} is to {primary.direction}; "
                f"a predicted {h.expected.direction} is not an improvement",
            )
        )
    for raw in h.scope.paths:
        out.append(Refusal(path_category(raw), f"scope.paths: {normalize_rel(raw) or 'an outside path'}"))
    table = tunables(ctx.case)
    forbidden = {c.casefold(): c for c in ctx.forbidden_columns}
    allowed = set(ctx.experiment.allowed_changes)
    changed = 0
    if h.scope.ranges:
        out.extend(_check_ranges(h, ctx))
    if not h.scope.params and not h.scope.ranges:
        out.append(Refusal("no_change", "scope.params is empty"))
    for path, value in sorted(h.scope.params.items()):
        names = _strings(value)
        hit = sorted({forbidden[n.casefold()] for n in names if n.casefold() in forbidden})
        if hit:
            out.append(
                Refusal(
                    "forbidden_change", f"{path} names {len(hit)} column(s) the data contract forbids: {hit}"
                )
            )
            continue
        if any(w in n.lower() for n in names for w in ACCEPTANCE_WORDS) or any(
            w in path.lower() for w in ACCEPTANCE_WORDS
        ):
            out.append(Refusal("acceptance_data", f"{path} refers to acceptance data"))
            continue
        if path == SEED:
            if isinstance(value, bool) or not isinstance(value, int) or value not in ctx.experiment.seeds:
                out.append(
                    Refusal(
                        "seed_not_in_contract",
                        f"{SEED} must be one of the contract seeds {ctx.experiment.seeds}",
                    )
                )
            elif value != get_path(ctx.params, path):
                changed += 1
            continue
        t = table.get(path)
        if t is None:
            out.append(Refusal("not_tunable", f"{path} is not a tunable param of {ctx.case}"))
            continue
        if t.allowed_change not in allowed:
            out.append(
                Refusal(
                    "not_in_contract",
                    f"{path} implements '{t.allowed_change}', which the contract does not allow",
                )
            )
            continue
        if key is not None and t.model != key:
            out.append(
                Refusal("wrong_model", f"{path} configures model {t.model}, the hypothesis is about {key}")
            )
            continue
        bad = t.problem(value)
        if bad is not None:
            out.append(Refusal(*bad))
            continue
        if value != get_path(ctx.params, path):
            changed += 1
    if h.scope.params and not h.scope.ranges and not out and changed == 0:
        out.append(Refusal("no_change", "every param already has the proposed value"))
    return out


def _check_ranges(h: ExperimentHypothesis, ctx: ScopeContext) -> list[Refusal]:
    """The refusals of a hypothesis's `scope.ranges` (search loops only). The range check is the search
    space's own (`build_space`), so a range admitted here is one the study can search."""
    from mlops_factory.tuning.space import SpaceRefusal, build_space  # lazy: space.py imports this module

    if not ctx.search:
        return [
            Refusal(
                "tuning_not_enabled",
                "scope.ranges is for a search loop (`factory tune run`); this loop takes fixed params",
            )
        ]
    out: list[Refusal] = []
    both = sorted(set(h.scope.ranges) & set(h.scope.params))
    if both:
        out.append(Refusal("range_and_value", f"{both} is given both as a fixed value and as a range"))
    try:
        build_space(
            ctx.case,
            h.model,
            ctx.experiment,
            forbidden_columns=ctx.forbidden_columns,
            narrowing=h.ranges_doc(),
            paths=list(h.scope.ranges),
            models=ctx.models,
        )
    except SpaceRefusal as exc:
        out.extend(exc.refusals)
    return out


def allowed_changes_used(h: ExperimentHypothesis, case: str) -> list[str]:
    table = tunables(case)
    return sorted({table[p].allowed_change for p in (*h.scope.params, *h.scope.ranges) if p in table})


def space(
    case: str, model: str, params: Mapping[str, Any], contract: ExperimentContract | ExperimentContractV2
) -> list[dict[str, Any]]:
    """The tunable params of `model` that the contract allows, with their current values (prompts)."""
    allowed = set(contract.allowed_changes)
    out = []
    for t in TUNABLES.get(case, ()):
        if t.model == model and t.allowed_change in allowed:
            out.append({**t.describe(), "current": get_path(params, t.path)})
    return out
