"""Machine-readable diff of experiment.v1 -> experiment.v2 (C03, ADR-0069).

experiment.v2 may differ from v1 in exactly three ways, nothing else:

a. entries appended to `allowed_changes`, and only entries of `ALLOWED_ADDED_CHANGES[case]`
   (an exact allowlist of strings per case: the boosted-tree hyperparameters of fraud and forecast,
   nothing for the other four cases);
b. the `tuning` section;
c. for fraud and forecast only, comparison models appended to `models`: only the ids in
   `ALLOWED_ADDED_MODEL_IDS`, each id once, never an id or family of an existing model, never role
   baseline.

Everything else (budgets, forbidden changes, owner, existing models, seeds, device, operations)
must be equal, and the v1 `allowed_changes` and `models` must stay a prefix of v2's. A difference is
a (path, op, before, after) record; each violation is `<path>: [<code>] <detail>`. A text deny-check
(NFKC + casefold, separators removed) is kept as extra defence for human-owned values, evaluation
criteria and approval/budget names in added entries; the allowlist, not the deny-check, is what
keeps them out.

`tuning_problems` checks the tuning section against the case's evaluation contract: the objective is
its primary metric and direction, the trial limit is exactly the reference to the profile cap.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.contracts import (
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
)

Op = Literal["add", "remove", "change"]

_BOOSTER_CHANGES = ("XGBoostのハイパーパラメータ", "LightGBMのハイパーパラメータ")
ALLOWED_ADDED_CHANGES: dict[str, tuple[str, ...]] = {
    "anomaly": (),
    "fraud": _BOOSTER_CHANGES,
    "forecast": _BOOSTER_CHANGES,
    "recommendation": (),
    "vision": (),
    "nlp": (),
}
ALLOWED_ADDED_MODEL_IDS: tuple[str, ...] = ("xgboost", "lightgbm")
MODEL_ADDING_CASES: frozenset[str] = frozenset({"fraud", "forecast"})
TRIAL_LIMIT_REF = "budgets.max_trials_per_request"

# names of a value or a gate owned by people (or of an evaluation/budget/approval criterion); an added
# change must not mention them. Compared after `normalize` (NFKC, casefold, only letters and digits).
HUMAN_OWNED_MARKERS: tuple[str, ...] = (
    "alert_rate",
    "ham_fpr",
    "fpr",
    "review_share",
    "loss",
    "cost",
    "損失",
    "コスト",
    "誤検知",
    "min_improvement",
    "non_inferiority",
    "margin",
    "absolute_floor",
    "max_candidates",
    "approval",
    "承認",
    "budget",
    "予算",
    "evaluator",
    "評価",
    "metric",
    "指標",
    "holdout",
    "acceptance",
    "受入",
    "threshold_cap",
    "cap",
    "上限",
)


def normalize(text: str) -> str:
    """NFKC + casefold, keeping only letters and digits (so `Alert-rate`, `alert_rate`, `ａｌｅｒｔ＿ｒａｔｅ`
    and `alert rate` are the same string)."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


_ALLOWED_PATH = re.compile(r"^allowed_changes\[(\d+)\]$")
_MODEL_PATH = re.compile(r"^models\[(\d+)\]$")


@dataclass(frozen=True)
class Change:
    path: str
    op: Op
    before: Any = None
    after: Any = None

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "op": self.op, "before": self.before, "after": self.after}


def diff_values(before: Any, after: Any, path: str = "") -> list[Change]:
    """Every difference between two JSON-like values, with a JSON-ish path (`a.b[2]`)."""
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        out: list[Change] = []
        for key in sorted(before.keys() | after.keys()):
            sub = f"{path}.{key}" if path else str(key)
            if key not in after:
                out.append(Change(sub, "remove", before=before[key]))
            elif key not in before:
                out.append(Change(sub, "add", after=after[key]))
            else:
                out.extend(diff_values(before[key], after[key], sub))
        return out
    if (
        isinstance(before, Sequence)
        and isinstance(after, Sequence)
        and not isinstance(before, str | bytes)
        and not isinstance(after, str | bytes)
    ):
        seq: list[Change] = []
        for i in range(max(len(before), len(after))):
            sub = f"{path}[{i}]"
            if i >= len(after):
                seq.append(Change(sub, "remove", before=before[i]))
            elif i >= len(before):
                seq.append(Change(sub, "add", after=after[i]))
            else:
                seq.extend(diff_values(before[i], after[i], sub))
        return seq
    if type(before) is not type(after) or before != after:
        return [Change(path, "change", before=before, after=after)]
    return []


def human_owned_mentions(text: str) -> list[str]:
    norm = normalize(text)
    return [m for m in HUMAN_OWNED_MARKERS if normalize(m) in norm]


@dataclass(frozen=True)
class ExperimentDiff:
    changes: tuple[Change, ...]
    violations: tuple[str, ...]

    @property
    def only_adds(self) -> bool:
        return not self.violations

    @property
    def codes(self) -> tuple[str, ...]:
        """The violation codes (`[code]` of each violation), in order."""
        codes: tuple[str, ...] = tuple(
            m.group(1) for v in self.violations if (m := re.search(r"\[([a-z_]+)\]", v))
        )
        return codes

    def as_dict(self) -> dict[str, Any]:
        return {
            "changes": [c.as_dict() for c in self.changes],
            "violations": list(self.violations),
        }


def _violation(path: str, code: str, detail: str) -> str:
    return f"{path}: [{code}] {detail}"


def _check_added_change(path: str, text: Any, case: str) -> list[str]:
    out: list[str] = []
    if text not in ALLOWED_ADDED_CHANGES.get(case, ()):
        out.append(
            _violation(path, "allowed_change_not_listed", f"{text!r} is not an allowed addition for {case}")
        )
    hits = human_owned_mentions(str(text))
    if hits:
        out.append(_violation(path, "allowed_change_denied", f"names human-owned or gate values {hits}"))
    return out


def _check_added_model(
    path: str, model: Any, case: str, existing: Sequence[Mapping[str, Any]], seen: list[str]
) -> list[str]:
    out: list[str] = []
    m = model if isinstance(model, Mapping) else {}
    if case not in MODEL_ADDING_CASES:
        out.append(_violation(path, "model_case", f"case {case!r} may not add models"))
    if m.get("role") != "comparison":
        out.append(_violation(path, "model_role", "an added model must have role comparison"))
    mid = m.get("id")
    if mid in {e.get("id") for e in existing} or mid in seen:
        out.append(_violation(path, "model_id_reused", f"id {mid!r} is already used by another model"))
    elif mid not in ALLOWED_ADDED_MODEL_IDS:
        out.append(
            _violation(
                path, "model_id_not_allowed", f"id {mid!r} is not one of {list(ALLOWED_ADDED_MODEL_IDS)}"
            )
        )
    if m.get("family") in {e.get("family") for e in existing}:
        out.append(
            _violation(
                path,
                "model_family_reused",
                f"family {m.get('family')!r} is already used by an existing model",
            )
        )
    seen.append(str(mid))
    return out


def _rule_case(case: str) -> str:
    """The name the per-case rules above are written for: a demo id (V15) is judged by the rules of the
    case it renames, so the same allowlists and the iterative-model rule apply under either name."""
    # imported here: the stage processes import this module and must not load another module for it
    from mlops_factory import caseids

    return caseids.legacy_name(case) if case in caseids.all_known_names() else case


def diff_experiment(
    v1: FactoryModel, v2: FactoryModel, evaluation: EvaluationContract | None = None
) -> ExperimentDiff:
    """Diff a v1 and a v2 experiment contract. With the case's evaluation contract, the tuning
    section is checked against it too (`tuning_problems`)."""
    a = v1.model_dump(mode="json")
    b = v2.model_dump(mode="json")
    case = _rule_case(str(b.get("case")))
    changes = diff_values(a, b)
    v1_len = len(a.get("allowed_changes", []))
    v1_models = a.get("models", [])
    violations: list[str] = []
    added_ids: list[str] = []
    for c in changes:
        m = _ALLOWED_PATH.match(c.path)
        mm = _MODEL_PATH.match(c.path)
        if c.path == "schema_version" and c.op == "change":
            continue
        if c.path == "tuning" and c.op == "add":
            continue
        if m and c.op == "add" and int(m.group(1)) >= v1_len:
            violations.extend(_check_added_change(c.path, c.after, case))
            continue
        if mm and c.op == "add" and int(mm.group(1)) >= len(v1_models):
            violations.extend(_check_added_model(c.path, c.after, case, v1_models, added_ids))
            continue
        violations.append(
            _violation(c.path, "not_allowed_difference", f"{c.op} is not an allowed difference")
        )
    if isinstance(v2, ExperimentContractV2):
        violations.extend(_violation("tuning", "tuning", p) for p in tuning_problems(v2, evaluation))
    if len([x for x in b.get("models", []) if x.get("role") == "baseline"]) != len(
        [x for x in v1_models if x.get("role") == "baseline"]
    ):
        violations.append(
            _violation("models", "baseline_count", "the number of baseline models differs from v1")
        )
    return ExperimentDiff(changes=tuple(changes), violations=tuple(violations))


def tuning_problems(v2: ExperimentContractV2, evaluation: EvaluationContract | None) -> list[str]:
    """Problems of the tuning section checked at run time (also for a model built without validation).

    Without `evaluation` only the evaluation-independent rules are checked."""
    t = v2.tuning
    problems: list[str] = []
    if t.trial_limit != TRIAL_LIMIT_REF:
        problems.append(f"trial_limit must be exactly {TRIAL_LIMIT_REF!r}")
    if t.seed_policy != "contract_seeds":
        problems.append("seed_policy must be 'contract_seeds'")
    if t.objective.split != "dev_validation":
        problems.append("objective.split must be 'dev_validation'")
    if t.parallelism != 1:
        problems.append("parallelism must be 1")
    if t.pruner != "none" and _rule_case(v2.case) != "vision":
        problems.append(f"pruner {t.pruner!r} is only for iterative models (vision)")
    if evaluation is not None:
        if evaluation.case != v2.case:
            problems.append(f"evaluation contract is for case {evaluation.case!r}, not {v2.case!r}")
        pm = evaluation.primary_metric
        if t.objective.metric != pm.name:
            problems.append(f"objective.metric {t.objective.metric!r} is not the primary metric {pm.name!r}")
        if t.objective.direction != pm.direction:
            problems.append(f"objective.direction {t.objective.direction!r} is not {pm.direction!r}")
    return problems


def diff_v1_v2(v1: ExperimentContract, v2: ExperimentContractV2) -> ExperimentDiff:
    return diff_experiment(v1, v2)
