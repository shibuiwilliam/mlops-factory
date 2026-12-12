"""Falsifiable experiment hypotheses (L01).

A hypothesis names what was observed, the change it proposes, the change's scope as concrete
params (dotted paths of the case's `pipelines/<case>/params.yaml`), the model whose dev primary
metric it is about, and what it predicts: the direction of that metric and a minimum effect in the
metric's unit. Its refutation condition has a fixed machine form applied by the controller
(`verdict`): the hypothesis is refuted when the upper bound of the oriented paired delta CI
(positive = better) is below the predicted minimum effect, i.e. the dev data exclude an effect as
large as predicted. Text fields are claims for people to read; nothing in the controller decides
on them.

The schema is the proposer's output contract (the Claude proposer's JSON schema is derived from
it) and is stored in the ledger as validated JSON (`proposal` events). `manifest_hypothesis` maps
it onto the C01 `Hypothesis` that trial specs carry.

Search ranges (N02, ADR-0069): in a search loop a hypothesis may propose `scope.ranges` instead of (or
beside) fixed `scope.params`: for each param a smaller numeric range or a subset of choices INSIDE the
case's TUNABLES. The hypothesis then says where to search and what it expects (`expected`, unchanged);
the points inside the ranges are chosen by an Optuna study, never by the proposer. Each point runs as
an ordinary one-point hypothesis (same `expected`, same refutation condition on the paired delta CI),
so the verdict of a trial is the verdict of that point, not of the whole range.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any, Literal

from pydantic import Field, StrictFloat, StrictInt, StringConstraints

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import FactoryModel, PosFloat, RecordCaseId
from mlops_factory.contracts.manifests import Hypothesis, Scalar

SCHEMA = "factory.experiment.hypothesis/v1"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
ParamPath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z0-9_]+){0,5}$")]
ModelKey = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.\-]{0,63}$")]
Direction = Literal["increase", "decrease"]


class ParamRange(FactoryModel):
    """A hypothesis's proposal for one searched param: a numeric range (`low`/`high`, either optional: the
    TUNABLES bound is used) or a subset of the param's choices. Inside TUNABLES only: `scope.check`."""

    low: StrictInt | StrictFloat | None = None
    high: StrictInt | StrictFloat | None = None
    choices: tuple[Scalar, ...] | None = None


class ChangeScope(FactoryModel):
    """What the change touches. `params` are applied as overrides of the case's params; `paths` are
    files the change would edit. The experiment loop changes params only: every path is refused
    (code changes are the development loop's work), with its category."""

    params: dict[ParamPath, Scalar | list[str]] = {}
    ranges: dict[ParamPath, ParamRange] = {}
    """Search ranges (search loops only): the study picks the points inside them."""
    paths: Annotated[
        list[Annotated[str, StringConstraints(min_length=1, max_length=300)]], Field(max_length=20)
    ] = []


class ExpectedEffect(FactoryModel):
    metric: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_@.\-]{1,64}$")]
    direction: Direction
    min_effect: PosFloat
    """In the metric's unit: the smallest change of the dev primary metric the hypothesis predicts."""


class ExperimentHypothesis(FactoryModel):
    schema_version: Literal["factory.experiment.hypothesis/v1"]
    case: RecordCaseId
    model: ModelKey
    """The model whose dev metric is predicted (the case's model directory key or contract model id)."""
    observation: Text
    change: Text
    mechanism: Text
    scope: ChangeScope
    expected: ExpectedEffect
    refute_if: Text

    def overrides(self) -> dict[str, Any]:
        return dict(self.scope.params)

    def ranges_doc(self) -> dict[str, dict[str, Any]]:
        """The proposed search ranges as plain JSON (only the bounds / choices that were given)."""
        return {p: r.model_dump(mode="json", exclude_none=True) for p, r in sorted(self.scope.ranges.items())}

    def identity(self) -> str:
        """The change itself (case, model, params and, for a search, ranges): two proposals with this
        identity are the same experiment, whatever their prose says."""
        body: dict[str, Any] = {"case": self.case, "model": self.model, "params": self.overrides()}
        if self.scope.ranges:  # absent for a point hypothesis: its identity is unchanged
            body["ranges"] = self.ranges_doc()
        return digest_json(body)

    def change_identity(self) -> str:
        """The change without its seed: proposals with this identity test the same hypothesis
        (a different seed is a re-run of that hypothesis, never a retry)."""
        params = {k: v for k, v in self.overrides().items() if k != "train.seed"}
        body: dict[str, Any] = {"case": self.case, "model": self.model, "params": params}
        if self.scope.ranges:
            body["ranges"] = self.ranges_doc()
        return digest_json(body)

    def manifest_hypothesis(self) -> Hypothesis:
        e = self.expected
        return Hypothesis(
            claim=f"{self.change} ({e.metric} {e.direction}s by >= {e.min_effect:g} on dev)",
            mechanism=self.mechanism,
            falsify_if=(
                f"the upper bound of the paired dev delta CI of {e.metric} (oriented, positive = better) "
                f"is below {e.min_effect:g}; stated: {self.refute_if}"
            ),
        )


_TEXT = {"type": "string", "minLength": 1, "maxLength": 600}
_SCALAR = {"type": ["string", "number", "integer", "boolean", "null"]}
HYPOTHESIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "case",
        "model",
        "observation",
        "change",
        "mechanism",
        "scope",
        "expected",
        "refute_if",
    ],
    "properties": {
        "schema_version": {"const": SCHEMA},
        "case": {
            "enum": [
                "anomaly_demo",
                "fraud_demo",
                "forecast_demo",
                "recommendation_demo",
                "vision_demo",
                "nlp_demo",
            ]
        },
        "model": {"type": "string", "pattern": r"^[a-z0-9][a-z0-9_.\-]{0,63}$"},
        "observation": _TEXT,
        "change": _TEXT,
        "mechanism": _TEXT,
        "scope": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "params": {
                    "type": "object",
                    "additionalProperties": {
                        "anyOf": [_SCALAR, {"type": "array", "items": {"type": "string"}}]
                    },
                },
                "paths": {"type": "array", "maxItems": 20, "items": {"type": "string", "maxLength": 300}},
            },
        },
        "expected": {
            "type": "object",
            "additionalProperties": False,
            "required": ["metric", "direction", "min_effect"],
            "properties": {
                "metric": {"type": "string"},
                "direction": {"enum": ["increase", "decrease"]},
                "min_effect": {"type": "number", "exclusiveMinimum": 0},
            },
        },
        "refute_if": _TEXT,
    },
}


_RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "low": {"type": "number"},
        "high": {"type": "number"},
        "choices": {"type": "array", "minItems": 1, "items": _SCALAR},
    },
}


def hypothesis_schema(search: bool = False) -> dict[str, Any]:
    """The hypothesis schema; with `search` the scope also takes `ranges` (a search loop's proposer)."""
    schema = copy.deepcopy(HYPOTHESIS_JSON_SCHEMA)
    if search:
        schema["properties"]["scope"]["properties"]["ranges"] = {
            "type": "object",
            "additionalProperties": _RANGE_SCHEMA,
        }
    return schema


def output_schema(search: bool = False) -> dict[str, Any]:
    """JSON schema of one proposer answer: propose a hypothesis, or stop. `assessment` is the
    proposer's reading of the latest trial; it is recorded as a claim and compared with the stored
    decision, never used to decide. With `search` the hypothesis may propose search ranges."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["action"],
        "properties": {
            "action": {"enum": ["propose", "stop"]},
            "reason": {"type": "string", "maxLength": 600},
            "hypothesis": hypothesis_schema(search),
            "assessment": {
                "type": "object",
                "additionalProperties": False,
                "required": ["trial", "verdict"],
                "properties": {
                    "trial": {"type": "integer", "minimum": 1},
                    "verdict": {"enum": ["improved", "not_improved"]},
                    "note": {"type": "string", "maxLength": 600},
                },
            },
        },
    }


Verdict = Literal["supported", "refuted", "inconclusive"]


def verdict(
    min_effect: float, delta_low: float | None, delta_high: float | None, value: float | None
) -> Verdict:
    """The machine form of the refutation condition on the oriented paired delta CI."""
    if delta_low is None or delta_high is None or value is None:
        return "inconclusive"
    if delta_high < min_effect:
        return "refuted"
    if delta_low > 0 and value >= min_effect:
        return "supported"
    return "inconclusive"
