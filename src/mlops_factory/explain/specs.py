"""What the explainer needs to know about a case (E01; E02 adds fraud, forecast, recommendation, vision, nlp).

A `CaseSpec` is trusted-side code: it reads the case's dev rows from the candidate's split (through
`explain.data`), builds the requests and labels itself, builds the request of a caller's record
(`request`), defines the explanation units on the request, and says which output field is explained.
The candidate's `validate` is consulted only for its accept/reject verdict. It must not import
`mlops_factory.cases` (the agent side); the candidate is reached only through the Predictor that
`serving.loader.load_predictor` returns.

The optional fields of `CaseContext` (E02, ADR-0044) default to the E01 behaviour:
- `local_units`: the units of local explanations when they differ from the fixed global units
  (`units`): nlp words, recommendation baskets (`units.VariableUnits`);
- `anchor`: a score fixed by the output for the request itself (vision, recommendation);
- `predictions`: what the primary metric is computed from in permutation importance (vision: the
  predicted labels; recommendation: the ranked items), instead of the explained score;
- `score_fields` / `scramble`: what the randomization control replaces (vision: every class score;
  recommendation: the ranked items);
- `clusters` / `blocks`: the CI cluster or time block of each dev row (sample counts for the
  evaluation contract's `min_samples.subjects` / `time_blocks`);
- `local_detail`: extra fields of a local explanation computed from the game (recommendation: the
  rank and score of every recommended item without each basket);
- `fallback_of`: the candidate's fallback value of an output (`none` when its model answered;
  recommendation: popularity, forecast: seasonal naive). Reports then count fallback use
  (`ExplanationReport.fallback`) and say that contributions include the switch to the fallback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation.bootstrap import Sampler
from mlops_factory.explain.data import Contracts
from mlops_factory.explain.scoring import Anchor, Evaluator, Scramble
from mlops_factory.explain.units import TransplantUnits, UnitSet
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:
    from mlops_factory.explain.shapley import Game

Predictions = Callable[[Evaluator, Sequence[Mapping[str, Any]]], np.ndarray]
LocalDetail = Callable[["Game"], dict[str, Any]]


@dataclass(frozen=True)
class CaseContext:
    contracts: Contracts
    dev_file: str
    """Digest of the dev file read (from the split manifest)."""
    row_ids: tuple[str, ...]
    requests: Sequence[dict[str, Any]]
    """One request per dev row, in file order (not yet validated by the predictor)."""
    y_true: np.ndarray
    units: TransplantUnits
    metric: str
    metric_params: dict[str, float]
    local_units: UnitSet | None = None
    anchor: Anchor | None = None
    predictions: Predictions | None = None
    score_fields: tuple[str, ...] | None = None
    scramble: Scramble | None = None
    clusters: np.ndarray | None = None
    blocks: np.ndarray | None = None
    local_detail: LocalDetail | None = None
    fallback_of: Callable[[Mapping[str, Any]], str] | None = None


def group_counts(context: CaseContext, rows: np.ndarray) -> tuple[int | None, int | None]:
    """(subjects, time blocks) among the sampled dev rows: distinct CI clusters (rows when the case has
    none) and distinct time blocks (None when the case has none), as the gate counts them."""
    idx = np.asarray(rows, dtype=np.int64)
    subjects = (
        len(np.unique(np.asarray(context.clusters, dtype=object)[idx].astype(str)))
        if context.clusters is not None
        else len(idx)
    )
    blocks = (
        len(np.unique(np.asarray(context.blocks, dtype=object)[idx].astype(str)))
        if context.blocks is not None
        else None
    )
    return subjects, blocks


class CaseSpec(Protocol):
    @property
    def case(self) -> str: ...

    @property
    def score_field(self) -> str:
        """The numeric output field that is explained (and scrambled by the randomization control)."""
        ...

    def score(self, output: Mapping[str, Any]) -> float: ...

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        """The frozen decision threshold in an output (`score >= threshold`), or None."""
        ...

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext: ...

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        """The trusted request for a caller's record (local explanations): built and type-checked here,
        so the explanation never depends on the candidate's `validate` output."""
        ...

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        """(positives, negatives) for the sample check; (None, None) when the case has no classes."""
        ...

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        """Bootstrap sampler over the sampled rows (the evaluation contract's CI method)."""
        ...
