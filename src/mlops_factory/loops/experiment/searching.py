"""The search side of the experiment loop (N02, ADR-0069): ranges -> study -> one-point hypotheses.

A SEARCH loop (`ExperimentConfig.tuning`, `factory tune run`) changes who picks a point, nothing else:

- the proposer (Claude, or the deterministic full-range proposer) names RANGES inside the case's TUNABLES
  and an expectation (`ExperimentHypothesis.scope.ranges`, `expected`). `scope.check` admits or refuses
  them before any budget is reserved (`range_admitted` / `proposal_refused`);
- for an admitted range, the loop draws points from an Optuna study (`tuning.study.TuningStudy`, the
  project's `.factory/tuning/<case>.db`; one study per (case, experiment-contract digest, space digest,
  request): the space is `build_space` of the ranges, so a narrower range is another study). Each point
  becomes an ordinary one-point hypothesis (`point_hypothesis`): same `expected`, same refutation condition
  on the paired delta CI, the same scope check, the same budget reservation, the same pipeline-workflow
  trial and the same comparison with the incumbent as a proposed point;
- the dev value told to the study is the evaluator's recomputation from the trial's stored dev predictions
  (`DevOnlyObjective`), never a number the trial reported; a failed or cancelled trial is told as such.

The study never decides to stop: the controller's stop rules (stagnation, the trial cap, wall / CPU /
USD, the kill switch) are unchanged, and the study's own cap (`profile.max_trials_per_request`) can only
agree with them. The study is a working store; the ledger (`tuning_trial` events, typed JSON) is the record.

`tuning` is imported where a search runs (`Search.space_of`, `study`, `value`), not when this module is
imported (P05, ADR-0079): `tuning.space` and `tuning.objective` import `loops.experiment` at module level,
so a module-level import here closed an import-time cycle between the two packages. Importing this module
for the contract helpers (`load_experiment_v2`, `point_hypothesis`) no longer loads `tuning` (or Optuna).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.manifests import Scalar
from mlops_factory.contracts.registry import load_document
from mlops_factory.loops.experiment.devcompare import DevTruth
from mlops_factory.loops.experiment.hypothesis import ExperimentHypothesis
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:
    from mlops_factory.tuning.result import ObjectiveResult
    from mlops_factory.tuning.space import SearchSpace
    from mlops_factory.tuning.study import TuningStudy

TRIALS_PER_RANGE = 3
"""Points drawn from one admitted range before the proposer is asked again (a config can lower or raise it;
the trial cap and the stagnation limit still end the loop)."""
TEXT_LIMIT = 600


def experiment_v2_path(root: Path, case: str) -> Path:
    return root / "contracts" / "cases" / case / "experiment.v2.yaml"


def load_experiment_v2(root: Path, case: str) -> ExperimentContractV2:
    """The case's experiment contract v2 (the `tuning` section and the allowed changes of a search)."""
    doc = load_document(experiment_v2_path(root, case), expect=ExperimentContractV2)
    assert isinstance(doc, ExperimentContractV2)
    return doc


def _clip(text: str, limit: int = TEXT_LIMIT) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "~"


def point_hypothesis(
    range_hypothesis: Mapping[str, Any], point: Mapping[str, Scalar], *, number: int, range_proposal: int
) -> dict[str, Any]:
    """The one-point hypothesis of study trial `number`: the range hypothesis with its ranges replaced by
    the point (fixed `scope.params` of the range hypothesis are kept). `expected` and `refute_if` are
    carried over unchanged: the falsification condition is the same, applied to this point."""
    h = copy.deepcopy(dict(range_hypothesis))
    scope = dict(h.get("scope") or {})
    scope["params"] = {**dict(scope.get("params") or {}), **dict(point)}
    scope.pop("ranges", None)
    h["scope"] = scope
    shown = json.dumps(dict(point), sort_keys=True)
    tag = f" [search point: study trial {number} of range proposal {range_proposal}: {shown}]"
    h["change"] = _clip(str(h.get("change", "")), TEXT_LIMIT - len(tag)) + tag
    return h


def acceptance_digests(project: Path, assets: list[str]) -> list[str]:
    """Digests of the acceptance (holdout) files of the case's split manifests: what the objective is told
    to refuse. A manifest that cannot be read contributes nothing (the objective's path rules still hold)."""
    out: list[str] = []
    for asset in assets:
        path = FactoryPaths(project).data / "manifests" / f"{asset}.manifest.json"
        try:
            man = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(man, dict) or man.get("kind") != "split":
            continue
        for f in man.get("files", []):
            name = Path(str(f.get("path", ""))).name
            if str(f.get("path", "")).startswith("operator/") or "acceptance" in name:
                out.append(str(f.get("digest")))
    return out


@dataclass
class Search:
    """What a search loop needs besides the ledger: the v2 contract, the case's contracts and the studies
    it opened (one per distinct space, closed with the loop run)."""

    root: Path
    case: str
    model: str
    profile: str
    request: str
    experiment: ExperimentContractV2
    evaluation: EvaluationContract
    data: DataContract
    models: Mapping[str, str]
    acceptance: list[str] = field(default_factory=list)
    studies: dict[str, TuningStudy] = field(default_factory=dict)

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)

    def space_of(self, h: ExperimentHypothesis) -> SearchSpace:
        """The study's space of a hypothesis's ranges (the check `scope.check` ran is this build)."""
        from mlops_factory.tuning.space import build_space

        return build_space(
            self.case,
            h.model,
            self.experiment,
            forbidden_columns=self.data.forbidden_features,
            narrowing=h.ranges_doc(),
            paths=list(h.scope.ranges),
            models=self.models,
        )

    def study(self, space: SearchSpace) -> TuningStudy:
        """The (cached) study of `space` for this request: opened or resumed from the project's DB."""
        from mlops_factory.tuning.study import TuningStudy

        got = self.studies.get(space.digest)
        if got is None:
            got = TuningStudy.open(
                self.paths,
                experiment=self.experiment,
                evaluation=self.evaluation,
                data=self.data,
                space=space,
                profile=self.profile,
                request_id=self.request,
            )
            self.studies[space.digest] = got
        return got

    def value(
        self,
        study: TuningStudy,
        params: Mapping[str, Scalar],
        predictions: Mapping[str, Any],
        *,
        truth: DevTruth,
        seed: int,
        label: str,
    ) -> ObjectiveResult:
        """The dev value of a trial: the evaluator's recomputation from its STORED dev predictions
        (`predictions` is the loop's `{ref, digest}`), refused for anything that touches acceptance data."""
        from mlops_factory.tuning.objective import DevOnlyObjective, DevPrediction

        pred = DevPrediction(ref=str(predictions["ref"]), digest=str(predictions["digest"]))
        objective = DevOnlyObjective(
            paths=self.paths,
            experiment=self.experiment,
            evaluation=self.evaluation,
            data=self.data,
            truth=truth,
            space=study.space,
            evaluate=lambda _params: pred,
            acceptance_digests=self.acceptance,
            seed=seed,
            label=label,
        )
        return objective(dict(params))

    def close(self) -> None:
        for s in self.studies.values():
            s.close()
        self.studies.clear()
