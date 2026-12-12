"""Test helpers for F01 (feedback): private copies of trained fixture projects and replays.

- anomaly: the G03 approval template (`testing.kits.approval.shared_template`: the U01 fixture project
  with frozen iforest candidates), copied;
- the other five cases: `testing.m3.shared_trained` (built once per test session, shared by the
  pytest-xdist workers under a file lock), copied with `testing.m3.copy_project`.

The copy is the test's own project: replays write prediction records and feedback into its
control ledger, never into a shared project. The data are synthetic fixtures (structure checks
only, never performance evidence); nothing here prints a label or an input.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from mlops_factory.feedback.ledger import FeedbackLedger
from mlops_factory.feedback.replay import (
    Disclosure,
    ReplayDriver,
    ReplayRow,
    ReplaySource,
    VirtualClock,
    serve_candidate,
)
from mlops_factory.paths import FactoryPaths


@dataclass(frozen=True)
class Project:
    case: str
    paths: FactoryPaths
    candidate: str


def project(tmp_path_factory: Any, case: str, dest: Path) -> Project:
    """A private copy of the case's trained fixture project and one of its frozen candidates."""
    from mlops_factory.control.ledger import Ledger

    if case == "anomaly_demo":
        from mlops_factory.testing.kits import approval as approval

        template = approval.shared_template(tmp_path_factory)
        root = dest / "proj"
        shutil.copytree(template.root, root, symlinks=True)
        with Ledger(FactoryPaths(root).control_db):
            pass  # migrate once before any writer
        return Project(case, FactoryPaths(root), template.candidates[0])
    from mlops_factory.testing import m3

    trained = m3.copy_project(m3.shared_trained(tmp_path_factory, case), dest)
    return Project(case, trained.paths, trained.baseline)


def move_holdout(paths: FactoryPaths, dest: Path) -> Path:
    """Move the operator's acceptance area out of the project (a replay must not need it)."""
    src = paths.operator / "acceptance"
    target = dest / "holdout-outside-the-project"
    shutil.move(str(src), str(target))
    return target


@contextmanager
def replaying(
    p: Project,
    source: ReplaySource,
    *,
    arrival_lag: Callable[[ReplayRow, Disclosure], timedelta] | None = None,
) -> Generator[tuple[FeedbackLedger, ReplayDriver, VirtualClock]]:
    """A replay of `source` against `p`'s candidate (served in process on a virtual clock)."""
    clock = VirtualClock(min(r.at for r in source.rows))
    with (
        FeedbackLedger.open(p.paths, clock=clock.now) as ledger,
        serve_candidate(p.paths, p.candidate, clock) as predict,
    ):
        yield ledger, ReplayDriver(ledger, source, clock, predict, arrival_lag=arrival_lag), clock


# ----------------------------------------------------------------------------- recorded outputs, no model


def bare_project(dest: Path) -> FactoryPaths:
    """A project root (marker pyproject) with the repository's contracts and an empty `.factory`
    (no data, no model)."""
    repository = Path(__file__).resolve().parents[4]  # src layout: the repository root
    root = dest / "bare"
    shutil.copytree(repository / "contracts", root / "contracts")
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    paths.factory.mkdir(parents=True)
    return paths


@dataclass
class Recorder:
    """Prediction records of synthetic outputs written through the real `PredictionStore` (S02) on a
    virtual clock, for one (release, candidate) of a case. No model runs: the outputs are given."""

    paths: FactoryPaths
    case: str
    candidate: str
    clock: VirtualClock
    release_id: str | None = None

    def __post_init__(self) -> None:
        from mlops_factory.contracts.manifests import ModelRef
        from mlops_factory.serving.records import PredictionStore, ReleaseRef

        rid = self.release_id or "rel-" + self.candidate.removeprefix("sha256:")
        release = ReleaseRef(
            release_id=rid,
            case=self.case,
            candidate=self.candidate,
            model=ModelRef(name=f"synthetic-{self.case}", version=1, artifact_digest=self.candidate),
        )
        self.store = PredictionStore.open(self.paths.control_db, release, clock=self.clock.epoch)
        self._n = 0

    def predict(self, outputs: list[dict[str, Any]], *, key: str | None = None) -> list[str]:
        """Record one answered request with these outputs; the records' prediction ids."""
        import json

        from mlops_factory.serving.app import InferenceOutcome

        self._n += 1
        key = key or f"syn-{self.candidate[7:19]}-{self._n}"
        records = [{"row": i, "n": self._n} for i in range(len(outputs))]
        res = self.store.reserve(key, f"req-{key}", records, wait_s=0)
        try:
            self.store.record(
                InferenceOutcome(
                    request_id=f"req-{key}",
                    candidate=self.candidate,
                    model_version=1,
                    input_digest=res.input_digest,
                    n_records=len(outputs),
                    predictions=outputs,
                    latency_ms=1.0,
                    reservation=res,
                    response_body=json.dumps({"predictions": outputs}).encode(),
                )
            )
        finally:
            self.store.done(res)
        return [f"{res.prediction_id}.{i}" for i in range(len(outputs))]

    def fail(self, n: int = 1) -> list[str]:
        """Record one failed request (inference error) of `n` records; their prediction ids."""
        self._n += 1
        key = f"syn-fail-{self.candidate[7:19]}-{self._n}"
        res = self.store.reserve(key, f"req-{key}", [{"row": i, "n": self._n} for i in range(n)], wait_s=0)
        try:
            assert self.store.fail(res, status="error", error="inference_failed", latency_ms=1.0)
        finally:
            self.store.done(res)
        return [f"{res.prediction_id}.{i}" for i in range(n)]

    def close(self) -> None:
        self.store.close()
