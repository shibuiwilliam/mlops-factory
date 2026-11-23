"""X06 (R02): a one-byte change to raw data, a split file, a bundle member, a model artifact or a
checkpoint is detected by the verify functions, and freeze/evaluation refuse to proceed."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult
from mlops_factory.lineage.docs import DocStore, LineageError, verify_data_chain
from mlops_factory.lineage.freeze import FreezeRefused, attach_evidence, freeze, verify_candidate
from mlops_factory.lineage.toy import CASE, build_toy_project, flip_byte
from mlops_factory.objects import ObjectError, object_dir, verify


def _report(candidate: str, data: str) -> EvaluationReport:
    return EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=candidate,
        evaluation_contract=digest_json({"toy": "evaluation contract"}),
        evaluator=digest_json({"toy": "evaluator"}),
        data_manifest=data,
        predictions=digest_json({"toy": "predictions"}),
        baseline_candidate=None,
        metrics=[MetricResult(name="average_precision", value=0.4, n=60)],
        verdict="inconclusive",
        reasons=["thresholds pending G01"],
        isolation="native_logical",
        created_at=datetime(2026, 11, 14, 3, 0, tzinfo=UTC),
    )


def test_one_byte_change_is_detected_everywhere(tmp_path: Path) -> None:
    toy = build_toy_project(tmp_path)
    paths, inp = toy.paths, toy.inputs
    fc = freeze(paths, inp, toy.tracking)
    assert verify_candidate(paths, fc.digest, data=True).ok
    bundle = object_dir(paths.objects, fc.object_digest)
    split = toy.split.content_digest()
    raw_dir = paths.raw / toy.raw.asset_id
    docs = DocStore.for_paths(paths).dir

    def refreeze_reason() -> str:
        with pytest.raises(FreezeRefused) as info:
            freeze(paths, inp, toy.tracking)
        return info.value.reason

    def evaluation_refused() -> bool:
        with pytest.raises(LineageError):
            attach_evidence(paths, _report(fc.digest, split))
        return True

    # data files: the trace and the candidate's data check fail, freeze refuses
    for target, problem in (
        (raw_dir / "readings.csv", f"{toy.raw.asset_id}: readings.csv digest mismatch"),
        (
            paths.factory / f"data/splits/{CASE}/train.csv",
            f"{toy.split.asset_id}: data/splits/{CASE}/train.csv digest mismatch",
        ),
    ):
        flip = flip_byte(target)
        try:
            assert [p for c in verify_data_chain(paths, split) for p in c.problems] == [problem]
            check = verify_candidate(paths, fc.digest, data=True)
            assert not check.ok and check.problems == (f"data: {problem}",)
            assert verify_candidate(paths, fc.digest).ok  # the bundle itself is untouched
            assert refreeze_reason() == "data_integrity"
        finally:
            flip.restore()

    # members of the frozen bundle: object verification fails; freeze and evaluation refuse
    for target in (bundle / "artifacts/model/model.skops", bundle / "candidate.json"):
        flip = flip_byte(target)
        try:
            with pytest.raises(ObjectError, match="digest mismatch"):
                verify(paths.objects, fc.object_digest)
            check = verify_candidate(paths, fc.digest)
            assert not check.ok and check.problems[0].startswith("bundle:")
            assert refreeze_reason() == "object_integrity"
            assert evaluation_refused()
        finally:
            flip.restore()

    # the archived candidate document in the lineage store
    flip = flip_byte(docs / "candidate-v1" / f"{fc.digest.removeprefix('sha256:')}.json")
    try:
        check = verify_candidate(paths, fc.digest)
        assert not check.ok and "does not match its digest" in check.problems[0]
        assert evaluation_refused()
    finally:
        flip.restore()

    # the run's work outputs (model artifact, checkpoint): freeze refuses; the bundle is a copy
    for target in (
        paths.factory / inp.artifacts[0].output,
        paths.factory / f"checkpoints/{inp.run.job_id}/state.npz",
    ):
        flip = flip_byte(target)
        try:
            assert refreeze_reason() == "digest_mismatch"
            assert verify_candidate(paths, fc.digest, data=True).ok
        finally:
            flip.restore()

    # every byte restored: verification passes and the same candidate is reproduced, not a new one
    assert verify_candidate(paths, fc.digest, data=True).ok
    again = freeze(paths, inp, toy.tracking)
    assert (again.digest, again.object_digest, again.created) == (fc.digest, fc.object_digest, False)
