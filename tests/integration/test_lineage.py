"""R02: candidate freeze, lineage documents/events and provenance queries (temporary projects only)."""

from __future__ import annotations

import copy
import io
import json
import os
import pickle
import platform
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from mlops_factory.canonical import digest_bytes, digest_file, digest_json, format_utc
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import (
    Approver,
    CandidateManifest,
    DataManifest,
    EvaluationReport,
    FeedbackEvent,
    InputRef,
    MetricResult,
    ModelRef,
    PredictionEvent,
    ReleaseManifest,
    ReleasePermit,
    ReleaseTarget,
    RunRecord,
    SourceRef,
    TransformRef,
)
from mlops_factory.contracts.registry import check_reference_graph, load_document, reference_digests
from mlops_factory.interfaces.tracking import ModelVersionInfo
from mlops_factory.lineage import graph as gr
from mlops_factory.lineage import openlineage as ol
from mlops_factory.lineage.docs import DocStore, LineageError, ManifestIndex, verify_data_chain
from mlops_factory.lineage.freeze import (
    ArtifactInput,
    FreezeInputs,
    FreezeRefused,
    attach_evidence,
    bundle_object_digest,
    freeze,
    load_candidate,
    verify_candidate,
)
from mlops_factory.lineage.toy import (
    CASE,
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    ToyProject,
    add_trial,
    build_toy_project,
    write_file,
    write_manifest,
)
from mlops_factory.objects import object_dir, verify
from mlops_factory.snapshot import take_snapshot

T = datetime(2026, 11, 14, 3, 0, tzinfo=UTC)


@pytest.fixture
def toy(tmp_path: Path) -> ToyProject:
    return build_toy_project(tmp_path)


def _refused(reason: str, toy: ToyProject, inputs: FreezeInputs) -> FreezeRefused:
    with pytest.raises(FreezeRefused) as info:
        freeze(toy.paths, inputs, toy.tracking)
    assert info.value.reason == reason, info.value
    return info.value


def _no_bundle_written(toy: ToyProject) -> bool:
    return (
        not list(toy.paths.objects.rglob("OBJECT_MANIFEST.json"))
        and not (toy.paths.lineage / "docs" / "candidate-v1").exists()
    )


def _with_artifact(
    toy: ToyProject, rel: str, data: bytes, name: str, loader: str, trusted: tuple[str, ...] = ()
) -> FreezeInputs:
    """The toy run with one more recorded output that is also bundled."""
    inp = toy.inputs
    entry = write_file(toy.paths.factory, rel, data)
    run = RunRecord.model_validate({**inp.run.model_dump(), "outputs": [*inp.run.outputs, entry]})
    return replace(inp, run=run, artifacts=(*inp.artifacts, ArtifactInput(rel, name, loader, trusted)))


def _report(
    candidate: str, data: str, *, baseline: str | None = None, verdict: str = "inconclusive"
) -> EvaluationReport:
    return EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=candidate,
        evaluation_contract=digest_json({"toy": "evaluation contract"}),
        evaluator=digest_json({"toy": "evaluator"}),
        data_manifest=data,
        predictions=digest_json({"toy": "predictions", "candidate": candidate}),
        baseline_candidate=baseline,
        metrics=[MetricResult(name="average_precision", value=0.4, ci_low=0.3, ci_high=0.5, n=60)],
        verdict=verdict,  # type: ignore[arg-type]
        reasons=["thresholds pending G01"],
        isolation="native_logical",
        created_at=T,
    )


def _deploy_and_predict(toy: ToyProject, candidate: str, object_digest: str) -> tuple[str, ...]:
    """Evaluation -> permit -> release -> prediction -> feedback (+ a correction) for one candidate."""
    report = _report(candidate, toy.split.content_digest(), verdict="pass")
    rd = attach_evidence(toy.paths, report)
    permit = ReleasePermit(
        schema_version="factory.permit/v1",
        permit_id="permit-1",
        candidate=candidate,
        evaluation_report=rd,
        target=ReleaseTarget(case=CASE),
        expected_current_release=None,
        approved_by=Approver(actor_id="operator", role=Role.model_operator),
        issued_at=T,
        expires_at=T + timedelta(hours=1),
    )
    pd = attach_evidence(toy.paths, permit)
    model = ModelRef(name="anomaly_demo-iforest", version=2, artifact_digest=object_digest)
    release = ReleaseManifest(
        schema_version="factory.release/v1",
        release_id="rel-1",
        case=CASE,
        model=model,
        candidate=candidate,
        permit=pd,
        preprocess=digest_json({"toy": "standardize"}),
        config=digest_json({"threshold": 0.6125}),
        slot="blue",
        route_generation=1,
        recovery_release=None,
        created_at=T + timedelta(minutes=1),
    )
    reld = attach_evidence(toy.paths, release)
    pred = PredictionEvent(
        schema_version="factory.prediction/v1",
        prediction_id="pred-1",
        request_id="req-1",
        idempotency_key="idem-1",
        case=CASE,
        release_id="rel-1",
        candidate=candidate,
        model=model,
        route_generation=1,
        input_ref=InputRef(uri="payload://anomaly/req-1", digest=digest_json({"x": [0.1, 0.2, 0.3]})),
        output={"score": 0.71, "alert": True},
        latency_ms=3.5,
        status="ok",
        event_at=T + timedelta(minutes=5),
        recorded_at=T + timedelta(minutes=5),
    )
    prd = attach_evidence(toy.paths, pred)
    fb = FeedbackEvent(
        schema_version="factory.feedback/v1",
        feedback_id="fb-1",
        prediction_id="pred-1",
        label=0,
        source="review",
        observed_at=T + timedelta(hours=1),
        recorded_at=T + timedelta(hours=1),
        reviewer="rev-1",
        reviewer_role=Role.reviewer,
        version=1,
        maturity="mature",
    )
    fbd = attach_evidence(toy.paths, fb)
    fix = fb.model_copy(update={"feedback_id": "fb-2", "label": 1, "version": 2, "corrects": "fb-1"})
    fixd = attach_evidence(toy.paths, FeedbackEvent.model_validate(fix.model_dump()))
    return rd, pd, reld, prd, fbd, fixd


# ------------------------------------------------------------------------------------- S1


def test_freeze_creates_immutable_candidate_bundle(toy: ToyProject) -> None:
    inp = toy.inputs
    fc = freeze(toy.paths, inp, toy.tracking)
    m = fc.manifest
    assert fc.created and fc.digest == m.content_digest()

    # source, locks, contracts, data, split, transforms, schemas, run, environment, seed, config
    assert m.source_snapshot == inp.trial.inputs.source_digest == take_snapshot(toy.root).digest
    assert m.uv_lock == digest_file(toy.root / "uv.lock")
    assert m.dvc_lock == digest_file(toy.root / f"pipelines/{CASE}/dvc.lock")
    assert m.git_head is None  # the temporary project is not a git checkout
    expected_contracts = {
        k: load_document(toy.contracts_dir / f"{k}.yaml").content_digest()
        for k in ("business", "data", "experiment")
    }
    assert m.contracts == expected_contracts
    assert (m.data_manifest, m.split_manifest) == (toy.raw.content_digest(), toy.split.content_digest())
    assert [t.name for t in m.transforms] == ["standardize"]
    assert (m.input_schema, m.output_schema) == (digest_json(INPUT_SCHEMA), digest_json(OUTPUT_SCHEMA))
    assert (m.run.job_id, m.run.trial_key, m.run.mlflow_run_id) == ("job-toy-1", "trial-toy-1", "mlrun-toy-1")
    assert (m.run.mlflow_model_name, m.run.mlflow_model_version) == ("anomaly_demo-iforest", 2)
    assert m.environment.device == "cpu" and m.environment.python == platform.python_version()
    assert m.seed == inp.trial.seed and m.inference_config == {"threshold": 0.6125, "alert_rate": 0.05}
    assert m.created_at == inp.run.ended_at
    arts = {a.path: a for a in m.artifacts}
    assert set(arts) == {"model/model.skops", "transform/scaler.npz", "config/threshold.json"}
    for a in inp.artifacts:
        assert arts[a.name].digest == digest_file(toy.file(a.output))
        assert arts[a.name].loader == a.loader
    assert arts["model/model.skops"].trusted_types == ["sklearn.tree._tree.Tree"]  # recorded, from the file
    assert arts["transform/scaler.npz"].trusted_types == []

    # the bundle: content addressed, self-describing, read-only
    members = verify(toy.paths.objects, fc.object_digest)
    assert fc.object_digest == bundle_object_digest(m)
    assert set(members) == {
        "candidate.json",
        "schema/input.json",
        "schema/output.json",
        "source/snapshot.json",
        *(f"artifacts/{p}" for p in arts),
    }
    obj = object_dir(toy.paths.objects, fc.object_digest)
    assert digest_bytes((obj / "candidate.json").read_bytes()) == fc.digest
    assert CandidateManifest.model_validate_json((obj / "candidate.json").read_text()) == m
    assert digest_bytes((obj / "source/snapshot.json").read_bytes()) == m.source_snapshot
    assert all(not os.access(p, os.W_OK) for p in obj.rglob("*") if p.is_file())
    assert load_candidate(toy.paths, fc.digest) == m

    # identical content again: same digests, nothing rewritten, no new events
    before = {  # lock files are coordination, not evidence
        p: (p.stat().st_ino, p.stat().st_mtime_ns)
        for p in toy.paths.factory.rglob("*")
        if p.is_file() and p.suffix != ".lock"
    }
    again = freeze(toy.paths, inp, toy.tracking)
    assert (again.digest, again.object_digest, again.created, again.lineage_events) == (
        fc.digest,
        fc.object_digest,
        False,
        0,
    )
    after = {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in before}
    assert after == before

    # the bundle is a copy: later changes to work outputs or registry aliases do not move it
    work_model = toy.file(inp.artifacts[0].output)
    work_model.write_bytes(b"overwritten by a later pipeline run")
    toy.tracking.add_version(
        ModelVersionInfo(name="anomaly_demo-iforest", version=9, run_id="mlrun-other", source="x"),
        alias="challenger",
    )
    assert verify_candidate(toy.paths, fc.digest).ok
    assert load_candidate(toy.paths, fc.digest).run.mlflow_model_version == 2

    # later evidence is a separate document that references the candidate (no circular digest)
    report = _report(fc.digest, toy.split.content_digest())
    rd = attach_evidence(toy.paths, report)
    assert load_candidate(toy.paths, fc.digest) == m and verify_candidate(toy.paths, fc.digest).ok
    assert fc.digest in reference_digests(report) and rd not in reference_digests(m)
    index = dict(DocStore.for_paths(toy.paths).iter())
    assert rd in index and check_reference_graph(index) == []
    with pytest.raises(LineageError):
        attach_evidence(toy.paths, _report(digest_json({"no": "such candidate"}), toy.split.content_digest()))


# ------------------------------------------------------------------------------------- S2


def test_freeze_refuses_missing_artifact(toy: ToyProject) -> None:
    inp = toy.inputs
    model = toy.file(inp.artifacts[0].output)
    data = model.read_bytes()
    model.unlink()
    assert "does not exist" in _refused("missing_artifact", toy, inp).detail
    model.write_bytes(data)

    # a file the run never recorded cannot be smuggled into the bundle
    extra = toy.file(f"work/{CASE}/job-toy-1/extra.json")
    extra.write_text("{}")
    unrecorded = replace(
        inp,
        artifacts=(
            *inp.artifacts,
            ArtifactInput(extra.relative_to(toy.paths.factory).as_posix(), "config/extra.json", "json"),
        ),
    )
    assert "not a recorded output" in _refused("missing_artifact", toy, unrecorded).detail

    # a recorded output that is not bundled (checkpoint) must still exist
    ckpt = toy.file("checkpoints/job-toy-1/state.npz")
    saved = ckpt.read_bytes()
    ckpt.unlink()
    assert "checkpoints/job-toy-1/state.npz" in _refused("missing_artifact", toy, inp).detail
    ckpt.write_bytes(saved)

    _refused("missing_artifact", toy, replace(inp, artifacts=()))
    assert _no_bundle_written(toy)
    assert freeze(toy.paths, inp, toy.tracking).created  # the restored run freezes


def test_freeze_refuses_digest_mismatch(toy: ToyProject) -> None:
    inp = toy.inputs
    model = toy.file(inp.artifacts[0].output)
    original = model.read_bytes()
    model.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    assert "recorded" in _refused("digest_mismatch", toy, inp).detail
    model.write_bytes(original)

    # the source changed after the trial: its snapshot no longer matches the trial's digest
    (toy.root / "src/toy_train.py").write_text("# edited after the trial\n")
    _refused("source_mismatch", toy, replace(inp, source=take_snapshot(toy.root).as_dict()))
    # a snapshot document whose file list was edited does not hash to the trial's digest
    forged = copy.deepcopy(dict(inp.source))
    forged["files"][0]["sha256"] = digest_json({"forged": True})
    _refused("source_mismatch", toy, replace(inp, source=forged))

    # the registry version was produced by another run
    toy.tracking.add_version(
        ModelVersionInfo(name="anomaly_demo-iforest", version=7, run_id="mlrun-other", source="x")
    )
    _refused("model_version", toy, replace(inp, model_version=7))
    _refused("model_version", toy, replace(inp, model_version=99))  # no such numeric version
    _refused("model_version", toy, replace(inp, model_name=None))  # version without a name

    # a split file differs from its manifest
    train = toy.file(f"data/splits/{CASE}/train.csv")
    saved = train.read_bytes()
    train.write_bytes(saved + b"r99999,0,0,0,1\n")
    assert "train.csv digest mismatch" in _refused("data_integrity", toy, inp).detail
    train.write_bytes(saved)
    assert _no_bundle_written(toy)
    assert freeze(toy.paths, inp, toy.tracking).created  # the original inputs still freeze


def test_freeze_refuses_unfinished_run(toy: ToyProject) -> None:
    inp = toy.inputs
    info = toy.tracking.runs["mlrun-toy-1"]
    for status in ("RUNNING", "SCHEDULED", "FAILED", "KILLED"):
        toy.tracking.add_run(replace(info, status=status))  # type: ignore[arg-type]
        assert status in _refused("run_not_finished", toy, inp).detail
    toy.tracking.add_run(info)

    failed = RunRecord.model_validate({**inp.run.model_dump(), "state": "failed", "failure_class": "timeout"})
    _refused("run_not_succeeded", toy, replace(inp, run=failed))
    lost = RunRecord.model_validate({**inp.run.model_dump(), "state": "lost", "failure_class": "lost"})
    _refused("run_not_succeeded", toy, replace(inp, run=lost))
    untracked = RunRecord.model_validate({**inp.run.model_dump(), "mlflow_run_id": None})
    _refused("run_not_tracked", toy, replace(inp, run=untracked))
    unknown = RunRecord.model_validate({**inp.run.model_dump(), "mlflow_run_id": "mlrun-unknown"})
    _refused("run_not_tracked", toy, replace(inp, run=unknown))
    other_trial = RunRecord.model_validate({**inp.run.model_dump(), "trial_key": "trial-other"})
    _refused("inconsistent_inputs", toy, replace(inp, run=other_trial))
    mps = RunRecord.model_validate({**inp.run.model_dump(), "device": "mps"})
    assert "new trial" in _refused("inconsistent_inputs", toy, replace(inp, run=mps)).detail

    toy.tracking.down = True  # tracking unreachable: the run cannot be checked, so no freeze
    _refused("tracking_unavailable", toy, inp)
    toy.tracking.down = False
    assert _no_bundle_written(toy)
    assert freeze(toy.paths, inp, toy.tracking).created


def test_freeze_refuses_disallowed_loader(toy: ToyProject) -> None:
    w = f"work/{CASE}/job-toy-1"
    obj_array = io.BytesIO()
    np.savez(obj_array, a=np.array([{"x": 1}], dtype=object), allow_pickle=True)
    bad = [
        ("disallowed_loader", f"{w}/m.pkl", pickle.dumps({"w": 1}), "model/m.pkl", "pickle", ()),
        ("disallowed_loader", f"{w}/m.joblib", b"joblib", "model/m.joblib", "joblib", ()),
        ("disallowed_file", f"{w}/m.joblib", b"joblib", "model/m.joblib", "skops", ()),
        ("disallowed_file", f"{w}/w.pt", b"torch", "model/w.pt", "safetensors", ()),
        ("disallowed_file", f"{w}/m.skops", b"zip?", "model/m.json", "skops", ()),  # name/loader mismatch
        ("disallowed_file", f"{w}/cfg.json", pickle.dumps({"threshold": 1}), "config/cfg.json", "json", ()),
        ("disallowed_file", f"{w}/obj.npz", obj_array.getvalue(), "transform/obj.npz", "npz", ()),
        (
            "disallowed_file",
            f"{w}/bad.safetensors",
            b"\x10" + b"\x00" * 7 + b"{not json}",
            "model/bad.safetensors",
            "safetensors",
            (),
        ),
        ("disallowed_file", f"{w}/fake.skops", b"not a zip archive", "model/fake.skops", "skops", ()),
    ]
    for reason, rel, data, name, loader, trusted in bad:
        err = _refused(reason, toy, _with_artifact(toy, rel, data, name, loader, trusted))
        assert err.detail
    # skops: the types in the file must be inside the approved allowlist
    model_out = toy.inputs.artifacts[0]
    no_trust = replace(
        toy.inputs, artifacts=(replace(model_out, trusted_types=()), *toy.inputs.artifacts[1:])
    )
    assert "sklearn.tree._tree.Tree" in _refused("untrusted_type", toy, no_trust).detail
    assert _no_bundle_written(toy)

    # positive control: a real safetensors file is accepted and records no skops types
    from safetensors.numpy import save

    ok = _with_artifact(
        toy,
        f"{w}/head.safetensors",
        save({"w": np.ones((2, 3), dtype=np.float32)}),
        "model/head.safetensors",
        "safetensors",
    )
    fc = freeze(toy.paths, ok, toy.tracking)
    head = next(a for a in fc.manifest.artifacts if a.path == "model/head.safetensors")
    assert head.loader == "safetensors" and head.trusted_types == []


# ------------------------------------------------------------------------------------- S4


def test_lineage_traces_candidate_to_raw(toy: ToyProject) -> None:
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    g = gr.build_graph(toy.paths)
    prov = gr.trace_candidate_to_raw(g, fc.digest)
    assert prov.complete and ["candidate", "run", "trial", "data", "data"] in prov.chains()
    full = next(p for p in prov.paths if len(p) == 5)
    assert full[1].doc == toy.inputs.run and full[2].doc == toy.inputs.trial
    assert full[3].doc == toy.split and full[4].doc == toy.raw
    assert [n.doc for n in prov.raw] == [toy.raw]
    assert {t.name for t in prov.transforms} == {"split", "standardize"}  # split code + feature transform

    checks = verify_data_chain(toy.paths, toy.split.content_digest())
    assert all(c.ok for c in checks)
    split_check = next(c for c in checks if c.asset_id == toy.split.asset_id)
    assert split_check.skipped == (f"operator/acceptance/{CASE}/acceptance.csv",)  # stated, not hidden

    # the working manifests are rebuilt/removed later: the store still holds what the candidate used
    mdir = toy.paths.data / "manifests"
    rebuilt = toy.split.model_copy(update={"created_at": T})
    write_manifest(toy.paths, DataManifest.model_validate(rebuilt.model_dump()))
    (mdir / f"{toy.raw.asset_id}.manifest.json").unlink()
    index = ManifestIndex.load(toy.paths)
    assert index.origin[toy.raw.content_digest()] == "store"
    assert index.origin[toy.split.content_digest()] == "store"
    again = gr.trace_candidate_to_raw(gr.build_graph(toy.paths), fc.digest)
    assert again.complete and [n.doc for n in again.raw] == [toy.raw]

    # a candidate whose producing run was never recorded is reported as a gap, not a short trace
    docs = {d: doc for d, doc in DocStore.for_paths(toy.paths).iter() if not isinstance(doc, RunRecord)}
    gap = gr.trace_candidate_to_raw(gr.graph_from_documents(docs), fc.digest)
    assert not gap.complete and [n.id for n in gap.missing] == ["run:job-toy-1"]

    # MLflow's run only knows its own id/tags/params/metrics, none of this provenance
    info = toy.tracking.get_run("mlrun-toy-1")
    carried = json.dumps([info.tags, info.params, info.metrics])
    assert toy.split.content_digest() not in carried and toy.raw.content_digest() not in carried


def test_openlineage_events_follow_the_spec(toy: ToyProject) -> None:
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    events = ol.read_events(toy.paths.lineage)
    assert len(events) == 6 and all(ol.validate_event(e) == [] for e in events)
    by_run: dict[str, list[str]] = {}
    for e in events:
        assert e["producer"] == ol.PRODUCER and e["schemaURL"] == ol.RUN_EVENT_SCHEMA
        assert datetime.fromisoformat(e["eventTime"]).tzinfo is not None
        assert uuid.UUID(e["run"]["runId"]).version == 7
        by_run.setdefault(e["run"]["runId"], []).append(e["eventType"])
        for where in [e["run"], e["job"], *e.get("inputs", []), *e.get("outputs", [])]:
            for key, facet in (where.get("facets") or {}).items():
                assert facet["_producer"] and facet["_schemaURL"].startswith("https://"), key
                if key.startswith("factory_"):
                    assert facet["_schemaURL"].split("#")[0] in ol.FACET_SCHEMAS
    assert sorted(by_run.values()) == [["START", "COMPLETE"]] * 3
    jobs = {e["job"]["name"] for e in events}
    assert jobs == {f"{CASE}.split.{toy.split.asset_id}", f"{CASE}.train.iforest", f"{CASE}.freeze.iforest"}

    done = {e["job"]["name"]: e for e in events if e["eventType"] == "COMPLETE"}
    fr = done[f"{CASE}.freeze.iforest"]
    cand = fr["run"]["facets"]["factory_candidate"]
    assert (cand["candidate"], cand["bundleObject"], cand["modelVersion"]) == (fc.digest, fc.object_digest, 2)
    assert {
        k: v for k, v in fr["run"]["facets"]["factory_contracts"].items() if not k.startswith("_")
    } == fc.manifest.contracts
    assert fr["run"]["facets"]["factory_run"]["runRecord"] == toy.inputs.run.content_digest()
    assert fr["outputs"][0]["facets"]["version"]["datasetVersion"] == fc.digest
    split_in = fr["inputs"][0]
    assert split_in["facets"]["version"]["datasetVersion"] == toy.split.content_digest()
    assert split_in["facets"]["factory_manifest"]["parents"] == [toy.raw.content_digest()]
    tr = done[f"{CASE}.train.iforest"]
    assert tr["eventTime"] == format_utc(toy.inputs.run.ended_at)  # recorded time, not the freeze time

    edges = ol.dataset_edges(events)
    raw_k = f"{ol.DATASET_NAMESPACE}/data/{toy.raw.asset_id}@{toy.raw.content_digest()}"
    split_k = f"{ol.DATASET_NAMESPACE}/data/{toy.split.asset_id}@{toy.split.content_digest()}"
    outs = next(o for o in tr["outputs"])
    outs_k = f"{ol.DATASET_NAMESPACE}/{outs['name']}@{outs['facets']['version']['datasetVersion']}"
    cand_k = f"{ol.DATASET_NAMESPACE}/candidates/{CASE}/iforest@{fc.digest}"
    assert {(raw_k, split_k), (split_k, outs_k), (outs_k, cand_k)} <= edges

    # evaluation and release runs carry their own facets and also validate
    report = _report(fc.digest, toy.split.content_digest(), verdict="pass")
    ev_events = ol.evaluation_events(report, fc.manifest, started_at=T, ended_at=T + timedelta(seconds=5))
    rel = ReleaseManifest(
        schema_version="factory.release/v1",
        release_id="rel-1",
        case=CASE,
        model=ModelRef(name="anomaly_demo-iforest", version=2, artifact_digest=fc.object_digest),
        candidate=fc.digest,
        permit=digest_json({"toy": "permit"}),
        preprocess=digest_json({"toy": "standardize"}),
        config=digest_json({"threshold": 0.6125}),
        slot="green",
        route_generation=4,
        recovery_release="rel-0",
        created_at=T,
    )
    rel_events = ol.release_events(rel, fc.manifest)
    assert ol.append_events(toy.paths.lineage, [*ev_events, *rel_events]) == 4
    stored = {e["job"]["name"]: e for e in ol.read_events(toy.paths.lineage) if e["eventType"] == "COMPLETE"}
    evf = stored[f"{CASE}.evaluate.iforest"]["run"]["facets"]["factory_evaluation"]
    assert (evf["evaluationReport"], evf["candidate"], evf["verdict"]) == (
        report.content_digest(),
        fc.digest,
        "pass",
    )
    rlf = stored[f"{CASE}.release"]["run"]["facets"]["factory_release"]
    assert (rlf["releaseId"], rlf["slot"], rlf["routeGeneration"], rlf["recoveryRelease"]) == (
        "rel-1",
        "green",
        4,
        "rel-0",
    )

    # re-emitting is idempotent; malformed events are rejected before anything is written
    assert ol.append_events(toy.paths.lineage, [*ev_events, *rel_events]) == 0
    good = ol.to_dict(ev_events[1])
    broken = []
    for mutate in (
        lambda e: e["run"]["facets"]["factory_evaluation"].pop("_producer"),
        lambda e: e["run"]["facets"]["factory_evaluation"].__setitem__("verdict", "great"),
        lambda e: e["run"]["facets"]["factory_evaluation"].__setitem__(
            "_schemaURL", "https://example.invalid/x.json#/$defs/X"
        ),
        lambda e: e["run"].__setitem__("runId", "not-a-uuid"),
        lambda e: e["job"].pop("name"),
        lambda e: e.__setitem__("eventTime", "2026-11-14T00:00:00"),
        lambda e: e.pop("eventType"),
        lambda e: e["outputs"][0]["facets"]["version"].pop("datasetVersion"),
    ):
        bad = copy.deepcopy(good)
        mutate(bad)
        assert ol.validate_event(bad), bad
        broken.append(bad)
    n = len(ol.read_events(toy.paths.lineage))
    for bad in broken:
        with pytest.raises(LineageError):
            ol.append_events(toy.paths.lineage, [bad])
    assert len(ol.read_events(toy.paths.lineage)) == n


# ------------------------------------------------------------------------------------- S6


def test_feedback_to_next_run_is_representable(toy: ToyProject) -> None:
    c1 = freeze(toy.paths, toy.inputs, toy.tracking)
    _rd, _pd, reld, prd, fbd, fixd = _deploy_and_predict(toy, c1.digest, c1.object_digest)

    # review labels: a separate dataset derived from the feedback events (not the original labels)
    review_file = write_file(
        toy.paths.factory, f"data/labels/review/{CASE}-v1.csv", b"prediction_id,label\npred-1,1\n"
    )
    review = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{CASE}-labels-review-v1",
        kind="labels_review",
        case=CASE,
        source=SourceRef(url="review://local-ui", license="project-internal", publisher="mlops-factory"),
        files=[review_file],
        row_count=1,
        parents=[fbd, fixd],
        created_at=T + timedelta(hours=2),
    )
    write_manifest(toy.paths, review)
    # a new data snapshot combines the raw asset with the reviewed labels
    files = [
        write_file(
            toy.paths.factory,
            f"data/splits/{CASE}-v2/{n}.csv",
            toy.file(f"data/splits/{CASE}/{n}.csv").read_bytes(),
        )
        for n in ("train", "dev")
    ]
    snapshot = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{CASE}-split-v2",
        kind="split",
        case=CASE,
        source=SourceRef(
            url="derived://toy-readings+review", license=toy.raw.source.license, publisher="mlops-factory"
        ),
        files=files,
        row_count=180,
        transforms=[
            TransformRef(
                name="merge_review_labels",
                version="1.0.0",
                code_digest=digest_json({"toy": "merge"}),
                params_digest=digest_json({"prefer": "latest review version"}),
            )
        ],
        parents=[toy.raw.content_digest(), review.content_digest()],
        created_at=T + timedelta(hours=3),
    )
    write_manifest(toy.paths, snapshot)
    nxt = add_trial(toy, model="npz", split=snapshot, job_id="job-toy-2")
    c2 = freeze(toy.paths, nxt, toy.tracking)

    g = gr.build_graph(toy.paths)
    forward = gr.feedback_to_next_runs(g, fbd)
    full = [
        p for p in forward if [n.kind for n in p] == ["feedback", "data", "data", "trial", "run", "candidate"]
    ]
    assert len(full) == 1, [gr.describe(p) for p in forward]
    path = full[0]
    assert (path[1].doc, path[2].doc) == (review, snapshot)
    assert (path[3].doc, path[4].doc, path[5].id) == (nxt.trial, nxt.run, c2.digest)
    assert any(n.id == fbd for n in g.parents(fixd))  # the correction points at what it corrects

    # backwards from the next candidate: through the snapshot to raw, and through review ->
    # feedback -> prediction -> release -> the first candidate -> its run -> raw
    back = gr.trace_candidate_to_raw(g, c2.digest)
    assert back.complete and {n.id for n in back.raw} == {toy.raw.content_digest()}
    kinds = back.chains()
    assert ["candidate", "run", "trial", "data", "data"] in kinds
    assert any(
        k[:8] == ["candidate", "run", "trial", "data", "data", "feedback", "prediction", "release"]
        for k in kinds
    )
    deep = next(p for p in back.paths if prd in {n.id for n in p})
    assert reld in {n.id for n in deep} and c1.digest in {n.id for n in deep}
    assert "merge_review_labels" in {t.name for t in back.transforms}

    # the OpenLineage file has the review and snapshot derivations with the feedback as input
    events = ol.read_events(toy.paths.lineage)
    derive = {
        e["job"]["name"]: e
        for e in events
        if e["eventType"] == "COMPLETE" and e["job"]["facets"]["jobType"]["jobType"] == "DERIVE"
    }
    rev_ev = derive[f"{CASE}.labels_review.{review.asset_id}"]
    docs_in = rev_ev["inputs"][0]["facets"]["factory_documents"]
    assert docs_in["documentKind"] == "feedback-v1" and docs_in["digests"] == sorted([fbd, fixd])
    snap_ev = derive[f"{CASE}.merge_review_labels.{snapshot.asset_id}"]
    assert {i["name"] for i in snap_ev["inputs"]} == {f"data/{toy.raw.asset_id}", f"data/{review.asset_id}"}
    assert all(ol.validate_event(e) == [] for e in events)

    # MLflow holds none of it: the next run's tracking record has no feedback/review/snapshot reference
    info = toy.tracking.get_run(nxt.run.mlflow_run_id or "")
    carried = json.dumps([info.tags, info.params, info.metrics])
    assert not any(d in carried for d in (fbd, fixd, review.content_digest(), snapshot.content_digest()))


# ------------------------------------------------------------------------------------- S7


def test_lineage_query_functions(toy: ToyProject) -> None:
    c1 = freeze(toy.paths, toy.inputs, toy.tracking)
    nxt = add_trial(toy, model="npz", job_id="job-toy-2")
    c2 = freeze(toy.paths, nxt, toy.tracking)
    report = _report(c2.digest, toy.split.content_digest(), baseline=c1.digest)
    rd = attach_evidence(toy.paths, report)
    g = gr.build_graph(toy.paths)

    assert {n.id for n in g.find("candidate")} == {c1.digest, c2.digest}
    assert [n.doc for n in g.find("run", lambda n: getattr(n.doc, "job_id", "") == "job-toy-2")] == [nxt.run]
    raw = toy.raw.content_digest()
    assert {n.id for n in gr.dependents(g, raw, "candidate")} == {c1.digest, c2.digest}
    assert [n.id for n in gr.dependents(g, raw, "evaluation")] == [rd]
    assert {toy.split.content_digest(), raw} <= {n.id for n in gr.ancestors(g, c2.digest)}
    assert {c1.digest, c2.digest, rd} <= {n.id for n in gr.descendants(g, toy.split.content_digest())}
    assert [n.id for n in gr.ancestors(g, raw)] == []

    # the evaluation compares c2 with c1: both lineages reach the same raw asset
    ev = gr.trace_to_raw(g, rd)
    assert ev.complete and {n.id for n in ev.raw} == {raw}
    assert any(
        [n.kind for n in p][:2] == ["evaluation", "candidate"] and p[1].id == c1.digest for p in ev.paths
    )

    down = gr.downstream_paths(g, toy.split.content_digest(), stop=lambda n: n.kind == "candidate")
    assert {p[-1].id for p in down if p[-1].kind == "candidate"} == {c1.digest, c2.digest}
    text = gr.describe(next(p for p in gr.trace_candidate_to_raw(g, c1.digest).paths if len(p) == 5))
    assert text == (
        "candidate anomaly_demo/iforest -> run job-toy-1 (attempt 1, succeeded) -> trial trial-toy-1 -> "
        "anomaly_demo-split (split) -> toy-readings (synthetic)"
    )
    as_json = json.loads(json.dumps(gr.trace_candidate_to_raw(g, c2.digest).as_dict()))
    assert as_json["complete"] is True and [r["label"] for r in as_json["raw"]] == [
        "toy-readings (synthetic)"
    ]

    # unknown ids are errors; an unresolved reference becomes a visible gap
    with pytest.raises(KeyError):
        gr.trace_to_raw(g, digest_json({"unknown": 1}))
    with pytest.raises(KeyError):
        gr.prediction_lineage(g, "pred-unknown")
    with pytest.raises(KeyError):
        gr.trace_candidate_to_raw(g, rd)  # not a candidate
    docs = dict(DocStore.for_paths(toy.paths).iter())
    ghost = digest_json({"candidate": "never frozen"})
    orphan = _report(c2.digest, toy.split.content_digest(), baseline=ghost)
    docs[orphan.content_digest()] = orphan
    gap = gr.trace_to_raw(gr.graph_from_documents(docs), orphan.content_digest())
    assert not gap.complete and [n.id for n in gap.missing] == [ghost]
