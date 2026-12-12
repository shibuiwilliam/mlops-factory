"""P01 (J04): the pipeline workflow caches what is unchanged, re-runs what changed, and stays exclusive.

These ran against DVC until J04. The behaviour they pin is the same; the expectations that differ from
what DVC did are explained where they are (and compared with DVC in test_j04_dvc_equivalence.py)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from filelock import FileLock

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.objects import put, verify
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import PipelineBusy, render, run

ROOT = Path(__file__).resolve().parents[2]
FEATS = ["Type", "Air temperature [K]", "Torque [Nm]"]


def _split_files(root: Path, df: pd.DataFrame) -> None:
    paths = FactoryPaths(root).ensure()
    d = paths.data / "splits" / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, part in (("train", df.iloc[:200]), ("dev", df.iloc[200:])):
        f = d / f"{name}.parquet"
        part.to_parquet(f, index=False)
        entries.append(
            FileEntry(
                path=f.relative_to(paths.factory).as_posix(), digest=digest_file(f), bytes=f.stat().st_size
            )
        )
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fixture-split",
        kind="split",
        source=SourceRef(url="fixture://anomaly", license="synthetic", publisher="test"),
        files=entries,
        created_at="2026-11-14T00:00:00Z",
    )  # type: ignore[arg-type]
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "fixture-split.manifest.json").write_text(man.model_dump_json(indent=1))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "src/mlops_factory/pipelines/stage.py",
        "src/mlops_factory/data/validate.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts", root / "contracts")
    df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
    df.insert(0, "row_id", df["UDI"].astype(str))
    _split_files(root, df)
    render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": FEATS, "train": {"scale": 1.0}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    return root


def _params(root: Path, **changes: object) -> None:
    p = root / "pipelines/fixture/params.yaml"
    data = yaml.safe_load(p.read_text())
    data.update(changes)
    p.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.mark.slow
def test_first_run_then_cache_hits(project: Path) -> None:
    first = run(project, "fixture")
    assert first["exit_code"] == 0, first["stderr_tail"]
    assert first["ran"] == _ALL and first["training_runs"] == 1
    second = run(project, "fixture")
    assert second["exit_code"] == 0 and second["ran"] == [] and second["stale_before"] == []
    assert second["cache_hits"] == _ALL and second["training_runs"] == 0  # a hit is never a new training
    model = json.loads((FactoryPaths(project).work / "fixture/model/model.json").read_text())
    assert model["kind"] == "mean" and model["device"] == "cpu"


_ALL = ["validate", "split", "features", "train", "predict_dev"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("params_train", ["train", "predict_dev"]),
        ("params_device", ["train", "predict_dev"]),
        # DVC reused predict_dev here (its dvc.yaml did not declare the features it reads, and the fixture
        # model, the target mean, is byte-identical); the stage cache declares that predict_dev reads
        # features/ (spec.DOCUMENTED_EXTRAS), so it re-runs. Never fewer stages than DVC re-ran.
        ("params_features", ["features", "train", "predict_dev"]),
        ("data", _ALL),  # (DVC: everything but predict_dev, for the same reason)
        ("target_data", _ALL),
        ("code", _ALL),
        ("lock", _ALL),
    ],
)
def test_changes_rerun_exactly_the_affected_stages(project: Path, change: str, expected: list[str]) -> None:
    assert run(project, "fixture")["exit_code"] == 0
    if change == "params_train":
        _params(project, train={"scale": 2.0})
    elif change == "params_device":
        _params(project, device="mps")
    elif change == "params_features":
        _params(project, features=[*FEATS, "Tool wear [min]"])
    elif change == "data":
        df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
        df.insert(0, "row_id", df["UDI"].astype(str))
        df.loc[0, "Torque [Nm]"] += 1.0
        _split_files(project, df)
    elif change == "target_data":
        df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
        df.insert(0, "row_id", df["UDI"].astype(str))
        df.loc[0, "Machine failure"] = 1 - df.loc[0, "Machine failure"]
        _split_files(project, df)
    elif change == "code":
        with (project / "src/mlops_factory/pipelines/stage.py").open("a") as fh:
            fh.write("\n# code change\n")
    elif change == "lock":
        with (project / "uv.lock").open("a") as fh:
            fh.write("\n# dependency change\n")
    again = run(project, "fixture")
    assert again["exit_code"] == 0, again["stderr_tail"]
    assert again["ran"] == expected, again


def test_workspace_is_exclusive(project: Path) -> None:
    lock = FileLock(str(FactoryPaths(project).locks / "pipeline-fixture.lock"))
    with lock, pytest.raises(PipelineBusy):
        run(project, "fixture")


def test_frozen_outputs_do_not_change_when_work_is_overwritten(project: Path) -> None:
    assert run(project, "fixture")["exit_code"] == 0
    work = FactoryPaths(project).work / "fixture"
    digest = put(FactoryPaths(project).objects, {"model.json": work / "model/model.json"})
    _params(project, train={"scale": 3.0})
    assert run(project, "fixture")["exit_code"] == 0
    files = verify(FactoryPaths(project).objects, digest)  # still intact
    assert files["model.json"] != digest_file(work / "model/model.json")  # the work area moved on


def test_unimplemented_training_is_not_success(project: Path) -> None:
    # A case without an adapter package (`future` stands in for one once all six cases have
    # adapters, ADR-0034). The fixture split stands in for its assets and the anomaly data contract
    # for its columns, so validate/split/features run and train must refuse instead of succeeding.
    render(
        project,
        "future",
        {
            "assets": ["future-assets", "future-split"],
            "features": FEATS,
            "train": {"scale": 1.0},
            "device": "cpu",
        },
        contract_case="anomaly_demo",
    )
    paths = FactoryPaths(project)
    for asset in ("future-split", "future-assets"):
        shutil.copy(
            paths.data / "manifests/fixture-split.manifest.json",
            paths.data / f"manifests/{asset}.manifest.json",
        )
    rec = run(project, "future")
    assert rec["exit_code"] != 0 and "not implemented" in rec["stderr_tail"]
    assert (paths.work / "future/features.json").exists()  # the generic stages did run
    assert not (paths.work / "future/model").exists()


def test_acceptance_never_enters_the_dag() -> None:
    for case in (
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    ):
        text = (ROOT / "pipelines" / case / "pipeline.yaml").read_text()
        assert "operator" not in text and "acceptance" not in text


@pytest.mark.slow
def test_a_run_leaves_no_server_or_worker_behind(project: Path) -> None:
    """The run starts its own loopback dev server and worker when none is supervised, and stops them: the
    replacement for the old checks that DVC's telemetry was off (there is no telemetry service any more)."""
    from mlops_factory.orchestration import runtime as rt
    from mlops_factory.orchestration import worker as wk

    assert run(project, "fixture")["exit_code"] == 0
    factory = FactoryPaths(project).factory
    handle = rt.read_state(rt.layout_for(factory))
    assert handle is None or rt.ownership(handle) != rt.OWNED  # the server it started is stopped
    assert not wk.worker_alive(factory)
