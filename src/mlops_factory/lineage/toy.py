"""A small generated lineage project for R02 tests and demos (no real data).

`build_toy_project(base)` creates a project root (source files, a toy uv.lock and dvc.lock,
copies of the anomaly contracts), a synthetic raw asset of generated readings, a split
manifest derived from it (acceptance rows under `operator/`), and one succeeded run through
`add_trial`: recorded outputs (model, scaler, threshold, checkpoint), a trial spec bound to the
contracts and the source snapshot, an InMemoryTracking with the FINISHED run and a numeric
model version, and the FreezeInputs to freeze it. Everything lives below `base`.
"""

from __future__ import annotations

import io
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.contracts.manifests import (
    DataManifest,
    Exclusion,
    FileEntry,
    Hypothesis,
    Resources,
    RunRecord,
    SourceRef,
    TransformRef,
    TrialInputs,
    TrialSpec,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.tracking import InMemoryTracking, ModelVersionInfo, RunInfo
from mlops_factory.lineage.freeze import ArtifactInput, FreezeInputs
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

REPO = Path(__file__).resolve().parents[3]
CASE = "anomaly_demo"
T0 = datetime(2026, 11, 14, 1, 0, tzinfo=UTC)
FEATURES = ("x1", "x2", "x3")
SKOPS_ALLOWLIST = ("sklearn.tree._tree.Tree",)
DEFAULT_METRICS = {
    "dev_average_precision": 0.412345,
    "dev_recall_at_alert_rate": 0.357113,
    "dev_alert_rate": 0.050125,
}
INPUT_SCHEMA = {"row_id": "row_id", "columns": [{"name": c, "dtype": "float"} for c in FEATURES]}
OUTPUT_SCHEMA = {"fields": [{"name": "score", "dtype": "float"}, {"name": "alert", "dtype": "bool"}]}


@dataclass
class ToyProject:
    root: Path
    paths: FactoryPaths
    raw: DataManifest
    split: DataManifest
    contracts_dir: Path
    tracking: InMemoryTracking = field(default_factory=InMemoryTracking)
    trials: list[FreezeInputs] = field(default_factory=list)

    @property
    def inputs(self) -> FreezeInputs:
        return self.trials[0]

    def file(self, rel: str) -> Path:
        return self.paths.factory / rel


def write_file(base: Path, rel: str, data: bytes) -> FileEntry:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return FileEntry(path=rel, digest=digest_bytes(data), bytes=len(data))


def write_manifest(paths: FactoryPaths, man: DataManifest) -> str:
    d = paths.data / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{man.asset_id}.manifest.json").write_text(man.model_dump_json(indent=2), encoding="utf-8")
    return man.content_digest()


def _csv(rows: np.ndarray, labels: np.ndarray, ids: list[str]) -> bytes:
    out = ["row_id," + ",".join(FEATURES) + ",label"]
    for rid, r, y in zip(ids, rows, labels, strict=True):
        out.append(f"{rid}," + ",".join(f"{v:.6f}" for v in r) + f",{int(y)}")
    return ("\n".join(out) + "\n").encode()


def _npz(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **arrays)
    return buf.getvalue()


def contract_digests(contracts_dir: Path) -> dict[str, str]:
    return {
        k: load_document(contracts_dir / f"{k}.yaml").content_digest()
        for k in ("business", "data", "experiment")
    }


def build_toy_project(
    base: Path, *, model: str = "skops", rows: int = 240, seed: int = 20261114
) -> ToyProject:
    root = base / "proj"
    for rel, text in (
        ("pyproject.toml", '[project]\nname = "toy"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n'),
        ("uv.lock", "version = 1\n# toy lock for lineage tests\n"),
        ("src/toy_train.py", "# toy trainer source (hashed, never executed)\n"),
        (f"pipelines/{CASE}/dvc.lock", "schema: '2.0'\nstages: {}\n"),
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    cdir = root / "contracts" / "cases" / CASE
    shutil.copytree(REPO / "contracts" / "cases" / CASE, cdir)
    paths = FactoryPaths(root).ensure()

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, len(FEATURES)))
    y = (rng.random(rows) < 0.08).astype(int)
    ids = [f"r{i:05d}" for i in range(rows)]
    raw_entry = write_file(paths.raw / "toy-readings", "readings.csv", _csv(x, y, ids))
    raw = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="toy-readings",
        kind="synthetic",
        case=CASE,
        source=SourceRef(
            url="generated://mlops_factory.lineage.toy",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator="toy/1",
        ),
        files=[raw_entry],
        row_id="row_id",
        row_count=rows,
        created_at=T0 - timedelta(hours=2),
        notes=["generated readings for lineage tests; not a real asset"],
    )
    write_manifest(paths, raw)

    n_train, n_dev = rows // 2, rows // 4
    parts = {
        "train": slice(0, n_train),
        "dev": slice(n_train, n_train + n_dev),
        "acceptance": slice(n_train + n_dev, rows),
    }
    files = []
    for name, sl in parts.items():
        rel = (
            f"operator/acceptance/{CASE}/acceptance.csv"
            if name == "acceptance"
            else f"data/splits/{CASE}/{name}.csv"
        )
        files.append(write_file(paths.factory, rel, _csv(x[sl], y[sl], ids[sl])))
    split = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{CASE}-split",
        kind="split",
        case=CASE,
        source=SourceRef(url="derived://toy-readings", license=raw.source.license, publisher="mlops-factory"),
        files=files,
        row_id="row_id",
        row_count=rows,
        split_counts={k: v.stop - v.start for k, v in parts.items()},
        transforms=[
            TransformRef(
                name="split",
                version="split/1.0.0",
                code_digest=digest_json({"toy": "split"}),
                params_digest=digest_json({"fractions": [0.5, 0.25, 0.25]}),
            )
        ],
        exclusions=[Exclusion(reason="train_positive_not_fitted", count=int(y[parts["train"]].sum()))],
        parents=[raw.content_digest()],
        created_at=T0 - timedelta(hours=1),
    )
    write_manifest(paths, split)
    toy = ToyProject(root=root, paths=paths, raw=raw, split=split, contracts_dir=cdir)
    add_trial(toy, model=model)
    return toy


def add_trial(
    toy: ToyProject,
    *,
    model: str = "skops",
    split: DataManifest | None = None,
    job_id: str | None = None,
    metrics: dict[str, float] | None = None,
    version: int | None = None,
    seed: int = 20261114,
) -> FreezeInputs:
    """Record one more succeeded run (outputs, trial spec, run record, tracking run/version)."""
    n = len(toy.trials) + 1
    job = job_id or f"job-toy-{n}"
    trial_key = f"trial-toy-{n}"
    mlflow_run = f"mlrun-toy-{n}"
    split = split or toy.split
    paths = toy.paths
    rng = np.random.default_rng(seed + n)
    x = rng.normal(size=(120, len(FEATURES)))
    work = f"work/{CASE}/{job}"
    outputs: list[FileEntry] = []
    artifacts: list[ArtifactInput] = []
    if model == "skops":
        from mlops_factory.skops_io import skops_io

        sio = skops_io()
        from sklearn.ensemble import IsolationForest

        est = IsolationForest(n_estimators=5, random_state=seed).fit(x)
        tmp = paths.runtime / f"toy-{job}.skops"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(est, tmp)
        data = tmp.read_bytes()
        tmp.unlink()
        outputs.append(write_file(paths.factory, f"{work}/model.skops", data))
        artifacts.append(ArtifactInput(f"{work}/model.skops", "model/model.skops", "skops", SKOPS_ALLOWLIST))
        model_id, model_name = "iforest", f"{CASE}-iforest"
    else:
        center, scale = np.median(x, axis=0), np.std(x, axis=0)
        outputs.append(write_file(paths.factory, f"{work}/model.npz", _npz(center=center, scale=scale)))
        artifacts.append(ArtifactInput(f"{work}/model.npz", "model/model.npz", "npz"))
        model_id, model_name = "robust-distance", f"{CASE}-robust-distance"
    outputs.append(
        write_file(paths.factory, f"{work}/scaler.npz", _npz(mean=x.mean(axis=0), std=x.std(axis=0)))
    )
    artifacts.append(ArtifactInput(f"{work}/scaler.npz", "transform/scaler.npz", "npz"))
    threshold: dict[str, Any] = {"threshold": 0.6125, "alert_rate": 0.05}
    outputs.append(write_file(paths.factory, f"{work}/threshold.json", canonical_bytes(threshold)))
    artifacts.append(ArtifactInput(f"{work}/threshold.json", "config/threshold.json", "json"))
    outputs.append(write_file(paths.factory, f"checkpoints/{job}/state.npz", _npz(step=np.arange(3))))

    snap = take_snapshot(toy.root)
    raw_digest = toy.raw.content_digest()  # the raw asset is an ancestor of every toy split
    trial = TrialSpec(
        schema_version="factory.trial/v1",
        trial_key=trial_key,
        request_id="req-toy-1",
        case=CASE,
        hypothesis=Hypothesis(
            claim="an isolation forest ranks failures above a robust distance on dev",
            mechanism="axis-parallel splits isolate rare readings",
            falsify_if="dev average precision is not above the baseline",
        ),
        baseline_ref="robust-distance",
        change=f"{model_id} on standardized readings",
        model_id=model_id,
        config={"n_estimators": 5},
        seed=seed,
        device="cpu",
        profile="lite",
        inputs=TrialInputs(
            contract_digests=contract_digests(toy.contracts_dir),  # ty: ignore[invalid-argument-type]
            source_digest=snap.digest,
            data_manifest=raw_digest,
            split_manifest=split.content_digest(),
        ),
        budget_reservation_id=f"res-toy-{n}",
    )
    run = RunRecord(
        schema_version="factory.run/v1",
        trial_key=trial_key,
        job_id=job,
        attempt=1,
        state="succeeded",
        device="cpu",
        started_at=T0 + timedelta(minutes=10 * n),
        ended_at=T0 + timedelta(minutes=10 * n, seconds=12.5),
        resources=Resources(wall_seconds=12.5, cpu_seconds=11.25, peak_rss_mib=187.5),
        mlflow_run_id=mlflow_run,
        outputs=outputs,
    )
    toy.tracking.add_run(
        RunInfo(
            run_id=mlflow_run,
            experiment=CASE,
            status="FINISHED",
            tags={"factory.trial_key": trial_key, "factory.job_id": job},
            params={"n_estimators": "5"},
            metrics=dict(metrics or DEFAULT_METRICS),
        )
    )
    mv = version or n + 1
    toy.tracking.add_version(
        ModelVersionInfo(name=model_name, version=mv, run_id=mlflow_run, source=f"runs:/{mlflow_run}/bundle"),
        alias="challenger",
    )
    inputs = FreezeInputs(
        trial=trial,
        run=run,
        artifacts=tuple(artifacts),
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        inference_config=threshold,
        source=snap.as_dict(),
        transforms=(
            TransformRef(
                name="standardize",
                version="1.0.0",
                code_digest=digest_json({"toy": "standardize"}),
                params_digest=digest_json({"features": list(FEATURES)}),
            ),
        ),
        model_name=model_name,
        model_version=mv,
    )
    toy.trials.append(inputs)
    return inputs


@dataclass(frozen=True)
class Flip:
    path: Path
    offset: int
    old: int
    mode: int

    def restore(self) -> None:
        data = bytearray(self.path.read_bytes())
        data[self.offset] = self.old
        self.path.write_bytes(bytes(data))
        self.path.chmod(self.mode)


def flip_byte(path: Path, offset: int | None = None) -> Flip:
    """Change one byte of a file in place (made writable first); `.restore()` undoes it."""
    mode = path.stat().st_mode & 0o777
    path.chmod(0o644)
    data = bytearray(path.read_bytes())
    i = len(data) // 2 if offset is None else offset
    old = data[i]
    data[i] = old ^ 0x01
    path.write_bytes(bytes(data))
    return Flip(path=path, offset=i, old=old, mode=mode)
