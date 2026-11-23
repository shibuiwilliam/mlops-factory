"""DVC stage entry point (P01): `python -m mlops_factory.pipelines.stage <stage> --case <case>`.

Stages: validate -> split -> features -> train -> predict_dev. Each reads only
declared inputs under the project and writes only under `.factory/work/<case>/`.
The acceptance split never enters the DAG. `train`/`predict_dev` run the case
adapter's `mlops_factory.cases.<case>.pipeline` (U01–U06, ADR-0034) and the
test-only `fixture` case; a case without that module exits 69, so `dvc repro`
fails instead of reporting success.

validate/split/features read neither the clock nor the network, so a cache hit is
a faithful replay. The anomaly `train` stage additionally records its MLflow runs
(loopback server or the local SQLite file) and the wall-clock span of the run in
`train.json`; its model files are byte-deterministic (ADR-0021).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases import CaseNotImplemented, case_module
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.paths import FactoryPaths, find_project_root

EXIT_NOT_IMPLEMENTED = 69
STAGES = ("validate", "split", "features", "train", "predict_dev")


def _params(root: Path, case: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((root / "pipelines" / case / "params.yaml").read_text())
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    tmp.replace(path)


def stage_validate(root: Path, case: str, work: Path, params: dict[str, Any]) -> None:
    paths = FactoryPaths(root)
    results = {}
    for asset in params["assets"]:
        man = json.loads((paths.data / "manifests" / f"{asset}.manifest.json").read_text())
        base = paths.raw / asset if man["kind"] != "split" else paths.factory
        bad = [f["path"] for f in man["files"] if digest_file(base / f["path"]) != f["digest"]]
        if bad:
            print(f"validate: {asset} files changed: {bad}", file=sys.stderr)
            raise SystemExit(2)
        results[asset] = digest_json(man["files"])
    _write_json(work / "validate.json", {"case": case, "assets": results})


def stage_split(root: Path, case: str, work: Path, params: dict[str, Any]) -> None:
    """Copy the train/dev views of the fixed D02 split into the exclusive work area."""
    paths = FactoryPaths(root)
    man = json.loads((paths.data / "manifests" / f"{case}-split.manifest.json").read_text())
    out = {}
    for f in man["files"]:
        rel = f["path"]
        name = Path(rel).name
        if rel.startswith("operator/") or "acceptance" in name or name.startswith("assignment"):
            continue  # acceptance never enters the DAG
        src = paths.factory / rel
        if digest_file(src) != f["digest"]:
            print(f"split: {rel} does not match its manifest", file=sys.stderr)
            raise SystemExit(2)
        dst = work / "split" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        out[name] = f["digest"]
    _write_json(work / "split.json", {"case": case, "files": out, "split_manifest": digest_json(man)})


def stage_features(root: Path, case: str, work: Path, params: dict[str, Any]) -> None:
    contract = load_document(
        root / "contracts/cases" / params.get("contract_case", case) / "data.yaml", expect=DataContract
    )
    assert isinstance(contract, DataContract)
    features = list(params.get("features", []))
    if (work / "split" / "train.npz").exists():  # images: arrays pass through unchanged
        out = {}
        for split in ("train", "dev"):
            dst = work / "features" / f"{split}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "split" / f"{split}.npz", dst)
            out[split] = digest_file(dst)
        _write_json(
            work / "features.json", {"case": case, "features": ["images"], "target": "label", "files": out}
        )
        return
    va.check_feature_columns(features, contract)  # leakage gate before anything is fitted
    lagged = list(params.get("lagged_inputs", []))
    unknown_lag = sorted(set(lagged) - set(contract.lag_only))
    if unknown_lag:
        print(f"features: {unknown_lag} are not lag-only columns in the data contract", file=sys.stderr)
        raise SystemExit(2)
    target = contract.label.column
    out = {}
    for split in ("train", "dev"):
        src = work / "split" / f"{split}.parquet"
        df = pd.read_parquet(src)
        cols = ["row_id", *features, *lagged, target]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"features: missing columns {missing}", file=sys.stderr)
            raise SystemExit(2)
        view = df[cols].rename(columns={c: f"lagged_input__{c}" for c in lagged})
        dst = work / "features" / f"{split}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        view.to_parquet(dst, index=False)
        out[split] = digest_file(dst)
    _write_json(
        work / "features.json",
        {
            "case": case,
            "features": features,
            "target": target,
            "files": out,
            "lagged_inputs": {c: contract.lag_only[c] for c in lagged},
        },
    )


def _case_pipeline(case: str, stage: str) -> Any:
    """The case adapter's pipeline module, or exit 69 when the case has none (ADR-0034)."""
    try:
        module = case_module(case, "pipeline")
    except CaseNotImplemented:
        module = None
    if module is None or not callable(getattr(module, stage, None)):
        print(f"{stage} for case {case!r} is not implemented yet (U02–U06)", file=sys.stderr)
        raise SystemExit(EXIT_NOT_IMPLEMENTED)
    return module


def stage_train(root: Path, case: str, work: Path, params: dict[str, Any]) -> None:
    if case != "fixture":
        _case_pipeline(case, "train").train(root, work, params)
        return
    df = pd.read_parquet(work / "features" / "train.parquet")
    target = json.loads((work / "features.json").read_text())["target"]
    model = {
        "kind": "mean",
        "value": round(float(df[target].mean()) * float(params["train"]["scale"]), 6),
        "device": params["device"],
    }
    _write_json(work / "model" / "model.json", model)


def stage_predict_dev(root: Path, case: str, work: Path, params: dict[str, Any]) -> None:
    if case != "fixture":
        _case_pipeline(case, "predict_dev").predict_dev(root, work, params)
        return
    model = json.loads((work / "model" / "model.json").read_text())
    dev = pd.read_parquet(work / "features" / "dev.parquet")
    pred = pd.DataFrame({"row_id": dev["row_id"], "prediction": model["value"]})
    dst = work / "predictions" / "dev.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(dst, index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--case", required=True)
    # the supervised executor (control/executor.py) appends these two to every child; the job token is
    # also how it proves the process is its own (cmdline match), so the stage must accept and ignore it
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--job-token", default=None)
    a = ap.parse_args(argv)
    root = find_project_root()
    work = FactoryPaths(root).work / a.case
    work.mkdir(parents=True, exist_ok=True)
    params = _params(root, a.case)
    globals()[f"stage_{a.stage}"](root, a.case, work, params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
