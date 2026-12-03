"""B02 CPU spike: prove the locked stack works on this Mac and measure cost.

Each step runs in its own subprocess so wall time and peak RSS are per step:

    uv run python -m mlops_factory.spike all --out .factory/evidence/B02/spike.json

Steps never download implicitly: `weights` uses only the revisions pinned in
assets/models.yaml and refuses anything that is not safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlops_factory.paths import FactoryPaths, find_project_root

STEPS = ("import_core", "sklearn_skops", "mlflow_registry", "torch_cpu", "weights_vision", "weights_nlp")


def _step_import_core() -> dict[str, Any]:
    import duckdb  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
    import sklearn  # noqa: F401

    return {"ok": True}


def _step_sklearn_skops() -> dict[str, Any]:
    import numpy as np
    import skops.io as sio
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 8))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    out: dict[str, Any] = {}
    for name, est in {
        "logreg": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]),
        "hgb": HistGradientBoostingClassifier(max_iter=50, random_state=0),
    }.items():
        est.fit(x, y)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, f"{name}.skops")
            sio.dump(est, path)
            untrusted = sio.get_untrusted_types(file=path)
            loaded = sio.load(path, trusted=untrusted)
            same = bool(np.array_equal(loaded.predict_proba(x), est.predict_proba(x)))
        out[name] = {"untrusted_types": untrusted, "roundtrip_identical": same}
        if not same:
            raise AssertionError(f"{name} skops roundtrip changed predictions")
    return out


def _step_mlflow_registry() -> dict[str, Any]:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    from mlflow.tracking.client import MlflowClient

    with tempfile.TemporaryDirectory() as d:
        uri = f"sqlite:///{d}/mlflow.db"
        art = Path(d, "artifacts")
        art.mkdir()
        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        exp_id = client.create_experiment("spike", artifact_location=art.as_uri())
        run = client.create_run(exp_id, tags={"factory.trial_key": "spike-1"})
        client.log_param(run.info.run_id, "alpha", "0.1")
        client.log_metric(run.info.run_id, "ap", 0.5)
        model_file = Path(d, "model.skops")
        model_file.write_bytes(b"not-a-real-model")
        client.log_artifact(run.info.run_id, str(model_file), artifact_path="bundle")
        client.set_terminated(run.info.run_id, "FINISHED")
        client.create_registered_model("spike-model")
        source = f"{run.info.artifact_uri}/bundle"
        mv1 = client.create_model_version(
            "spike-model", source, run_id=run.info.run_id, tags={"factory.candidate_key": "c1"}
        )
        mv2 = client.create_model_version("spike-model", source, run_id=run.info.run_id)
        client.set_registered_model_alias("spike-model", "champion", mv1.version)
        pinned = client.get_model_version_by_alias("spike-model", "champion").version
        client.set_registered_model_alias("spike-model", "champion", mv2.version)
        moved = client.get_model_version_by_alias("spike-model", "champion").version
        found = client.search_runs([exp_id], "tags.`factory.trial_key` = 'spike-1'")
        return {
            "mlflow": mlflow.__version__,
            "versions": [mv1.version, mv2.version],
            "alias_initial": pinned,
            "alias_after_move": moved,
            "pinned_version_stable": client.get_model_version("spike-model", pinned).version == pinned,
            "runs_found_by_tag": len(found),
        }


def _step_torch_cpu() -> dict[str, Any]:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

    def run_once() -> float:
        torch.manual_seed(0)
        net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(8 * 26 * 26, 10),
        )
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        x = torch.randn(64, 1, 28, 28)
        y = torch.randint(0, 10, (64,))
        for _ in range(5):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(x), y)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        return float(loss)

    a, b = run_once(), run_once()
    return {
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cpu_repeat_identical_loss": a == b,
        "loss": a,
    }


def _models_manifest(root: Path) -> dict[str, Any]:
    import yaml

    data: dict[str, Any] = yaml.safe_load((root / "assets" / "models.yaml").read_text())
    return data


def _hf_local(root: Path, model_id: str) -> Path:
    from huggingface_hub import snapshot_download

    spec = _models_manifest(root)["models"][model_id]
    os.environ["HF_HOME"] = str(FactoryPaths(root).hf_home)
    return Path(
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            allow_patterns=spec["allow_patterns"],
            local_dir=FactoryPaths(root).models / model_id,
        )
    )


def _step_weights_vision() -> dict[str, Any]:
    import timm
    import torch
    from safetensors.torch import load_file

    root = find_project_root()
    local = _hf_local(root, "mobilenetv3_small_100")
    files = sorted(p.name for p in local.iterdir() if p.is_file())
    if any(f.endswith((".bin", ".pth", ".pt", ".pkl")) for f in files):
        raise AssertionError(f"non-safetensors weights fetched: {files}")
    model = timm.create_model("mobilenetv3_small_100", pretrained=False)
    missing, unexpected = model.load_state_dict(load_file(local / "model.safetensors"), strict=True)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 224, 224))
    return {
        "files": files,
        "logits_shape": list(out.shape),
        "params": sum(p.numel() for p in model.parameters()),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }


def _step_weights_nlp() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    root = find_project_root()
    local = _hf_local(root, "all-MiniLM-L6-v2")
    files = sorted(p.name for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts)
    if any(f.endswith((".bin", ".pth", ".pt", ".pkl", ".h5", ".msgpack", ".onnx")) for f in files):
        raise AssertionError(f"non-safetensors weights fetched: {files}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = SentenceTransformer(str(local), device="cpu", trust_remote_code=False, local_files_only=True)
    emb = model.encode(["free entry win a prize", "see you at lunch"], normalize_embeddings=True)
    return {"files": files, "dim": int(emb.shape[1]), "max_seq_length": int(model.max_seq_length or 0)}


def run_step(name: str) -> dict[str, Any]:
    result: dict[str, Any] = globals()[f"_step_{name}"]()
    return result


def _child(name: str) -> None:
    t0 = time.perf_counter()
    try:
        result: dict[str, Any] = {"ok": True, "result": run_step(name)}
    except Exception as exc:  # noqa: BLE001 - report every failure class
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    result["inner_seconds"] = round(time.perf_counter() - t0, 3)
    # ru_maxrss is bytes on macOS (kilobytes on Linux)
    scale = 1 if sys.platform == "darwin" else 1024
    result["self_peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20, 1)
    print("SPIKE_RESULT " + json.dumps(result, default=str))


def _lock_digest() -> str | None:
    from mlops_factory.canonical import digest_file

    try:
        return digest_file(find_project_root() / "uv.lock")
    except Exception:  # noqa: BLE001
        return None


def _parent(steps: list[str], out: Path | None, threads: int) -> int:
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "TMPDIR", "LANG", "HF_HUB_OFFLINE"}}
    env.update(
        {
            "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
            "VECLIB_MAXIMUM_THREADS": str(threads),
            "TOKENIZERS_PARALLELISM": "false",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    report: dict[str, Any] = {
        "schema_version": "factory.spike/v1",
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "threads": threads,
        "steps": {},
        "uv_lock": _lock_digest(),
    }
    failed = False
    for name in steps:
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "mlops_factory.spike", "--child", name],
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        wall = time.perf_counter() - t0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("SPIKE_RESULT ")), None)
        res: dict[str, Any] = (
            json.loads(line[len("SPIKE_RESULT ") :])
            if line
            else {"ok": False, "error": f"exit {proc.returncode}: {proc.stderr[-1500:]}"}
        )
        res["wall_seconds"] = round(wall, 3)
        res["cpu_seconds"] = round((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime), 3)
        res["exit_code"] = proc.returncode
        report["steps"][name] = res
        failed |= not res.get("ok", False)
        print(
            f"{name:<16} ok={res.get('ok')} wall={res['wall_seconds']}s "
            f"rss={res.get('self_peak_rss_mib')}MiB",
            flush=True,
        )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if failed else 0


# --------------------------------------------------------------------------------------
# Z01: the M7 measurement report (docs/dev/report/m7-spike.md) and its validator.
#
# The report is a record of measurements, so the validator checks the *form of the claim*:
# every measured row names its command and exit code, every unmeasured row says why, and a
# recommendation only cites measured rows. It cannot re-run the measurements offline.
# --------------------------------------------------------------------------------------

M7_REPORT_STATES = ("measured", "not_measured", "failed")
M7_ROW_COLUMNS = ("項目", "状態", "値", "コマンド", "終了コード", "備考")
M7_DECISION_COLUMNS = ("判断", "推奨", "根拠", "停止条件", "備考")
M7_SPIKE_SECTIONS = ("S1", "S2", "S3", "S4", "S5")
M7_DECISION_HEADING = "採用の見立て"
M7_ENV_HEADING = "環境"

_ROW_ID = re.compile(r"^([A-Z][0-9]?-\d+)\s+(.+)$")
_ID_REF = re.compile(r"\b([A-Z][0-9]?-\d+)\b")
_VERSION_LIKE = re.compile(r"(?<![\w.])\d+\.\d+\.\d+(?![\w])")
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_EMPTY_CELLS = {"", "-", "—", "n/a", "N/A", "none", "None", "TBD", "tbd", "todo", "TODO"}


@dataclass(frozen=True)
class SpikeRow:
    section: str
    row_id: str
    item: str
    state: str
    value: str
    command: str
    exit_code: str
    note: str


@dataclass(frozen=True)
class SpikeDecision:
    decision: str
    recommendation: str
    evidence: str
    stop_condition: str
    note: str

    @property
    def cited_ids(self) -> list[str]:
        refs: list[str] = _ID_REF.findall(self.evidence)
        return refs


@dataclass
class SpikeReport:
    sections: dict[str, str] = field(default_factory=dict)  # section key -> heading text
    rows: list[SpikeRow] = field(default_factory=list)
    decisions: list[SpikeDecision] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # structural problems found while parsing

    def rows_in(self, section: str) -> list[SpikeRow]:
        return [r for r in self.rows if r.section == section]

    def row(self, row_id: str) -> SpikeRow | None:
        return next((r for r in self.rows if r.row_id == row_id), None)


def _split_cells(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(body)]


def _unwrap(cell: str) -> str:
    """Drop one level of surrounding backticks (a command or a literal value)."""
    c = cell.strip()
    if len(c) >= 2 and c.startswith("`") and c.endswith("`") and c.count("`") == 2:
        return c[1:-1].strip()
    return c


def _section_key(heading: str) -> str:
    m = re.match(r"^(S[1-5])\b", heading)
    if m:
        key: str = m.group(1)
        return key
    if heading.startswith(M7_DECISION_HEADING):
        return "DECISION"
    if heading.startswith(M7_ENV_HEADING):
        return "E"
    return heading


def parse_m7_report(text: str) -> SpikeReport:
    """Parse the Markdown report into rows; structural problems go to `report.problems`."""
    report = SpikeReport()
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            blocks.append((heading, []))
        elif blocks:
            blocks[-1][1].append(line)
    for heading, lines in blocks:
        key = _section_key(heading)
        report.sections[key] = heading
        tables: list[list[str]] = []
        cur: list[str] = []
        for ln in lines:
            if ln.strip().startswith("|"):
                cur.append(ln)
            elif cur:
                tables.append(cur)
                cur = []
        if cur:
            tables.append(cur)
        for tbl in tables:
            header = tuple(_split_cells(tbl[0]))
            if key == "DECISION":
                if header != M7_DECISION_COLUMNS:
                    report.problems.append(f"{key}: table header {header} != {M7_DECISION_COLUMNS}")
                    continue
                for ln in tbl[2:]:
                    c = _split_cells(ln)
                    if len(c) != len(M7_DECISION_COLUMNS):
                        report.problems.append(f"{key}: row has {len(c)} cells: {ln[:80]}")
                        continue
                    report.decisions.append(SpikeDecision(*[_unwrap(x) for x in c]))
            elif key in M7_SPIKE_SECTIONS or key == "E":
                if header != M7_ROW_COLUMNS:
                    report.problems.append(f"{key}: table header {header} != {M7_ROW_COLUMNS}")
                    continue
                for ln in tbl[2:]:
                    c = _split_cells(ln)
                    if len(c) != len(M7_ROW_COLUMNS):
                        report.problems.append(f"{key}: row has {len(c)} cells (want 6): {ln[:80]}")
                        continue
                    m = _ROW_ID.match(c[0])
                    if not m:
                        report.problems.append(f"{key}: row without an id prefix in 項目: {c[0][:60]!r}")
                        continue
                    report.rows.append(
                        SpikeRow(
                            section=key,
                            row_id=m.group(1),
                            item=m.group(2),
                            state=c[1].strip("` "),
                            value=_unwrap(c[2]),
                            command=_unwrap(c[3]),
                            exit_code=c[4].strip("` "),
                            note=c[5],
                        )
                    )
    return report


def validate_m7_report(report: SpikeReport) -> list[str]:
    """Return every way the report breaks the Z01 rules (empty list = well formed)."""
    problems = list(report.problems)
    for key in (*M7_SPIKE_SECTIONS, "DECISION", "E"):
        if key not in report.sections:
            problems.append(f"missing section {key}")
    seen: set[str] = set()
    for r in report.rows:
        where = f"{r.row_id} ({r.item[:40]})"
        if r.row_id in seen:
            problems.append(f"{where}: duplicate row id")
        seen.add(r.row_id)
        if r.state not in M7_REPORT_STATES:
            problems.append(f"{where}: 状態 {r.state!r} is not one of {M7_REPORT_STATES}")
            continue
        if not r.row_id.startswith(r.section if r.section != "E" else "E"):
            problems.append(f"{where}: id does not belong to section {r.section}")
        if r.state == "measured":
            if r.value in _EMPTY_CELLS:
                problems.append(f"{where}: measured row without a 値")
            if r.command in _EMPTY_CELLS:
                problems.append(f"{where}: measured row without a コマンド")
            if not re.fullmatch(r"-?\d+", r.exit_code):
                problems.append(f"{where}: measured row needs an integer 終了コード, got {r.exit_code!r}")
        else:
            if r.note in _EMPTY_CELLS:
                problems.append(f"{where}: {r.state} row without a reason in 備考")
            if _VERSION_LIKE.search(r.value):
                problems.append(f"{where}: {r.state} row carries a version-like 値 {r.value!r}")
    for key in M7_SPIKE_SECTIONS:
        if key in report.sections and not any(r.state == "measured" for r in report.rows_in(key)):
            problems.append(f"{key}: no measured row")
    if not report.decisions:
        problems.append("採用の見立て: no decision rows")
    known = {r.row_id: r for r in report.rows}
    for d in report.decisions:
        where = f"decision {d.decision[:40]!r}"
        if d.stop_condition in _EMPTY_CELLS:
            problems.append(f"{where}: 停止条件 is empty")
        if d.recommendation in _EMPTY_CELLS:
            problems.append(f"{where}: 推奨 is empty")
        cited = d.cited_ids
        if not cited:
            problems.append(f"{where}: cites no row")
        for rid in cited:
            row = known.get(rid)
            if row is None:
                problems.append(f"{where}: cites unknown row {rid}")
        if cited and not any(known[c].state == "measured" for c in cited if c in known):
            problems.append(f"{where}: cites no measured row")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", default=["all"])
    ap.add_argument("--child")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.child:
        _child(a.child)
        return 0
    steps = list(STEPS) if a.steps == ["all"] else a.steps
    unknown = set(steps) - set(STEPS)
    if unknown:
        print(f"unknown steps: {sorted(unknown)}", file=sys.stderr)
        return 64
    return _parent(steps, a.out, a.threads)


if __name__ == "__main__":
    raise SystemExit(main())
