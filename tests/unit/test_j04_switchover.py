"""J04-S3 (unit): DVC is gone from the product, and the loop and the bench run on the new path.

- no `dvc` import, command, `.dvc` setting or generated `dvc.yaml`/`dvc.lock` is left in `src/` (a scanner,
  with its own tests on synthetic sources and a short list of legacy-reading sites that each give a
  reason), none in `pipelines/`, no `.dvc/` or `.dvcignore` at the root, no dvc package in
  `pyproject.toml` or `uv.lock`;
- `pipelines/<case>/pipeline.yaml` is the definition and is what `runner.render` writes today;
- the re-run judgement (`runner.stale_stages`) is the stage cache's: the DVC `stale_before` values measured
  on 2026-11-21 (docs/dev/report/m7-j04-equivalence.md) for the same changes are the expectations;
- the experiment loop's trial (`workspace.repro`) and the reproduction bench (`executor="temporal"`) run
  the pipeline workflow for real (a local Temporal dev server and worker, real stages), the trial's
  workspace has no DVC or git repository, and a kill-switch stop leaves no process behind.

The real Temporal tests need the `temporal` CLI (Homebrew) on PATH and FAIL without it (never skipped).
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
import yaml

from mlops_factory.bench import repro as bench_repro
from mlops_factory.bench.load import BenchRefused
from mlops_factory.canonical import digest_file
from mlops_factory.contracts.pipeline_spec import PipelineSpec
from mlops_factory.loops.experiment import workspace
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import stagecache as sc
from mlops_factory.orchestration.activities import run_case_sync
from mlops_factory.orchestration.spec import load_pipeline_yaml, load_spec, spec_for_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import runner

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
SIX = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
STAGES = ["validate", "split", "features", "train", "predict_dev"]


def _need_temporal() -> None:
    try:
        rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(f"J04 tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)


# ----------------------------------------------------------------------------- the DVC scanner

FORBIDDEN_LITERALS = {"dvc", ".dvc", ".dvcignore", "dvc.yaml", "dvc.lock", "dvc repro", "dvc init"}
FORBIDDEN_SUFFIXES = ("dvc.yaml", "dvc.lock")

# Sites that still NAME a DVC artifact without using DVC. Each needs a reason; a new site is a failure.
LEGACY_READERS: dict[str, str] = {
    "lineage/freeze.py": (
        "the candidate.v1 freeze path reads `pipelines/<case>/dvc.lock` from the source snapshot into "
        "`dvc_lock` (M5 candidates stay readable and freezable as v1; the file is gone now, so None)"
    ),
    "harness/trace.py": "a list of files the transcript recorder never copies (protects an old name too)",
    "lineage/toy.py": (
        "the toy project that stands in for the M5 candidates writes the `dvc.lock` a candidate.v1 "
        "records (test support for the v1 reader; it does not use DVC)"
    ),
}


def scan_dvc(src: Path, allowed: dict[str, str] | None = None) -> list[str]:
    """Every use of DVC in the Python sources below `src`: an import, an exact command or path literal,
    an f-string that builds a `dvc.yaml`/`dvc.lock` path. Docstrings and comments are not code and are
    skipped. `allowed` maps a path (relative to `src`) to the reason it may keep naming a DVC file."""
    allowed = LEGACY_READERS if allowed is None else allowed
    found: list[str] = []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(src).as_posix()
        if rel in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                    docstrings.add(id(body[0].value))
        in_fstring = {
            id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values
        }
        for node in ast.walk(tree):
            where = f"{rel}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Import):
                found += [f"{where} import {a.name}" for a in node.names if a.name.split(".")[0] == "dvc"]
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] == "dvc":
                    found.append(f"{where} from {node.module} import ...")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and id(node) not in in_fstring  # an f-string is judged as a whole, below
            ):
                if node.value in FORBIDDEN_LITERALS or node.value.endswith(("/dvc.yaml", "/dvc.lock")):
                    found.append(f"{where} literal {node.value!r}")
            elif isinstance(node, ast.JoinedStr):
                parts = [
                    v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                ]
                if any(p.endswith(FORBIDDEN_SUFFIXES) for p in parts):
                    found.append(f"{where} f-string path to a DVC file")
    return found


def test_scanner_finds_imports_commands_and_generated_paths(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(
        '"""Docstrings may say DVC and "dvc" freely."""\n'
        "import dvc.repo\n"
        "from dvc import main\n"
        "import subprocess, sys\n"
        'subprocess.run([sys.executable, "-m", "dvc", "repro"])\n'
        'p = ".dvcignore"\n'
        'q = "pipelines/x/dvc.yaml"\n'
        'r = f"pipelines/{case}/dvc.lock"\n'
        'import shutil\nshutil.which("dvc")\n'
    )
    (tmp_path / "good.py").write_text(
        '"""About dvc."""\n# a comment about dvc.lock\nname = "dvc-cache"\nvalue = "device"\n'
    )
    hits = scan_dvc(tmp_path, allowed={})
    kinds = " | ".join(hits)
    assert all(h.startswith("bad.py") for h in hits), hits
    assert "import dvc.repo" in kinds and "from dvc import" in kinds
    assert kinds.count("literal 'dvc'") == 2  # the `-m dvc` argument and `shutil.which("dvc")`
    assert "literal '.dvcignore'" in kinds and "f-string path to a DVC file" in kinds
    assert "literal 'pipelines/x/dvc.yaml'" in kinds  # a path that ends in a DVC file name
    assert len(hits) == 7, hits  # (import, from, 2 x "dvc", ".dvcignore", the dvc.yaml path, the f-string)
    assert scan_dvc(tmp_path, allowed={"bad.py": "reason"}) == []


def test_no_dvc_in_the_product_code() -> None:
    assert scan_dvc(SRC) == []


def test_every_legacy_reader_still_exists_and_gives_a_reason() -> None:
    for rel, reason in LEGACY_READERS.items():
        assert (SRC / rel).is_file(), f"{rel} no longer exists: drop it from LEGACY_READERS"
        assert len(reason) > 30
        # an exemption that no longer hides anything is dead weight: it must still name a DVC file
        assert scan_dvc(SRC, allowed={k: v for k, v in LEGACY_READERS.items() if k != rel}) != [], rel


def test_no_dvc_repository_or_dependency_is_left() -> None:
    assert not (ROOT / ".dvc").exists() and not (ROOT / ".dvcignore").exists()
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text()).get("dependency-groups", {})
    every = [*deps, *(d for group in groups.values() for d in group if isinstance(d, str))]
    names = [re.split(r"[<>=!~ \[]", d, maxsplit=1)[0].lower() for d in every]
    assert not [n for n in names if n == "dvc" or n.startswith("dvc-")], names
    locked = [p["name"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]]
    assert not [n for n in locked if n == "dvc" or n.startswith("dvc-")], "uv.lock still pins DVC packages"


@pytest.mark.slow
def test_the_lock_matches_pyproject_without_network() -> None:
    """J04-S3 'the lock reproduces': `uv lock --check` (offline, read-only) finds `uv.lock` consistent with
    `pyproject.toml`, so dropping `dvc` from the one means the other was regenerated."""
    proc = subprocess.run(
        ["uv", "lock", "--check", "--offline"], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-1500:]


# ----------------------------------------------------------------------------- pipelines/


@pytest.mark.parametrize("case", SIX)
def test_pipelines_hold_the_definition_and_params_not_dvc_files(case: str, tmp_path: Path) -> None:
    d = ROOT / "pipelines" / case
    assert sorted(p.name for p in d.iterdir()) == ["params.yaml", "pipeline.yaml"]
    spec = load_pipeline_yaml(ROOT, case)
    assert isinstance(spec, PipelineSpec) and spec.case == case
    assert [s.name for s in spec.stages] == STAGES
    assert spec.params_file == f"pipelines/{case}/params.yaml"
    # the committed definition is what `render` writes now (nothing is stale), and `load_spec` reads it
    runner.render(tmp_path, case)
    for name in ("pipeline.yaml", "params.yaml"):
        assert (d / name).read_text() == (tmp_path / "pipelines" / case / name).read_text(), name
    assert load_spec(ROOT, case) == spec == spec_for_case(case, root=ROOT)


@pytest.mark.parametrize("case", SIX)
def test_acceptance_data_is_not_an_input_of_any_stage(case: str) -> None:
    spec = load_pipeline_yaml(ROOT, case)
    refs = [r for st in spec.stages for r in (*st.inputs, *st.outputs, *st.code_deps)]
    assert refs and not [r for r in refs if "operator" in r or "acceptance" in r], refs


def test_render_writes_no_dvc_yaml_and_a_test_case_gets_no_pipeline_yaml(tmp_path: Path) -> None:
    out = runner.render(tmp_path, "nlp_demo")
    assert out == tmp_path / "pipelines/nlp_demo/pipeline.yaml"
    assert sorted(p.name for p in out.parent.iterdir()) == ["params.yaml", "pipeline.yaml"]
    # `fixture` names no contract case of its own: derived on every load (as the J02/J03 tests rely on)
    params = {"assets": ["a"], "features": ["x"], "train": {"scale": 1.0}, "device": "cpu"}
    out = runner.render(tmp_path, "fixture", params, contract_case="anomaly_demo")
    assert out.name == "params.yaml" and not (out.parent / "pipeline.yaml").exists()
    assert [s.name for s in load_spec(tmp_path, "fixture").stages] == STAGES
    # a stale file of an earlier render is removed rather than trusted
    (out.parent / "pipeline.yaml").write_text("stale")
    runner.render(tmp_path, "fixture", params, contract_case="anomaly_demo")
    assert not (out.parent / "pipeline.yaml").exists()


def test_runner_has_no_dvc_api() -> None:
    for name in ("dvc", "dvc_env", "RAN", "SKIPPED", "RUN_CACHE"):
        assert not hasattr(runner, name), name
    assert callable(runner.run) and callable(runner.render) and callable(runner.stale_stages)
    runner_text = (SRC / "pipelines" / "runner.py").read_text()
    assert "repro" not in runner_text.replace("reproduc", "")


def test_init_repo_only_creates_the_layout(tmp_path: Path) -> None:
    runner.init_repo(tmp_path)
    assert (tmp_path / ".factory" / "work").is_dir()
    assert not (tmp_path / ".dvc").exists() and not (tmp_path / ".git").exists()


# ----------------------------------------------------------------------------- the re-run judgement


def _fixture_project(tmp_path: Path, name: str = "proj") -> Path:
    """The test-only `fixture` case on the anomaly fixture rows (the project of test_pipeline.py)."""
    import pandas as pd

    from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef

    root = tmp_path / name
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
    paths = FactoryPaths(root).ensure()
    d = paths.data / "splits" / "fixture"
    d.mkdir(parents=True)
    entries = []
    for part_name, part in (("train", df.iloc[:200]), ("dev", df.iloc[200:])):
        f = d / f"{part_name}.parquet"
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
    feats = ["Type", "Air temperature [K]", "Torque [Nm]"]
    runner.render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": feats, "train": {"scale": 1.0}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    return root


def _edit_params(root: Path, **changes: object) -> None:
    p = root / "pipelines/fixture/params.yaml"
    data = yaml.safe_load(p.read_text())
    data.update(changes)
    p.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.mark.slow
@pytest.mark.timeout(400)
def test_stale_stages_is_the_stage_cache_judgement(tmp_path: Path) -> None:
    """Measured on DVC (2026-11-21, same fixture project): `stale_before` = [] after a clean run, ['train']
    after a `train` params change, ['train', 'predict_dev'] after a `device` change."""
    root = _fixture_project(tmp_path)
    assert runner.stale_stages(root, "fixture") == STAGES  # nothing ran yet
    results = run_case_sync(root, "fixture")
    assert [r.status for r in results] == ["ran"] * 5 and [r.stage for r in results] == STAGES
    assert runner.stale_stages(root, "fixture") == []
    _edit_params(root, train={"scale": 2.0})
    assert runner.stale_stages(root, "fixture") == ["train"]
    _edit_params(root, train={"scale": 1.0}, device="mps")
    assert runner.stale_stages(root, "fixture") == ["train", "predict_dev"]
    _edit_params(root, device="cpu")
    assert runner.stale_stages(root, "fixture") == []  # back to what the records describe
    (root / ".factory/work/fixture/model/model.json").write_text("{}")  # an output edited by hand
    assert runner.stale_stages(root, "fixture") == ["train", "predict_dev"]


def test_stale_stages_treats_an_unreadable_project_as_everything_stale(tmp_path: Path) -> None:
    assert runner.stale_stages(tmp_path, "anomaly_demo") == STAGES  # no params.yaml, no inputs


@pytest.mark.slow
@pytest.mark.timeout(400)
def test_pipeline_provenance_is_read_from_the_cache_records_and_the_ledger(tmp_path: Path) -> None:
    """candidate.v2's provenance is not written by hand: it needs the stage-cache records of the last run
    AND a succeeded workflow in the ledger that recorded exactly those keys."""
    from mlops_factory.contracts.pipeline_spec import stage_cache_key_from_files
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.lineage.freeze import FreezeRefused, pipeline_provenance
    from mlops_factory.orchestration.ledger import mirror_outcome
    from mlops_factory.orchestration.spec import load_params_doc, normalise_params
    from mlops_factory.orchestration.workflows import OutcomeRecord

    root = _fixture_project(tmp_path)
    paths = FactoryPaths(root)

    def refused() -> str:
        with pytest.raises(FreezeRefused) as exc:
            pipeline_provenance(root, "fixture")
        return str(exc.value.reason)

    assert refused() == "provenance_missing"  # nothing ran: no stage-cache records
    results = run_case_sync(root, "fixture")  # records, but not through a workflow: no ledger events
    assert [r.status for r in results] == ["ran"] * 5
    assert refused() == "provenance_missing"

    digest = "sha256:" + "7" * 64
    seq = {"n": 0}

    def mirror(wid: str, run: str, state: str, stages: list[Any] = results) -> None:
        def one(event: str, **kw: Any) -> None:
            seq["n"] += 1
            rec = OutcomeRecord(
                workflow_id=wid, case="fixture", request_digest=digest, attempt=1, event=event, **kw
            )  # type: ignore[arg-type]
            with Ledger(paths.control_db) as led:
                mirror_outcome(led, rec, f"{wid}:{run}:{seq['n']}", run)

        one("started")
        for r in stages:
            one("stage", stage=r.stage, stage_result=r)
        one("finished", state=state, reason="completed" if state == "succeeded" else "stage_failed")

    mirror("pipeline-fixture-1-1-1", "r1", "failed")  # a workflow that did not succeed does not count
    assert refused() == "provenance_missing"
    mirror("pipeline-fixture-2-2-2", "r2", "succeeded", stages=results[:4])  # one stage missing: other keys
    assert refused() == "provenance_missing"
    mirror("pipeline-fixture-3-3-3", "r3", "succeeded")
    prov = pipeline_provenance(root, "fixture")
    doc = load_params_doc(root, "fixture")
    spec = load_spec(root, "fixture")
    assert prov.engine == "temporal" and prov.workflow_id == "pipeline-fixture-3-3-3"
    assert prov.stage_cache_keys == {
        st.name: stage_cache_key_from_files(spec, st.name, root, normalise_params(spec, st.name, doc))
        for st in spec.stages
    }
    mirror("pipeline-fixture-4-4-4", "r4", "succeeded")  # the latest succeeded workflow of these keys
    assert pipeline_provenance(root, "fixture").workflow_id == "pipeline-fixture-4-4-4"

    # the project moved on: the keys no longer match what the run recorded
    _edit_params(root, train={"scale": 2.0})
    assert refused() == "provenance_mismatch"
    _edit_params(root, train={"scale": 1.0})
    assert pipeline_provenance(root, "fixture").workflow_id == "pipeline-fixture-4-4-4"
    # an output edited after the run
    (root / ".factory/work/fixture/model/model.json").write_text("{}")
    assert refused() == "provenance_mismatch"


def _dead_marker(cache: sc.StageCache, stage: str) -> None:
    assert cache.begin(stage, "sha256:" + "0" * 64, 1)
    doc = cache.marker(stage)
    assert doc is not None
    doc["owner"] = {"pid": 2**22 + 12345, "create_time": 1.0}  # a process that is not there
    cache.marker_path(stage).write_text(json.dumps(doc))


def test_release_dead_markers_clears_only_dead_owners_and_audits(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    FactoryPaths(root).ensure()
    cache = sc.StageCache(root, "anomaly_demo")
    _dead_marker(cache, "train")
    assert cache.begin("split", "sha256:" + "1" * 64, 1)  # this process owns it: alive
    assert cache.marker_status("train").state == sc.OWNER_DEAD
    assert cache.marker_status("split").state == sc.LIVE
    assert runner.release_dead_markers(root, "anomaly_demo") == ["train"]
    assert cache.marker_status("train").state == "none"
    assert cache.marker_status("split").state == sc.LIVE  # a live owner is never released
    audit = [json.loads(line) for line in cache.audit_path.read_text().splitlines()]
    assert [(a["action"], a["stage"], a["reason"]) for a in audit] == [
        ("clear_marker", "train", runner.STALE_MARKER_REASON)
    ]
    assert runner.release_dead_markers(root, "anomaly_demo") == []  # nothing left to release


def test_a_plain_run_does_not_release_markers(tmp_path: Path) -> None:
    """Only a controller that classified the attempt asks for it (`release_stale_markers=True`)."""
    import inspect

    sig = inspect.signature(runner.run)
    assert sig.parameters["release_stale_markers"].default is False
    assert sig.parameters["retry_failed"].default is False
    text = (SRC / "pipelines" / "runner.py").read_text()
    assert "if release_stale_markers:" in text


def test_run_refuses_early_when_the_case_workspace_is_in_use(tmp_path: Path) -> None:
    from filelock import FileLock

    root = tmp_path / "proj"
    paths = FactoryPaths(root).ensure()
    with FileLock(str(paths.locks / "pipeline-anomaly_demo.lock")), pytest.raises(runner.PipelineBusy):
        runner.run(root, "anomaly_demo")


def test_run_reports_an_unreadable_request_as_a_failure_without_starting_anything(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    FactoryPaths(root).ensure()
    rec = runner.run(root, "anomaly_demo")  # no params.yaml, no inputs
    assert rec["exit_code"] == 1 and rec["workflow_id"] is None and rec["ran"] == []
    assert "pipeline request invalid" in rec["stderr_tail"]
    assert not (root / ".factory" / "temporal" / "server.json").exists()  # no server was started for it
    assert json.loads((root / ".factory/work/anomaly_demo/pipeline-run.json").read_text())["exit_code"] == 1


# ----------------------------------------------------------------------------- the experiment loop's trial


def _anomaly_workspace(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    from mlops_factory.testing import anomaly_demo as ta

    project = ta.make_project(tmp_path)
    code_root = workspace.package_root()
    params = runner.case_params("anomaly_demo")
    ws = tmp_path / "ws"
    workspace.build(
        project, ws, "anomaly_demo", params, code_root=code_root, code=workspace.code_digest(code_root)
    )
    return project, ws, params


def _processes_in(path: Path) -> list[str]:
    """Command lines of live processes that mention `path` (a leftover server, worker or stage)."""
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            line = " ".join(p.info["cmdline"] or [])
        except psutil.Error:
            continue
        if str(path) in line and p.pid != os.getpid():
            out.append(line[:160])
    return out


def _trial(ws: Path, case: str, **kw: object) -> workspace.TrialRun:
    started: list[tuple[int, float]] = []
    run = workspace.repro(
        ws,
        case,
        log=ws / ".factory" / "logs" / "trial.log",
        timeout=900,
        cpu_limit=None,
        should_stop=kw.pop("should_stop", lambda: False),  # type: ignore[arg-type]
        on_start=lambda pid, ct: started.append((pid, ct)),
        poll=0.1,
        grace=2.0,
    )
    assert len(started) == 1  # the runner is the session leader the controller records
    return run


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_a_loop_trial_runs_the_pipeline_workflow_in_its_own_workspace(tmp_path: Path) -> None:
    _need_temporal()
    project, ws, params = _anomaly_workspace(tmp_path)
    # the workspace is a copy with the definition, no DVC repository and no git repository
    assert (ws / "pipelines/anomaly_demo/pipeline.yaml").is_file() and (
        ws / "pipelines/anomaly_demo/params.yaml"
    ).is_file()
    assert not (ws / ".dvc").exists() and not (ws / ".dvcignore").exists() and not (ws / ".git").exists()
    assert workspace.executed_package(ws) == (ws / "src" / "mlops_factory").resolve()

    first = _trial(ws, "anomaly_demo")
    assert first.ok and first.ran == STAGES and first.cache_hits == [] and first.strays == 0, first.record()
    again = _trial(ws, "anomaly_demo")  # nothing changed: every stage is a cache hit, nothing is trained
    assert again.ok and again.ran == [] and again.cache_hits == STAGES, again.record()

    # a params-only change re-runs the stages that read it, and only those
    changed = json.loads(json.dumps(params))
    changed["train"]["iforest"]["n_estimators"] = 50
    workspace.render_params(ws, "anomaly_demo", changed)
    third = _trial(ws, "anomaly_demo")
    assert third.ok and third.ran == ["train", "predict_dev"] and third.cache_hits == STAGES[:3], (
        third.record()
    )

    out_dir = FactoryPaths(project).factory / "experiments" / "j04-outputs"
    out = workspace.store_outputs(project, ws, out_dir, "anomaly_demo", "iforest")
    pipe = out["pipeline"]
    assert "dvc_lock_digest" not in out and pipe["engine"] == "temporal"
    assert re.fullmatch(r"pipeline-anomaly_demo(-\d+){3}", pipe["workflow_id"]), pipe["workflow_id"]
    assert sorted(pipe["stage_cache_keys"]) == sorted(STAGES)
    assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", k) for k in pipe["stage_cache_keys"].values())
    # the trial's server, ledger and stage cache are the workspace's; the project's own are untouched
    assert (ws / ".factory" / "temporal").is_dir() and (ws / ".factory" / "control.sqlite").is_file()
    assert not (project / ".factory" / "temporal").exists()
    assert not (project / ".factory/work/anomaly_demo/.stage-cache").exists()
    assert (ws / ".factory/work/anomaly_demo/.stage-cache/train.json").is_file()
    assert _processes_in(ws) == [], "a server, worker or stage outlived the trial"


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_the_stage_processes_of_a_trial_import_the_workspace_code(tmp_path: Path) -> None:
    """The code a loop pins and the stage cache hashes is the code its stages run: the stage processes get
    the workspace's `src` first on their path (the executor's environment allowlist has no PYTHONPATH)."""
    _need_temporal()
    from mlops_factory.testing import anomaly_demo as ta

    project = ta.make_project(tmp_path)
    code_root = workspace.package_root()
    params = runner.case_params("anomaly_demo")
    ws = tmp_path / "ws"
    workspace.build(
        project, ws, "anomaly_demo", params, code_root=code_root, code=workspace.code_digest(code_root)
    )
    marker = "J04_STAGE_CODE_MARKER"
    stage_py = ws / "src/mlops_factory/pipelines/stage.py"
    probe = (
        "import os as _os\n"
        'if _os.environ.get("FACTORY_JOB_DIR"):\n'
        f'    open(_os.path.join(_os.environ["FACTORY_JOB_DIR"], "{marker}"), "w").write(__file__)\n\n\n'
    )
    text = stage_py.read_text()
    assert text.count('if __name__ == "__main__":') == 1
    stage_py.write_text(text.replace('if __name__ == "__main__":', probe + 'if __name__ == "__main__":'))
    run = _trial(ws, "anomaly_demo")
    # (the workspace code was edited after the pin on purpose: the trial itself does not check the pin,
    # the controller does) the validate stage ran the workspace's stage.py, not the repository's
    jobs = sorted((ws / ".factory" / "jobs").glob(f"*/{marker}"))
    assert run.ok and jobs, run.record()
    assert all(Path(j.read_text()).resolve() == stage_py.resolve() for j in jobs)
    assert len(jobs) == 5  # every stage process


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_the_kill_switch_stops_the_whole_trial_and_leaves_nothing_running(tmp_path: Path) -> None:
    _need_temporal()
    _project, ws, _params = _anomaly_workspace(tmp_path)
    asked = {"n": 0}

    def stop_when_a_stage_runs() -> bool:
        jobs = ws / ".factory" / "jobs"
        if jobs.is_dir() and any(jobs.glob("*/job.log")):
            asked["n"] += 1
        return asked["n"] >= 2

    run = _trial(ws, "anomaly_demo", should_stop=stop_when_a_stage_runs)
    assert run.interrupted and not run.ok and run.failure_class == "cancelled", run.record()
    assert _processes_in(ws) == [], "the stop left a server, worker or stage process running"
    assert run.ran != STAGES  # it did not get to the end


def test_a_trial_is_the_runner_child_with_the_workspace_code_and_the_controllers_retry_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `repro` starts (no Temporal here: `bounded` is replaced by a recorder)."""
    seen: dict[str, object] = {}

    def fake_bounded(argv: list[str], **kw: object) -> workspace.BoundedRun:
        seen.update(argv=list(argv), **kw)
        Path(str(kw["log"])).write_text("fake runner output\n")
        return workspace.BoundedRun(exit_code=0, wall_seconds=1.0, cpu_seconds=0.5)

    monkeypatch.setattr(workspace, "bounded", fake_bounded)
    ws = tmp_path / "ws"
    ws.mkdir()
    log = tmp_path / "trial.log"
    run = workspace.repro(
        ws,
        "anomaly_demo",
        log=log,
        timeout=5,
        cpu_limit=3.0,
        should_stop=lambda: False,
        on_start=lambda *_: None,
    )
    argv = seen["argv"]
    assert isinstance(argv, list)
    assert argv[:5] == [sys.executable, "-m", "mlops_factory.pipelines.runner", "run", "anomaly_demo"]
    assert "--retry-failed" in argv and "--release-stale-markers" in argv  # the controller has decided
    assert argv[argv.index("--code-root") + 1] == str((ws / "src").resolve())
    assert argv[argv.index("--result-file") + 1] == str(ws / ".factory/work/anomaly_demo/trial-run.json")
    assert seen["cwd"] == ws and seen["timeout"] == 5 and seen["cpu_limit"] == 3.0
    env = seen["env"]
    assert isinstance(env, dict) and env["PYTHONPATH"] == str((ws / "src").resolve())
    assert "dvc" not in " ".join(argv).lower()
    assert run.ok and run.ran == [] and run.cache_hits == []  # no record was written: nothing is claimed


def _recorder(into: list[str]) -> Any:
    def stop(factory: Path, **kw: object) -> bool:
        into.append("stopped")
        return True

    return stop


class _Handle:
    def __init__(self, token: str, address: str = "127.0.0.1:1") -> None:
        self.token, self.address = token, address


def _fake_runtime(monkeypatch: pytest.MonkeyPatch, *, recorded: object, start: object) -> list[str]:
    """Replace the server runtime: `read_state` answers `recorded`, `start_server` returns/raises `start`,
    `stop_server` records. Returns the list of stops."""
    stops: list[str] = []

    def fake_start(factory: Path, **kw: object) -> _Handle:
        if isinstance(start, Exception):
            raise start
        return start  # type: ignore[return-value]

    monkeypatch.setattr(rt, "read_state", lambda lay: recorded)
    monkeypatch.setattr(rt, "start_server", fake_start)
    monkeypatch.setattr(rt, "stop_server", _recorder(stops))
    return stops


def test_start_server_reports_spawned_only_for_a_server_it_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = tmp_path / ".factory"
    # nothing recorded before: this call created it
    _fake_runtime(monkeypatch, recorded=None, start=_Handle("tok-new"))
    assert runner._start_server(factory, "lite") == ("127.0.0.1:1", True)
    # a record with another token existed and `start_server` returned a different server: spawned
    _fake_runtime(monkeypatch, recorded=_Handle("tok-old"), start=_Handle("tok-new"))
    assert runner._start_server(factory, "lite")[1] is True
    # `start_server` returned the server that was already recorded (same token): adopted, not spawned
    _fake_runtime(monkeypatch, recorded=_Handle("tok-old"), start=_Handle("tok-old"))
    assert runner._start_server(factory, "lite")[1] is False
    # another run won the race (`already_running`): its address is used and it is not ours
    exc = rt.TemporalRuntimeError(rt.ALREADY_RUNNING, "running")
    _fake_runtime(monkeypatch, recorded=_Handle("tok-other"), start=exc)
    monkeypatch.setattr(runner, "_supervised_address", lambda f: "127.0.0.1:9")
    assert runner._start_server(factory, "lite") == ("127.0.0.1:9", False)
    # an unrelated runtime error is not swallowed
    _fake_runtime(monkeypatch, recorded=None, start=rt.TemporalRuntimeError(rt.TEMPORAL_MISSING, "no cli"))
    with pytest.raises(rt.TemporalRuntimeError):
        runner._start_server(factory, "lite")


@pytest.mark.parametrize(
    ("supervised", "spawned", "stops"),
    [
        ("127.0.0.1:5", None, 0),  # a supervised server is adopted: never stopped
        (None, ("127.0.0.1:6", False), 0),  # `already_running` branch: adopted, never stopped
        (None, ("127.0.0.1:7", True), 1),  # this run spawned it: stopped once
    ],
)
def test_drive_stops_only_the_server_this_run_spawned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supervised: str | None,
    spawned: tuple[str, bool] | None,
    stops: int,
) -> None:
    import asyncio
    from types import SimpleNamespace

    from mlops_factory.orchestration import worker as wk

    stopped: list[str] = []
    monkeypatch.setattr(rt, "stop_server", _recorder(stopped))
    monkeypatch.setattr(runner, "_supervised_address", lambda f: supervised)
    monkeypatch.setattr(runner, "_start_server", lambda f, p: spawned)
    # an external worker is alive: this run starts none and must not stop it either
    monkeypatch.setattr(wk, "worker_alive", lambda f: True)
    monkeypatch.setattr(wk, "read_record", lambda f: SimpleNamespace(task_queue="q"))

    async def fake_connect(address: str) -> object:
        return object()

    async def fake_start(
        client: object, request: object, queue: str, *, retry_failed: bool
    ) -> tuple[object, ...]:
        return ("pipeline-x-1-1-1", "", "existing_failed", 1, "failed", "stage_failed")

    monkeypatch.setattr(wk, "connect", fake_connect)
    monkeypatch.setattr(runner, "_start", fake_start)
    out = asyncio.run(
        runner._drive(
            tmp_path,
            SimpleNamespace(profile="lite"),
            retry_failed=False,
            timeout=5,
            code_root=None,
            install_signal_handlers=False,
        )
    )
    assert out["disposition"] == "existing_failed"
    assert len(stopped) == stops


def test_drive_stops_a_spawned_server_even_when_the_run_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from mlops_factory.orchestration import worker as wk

    stopped: list[str] = []
    monkeypatch.setattr(rt, "stop_server", _recorder(stopped))
    monkeypatch.setattr(runner, "_supervised_address", lambda f: None)
    monkeypatch.setattr(runner, "_start_server", lambda f, p: ("127.0.0.1:7", True))
    monkeypatch.setattr(wk, "worker_alive", lambda f: True)
    monkeypatch.setattr(wk, "read_record", lambda f: SimpleNamespace(task_queue="q"))

    async def boom(address: str) -> object:
        raise OSError("connect failed")

    monkeypatch.setattr(wk, "connect", boom)
    with pytest.raises(OSError):
        asyncio.run(
            runner._drive(
                tmp_path,
                SimpleNamespace(profile="lite"),
                retry_failed=False,
                timeout=5,
                code_root=None,
                install_signal_handlers=False,
            )
        )
    assert stopped == ["stopped"]


def test_a_busy_workspace_is_a_transient_failure_not_a_run(tmp_path: Path) -> None:
    from filelock import FileLock

    ws = tmp_path / "ws"
    paths = FactoryPaths(ws).ensure()
    with FileLock(str(paths.locks / "pipeline-anomaly_demo.lock")):
        run = workspace.repro(
            ws,
            "anomaly_demo",
            log=tmp_path / "t.log",
            timeout=5,
            cpu_limit=None,
            should_stop=lambda: False,
            on_start=lambda *_: None,
        )
    assert run.exit_code is None and run.failure_class == "infrastructure_transient" and run.transient


def test_prune_caches_only_removes_the_legacy_per_code_directories(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path).ensure()
    base = workspace.experiments_dir(paths) / workspace.LEGACY_CACHE_DIR
    kept, dropped = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    for code in (kept, dropped):
        (workspace.cache_dir(paths, code) / "files").mkdir(parents=True)
    other = workspace.experiments_dir(paths) / "mlflow"
    other.mkdir(parents=True)
    removed = workspace.prune_caches(paths, {kept})
    assert removed == [workspace.cache_dir(paths, dropped).name]
    assert workspace.cache_dir(paths, kept).is_dir() and other.is_dir()
    assert workspace.prune_caches(paths, set()) == [workspace.cache_dir(paths, kept).name]
    assert base.is_dir() and not any(base.iterdir())
    assert workspace.prune_caches(FactoryPaths(tmp_path / "nothing"), set()) == []


def test_the_trial_environment_is_an_allowlist_with_the_workspace_code_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("DVC_NO_ANALYTICS", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    env = workspace.stage_env(tmp_path)
    assert env["PYTHONPATH"] == str((tmp_path / "src").resolve())
    assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)
    assert env["PYTHONHASHSEED"] == "0"
    assert set(env) <= {
        *workspace.RUNNER_ENV_ALLOW,
        "PYTHONPATH",
        "PYTHONHASHSEED",
        "MLFLOW_DISABLE_AGENT_HINT",
    }
    assert "ANTHROPIC_API_KEY" not in env and "HTTPS_PROXY" not in env and not [k for k in env if "DVC" in k]


def test_the_runner_is_pinned_with_the_code_the_controller_runs_in_process() -> None:
    """The controller renders the spec in its own process (`render_params`): the modules that decide what
    it writes are part of the loop's pinned in-process code."""
    assert {"pipelines/runner.py", "orchestration/spec.py", "contracts/"} <= set(workspace.IN_PROCESS_CODE)


# ----------------------------------------------------------------------------- the reproduction bench


@pytest.fixture
def anomaly_copy(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    from mlops_factory.testing import anomaly_demo as ta

    project = ta.make_project(tmp_path / "orig")
    copy = bench_repro.project_copy(project, tmp_path / "copy", "anomaly_demo")
    try:
        yield project, copy
    finally:
        shutil.rmtree(copy, ignore_errors=True)


@pytest.mark.parametrize("name", ["airflow", "dvc"])
def test_the_bench_executors_are_temporal_and_inprocess_and_dvc_is_retired(tmp_path: Path, name: str) -> None:
    assert bench_repro.EXECUTORS == ("temporal", "inprocess")
    with pytest.raises(BenchRefused, match="executor must be one of"):
        bench_repro.run_pipeline(tmp_path, "anomaly_demo", executor=name)


def test_a_bench_copy_carries_the_definition_not_dvc_files(anomaly_copy: tuple[Path, Path]) -> None:
    _project, copy = anomaly_copy
    names = sorted(p.name for p in (copy / "pipelines" / "anomaly_demo").iterdir())
    assert names == ["params.yaml", "pipeline.yaml"]


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_the_bench_runs_the_workflow_in_a_fresh_copy(anomaly_copy: tuple[Path, Path]) -> None:
    _need_temporal()
    _project, copy = anomaly_copy
    run = bench_repro.run_pipeline(copy, "anomaly_demo", executor="temporal")
    assert run["executor"] == "temporal"
    assert run["all_ran"], run["stages"]  # a fresh copy: every stage ran, none was a cache hit
    assert [s["stage"] for s in run["stages"]] == STAGES
    wf = run["workflow"]
    assert wf["state"] == "succeeded" and wf["workflow_id"].startswith("pipeline-anomaly_demo-")
    assert run["records"], "the training records of the models"
    assert _processes_in(copy) == []
