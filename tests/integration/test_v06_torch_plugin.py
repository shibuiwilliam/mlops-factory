"""V06 (M16): a torch tabular model as a plugin of Quick modeling, in separate processes (design 18 §7.1,
design 19 §4, ADR-0079).

V06-S1  On synthetic data the plugin's family (`torch_mlp`, plugin `torch-tabular`) is trained, evaluated
        and recorded; the booster and torch processes do not conflict; nothing is connected to acceptance or
        deployment.

- The manifest field `environment` (V06): `stdlib` (the default) keeps the digest a manifest had before the
  field; `project` is another distribution digest, so switching to it needs a new allow-list entry. A
  `project` plugin has numpy of the factory's locked environment on its default path but not the factory
  itself (the editable `.pth` does not run under `-S`); this is a default, not a boundary (a plugin that
  runs `site` itself reaches the factory: same user, no sandbox; the person's approval is the control). Its
  environment is still the minimal one; a `stdlib` plugin has no numpy on its path. A host that cannot
  provide the environment refuses it before anything runs.
- The family joins a run only when the project's allow-list names the plugin: without an entry nothing is
  recorded about it (the records of M11 and V05 stay as they were); with an entry that does not verify, the
  search warns `family_unavailable` with a closed reason.
- Fit, predict, save and load go through the plugin host for binary, multiclass and regression; a fit is
  deterministic (the same model bytes); a batched prediction gives the scores of single predictions; a saved
  model is loaded only by its digest and its structure is checked (the architecture's bounds before
  anything is built, every weight's shape and dtype); the plugin's sources use no pickle (`torch.save` /
  `torch.load`) and read arrays without pickle.
- The final step starts a bounded number of plugin processes, independent of the number of columns (the
  permutation importance is one batched prediction); the kill switch stops it between model calls and the
  run resumes; a run whose time is over when the importance starts records `time_cut` and no importance.
- A whole quick run in a fresh process (the pattern of A03: boosters are never fitted in the pytest
  process) searches hgb, logistic, lightgbm, xgboost AND torch_mlp; torch is never imported in that process;
  the torch model is the final model (its valid values are favoured by the test, its test value is computed
  for real), saved as `.npz`, recorded in MLflow and in the report; no model is registered; the plugin
  serves the dev stage only.
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory.plugins import (
    ALLOW_LIST_PATH,
    AllowEntry,
    AllowList,
    PluginHost,
    PluginRefused,
    digest_plugin_root,
    load_allow_list,
    parse_manifest,
)
from mlops_factory.plugins.host import HOST_SET_ENV, PLATFORM_ENV
from mlops_factory.quick import families, models
from mlops_factory.quick.boosters import BoosterStatus
from mlops_factory.quick.errors import QuickError, Reason, WarningCode
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.results import FinalResult
from mlops_factory.quick.torch_family import (
    TORCH_FAMILY_NAME,
    TORCH_PLUGIN_ID,
    TORCH_PLUGIN_ROOT,
    enrolled_plugin_families,
    plugin_availability,
)

ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "plugins" / "toy"
TORCH = TORCH_FAMILY_NAME
LITE = limits_for("lite")


def allow(plugin_id: str, digest: str) -> AllowList:
    entry = AllowEntry(
        id=plugin_id, distribution_digest=digest, approved_by="test", approved_on="2026-12-05", reason="V06"
    )
    return AllowList(plugins=(entry,))


def write_allow_list(project: Path, digest: str, plugin_id: str = TORCH_PLUGIN_ID) -> None:
    path = project / ALLOW_LIST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "schema_version: factory.plugin-allow-list/v1\nplugins:\n"
        f'  - id: {plugin_id}\n    distribution_digest: "{digest}"\n    approved_by: test\n'
        '    approved_on: "2026-12-05"\n    reason: V06 test\n',
        encoding="utf-8",
    )


def torch_digest() -> str:
    return parse_manifest(TORCH_PLUGIN_ROOT).distribution_digest


# ============================================================================ the manifest and the host

PROBE_CODE = textwrap.dedent(
    """
    import argparse, json, os, sys
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    found = {}
    for name in ("numpy", "mlops_factory"):
        try:
            __import__(name)
            found[name] = True
        except ImportError:
            found[name] = False
    default_path = list(sys.path)
    # the limit, not a defence: a plugin may run `site` itself and then reach the factory's package
    import site
    site.main()
    try:
        import mlops_factory
        after_site = True
    except ImportError:
        after_site = False
    (Path(args.output_dir) / "probe.json").write_text(json.dumps({
        "found": found,
        "default_path": default_path,
        "after_site": after_site,
        "no_site": sys.flags.no_site,
        "isolated": sys.flags.isolated,
        "env_keys": sorted(os.environ),
        "argv0": Path(sys.argv[0]).name,
        "pid": os.getpid(),
    }))
    """
)


def build_probe(root: Path, environment: str | None) -> str:
    root.mkdir(parents=True)
    (root / "probe.py").write_text(PROBE_CODE, encoding="utf-8")
    manifest: dict[str, Any] = {
        "schema_version": "factory.plugin-manifest/v1",
        "id": "env-probe",
        "version": "1.0.0",
        "api_version": 1,
        "kind": "backend",
        "problems": ["regression"],
        "formats": ["json"],
        "device": "cpu",
        "network": False,
        "deterministic": True,
        "isolation": {"process": "separate", "max_seconds": 120, "max_output_bytes": 65536, "env": []},
        "entry": "probe.py",
    }
    if environment is not None:
        manifest["environment"] = environment
    (root / "factory-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = digest_plugin_root(root)
    manifest["distribution_digest"] = digest
    (root / "factory-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return digest


def test_s1_the_torch_manifest_asks_for_the_project_environment_and_is_on_the_real_list() -> None:
    manifest = parse_manifest(TORCH_PLUGIN_ROOT)
    assert manifest.id == TORCH_PLUGIN_ID and manifest.environment == "project"
    assert manifest.network is False and manifest.device == "cpu" and manifest.deterministic is True
    assert set(manifest.formats) == {"json", "npz"} and manifest.isolation.env == ()
    assert digest_plugin_root(TORCH_PLUGIN_ROOT) == manifest.distribution_digest
    # the real list is human-held: the requester approved this plugin on 2026-12-05, for this exact digest
    entry = load_allow_list(ROOT / ALLOW_LIST_PATH).entry(TORCH_PLUGIN_ID)
    assert entry is not None and entry.distribution_digest == manifest.distribution_digest
    assert entry.approved_on == "2026-12-05"
    # the toy (no `environment` field) keeps its digest of P09
    assert parse_manifest(TOY).environment == "stdlib"
    assert digest_plugin_root(TOY) == parse_manifest(TOY).distribution_digest


def test_s1_the_environment_is_part_of_the_digest_so_switching_needs_a_new_approval(tmp_path: Path) -> None:
    implicit = build_probe(tmp_path / "implicit", None)
    explicit = build_probe(tmp_path / "explicit", "stdlib")
    project = build_probe(tmp_path / "project", "project")
    assert implicit == explicit != project
    # the entry a person approved for the stdlib plugin does not admit the same files as `project`
    with pytest.raises(PluginRefused) as err:
        PluginHost(allow("env-probe", implicit)).admit(tmp_path / "project")
    assert err.value.code == "digest_mismatch"
    # an unknown environment is refused by the manifest schema
    bad = tmp_path / "bad"
    build_probe(bad, "project")
    data = json.loads((bad / "factory-plugin.json").read_text())
    data["environment"] = "system"
    (bad / "factory-plugin.json").write_text(json.dumps(data))
    with pytest.raises(PluginRefused) as err:
        parse_manifest(bad)
    assert err.value.code == "manifest_invalid"


def _run_probe(tmp_path: Path, environment: str | None) -> dict[str, Any]:
    root = tmp_path / f"plugin-{environment}"
    digest = build_probe(root, environment)
    host = PluginHost(allow("env-probe", digest))
    run = host.run(host.admit(root), {}, work_dir=tmp_path / f"work-{environment}", stage="dev")
    (out,) = run.outputs
    probe: dict[str, Any] = json.loads(out.content)
    assert probe["pid"] == run.pid != os.getpid()
    return probe


def test_s1_a_project_plugin_has_numpy_but_not_the_factory_on_its_default_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default path only: the factory's package is not on it (the editable `.pth` does not run under
    `-S`). This is not enforced: a plugin that runs `site` itself reaches it (same user, no sandbox); the
    person's approval of the reviewed code on the allow-list is the control (design 19 §4, ADR-0083)."""
    monkeypatch.setenv("FACTORY_ACTOR_TOKEN", "v06-secret")
    project = _run_probe(tmp_path, "project")
    stdlib = _run_probe(tmp_path, None)
    site_dir = str(PluginHost(AllowList()).project_site_packages())
    assert project["found"] == {"numpy": True, "mlops_factory": False}
    assert stdlib["found"] == {"numpy": False, "mlops_factory": False}
    assert project["default_path"][-1] == site_dir and site_dir not in stdlib["default_path"]
    src = str(ROOT / "src")
    assert not [p for p in project["default_path"] + stdlib["default_path"] if p.startswith(src)]
    # the documented limit: not a boundary
    assert project["after_site"] is True and stdlib["after_site"] is True
    for probe in (project, stdlib):
        assert probe["no_site"] == 1 and probe["isolated"] == 1  # -I -S in both forms
        assert set(probe["env_keys"]) - PLATFORM_ENV == set(HOST_SET_ENV)  # the same minimal environment
        assert probe["argv0"] == "probe.py"  # the staged entry runs as the script, with its own argv


def test_s1_a_host_that_cannot_provide_the_project_environment_refuses_it_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "plugin"
    digest = build_probe(root, "project")
    # the base interpreter the venv was made from: really another interpreter (`which python3` is the venv's
    # own python3 under `make verify`, the host's interpreter itself)
    other = str(Path(sys.base_prefix) / "bin" / "python3")
    assert Path(other).exists() and other != sys.executable
    with pytest.raises(PluginRefused) as err:  # the environment is the host interpreter's only
        PluginHost(allow("env-probe", digest), python=other).admit(root)
    assert err.value.code == "env_not_allowed"
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)  # as if the host ran outside a virtual environment
    with pytest.raises(PluginRefused) as err:
        PluginHost(allow("env-probe", digest)).admit(root)
    assert err.value.code == "env_not_allowed"
    assert not (tmp_path / "work").exists()


# ===================================================================================== the enrolment


def _tune_inputs(tmp_path: Path, name: str, project: Path | None, trials: int = 3) -> Any:
    from mlops_factory.quick import tune

    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] + 0.5 * rng.normal(size=200) > 0).astype(np.int64)
    data = tune.FitData(x[:140], y[:140], x[140:], y[140:])
    return tune.TuneInputs(
        task="binary",
        n_classes=2,
        metric="average_precision",
        seed=13,
        trials=trials,
        limits=LITE,
        boosters=BoosterStatus(False, (), "disabled"),
        tree=data,
        linear=data,
        study_path=tmp_path / f"{name}.db",
        run_dir=tmp_path / "runs" / name,
        project_root=project,
    )


def test_s1_the_family_joins_a_run_only_when_the_allow_list_names_the_plugin(tmp_path: Path) -> None:
    from mlops_factory.quick import tune

    before = models.REGISTRY.names()
    # no list, an empty list, another plugin's entry: not asked for -> not a candidate, no warning
    plain = tmp_path / "plain"
    plain.mkdir()
    other = tmp_path / "other"
    write_allow_list(other, "sha256:" + "1" * 64, plugin_id="toy-mean")
    for number, project in enumerate((None, plain, other)):
        with enrolled_plugin_families(project) as names:
            assert names == () and models.REGISTRY.names() == before
            result = tune.run_tune(_tune_inputs(tmp_path, f"none-{number}", project))
        assert WarningCode.family_unavailable not in {w.code for w in result.warnings}
        assert TORCH not in {f.family for f in result.families}
    # named, but its digest is not the plugin's: a candidate the process cannot use -> warned, not searched
    stale = tmp_path / "stale"
    write_allow_list(stale, "sha256:" + "2" * 64)
    assert plugin_availability(stale) == families.Availability(False, "plugin_refused")
    with enrolled_plugin_families(stale) as names:
        assert names == (TORCH,)
        result = tune.run_tune(_tune_inputs(tmp_path, "stale", stale))
    assert (WarningCode.family_unavailable, f"{TORCH} plugin_refused") in [
        (w.code, w.detail) for w in result.warnings
    ]
    assert TORCH not in {f.family for f in result.families}
    # a broken list is noticed (named: unknown), never read as "nothing asked for"
    broken = tmp_path / "broken"
    (broken / ALLOW_LIST_PATH).parent.mkdir(parents=True)
    (broken / ALLOW_LIST_PATH).write_text("plugins: [unclosed\n", encoding="utf-8")
    with enrolled_plugin_families(broken) as names:
        assert names == (TORCH,)
        assert models.unavailable_families("binary", False) == {
            "lightgbm": families.Availability(False, "gate_closed"),
            "xgboost": families.Availability(False, "gate_closed"),
            TORCH: families.Availability(False, "plugin_refused"),
        }
    # a verified entry: available; removed again after the block
    good = tmp_path / "good"
    write_allow_list(good, torch_digest())
    with enrolled_plugin_families(good) as names:
        assert names == (TORCH,)
        desc = models.descriptor(TORCH)
        assert desc.execution == "plugin" and desc.requires == f"plugin:{TORCH_PLUGIN_ID}"
        assert families.descriptor_problems(desc) == [] and desc.features == "linear"
        assert TORCH in models.available_families("binary", False)
        assert models.candidate_families("multiclass")[-1] == TORCH  # after every family of M11 in a tie
    assert models.REGISTRY.names() == before and TORCH not in models.REGISTRY


# ============================================================================ fit, predict, save, load


def _data(task: str) -> tuple[np.ndarray, np.ndarray, int | None]:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(160, 3))
    score = x[:, 0] - 0.5 * x[:, 1] + 0.3 * rng.normal(size=160)
    if task == "binary":
        return x, (score > 0).astype(np.int64), 2
    if task == "multiclass":
        return x, np.digitize(score, [-0.5, 0.5]).astype(np.int64), 3
    return x, 3.0 * score + 10.0, None


PARAMS = {"hidden": 16, "layers": 2, "learning_rate": 0.01, "weight_decay": 1e-4, "epochs": 15}


def test_s1_the_family_fits_predicts_saves_and_loads_through_the_plugin_host(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    write_allow_list(project, torch_digest())
    torch_before = "torch" in sys.modules
    with enrolled_plugin_families(project):
        for task in ("binary", "multiclass", "regression"):
            x, y, k = _data(task)
            context = families.run_context(
                seed=4,
                family=TORCH,
                label="direct",
                purpose="trial",
                run_dir=tmp_path / task,
                project_root=project,
            )
            model = models.make_model(TORCH, task, PARAMS, 4, 8, n_classes=k, profile="lite", context=context)  # type: ignore[arg-type]
            assert model.n_jobs <= LITE.cpu_threads
            scores = model.fit(x, y).predict_scores(x)
            assert scores.dtype == np.float64 and np.isfinite(scores).all()
            if task == "binary":
                assert scores.shape == (160,) and 0 <= scores.min() <= scores.max() <= 1
                assert float(np.mean((scores > 0.5) == y)) > 0.7  # it learned something on easy data
            elif task == "multiclass":
                assert scores.shape == (160, 3) and np.allclose(scores.sum(axis=1), 1.0)
            else:
                assert scores.shape == (160,) and float(np.corrcoef(scores, y)[0, 1]) > 0.7
            path, digest = models.save_model(model, tmp_path / "models" / task, "model")
            assert path.suffix == ".npz" and not path.with_suffix(".pt").exists()
            back = models.load_model(
                path,
                family=TORCH,
                task=task,
                n_classes=k,
                expected_digest=digest,
                context=context,  # type: ignore[arg-type]
            )
            assert np.array_equal(back.predict_scores(x), scores)
            # the copies of the inputs (the feature matrix) do not stay in the run's work directory
            assert list((tmp_path / task / "work" / TORCH / "direct").iterdir()) == []
            if task == "binary":
                # deterministic: the same fit gives the same model bytes
                again = models.make_model(TORCH, task, PARAMS, 4, 8, n_classes=k, context=context).fit(x, y)  # type: ignore[arg-type]
                assert again.handle.digest == model.handle.digest
                with pytest.raises(QuickError) as err:  # a model is loaded only by its digest
                    models.load_model(path, family=TORCH, task=task, context=context)  # type: ignore[arg-type]
                assert err.value.detail.get("why") == "model_digest_required"
                with pytest.raises(QuickError) as err:
                    models.load_model(path, family=TORCH, task=task, expected_digest="sha256:" + "0" * 64)  # type: ignore[arg-type]
                assert err.value.reason is Reason.run_corrupt
                # a file of another task is refused by its structure
                with pytest.raises(QuickError) as err:
                    models.load_model(path, family=TORCH, task="regression", expected_digest=digest)
                assert err.value.reason is Reason.run_corrupt
    if not torch_before:
        assert "torch" not in sys.modules  # every fit and prediction ran in a plugin process
    # outside a run (no project, no work directory) the family cannot be used
    with enrolled_plugin_families(project):
        bare = models.make_model(TORCH, "binary", PARAMS, 1, 1)
        with pytest.raises(PluginRefused):
            bare.fit(*_data("binary")[:2])


def test_s1_the_plugin_uses_no_pickle_and_reads_arrays_without_it() -> None:
    sources = sorted(TORCH_PLUGIN_ROOT.rglob("*.py"))
    assert [p.name for p in sources] == ["torch_mlp.py"]
    tree = ast.parse(sources[0].read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= set(sys.stdlib_module_names) | {"__future__", "numpy", "torch"}
    assert not imported & {"pickle", "joblib", "dill", "cloudpickle", "marshal", "shelve", "mlops_factory"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            name = owner.id if isinstance(owner, ast.Name) else ""
            assert not (name == "torch" and node.func.attr in ("save", "load")), (
                "torch.save / torch.load pickle"
            )
            if node.func.attr == "load" and name == "np":
                flag = {k.arg: k.value for k in node.keywords}.get("allow_pickle")
                assert isinstance(flag, ast.Constant) and flag.value is False
            assert all(k.arg != "trust_remote_code" for k in node.keywords)


# ============================================================================ a whole run, boosters too

RUN_SCRIPT = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.control.db import connect, migrate
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.plugins import PluginHost, PluginRefused, load_allow_list
    from mlops_factory.quick import pipeline, tune
    from mlops_factory.quick.request import QuickRequest
    from mlops_factory.quick.torch_family import TORCH_PLUGIN_ROOT

    root, digest = Path(sys.argv[1]), sys.argv[2]
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\\nroot = true\\n")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    (root / "contracts" / "plugins").mkdir(parents=True)
    (root / "contracts" / "plugins" / "allow-list.yaml").write_text(
        "schema_version: factory.plugin-allow-list/v1\\nplugins:\\n  - id: torch-tabular\\n"
        f'    distribution_digest: "{digest}"\\n    approved_by: test\\n    approved_on: "2026-12-05"\\n'
        "    reason: V06 test\\n")
    rng = np.random.default_rng(5)
    n = 160
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "y": (x1 + 0.6 * rng.normal(size=n) > 0).astype(int)})
    frame.to_csv(root / "table.csv", index=False)

    real = tune._evaluate
    seen = []

    def favour_torch(inputs, family, params):
        value = real(inputs, family, params)  # every trial is fitted and scored for real
        seen.append([family, value is not None])
        if value is None:
            return None
        return 0.99 if family == "torch_mlp" else min(value, 0.5)

    tune._evaluate = favour_torch
    request = QuickRequest(data=str(root / "table.csv"), target="y", trials=5, minutes=6)
    run = pipeline.run_quick(paths, request)
    out = run.outcome
    tuned, final = out.results.get("tune"), out.results.get("final")
    run_dir = paths.factory / "quick" / run.run_id
    summary = json.loads((paths.reports / "quick" / run.run_id / "summary.json").read_text())
    from mlops_factory.quick import record
    from mlops_factory.quick.ids import mlflow_experiment
    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    client = record.open_tracking(paths).client
    experiment = client.get_experiment_by_name(mlflow_experiment(run.run_id))
    found = client.search_runs([experiment.experiment_id], max_results=200)
    keys = sorted(r.data.tags[TAG_TRIAL] for r in found)
    host = PluginHost(load_allow_list(root / "contracts" / "plugins" / "allow-list.yaml"))
    try:
        host.run(host.admit(TORCH_PLUGIN_ROOT), {}, work_dir=root / "acceptance-try", stage="acceptance")
        stage_refused = None
    except PluginRefused as err:
        stage_refused = err.code
    print(json.dumps({
        "state": out.state,
        "reason": out.reason,
        "exception": None if out.exception is None else type(out.exception).__name__,
        "families": [[f.family, f.allocated_trials, f.completed, f.failed] for f in tuned.families],
        "best": [tuned.best_family, final.best_family],
        "test_value": final.test_value,
        "warnings": [[w.code, w.detail] for w in tuned.warnings],
        "seen": seen,
        "models": sorted(p.name for p in (run_dir / "models").iterdir()),
        "facts_best": summary["facts"]["best_family"],
        "trial_keys": [k for k in keys if "-torch_mlp-trial-" in k],
        "registered": len(client.search_registered_models()),
        "torch_loaded": "torch" in sys.modules,
        "booster_libs": sorted(m for m in ("xgboost", "lightgbm") if m in sys.modules),
        "stage_refused": stage_refused,
        "work_left": sorted(
            str(p.relative_to(run_dir)) for p in (run_dir / "work").rglob("*") if p.is_file()
        ),
    }))
    """
)


def test_s1_a_quick_run_searches_the_boosters_and_the_torch_family_and_records_it(tmp_path: Path) -> None:
    script = tmp_path / "run.py"
    script.write_text(RUN_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("FACTORY_QUICK_DISABLE_BOOSTERS",)}
    env["FACTORY_NO_NETWORK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(tmp_path / "proj"), torch_digest()],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, proc.stderr[-2000:]
    out = json.loads(lines[-1])
    assert out["state"] == "succeeded", (out["reason"], out["exception"])
    families_seen = {f[0]: f for f in out["families"]}
    # the boosters ran in this process (in-process, through `tabular`), torch only in plugin processes; with
    # the tabular group installed the boosters must have been searched (never a silent fall-back)
    assert out["torch_loaded"] is False
    try:
        installed = bool(importlib.metadata.version("xgboost")) and bool(
            importlib.metadata.version("lightgbm")
        )
    except importlib.metadata.PackageNotFoundError:
        installed = False
    assert installed, "V06-S1 needs the tabular group (boosters and torch in one run), not a skip"
    assert out["booster_libs"] == ["lightgbm", "xgboost"], out["warnings"]
    assert set(families_seen) == {"hgb", "logistic", "lightgbm", "xgboost", TORCH}
    for name in ("lightgbm", "xgboost", TORCH):
        assert families_seen[name][2] >= 1 and families_seen[name][3] == 0, families_seen[name]
    assert [TORCH, True] in out["seen"]  # the torch trial was fitted and scored for real
    assert out["best"] == [TORCH, TORCH] and isinstance(out["test_value"], float)
    assert "final_model.npz" in out["models"]
    assert not [m for m in out["models"] if m.endswith((".pkl", ".joblib", ".pt"))]
    assert out["facts_best"] == TORCH
    assert len(out["trial_keys"]) == families_seen[TORCH][2]  # recorded in MLflow by family word
    assert WarningCode.family_unavailable.value not in {w[0] for w in out["warnings"]}
    # dev only: nothing registered, the plugin refuses another stage, no copy of the data stays behind
    assert out["registered"] == 0
    assert out["stage_refused"] == "stage_not_allowed"
    assert not [p for p in out["work_left"] if p.endswith((".npz", ".parquet"))], out["work_left"]


# ============================================================================ the model file's structure


def _model_arrays(layers: int = 1, hidden: int = 16, n_in: int = 3) -> dict[str, np.ndarray]:
    from mlops_factory.quick import torch_family

    arrays: dict[str, np.ndarray] = {
        "arch": np.asarray([1, n_in, 1, hidden, layers, 0, 2], dtype=np.int64),
        "target": np.asarray([0.0, 1.0], dtype=np.float64),
    }
    for name, shape in torch_family._layer_shapes(n_in, 1, hidden, min(layers, 3)).items():
        arrays[name] = np.zeros(shape, dtype=np.float32)
    return arrays


def test_s1_a_model_file_is_checked_by_its_architecture_before_anything_is_built() -> None:
    import time

    from mlops_factory.quick import torch_family

    good = _model_arrays()
    assert torch_family.check_model_bytes(torch_family._npz(good), "binary", 2) == 2
    two_layers = _model_arrays(layers=2)
    assert torch_family.check_model_bytes(torch_family._npz(two_layers), "binary", None) == 2
    bad: list[dict[str, np.ndarray]] = [
        {**good, "w0": np.zeros((2, 2, 2), dtype=np.float32)},  # a weight of another shape
        {**good, "w1": np.zeros((16, 1), dtype=np.float32)},  # the chain transposed
        {**good, "b0": np.zeros(16, dtype=np.float64)},  # a bias of another dtype
        {**good, "w0": np.full((16, 3), np.inf, dtype=np.float32)},  # not finite
        {**good, "target": np.asarray([0.0, 1.0, 2.0])},  # target shape
        {**good, "target": np.asarray([0, 1], dtype=np.int64)},  # target dtype
        {**good, "extra": np.zeros(1, dtype=np.float32)},  # a member the architecture does not have
        {k: v for k, v in good.items() if k != "b1"},  # one missing
        {**good, "arch": np.asarray([1, 3, 1, 16, 1, 0, 2], dtype=np.int32)},
        {**good, "arch": np.asarray([2, 3, 1, 16, 1, 0, 2], dtype=np.int64)},  # another format version
        {**good, "arch": np.asarray([1, 3, 1, 1, 1, 0, 2], dtype=np.int64)},  # width below the bound
    ]
    for arrays in bad:
        with pytest.raises(QuickError) as err:
            torch_family.check_model_bytes(torch_family._npz(arrays), "binary", 2)
        assert err.value.reason is Reason.run_corrupt
    # a huge layer count is refused by the bound before any set or shape is built from it
    for layers in (4, 10**6, 5 * 10**12):
        arrays = {**good, "arch": np.asarray([1, 3, 1, 16, layers, 0, 2], dtype=np.int64)}
        started = time.monotonic()
        with pytest.raises(QuickError):
            torch_family.check_model_bytes(torch_family._npz(arrays), "binary", 2)
        assert time.monotonic() - started < 1.0
    with pytest.raises(QuickError) as err:  # another task, another class count
        torch_family.check_model_bytes(torch_family._npz(good), "regression", None)
    assert err.value.detail.get("why") == "model_task_mismatch"
    with pytest.raises(QuickError):
        torch_family.check_model_bytes(torch_family._npz(good), "binary", 3)
    # the bounds are the plugin's own
    source = (TORCH_PLUGIN_ROOT / "torch_mlp.py").read_text(encoding="utf-8")
    assert '"hidden": (2, 256)' in source and '"layers": (1, 3)' in source
    assert torch_family.MODEL_BOUNDS == {"hidden": (2, 256), "layers": (1, 3)}


def test_s1_a_batched_prediction_gives_the_scores_of_single_predictions(tmp_path: Path) -> None:
    from mlops_factory.quick import torch_family

    project = tmp_path / "proj"
    write_allow_list(project, torch_digest())
    x, y, k = _data("multiclass")
    with enrolled_plugin_families(project):
        context = families.run_context(
            seed=4, family=TORCH, label="batch", purpose="trial", run_dir=tmp_path, project_root=project
        )
        model = models.make_model(TORCH, "multiclass", PARAMS, 4, 2, n_classes=k, context=context).fit(x, y)
        backend = model.descriptor.backend
        assert isinstance(backend, torch_family.TorchMlpBackend)
        rng = np.random.default_rng(1)
        matrices = [x, x[rng.permutation(len(x))], x * 0.5]
        many = backend.predict_many(model, matrices, context)
        assert len(many) == 3
        assert np.array_equal(many[0], model.predict_scores(x))
        assert np.array_equal(many[2], backend.predict(model, x * 0.5, context))
        # float32 inputs: the plugin computes in float32, so a float64 matrix gives the same scores
        assert np.array_equal(backend.predict(model, x.astype(np.float32), context), many[0])
    assert backend.batch_size(100, 10, 3) >= 1000 and backend.batch_size(10**7, 10**3, 1) == 1


# ============================================================================ the final step's budget


def _quick_project(root: Path, columns: int) -> Any:
    import pandas as pd

    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.control.db import connect, migrate
    from mlops_factory.paths import FactoryPaths

    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    write_allow_list(root, torch_digest())
    rng = np.random.default_rng(5)
    n = 160
    data = {f"x{i}": rng.normal(size=n) for i in range(columns)}
    data["y"] = (data["x0"] + 0.6 * rng.normal(size=n) > 0).astype(int)
    pd.DataFrame(data).to_csv(root / "table.csv", index=False)
    return paths


@pytest.fixture
def counted_runs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Boosters off (they are never fitted in the pytest process), torch favoured by the search (its valid
    values are computed for real), and every plugin process start counted by step."""
    from mlops_factory.quick import tune

    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    monkeypatch.setenv("FACTORY_NO_NETWORK", "1")
    real_evaluate = tune._evaluate

    def favour(inputs: Any, family: str, params: Any) -> float | None:
        value = real_evaluate(inputs, family, params)
        if value is None:
            return None
        return 0.99 if family == TORCH else min(value, 0.5)

    monkeypatch.setattr(tune, "_evaluate", favour)
    state: dict[str, Any] = {"step": None, "starts": {}, "after_start": None}
    real_run = PluginHost.run

    def counting(self: PluginHost, *args: Any, **kwargs: Any) -> Any:
        step = state["step"]
        state["starts"][step] = state["starts"].get(step, 0) + 1
        out = real_run(self, *args, **kwargs)
        if state["after_start"] is not None:
            state["after_start"](step, state["starts"][step])
        return out

    monkeypatch.setattr(PluginHost, "run", counting)
    return state


def _before_step(state: dict[str, Any]) -> Any:
    def before(name: str) -> None:
        state["step"] = name

    return before


def test_s1_the_final_step_starts_a_bounded_number_of_plugin_processes(
    tmp_path: Path, counted_runs: dict[str, Any]
) -> None:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import QuickRequest

    starts: dict[int, int] = {}
    for columns in (3, 12):
        counted_runs["starts"] = {}
        paths = _quick_project(tmp_path / f"c{columns}", columns)
        request = QuickRequest(data=str(paths.root / "table.csv"), target="y", trials=3, minutes=5)
        run = pipeline.run_quick(paths, request, before_step=_before_step(counted_runs))
        out = run.outcome
        assert out.state == "succeeded", (out.reason, out.exception)
        final = out.results["final"]
        assert isinstance(final, FinalResult)
        assert final.best_family == TORCH and final.time_cut is False
        assert len(final.importances) == columns
        assert all(e.importance is not None for e in final.importances)
        starts[columns] = counted_runs["starts"]["final"]
    # search-stage fit, ONE batched importance prediction, refit, test prediction: not one per column
    assert starts == {3: 4, 12: 4}, starts


def test_s1_a_kill_during_the_final_step_stops_it_and_a_late_importance_is_a_time_cut(
    tmp_path: Path, counted_runs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.quick import final, pipeline
    from mlops_factory.quick.request import QuickRequest

    paths = _quick_project(tmp_path / "proj", 4)

    def kill_after_the_first_final_start(step: str, count: int) -> None:
        if step == "final" and count == 1:
            with Ledger(paths.control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="v06 kill in final")

    counted_runs["after_start"] = kill_after_the_first_final_start
    request = QuickRequest(data=str(paths.root / "table.csv"), target="y", trials=3, minutes=5)
    stopped = pipeline.run_quick(paths, request, before_step=_before_step(counted_runs))
    assert stopped.outcome.state == "stopped" and stopped.outcome.reason == "kill_switch_set"
    assert counted_runs["starts"]["final"] == 1  # checked before the next model call: nothing more ran
    # the operator clears the switch; the resume finds the run's time over when the importance starts
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="v06 resume")
    counted_runs["after_start"] = None
    counted_runs["starts"] = {}
    real_final = final.run_final

    def time_over(ctx: Any, inputs: Any) -> Any:
        return real_final(ctx, replace(inputs, deadline=0.0))

    monkeypatch.setattr(final, "run_final", time_over)
    resumed = pipeline.resume_quick(paths, stopped.run_id, before_step=_before_step(counted_runs))
    out = resumed.outcome
    assert out.state == "succeeded", (out.reason, out.exception)
    result = out.results["final"]
    assert isinstance(result, FinalResult)
    assert result.best_family == TORCH and result.time_cut is True
    assert [e.importance for e in result.importances] == [None] * 4
    assert counted_runs["starts"]["final"] == 3  # no importance process was started


def test_s1_the_console_glossary_names_the_family() -> None:
    for path in (
        ROOT / "console/src/glossary/entries/fields.json",
        ROOT / "console/src/glossary/entries/en/fields.json",
    ):
        entry = json.loads(path.read_text(encoding="utf-8"))["field.quick_family"]
        assert TORCH in entry["meaning"], path
