"""V05 (M16): the model families of Quick modeling are descriptors (ADR-0079 decision 7, design 19).

V05-S1  the families of M11 give the same results and the same files as before the descriptors. The
        reference is computed at test time by the code of the base commit (`git archive e0f1be7 src`,
        extracted into a temporary directory and put first on `sys.path` of a `python -I` child), the
        comparison by the code of the working tree in another child, on the same synthetic data: the search
        results, the scores, the native booster files, the availability and the orders, without and with the
        boosters (both children in the same booster mode; when the tabular group is installed the boosters
        must load, never a silent fall-back). A skops file names its members by object ids, so its bytes
        differ from run to run even at one commit: it is compared by its scores and by loading it back.
        Adding a family is adding a descriptor: a fictional family (`toy_mean`, numpy only, saved as JSON)
        registered for the duration of a test is searched, tie-broken, refitted, saved, loaded, recorded and
        reported by the unchanged pipeline, and leaves nothing behind when it is removed. Descriptors are
        validated (a plain or reserved word, a pickle suffix, a format the backend does not verify, a plugin
        family without a `PluginFamilyBackend` or without its `plugin:<id>` gate, a `plugin:` gate on another
        family, a second family at a used place in the order). Every backend call receives the run's
        `FamilyContext` (dev stage, seed, project root and its plugin allow-list, a work directory below the
        run, the trial's deadline). A load whose digest is known is checked before the backend reads the
        file; a model of another process is never loaded without one. A gated family the process cannot use
        is warned about (`family_unavailable`, with a closed reason code), and a resume whose chosen family
        is no longer usable is refused by name (`no_model`) before the test split is claimed.
V05-S2  a run whose best family is that fictional family is read by the console (the Quick read model and
        API, and the Tracking read model: the MLflow run names, the trial-key tag and the `family` /
        `best_family` parameters, which are shown, not withheld) and rendered by the screens (Vitest on the
        recorded answers, `console/src/quickFamilyLive.test.tsx` with `V05_LIVE_FIXTURES`; a skip is a
        failure here).
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mlops_factory.canonical import digest_bytes
from mlops_factory.quick import boosters, families, models, results, tune
from mlops_factory.quick.boosters import BoosterStatus
from mlops_factory.quick.errors import QuickError, Reason, WarningCode
from mlops_factory.quick.families import (
    Availability,
    FamilyContext,
    FamilyDescriptor,
    ParamSpec,
    PluginFamilyBackend,
)
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.manifest import atomic_write_bytes

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
BASE_COMMIT = "e0f1be7"  # quick before V05
LITE = limits_for("lite")
PORT = 8313
BASE = f"http://127.0.0.1:{PORT}"
TOY = "toy_mean"
GATED = "toy_gated"


def _arrays(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    n_train, n_valid = 160, 60
    x = rng.normal(size=(n_train + n_valid, 4))
    score = x[:, 0] + 0.4 * x[:, 1] + 0.5 * rng.normal(size=len(x))
    if task == "binary":
        y: np.ndarray = (score > 0).astype(np.int64)
    elif task == "multiclass":
        y = np.digitize(score, [-0.5, 0.5]).astype(np.int64)
    else:
        y = score
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.001
        return self.t


# ================================================================================== the golden document

# Run by `python -I` with: <src dir or ""> <work dir> <out file>. It uses only names quick had before V05, so
# the same text runs against the base commit's sources and against the working tree.
GOLDEN_SCRIPT = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    if sys.argv[1]:
        sys.path.insert(0, sys.argv[1])
    import mlops_factory.tabular  # first: before anything that could pull in torch
    import numpy as np
    from mlops_factory.canonical import digest_bytes, digest_json
    from mlops_factory.quick import models, tune
    from mlops_factory.quick.boosters import BoosterStatus, available_boosters
    from mlops_factory.quick.limits import limits_for

    LITE = limits_for("lite")

    def arrays(task):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(220, 4))
        score = x[:, 0] + 0.4 * x[:, 1] + 0.5 * rng.normal(size=len(x))
        if task == "binary":
            y = (score > 0).astype(np.int64)
        elif task == "multiclass":
            y = np.digitize(score, [-0.5, 0.5]).astype(np.int64)
        else:
            y = score
        return x[:160], y[:160], x[160:], y[160:]

    class Clock:
        def __init__(self):
            self.t = 0.0
        def __call__(self):
            self.t += 0.001
            return self.t

    def scores_digest(a):
        return digest_bytes(np.ascontiguousarray(a, dtype=np.float64).tobytes())

    def document(status, work):
        out = {"boosters": status.available}
        for task in ("binary", "multiclass", "regression"):
            xt, yt, xv, yv = arrays(task)
            k = {"binary": 2, "multiclass": 3, "regression": None}[task]
            data = tune.FitData(xt, yt, xv, yv)
            lin = tune.FitData((xt - xt.mean(0)) / xt.std(0), yt, (xv - xt.mean(0)) / xt.std(0), yv)
            metric = {"binary": "average_precision", "multiclass": "log_loss", "regression": "mae"}[task]
            result = tune.run_tune(tune.TuneInputs(
                task=task, n_classes=k, metric=metric, seed=13, trials=9, limits=LITE, boosters=status,
                tree=data, linear=lin, study_path=work / f"{task}.db", clock=Clock()))
            dumped = result.model_dump(mode="json")
            dumped.pop("wall_seconds", None)
            out[f"tune/{task}"] = dumped
            for family in models.candidate_families(task):
                if family in models.BOOSTER_FAMILIES and not status.available:
                    continue
                specs = models.SEARCH_SPACES[family]
                low = {s.name: (int(s.low) if s.integer else float(s.low)) for s in specs}
                for label, p in (("default", {}), ("low", low)):
                    m = models.make_model(family, task, p, 21, 2, n_classes=k, profile="lite")
                    feats = lin if models.needs_scaling(family) else data
                    m.fit(feats.X_train, feats.y_train)
                    scores = m.predict_scores(feats.X_valid)
                    path, digest = models.save_model(m, work / f"m-{task}-{family}-{label}", "model")
                    back = models.load_model(
                        path, family=family, task=task, n_classes=k, expected_digest=digest)
                    out[f"model/{task}/{family}/{label}"] = {
                        "suffix": path.suffix,
                        # a skops file names its members by object ids: its bytes differ run to run
                        "file": "skops" if path.suffix == ".skops" else digest,
                        "scores": scores_digest(scores),
                        "reloaded_equal": bool(np.array_equal(scores, back.predict_scores(feats.X_valid))),
                    }
            for base in ("dummy", "linear"):
                m = models.make_baseline(base, task, 21, 1, n_classes=k)
                feats = lin if base == "linear" else data
                m.fit(feats.X_train, feats.y_train)
                path, digest = models.save_model(m, work / f"b-{task}-{base}", "model")
                out[f"baseline/{task}/{base}"] = {
                    "suffix": path.suffix,
                    "file": "skops" if path.suffix == ".skops" else digest,
                    "scores": scores_digest(m.predict_scores(feats.X_valid)),
                }
        tasks = ("binary", "multiclass", "regression")
        out["available"] = {t: list(models.available_families(t, status.available)) for t in tasks}
        out["priority"] = list(models.FAMILY_PRIORITY)
        out["tie"] = list(models.TIE_BREAK_ORDER)
        names = ("logistic", "ridge", "hgb", "lightgbm", "xgboost")
        out["ranks"] = {f: models.tie_break_rank(f) for f in names}
        out["search_spaces"] = {f: [list(map(str, (s.name, s.low, s.high, s.log, s.integer))) for s in v]
                                for f, v in models.SEARCH_SPACES.items()}
        return out

    work = Path(sys.argv[2])
    for mode in ("off", "on"):
        (work / mode).mkdir(parents=True, exist_ok=True)
    off = document(BoosterStatus(False, (), "disabled"), work / "off")
    status = available_boosters()
    on = document(status, work / "on")
    Path(sys.argv[3]).write_text(json.dumps({
        "source": str(Path(models.__file__).resolve()),
        "booster_reason": status.reason,
        "off": off,
        "on": on,
        "torch": "torch" in sys.modules,
    }, sort_keys=True))
    """
)


def _base_sources(into: Path) -> Path:
    """The `src` tree of the base commit, extracted from git (never the working tree)."""
    archive = into / "base.tar"
    with archive.open("wb") as out:
        run = subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=tar", BASE_COMMIT, "src"],
            stdout=out,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    assert run.returncode == 0, run.stderr.decode(errors="replace")[-800:]
    target = into / "base"
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    assert (target / "src" / "mlops_factory" / "quick" / "models.py").is_file()
    assert not (target / "src" / "mlops_factory" / "quick" / "families.py").exists()  # really before V05
    return target / "src"


def test_s1_the_current_families_give_the_results_and_files_of_the_base_commit(tmp_path: Path) -> None:
    script = tmp_path / "golden.py"
    script.write_text(GOLDEN_SCRIPT, encoding="utf-8")
    base_src = _base_sources(tmp_path)
    env = {"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"}
    jobs = {}
    for label, src in (("base", str(base_src)), ("tree", "")):
        out = tmp_path / f"{label}.json"
        jobs[label] = (
            out,
            subprocess.Popen(
                [sys.executable, "-I", str(script), src, str(tmp_path / f"work-{label}"), str(out)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            ),
        )
    docs: dict[str, dict[str, Any]] = {}
    for label, (out, proc) in jobs.items():
        _, err = proc.communicate(timeout=280)
        assert proc.returncode == 0, f"{label}: {err[-2000:]}"
        docs[label] = json.loads(out.read_text(encoding="utf-8"))
    base, tree = docs["base"], docs["tree"]
    assert base["source"].startswith(str(base_src.resolve()))  # the base child ran the base sources
    assert tree["source"] == str((ROOT / "src" / "mlops_factory" / "quick" / "models.py").resolve())
    assert base["torch"] is False and tree["torch"] is False
    # like with like: both children ran the boosters, or neither could (then the reason is the same); with the
    # tabular group installed the boosters must have loaded
    assert base["on"]["boosters"] == tree["on"]["boosters"], (base["booster_reason"], tree["booster_reason"])
    try:
        installed = bool(importlib.metadata.version("xgboost")) and bool(
            importlib.metadata.version("lightgbm")
        )
    except importlib.metadata.PackageNotFoundError:
        installed = False
    if installed:
        assert tree["on"]["boosters"] is True, tree["booster_reason"]
    for mode in ("off", "on"):
        different = sorted(
            k for k in set(base[mode]) | set(tree[mode]) if base[mode].get(k) != tree[mode].get(k)
        )
        assert not different, (mode, different)
    assert all(v["reloaded_equal"] for k, v in tree["on"].items() if k.startswith("model/"))


# ================================================================================ the fictional family


@dataclass(frozen=True)
class ToyBackend:
    """A fictional family: a ridge-shrunk least-squares score, numpy only, saved as JSON (no pickle). It keeps
    the context of every call it received (`calls`)."""

    serializations: frozenset[str] = frozenset({"json_weights"})
    calls: list[tuple[str, FamilyContext]] = field(default_factory=list, compare=False)

    def prepare(self, model: Any, context: FamilyContext) -> None:
        self.calls.append(("prepare", context))
        model.handle = None

    def fit(self, model: Any, X: np.ndarray, y: np.ndarray, context: FamilyContext) -> None:
        self.calls.append(("fit", context))
        design = np.c_[np.ones(len(X)), X]
        shrink = float(model.params.get("shrink", 0.0)) * np.eye(design.shape[1])
        weights = np.linalg.solve(design.T @ design + shrink + 1e-9 * np.eye(design.shape[1]), design.T @ y)
        model.handle = [float(w) for w in weights]

    def predict(self, model: Any, X: np.ndarray, context: FamilyContext) -> np.ndarray:
        self.calls.append(("predict", context))
        score = np.c_[np.ones(len(X)), X] @ np.asarray(model.handle, dtype=np.float64)
        return np.clip(score, 0.0, 1.0) if model.task == "binary" else score

    def save(self, model: Any, path: Path, context: FamilyContext) -> str:
        self.calls.append(("save", context))
        data = json.dumps({"weights": model.handle}, sort_keys=True).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, data)
        return digest_bytes(data)

    def load(
        self,
        model: Any,
        path: Path,
        expected_digest: str | None,
        n_classes: int | None,
        context: FamilyContext,
    ) -> None:
        self.calls.append(("load", context))
        data = path.read_bytes()
        if expected_digest is not None and digest_bytes(data) != expected_digest:
            raise QuickError(Reason.run_corrupt, why="model_digest_mismatch")
        model.handle = [float(w) for w in json.loads(data)["weights"]]
        model.n_classes = 2 if model.task == "binary" else None


class ToyPlugin(PluginFamilyBackend):
    """A plugin backend that runs nothing: it delegates to `ToyBackend` (the registry rules only)."""

    serializations = frozenset({"json_weights"})

    def __init__(self, plugin_id: str = "toy-plugin") -> None:
        self._id = plugin_id
        self._inner = ToyBackend()

    @property
    def plugin_id(self) -> str:
        return self._id

    def prepare(self, model: Any, context: FamilyContext) -> None:
        self._inner.prepare(model, context)

    def fit(self, model: Any, X: Any, y: Any, context: FamilyContext) -> None:
        self._inner.fit(model, X, y, context)

    def predict(self, model: Any, X: Any, context: FamilyContext) -> Any:
        return self._inner.predict(model, X, context)

    def save(self, model: Any, path: Path, context: FamilyContext) -> str:
        return self._inner.save(model, path, context)

    def load(
        self,
        model: Any,
        path: Path,
        expected_digest: str | None,
        n_classes: int | None,
        context: FamilyContext,
    ) -> None:
        self._inner.load(model, path, expected_digest, n_classes, context)


def toy(**changes: Any) -> FamilyDescriptor:
    desc = FamilyDescriptor(
        name=TOY,
        tasks=frozenset({"binary", "regression"}),
        features="tree",
        search_space=(ParamSpec("shrink", "l2", 0.0, 10.0),),
        execution="in_process",
        serialization="json_weights",
        suffix=".json",
        priority=4,
        tie_break=4,
        backend=ToyBackend(),
        dependencies=("numpy",),
    )
    return replace(desc, **changes)


def _xy(task: str, n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    xt, yt, _, _ = _arrays(task)
    return xt[:n], yt[:n]


def _tune_inputs(tmp_path: Path, name: str, trials: int, **extra: Any) -> tune.TuneInputs:
    xt, yt, xv, yv = _arrays("binary")
    data = tune.FitData(xt, yt, xv, yv)
    kwargs: dict[str, Any] = {
        "task": "binary",
        "n_classes": 2,
        "metric": "average_precision",
        "seed": 13,
        "trials": trials,
        "limits": LITE,
        "boosters": BoosterStatus(False, (), "disabled"),
        "tree": data,
        "linear": data,
        "study_path": tmp_path / f"{name}.db",
        "clock": _Clock(),
        **extra,
    }
    return tune.TuneInputs(**kwargs)


# ================================================================================ V05-S1: declarations


def test_s1_the_declarations_reproduce_the_names_and_orders_of_m11() -> None:
    assert models.FAMILY_PRIORITY == ("hgb", "linear", "lightgbm", "xgboost")
    assert models.TIE_BREAK_ORDER == ("linear", "hgb", "lightgbm", "xgboost")
    assert models.BOOSTER_FAMILIES == boosters.BOOSTER_FAMILIES == ("lightgbm", "xgboost")
    assert models.BOOSTER_SUFFIX == {"xgboost": ".ubj", "lightgbm": ".txt"}
    assert list(models.SEARCH_SPACES) == ["hgb", "lightgbm", "xgboost", "logistic", "ridge"]
    assert set(families.M11_NAMES) == set(get_args(results.Family)) == set(models.SEARCH_SPACES)
    assert set(models.REGISTRY.names()) == {*families.M11_NAMES, "dummy"}
    for desc in models.BUILTIN_FAMILIES:
        assert families.descriptor_problems(desc) == [], desc.name
        assert desc.serialization in desc.backend.serializations and desc.execution == "in_process"
        assert desc.search_space == models.search_space(desc.name)
    gated = {d.name: (d.requires, d.dependencies) for d in models.BUILTIN_FAMILIES if d.requires}
    assert gated == {n: (families.BOOSTER_GATE, ("tabular", "libomp")) for n in ("lightgbm", "xgboost")}
    assert {d.name for d in models.BUILTIN_FAMILIES if d.features == "linear"} == {"logistic", "ridge"}
    assert models.descriptor("dummy").candidate is False
    assert models.model_suffixes() == (".skops", ".txt", ".ubj")
    assert families.UNAVAILABLE_REASONS >= boosters.KNOWN_REASONS
    # the plugin facts the context and the rules rely on are the plugin package's own
    from mlops_factory.plugins import allowlist, manifest
    from mlops_factory.plugins.host import PLUGIN_STAGES

    assert families.PLUGIN_ALLOW_LIST == allowlist.ALLOW_LIST_PATH
    assert "dev" in PLUGIN_STAGES
    plugin_id_rule = next(m.pattern for m in manifest.PluginId.__metadata__ if getattr(m, "pattern", None))
    assert families.PLUGIN_ID_RE.pattern == plugin_id_rule
    # one definition of a family's shape: the console's Quick and Tracking read models use the owner's
    from mlops_factory.console.readmodels import quick_models as qm
    from mlops_factory.console.readmodels import tracking_vocab as tv
    from mlops_factory.console.schemas import _constrained

    assert qm.QUICK_FAMILY_PATTERN is families.FAMILY_NAME_PATTERN
    assert qm.QUICK_FAMILY_MAX == families.FAMILY_NAME_MAX
    assert tv.QUICK_FAMILY_RX.pattern == families.FAMILY_NAME_BODY
    assert _constrained(families.FAMILY_NAME_PATTERN)  # no plain word, no free text: no reviewed exception
    assert _constrained(tv.RUN_NAME_PATTERN) and _constrained(tv.PARAM_VALUE_PATTERN)


def test_s1_descriptors_are_validated_and_a_refused_one_is_not_registered() -> None:
    reg = families.FamilyRegistry(models.BUILTIN_FAMILIES)
    refused = [
        toy(name="catboost"),  # a plain word: a new family is qualified
        toy(name="linear_baseline"),
        toy(name="Toy_Mean"),
        toy(name="a_b_c_d_e"),
        toy(suffix=".pkl"),
        toy(serialization="pickle"),
        toy(serialization="onnx"),  # a format the backend does not write and verify
        toy(tasks=frozenset()),
        toy(tasks=frozenset({"ranking"})),
        toy(execution="remote"),  # type: ignore[arg-type]
        toy(priority=2),  # the place of lightgbm in the allocation order
        toy(tie_break=0),  # the place of the linear slot in a tie
        toy(search_space=(ParamSpec("shrink", "l2", 1.0, 1.0),)),
        toy(search_space=(ParamSpec("shrink", "l2", 0.0, 1.0, log=True),)),
        toy(name="hgb"),  # a second descriptor of a name
        # plugin families: the backend must be a PluginFamilyBackend and the gate plugin:<its id>
        toy(execution="plugin", requires="plugin:toy-plugin"),  # not a PluginFamilyBackend
        toy(execution="plugin", backend=ToyPlugin()),  # no gate
        toy(execution="plugin", backend=ToyPlugin(), requires=families.BOOSTER_GATE),
        toy(execution="plugin", backend=ToyPlugin(), requires="plugin:another-plugin"),
        toy(execution="plugin", backend=ToyPlugin("Bad_Id"), requires="plugin:Bad_Id"),
        toy(execution="in_process", backend=ToyPlugin(), requires="plugin:toy-plugin"),
        toy(execution="child_process", requires="plugin:toy-plugin"),  # plugin: gates are for plugins
    ]
    for desc in refused:
        with pytest.raises(ValueError, match="family descriptor refused"):
            reg.register(desc)
    assert TOY not in reg and reg.names() == models.REGISTRY.names()
    reg.register(toy(execution="plugin", backend=ToyPlugin(), requires="plugin:toy-plugin"))
    assert reg.get(TOY).execution == "plugin"
    with pytest.raises(ValueError, match="unknown family"):
        reg.get("nope_nope")
    with pytest.raises(TypeError):  # the base cannot be used without the methods and the id
        PluginFamilyBackend()  # type: ignore[abstract]


def test_s1_a_fictional_family_needs_only_its_descriptor(tmp_path: Path) -> None:
    assert TOY not in models.REGISTRY
    with models.REGISTRY.added(toy()):
        assert models.candidate_families("binary") == ("logistic", "hgb", "lightgbm", "xgboost", TOY)
        assert models.candidate_families("multiclass") == ("logistic", "hgb")
        assert models.available_families("binary", False) == ("hgb", "logistic", TOY)
        assert models.available_families("regression", True) == ("hgb", "ridge", "lightgbm", "xgboost", TOY)
        assert models.tie_break_rank(TOY) == 4 and not models.needs_scaling(TOY)
        for task in ("binary", "regression"):
            x, y = _xy(task)
            model = models.make_model(TOY, task, {"shrink": 0.5}, 3, 8, profile="lite")  # type: ignore[arg-type]
            assert model.n_jobs <= LITE.cpu_threads and not model.fitted and not model.is_booster
            scores = model.fit(x, y).predict_scores(x)
            assert scores.shape == (len(x),) and scores.dtype == np.float64
            path, digest = models.save_model(model, tmp_path / task, "model")
            assert path.suffix == ".json" and digest == digest_bytes(path.read_bytes())
            back = models.load_model(path, family=TOY, task=task, expected_digest=digest)  # type: ignore[arg-type]
            assert np.array_equal(back.predict_scores(x), scores)
        with pytest.raises(ValueError, match="unknown parameters"):
            models.make_model(TOY, "binary", {"alpha": 1.0}, 1, 1)
        with pytest.raises(ValueError, match="not a candidate"):
            models.make_model(TOY, "multiclass", {}, 1, 1, n_classes=3)
        assert ".json" in models.model_suffixes()
    # removed: nothing of it is left
    assert TOY not in models.REGISTRY and TOY not in models.candidate_families("binary")
    assert ".json" not in models.model_suffixes()
    with pytest.raises(ValueError):
        models.make_model(TOY, "binary", {}, 1, 1)


def test_s1_every_backend_call_receives_the_context_and_a_load_is_checked_by_its_digest(
    tmp_path: Path,
) -> None:
    backend = ToyBackend()
    run_dir, project = tmp_path / "proj" / ".factory" / "quick" / "r1", tmp_path / "proj"
    context = families.run_context(
        seed=3, family=TOY, label="final-final", purpose="final", run_dir=run_dir, project_root=project
    )
    with models.REGISTRY.added(toy(backend=backend)):
        x, y = _xy("binary")
        model = models.make_model(TOY, "binary", {}, 3, 1, context=context).fit(x, y)
        model.predict_scores(x)
        path, digest = models.save_model(model, tmp_path / "m", "model")
        models.load_model(path, family=TOY, task="binary", expected_digest=digest, context=context)
        assert [name for name, _ in backend.calls] == ["prepare", "fit", "predict", "save", "load"]
        assert all(c is context for _, c in backend.calls)
        # a digest that is not the file's is refused BEFORE the backend reads the file
        before = len(backend.calls)
        with pytest.raises(QuickError) as err:
            models.load_model(path, family=TOY, task="binary", expected_digest="sha256:" + "0" * 64)
        assert err.value.reason is Reason.run_corrupt and len(backend.calls) == before
        # outside a run a backend still gets a context: the seed, the dev stage, nothing else
        bare = models.make_model(TOY, "binary", {}, 9, 1)
        assert backend.calls[-1][1] == FamilyContext(seed=9)
        assert bare.call_context.work_dir is None and bare.call_context.timeout_s() is None
    assert context.stage == "dev" and context.work_dir == run_dir / "work" / TOY / "final-final"
    assert context.allow_list_path == project / "contracts" / "plugins" / "allow-list.yaml"
    assert not context.work_dir.exists()  # created only by a backend that needs it
    assert context.require_work_dir().is_dir()
    with pytest.raises(ValueError):
        FamilyContext(seed=1, stage="acceptance")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        families.run_context(
            seed=1, family=TOY, label="../x", purpose="trial", run_dir=run_dir, project_root=None
        )
    # a model another process wrote (a plugin) is never loaded without its digest
    with models.REGISTRY.added(toy(execution="plugin", backend=ToyPlugin(), requires="plugin:toy-plugin")):
        with pytest.raises(QuickError) as err:
            models.load_model(path, family=TOY, task="binary")
        assert (
            err.value.reason is Reason.internal_error
            and err.value.detail.get("why") == "model_digest_required"
        )
        assert models.load_model(path, family=TOY, task="binary", expected_digest=digest).fitted


def test_s1_the_search_gives_each_trial_its_context_with_the_deadline_of_its_time_share(
    tmp_path: Path,
) -> None:
    backend = ToyBackend()
    run_dir = tmp_path / ".factory" / "quick" / "r2"
    with models.REGISTRY.added(toy(backend=backend)):
        tune.run_tune(
            _tune_inputs(tmp_path, "ctx", 6, run_dir=run_dir, project_root=tmp_path, budget_seconds=600.0)
        )
    fits = [c for name, c in backend.calls if name == "fit"]
    assert len(fits) == 2
    assert [c.work_dir for c in fits] == [run_dir / "work" / TOY / f"trial-{n:03d}" for n in (0, 1)]
    assert all(c.purpose == "trial" and c.stage == "dev" and c.project_root == tmp_path for c in fits)
    assert all(c.deadline is not None and 0 < (c.timeout_s() or 0) <= 600 for c in fits)


def test_s1_a_gated_family_follows_its_gate_or_its_probe() -> None:
    def closed() -> Availability:
        return Availability(False, "not_on_allow_list")

    def free_text() -> Availability:
        return Availability(False, "the plugin at /Users/x is missing")  # a probe's text is never kept

    def broken() -> Availability:
        raise RuntimeError("a probe that fails")

    with models.REGISTRY.added(toy(requires="toy_gate", probe=lambda: Availability(True))):
        assert TOY in models.available_families("binary", False)  # nobody answered: the probe said yes
        assert TOY not in models.available_families("binary", False, gates={"toy_gate": False})
        assert models.unavailable_families("binary", False, gates={"toy_gate": False}) == {
            "lightgbm": Availability(False, "gate_closed"),
            "xgboost": Availability(False, "gate_closed"),
            TOY: Availability(False, "gate_closed"),
        }
    for probe, reason in (
        (closed, "not_on_allow_list"),
        (free_text, "unavailable"),
        (broken, "probe_failed"),
    ):
        with models.REGISTRY.added(toy(requires="toy_gate", probe=probe)):
            assert models.unavailable_families("binary", True) == {TOY: Availability(False, reason)}
    with models.REGISTRY.added(toy(requires="toy_gate")):
        assert models.unavailable_families("binary", True) == {TOY: Availability(False, "no_probe")}
    assert models.family_usable("nope_nope", True) == Availability(False, "unavailable")


def test_s1_an_unavailable_gated_family_is_warned_about_and_the_boosters_keep_their_warning(
    tmp_path: Path,
) -> None:
    def closed() -> Availability:
        return Availability(False, "not_on_allow_list")

    with models.REGISTRY.added(toy(requires="plugin_gate", probe=closed)):
        result = tune.run_tune(_tune_inputs(tmp_path, "warn", 4))
    warned = [(w.code, w.detail) for w in result.warnings]
    assert (WarningCode.family_unavailable, f"{TOY} not_on_allow_list") in warned
    assert [w for w in warned if w[0] is WarningCode.booster_unavailable] == [
        (WarningCode.booster_unavailable, "lightgbm disabled"),
        (WarningCode.booster_unavailable, "xgboost disabled"),
    ]
    assert TOY not in {f.family for f in result.families}  # not counted in F
    assert results.TuneResult.model_validate(result.model_dump(mode="json")) == result
    # without such a family the warnings are those of M11 (no family_unavailable)
    plain = tune.run_tune(_tune_inputs(tmp_path, "plain", 4))
    assert WarningCode.family_unavailable not in {w.code for w in plain.warnings}
    from mlops_factory.quick import report

    assert "family_unavailable" in report.WARNING_JA


def test_s1_the_search_allocates_to_and_ties_with_a_fictional_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with models.REGISTRY.added(toy()):
        real = tune.run_tune(_tune_inputs(tmp_path, "a", 6))
        assert [(f.family, f.allocated_trials, f.completed) for f in real.families] == [
            ("hgb", 2, 2),
            ("logistic", 2, 2),
            (TOY, 2, 2),
        ]
        assert {p.family for p in real.history} == {"hgb", "logistic", TOY}
        assert results.TuneResult.model_validate(real.model_dump(mode="json")) == real
        # a tie on valid goes to the simpler family: the linear slot (0) before the fictional family (4)
        monkeypatch.setattr(tune, "_evaluate", lambda inputs, family, params: 0.5)
        assert tune.run_tune(_tune_inputs(tmp_path, "b", 3)).best_family == "logistic"
        monkeypatch.setattr(tune, "_evaluate", lambda inputs, family, params: 0.9 if family == TOY else 0.5)
        won = tune.run_tune(_tune_inputs(tmp_path, "c", 3))
        assert won.best_family == TOY and set(won.best_params) == {"shrink"}
        # fewer trials than families: the family after the others is the one skipped
        few = tune.run_tune(_tune_inputs(tmp_path, "d", 2))
        assert [f.family for f in few.families if f.skipped_budget] == [TOY]


def test_s1_the_records_accept_any_family_word_by_shape_and_refuse_the_rest() -> None:
    from mlops_factory.console.readmodels import quick_models as qm

    ok = {"family": TOY, "allocated_trials": 1, "completed": 1, "failed": 0}
    assert results.FamilyTune.model_validate(ok).family == TOY
    assert results.TrialPoint.model_validate({"family": "torch_mlp", "number": 0}).family == "torch_mlp"
    for word in ("catboost", "dummy", "linear", "linear_baseline", "Toy", "toy-mean", "a" * 33, "spam"):
        with pytest.raises(ValidationError):
            results.FamilyTune.model_validate({**ok, "family": word})
    measure = {
        "metric": "best_value",
        "state": "not_measured",
        "reason": "not_recorded",
        "unit": "score",
        "source_ids": ["src-000000000001"],
    }
    for word in ("hgb", "xgboost", TOY, "linear_baseline"):
        qm.QuickFamilyItem.model_validate({"family": word, "best_value": measure})
    for word in ("catboost", "dummy", "spam", "toy mean", ""):
        with pytest.raises(ValidationError):
            qm.QuickFamilyItem.model_validate({"family": word, "best_value": measure})
    assert qm.QuickWarningItem.model_validate({"code": "family_unavailable"}).code == "family_unavailable"
    # the Tracking read model: a quick family's word is shown by its shape, anything else stays withheld
    from mlops_factory.console.readmodels import tracking_vocab as tv

    key = f"quick-20261205-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d-{TOY}-trial-001"
    assert tv.shown_run_name(key) == key and tv.shown_tag("factory.trial_key", key) == (key, "word")
    assert tv.shown_param("family", TOY) == (TOY, "word") and tv.shown_param("best_family", TOY) == (
        TOY,
        "word",
    )
    for name, value in (("model", TOY), ("family", "catboost"), ("family", "toy mean"), ("hp.x", TOY)):
        assert tv.shown_param(name, value)[1] == "withheld", (name, value)
    assert tv.shown_run_name(key.replace(TOY, "toy mean")).startswith("text-sha256:")


# ================================================================ a whole run with the fictional families


@dataclass(frozen=True)
class World:
    paths: Any
    run_id: str
    outcome: Any
    calls: list[tuple[str, FamilyContext]]


def _project(root: Path) -> Any:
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
    rng = np.random.default_rng(5)
    n = 140
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "y": (x1 + 0.6 * rng.normal(size=n) > 0).astype(int)})
    frame.to_csv(root / "table.csv", index=False)
    return paths


def _gated() -> FamilyDescriptor:
    """A second fictional family behind a gate whose probe says no: it is warned about, never searched."""
    return toy(
        name=GATED,
        priority=5,
        tie_break=5,
        requires="toy_gate",
        probe=lambda: Availability(False, "not_on_allow_list"),
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import QuickRequest

    paths = _project(tmp_path_factory.mktemp("v05") / "proj")
    backend = ToyBackend()
    with (
        pytest.MonkeyPatch.context() as mp,
        models.REGISTRY.added(toy(backend=backend)),
        models.REGISTRY.added(_gated()),
    ):
        mp.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
        mp.setenv("FACTORY_NO_NETWORK", "1")
        # the search's valid values favour the fictional family, so that it is the final model; the test value
        # is computed for real by the final step
        mp.setattr(tune, "_evaluate", lambda inputs, family, params: 0.9 if family == TOY else 0.5)
        request = QuickRequest(data=str(paths.root / "table.csv"), target="y", trials=6, minutes=2)
        run = pipeline.run_quick(paths, request)
    # the families are removed again before any test reads the run (the console needs no registration)
    assert TOY not in models.REGISTRY and GATED not in models.REGISTRY
    yield World(paths, run.run_id, run.outcome, backend.calls)


@pytest.fixture(scope="module")
def client(world: World) -> Iterator[TestClient]:
    from mlops_factory.console.app import create_app

    app = create_app(world.paths.root, port=PORT)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def test_s1_a_run_with_the_fictional_family_is_searched_refitted_recorded_and_reported(world: World) -> None:
    out = world.outcome
    assert out.state == "succeeded" and out.exit_code == 0, (out.reason, out.exception)
    tuned, final = out.results["tune"], out.results["final"]
    assert [(f.family, f.allocated_trials) for f in tuned.families] == [("hgb", 2), ("logistic", 2), (TOY, 2)]
    assert tuned.best_family == TOY and final.best_family == TOY and final.test_evaluations == 1
    assert (WarningCode.family_unavailable, f"{GATED} not_on_allow_list") in [
        (w.code, w.detail) for w in tuned.warnings
    ]
    assert isinstance(final.test_value, float)
    run_dir = world.paths.factory / "quick" / world.run_id
    models_dir = run_dir / "models"
    assert (models_dir / "final_model.json").is_file()  # the family's own suffix
    assert not list(models_dir.glob("*.pkl")) and not list(models_dir.glob("*.joblib"))
    from mlops_factory.quick.request import SEED_DEFAULT

    # the final step's calls carry the run's context: the project, a work directory below the run, dev
    purposes = {c.purpose for _, c in world.calls}
    assert purposes == {"search_stage", "final", "load"}, purposes
    for _, c in world.calls:
        assert c.stage == "dev" and c.project_root == world.paths.root and c.seed == SEED_DEFAULT
        assert c.work_dir is not None and c.work_dir.parent == run_dir / "work" / TOY
    summary = json.loads((world.paths.reports / "quick" / world.run_id / "summary.json").read_text())
    facts = summary["facts"]
    assert facts["best_family"] == TOY
    assert TOY in {f["family"] for f in facts["search"]["families"]}
    assert "family_unavailable" in {w["code"] for w in facts["warnings"]}
    report_md = (world.paths.reports / "quick" / world.run_id / "report.md").read_text(encoding="utf-8")
    assert "family_unavailable" in report_md or "使えない族" in report_md
    from mlops_factory.quick import record
    from mlops_factory.quick.ids import mlflow_experiment
    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    client = record.open_tracking(world.paths).client
    experiment = client.get_experiment_by_name(mlflow_experiment(world.run_id))
    keys = {r.data.tags[TAG_TRIAL] for r in client.search_runs([experiment.experiment_id], max_results=100)}
    assert sum(k.startswith(f"quick-{world.run_id}-{TOY}-trial-") for k in keys) == 2


def test_s1_a_resume_whose_family_is_gone_is_refused_by_name_before_the_test_split(tmp_path: Path) -> None:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.ids import QuickPaths
    from mlops_factory.quick.manifest import RunStore
    from mlops_factory.quick.request import QuickRequest

    class Crash(BaseException):  # a process that dies: nothing handles it
        pass

    def crash_before_final(step: str) -> None:
        if step == "final":
            raise Crash

    paths = _project(tmp_path / "proj")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
        mp.setenv("FACTORY_NO_NETWORK", "1")
        with models.REGISTRY.added(toy()):
            mp.setattr(tune, "_evaluate", lambda inputs, family, params: 0.9 if family == TOY else 0.5)
            request = QuickRequest(data=str(paths.root / "table.csv"), target="y", trials=3, minutes=2)
            with pytest.raises(Crash):
                pipeline.run_quick(paths, request, before_step=crash_before_final)
        (run_id,) = sorted(p.name for p in (paths.factory / "quick").iterdir())
        # the family is no longer registered (another environment): the resume says so, by name
        again = pipeline.resume_quick(paths, run_id)
    assert again.outcome.state == "failed" and again.outcome.reason == "no_model"
    manifest = RunStore(QuickPaths(paths, run_id)).read_manifest()
    assert manifest.state == "failed" and manifest.reason == "no_model"
    assert manifest.test_claim is None and manifest.test_evaluations == 0  # the test split was not used
    from mlops_factory.quick import final

    @dataclass
    class _Inputs:
        task: str = "binary"
        tune: Any = None
        boosters_ok: bool | None = False
        gates: Any = None

    chosen = results.TuneResult.model_validate(
        {"direction": "maximize", "trials_requested": 1, "families": [], "best_family": "xgboost"}
    )
    with pytest.raises(QuickError) as err:  # a booster chosen where the boosters do not load now
        final._check_family_usable(_Inputs(tune=chosen))  # type: ignore[arg-type]
    assert err.value.reason is Reason.no_model
    assert err.value.detail == {"why": "family_unavailable", "family": "xgboost", "cause": "gate_closed"}


# ============================================================================================ V05-S2


def test_s2_the_read_model_and_the_api_show_the_fictional_family(world: World, client: TestClient) -> None:
    listed = client.get("/api/quick")
    assert listed.status_code == 200
    item = {i["run_id"]: i for i in listed.json()["items"]}[world.run_id]
    assert item["run_state"] == "succeeded" and item["integrity"] == "ok"
    detail = client.get(f"/api/quick/{world.run_id}")
    assert detail.status_code == 200, detail.text[:400]
    body = detail.json()
    assert body["best_family"] == TOY and body["model_family"] == TOY
    rows = {f["family"]: f for f in body["families"]}
    assert set(rows) == {"hgb", "logistic", TOY}
    assert (rows[TOY]["allocated_trials"], rows[TOY]["completed_trials"]) == (2, 2)
    assert rows[TOY]["best_value"]["state"] == "measured"
    assert "family_unavailable" in {w["code"] for w in body["warnings"]}


def test_s2_the_tracking_read_model_shows_the_fictional_family_of_the_mlflow_runs(
    world: World, client: TestClient
) -> None:
    experiment = client.get(f"/api/quick/{world.run_id}").json()["tracking_experiment_id"]
    assert experiment is not None
    runs = client.get("/api/tracking/runs", params={"experiment": experiment, "limit": 100})
    assert runs.status_code == 200, runs.text[:400]
    by_name = {r["run_name"]: r for r in runs.json()["items"]}
    trials = sorted(n for n in by_name if n.startswith(f"quick-{world.run_id}-{TOY}-trial-"))
    assert len(trials) == 2, sorted(by_name)  # shown by name, not as a marker
    assert not [n for n in by_name if n.startswith("text-sha256:")]

    def params_and_tags(run_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        got = client.get(f"/api/tracking/runs/{by_name[run_name]['run_id']}")
        assert got.status_code == 200, got.text[:400]
        body = got.json()
        params = {p["param_name"]: (p["setting"], p["value_kind"]) for p in body["params"]}
        tags = {t["tag_name"]: (t["setting"], t["value_kind"]) for t in body["tags"]}
        return params, tags

    params, tags = params_and_tags(trials[0])
    assert params["family"] == (TOY, "word")
    assert tags["factory.trial_key"] == (trials[0], "word")
    params, _ = params_and_tags(f"quick-{world.run_id}-final")
    assert params["best_family"] == (TOY, "word")


def _run_live(world: World, client: TestClient, tmp_path: Path) -> list[dict[str, Any]]:
    from mlops_factory.console.webcheck import offline_env

    problems = [n for n in ("node", "npm") if shutil.which(n) is None]
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, "V05-S2 needs the frontend toolchain, not a skip: " + ", ".join(problems)
    answers = {
        "/api/quick": {"status": 200, "body": client.get("/api/quick").json()},
        f"/api/quick/{world.run_id}": {
            "status": 200,
            "body": client.get(f"/api/quick/{world.run_id}").json(),
        },
    }
    fixtures = tmp_path / "recorded.json"
    recorded = {"run_id": world.run_id, "family": TOY, "warning": "family_unavailable", "answers": answers}
    fixtures.write_text(json.dumps(recorded), encoding="utf-8")
    report = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    env["V05_LIVE_FIXTURES"] = str(fixtures)
    command = ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={report}"]
    run = subprocess.run(
        [*command, "src/quickFamilyLive.test.tsx"],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=280,
        check=False,
    )
    assert report.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    found = json.loads(report.read_text(encoding="utf-8"))
    assert run.returncode == 0, [
        (t["fullName"], t["status"], t.get("failureMessages"))
        for s in found["testResults"]
        for t in s["assertionResults"]
    ]
    tests: list[dict[str, Any]] = [t for s in found["testResults"] for t in s["assertionResults"]]
    return tests


def test_s2_the_screens_render_the_fictional_family_from_the_real_answers(
    world: World, client: TestClient, tmp_path: Path
) -> None:
    tests = _run_live(world, client, tmp_path)
    assert len(tests) == 3, [t["fullName"] for t in tests]
    assert [t["status"] for t in tests] == ["passed"] * 3, [
        (t["fullName"], t["status"], t.get("failureMessages")) for t in tests
    ]
