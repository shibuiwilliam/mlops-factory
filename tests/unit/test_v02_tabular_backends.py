"""V02 unit checks of the four backends (sklearn, xgboost, lightgbm, numpy matrix) and V02-S3.

Booster rule: xgboost and lightgbm may only be fitted/loaded/used in a process that never imported torch,
and a pytest(-xdist) worker may have imported it. Everything that touches a booster therefore runs in a
fresh `python -I` child; only sklearn/numpy/static checks run in the pytest process.

Covered: registry wiring, `BackendInfo` accuracy (against `importlib.metadata`, an independent source),
the thread limit (profile -> `OMP_NUM_THREADS` -> `load(threads=)` -> the library setting), `guard_process`
at load/warmup/predict, refusals (mismatch, unknown kind or module path, kinds a case does not serve,
damaged or substituted model files, files outside the closed formats), a torch-first process, and S3:
RSS and warm-up inside the profile, and `predict` not blocking the asyncio loop when run the way the
serving worker runs it (`serving.app._spawn`, one daemon thread per request).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mlops_factory.backends import matrix_backend as mb
from mlops_factory.backends import registry as reg
from mlops_factory.backends.matrix_backend import (
    LEGACY_INFO,
    MATRIX_SCORES,
    OUTLIER_SCORE,
    PROBABILITY,
    PROFILE_ENV,
    REGRESSION,
    ModelExpectation,
    ModelShapeMismatch,
    active_profile,
    check_legacy_record,
    check_threads,
    open_backend,
    read_bundle_model,
    serving_threads,
    thread_limit,
)
from mlops_factory.backends.registry import BackendMismatch, BackendUnavailable, UnknownBackend
from mlops_factory.canonical import digest_bytes
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.profiles import GIB, PROFILES, get_profile

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def lite_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-process tests run as a serving process under the lite profile (2 threads)."""
    monkeypatch.setenv(PROFILE_ENV, "lite")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


# --------------------------------------------------------------------------------------------------
# bundles


def write_bundle(
    root: Path, rel: str, data: bytes, *, model_id: str = "m", trusted: tuple[str, ...] = ()
) -> Path:
    bundle = root / f"b{len(list(root.iterdir()))}"
    target = bundle / "artifacts" / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    cand = {
        "model_id": model_id,
        "artifacts": [
            {"path": rel, "digest": digest_bytes(data), "loader": "json", "trusted_types": list(trusted)}
        ],
    }
    (bundle / "candidate.json").write_text(json.dumps(cand))
    return bundle


def hgb_bundle(root: Path, *, trusted: tuple[str, ...] | None = None) -> tuple[Path, np.ndarray]:
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier

    from mlops_factory.skops_io import skops_io

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = (x[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
    names = ["a", "b", "c", "d"]
    model = HistGradientBoostingClassifier(max_iter=15, random_state=0).fit(pd.DataFrame(x, columns=names), y)
    sio = skops_io()
    data = sio.dumps(model)
    types = tuple(sorted(set(sio.get_untrusted_types(data=data))))
    return write_bundle(root, "model/model.skops", data, trusted=types if trusted is None else trusted), x


def matrix_bundle(root: Path, n: int = 12) -> tuple[Path, int]:
    from mlops_factory.cases.recommendation_demo.data import Catalog
    from mlops_factory.cases.recommendation_demo.models import Ranker

    rng = np.random.default_rng(1)
    catalog = Catalog(np.asarray([f"S{i:02d}" for i in range(n)], dtype=str), rng.integers(1, 9, n), 50)
    comps = rng.normal(size=(4, n))
    ranker = Ranker("svd-32", catalog, components=comps)
    return write_bundle(root, "model/model.npz", ranker.to_bytes(), model_id="svd-32"), n


def record(kind: str, library: str, version: str, fmt: str) -> SimpleNamespace:
    return SimpleNamespace(kind=kind, library=library, version=version, format=fmt)


def run_child(
    code: str, *args: str, timeout: int = 300, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_NUM_THREADS": "2", PROFILE_ENV: "lite", "FACTORY_NO_NETWORK": "1"}
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def child_json(proc: subprocess.CompletedProcess[str]) -> Any:
    assert proc.returncode == 0, f"rc={proc.returncode}\n{proc.stderr[-3000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------------------------------
# registry wiring and BackendInfo accuracy (sklearn, numpy in process)


def test_sklearn_and_numpy_factories_are_installed_and_guarded(tmp_path: Path) -> None:
    from mlops_factory.backends import numpy_backend, sklearn_backend  # noqa: F401  (install the factories)

    assert {"sklearn", "numpy"} <= reg.installed_kinds()
    rec = record("sklearn", "scikit-learn", importlib.metadata.version("scikit-learn"), "skops")
    created = reg.create_backend("sklearn_tree", rec)
    assert isinstance(created, reg.GuardedBackend)  # `create_backend` always wraps in the guard
    rec2 = record("numpy", "numpy", importlib.metadata.version("numpy"), "npz")
    assert isinstance(reg.create_backend("recommendation_matrix", rec2), reg.GuardedBackend)


def test_sklearn_info_is_the_library_actually_imported(tmp_path: Path) -> None:
    bundle, _ = hgb_bundle(tmp_path)
    rec = record("sklearn", "scikit-learn", importlib.metadata.version("scikit-learn"), "skops")
    backend = open_backend("sklearn_tree", rec, bundle, threads=2)
    info = backend.info
    assert (info.kind, info.library, info.format) == ("sklearn", "scikit-learn", "skops")
    assert info.version == importlib.metadata.version("scikit-learn")
    assert info.library == "scikit-learn" and info.threads == 1  # applied: one OpenMP thread (<= 2)


def test_numpy_info_is_the_library_actually_imported(tmp_path: Path) -> None:
    bundle, _ = matrix_bundle(tmp_path)
    rec = record("numpy", "numpy", importlib.metadata.version("numpy"), "npz")
    backend = open_backend("recommendation_matrix", rec, bundle, threads=1)
    info = backend.info
    assert (info.kind, info.library, info.format) == ("numpy", "numpy", "npz")
    assert info.version == importlib.metadata.version("numpy") == np.__version__
    assert info.threads == 1


def test_a_backend_that_is_not_loaded_refuses_to_predict() -> None:
    from mlops_factory.backends.numpy_backend import NumpyMatrixBackend
    from mlops_factory.backends.sklearn_backend import SklearnBackend

    for backend in (SklearnBackend(), NumpyMatrixBackend()):
        with pytest.raises(BackendUnavailable):
            backend.predict(np.zeros((1, 2)))
        with pytest.raises(BackendUnavailable):
            backend.warmup()


# --------------------------------------------------------------------------------------------------
# thread limit


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_serving_threads_are_bounded_by_the_active_profile(name: str) -> None:
    profile = get_profile(name)
    env = {**profile.thread_env, PROFILE_ENV: name}  # what a serving slot is given, plus its profile
    assert serving_threads(env) == profile.cpu_threads == thread_limit(env)
    above = {**env, "OMP_NUM_THREADS": str(profile.cpu_threads + 1)}
    with pytest.raises(PredictorLoadError, match="between 1 and"):
        serving_threads(above)
    assert check_threads(profile.cpu_threads, env) == profile.cpu_threads
    with pytest.raises(PredictorLoadError):
        check_threads(profile.cpu_threads + 1, env)


def test_lite_refuses_the_thread_count_of_a_bigger_profile() -> None:
    lite = {"OMP_NUM_THREADS": "4", PROFILE_ENV: "lite"}  # standard's count under lite: refused, not clamped
    assert get_profile("standard").cpu_threads == 4 > get_profile("lite").cpu_threads
    with pytest.raises(PredictorLoadError):
        serving_threads(lite)
    with pytest.raises(PredictorLoadError):
        check_threads(3, lite)


def test_thread_values_are_read_strictly_and_an_undetermined_profile_allows_one() -> None:
    lite = {PROFILE_ENV: "lite"}
    for bad in (" 2 ", "2 ", " 2", "+2", "-1", "0", "abc", "1.5", "", "2\n", "\uff12", "1e1", "0x2"):
        with pytest.raises(PredictorLoadError):
            serving_threads({**lite, "OMP_NUM_THREADS": bad})
    assert serving_threads({**lite, "OMP_NUM_THREADS": "2"}) == 2
    assert serving_threads(lite) == 1  # unset: the most conservative value
    for bad_n in (0, -2, 3, True, "2", 2.0, None):
        with pytest.raises(PredictorLoadError):
            check_threads(bad_n, lite)
    # no profile can be determined (none given, an unknown name, padding in the name): the limit is 1
    for undetermined in ({}, {PROFILE_ENV: "huge"}, {PROFILE_ENV: " lite"}, {PROFILE_ENV: ""}):
        assert active_profile(undetermined) is None and thread_limit(undetermined) == 1
        assert serving_threads({**undetermined, "OMP_NUM_THREADS": "1"}) == 1
        with pytest.raises(PredictorLoadError):
            serving_threads({**undetermined, "OMP_NUM_THREADS": "2"})


def test_the_active_profile_comes_from_the_live_supervisor_when_no_env_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot launcher takes its thread caps from the supervisor's manifest; so does the backend."""
    import mlops_factory.paths as paths_mod
    import mlops_factory.runtime.manifest as manifest_mod

    monkeypatch.delenv(PROFILE_ENV)
    monkeypatch.setattr(paths_mod, "find_project_root", lambda *a, **k: tmp_path)
    monkeypatch.setattr(manifest_mod, "read_manifest", lambda paths: SimpleNamespace(profile="standard"))
    monkeypatch.setattr(manifest_mod, "supervisor_alive", lambda paths, man: True)
    assert active_profile() is get_profile("standard") and thread_limit() == 4
    monkeypatch.setattr(
        manifest_mod, "supervisor_alive", lambda paths, man: False
    )  # not running: undetermined
    assert active_profile() is None and thread_limit() == 1
    monkeypatch.setattr(manifest_mod, "supervisor_alive", lambda paths, man: True)
    monkeypatch.setattr(manifest_mod, "read_manifest", lambda paths: None)
    assert active_profile() is None


def test_backends_refuse_a_thread_request_above_the_active_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, _ = hgb_bundle(tmp_path)
    rec = record("sklearn", "scikit-learn", importlib.metadata.version("scikit-learn"), "skops")
    open_backend("sklearn_tree", rec, bundle, threads=2)  # the limit itself is served
    with pytest.raises(PredictorLoadError):
        open_backend("sklearn_tree", rec, bundle, threads=3)
    mbundle, _n = matrix_bundle(tmp_path)
    rec2 = record("numpy", "numpy", np.__version__, "npz")
    for bad in (0, 3, 4):
        with pytest.raises(PredictorLoadError):
            open_backend("recommendation_matrix", rec2, mbundle, threads=bad)
    # a process that does not know its profile serves one thread only
    from mlops_factory.backends.sklearn_backend import SklearnBackend

    backend = SklearnBackend()
    monkeypatch.delenv(PROFILE_ENV)
    with pytest.raises(PredictorLoadError):
        backend.load(bundle, threads=2)
    backend.load(bundle, threads=1)


# --------------------------------------------------------------------------------------------------
# refusals (in process: sklearn, numpy; the registry is the closed one of V01)


def test_open_backend_refuses_mismatch_unknown_and_unserved_kinds(tmp_path: Path) -> None:
    bundle, _ = hgb_bundle(tmp_path)
    ver = importlib.metadata.version("scikit-learn")
    good = record("sklearn", "scikit-learn", ver, "skops")
    open_backend("sklearn_tree", good, bundle, threads=1)  # control: the exact record loads
    for field, value in (("version", "0.0.1"), ("library", "sklearn")):
        wrong = record("sklearn", "scikit-learn", ver, "skops")
        setattr(wrong, field, value)
        with pytest.raises(BackendMismatch, match=field):
            open_backend("sklearn_tree", wrong, bundle, threads=1)
    # kinds the registry does not know, including a module path: never imported, never called
    for kind in ("os.system", "mlops_factory.backends.sklearn_backend:make_sklearn_backend", "pickle", ""):
        with pytest.raises(UnknownBackend):
            open_backend("sklearn_tree", record(kind, "x", "1", "skops"), bundle, threads=1)
    # onnxruntime in a sklearn family needs a measured model name: refused, and a PredictorLoadError
    onnx = record("onnxruntime", "onnxruntime", "1.23.2", "onnx")
    with pytest.raises(reg.ModelRequired):
        open_backend("sklearn_tree", onnx, bundle, threads=1)
    # a registered kind that this family's loader does not serve (or whose implementation is not installed)
    # is refused, with no fallback (V03 later implemented onnxruntime for the DL families, so the exact
    # error type depends on what is installed: any of these refusals is correct, a silent load is not)
    mbundle, _n = matrix_bundle(tmp_path)
    with pytest.raises((BackendUnavailable, PredictorLoadError, UnknownBackend)):
        open_backend("recommendation_matrix", onnx, mbundle, threads=1)
    # a kind the registry allows for the family but the case did not list
    with pytest.raises(PredictorLoadError, match="does not serve"):
        open_backend("sklearn_tree", good, bundle, threads=1, allowed_kinds=frozenset({"numpy"}))
    # an unknown family
    with pytest.raises(UnknownBackend):
        open_backend("no_such_family", good, bundle, threads=1)
    # a kind not allowed for the family (a matrix backend cannot serve a tree family)
    with pytest.raises(UnknownBackend):
        open_backend("sklearn_tree", record("numpy", "numpy", np.__version__, "npz"), bundle, threads=1)


def test_legacy_record_is_exact_or_absent() -> None:
    assert check_legacy_record(None) is True
    exact = record(LEGACY_INFO.kind, LEGACY_INFO.library, LEGACY_INFO.version, LEGACY_INFO.format)
    assert check_legacy_record(exact) is True
    for field in ("library", "version"):
        wrong = record(LEGACY_INFO.kind, LEGACY_INFO.library, LEGACY_INFO.version, LEGACY_INFO.format)
        setattr(wrong, field, "other")
        with pytest.raises(BackendMismatch):
            check_legacy_record(wrong)
    assert check_legacy_record(record("sklearn", "scikit-learn", "1", "skops")) is False


def test_the_module_table_is_closed_and_names_only_this_package() -> None:
    assert set(mb._MODULES) == {"sklearn", "xgboost", "lightgbm", "numpy"}
    assert all(m.startswith("mlops_factory.backends.") for m in mb._MODULES.values())
    assert set(mb._MODULES) <= reg.BACKEND_KINDS


def test_bundle_reader_refuses_missing_duplicate_substituted_and_linked_files(tmp_path: Path) -> None:
    data = b"hello"
    bundle = write_bundle(tmp_path, "model/model.skops", data)
    assert read_bundle_model(bundle, (".skops",)).data == data
    with pytest.raises(PredictorLoadError):  # no such artifact
        read_bundle_model(bundle, (".npz",))
    target = bundle / "artifacts" / "model" / "model.skops"
    target.write_bytes(b"other")  # same name, different bytes: the recorded digest decides
    with pytest.raises(PredictorLoadError, match="digest"):
        read_bundle_model(bundle, (".skops",))
    # a symlink is never followed
    real = tmp_path / "real.bin"
    real.write_bytes(data)
    target.unlink()
    target.symlink_to(real)
    with pytest.raises(PredictorLoadError):
        read_bundle_model(bundle, (".skops",))
    # two candidates for one model: ambiguous
    doc = json.loads((bundle / "candidate.json").read_text())
    doc["artifacts"].append({**doc["artifacts"][0], "path": "model/model.npz"})
    (bundle / "candidate.json").write_text(json.dumps(doc))
    with pytest.raises(PredictorLoadError, match="exactly one"):
        read_bundle_model(bundle, (".skops", ".npz"))
    # a candidate.json that is not a document
    (bundle / "candidate.json").write_text("[1, 2")
    with pytest.raises(PredictorLoadError):
        read_bundle_model(bundle, (".skops",))


def test_sklearn_backend_refuses_types_the_candidate_does_not_list_and_garbage(tmp_path: Path) -> None:
    ver = importlib.metadata.version("scikit-learn")
    rec = record("sklearn", "scikit-learn", ver, "skops")
    unlisted, _ = hgb_bundle(tmp_path, trusted=())  # the archive needs TreePredictor; the record lists none
    with pytest.raises(PredictorLoadError, match="allowlist"):
        open_backend("sklearn_tree", rec, unlisted, threads=1)
    garbage = write_bundle(tmp_path, "model/model.skops", b"\x80\x04not skops at all")  # a pickle header
    with pytest.raises(PredictorLoadError):
        open_backend("sklearn_tree", rec, garbage, threads=1)


def test_matrix_backend_rejects_malformed_batches(tmp_path: Path) -> None:
    bundle, n = matrix_bundle(tmp_path)
    backend = open_backend(
        "recommendation_matrix", record("numpy", "numpy", np.__version__, "npz"), bundle, threads=1
    )
    good = np.zeros((2, n))
    good[0, [1, 4]] = [0.7, 1.2]
    first = backend.predict(good)
    assert first.shape == (2, n) and first.dtype == np.float64
    assert np.array_equal(backend.predict(good[:1]), first[:1])  # a row does not depend on the batch
    for bad in (
        np.zeros((2, n + 1)),
        np.zeros(n),
        np.full((1, n), np.nan),
        -np.ones((1, n)),
        np.ones((1, n), dtype=int),
    ):
        with pytest.raises(ValueError):
            backend.predict(bad)
    before = good.copy()
    backend.predict(good)
    assert np.array_equal(good, before)  # the input is not mutated


# --------------------------------------------------------------------------------------------------
# boosters, always in a fresh interpreter

BOOSTER_PRELUDE = """
import json, os, sys, tempfile, time
from pathlib import Path
import mlops_factory.tabular as t          # boosters first: the M01 rule
import numpy as np
from mlops_factory.backends import registry as reg
from mlops_factory.backends.matrix_backend import open_backend
from mlops_factory.canonical import digest_bytes
from mlops_factory.interfaces.predictor import PredictorLoadError

rng = np.random.default_rng(1)
X = rng.normal(size=(2000, 8))
y = (X[:, 0] + X[:, 1] ** 2 + 0.3 * rng.normal(size=2000) > 1.0).astype(int)
WORK = Path(tempfile.mkdtemp())

def bundle(rel, data, trusted=()):
    root = WORK / f"b{len(list(WORK.iterdir()))}"
    f = root / "artifacts" / rel
    f.parent.mkdir(parents=True)
    f.write_bytes(data)
    (root / "candidate.json").write_text(json.dumps({"model_id": "m", "artifacts": [
        {"path": rel, "digest": digest_bytes(data), "loader": "json", "trusted_types": list(trusted)}]}))
    return root

def fitted(lib, suffix=None):
    cls = t.XGBoostParams if lib == "xgboost" else t.LightGBMParams
    model = t.fit(cls(n_estimators=20, seed=0, n_jobs=1), X, y, profile="lite")
    suffix = suffix or (".ubj" if lib == "xgboost" else ".txt")
    p = WORK / f"m{suffix}"
    t.save_model(model, p)
    return model, suffix, p.read_bytes()

def rec(lib, fmt):
    import importlib.metadata as md
    return type("R", (), dict(kind=lib, library=lib, version=md.version(lib), format=fmt))()

FORMAT = {".ubj": "ubjson", ".json": "json", ".txt": "lightgbm_text"}
"""


def test_booster_factories_are_installed_guarded_and_report_the_imported_library() -> None:
    proc = run_child(
        BOOSTER_PRELUDE
        + """
import importlib.metadata as md
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend
out = {"installed": sorted(reg.installed_kinds())}
for lib, suffixes in (("xgboost", (".ubj", ".json")), ("lightgbm", (".txt",))):
    for suffix in suffixes:
        model, suffix, data = fitted(lib, suffix)
        b = bundle(f"model/model{suffix}", data)
        backend = open_backend(lib, rec(lib, FORMAT[suffix]), b, threads=2)
        i = backend.info
        direct = t.predict(model, X, profile="lite", n_jobs=1)
        got = backend.predict(X)
        out[f"{lib}{suffix}"] = {
            "guarded": isinstance(backend, reg.GuardedBackend),
            "kind": i.kind, "library": i.library, "version": i.version,
            "format": i.format, "threads": i.threads,
            "metadata_version": md.version(lib),
            "module_version": sys.modules[lib].__version__,
            "equals_tabular_predict": bool(np.array_equal(got, direct)),
            "digest_equal": t.prediction_digest(got) == t.prediction_digest(direct),
            "dtype": str(got.dtype), "shape": list(got.shape),
        }
print(json.dumps(out))
"""
    )
    out = child_json(proc)
    assert {"xgboost", "lightgbm", "sklearn", "numpy"} <= set(out["installed"]) or {
        "xgboost",
        "lightgbm",
    } <= set(out["installed"])
    for name, fmt in (("xgboost.ubj", "ubjson"), ("xgboost.json", "json"), ("lightgbm.txt", "lightgbm_text")):
        got = out[name]
        lib = name.split(".")[0]
        assert got["guarded"] is True
        assert (got["kind"], got["library"], got["format"]) == (lib, lib, fmt)
        assert got["version"] == got["metadata_version"] == got["module_version"]
        assert got["threads"] == 2
        assert got["equals_tabular_predict"] and got["digest_equal"]  # bit-identical to the M01 API
        assert got["dtype"] == "float64" and got["shape"] == [2000]


def test_booster_thread_limit_reaches_the_library() -> None:
    proc = run_child(
        BOOSTER_PRELUDE
        + """
out = {}
model, suffix, data = fitted("xgboost")
import mlops_factory.backends.xgboost_backend  # noqa
backend = reg.create_backend("xgboost", rec("xgboost", "ubjson"))
backend.load(bundle("model/model.ubj", data), threads=2)
cfg = json.loads(backend._inner._model.save_config())
out["xgboost_nthread"] = cfg["learner"]["generic_param"]["nthread"]

model, suffix, data = fitted("lightgbm")
import mlops_factory.backends.lightgbm_backend  # noqa
lb = reg.create_backend("lightgbm", rec("lightgbm", "lightgbm_text"))
lb.load(bundle("model/model.txt", data), threads=2)
seen = []
inner = lb._inner._model
real = inner.predict
inner.predict = lambda *a, **k: (seen.append(k.get("num_threads")), real(*a, **k))[1]
lb.predict(X[:5]); lb.predict(X[:7])
out["lightgbm_num_threads"] = seen

# a request above every profile is refused for both
refused = []
for lib in ("xgboost", "lightgbm"):
    m, s, d = fitted(lib)
    b = reg.create_backend(lib, rec(lib, FORMAT[s]))
    try:
        b.load(bundle(f"model/model{s}", d), threads=3)
        refused.append(False)
    except Exception as e:
        refused.append(type(e).__name__)
out["refused"] = refused
print(json.dumps(out))
"""
    )
    out = child_json(proc)
    assert str(out["xgboost_nthread"]) == "2"
    assert out["lightgbm_num_threads"] == [2, 2]
    assert out["refused"] == ["PredictorLoadError", "PredictorLoadError"]


def test_guard_process_runs_at_load_warmup_and_predict() -> None:
    proc = run_child(
        BOOSTER_PRELUDE
        + """
import types
import mlops_factory.backends.xgboost_backend as xb
import mlops_factory.backends.lightgbm_backend as lbm
out = {}
for lib, cls in (("xgboost", xb.XGBoostBackend), ("lightgbm", lbm.LightGBMBackend)):
    model, suffix, data = fitted(lib)
    b = bundle(f"model/model{suffix}", data)
    backend = cls()                      # used directly, without create_backend's wrapper
    backend.load(b, threads=1)
    backend.warmup(); backend.predict(X[:3])
    sys.modules["torch"] = types.ModuleType("torch")   # torch is imported AFTER the backend was created
    res = {}
    for step, call in (("warmup", lambda: backend.warmup()), ("predict", lambda: backend.predict(X[:3])),
                       ("load", lambda: cls().load(b, threads=1))):
        try:
            call(); res[step] = "no refusal"
        except reg.BackendUnavailable:
            res[step] = "refused"
    # the registry's wrapper refuses too, and creation itself is refused in this process
    try:
        reg.create_backend(lib, rec(lib, FORMAT[suffix])); res["create"] = "no refusal"
    except reg.BackendUnavailable:
        res["create"] = "refused"
    del sys.modules["torch"]
    backend.predict(X[:3])               # torch gone: it works again, nothing was left poisoned
    res["recovers"] = True
    out[lib] = res
print(json.dumps(out))
"""
    )
    out = child_json(proc)
    for lib in ("xgboost", "lightgbm"):
        assert out[lib] == {
            "warmup": "refused",
            "predict": "refused",
            "load": "refused",
            "create": "refused",
            "recovers": True,
        }


def test_guard_is_called_by_each_method_not_only_by_the_wrapper() -> None:
    """Static pin: every public step of each booster backend calls guard_process (a backend created
    directly must refuse a torch-first process too)."""
    import ast

    for name, cls in (("xgboost_backend", "XGBoostBackend"), ("lightgbm_backend", "LightGBMBackend")):
        tree = ast.parse((ROOT / "src" / "mlops_factory" / "backends" / f"{name}.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        for method in ("load", "warmup", "predict"):
            fn = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == method)
            first = fn.body[0]
            assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
            assert getattr(first.value.func, "id", "") == "guard_process", (cls, method)


needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch (vision/nlp group) is installed on arm64 only"
)


@needs_torch
def test_a_torch_first_process_is_refused_cleanly_not_crashed() -> None:
    proc = run_child(
        """
import json, sys
import torch   # the dangerous order: torch before any booster
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend
from mlops_factory.backends import registry as reg
out = {}
for lib, fmt in (("xgboost", "ubjson"), ("lightgbm", "lightgbm_text")):
    r = type("R", (), dict(kind=lib, library=lib, version="1", format=fmt))()
    try:
        reg.create_backend(lib, r); out[lib] = "no refusal"
    except reg.BackendUnavailable as e:
        out[lib] = "refused"
print(json.dumps(out))
"""
    )
    assert child_json(proc) == {"xgboost": "refused", "lightgbm": "refused"}


@needs_torch
def test_open_backend_in_a_torch_first_process_is_a_predictor_load_error(tmp_path: Path) -> None:
    proc = run_child(
        BOOSTER_PRELUDE.replace(
            "import mlops_factory.tabular as t          # boosters first: the M01 rule", "import torch"
        ).replace("rng = np.random", "import mlops_factory.tabular as t\nrng = np.random")
        + """
data = b"{}"
b = bundle("model/model.ubj", data)
try:
    open_backend("xgboost", rec("xgboost", "ubjson"), b, threads=1)
    print(json.dumps({"r": "loaded"}))
except Exception as e:
    print(json.dumps({"r": type(e).__name__, "is_load_error": isinstance(e, PredictorLoadError)}))
"""
    )
    out = child_json(proc)
    assert out == {"r": "BackendUnavailable", "is_load_error": True}


def test_booster_backends_refuse_foreign_and_damaged_files() -> None:
    proc = run_child(
        BOOSTER_PRELUDE
        + """
import pickle, gzip
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend
out = {}
model, suffix, data = fitted("xgboost")
cases = {
    "pickle_as_ubj": ("xgboost", ".ubj", pickle.dumps({"a": 1})),
    "gzip_as_json": ("xgboost", ".json", gzip.compress(b"{}")),
    "truncated_ubj": ("xgboost", ".ubj", data[: len(data) // 2]),
    "empty_txt": ("lightgbm", ".txt", b""),
    "text_as_ubj": ("xgboost", ".ubj", b"tree\\nversion=v4\\n"),
    "xgb_file_for_lightgbm": ("lightgbm", ".txt", data),
}
for name, (lib, sfx, blob) in cases.items():
    b = bundle(f"model/model{sfx}", blob)           # the digest matches: only the FORMAT can refuse it
    try:
        open_backend(lib, rec(lib, FORMAT[sfx]), b, threads=1)
        out[name] = "loaded"
    except Exception as e:
        out[name] = type(e).__name__ + ":" + str(isinstance(e, PredictorLoadError))
# a model file whose bytes differ from the candidate's recorded digest
b = bundle("model/model.ubj", data)
(b / "artifacts" / "model" / "model.ubj").write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
try:
    open_backend("xgboost", rec("xgboost", "ubjson"), b, threads=1); out["digest"] = "loaded"
except Exception as e:
    out["digest"] = type(e).__name__
# wrong format recorded for the file that was loaded
b = bundle("model/model.ubj", data)
try:
    open_backend("xgboost", rec("xgboost", "json"), b, threads=1); out["format"] = "loaded"
except Exception as e:
    out["format"] = type(e).__name__
print(json.dumps(out))
"""
    )
    out = child_json(proc)
    for name in (
        "pickle_as_ubj",
        "gzip_as_json",
        "truncated_ubj",
        "empty_txt",
        "text_as_ubj",
        "xgb_file_for_lightgbm",
    ):
        assert out[name].endswith(":True"), (name, out[name])  # refused as a PredictorLoadError
    assert out["digest"] == "PredictorLoadError"
    assert out["format"] == "BackendMismatch"


# --------------------------------------------------------------------------------------------------
# numeric range: the backends refuse exactly what `tabular.predict` refuses

RANGE_CHILD = (
    BOOSTER_PRELUDE
    + """
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend

def outcome(fn):
    try:
        return ["ok", t.prediction_digest(fn())]
    except Exception as e:
        return ["raised", type(e).__name__]

def with_value(v):
    a = X[:6].copy(); a[2, 3] = v
    return a

CASES = {"finite": X[:6], "1e300": with_value(1e300), "-1e300": with_value(-1e300),
         "3.0e38": with_value(3.0e38), "3.5e38": with_value(3.5e38), "inf": with_value(np.inf),
         "-inf": with_value(-np.inf), "nan": with_value(np.nan)}
out = {}
for lib in ("xgboost", "lightgbm"):
    model, suffix, data = fitted(lib)
    backend = open_backend(lib, rec(lib, FORMAT[suffix]), bundle(f"model/model{suffix}", data), threads=1)
    res = {}
    for name, arr in CASES.items():
        ref = outcome(lambda: t.predict(model, arr, profile="lite", n_jobs=1))
        got = outcome(lambda: backend.predict(arr))
        res[name] = {"ref": ref, "got": got}
    out[lib] = res
print(json.dumps(out))
"""
)


@pytest.fixture(scope="module")
def range_results() -> dict[str, Any]:
    result: dict[str, Any] = child_json(run_child(RANGE_CHILD))
    return result


@pytest.mark.parametrize("lib", ["xgboost", "lightgbm"])
def test_booster_backends_accept_and_refuse_exactly_what_tabular_predict_does(
    lib: str, range_results: dict[str, Any]
) -> None:
    for name, got in range_results[lib].items():
        assert got["ref"][0] == got["got"][0], (lib, name, got)  # the same refusal, not a different answer
        if got["ref"][0] == "ok":
            assert got["ref"][1] == got["got"][1], (lib, name)  # and bit-identical when both answer
    assert range_results[lib]["finite"]["got"][0] == "ok" and range_results[lib]["nan"]["got"][0] == "ok"
    for bad in ("inf", "-inf"):
        assert range_results[lib][bad]["got"][0] == "raised"


def test_xgboost_refuses_a_finite_value_beyond_float32_like_tabular_predict(
    range_results: dict[str, Any],
) -> None:
    # the library works in float32: 1e300 would silently become inf inside the booster
    for name in ("1e300", "-1e300", "3.5e38"):
        assert range_results["xgboost"][name]["ref"][0] == "raised"
        assert range_results["xgboost"][name]["got"][0] == "raised"
    assert range_results["xgboost"]["3.0e38"]["got"][0] == "ok"  # inside the float32 range


# --------------------------------------------------------------------------------------------------
# model shape against what the case needs


def sk_bundle(root: Path, kind: str, width: int = 4) -> Path:
    import pandas as pd
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        IsolationForest,
    )

    from mlops_factory.skops_io import skops_io

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, width))
    y = (x[:, 0] > 0).astype(int)
    frame = pd.DataFrame(x, columns=[f"c{i}" for i in range(width)])
    if kind == "classifier":
        model: Any = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(frame, y)
    elif kind == "regressor":
        model = HistGradientBoostingRegressor(max_iter=10, random_state=0).fit(frame, x[:, 0])
    else:
        model = IsolationForest(n_estimators=10, random_state=0).fit(frame)
    sio = skops_io()
    data = sio.dumps(model)
    return write_bundle(
        root, "model/model.skops", data, trusted=tuple(sorted(set(sio.get_untrusted_types(data=data))))
    )


SK_REC = record("sklearn", "scikit-learn", importlib.metadata.version("scikit-learn"), "skops")


@pytest.mark.parametrize(
    ("kind", "serves"),
    [("classifier", PROBABILITY), ("regressor", REGRESSION), ("isolation_forest", OUTLIER_SCORE)],
)
def test_the_sklearn_backend_refuses_a_model_of_another_output_kind(
    kind: str, serves: str, tmp_path: Path
) -> None:
    bundle = sk_bundle(tmp_path, kind)
    open_backend("sklearn_tree", SK_REC, bundle, threads=1, expect=ModelExpectation(serves, 4))  # control
    for needs in {PROBABILITY, REGRESSION, OUTLIER_SCORE} - {serves}:
        with pytest.raises(ModelShapeMismatch, match="output_kind_mismatch") as err:
            open_backend("sklearn_tree", SK_REC, bundle, threads=1, expect=ModelExpectation(needs, 4))
        assert err.value.reason == "output_kind_mismatch" and isinstance(err.value, PredictorLoadError)
    with pytest.raises(ModelShapeMismatch, match="feature_count_mismatch") as err:
        open_backend("sklearn_tree", SK_REC, bundle, threads=1, expect=ModelExpectation(serves, 5))
    assert err.value.reason == "feature_count_mismatch"


def test_the_numpy_backend_reports_a_matrix_shape(tmp_path: Path) -> None:
    bundle, n = matrix_bundle(tmp_path)
    rec = record("numpy", "numpy", np.__version__, "npz")
    open_backend("recommendation_matrix", rec, bundle, threads=1, expect=ModelExpectation(MATRIX_SCORES))
    with pytest.raises(ModelShapeMismatch, match="output_kind_mismatch"):
        open_backend("recommendation_matrix", rec, bundle, threads=1, expect=ModelExpectation(PROBABILITY))
    with pytest.raises(ModelShapeMismatch, match="feature_count_mismatch"):
        open_backend(
            "recommendation_matrix", rec, bundle, threads=1, expect=ModelExpectation(MATRIX_SCORES, n + 1)
        )


SHAPE_CHILD = (
    BOOSTER_PRELUDE
    + """
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend
from mlops_factory.backends.matrix_backend import ModelExpectation, ModelShapeMismatch

def fit_one(lib, objective, width):
    cls = t.XGBoostParams if lib == "xgboost" else t.LightGBMParams
    Xw = X[:, :width]
    yy = y if objective == "binary" else Xw[:, 0] * 2.0
    model = t.fit(cls(objective=objective, n_estimators=10, seed=0, n_jobs=1), Xw, yy, profile="lite")
    sfx = ".ubj" if lib == "xgboost" else ".txt"
    p = WORK / f"s{len(list(WORK.iterdir()))}{sfx}"
    t.save_model(model, p)
    return bundle(f"model/model{sfx}", p.read_bytes()), sfx

def attempt(lib, objective, width, needs, n):
    b, sfx = fit_one(lib, objective, width)
    try:
        open_backend(lib, rec(lib, FORMAT[sfx]), b, threads=1, expect=ModelExpectation(needs, n))
        return "ok"
    except ModelShapeMismatch as e:
        return e.reason

out = {}
for lib in ("xgboost", "lightgbm"):
    out[lib] = {
        "binary_as_probability": attempt(lib, "binary", 8, "probability", 8),
        "binary_as_regression": attempt(lib, "binary", 8, "regression", 8),
        "regression_as_regression": attempt(lib, "regression", 8, "regression", 8),
        "regression_as_probability": attempt(lib, "regression", 8, "probability", 8),
        "wrong_width": attempt(lib, "binary", 5, "probability", 8),
        "wrong_width_regression": attempt(lib, "regression", 8, "regression", 9),
    }
print(json.dumps(out))
"""
)


def test_booster_backends_refuse_a_model_of_another_output_kind_or_width() -> None:
    out = child_json(run_child(SHAPE_CHILD))
    for lib in ("xgboost", "lightgbm"):
        assert out[lib] == {
            "binary_as_probability": "ok",
            "binary_as_regression": "output_kind_mismatch",
            "regression_as_regression": "ok",
            "regression_as_probability": "output_kind_mismatch",
            "wrong_width": "feature_count_mismatch",
            "wrong_width_regression": "feature_count_mismatch",
        }, lib


# --------------------------------------------------------------------------------------------------
# the numpy backend reads the model once


def test_the_numpy_backend_builds_the_ranker_from_the_one_verified_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.backends import numpy_backend as nb

    bundle, n = matrix_bundle(tmp_path)
    other, other_n = matrix_bundle(tmp_path, 15)
    swap = (other / "artifacts" / "model" / "model.npz").read_bytes()
    target = bundle / "artifacts" / "model" / "model.npz"
    reads: list[str] = []
    real = mb._read_regular

    def read_then_swap(path: Path, max_bytes: int) -> bytes:
        data = real(path, max_bytes)
        reads.append(path.name)
        target.write_bytes(swap)  # a same-UID swap right after the verified read
        return data

    loaded: list[Any] = []
    real_load = nb.load_ranker
    monkeypatch.setattr(mb, "_read_regular", read_then_swap)
    monkeypatch.setattr(nb, "load_ranker", lambda mid, src: (loaded.append(src), real_load(mid, src))[1])
    rec = record("numpy", "numpy", np.__version__, "npz")
    backend = open_backend("recommendation_matrix", rec, bundle, threads=1)
    assert reads == ["model.npz"]  # the path was opened once
    assert not isinstance(loaded[0], Path)  # and parsed from memory, not re-read by path
    assert (
        nb.ranker_of(backend).catalog.size == n != other_n
    )  # the ranker is the verified model, not the swap
    assert backend.predict(np.zeros((1, n))).shape == (1, n)


# --------------------------------------------------------------------------------------------------
# V02-S3: RSS and warm-up inside the profile; real thread use; predict does not block the event loop

S3_CHILD = (
    BOOSTER_PRELUDE
    + """
import asyncio, gc, threading
import psutil
import pandas as pd
import mlops_factory.backends.xgboost_backend, mlops_factory.backends.lightgbm_backend
from mlops_factory.serving.app import _spawn, DEFAULT_WARMUP_TIMEOUT_S
from sklearn.ensemble import HistGradientBoostingClassifier
from mlops_factory.skops_io import skops_io

BIG = np.tile(X, (50, 1))        # 100k rows: one call is long enough to matter, short enough to interleave

def hgb():
    names = [f"f{i}" for i in range(8)]
    model = HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(pd.DataFrame(X, columns=names), y)
    sio = skops_io(); data = sio.dumps(model)
    types = tuple(sorted(set(sio.get_untrusted_types(data=data))))
    return data, types

async def heartbeat(stop, gaps):
    loop = asyncio.get_running_loop()
    last = loop.time()
    while not stop[0]:
        await asyncio.sleep(0.01)
        now = loop.time(); gaps.append(now - last); last = now

async def baseline(seconds):
    stop, gaps = [False], []
    task = asyncio.create_task(heartbeat(stop, gaps))
    await asyncio.sleep(seconds)
    stop[0] = True; await task
    return gaps

async def under_predict(backend):
    loop = asyncio.get_running_loop()
    stop, gaps = [False], []
    task = asyncio.create_task(heartbeat(stop, gaps))
    await asyncio.sleep(0.05)
    del gaps[:]
    seen = set()
    def work():
        seen.add(threading.get_ident())
        t0 = time.perf_counter(); calls = 0
        while time.perf_counter() - t0 < 0.8:
            backend.predict(BIG); calls += 1
        return time.perf_counter() - t0, calls
    elapsed, calls = await _spawn(loop, work)   # one daemon thread per request, as the serving worker does
    stop[0] = True; await task
    return elapsed, calls, gaps, seen

def measure_cpu_per_wall(backend, seconds=0.7):
    backend.predict(BIG)
    c0, w0 = time.process_time(), time.perf_counter()
    while time.perf_counter() - w0 < seconds:
        backend.predict(BIG)
    return (time.process_time() - c0) / (time.perf_counter() - w0)

out = {"warmup_timeout": DEFAULT_WARMUP_TIMEOUT_S, "torch": "torch" in sys.modules,
       "loop_thread": threading.get_ident()}
import importlib.metadata as md
m, s, d = fitted("xgboost")
xb = (bundle("model/model.ubj", d), rec("xgboost", "ubjson"), "xgboost")
m, s, d = fitted("lightgbm")
lb = (bundle("model/model.txt", d), rec("lightgbm", "lightgbm_text"), "lightgbm")
data, types = hgb()
skl = type("R", (), dict(kind="sklearn", library="scikit-learn", version=md.version("scikit-learn"),
                         format="skops"))()
sb = (bundle("model/model.skops", data, types), skl, "sklearn_tree")
specs = [("xgboost", *xb), ("lightgbm", *lb), ("sklearn", *sb)]
for name, b, r, family in specs:
    gc.collect()
    t0 = time.perf_counter()
    backend = open_backend(family, r, b, threads=2)       # load + warmup (open_backend warms up)
    load_and_warmup_s = time.perf_counter() - t0
    t1 = time.perf_counter(); backend.warmup(); warmup_s = time.perf_counter() - t1
    base = asyncio.run(baseline(0.6))
    elapsed, calls, gaps, seen = asyncio.run(under_predict(backend))
    res = dict(load_and_warmup_s=load_and_warmup_s, warmup_s=warmup_s,
               rss=psutil.Process().memory_info().rss, threads=backend.info.threads,
               baseline_mean=sum(base) / len(base), baseline_max=max(base),
               elapsed=elapsed, calls=calls, ticks=len(gaps), max_gap=max(gaps),
               predict_threads=sorted(seen))
    # the real thread use: CPU seconds per wall second of a predict loop (not what the backend reports)
    res["cpu_per_wall"] = measure_cpu_per_wall(backend)
    if name != "sklearn":
        one = open_backend(family, r, b, threads=1)
        res["cpu_per_wall_1"] = measure_cpu_per_wall(one)
    out[name] = res
print(json.dumps(out))
"""
)


@pytest.fixture(scope="module")
def s3() -> dict[str, Any]:
    result: dict[str, Any] = child_json(run_child(S3_CHILD, timeout=600))
    return result


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "sklearn"])
def test_s3_rss_warmup_and_threads_are_inside_the_profile(name: str, s3: dict[str, Any]) -> None:
    profile = get_profile("lite")  # the child ran with FACTORY_PROFILE=lite, OMP_NUM_THREADS=2
    assert profile.cpu_threads == 2
    got = s3[name]
    assert s3["torch"] is False
    assert (
        got["rss"] < profile.rss_target_gib * GIB
    )  # the whole child process is under lite's Factory RSS target
    assert got["warmup_s"] < s3["warmup_timeout"]  # the serving warm-up budget (DEFAULT_WARMUP_TIMEOUT_S)
    assert got["load_and_warmup_s"] < s3["warmup_timeout"]
    assert 1 <= got["threads"] <= profile.cpu_threads


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "sklearn"])
def test_s3_real_thread_use_stays_within_the_requested_count(name: str, s3: dict[str, Any]) -> None:
    """Measured, not reported: CPU seconds per wall second of a predict loop cannot exceed the number
    of threads the process was allowed (contention only lowers it, so only the upper bound is asserted)."""
    got = s3[name]
    allowed = 1 if name == "sklearn" else 2  # sklearn applies one OpenMP thread whatever the profile allows
    assert got["cpu_per_wall"] <= allowed + 0.6, got
    if name != "sklearn":
        assert got["cpu_per_wall_1"] <= 1 + 0.6, got  # a single-thread request really is single-threaded


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "sklearn"])
def test_s3_predict_does_not_block_the_asyncio_loop(name: str, s3: dict[str, Any]) -> None:
    """Load-insensitive: predict runs in a worker thread, not the loop's, and the loop kept ticking at a
    rate comparable to its own idle rate measured in the same process (no absolute machine speed)."""
    got = s3[name]
    assert got["elapsed"] >= 0.8 and got["calls"] >= 1  # predict really ran for the whole window
    assert got["predict_threads"] and s3["loop_thread"] not in got["predict_threads"]  # not on the loop
    expected_ticks = got["elapsed"] / got["baseline_mean"]  # ticks an idle loop completes in that window
    assert got["ticks"] >= max(5, 0.1 * expected_ticks), got  # a blocked loop completes about none
    assert got["max_gap"] < got["baseline_max"] + 0.75, got  # never starved for most of the window
