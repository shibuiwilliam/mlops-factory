"""M01-S2 (determinism, thread limit), M01-S3 (native formats only) and the real torch-order guard.

Every test that fits or loads a booster does it in a fresh interpreter (`python -I`): a pytest-xdist
worker may already have imported torch, and a booster used after torch crashes the process (SIGSEGV,
spike S2-35). The pytest process itself never fits a booster.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
import pickle
import pickletools
import random
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.tabular import formats

ROOT = Path(__file__).resolve().parents[2]

# Common to every child process: deterministic small data, no files outside the given directory.
PRELUDE = """
import json, sys, pathlib
import numpy as np
import mlops_factory.tabular as t

rng = np.random.default_rng(1)
X = rng.normal(size=(1500, 8))
y = (X[:, 0] + X[:, 1] ** 2 + 0.3 * rng.normal(size=1500) > 1.0).astype(int)
REG = X[:, 0] * 2.0 + X[:, 2] ** 2

def params(library, **kw):
    cls = t.XGBoostParams if library == "xgboost" else t.LightGBMParams
    return cls(n_estimators=25, **kw)
"""


def _run(code: str, *args: str, timeout: int = 240, env: dict[str, str] | None = None):
    full_env = {**os.environ, "OMP_NUM_THREADS": "2", "FACTORY_NO_NETWORK": "1", **(env or {})}
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(PRELUDE) + textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=full_env,
        check=False,
    )


def _json(proc: subprocess.CompletedProcess[str]) -> Any:
    assert proc.returncode == 0, f"rc={proc.returncode}\n{proc.stderr[-2000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


FIT_DIGEST = """
cfg = json.loads(sys.argv[1])
p = params(cfg["library"], seed=cfg["seed"], n_jobs=cfg["n_jobs"], subsample=0.8, **cfg.get("extra", {})) \\
    if cfg["library"] == "xgboost" else \\
    params(cfg["library"], seed=cfg["seed"], n_jobs=cfg["n_jobs"], bagging_fraction=0.8,
           feature_fraction=0.8, **cfg.get("extra", {}))
model = t.fit(p, X, y, profile="lite")
pred = t.predict(model, X, profile="lite", n_jobs=cfg["n_jobs"])
print(json.dumps({"digest": t.prediction_digest(pred), "n": int(pred.size)}))
"""


def _fit_digest(library: str, seed: int, n_jobs: int) -> str:
    cfg = json.dumps({"library": library, "seed": seed, "n_jobs": n_jobs})
    return str(_json(_run(FIT_DIGEST, cfg))["digest"])


# ------------------------------------------------------------------------------------------ S2


@pytest.mark.parametrize("library", ["xgboost", "lightgbm"])
def test_s2_same_seed_gives_identical_prediction_digest_across_fresh_processes(library: str) -> None:
    first = _fit_digest(library, seed=7, n_jobs=1)
    second = _fit_digest(library, seed=7, n_jobs=1)
    assert first == second
    # the digest is sensitive: another seed changes the bagged model, so equality above is not trivial
    assert _fit_digest(library, seed=8, n_jobs=1) != first
    # spike S2-29: the deterministic settings make the thread count irrelevant to the result
    assert _fit_digest(library, seed=7, n_jobs=2) == first


def test_s2_roundtrip_through_native_file_keeps_predictions_bit_identical(tmp_path: Path) -> None:
    code = """
out = {}
d = pathlib.Path(sys.argv[1])
for library, name in (("xgboost", "m.ubj"), ("xgboost", "m.json"), ("lightgbm", "m.txt")):
    model = t.fit(params(library, seed=3), X, y, profile="lite")
    before = t.predict(model, X, profile="lite")
    digest = t.save_model(model, d / name)
    after = t.predict(t.load_model(d / name, expected_digest=digest), X, profile="lite")
    out[name] = {"identical": bool(np.array_equal(before, after)), "digest": digest,
                 "same_as_model_digest": digest == t.model_digest(d / name)}
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    assert set(out) == {"m.ubj", "m.json", "m.txt"}
    for name, result in out.items():
        assert result["identical"] is True, name
        assert result["same_as_model_digest"] is True, name
        assert result["digest"].startswith("sha256:") and len(result["digest"]) == 71


def test_s2_threads_never_exceed_the_profile_limit() -> None:
    code = """
from mlops_factory.profiles import PROFILES
out = {}
for name, profile in PROFILES.items():
    limit = profile.cpu_threads
    row = {"limit": limit}
    for library in ("xgboost", "lightgbm"):
        over = params(library, n_jobs=limit + 1)
        try:
            t.fit(over, X[:50], y[:50], profile=name)
            row[library + "_fit_over"] = "ran"
        except t.TabularParamsError:
            row[library + "_fit_over"] = "refused"
        try:
            t.validate_within_profile(over, name)
            row[library + "_validate_over"] = "accepted"
        except t.TabularParamsError:
            row[library + "_validate_over"] = "refused"
        clamped = t.with_profile_threads(params(library, n_jobs=64), name)
        native = clamped.booster_params()
        used = native["nthread"] if library == "xgboost" else native["num_threads"]
        row[library + "_clamped_threads"] = used
        model = t.fit(clamped, X[:200], y[:200], profile=name)
        try:
            t.predict(model, X[:5], profile=name, n_jobs=limit + 1)
            row[library + "_predict_over"] = "ran"
        except t.TabularParamsError:
            row[library + "_predict_over"] = "refused"
    out[name] = row
print(json.dumps(out))
"""
    out = _json(_run(code))
    assert set(out) == {"lite", "standard", "extended"}
    for name, row in out.items():
        for library in ("xgboost", "lightgbm"):
            assert row[library + "_fit_over"] == "refused", (name, library)
            assert row[library + "_validate_over"] == "refused", (name, library)
            assert row[library + "_predict_over"] == "refused", (name, library)
            assert row[library + "_clamped_threads"] == row["limit"], (name, library)
            assert 1 <= row[library + "_clamped_threads"] <= row["limit"]


def test_s2_booster_native_params_carry_an_explicit_positive_thread_count() -> None:
    """LightGBM n_jobs=-1 ignores OMP_NUM_THREADS (spike): the count is always explicit and positive."""
    code = """
x = params("xgboost", n_jobs=2).booster_params()
l = params("lightgbm", n_jobs=2).booster_params()
print(json.dumps({"x": x["nthread"], "l": l["num_threads"], "l_det": l["deterministic"],
                  "l_row": l["force_row_wise"], "x_tree": x["tree_method"]}))
"""
    out = _json(_run(code))
    assert out == {"x": 2, "l": 2, "l_det": True, "l_row": True, "x_tree": "hist"}


def test_s2_params_refuse_unknown_unbounded_or_invalid_values() -> None:
    code = """
from pydantic import ValidationError
bad = {
    "xgboost": [
        {"booster": "gblinear"}, {"tree_method": "exact"}, {"max_bin": 10}, {"n_jobs": 0},
        {"n_jobs": -1}, {"n_estimators": 10**7}, {"learning_rate": 0.0}, {"learning_rate": 50},
        {"max_depth": 0}, {"max_depth": 100}, {"subsample": 0.0}, {"colsample_bytree": 1.5},
        {"reg_lambda": -1}, {"min_child_weight": 1e9}, {"seed": -1}, {"seed": 2**40},
        {"learning_rate": float("nan")}, {"reg_lambda": float("inf")},
        {"objective": "multiclass"}, {"objective": "regression", "scale_pos_weight": 2.0},
        {"scale_pos_weight": 0.0},
    ],
    "lightgbm": [
        {"boosting": "dart"}, {"deterministic": False}, {"force_row_wise": False},
        {"num_leaves": 1}, {"num_leaves": 10**6}, {"min_data_in_leaf": 0}, {"feature_fraction": 2.0},
        {"bagging_fraction": 0.0}, {"lambda_l2": -0.1}, {"n_jobs": -1}, {"num_threads": 4},
        {"objective": "regression", "scale_pos_weight": 3.0}, {"class_weight": "balanced"},
    ],
}
accepted = []
for library, cases in bad.items():
    cls = t.XGBoostParams if library == "xgboost" else t.LightGBMParams
    for case in cases:
        try:
            cls(**case)
            accepted.append([library, case])
        except ValidationError:
            pass
good = [t.XGBoostParams(scale_pos_weight=4.0, subsample=0.5), t.LightGBMParams(scale_pos_weight=4.0),
        t.XGBoostParams(objective="regression"), t.LightGBMParams(objective="regression")]
w = t.XGBoostParams(scale_pos_weight=4.0).booster_params()["scale_pos_weight"]
lw = t.LightGBMParams(scale_pos_weight=4.0).booster_params()["scale_pos_weight"]
print(json.dumps({"accepted_bad": accepted, "good": len(good), "w": w, "lw": lw}))
"""
    out = _json(_run(code))
    assert out["accepted_bad"] == []
    assert out["good"] == 4
    assert out["w"] == out["lw"] == 4.0


def test_s2_class_weight_changes_the_model_for_binary_objective() -> None:
    code = """
out = {}
for library in ("xgboost", "lightgbm"):
    plain = t.predict(t.fit(params(library), X, y, profile="lite"), X, profile="lite")
    heavy = t.fit(params(library, scale_pos_weight=5.0), X, y, profile="lite")
    weighted = t.predict(heavy, X, profile="lite")
    out[library] = bool(weighted.mean() > plain.mean())   # up-weighting positives raises the mean score
print(json.dumps(out))
"""
    assert _json(_run(code)) == {"xgboost": True, "lightgbm": True}


def test_s2_regression_objective_predicts_values_not_probabilities() -> None:
    code = """
out = {}
for library in ("xgboost", "lightgbm"):
    model = t.fit(params(library, objective="regression"), X, REG, profile="lite")
    pred = t.predict(model, X, profile="lite")
    out[library] = {"max": float(pred.max()), "mae": float(np.abs(pred - REG).mean()),
                    "base_mae": float(np.abs(REG - REG.mean()).mean())}
print(json.dumps(out))
"""
    out = _json(_run(code))
    for library, row in out.items():
        assert row["max"] > 1.5, library  # beyond the [0, 1] range of a probability
        assert row["mae"] < row["base_mae"], library  # it learned something


def test_s2_bad_inputs_are_refused_before_training() -> None:
    code = """
out = {}
def attempt(label, call):
    try:
        call(); out[label] = "ran"
    except ValueError as exc:
        out[label] = type(exc).__name__
p = params("xgboost")
attempt("labels_not_binary", lambda: t.fit(p, X, y + 1, profile="lite"))
attempt("inf_feature", lambda: t.fit(p, np.where(X > 100, X, np.inf), y, profile="lite"))
attempt("row_mismatch", lambda: t.fit(p, X, y[:10], profile="lite"))
attempt("empty", lambda: t.fit(p, X[:0], y[:0], profile="lite"))
model = t.fit(p, X, y, profile="lite")
attempt("wrong_columns", lambda: t.predict(model, X[:, :3], profile="lite"))
holes = t.predict(model, np.where(X > 2, np.nan, X), profile="lite")
out["nan_is_missing_value"] = bool(np.isfinite(holes).all())
print(json.dumps(out))
"""
    out = _json(_run(code))
    for label in ("labels_not_binary", "inf_feature", "row_mismatch", "empty", "wrong_columns"):
        assert out[label] == "ValueError", label
    assert out["nan_is_missing_value"] is True


# ------------------------------------------------------------------------------------------ S3


def _pickle_bytes(payload: object) -> bytes:
    return pickle.dumps(payload, protocol=4)


def _is_pickle_stream(data: bytes) -> bool:
    """True only if `data` is one complete pickle program (opcodes parse and end in STOP at the end)."""
    try:
        ops = list(pickletools.genops(data))
    except Exception:  # noqa: BLE001 - any parse error means: not a pickle
        return False
    return bool(ops) and ops[-1][0].name == "STOP" and ops[-1][2] + 1 == len(data)


def test_s3_written_files_are_native_formats_and_never_pickle(tmp_path: Path) -> None:
    code = """
import pickle
# make any pickle or joblib write during fit/save/load fail loudly
def _forbid(*a, **k):
    raise AssertionError("pickle was used")
for name in ("dump", "dumps", "Pickler", "load", "loads", "Unpickler"):
    setattr(pickle, name, _forbid)
try:
    import joblib
    joblib.dump = joblib.load = _forbid
except ImportError:
    pass
d = pathlib.Path(sys.argv[1])
for library, name in (("xgboost", "m.ubj"), ("xgboost", "m.json"), ("lightgbm", "m.txt")):
    model = t.fit(params(library), X, y, profile="lite")
    t.load_model(d / name, expected_digest=t.save_model(model, d / name))
print(json.dumps(sorted(p.name for p in d.iterdir())))
"""
    names = _json(_run(code, str(tmp_path)))
    assert names == ["m.json", "m.txt", "m.ubj"]  # no pickle/joblib/temporary file left behind
    for path in tmp_path.iterdir():
        data = path.read_bytes()
        assert not data.startswith(b"\x80"), path.name  # pickle protocol 2+ header
        assert not data.startswith((b"PK", b"\x93NUMPY", b"\x1f\x8b")), path.name
        assert not _is_pickle_stream(data), path.name
    assert _is_pickle_stream(_pickle_bytes({"a": 1}))  # the detector does detect a pickle
    assert (tmp_path / "m.txt").read_bytes().startswith(b"tree\nversion=")
    assert (tmp_path / "m.ubj").read_bytes().startswith(b"{")
    assert json.loads((tmp_path / "m.json").read_bytes())["learner"]


def _make_models(directory: Path) -> None:
    code = """
d = pathlib.Path(sys.argv[1])
for library, name in (("xgboost", "m.ubj"), ("xgboost", "m.json"), ("lightgbm", "m.txt")):
    t.save_model(t.fit(params(library), X, y, profile="lite"), d / name)
print("{}")
"""
    _json(_run(code, str(directory)))


LOAD_ALL = """
d = pathlib.Path(sys.argv[1])
out = {}
for path in sorted(d.iterdir()):
    kwargs = {}
    if path.name.startswith("small_"):
        kwargs["max_bytes"] = 100
    try:
        t.load_model(path, **kwargs)
        out[path.name] = "LOADED"
    except t.ModelFormatError as exc:
        out[path.name] = [exc.reason, isinstance(exc, __import__("mlops_factory.interfaces.predictor",
                          fromlist=["PredictorLoadError"]).PredictorLoadError)]
print(json.dumps(out))
"""


def test_s3_foreign_wrong_corrupt_and_oversized_files_are_refused(tmp_path: Path) -> None:
    good = tmp_path / "good"
    good.mkdir()
    _make_models(good)
    ubj, js, txt = (
        (good / "m.ubj").read_bytes(),
        (good / "m.json").read_bytes(),
        (good / "m.txt").read_bytes(),
    )

    marker = tmp_path / "executed"

    class Evil:
        def __reduce__(self) -> tuple[object, ...]:
            return (os.system, (f"touch {marker}",))

    evil = _pickle_bytes(Evil())
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as archive:
        archive.writestr("model", txt)

    cases: dict[str, bytes] = {
        "evil.pkl": evil,
        "evil.joblib": evil,
        "evil_as.ubj": evil,
        "evil_as.json": evil,
        "evil_as.txt": evil,
        "zipped.ubj": zip_buffer.getvalue(),
        "gzipped.txt": gzip.compress(txt),
        "numpy.json": b"\x93NUMPY\x01\x00" + b"x" * 64,
        "legacy_binary.ubj": b"binf" + b"\x00" * 64,
        "empty.ubj": b"",
        "empty.txt": b"",
        "lightgbm_in_ubj.ubj": txt,
        "xgboost_json_in_txt.txt": js,
        "xgboost_ubj_in_txt.txt": ubj,
        "html.json": b"<html></html>",
        "model.bin": txt,  # right content, unaccepted extension
        "model.zip": txt,
        "model.safetensors": txt,
        "model": txt,
        "truncated_10.ubj": ubj[: len(ubj) // 10],
        "truncated_50.ubj": ubj[: len(ubj) // 2],
        "truncated_99.ubj": ubj[:-3],
        "truncated_10.json": js[: len(js) // 10],
        "truncated_50.json": js[: len(js) // 2],
        "truncated_10.txt": txt[: len(txt) // 10],
        "truncated_50.txt": txt[: len(txt) // 2],
        "truncated_95.txt": txt[: int(len(txt) * 0.95)],
        "trailing_garbage.ubj": ubj + b"\x00",
        "json_no_learner.json": b'{"a": 1}',
        "json_not_an_object.json": b"{" + b"[" * 5000,
        "corrupt_mid.ubj": ubj[: len(ubj) // 2] + b"A" * 50 + ubj[len(ubj) // 2 + 50 :],
        "corrupt_mid.json": js[: len(js) // 2] + b"A" * 50 + js[len(js) // 2 + 50 :],
        "corrupt_mid.txt": txt[: len(txt) // 2] + b"A" * 50 + txt[len(txt) // 2 + 50 :],
        "nul.txt": txt + b"\x00",
        "small_valid.ubj": ubj,  # over a 100 byte limit
    }
    refused = tmp_path / "refused"
    refused.mkdir()
    for name, content in cases.items():
        (refused / name).write_bytes(content)
    with (refused / "huge.ubj").open("wb") as handle:
        handle.truncate(256 * 1024 * 1024 + 1)  # sparse: over the default limit without using disk
    os.symlink(good / "m.txt", refused / "link.txt")

    result = _json(_run(LOAD_ALL, str(refused)))
    assert set(result) == set(cases) | {"huge.ubj", "link.txt"}
    for name, outcome in result.items():
        assert outcome != "LOADED", f"{name} was accepted"
        _reason, is_load_error = outcome
        assert is_load_error is True, name  # PredictorLoadError, not a crash or a bare library error
    assert result["evil.pkl"][0] == "unsupported_extension"
    assert result["evil.joblib"][0] == "unsupported_extension"
    for name in ("evil_as.ubj", "evil_as.json", "evil_as.txt"):
        assert result[name][0] == "foreign_format"
    assert result["zipped.ubj"][0] == result["gzipped.txt"][0] == "foreign_format"
    assert result["huge.ubj"][0] == "too_large"
    assert result["small_valid.ubj"][0] == "too_large"
    assert result["link.txt"][0] == "not_regular_file"
    assert result["model.bin"][0] == result["model"][0] == "unsupported_extension"
    assert result["empty.ubj"][0] == "empty"
    assert result["lightgbm_in_ubj.ubj"][0] == "bad_magic"
    assert not marker.exists(), "loading executed code from a pickle"


def test_s3_valid_files_load_and_digest_pinning_refuses_a_swapped_file(tmp_path: Path) -> None:
    _make_models(tmp_path)
    code = """
d = pathlib.Path(sys.argv[1])
out = {}
for name in ("m.ubj", "m.json", "m.txt"):
    digest = t.model_digest(d / name)
    t.load_model(d / name, expected_digest=digest)
    other = "m.txt" if name != "m.txt" else "m.ubj"
    try:
        t.load_model(d / name, expected_digest=t.model_digest(d / other))
        out[name] = "accepted a different digest"
    except t.ModelFormatError as exc:
        out[name] = exc.reason
try:
    t.load_model(d / "absent.ubj")
except t.ModelFormatError as exc:
    out["absent"] = exc.reason
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    assert out == {
        "m.ubj": "digest_mismatch",
        "m.json": "digest_mismatch",
        "m.txt": "digest_mismatch",
        "absent": "missing",
    }


def test_s3_save_refuses_wrong_extension_and_leaves_nothing_behind(tmp_path: Path) -> None:
    code = """
d = pathlib.Path(sys.argv[1])
out = {}
xgb_model = t.fit(params("xgboost"), X, y, profile="lite")
lgb_model = t.fit(params("lightgbm"), X, y, profile="lite")
for label, model, name in (("pkl", xgb_model, "m.pkl"), ("joblib", lgb_model, "m.joblib"),
                           ("xgb_as_txt", xgb_model, "m.txt"), ("lgb_as_ubj", lgb_model, "m.ubj"),
                           ("bin", xgb_model, "m.bin")):
    try:
        t.save_model(model, d / name)
        out[label] = "saved"
    except t.ModelFormatError as exc:
        out[label] = exc.reason
try:
    t.save_model(object(), d / "m.ubj")
except TypeError:
    out["not_a_booster"] = "TypeError"
print(json.dumps({"out": out, "files": sorted(p.name for p in d.iterdir())}))
"""
    result = _json(_run(code, str(tmp_path)))
    assert result["files"] == []
    assert result["out"] == {
        "pkl": "unsupported_extension",
        "joblib": "unsupported_extension",
        "xgb_as_txt": "extension_library_mismatch",
        "lgb_as_ubj": "extension_library_mismatch",
        "bin": "unsupported_extension",
        "not_a_booster": "TypeError",
    }


# ------------------------------------------------------------------ review hardening (M01 follow-up)

LEGIT = """
d = pathlib.Path(sys.argv[1])
const = np.full(1500, 3.0)
const0 = np.zeros(1500, dtype=int)
specs = [
    ("b_xgb.ubj", "xgboost", dict(), y), ("b_xgb.json", "xgboost", dict(), y),
    ("b_lgb.txt", "lightgbm", dict(bagging_fraction=0.8), y),
    ("r_xgb.ubj", "xgboost", dict(objective="regression"), REG),
    ("r_xgb.json", "xgboost", dict(objective="regression"), REG),
    ("r_lgb.txt", "lightgbm", dict(objective="regression"), REG),
    ("s_xgb.ubj", "xgboost", dict(objective="regression"), const),
    ("s_xgb.json", "xgboost", dict(objective="regression"), const),
    ("s_lgb.txt", "lightgbm", dict(objective="regression"), const),
    ("s_lgb_bin.txt", "lightgbm", dict(), const0),
]
for name, library, extra, labels in specs:
    t.save_model(t.fit(params(library, **extra), X, labels, profile="lite"), d / name)
print("{}")
"""


@pytest.fixture(scope="module")
def legit(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """Legitimate files written by this package (children: never fit a booster in pytest itself)."""
    directory = tmp_path_factory.mktemp("legit")
    _json(_run(LEGIT, str(directory)))
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert len(files) == 10
    return files


def _validate(name: str, data: bytes) -> None:
    if name.endswith(".txt"):
        formats.validate_lightgbm(data)
    else:
        formats.validate_xgboost(Path(name).suffix, data)


def test_legitimate_files_pass_the_validators_including_single_leaf_trees(legit: dict[str, bytes]) -> None:
    for name, data in legit.items():
        _validate(name, data)  # single-leaf / single-node files are written by the libraries
    assert b"num_leaves=1\n" in legit["s_lgb.txt"] and b"num_leaves=1\n" in legit["s_lgb_bin.txt"]


def test_single_leaf_models_load_unpinned_and_pinned_and_predict_the_constant(tmp_path: Path) -> None:
    code = """
d = pathlib.Path(sys.argv[1])
out = {}
const = np.full(1500, 3.0)
for library, name, objective in (("xgboost", "s.ubj", "regression"), ("xgboost", "s.json", "regression"),
                                 ("lightgbm", "s.txt", "regression")):
    model = t.fit(params(library, objective=objective), X, const, profile="lite")
    digest = t.save_model(model, d / name)
    for loaded in (t.load_model(d / name), t.load_model(d / name, expected_digest=digest)):
        pred = t.predict(loaded, X, profile="lite")
        out[name] = float(np.abs(pred - 3.0).max())
model = t.fit(params("lightgbm"), X, np.zeros(1500, dtype=int), profile="lite")
t.save_model(model, d / "zero.txt")
out["zero"] = float(t.predict(t.load_model(d / "zero.txt"), X, profile="lite").max())
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    assert out["s.ubj"] < 0.5 and out["s.json"] < 0.5 and out["s.txt"] < 0.5
    assert out["zero"] < 0.01


def _xgb_doc(legit: dict[str, bytes], name: str = "b_xgb.json") -> dict[str, Any]:
    return json.loads(legit[name])  # type: ignore[no-any-return]


def _set(doc: dict[str, Any], path: list[Any], value: Any) -> bytes:
    target: Any = doc
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return json.dumps(doc).encode()


MODEL = ["learner", "gradient_booster", "model"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ([*MODEL, "trees", 0, "tree_param", "size_leaf_vector"], "3"),
        ([*MODEL, "trees", 0, "tree_param", "size_leaf_vector"], "-1"),
        ([*MODEL, "trees", 0, "tree_param", "size_leaf_vector"], "2147483648"),
        ([*MODEL, "trees", 0, "tree_param", "size_leaf_vector"], "0"),
        ([*MODEL, "trees", 0, "tree_param", "num_feature"], "0"),
        ([*MODEL, "trees", 0, "tree_param", "num_feature"], "999999999"),
        ([*MODEL, "trees", 0, "tree_param", "num_deleted"], "5"),
        ([*MODEL, "trees", 0, "tree_param", "num_deleted"], "-1"),
        ([*MODEL, "trees", 0, "tree_param", "extra"], "1"),
        ([*MODEL, "trees", 0, "id"], -5),
        ([*MODEL, "trees", 0, "id"], 99),
        ([*MODEL, "trees", 0, "extra"], []),
        ([*MODEL, "gbtree_model_param", "size_leaf_vector"], "5"),
        ([*MODEL, "gbtree_model_param", "num_parallel_tree"], "0"),
        ([*MODEL, "gbtree_model_param", "num_parallel_tree"], "7"),
        ([*MODEL, "gbtree_model_param", "num_parallel_tree"], "2147483647"),
        ([*MODEL, "cats"], {"enc": [1], "feature_segments": [], "sorted_idx": []}),
        ([*MODEL, "extra"], 1),
        (["learner", "learner_model_param", "num_class"], "3"),
        (["learner", "learner_model_param", "num_target"], "2"),
        (["learner", "learner_model_param", "boost_from_average"], "7"),
        (["learner", "learner_model_param", "num_feature"], "2147483647"),
        (["learner", "learner_model_param", "base_score"], "nan"),
        (["learner", "learner_model_param", "base_score"], "[1,2]"),
        (["learner", "learner_model_param", "extra"], "1"),
        (["learner", "objective", "name"], "multi:softprob"),
        (["learner", "objective", "name"], ["binary:logistic"]),
        (["learner", "objective", "name"], {"a": 1}),
        (["learner", "objective", "name"], None),
        (["learner", "objective", "reg_loss_param", "scale_pos_weight"], "-1"),
        (["learner", "objective", "extra"], 1),
        (["learner", "gradient_booster", "name"], "dart"),
        (["learner", "gradient_booster", "name"], ["gbtree"]),
        (["learner", "gradient_booster", "extra"], 1),
        (["learner", "attributes"], {"best_iteration": "3"}),
        (["learner", "feature_types"], ["c"] * 5),
        (["learner", "extra"], 1),
        (["version"], [2, 0, 0]),
        (["version"], [3, 4]),
        (["version"], "3.4.1"),
        (["extra"], 1),
    ],
)
def test_xgboost_validator_is_an_allowlist_and_only_raises_model_format_error(
    legit: dict[str, bytes], path: list[Any], value: Any
) -> None:
    data = _set(_xgb_doc(legit), path, value)
    with pytest.raises(formats.ModelFormatError):
        formats.validate_xgboost(".json", data)


def test_xgboost_values_that_crashed_the_native_loader_never_reach_it(
    legit: dict[str, bytes],
) -> None:
    """Reproduces the reviewer's segfault (size_leaf_vector) through the probe, then the gate."""
    code = """
import json
from mlops_factory.tabular import io
doc = json.loads(pathlib.Path(sys.argv[1]).read_bytes())
doc["learner"]["gradient_booster"]["model"]["trees"][0]["tree_param"]["size_leaf_vector"] = "3"
bad = json.dumps(doc).encode()
fake = io.VerifiedModelFile("xgboost", ".json", len(bad), "sha256:" + "0" * 64, bad)
out = {}
try:
    io.probe_in_child(fake)
    out["probe"] = "passed"
except t.ModelFormatError as exc:
    out["probe"] = exc.reason
try:
    io._check_bytes("xgboost", ".json", bad)
    out["gate"] = "passed"
except t.ModelFormatError as exc:
    out["gate"] = exc.reason
print(json.dumps(out))
"""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "legit.json"
        source.write_bytes(legit["b_xgb.json"])
        out = _json(_run(code, str(source)))
    assert out == {"probe": "native_probe_failed", "gate": "bad_structure"}


def _lgb(legit: dict[str, bytes], name: str = "b_lgb.txt") -> str:
    return legit[name].decode()


def _replace_line(text: str, prefix: str, new_line: str, *, count: int = 1) -> bytes:
    lines = text.split("\n")
    done = 0
    for i, line in enumerate(lines):
        if line.startswith(prefix) and done < count:
            lines[i] = new_line
            done += 1
    assert done == count, prefix
    return "\n".join(lines).encode()


@pytest.mark.parametrize(
    ("prefix", "line"),
    [
        ("objective=", "objective="),
        ("objective=", "objective=multiclass num_class:3"),
        ("objective=", "objective=lambdarank"),
        ("objective=", "objective=poisson"),
        ("objective=", "objective=custom"),
        ("objective=", "objective=none"),
        ("objective=", "objective=binary sigmoid:2"),
        ("objective=", "objective=regression_l1"),
        ("num_class=", "num_class=2147483647"),
        ("num_class=", "num_class=3"),
        ("num_class=", "num_class=0"),
        ("num_tree_per_iteration=", "num_tree_per_iteration=2"),
        ("num_tree_per_iteration=", "num_tree_per_iteration=0"),
        ("label_index=", "label_index=1"),
        ("max_feature_idx=", "max_feature_idx=2147483647"),
        ("max_feature_idx=", "max_feature_idx=-1"),
        ("max_feature_idx=", "max_feature_idx=3"),
        ("feature_names=", "feature_names=a b"),
        ("feature_names=", "feature_names="),
        ("feature_infos=", "feature_infos=none none"),
        ("version=", "version=v3"),
        ("version=", "version=v99"),
        ("tree_sizes=", "tree_sizes="),
        ("tree_sizes=", "tree_sizes=0"),
        ("tree_sizes=", "tree_sizes=-5"),
        ("tree_sizes=", "tree_sizes=999999999999"),
        ("tree_sizes=", "tree_sizes=1 2 3"),
        ("pandas_categorical:", "pandas_categorical:[[1]]"),
        ("[objective:", "[objective: multiclass]"),
        ("[num_class:", "[num_class: 3]"),
    ],
)
def test_lightgbm_header_is_an_allowlist(legit: dict[str, bytes], prefix: str, line: str) -> None:
    count = 1
    data = _replace_line(_lgb(legit), prefix, line, count=count)
    with pytest.raises(formats.ModelFormatError):
        formats.validate_lightgbm(data)


@pytest.mark.parametrize(
    "objective", ["", "multiclass num_class:3", "lambdarank", "poisson", "custom", "none", "cross_entropy"]
)
def test_lightgbm_unsupported_objective_is_refused_on_its_own(
    legit: dict[str, bytes], objective: str
) -> None:
    """Header AND parameters agree on an unsupported objective, so no consistency check can catch it."""
    text = _lgb(legit)
    lines = [
        f"objective={objective}" if line.startswith("objective=") else line
        for line in text.split("\n")
        if not line.startswith("[objective:")
    ]
    with pytest.raises(formats.ModelFormatError) as info:
        formats.validate_lightgbm("\n".join(lines).encode())
    assert info.value.reason == "unsupported_structure"


def test_validator_entry_points_convert_any_exception_into_model_format_error() -> None:
    raisers = [
        KeyError("split_feature"),
        TypeError("unhashable type: 'list'"),
        ValueError("bad"),
        IndexError("out"),
        RecursionError(),
        OverflowError(),
        AttributeError("x"),
        MemoryError(),
    ]
    for exc in raisers:

        def boom(exc: BaseException = exc) -> None:
            raise exc

        with pytest.raises(formats.ModelFormatError) as info:
            formats._guarded(boom, "test model")
        assert info.value.reason == "corrupt"
        assert type(exc).__name__ in info.value.detail


def test_lightgbm_unknown_header_key_and_extra_tree_key_are_refused(legit: dict[str, bytes]) -> None:
    text = _lgb(legit)
    with pytest.raises(formats.ModelFormatError):
        formats.validate_lightgbm(
            text.replace("label_index=0\n", "label_index=0\nboost_from_average=1\n").encode()
        )
    with pytest.raises(formats.ModelFormatError):
        formats.validate_lightgbm(text.replace("is_linear=0\n", "is_linear=0\nextra=1\n", 1).encode())


def test_lightgbm_cyclic_and_repeated_child_trees_are_refused_before_any_prediction(
    legit: dict[str, bytes], tmp_path: Path
) -> None:
    text = _lgb(legit)
    first = text.index("Tree=0\n")
    block_end = text.index("\n\n", first)
    block = text[first:block_end]
    fields = dict(line.split("=", 1) for line in block.split("\n")[1:])
    leaves = int(fields["num_leaves"])
    assert leaves >= 4
    left = [int(v) for v in fields["left_child"].split()]
    right = [int(v) for v in fields["right_child"].split()]
    leaf_slots = [
        (side, i) for side, arr in (("left", left), ("right", right)) for i, v in enumerate(arr) if v < 0
    ]

    def edit(**changes: list[int]) -> bytes:
        edited = block
        for key, values in changes.items():
            edited = edited.replace(f"{key}={fields[key]}", f"{key}=" + " ".join(map(str, values)))
        assert edited != block
        return (text[:first] + edited + text[block_end:]).encode()

    def with_(arr: list[int], index: int, value: int) -> list[int]:
        return [value if i == index else v for i, v in enumerate(arr)]

    (side_a, index_a), (side_b, index_b) = leaf_slots[0], leaf_slots[1]
    arrays = {"left": left, "right": right}
    duplicate = arrays[side_a][index_a]  # make a second slot point at the same leaf
    bundle = {
        "cycle_back_to_root": edit(left_child=with_(left, len(left) - 1, 0)),
        "self_loop": edit(right_child=with_(right, 0, 0)),
        "repeated_leaf": edit(**{f"{side_b}_child": with_(arrays[side_b], index_b, duplicate)}),
        "child_out_of_range": edit(right_child=with_(right, 0, leaves + 5)),
        "leaf_out_of_range": edit(**{f"{side_a}_child": with_(arrays[side_a], index_a, -(leaves + 5))}),
    }
    variants = bundle
    for data in bundle.values():
        with pytest.raises(formats.ModelFormatError):
            formats.validate_lightgbm(data)
    # the same files through the real loader: refused quickly, nothing hangs, nothing is predicted
    for label, data in bundle.items():
        (tmp_path / f"{label}.txt").write_bytes(data)
    code = """
import time
d = pathlib.Path(sys.argv[1])
out = {}
start = time.monotonic()
for path in sorted(d.glob("*.txt")):
    try:
        t.load_model(path)
        out[path.name] = "LOADED"
    except t.ModelFormatError as exc:
        out[path.name] = exc.reason
out["seconds"] = time.monotonic() - start
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path), timeout=60))
    assert out.pop("seconds") < 30
    assert set(out.values()) == {"corrupt"}
    assert len(out) == len(variants)


def test_lightgbm_tree_with_an_unreachable_cycle_of_internal_nodes_is_refused(
    legit: dict[str, bytes],
) -> None:
    """Every target is referenced once and in range, yet nodes 1.. form a ring the root never reaches."""
    text = _lgb(legit)
    first = text.index("Tree=0\n")
    block_end = text.index("\n\n", first)
    block = text[first:block_end]
    fields = dict(line.split("=", 1) for line in block.split("\n")[1:])
    leaves = int(fields["num_leaves"])
    assert leaves >= 4
    ring = list(range(1, leaves - 1))  # internal nodes 1 .. L-2
    left = [-1] + [ring[(i + 1) % len(ring)] for i in range(len(ring))]
    right = [-2] + [-(i + 3) for i in range(len(ring))]
    targets = [*left, *right]
    assert sorted(v for v in targets if v < 0) == [-v for v in range(leaves, 0, -1)]  # each leaf once
    assert sorted(v for v in targets if v >= 0) == ring  # each non-root internal node once
    edited = block.replace(f"left_child={fields['left_child']}", "left_child=" + " ".join(map(str, left)))
    edited = edited.replace(
        f"right_child={fields['right_child']}", "right_child=" + " ".join(map(str, right))
    )
    with pytest.raises(formats.ModelFormatError):
        formats.validate_lightgbm((text[:first] + edited + text[block_end:]).encode())


def test_lightgbm_tree_sizes_are_bounded_by_the_file(legit: dict[str, bytes]) -> None:
    text = _lgb(legit)
    sizes = next(line for line in text.split("\n") if line.startswith("tree_sizes=")).split("=", 1)[1].split()
    for label, new in {
        "too_big": [str(int(sizes[0]) + 10**9), *sizes[1:]],
        "too_small": ["1", *sizes[1:]],
        "negative": ["-" + sizes[0], *sizes[1:]],
        "shifted": [str(int(sizes[0]) + 1), *sizes[1:]],
        "dropped_tree": sizes[:-1],
        "extra_tree": [*sizes, sizes[-1]],
        "ten_to_the_twelve": ["1" + "0" * 12] * len(sizes),
        "many": ["5"] * 200_000,
    }.items():
        data = _replace_line(text, "tree_sizes=", "tree_sizes=" + " ".join(new))
        with pytest.raises(formats.ModelFormatError):
            formats.validate_lightgbm(data)
        assert label


def test_symlinked_model_path_is_refused_even_when_it_points_at_a_valid_model(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _make_models(real)
    for name in ("m.ubj", "m.json", "m.txt"):
        os.symlink(real / name, tmp_path / f"link_{name}")
    os.symlink(tmp_path / "does-not-exist", tmp_path / "dangling.txt")
    code = """
d = pathlib.Path(sys.argv[1])
out = {}
for path in sorted(d.glob("link_*")) + [d / "dangling.txt"]:
    for kwargs in ({}, {"expected_digest": t.model_digest(d / "real" / path.name.removeprefix("link_"))}
                   if path.name.startswith("link_") else {}):
        try:
            t.load_model(path, **kwargs)
            out[path.name + str(bool(kwargs))] = "LOADED"
        except t.ModelFormatError as exc:
            out[path.name + str(bool(kwargs))] = exc.reason
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    assert len(out) == 7
    assert set(out.values()) == {"not_regular_file"}, out


# ----- validators never leak a raw exception: random structural and byte damage, in this process


def _walk(node: Any, path: tuple[Any, ...], out: list[tuple[Any, ...]], depth: int = 0) -> None:
    out.append(path)
    if depth > 6:
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _walk(value, (*path, key), out, depth + 1)
    elif isinstance(node, list):
        for index in range(min(len(node), 6)):
            _walk(node[index], (*path, index), out, depth + 1)


def _deep(depth: int) -> Any:
    value: Any = []
    for _ in range(depth):
        value = [value]
    return value


JSON_REPLACEMENTS: list[Any] = [
    None, True, False, [], {}, "", "x", "-1", "0", "2147483648", "nan", "1e999", 0, -1, 2**31, 10**400,
    1e308, float("inf"), float("nan"), [None], [[]], {"a": []}, [1, 2, 3], ["a"], "[1.0]", "999999999999",
]  # fmt: skip


def _mutate_json(doc: dict[str, Any], rnd: random.Random) -> bytes:
    import copy

    doc = copy.deepcopy(doc)
    for _ in range(rnd.randint(1, 3)):
        paths: list[tuple[Any, ...]] = []
        _walk(doc, (), paths)
        path = rnd.choice(paths[1:])
        parent: Any = doc
        for key in path[:-1]:
            parent = parent[key]
        kind = rnd.random()
        if kind < 0.12 and isinstance(parent, dict):
            del parent[path[-1]]
        elif kind < 0.2:
            parent[path[-1]] = _deep(rnd.choice([50, 500, 5000]))
        elif kind < 0.3 and isinstance(parent, dict):
            parent[path[-1] + "_x"] = parent[path[-1]]
        else:
            parent[path[-1]] = rnd.choice(JSON_REPLACEMENTS)
    return json.dumps(doc).encode()


def _mutate_bytes(data: bytes, rnd: random.Random) -> bytes:
    ba = bytearray(data)
    mode = rnd.randrange(7)
    if mode == 0:
        return bytes(ba[: rnd.randrange(0, len(ba))])
    if mode == 1:
        for _ in range(rnd.randint(1, 4)):
            ba[rnd.randrange(len(ba))] = rnd.randrange(256)
    elif mode == 2:
        start = rnd.randrange(len(ba))
        del ba[start : start + rnd.randint(1, 60)]
    elif mode == 3:
        start = rnd.randrange(len(ba))
        ba[start:start] = bytes(rnd.randrange(256) for _ in range(rnd.randint(1, 12)))
    elif mode == 4:
        digits = [k for k, c in enumerate(ba) if 48 <= c <= 57]
        if digits:
            del ba[rnd.choice(digits)]
    elif mode == 5:
        digits = [k for k, c in enumerate(ba) if 48 <= c <= 57]
        if digits:
            ba[rnd.choice(digits)] = ord(rnd.choice(".-+e x_n,[]{}:"))
    else:
        start = rnd.randrange(len(ba))
        chunk = bytes(ba[start : start + rnd.randint(1, 30)])
        ba[start:start] = chunk * rnd.randint(2, 6)
    return bytes(ba)


TEXT_VALUES = ["", "-1", "0", "2147483647", "99999999999999999999", "nan", "inf", "1e999", ".5", "a b",
               "1 1 1 1", "-", "1_0", "+3", " 7", "0x10", "1e", "--1", "\x00", "é"]  # fmt: skip


def _mutate_text(data: bytes, rnd: random.Random) -> bytes:
    if rnd.random() < 0.35:
        return _mutate_bytes(data, rnd)
    lines = data.decode().split("\n")
    for _ in range(rnd.randint(1, 3)):
        index = rnd.randrange(len(lines))
        kind = rnd.random()
        if kind < 0.15:
            del lines[index]
        elif kind < 0.25:
            lines.insert(index, lines[rnd.randrange(len(lines))])
        elif kind < 0.35:
            other = rnd.randrange(len(lines))
            lines[index], lines[other] = lines[other], lines[index]
        elif "=" in lines[index]:
            key, _, value = lines[index].partition("=")
            tokens = value.split(" ")
            if tokens and kind < 0.75:
                tokens[rnd.randrange(len(tokens))] = rnd.choice(TEXT_VALUES)
                lines[index] = key + "=" + " ".join(tokens)
            elif kind < 0.9:
                lines[index] = key + "=" + rnd.choice(TEXT_VALUES)
            else:
                lines[index] = rnd.choice(TEXT_VALUES) + "=" + value
        else:
            lines[index] = rnd.choice(TEXT_VALUES)
    return "\n".join(lines).encode("utf-8", errors="replace")


FUZZ_CASES = {"json": 1800, "ubj": 1200, "txt": 2400}


def _fuzz_mutants(legit: dict[str, bytes], kind: str, count: int, seed: int) -> list[tuple[str, bytes]]:
    rnd = random.Random(seed)
    sources = {
        "json": [n for n in legit if n.endswith(".json")],
        "ubj": [n for n in legit if n.endswith(".ubj")],
        "txt": [n for n in legit if n.endswith(".txt")],
    }[kind]
    out = []
    for _ in range(count):
        name = rnd.choice(sources)
        if kind == "json":
            data = _mutate_json(json.loads(legit[name]), rnd)
        elif kind == "ubj":
            data = _mutate_bytes(legit[name], rnd)
        else:
            data = _mutate_text(legit[name], rnd)
        out.append((name, data))
    return out


@pytest.mark.parametrize("kind", ["json", "ubj", "txt"])
def test_fuzz_validators_raise_only_model_format_error_or_accept(legit: dict[str, bytes], kind: str) -> None:
    count = FUZZ_CASES[kind]
    accepted = refused = 0
    for name, data in _fuzz_mutants(legit, kind, count, seed={"json": 11, "ubj": 12, "txt": 13}[kind]):
        try:
            _validate(name, data)
            accepted += 1
        except formats.ModelFormatError:
            refused += 1
        # any other exception type propagates and fails the test
    assert accepted + refused == count
    assert refused > count * 0.3  # the mutations do bite (this is not a vacuous fuzz)


def test_validators_survive_the_reviewers_named_inputs() -> None:
    """Non-hashable objective name, deep nesting, huge numbers: ModelFormatError, never TypeError."""
    base = {"learner": {"objective": {"name": ["x"]}}, "version": [3, 4, 1]}
    inputs = [
        json.dumps(base).encode(),
        json.dumps({"learner": {"objective": {"name": {"a": 1}}}, "version": [3, 4, 1]}).encode(),
        b'{"learner":' + b"[" * 100_000 + b"]" * 100_000 + b',"version":[3,4,1]}',
        b'{"learner":{},"version":[' + b"9" * 6000 + b",0,0]}",
        b'{"learner": null, "version": null}',
        b"{}",
        b'{"version": 1e999}',
    ]
    for data in inputs:
        with pytest.raises(formats.ModelFormatError):
            formats.validate_xgboost(".json", data)
        with pytest.raises(formats.ModelFormatError):
            formats.validate_xgboost(".ubj", data)
    for data in (b"tree\nversion=v4\n", b"tree\nversion=v4\n\nTree=0\n", b"\xff\xfe", b"tree\n\n\nTree=0\n"):
        with pytest.raises(formats.ModelFormatError):
            formats.validate_lightgbm(data)


def test_fuzz_files_the_validator_accepts_load_and_predict_in_a_child_without_crashing(
    legit: dict[str, bytes], tmp_path: Path
) -> None:
    """Native load (no probe) of accepted mutants, in a child under a hard timeout and an RSS cap."""
    kept = 0
    for kind, seed in (("json", 21), ("ubj", 22), ("txt", 23)):
        accepted = []
        for name, data in _fuzz_mutants(legit, kind, 700, seed):
            try:
                _validate(name, data)
            except formats.ModelFormatError:
                continue
            if data not in legit.values():
                accepted.append((name, data))
        for index, (name, data) in enumerate(accepted[:60]):
            (tmp_path / f"{kind}_{index:03d}{Path(name).suffix}").write_bytes(data)
            kept += 1
    assert kept >= 90, "too few accepted mutants to be a meaningful check"
    code = """
import psutil
from mlops_factory.tabular import io
from mlops_factory.tabular.train import n_features
d = pathlib.Path(sys.argv[1])
peak = 0
count = 0
rejected = 0
for path in sorted(d.iterdir()):
    verified = io.read_verified(path)   # the gate (again) and the exact bytes
    try:
        model = io._native_load(verified.library, verified.data)
    except t.ModelFormatError:
        rejected += 1   # the library refused cleanly: acceptable (the probe turns this into a refusal)
        continue
    n = n_features(model)
    if verified.library == "xgboost":
        import xgboost
        model.predict(xgboost.DMatrix(np.zeros((3, n)), nthread=1))
    else:
        model.predict(np.zeros((3, n)), num_threads=1)
    peak = max(peak, psutil.Process().memory_info().rss)
    count += 1
print(json.dumps({"count": count, "rejected": rejected, "peak_mib": peak // 2**20}))
"""
    out = _json(_run(code, str(tmp_path), timeout=300))
    assert out["count"] + out["rejected"] == kept  # every file either predicted or was cleanly refused
    assert out["count"] >= kept // 2
    assert out["peak_mib"] < 2048  # RSS cap: no accepted file may balloon the process


# ----- the sacrificial probe and the trust model


def test_unpinned_load_probes_in_a_child_and_a_pinned_digest_skips_the_probe(tmp_path: Path) -> None:
    _make_models(tmp_path)
    code = """
d = pathlib.Path(sys.argv[1])
out = {}
for name in ("m.ubj", "m.json", "m.txt"):
    digest = t.model_digest(d / name)
    try:
        t.load_model(d / name, probe_timeout_s=0.001)        # unpinned: the probe runs and times out
        out[name + ".unpinned"] = "LOADED"
    except t.ModelFormatError as exc:
        out[name + ".unpinned"] = exc.reason
    t.load_model(d / name, expected_digest=digest, probe_timeout_s=0.001)  # pinned: no probe
    out[name + ".pinned"] = "LOADED"
    out[name + ".normal"] = type(t.load_model(d / name)).__name__
print(json.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    for name in ("m.ubj", "m.json", "m.txt"):
        assert out[name + ".unpinned"] == "native_probe_failed"
        assert out[name + ".pinned"] == "LOADED"
        assert out[name + ".normal"] == "Booster"


def test_probe_turns_crash_timeout_and_memory_blowup_into_native_probe_failed(tmp_path: Path) -> None:
    _make_models(tmp_path)
    code = """
import json as js
from mlops_factory.tabular import io
d = pathlib.Path(sys.argv[1])
good = io.read_verified(d / "m.txt")
out = {}
def attempt(label, verified, **kw):
    try:
        io.probe_in_child(verified, **kw)
        out[label] = "ok"
    except t.ModelFormatError as exc:
        out[label] = [exc.reason, exc.detail]
attempt("good", good)
attempt("timeout", good, timeout_s=0.05)
attempt("rss", good, rss_cap_bytes=1000)
doc = js.loads((d / "m.json").read_bytes())
doc["learner"]["gradient_booster"]["model"]["trees"][0]["tree_param"]["size_leaf_vector"] = "3"
bad = js.dumps(doc).encode()
attempt("segfault", io.VerifiedModelFile("xgboost", ".json", len(bad), "sha256:" + "0" * 64, bad))
print(js.dumps(out))
"""
    out = _json(_run(code, str(tmp_path)))
    assert out["good"] == "ok"
    assert out["timeout"][0] == "native_probe_failed" and "timed out" in out["timeout"][1]
    assert out["rss"][0] == "native_probe_failed" and "RSS" in out["rss"][1]
    assert out["segfault"][0] == "native_probe_failed" and "status" in out["segfault"][1]


# ----- thread bounds and strict params


def test_n_jobs_below_one_or_above_limit_cannot_reach_a_booster_even_via_model_copy() -> None:
    code = """
out = {}
base = params("xgboost")
for label, n in (("zero", 0), ("minus_one", -1), ("above", 3), ("huge", 10**6)):
    cheat = base.model_copy(update={"n_jobs": n})     # skips pydantic validation
    try:
        t.fit(cheat, X[:50], y[:50], profile="lite")
        out[label] = "ran"
    except t.TabularParamsError:
        out[label] = "refused"
lite = params("lightgbm").model_copy(update={"n_jobs": 0})
try:
    t.fit(lite, X[:50], y[:50], profile="standard")
    out["lgb_zero"] = "ran"
except t.TabularParamsError:
    out["lgb_zero"] = "refused"
model = t.fit(base, X[:100], y[:100], profile="lite")
for n in (0, -1):
    try:
        t.predict(model, X[:3], profile="lite", n_jobs=n)
        out[f"predict_{n}"] = "ran"
    except t.TabularParamsError:
        out[f"predict_{n}"] = "refused"
print(json.dumps(out))
"""
    out = _json(_run(code))
    assert set(out.values()) == {"refused"}, out
    assert len(out) == 7


def test_params_are_strict_about_types_for_seed_and_threads() -> None:
    code = """
from pydantic import ValidationError
bad = [{"n_jobs": True}, {"n_jobs": "2"}, {"n_jobs": 2.0}, {"seed": True}, {"seed": "3"}, {"seed": 3.0},
       {"n_estimators": "10"}, {"n_estimators": True}]
accepted = []
for cls in (t.XGBoostParams, t.LightGBMParams):
    for case in bad:
        try:
            cls(**case)
            accepted.append([cls.__name__, case])
        except ValidationError:
            pass
print(json.dumps({"accepted": accepted, "ok": t.XGBoostParams(n_jobs=2, seed=3).n_jobs}))
"""
    assert _json(_run(code)) == {"accepted": [], "ok": 2}


# ----- save_model durability and permissions


def test_save_model_writes_0600_exclusive_unpredictable_temp_then_fsync_replace_fsync(
    tmp_path: Path,
) -> None:
    code = """
import os
events = []
real_open, real_fsync, real_replace = os.open, os.fsync, os.replace
def spy_open(path, flags, mode=0o777, *a, **k):
    excl, creat = bool(flags & os.O_EXCL), bool(flags & os.O_CREAT)
    events.append(["open", os.path.basename(str(path)), excl, creat, oct(mode)])
    return real_open(path, flags, mode, *a, **k)
def spy_fsync(fd):
    events.append(["fsync"])
    return real_fsync(fd)
def spy_replace(src, dst, *a, **k):
    events.append(["replace", os.path.basename(str(src)), os.path.basename(str(dst))])
    return real_replace(src, dst, *a, **k)
os.open, os.fsync, os.replace = spy_open, spy_fsync, spy_replace
d = pathlib.Path(sys.argv[1])
model = t.fit(params("xgboost"), X, y, profile="lite")
t.save_model(model, d / "a.ubj")
first = list(events); events.clear()
t.save_model(model, d / "b.ubj", mode=0o640)
os.open, os.fsync, os.replace = real_open, real_fsync, real_replace
modes = {n: oct(os.stat(d / n).st_mode & 0o777) for n in ("a.ubj", "b.ubj")}
print(json.dumps({"first": first, "modes": modes,
                  "files": sorted(p.name for p in d.iterdir()), "pid": os.getpid()}))
"""
    out = _json(_run(code, str(tmp_path)))
    first = out["first"]
    creates = [e for e in first if e[0] == "open" and e[3]]
    assert len(creates) == 1
    _, temp_name, exclusive, _, mode = creates[0]
    assert exclusive is True and mode == "0o600"
    assert str(out["pid"]) not in temp_name and temp_name != "a.ubj"  # not derived from the final name or pid
    kinds = [e[0] for e in first if e[0] in ("fsync", "replace")]
    assert kinds == ["fsync", "replace", "fsync"]  # the file, the rename, then the directory
    replace = next(e for e in first if e[0] == "replace")
    assert replace[1] == temp_name and replace[2] == "a.ubj"
    assert out["modes"] == {"a.ubj": "0o600", "b.ubj": "0o640"}
    assert out["files"] == ["a.ubj", "b.ubj"]  # no temporary file left behind


# ---------------------------------------------------------------- real torch-before-booster guard

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch (vision/nlp group) is installed on arm64 only",
)

FIT_SNIPPET = """
model = t.fit(params("xgboost"), X, y, profile="lite")
print(json.dumps({"fitted": True, "digest": t.prediction_digest(t.predict(model, X, profile="lite"))}))
"""


@needs_torch
def test_torch_first_then_tabular_fit_is_a_clean_refusal_not_a_segfault() -> None:
    plain = subprocess.run(
        [sys.executable, "-I", "-c", "import torch\n" + textwrap.dedent(PRELUDE) + FIT_SNIPPET],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        check=False,
    )
    assert plain.returncode not in (139, -11, 134, -6), "the process crashed instead of refusing"
    assert plain.returncode == 1  # an uncaught TabularProcessError traceback
    assert "TabularProcessError" in plain.stderr
    assert "torch_before_booster" in plain.stderr
    assert "fitted" not in plain.stdout

    caught = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import torch\n"
            + textwrap.dedent(PRELUDE)
            + textwrap.dedent(
                """
                import mlops_factory.tabular as m
                try:
                    t.fit(params("lightgbm"), X, y, profile="lite")
                    print(json.dumps({"reason": None}))
                except m.TabularProcessError as exc:
                    at_import = m.process.TORCH_LOADED_BEFORE_BOOSTERS
                    print(json.dumps({"reason": exc.reason, "at_import": at_import}))
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        check=False,
    )
    assert caught.returncode == 0, caught.stderr[-1500:]
    assert json.loads(caught.stdout.strip().splitlines()[-1]) == {
        "reason": "torch_before_booster",
        "at_import": True,
    }


@needs_torch
def test_torch_first_command_exits_nonzero_with_the_reason_code() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import torch, runpy, sys\nsys.argv=['x','check']\n"
            "runpy.run_module('mlops_factory.tabular', run_name='__main__')",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 71
    assert json.loads(proc.stdout)["reason"] == "torch_before_booster"


@needs_torch
def test_torch_after_tabular_is_an_explicit_refusal_and_the_fit_is_unaffected() -> None:
    """M02: importing torch once a booster is loaded raises TorchAfterBooster (ImportError); no segfault."""
    snippet = (
        "import json\n"
        "model = t.fit(params('xgboost'), X, y, profile='lite')\n"
        "try:\n    import torch\n    outcome = 'imported'\n"
        "except ImportError as e:\n    outcome = type(e).__name__ + ':' + getattr(e, 'reason', '')\n"
        "digest = t.prediction_digest(t.predict(model, X, profile='lite'))\n"
        "print(json.dumps({'outcome': outcome, 'digest': digest}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(PRELUDE) + snippet],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        check=False,
    )
    assert out.returncode == 0, out.stderr[-1500:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["outcome"] == "TorchAfterBooster:torch_after_booster"
    assert got["digest"] == _json(_run(FIT_SNIPPET))["digest"]
