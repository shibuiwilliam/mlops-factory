"""V01: the inference-backend contract, the closed registry and the selection report.

S1  the candidate's recorded backend must equal the loaded one; unknown backends/families and module
    paths are refused; a candidate without a record is `legacy`.
S2  the selection report: every numeric cell cites a spike row that exists, is `measured` and has the
    same number; everything else is `not_measured` (or `failed` with its row). Defaults follow rows.
S3  `assert_parity` and the Predictor contract stay the same when the backend is swapped.
"""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError

from mlops_factory.backends import registry as reg
from mlops_factory.backends.registry import (
    ALLOWED_KINDS,
    BACKEND_KINDS,
    DEFAULT_KIND,
    FAMILIES,
    BackendInfo,
    BackendMismatch,
    BackendUnavailable,
    InferenceBackend,
    ModelRequired,
    ParityError,
    UnknownBackend,
    UnknownFamily,
    assert_arrays_close,
    assert_parity,
    check_host,
    check_matches,
    create_backend,
    guard_process,
    install_factory,
    max_abs_diff,
    resolve_kind,
    verify_loaded,
)
from mlops_factory.contracts import manifests
from mlops_factory.contracts.manifests import (
    BACKEND_FORMATS,
    BackendKind,
    CandidateManifest,
    CandidateManifestV2,
)
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo, PredictorLoadError

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/dev/report/m7-serving-selection.md"
SPIKE = ROOT / "docs/dev/report/m7-spike.md"


# ---------------------------------------------------------------------------------------------------
# S1: recorded vs loaded backend, closed registry, legacy


def info(
    kind: str = "xgboost", library: str = "xgboost", version: str = "3.4.1", fmt: str = "ubjson", **kw: Any
) -> BackendInfo:
    return BackendInfo(kind=kind, library=library, version=version, format=fmt, **kw)


def recorded_of(i: BackendInfo) -> SimpleNamespace:
    return SimpleNamespace(kind=i.kind, library=i.library, version=i.version, format=i.format)


def test_kinds_are_exactly_the_candidate_v2_closed_set() -> None:
    assert frozenset(get_args(BackendKind)) == BACKEND_KINDS
    assert frozenset(BACKEND_FORMATS) == BACKEND_KINDS
    assert "inference_backend" in CandidateManifestV2.model_fields
    assert "inference_backend" not in CandidateManifest.model_fields  # v1: no record -> legacy


def test_matching_record_is_accepted_and_threads_are_not_identity() -> None:
    loaded = info(threads=2)
    check_matches(recorded_of(info()), loaded)
    check_matches(recorded_of(info(threads=8)), loaded)


def test_pydantic_record_of_candidate_v2_is_checked_too() -> None:
    record = manifests.InferenceBackend(kind="xgboost", library="xgboost", version="3.4.1", format="ubjson")
    check_matches(record, info())
    with pytest.raises(BackendMismatch):
        check_matches(record, info(version="3.4.2"))


@pytest.mark.parametrize(
    ("actual", "field"),
    [
        (info(library="xgboost-fork"), "library"),
        (info(version="3.4.2"), "version"),
        (info(fmt="json"), "format"),
        (info(kind="lightgbm", library="lightgbm", version="4.7.0", fmt="lightgbm_text"), "kind"),
    ],
)
def test_any_differing_identity_field_is_refused_and_named(actual: BackendInfo, field: str) -> None:
    with pytest.raises(BackendMismatch) as exc:
        check_matches(recorded_of(info()), actual)
    assert f"{field}: recorded" in str(exc.value)


@pytest.mark.parametrize("field", ["library", "version", "format"])
def test_single_field_difference_names_only_that_field(field: str) -> None:
    other = {"library": "other", "version": "0.0.1", "format": "json"}
    actual = info(
        library=other["library"] if field == "library" else "xgboost",
        version=other["version"] if field == "version" else "3.4.1",
        fmt=other["format"] if field == "format" else "ubjson",
    )
    with pytest.raises(BackendMismatch) as exc:
        check_matches(recorded_of(info()), actual)
    named = set(re.findall(r"(kind|library|version|format): recorded", str(exc.value)))
    assert named == {field}


def test_version_is_compared_exactly_not_normalised() -> None:
    for other in ("3.4.1.0", "03.4.1", "3.4"):
        with pytest.raises(BackendMismatch):
            check_matches(recorded_of(info()), info(version=other))


def test_no_record_means_legacy_and_only_legacy_may_serve_it() -> None:
    legacy = info("legacy", "mlops_factory.cases", "1", "legacy")
    check_matches(None, legacy)
    with pytest.raises(BackendMismatch):
        check_matches(None, info())


def test_v1_candidates_without_a_record_map_to_legacy_in_every_legacy_family() -> None:
    v1_record = getattr(CandidateManifest.model_construct(), "inference_backend", None)
    assert v1_record is None
    legacy = info("legacy", "mlops_factory.cases", "1", "legacy")
    legacy_families = [f for f in FAMILIES if "legacy" in ALLOWED_KINDS[f]]
    assert set(legacy_families) == {
        "sklearn_tree",
        "sklearn_linear",
        "recommendation_matrix",
        "cnn",
        "minilm_embedding",
        "tfidf_linear",
    }
    for family in legacy_families:
        assert resolve_kind(family, v1_record) == "legacy"
        assert verify_loaded(family, v1_record, legacy) == "legacy"
    # the booster families are new in M7: nothing recorded cannot be a legacy candidate there
    for family in ("xgboost", "lightgbm"):
        with pytest.raises(UnknownBackend):
            resolve_kind(family, None)


@pytest.mark.parametrize(
    "bad",
    [
        "mlops_factory.backends.evil:Backend",
        "os:system",
        "../../etc/passwd",
        "pickle",
        "joblib",
        "XGBoost",
        "",
        "native",
        "onnx",
    ],
)
def test_unregistered_names_and_module_paths_are_refused(bad: str) -> None:
    with pytest.raises(UnknownBackend):
        BackendInfo(kind=bad, library="x", version="1", format="onnx")
    with pytest.raises(UnknownBackend):
        resolve_kind("xgboost", SimpleNamespace(kind=bad, library="x", version="1", format="onnx"))
    with pytest.raises(UnknownBackend):
        check_matches(SimpleNamespace(kind=bad, library="x", version="1", format="onnx"), info())
    with pytest.raises(ValidationError):  # the candidate.v2 parser refuses it before the loader
        manifests.InferenceBackend.model_validate(
            {"kind": bad, "library": "x", "version": "1", "format": "onnx"}
        )
    assert bad not in BACKEND_KINDS


def test_unknown_family_and_family_backend_pairs_are_refused() -> None:
    rec = SimpleNamespace(kind="xgboost", library="xgboost", version="3.4.1", format="ubjson")
    for family in ("nope", "", "xgboost ", "mlops_factory.cases.fraud_demo:load", "XGBOOST"):
        with pytest.raises(UnknownFamily):
            resolve_kind(family, rec)
        assert isinstance(UnknownFamily(), UnknownBackend)
    with pytest.raises(UnknownBackend):  # a registered kind, but not for this family
        resolve_kind("cnn", rec)
    with pytest.raises(UnknownBackend):  # format does not belong to the kind
        resolve_kind("xgboost", SimpleNamespace(kind="xgboost", library="x", version="1", format="onnx"))
    with pytest.raises(UnknownBackend):
        BackendInfo(kind="xgboost", library="x", version="1", format="onnx")


ONNX_REC = SimpleNamespace(kind="onnxruntime", library="onnxruntime", version="1.32.0", format="onnx")


def test_onnxruntime_in_sklearn_families_is_narrowed_to_the_measured_models() -> None:
    assert resolve_kind("sklearn_tree", ONNX_REC, model="isolation_forest") == "onnxruntime"
    assert resolve_kind("sklearn_linear", ONNX_REC, model="logistic_regression") == "onnxruntime"
    # HistGradientBoosting: refused with the measured reason, and never slips through without a model
    with pytest.raises(UnknownBackend, match="conversion failed"):
        resolve_kind("sklearn_tree", ONNX_REC, model="hist_gradient_boosting")
    with pytest.raises(ModelRequired) as exc:
        resolve_kind("sklearn_tree", ONNX_REC)
    assert exc.value.reason == "model_required" and str(exc.value).startswith("model_required")
    with pytest.raises(ModelRequired):
        resolve_kind("sklearn_linear", ONNX_REC)
    # a model that was not measured is refused too (not only the known-bad one)
    for family, model in [
        ("sklearn_tree", "random_forest"),
        ("sklearn_tree", "logistic_regression"),  # measured, but for the other family
        ("sklearn_linear", "isolation_forest"),
        ("sklearn_linear", "ridge"),
        ("sklearn_linear", ""),
    ]:
        with pytest.raises(ModelRequired):
            resolve_kind(family, ONNX_REC, model=model)
    with pytest.raises(UnknownBackend):
        resolve_kind("sklearn_tree", ONNX_REC, model=["isolation_forest"])  # type: ignore[arg-type]
    # the native backend of those families needs no model name
    native = SimpleNamespace(kind="sklearn", library="scikit-learn", version="1.9.1", format="skops")
    assert resolve_kind("sklearn_tree", native) == "sklearn"
    assert resolve_kind("sklearn_linear", native, model="anything") == "sklearn"
    # families measured as a whole are not model-scoped
    for family in ("xgboost", "lightgbm", "recommendation_matrix", "cnn", "minilm_embedding"):
        assert resolve_kind(family, ONNX_REC) == "onnxruntime"
    assert set(reg.ONNX_MODELS) == {"sklearn_tree", "sklearn_linear"}


def test_model_scoping_reaches_create_backend_and_verify_loaded(package_dir: Any) -> None:
    loaded = info("onnxruntime", "onnxruntime", "1.32.0", "onnx")
    with pytest.raises(ModelRequired):
        verify_loaded("sklearn_tree", ONNX_REC, loaded)
    with pytest.raises(UnknownBackend):
        verify_loaded("sklearn_tree", ONNX_REC, loaded, model="hist_gradient_boosting")
    assert verify_loaded("sklearn_tree", ONNX_REC, loaded, model="isolation_forest") == "onnxruntime"
    with pytest.raises(ModelRequired):
        create_backend("sklearn_linear", ONNX_REC, machine="arm64", modules={})


def test_unhashable_or_non_string_kinds_and_formats_raise_unknown_backend_not_type_error() -> None:
    for bad in (["xgboost"], {"a": 1}, 3, None, b"xgboost", ("xgboost",)):
        with pytest.raises(UnknownBackend):
            BackendInfo(kind=bad, library="x", version="1", format="onnx")  # type: ignore[arg-type]
        with pytest.raises(UnknownBackend):
            resolve_kind("xgboost", SimpleNamespace(kind=bad, library="x", version="1", format="onnx"))
        with pytest.raises(UnknownBackend):
            check_matches(SimpleNamespace(kind=bad, library="x", version="1", format="onnx"), info())
        with pytest.raises(UnknownBackend):
            BackendInfo(kind="xgboost", library="x", version="1", format=bad)  # type: ignore[arg-type]
        with pytest.raises(UnknownBackend):
            check_matches(SimpleNamespace(kind="xgboost", library="x", version="1", format=bad), info())
        with pytest.raises(UnknownBackend):
            resolve_kind("xgboost", SimpleNamespace(kind="xgboost", library="x", version="1", format=bad))
        with pytest.raises(UnknownFamily):
            resolve_kind(bad, ONNX_REC)  # type: ignore[arg-type]


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t", "\n", " 1.32.0", "1.32.0 ", "1.32.0\n", None, 1])
def test_backend_info_rejects_blank_and_padded_library_and_version(blank: Any) -> None:
    with pytest.raises(UnknownBackend):
        BackendInfo(kind="onnxruntime", library="onnxruntime", version=blank, format="onnx")
    with pytest.raises(UnknownBackend):
        BackendInfo(kind="onnxruntime", library=blank, version="1.32.0", format="onnx")
    BackendInfo(kind="onnxruntime", library="onnxruntime", version="1.32.0", format="onnx")


def test_strip_equal_strings_do_not_match_at_the_registry_level() -> None:
    loaded = info("onnxruntime", "onnxruntime", "1.32.0", "onnx")
    # (the candidate.v2 schema strips on parse; the registry compares the raw strings it is given)
    for field, padded in [("version", "1.32.0 "), ("library", " onnxruntime"), ("version", "1.32.0\n")]:
        recorded = SimpleNamespace(kind="onnxruntime", library="onnxruntime", version="1.32.0", format="onnx")
        setattr(recorded, field, padded)
        with pytest.raises(BackendMismatch, match=f"{field}: recorded"):
            check_matches(recorded, loaded)
        with pytest.raises(BackendMismatch):
            verify_loaded("cnn", recorded, loaded)
    # a format with padding is not a registered format at all
    with pytest.raises(UnknownBackend):
        check_matches(
            SimpleNamespace(kind="onnxruntime", library="onnxruntime", version="1.32.0", format="onnx "),
            loaded,
        )


def test_registry_is_closed_and_immutable() -> None:
    assert set(FAMILIES) == {
        "sklearn_tree",
        "sklearn_linear",
        "xgboost",
        "lightgbm",
        "recommendation_matrix",
        "cnn",
        "minilm_embedding",
        "tfidf_linear",
    }
    for family, kinds in ALLOWED_KINDS.items():
        assert set(kinds) <= BACKEND_KINDS
        assert DEFAULT_KIND[family] in kinds
    with pytest.raises(TypeError):
        ALLOWED_KINDS["evil"] = ("legacy",)  # type: ignore[index]
    with pytest.raises(TypeError):
        DEFAULT_KIND["cnn"] = "onnxruntime"  # type: ignore[index]


FAKE_BACKEND_SOURCE = """
from pathlib import Path
from typing import Any

from mlops_factory.backends.registry import BackendInfo


class FakeBackend:
    def __init__(self) -> None:
        self._info = BackendInfo("xgboost", "xgboost", "3.4.1", "ubjson")

    @property
    def info(self) -> BackendInfo:
        return self._info

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        self._info = BackendInfo("xgboost", "xgboost", "3.4.1", "ubjson", threads=threads)

    def warmup(self) -> None:
        return None

    def predict(self, batch: Any) -> Any:
        return batch


def make() -> FakeBackend:
    return FakeBackend()


def make_other() -> FakeBackend:
    return FakeBackend()
"""


@pytest.fixture
def package_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A stand-in for `mlops_factory/backends/` holding a real backend file, with empty factories."""
    import importlib.util

    monkeypatch.setattr(reg, "_FACTORIES", {})
    monkeypatch.setattr(reg, "_PACKAGE_DIR", tmp_path.resolve())
    path = tmp_path / "fake_backend.py"
    path.write_text(FAKE_BACKEND_SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("fake_backend_for_v01", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["fake_backend_for_v01"] = module  # inspect.getsourcefile needs the module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("fake_backend_for_v01", None)


def test_factories_cannot_be_installed_from_data_or_foreign_code(package_dir: Any) -> None:
    good = package_dir.make

    def outside() -> Any:  # defined in this test file, not in the package directory
        return package_dir.FakeBackend()

    forged = lambda: package_dir.FakeBackend()  # noqa: E731
    forged.__module__ = "mlops_factory.backends.fake"  # forged: the old check trusted this
    forged_name = outside
    forged_name.__module__ = "mlops_factory.backends.fake"
    for kind, factory in [
        ("xgboost", "mlops_factory.backends.fake:make"),  # a module path string
        ("xgboost", outside),  # code lives outside the package
        ("xgboost", forged),  # forged __module__ on a lambda
        ("xgboost", forged_name),  # forged __module__ on a function
        ("xgboost", package_dir.FakeBackend),  # a class: its module is forgeable, so only functions
        ("xgboost", reg.GuardedBackend),  # an in-package class is not a factory either
        ("os:system", good),
        ("legacy", good),  # legacy is the case's own load()
        ("not-a-kind", good),
        (None, good),
        (["xgboost"], good),
    ]:
        with pytest.raises(UnknownBackend):
            install_factory(kind, factory)  # type: ignore[arg-type]
    assert reg.installed_kinds() == frozenset()
    install_factory("xgboost", good)
    install_factory("xgboost", good)  # idempotent for the same factory
    with pytest.raises(UnknownBackend):
        install_factory("xgboost", package_dir.make_other)  # a second, different factory
    assert reg.installed_kinds() == {"xgboost"}


def test_the_decorator_registers_only_in_package_functions(package_dir: Any) -> None:
    deco = reg.backend_factory("lightgbm")
    assert deco(package_dir.make) is package_dir.make
    assert reg.installed_kinds() == {"lightgbm"}
    with pytest.raises(UnknownBackend):
        reg.backend_factory("xgboost")(lambda: package_dir.FakeBackend())
    assert reg.installed_kinds() == {"lightgbm"}


def test_the_factory_table_is_not_public_and_the_real_package_dir_is_this_package() -> None:
    assert not hasattr(reg, "FACTORIES")
    assert "_FACTORIES" not in reg.__all__ and "install_factory" in reg.__all__
    assert (reg._PACKAGE_DIR / "registry.py").is_file()
    assert reg._PACKAGE_DIR.name == "backends" and reg._PACKAGE_DIR.parent.name == "mlops_factory"
    # this registry file itself cannot be the source of a factory
    with pytest.raises(UnknownBackend):
        install_factory("xgboost", reg.create_backend)  # type: ignore[arg-type]


def test_create_backend_checks_registry_host_process_and_factory(package_dir: Any) -> None:
    rec = SimpleNamespace(kind="xgboost", library="xgboost", version="3.4.1", format="ubjson")
    with pytest.raises(BackendUnavailable):  # registered kind, nothing installed yet (V02)
        create_backend("xgboost", rec, machine="arm64", modules={})
    install_factory("xgboost", package_dir.make)
    backend = create_backend("xgboost", rec, machine="arm64", modules={})
    backend.load(Path("."), threads=2)
    assert backend.info.threads == 2
    with pytest.raises(BackendUnavailable):  # booster in a process that imported torch
        create_backend("xgboost", rec, machine="arm64", modules={"torch": object()})
    with pytest.raises(UnknownBackend):
        create_backend("cnn", rec, machine="arm64", modules={})
    with pytest.raises(BackendUnavailable):  # legacy has no factory
        create_backend("cnn", None, machine="arm64", modules={})


def test_torch_imported_after_creation_is_caught_at_load_warmup_and_predict(package_dir: Any) -> None:
    rec = SimpleNamespace(kind="xgboost", library="xgboost", version="3.4.1", format="ubjson")
    install_factory("xgboost", package_dir.make)
    modules: dict[str, object] = {}
    backend = create_backend("xgboost", rec, machine="arm64", modules=modules)
    backend.load(Path("."), threads=1)
    backend.warmup()
    assert backend.predict(np.zeros((1, 2))).shape == (1, 2)
    modules["torch"] = object()  # torch arrives after the backend was created and loaded
    for call in (
        lambda: backend.load(Path("."), threads=1),
        backend.warmup,
        lambda: backend.predict(np.zeros((1, 2))),
    ):
        with pytest.raises(BackendUnavailable, match="never imported torch"):
            call()
    assert isinstance(backend, InferenceBackend)
    # without torch the same backend works again: the guard looks at the process, not at history
    del modules["torch"]
    backend.warmup()


def test_onnxruntime_is_arm64_only_and_boosters_are_torch_free() -> None:
    check_host("onnxruntime", machine="arm64")
    check_host("onnxruntime", machine="ARM64")
    for machine in ("x86_64", "AMD64", ""):
        with pytest.raises(BackendUnavailable):
            check_host("onnxruntime", machine=machine)
    check_host("xgboost", machine="x86_64")  # native stays available on x86_64
    check_host("legacy", machine="x86_64")
    assert "guard_process" in reg.__all__
    for kind in ("xgboost", "lightgbm"):
        guard_process(kind, modules={"numpy": object()})
        with pytest.raises(BackendUnavailable):
            guard_process(kind, modules={"torch": object()})
    guard_process("onnxruntime", modules={"torch": object()})  # measured to coexist (S2-38)
    guard_process("torch", modules={"torch": object()})


def test_guard_process_looks_at_the_live_process_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    guard_process("xgboost")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(BackendUnavailable):
        guard_process("xgboost")


def test_verify_loaded_requires_allowed_and_equal() -> None:
    ok = info("onnxruntime", "onnxruntime", "1.32.0", "onnx")
    assert verify_loaded("xgboost", recorded_of(ok), ok) == "onnxruntime"
    with pytest.raises(BackendMismatch):
        verify_loaded("xgboost", recorded_of(ok), info("onnxruntime", "onnxruntime", "1.32.1", "onnx"))
    with pytest.raises(UnknownBackend):  # equal, but not allowed for the family
        torch_info = info("torch", "torch", "2.15.0", "safetensors")
        verify_loaded("xgboost", recorded_of(torch_info), torch_info)
    with pytest.raises(UnknownFamily):
        verify_loaded("nope", recorded_of(ok), ok)


def test_backend_errors_are_load_errors_with_bounded_messages() -> None:
    assert issubclass(reg.BackendError, PredictorLoadError)
    secret = "RAW-SMS-TEXT-" * 50
    with pytest.raises(UnknownBackend) as exc:
        resolve_kind("xgboost", SimpleNamespace(kind=secret, library="x", version="1", format="onnx"))
    assert len(str(exc.value)) < 300


def test_contract_and_registry_never_import_torch() -> None:
    code = (
        "import sys, mlops_factory.backends.registry as r; "
        "assert 'torch' not in sys.modules, 'torch imported'; assert r.FAMILIES"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-500:]


# ---------------------------------------------------------------------------------------------------
# S3: parity helper and the Predictor contract under a swapped backend


class Sum:
    """A numeric stand-in backend: score = row sum (+ bias)."""

    def __init__(self, bias: float = 0.0, dtype: Any = np.float64) -> None:
        self.bias, self.dtype = bias, dtype
        self._info = info("numpy", "numpy", "2.4.6", "npz")

    @property
    def info(self) -> BackendInfo:
        return self._info

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        self._info = info("numpy", "numpy", "2.4.6", "npz", threads=threads)

    def warmup(self) -> None:
        self.predict(np.zeros((1, 2)))

    def predict(self, batch: Any) -> Any:
        return (np.asarray(batch, dtype=np.float64).sum(axis=1) + self.bias).astype(self.dtype)


BATCH = np.arange(12, dtype=np.float64).reshape(6, 2)


def test_parity_accepts_identical_and_within_tolerance() -> None:
    assert assert_parity(Sum(), Sum(), BATCH, atol=0.0) == 0.0
    assert assert_parity(Sum(), Sum(bias=1e-7), BATCH, atol=1e-6) == pytest.approx(1e-7, abs=1e-12)
    assert assert_parity(Sum(), Sum(dtype=np.float32), BATCH, atol=1e-6) <= 1e-6  # float32 vs float64 is fine


def test_parity_rejects_beyond_tolerance_and_names_the_difference() -> None:
    with pytest.raises(ParityError, match="exceeds atol"):
        assert_parity(Sum(), Sum(bias=1e-3), BATCH, atol=1e-6)
    with pytest.raises(ParityError):
        assert_parity(Sum(), Sum(bias=1e-3), BATCH, atol=0.0)
    assert assert_parity(Sum(), Sum(bias=1e-3), BATCH, atol=1e-2) == pytest.approx(1e-3)  # the boundary moves


def test_parity_rejects_shape_dtype_and_non_finite_mismatch() -> None:
    with pytest.raises(ParityError, match="shape"):
        assert_arrays_close(np.zeros(3), np.zeros(4), atol=1.0)
    with pytest.raises(ParityError, match="shape"):
        assert_arrays_close(np.zeros((3, 1)), np.zeros(3), atol=1.0)
    with pytest.raises(ParityError, match="dtype"):
        assert_arrays_close(np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.int64), atol=1.0)
    with pytest.raises(ParityError, match="dtype"):
        assert_arrays_close(np.zeros(3, dtype=bool), np.zeros(3, dtype=np.int64), atol=1.0)
    with pytest.raises(ParityError, match="non-finite"):
        assert_arrays_close(np.array([1.0, np.nan]), np.array([1.0, np.nan]), atol=1.0)
    with pytest.raises(ParityError, match="non-finite"):
        assert_arrays_close(np.array([np.inf]), np.array([np.inf]), atol=1.0)
    with pytest.raises(ParityError, match="dtype"):
        assert_arrays_close(np.array(["a"]), np.array([1.0]), atol=1.0)


def test_integer_ids_beyond_float_precision_are_compared_exactly() -> None:
    big = 2**53
    a = np.array([big, 1], dtype=np.int64)
    b = np.array([big + 1, 1], dtype=np.int64)
    assert a.astype(float).tolist() == b.astype(float).tolist()  # the trap: float conversion hides it
    for atol in (0.0, 1.0, 1e9):
        with pytest.raises(ParityError):
            assert_arrays_close(a, b, atol=atol)
    assert max_abs_diff(a, b) == 1.0
    assert assert_arrays_close(a, a.copy(), atol=0.0) == 0.0
    ua = np.array([2**64 - 1], dtype=np.uint64)
    with pytest.raises(ParityError):
        assert_arrays_close(ua, np.array([2**64 - 2], dtype=np.uint64), atol=10.0)
    with pytest.raises(ParityError):  # through assert_parity too
        assert_parity(lambda x: a, lambda x: b, np.zeros((2, 1)), atol=1e9)
    # strings (labels) are exact as well
    labels = np.array(["spam", "ham"])
    assert assert_arrays_close(labels, labels.copy(), atol=0.0) == 0.0
    with pytest.raises(ParityError):
        assert_arrays_close(labels, np.array(["spam", "hams"]), atol=1e9)


def test_parity_of_ids_and_labels_is_exact_whatever_the_tolerance() -> None:
    ids = np.array([[3, 1, 2]], dtype=np.int64)
    assert assert_arrays_close(ids, ids.astype(np.int32), atol=0.0) == 0.0
    with pytest.raises(ParityError):
        assert_arrays_close(ids, np.array([[3, 2, 1]], dtype=np.int64), atol=10.0)
    with pytest.raises(ParityError):
        assert_arrays_close(np.array([True, False]), np.array([True, True]), atol=10.0)


@pytest.mark.parametrize("atol", [-1.0, float("nan"), float("inf"), True])
def test_parity_refuses_a_meaningless_tolerance(atol: Any) -> None:
    with pytest.raises(ValueError, match="atol"):
        assert_parity(Sum(), Sum(), BATCH, atol=atol)
    with pytest.raises(ValueError, match="atol"):
        assert_arrays_close(np.zeros(2), np.zeros(2), atol=atol)


def test_parity_detects_a_backend_that_mutates_its_input() -> None:
    def mutating(batch: Any) -> Any:
        batch[0, 0] += 1.0
        return batch.sum(axis=1)

    with pytest.raises(ParityError, match="mutated"):
        assert_parity(mutating, Sum(), BATCH, atol=10.0)
    with pytest.raises(ParityError, match="mutated"):
        assert_parity(Sum(), mutating, BATCH, atol=10.0)
    assert BATCH[0, 0] == 0.0  # the caller's batch is untouched either way


def test_parity_takes_backends_or_callables_and_refuses_anything_else() -> None:
    assert assert_parity(Sum(), lambda b: b.sum(axis=1), BATCH, atol=0.0) == 0.0
    with pytest.raises(TypeError):
        assert_parity(Sum(), "not a backend", BATCH, atol=0.0)  # type: ignore[arg-type]


def test_inference_backend_protocol_shape() -> None:
    assert isinstance(Sum(), InferenceBackend)

    class NoWarmup:
        info = info()

        def load(self, bundle_dir: Path, *, threads: int) -> None: ...
        def predict(self, batch: Any) -> Any: ...

    assert not isinstance(NoWarmup(), InferenceBackend)
    params = inspect.signature(InferenceBackend.load).parameters
    assert params["threads"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(params) == ["self", "bundle_dir", "threads"]
    assert list(inspect.signature(InferenceBackend.predict).parameters) == ["self", "batch"]


class BackendPredictor:
    """A Predictor whose inference is delegated to a backend: validate/predict keep the Predictor types
    (records in, one dict per record out), so swapping the backend changes neither."""

    FIELDS = ("x", "y")

    def __init__(self, backend: InferenceBackend) -> None:
        self.backend = backend
        self._info = PredictorInfo(
            case="anomaly_demo",
            candidate="sha256:" + "0" * 64,
            model_id="toy",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="toy-1",
            max_batch=8,
        )

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        errors = [
            {"index": i, "field": f, "error": "must be a finite number"}
            for i, r in enumerate(records)
            for f in self.FIELDS
            if not isinstance(r.get(f), int | float) or isinstance(r.get(f), bool)
        ]
        if len(records) > self._info.max_batch:
            errors.append({"index": -1, "field": "*", "error": "too many records"})
        if errors:
            raise InvalidInput(errors)
        return [{f: float(r[f]) for f in self.FIELDS} for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        out = self.backend.predict(np.array([[r["x"], r["y"]] for r in rows], dtype=np.float64))
        return [{"score": float(s)} for s in out]

    def warmup(self) -> None:
        self.predict([{"x": 0.0, "y": 0.0}])


def test_swapping_the_backend_keeps_predictor_types_and_online_batch_agreement() -> None:
    records = [{"x": float(i), "y": 1.0} for i in range(5)]
    for backend in (Sum(), Sum(dtype=np.float32)):
        predictor = BackendPredictor(backend)
        assert isinstance(predictor, Predictor)
        online = [predictor.predict([r])[0] for r in records]  # one at a time (online)
        batch = predictor.predict(records)  # all at once (batch, async chunk)
        assert [o["score"] for o in online] == [b["score"] for b in batch]
        assert all(isinstance(o["score"], float) for o in batch)
        with pytest.raises(InvalidInput):  # validation is the Predictor's, whatever the backend
            predictor.predict([{"x": "a", "y": 1.0}])
        with pytest.raises(InvalidInput):
            predictor.predict([{"x": 1.0, "y": 1.0}] * 9)
    a = BackendPredictor(Sum()).predict(records)
    b = BackendPredictor(Sum(bias=1e-8)).predict(records)
    xa, xb = (np.array([o["score"] for o in out]) for out in (a, b))
    assert_arrays_close(xa, xb, atol=1e-6)
    with pytest.raises(ParityError):
        assert_arrays_close(xa, xb, atol=1e-9)


# ---------------------------------------------------------------------------------------------------
# S2: the selection report. A numeric cell is a number plus a spike row that has that very number.

NOT_MEASURED = "not_measured"
COLUMNS = ("p50", "p95", "throughput", "rss", "agreement")
VALUE_RE: dict[str, str] = {
    "p50": r"(\d+(?:\.\d+)?) ms",
    "p95": r"(\d+(?:\.\d+)?) ms",
    "throughput": r"(\d+(?:\.\d+)?[Mk]?(?:行|人|枚|文)/s)",
    "rss": r"(\d+) MiB",
    "agreement": r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
}
SPIKE_RE: dict[str, str] = {
    "p50": r"batch-1 p50 (\d+(?:\.\d+)?) ms",
    "p95": r"p95 (\d+(?:\.\d+)?) ms",
    "throughput": r"batch (\d+(?:\.\d+)?[Mk]?(?:行|人|枚|文)/s)",
    "rss": r"RSS (\d+) MiB",
    "agreement": r"最大差 (\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
}
ROW_ID = re.compile(r"\bS[1-5]-\d{2}\b")
NUMBER_WITH_UNIT = re.compile(r"\d[\d.,]*\s*(?:ms|MiB|GiB|MB|倍|行/s|人/s|枚/s|文/s|%)")


def spike_rows(text: str) -> dict[str, tuple[str, str]]:
    """row id -> (status, value cell) of every table row of the spike report."""
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        m = re.match(r"\| (S[1-5]-\d{2}) ", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert m.group(1) not in rows, f"duplicate spike row {m.group(1)}"
        rows[m.group(1)] = (cells[1], cells[2])
    return rows


def section(text: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}.*?(?=^## |\Z)", text, flags=re.M | re.S)
    assert m, f"section {heading!r} missing"
    return m.group(0)


def table_rows(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.startswith("|")]
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[2:]]  # drop header, rule


def check_cell(column: str, cell: str, spike: dict[str, tuple[str, str]]) -> str | None:
    """None when the cell is honest, otherwise the reason."""
    if cell == NOT_MEASURED:
        return None
    m = re.fullmatch(r"failed \[(S\d-\d{2})\]", cell)
    if m:
        row = spike.get(m.group(1))
        return None if row and row[0] == "failed" else f"{cell}: the cited row is not a failed row"
    m = re.fullmatch(rf"{VALUE_RE[column]} \[(S\d-\d{{2}})\]", cell)
    if not m:
        return f"{cell!r}: neither not_measured, failed [row], nor '<value> [row]'"
    value, row_id = m.group(1), m.group(2)
    row = spike.get(row_id)
    if row is None:
        return f"{cell}: spike row {row_id} does not exist"
    if row[0] != "measured":
        return f"{cell}: spike row {row_id} is {row[0]}, not measured"
    found = re.search(SPIKE_RE[column], row[1])
    if not found or found.group(1) != value:
        return f"{cell}: spike row {row_id} has {found.group(1) if found else None} for {column}"
    return None


def selection_table(report: str) -> list[dict[str, str]]:
    rows = []
    for cells in table_rows(section(report, "2. 選定表")):
        assert len(cells) == 9, cells
        rows.append(dict(zip(("family", "model", "kind", "library", *COLUMNS), cells, strict=True)))
    return rows


def validate_selection(report: str, spike: dict[str, tuple[str, str]]) -> list[str]:
    problems = []
    for row in selection_table(report):
        for column in COLUMNS:
            why = check_cell(column, row[column], spike)
            if why:
                problems.append(f"{row['family']}/{row['kind']}/{column}: {why}")
    for row_id in ROW_ID.findall(report):
        if row_id not in spike:
            problems.append(f"cited row {row_id} does not exist in the spike report")
    return problems


@pytest.fixture(scope="module")
def report_text() -> str:
    return REPORT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def spike() -> dict[str, tuple[str, str]]:
    return spike_rows(SPIKE.read_text(encoding="utf-8"))


def test_spike_parser_reads_the_s4_rows(spike: dict[str, tuple[str, str]]) -> None:
    assert spike["S4-02"][0] == "measured"
    assert spike["S4-05"][0] == "failed"
    assert spike["S4-19"][0] == "not_measured"
    assert re.search(SPIKE_RE["p50"], spike["S4-02"][1]) and "0.074" in spike["S4-02"][1]


def test_every_numeric_cell_cites_an_existing_measured_row_with_the_same_number(
    report_text: str, spike: dict[str, tuple[str, str]]
) -> None:
    assert validate_selection(report_text, spike) == []
    rows = selection_table(report_text)
    assert sum(1 for r in rows for c in COLUMNS if re.search(r"\[S4-\d\d\]", r[c])) >= 80  # not vacuous


def test_the_table_covers_every_registered_family_and_allowed_kind(report_text: str) -> None:
    rows = selection_table(report_text)
    for family in FAMILIES:
        assert family in {r["family"] for r in rows}, family
        for kind in ALLOWED_KINDS[family]:
            if kind == "legacy":
                continue
            matching = [r for r in rows if r["family"] == family and r["kind"] == kind]
            assert matching, f"no row for {family}/{kind}"
            assert any(r["p50"].endswith("]") and "failed" not in r["p50"] for r in matching), (family, kind)
    assert {r["kind"] for r in rows} <= BACKEND_KINDS


def test_what_was_not_measured_or_failed_is_not_dressed_as_a_number(
    report_text: str, spike: dict[str, tuple[str, str]]
) -> None:
    rows = selection_table(report_text)
    tfidf = [r for r in rows if r["family"] == "tfidf_linear"]
    assert tfidf and all(r[c] == NOT_MEASURED for r in tfidf for c in COLUMNS)
    hgb_onnx = [r for r in rows if "HistGradientBoosting" in r["model"] and r["kind"] == "onnxruntime"]
    assert len(hgb_onnx) == 1 and all(hgb_onnx[0][c] == "failed [S4-05]" for c in COLUMNS)
    assert spike["S4-05"][0] == "failed"


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("0.074 ms [S4-02]", "0.075 ms [S4-02]", "number differs from the row"),
        ("0.074 ms [S4-02]", "0.074 ms [S4-03]", "number belongs to another row"),
        ("0.074 ms [S4-02]", "0.074 ms [S4-99]", "row does not exist"),
        ("0.074 ms [S4-02]", "0.074 ms", "no source"),
        ("0.074 ms [S4-02]", "0.104 ms [S4-02]", "p95 number in the p50 column"),
        ("9.34M行/s [S4-02]", "9.34M行/s [S4-19]", "row is not_measured"),
        ("194 MiB [S4-02]", "195 MiB [S4-02]", "RSS differs"),
        ("1.8e-07 [S4-03]", "1.8e-08 [S4-03]", "agreement differs"),
        ("failed [S4-05]", "failed [S4-04]", "failed cites a measured row"),
        ("failed [S4-05]", "0.3 ms [S4-05]", "number from a failed row"),
        (
            "| not_measured | not_measured | not_measured | not_measured | not_measured |",
            "| 1.0 ms [S4-02] | not_measured | not_measured | not_measured | not_measured |",
            "number in an unmeasured row (wrong source)",
        ),
        ("0.074 ms [S4-02]", "about 0.07 ms", "a claim without a source"),
    ],
)
def test_a_doctored_selection_table_is_detected(
    report_text: str, spike: dict[str, tuple[str, str]], old: str, new: str, why: str
) -> None:
    assert old in report_text, old
    assert validate_selection(report_text.replace(old, new, 1), spike), why


def test_a_missing_cell_value_is_not_silently_accepted(
    report_text: str, spike: dict[str, tuple[str, str]]
) -> None:
    for column in COLUMNS:
        assert check_cell(column, "", spike)
        assert check_cell(column, "-", spike)
        assert check_cell(column, "measured", spike)
        assert check_cell(column, NOT_MEASURED + " (guess 3 ms)", spike)


def decision_table(report: str) -> dict[str, dict[str, str]]:
    body = section(report, "3. 族ごとの決定")
    first, _, _ = body.partition("### 3.1")
    out = {}
    for cells in table_rows(first):
        assert len(cells) == 7, cells
        out[cells[0]] = dict(
            zip(
                ("family", "default", "optional", "constraints", "rows", "basis", "reason"),
                cells,
                strict=True,
            )
        )
    return out


def kinds_in(cell: str) -> set[str]:
    return set(re.findall(r"`([a-z_]+)`", cell))


def test_decision_defaults_and_options_match_the_registry(report_text: str) -> None:
    decisions = decision_table(report_text)
    assert set(decisions) == set(FAMILIES)
    for family, d in decisions.items():
        assert kinds_in(d["default"]) == {DEFAULT_KIND[family]}, family
        optional = kinds_in(d["optional"])
        assert optional == set(ALLOWED_KINDS[family]) - {DEFAULT_KIND[family], "legacy"}, family
        assert "legacy" in ALLOWED_KINDS[family] or family in {"xgboost", "lightgbm"}


def test_no_decision_rests_on_a_value_that_was_not_measured(
    report_text: str, spike: dict[str, tuple[str, str]]
) -> None:
    rows = selection_table(report_text)
    for family, d in decision_table(report_text).items():
        cited = set(ROW_ID.findall(d["rows"]))
        assert cited <= set(spike), (family, cited - set(spike))
        default = DEFAULT_KIND[family]
        if default == "legacy":
            continue  # nothing new adopted; an unmeasured family keeps the existing path
        measured = {
            rid
            for r in rows
            if r["family"] == family and r["kind"] == default
            for rid in ROW_ID.findall(r["p50"])
            if spike[rid][0] == "measured"
        }
        assert measured and measured & cited, f"{family}: default {default} cites no measured row"
        if "onnxruntime" in kinds_in(d["optional"]):
            onnx_rows = {
                rid
                for r in rows
                if r["family"] == family and r["kind"] == "onnxruntime"
                for rid in ROW_ID.findall(r["p50"])
                if spike[rid][0] == "measured"
            }
            assert onnx_rows & cited, f"{family}: onnxruntime option cites no measured row"
            assert "arm64" in d["constraints"], family
    unmeasured = {r["family"] for r in rows if all(r[c] == NOT_MEASURED for c in COLUMNS)}
    for family in unmeasured:
        assert DEFAULT_KIND[family] == "legacy" and ALLOWED_KINDS[family] == ("legacy",), family


def test_decisions_carry_the_measured_constraints(report_text: str) -> None:
    d = decision_table(report_text)
    assert "HistGradientBoosting" in d["sklearn_tree"]["constraints"]
    assert {"S4-05", "S2-41"} <= set(ROW_ID.findall(d["sklearn_tree"]["rows"]))
    for family in ("xgboost", "lightgbm"):
        assert "torch" in d[family]["constraints"]
        assert {"S2-33", "S2-34"} & set(ROW_ID.findall(d[family]["rows"])), family
    assert ("sklearn_tree", "onnxruntime", "hist_gradient_boosting") in reg.REFUSED_MODELS
    assert {"onnxruntime"} == reg.ARM64_ONLY_KINDS and {"xgboost", "lightgbm"} == reg.TORCH_FREE_KINDS
    assert DEFAULT_KIND["xgboost"] == "xgboost" and DEFAULT_KIND["lightgbm"] == "lightgbm"
    # not a blanket "ONNX everywhere": no family defaults to onnxruntime
    assert "onnxruntime" not in set(DEFAULT_KIND.values())


def test_numbers_appear_only_in_the_cited_table_not_in_the_decision_prose(report_text: str) -> None:
    prose = section(report_text, "3. 族ごとの決定") + section(report_text, "4. serving framework")
    assert NUMBER_WITH_UNIT.findall(prose) == []
    # the detector itself works
    assert NUMBER_WITH_UNIT.findall("ONNXは約18倍速い、RSSは58 MiB")


def test_serving_frameworks_are_recorded_as_a_design_judgement_not_a_measurement(report_text: str) -> None:
    body = section(report_text, "4. serving framework")
    assert "測定していない" in body and "設計" in body and "人の決定" in body
    rows = {c[0]: c for c in table_rows(body.split("- 共通の却下の軸")[0])}
    assert set(rows) == {"BentoML", "MLServer", "Triton", "Ray Serve", "TorchServe", "KServe"}
    for name, cells in rows.items():
        assert cells[-1] == NOT_MEASURED, name
        assert cells[1].startswith("採らない") and len(cells[2]) > 20, name
    assert "Kubernetes" in rows["KServe"][2]


def test_every_decision_says_whether_it_is_measured_or_a_design_judgement(report_text: str) -> None:
    for family, d in decision_table(report_text).items():
        basis = d["basis"]
        assert re.search(r"measured|design judgement|not_measured", basis), (family, basis)
    d = decision_table(report_text)
    # defaulting to native although ONNX measured faster is labelled a design judgement, never "measured"
    for family in ("sklearn_linear", "sklearn_tree", "xgboost", "lightgbm", "recommendation_matrix", "cnn"):
        assert "default: design judgement" in d[family]["basis"], family
    assert d["tfidf_linear"]["basis"] == NOT_MEASURED
    assert d["minilm_embedding"]["basis"].startswith("default: measured")


def test_native_over_measured_onnx_wins_is_stated_as_a_design_judgement_with_its_reasons(
    report_text: str,
) -> None:
    body = section(report_text, "3. 族ごとの決定").partition("### 3.2")[2]
    assert "設計判断" in body and "測定が決めたのではなく" in body
    for reason in ("bit一致", "x86_64", "1.23.2", "変換の工程", "parity許容"):
        assert reason in body, reason


def test_report_states_exactly_what_was_measured_about_boosters_and_torch(
    report_text: str, spike: dict[str, tuple[str, str]]
) -> None:
    body = section(report_text, "3. 族ごとの決定")
    assert "fit（学習）がprocessを落とす" in body
    assert "読込・推論は測っていない" in body and "保守的" in body
    assert "load・warmup・predictの各々で`guard_process`" in body
    # what the cited rows actually measured: fit after torch crashes; no row measured predict after torch
    lines = {
        ln.split("|")[1].split()[0]: ln
        for ln in SPIKE.read_text(encoding="utf-8").splitlines()
        if ln.startswith("| S2-")
    }
    for rid in ("S2-33", "S2-34"):
        assert spike[rid][0] == "measured" and "学習" in lines[rid].split("|")[1], rid
    # the old, wider claim must not come back
    assert "学習・読込・推論する" not in body and "学習・読込・推論は" not in body


def test_report_narrows_onnxruntime_in_sklearn_families_like_the_registry(report_text: str) -> None:
    d = decision_table(report_text)
    assert "LogisticRegressionに限る" in d["sklearn_linear"]["constraints"]
    assert "IsolationForestに限り" in d["sklearn_tree"]["constraints"]
    for family in ("sklearn_linear", "sklearn_tree"):
        assert "model_required" in d[family]["constraints"], family
    assert reg.ONNX_MODELS["sklearn_tree"] == {"isolation_forest"}
    assert reg.ONNX_MODELS["sklearn_linear"] == {"logistic_regression"}
