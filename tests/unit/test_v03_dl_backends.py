"""V03-S3 and the registry/measurement consistency: what the `torch` and `onnxruntime` backends refuse.

S3  an ONNX model with a custom op (in any subgraph too), an external data file, a local function, or a
    pickle/archive stream is refused with a stable reason code BEFORE ONNX Runtime creates a session; a
    non-CPU provider is refused unless the code asks for it, and an explicitly requested provider that
    cannot be used never falls back to the CPU; an MPS failure is never continued on the CPU (a fake
    device); the thread count is bounded by the ACTIVE profile; serving through ONNX Runtime never imports
    torch (a fresh process, with a control that does).
    The registry's V03 decisions follow from the numbers measured on the real weights (`MEASURED`).

The ONNX test models are written by an encoder of this file (an independent, tiny protobuf writer), not by
the code under test, so the reader is checked against bytes it did not produce. Nothing here prints or
stores a real image or text.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory.backends import onnx_backend as ob
from mlops_factory.backends import torch_backend as tb
from mlops_factory.backends.matrix_backend import check_threads
from mlops_factory.backends.registry import (
    ALLOWED_KINDS,
    DEFAULT_KIND,
    FAMILIES,
    ONNX_MODELS,
    BackendMismatch,
    create_backend,
    verify_loaded,
)
from mlops_factory.contracts.manifests import InferenceBackend as Recorded
from mlops_factory.interfaces.predictor import PredictorLoadError

ON_ARM64 = platform.machine().lower() == "arm64"
needs_arm64 = pytest.mark.skipif(not ON_ARM64, reason="onnxruntime is arm64-only (registry host check)")

# --------------------------------------------------------------------------------------------------
# an independent ONNX writer (protobuf wire format, written from onnx.proto)


def varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def fv(num: int, v: int) -> bytes:  # a varint field
    return varint(num << 3) + varint(v)


def fb(num: int, payload: bytes | str) -> bytes:  # a length-delimited field
    raw = payload.encode() if isinstance(payload, str) else payload
    return varint(num << 3 | 2) + varint(len(raw)) + raw


def tensor(
    name: str, values: Sequence[float], *, external: bool = False, flag: bool = True, entries: bool = True
) -> bytes:
    body = fv(1, len(values)) + fv(2, 1) + fb(8, name)
    if external:
        if entries:
            body += fb(13, fb(1, "location") + fb(2, "weights.bin"))
        if flag:
            body += fv(14, 1)
        return body
    return body + fb(9, np.asarray(values, dtype="<f4").tobytes())


def node(op: str, ins: Sequence[str], outs: Sequence[str], *, domain: str = "", attrs: bytes = b"") -> bytes:
    body = b"".join(fb(1, i) for i in ins) + b"".join(fb(2, o) for o in outs) + fb(4, op)
    if domain:
        body += fb(7, domain)
    return body + attrs


def value_info(name: str, dims: Sequence[int | str], elem: int = 1) -> bytes:
    shape = b"".join(fb(1, fv(1, d) if isinstance(d, int) else fb(2, d)) for d in dims)
    return fb(1, name) + fb(2, fb(1, fv(1, elem) + fb(2, shape)))


def graph(
    nodes: Sequence[bytes],
    inits: Sequence[bytes] = (),
    *,
    inputs: Sequence[bytes] | None = None,
    outputs: Sequence[bytes] | None = None,
) -> bytes:
    ins = [value_info("x", ["n", 1, 2, 2])] if inputs is None else list(inputs)
    outs = [value_info("y", ["n", 4])] if outputs is None else list(outputs)
    return (
        b"".join(fb(1, n) for n in nodes)
        + fb(2, "g")
        + b"".join(fb(5, t) for t in inits)
        + b"".join(fb(11, i) for i in ins)
        + b"".join(fb(12, o) for o in outs)
    )


def model(g: bytes, *, domains: Sequence[str] = ("",), functions: Sequence[bytes] = ()) -> bytes:
    opsets = b"".join(fb(8, (fb(1, d) if d else b"") + fv(2, 17)) for d in domains)
    return fv(1, 8) + fb(2, "test") + fb(7, g) + opsets + b"".join(fb(25, f) for f in functions)


W = [1.0, 2.0, 3.0, 4.0]


def good(*, w_external: bool = False, flag: bool = True, entries: bool = True) -> bytes:
    """y = Flatten(x) + w, x (n,1,2,2) -> y (n,4)."""
    return model(
        graph(
            [
                node("Flatten", ["x"], ["f"], attrs=fb(5, fb(1, "axis") + fv(3, 1) + fv(20, 2))),
                node("Add", ["f", "w"], ["y"]),
            ],
            [tensor("w", W, external=w_external, flag=flag, entries=entries)],
        )
    )


@pytest.fixture(autouse=True)
def lite_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


def refusal(data: bytes) -> str:
    backend = ob.OnnxBackend()
    with pytest.raises(ob.OnnxRefused) as err:
        backend.load_bytes(data, threads=1)
    assert backend._session is None  # nothing was loaded
    return str(err.value.reason)


# --------------------------------------------------------------------------------------------------
# the control: the model the refusals are variations of really works


@needs_arm64
def test_the_control_model_loads_and_computes_what_the_graph_says() -> None:
    backend = ob.OnnxBackend()
    backend.load_bytes(good(), threads=2)
    assert backend.layout == ob.IMAGES
    assert backend.info.threads == 2 and backend.info.kind == "onnxruntime" and backend.info.format == "onnx"
    rng = np.random.default_rng(0)
    x = rng.normal(size=(19, 1, 2, 2)).astype("float32")  # 19 = two chunks and a partial one
    out = backend.predict(x)
    assert out.dtype == np.float64 and out.shape == (19, 4)
    np.testing.assert_allclose(out, x.reshape(19, 4) + np.asarray(W, dtype="float32"), atol=1e-6)
    # a row's result does not depend on the other rows of the request (fixed chunks, padded)
    alone = np.concatenate([backend.predict(x[i : i + 1]) for i in range(19)])
    assert np.array_equal(alone, out)
    assert np.array_equal(backend.predict(x[:3]), out[:3])


# --------------------------------------------------------------------------------------------------
# S3: custom ops, external data, local functions, pickles, unreadable bytes


def test_a_custom_op_is_refused_and_the_message_names_no_data() -> None:
    custom = model(
        graph([node("Frobnicate", ["x"], ["y"], domain="com.example")]),
        domains=("", "com.example"),
    )
    assert refusal(custom) == "custom_op"
    # a built-in contrib domain of ONNX Runtime is not the standard ai.onnx domain either
    contrib = model(
        graph([node("Gelu", ["x"], ["y"], domain="com.microsoft")]), domains=("", "com.microsoft")
    )
    assert refusal(contrib) == "custom_op"


def test_a_custom_domain_alone_or_the_ai_onnx_ml_domain_is_refused() -> None:
    only_opset = model(graph([node("Flatten", ["x"], ["y"])]), domains=("", "org.vendor"))
    assert refusal(only_opset) == "custom_op"
    ml = model(graph([node("Normalizer", ["x"], ["y"], domain="ai.onnx.ml")]), domains=("", "ai.onnx.ml"))
    assert refusal(ml) == "custom_op"


def test_a_custom_op_hidden_in_a_subgraph_is_found() -> None:
    inner = graph([node("Frobnicate", ["x"], ["y"], domain="com.example")], inputs=[], outputs=[])
    attr = fb(5, fb(1, "then_branch") + fb(6, inner) + fv(20, 5))
    hidden = model(
        graph(
            [
                node("Flatten", ["x"], ["f"]),
                node("If", ["c"], ["y"], attrs=attr),
            ]
        ),
        domains=("", "com.example"),
    )
    # the opset list names the custom domain too, so also check the node scan on its own
    facts = ob.scan_onnx(hidden)
    assert ("com.example", "Frobnicate") in facts.ops
    only_node = model(graph([node("Flatten", ["x"], ["f"]), node("If", ["c"], ["y"], attrs=attr)]))
    facts = ob.scan_onnx(only_node)
    assert ("com.example", "Frobnicate") in facts.ops
    with pytest.raises(ob.OnnxRefused) as err:
        ob.check_policy(facts)
    assert err.value.reason == "custom_op"


def test_external_data_is_refused_however_it_is_declared() -> None:
    assert refusal(good(w_external=True)) == "external_data"
    assert refusal(good(w_external=True, flag=False)) == "external_data"  # entries without the location flag
    assert refusal(good(w_external=True, entries=False)) == "external_data"  # the location flag alone
    # a tensor inside a Constant node's attribute
    constant = model(
        graph(
            [
                node(
                    "Constant",
                    [],
                    ["w"],
                    attrs=fb(5, fb(1, "value") + fb(5, tensor("w", W, external=True)) + fv(20, 4)),
                ),
                node("Flatten", ["x"], ["f"]),
                node("Add", ["f", "w"], ["y"]),
            ]
        )
    )
    assert refusal(constant) == "external_data"
    # the control: the same constant stored inline is fine
    inline = model(
        graph(
            [
                node("Constant", [], ["w"], attrs=fb(5, fb(1, "value") + fb(5, tensor("w", W)) + fv(20, 4))),
                node("Flatten", ["x"], ["f"]),
                node("Add", ["f", "w"], ["y"]),
            ]
        )
    )
    facts = ob.scan_onnx(inline)
    ob.check_policy(facts)
    assert facts.external_tensors == 0


def test_a_local_function_is_refused() -> None:
    fn = fb(1, "f") + fb(4, "Flatten")
    assert refusal(model(graph([node("Flatten", ["x"], ["y"])]), functions=[fn])) == "local_function"


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_pickle_streams_are_refused_whatever_the_protocol(protocol: int) -> None:
    assert refusal(pickle.dumps({"weights": [1, 2, 3]}, protocol=protocol)) == "pickle"


def test_archives_and_garbage_are_refused() -> None:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:  # what torch.save writes
        z.writestr("data.pkl", pickle.dumps([1]))
    assert refusal(buf.getvalue()) == "pickle"
    assert refusal(b"") == "not_onnx"
    assert refusal(b"hello, this is not a model") == "not_onnx"
    assert refusal(os.urandom(512)) in ("not_onnx", "pickle")


def test_every_truncation_of_a_valid_model_is_refused_cleanly() -> None:
    data = good()
    for cut in range(len(data) - 1):
        try:
            ob.scan_onnx(data[:cut])
        except ob.OnnxRefused:
            continue
        # a prefix may still be a well-formed message (fields end at a boundary); it then has no policy hole
        # that the full model lacks, and the full model has an input and output the prefix may lack
        facts = ob.scan_onnx(data[:cut])
        assert facts.external_tensors == 0


def test_signatures_other_than_one_image_or_token_input_are_refused() -> None:
    two_inputs = model(
        graph(
            [node("Flatten", ["x"], ["y"])],
            inputs=[value_info("x", ["n", 1, 2, 2]), value_info("z", ["n", 1, 2, 2])],
        )
    )
    assert refusal(two_inputs) == "unsupported_signature"
    wrong_type = model(
        graph([node("Flatten", ["x"], ["y"])], inputs=[value_info("x", ["n", 1, 2, 2], elem=11)])
    )
    assert refusal(wrong_type) == "unsupported_signature"
    dynamic_hw = model(graph([node("Flatten", ["x"], ["y"])], inputs=[value_info("x", ["n", 1, "h", "w"])]))
    assert refusal(dynamic_hw) == "unsupported_signature"
    rank3_floats = model(graph([node("Flatten", ["x"], ["y"])], inputs=[value_info("x", ["n", 3, "t"])]))
    assert refusal(rank3_floats) == "unsupported_signature"
    token_ok = model(graph([node("Flatten", ["x"], ["y"])], inputs=[value_info("x", ["n", 3, "t"], elem=7)]))
    assert ob.layout_of(ob.scan_onnx(token_ok).inputs[0]) == ob.TOKENS


def test_the_structural_refusals_come_before_any_session_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """ONNX Runtime would try to read an external file or load a custom op library: it must never be asked."""
    import onnxruntime

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("an InferenceSession was created for a refused model")

    monkeypatch.setattr(onnxruntime, "InferenceSession", boom)
    for bad in (good(w_external=True), pickle.dumps([1]), b"junk"):
        with pytest.raises(ob.OnnxRefused):
            ob.OnnxBackend().load_bytes(bad, threads=1)


@needs_arm64
def test_a_pickle_or_changed_model_file_in_a_bundle_is_refused_by_the_digest_and_the_reader(
    tmp_path: Path,
) -> None:
    def bundle(name: str, data: bytes, digest: str | None = None) -> Path:
        root = tmp_path / name
        (root / "artifacts" / "model").mkdir(parents=True)
        (root / "artifacts" / "model" / "model.onnx").write_bytes(data)
        d = digest or "sha256:" + hashlib.sha256(data).hexdigest()
        (root / "candidate.json").write_text(
            json.dumps({"artifacts": [{"path": "model/model.onnx", "digest": d}]})
        )
        return root

    pkl = pickle.dumps({"a": 1}, protocol=4)
    with pytest.raises(ob.OnnxRefused) as err:
        ob.OnnxBackend().load(bundle("pickled", pkl), threads=1)
    assert err.value.reason == "pickle"
    with pytest.raises(PredictorLoadError, match="digest"):  # the file differs from the candidate's record
        ob.OnnxBackend().load(bundle("changed", good(), digest="sha256:" + "0" * 64), threads=1)
    ok = ob.OnnxBackend()
    ok.load(bundle("fine", good()), threads=1)
    assert ok.predict(np.zeros((1, 1, 2, 2), dtype="float32")).shape == (1, 4)


# --------------------------------------------------------------------------------------------------
# S3: providers


def test_non_cpu_providers_are_refused_unless_asked_for() -> None:
    for providers in (
        ["CoreMLExecutionProvider"],
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        ["Other"],
    ):
        with pytest.raises(ob.OnnxRefused) as err:
            ob.OnnxBackend(providers=providers)
        assert err.value.reason == "non_cpu_provider"
    for bad in ([], ["CPUExecutionProvider", "CPUExecutionProvider"]):
        with pytest.raises(ob.OnnxRefused):
            ob.OnnxBackend(providers=bad)
    assert ob.OnnxBackend().providers == (ob.CPU_PROVIDER,)


def test_the_registry_factory_is_cpu_only_and_candidate_data_cannot_choose() -> None:
    record = Recorded(kind="onnxruntime", library="onnxruntime", version="9", format="onnx")
    if ON_ARM64:
        backend = create_backend("cnn", record)
        assert backend._inner.providers == (ob.CPU_PROVIDER,)  # type: ignore[attr-defined]
    # `providers` is not a field of the record: an extra field is refused when the record is parsed
    with pytest.raises(ValueError):
        Recorded.model_validate(
            {
                "kind": "onnxruntime",
                "library": "onnxruntime",
                "version": "9",
                "format": "onnx",
                "providers": ["x"],
            }
        )


@needs_arm64
def test_an_explicit_provider_that_cannot_be_used_is_not_replaced_by_the_cpu() -> None:
    """ONNX Runtime drops an unavailable provider with a warning and runs on the CPU; we must not."""
    import onnxruntime

    unavailable = "CUDAExecutionProvider"
    assert unavailable not in onnxruntime.get_available_providers()
    for providers in ([unavailable], [unavailable, ob.CPU_PROVIDER]):
        backend = ob.OnnxBackend(providers=providers, allow_non_cpu=True)
        with pytest.warns(UserWarning), pytest.raises(ob.OnnxRefused) as err:
            backend.load_bytes(good(), threads=1)
        assert err.value.reason == "provider_unavailable"
        assert backend._session is None
        with pytest.raises(PredictorLoadError):  # not loaded: it does not predict on the CPU either
            backend.predict(np.zeros((1, 1, 2, 2), dtype="float32"))


@needs_arm64
def test_onnx_session_uses_exactly_the_cpu_provider_and_the_thread_cap() -> None:
    backend = ob.OnnxBackend()
    backend.load_bytes(good(), threads=2)
    session = backend._session
    assert session.get_providers() == [ob.CPU_PROVIDER]
    options = session.get_session_options()
    assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1


# --------------------------------------------------------------------------------------------------
# S3: the ONNX serving path never imports torch (fresh processes)

CHILD = r"""
import json, sys
bundle, kind = sys.argv[1], sys.argv[2]
import numpy as np
if kind == "onnx":
    import mlops_factory.cases.nlp_demo.predictor
    import mlops_factory.cases.vision_demo.predictor  # torch-free imports
    from mlops_factory.backends import onnx_backend
    from mlops_factory.backends.matrix_backend import open_backend
    from mlops_factory.contracts.manifests import InferenceBackend
    import importlib.metadata as md
    version = md.version("onnxruntime")
    rec = InferenceBackend(kind="onnxruntime", library="onnxruntime", version=version, format="onnx")
    path = __import__("pathlib").Path(bundle)
    backend = open_backend("cnn", rec, path, threads=1, allowed_kinds=frozenset({"onnxruntime"}))
    out = backend.predict(np.zeros((3, 1, 2, 2), dtype="float32"))
    shape = list(out.shape)
else:
    from mlops_factory.backends import torch_backend
    b = torch_backend.TorchBackend()
    b.load(__import__("pathlib").Path(bundle), threads=1)
    shape = list(b.predict(np.zeros((3, 1, 28, 28), dtype="float32")).shape)
watch = ("torch", "timm", "transformers", "safetensors", "sentence_transformers")
heavy = sorted(m for m in watch if m in sys.modules)
print(json.dumps({"shape": shape, "heavy": heavy}))
"""


def run_child(bundle: Path, kind: str) -> dict[str, Any]:
    env = {**os.environ, "FACTORY_PROFILE": "lite", "FACTORY_NO_NETWORK": "1"}
    env.pop("OMP_NUM_THREADS", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", CHILD, str(bundle), kind],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    out: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


def write_bundle(root: Path, rel: str, data: bytes, model_id: str = "x") -> Path:
    target = root / "artifacts" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    (root / "candidate.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "artifacts": [{"path": rel, "digest": "sha256:" + hashlib.sha256(data).hexdigest()}],
            }
        )
    )
    return root


@needs_arm64
def test_serving_through_onnxruntime_never_imports_torch_and_the_detector_is_not_blind(
    tmp_path: Path,
) -> None:
    onnx_bundle = write_bundle(tmp_path / "onnx", "model/model.onnx", good())
    served = run_child(onnx_bundle, "onnx")
    assert served["shape"] == [3, 4]
    assert served["heavy"] == []  # torch, timm, transformers and safetensors were never imported
    # control: the same detector sees torch when the torch backend runs
    net_bundle = write_small_cnn_bundle(tmp_path / "torch")
    torch_run = run_child(net_bundle, "torch")
    assert torch_run["shape"] == [3, 10]
    assert "torch" in torch_run["heavy"]


# --------------------------------------------------------------------------------------------------
# S3: torch backend refusals, thread limit, the device rule


def small_cnn_bytes(channels: Sequence[int] = (2, 3), seed: int = 0) -> tuple[bytes, Any]:
    import torch

    from mlops_factory.cases.vision_demo import cnn
    from mlops_factory.cases.vision_demo.runtime import seeded_init

    net = cnn.build(channels)
    seeded_init(net, torch.Generator().manual_seed(seed))
    net.eval()
    return cnn.to_bytes(net, {"part": "cnn", "preprocess_digest": "sha256:" + "1" * 64}), net


def write_small_cnn_bundle(root: Path, channels: Sequence[int] = (2, 3)) -> Path:
    data, _net = small_cnn_bytes(channels)
    return write_bundle(root, "model/model.safetensors", data, "small-cnn")


def test_torch_refuses_pickles_wrong_weights_and_remote_code() -> None:
    with pytest.raises(tb.TorchRefused) as err:
        tb.build_small_cnn(pickle.dumps({"0.weight": 1}, protocol=4))
    assert err.value.reason == "bad_weights"
    data, _ = small_cnn_bytes()
    with pytest.raises(tb.TorchRefused):  # a header that is cut short
        tb.build_small_cnn(data[:10])
    with pytest.raises(tb.TorchRefused) as err2:
        tb.build_minilm(b"", json.dumps({"model_type": "bert", "auto_map": {"AutoModel": "x.Y"}}).encode())
    assert err2.value.reason == "bad_config"
    with pytest.raises(tb.TorchRefused):
        tb.build_minilm(b"", json.dumps({"model_type": "gpt2"}).encode())
    with pytest.raises(tb.TorchRefused):
        tb.build_minilm(b"", b"not json")


def test_a_bundle_file_that_differs_from_its_digest_or_is_unlisted_is_refused(tmp_path: Path) -> None:
    root = write_small_cnn_bundle(tmp_path / "b")
    model_id, files = tb.read_bundle_files(root)
    assert model_id == "small-cnn" and list(files) == ["model/model.safetensors"]
    (root / "artifacts/model/model.safetensors").write_bytes(b"tampered")
    with pytest.raises(PredictorLoadError, match="digest"):
        tb.read_bundle_files(root)
    other = write_bundle(tmp_path / "o", "model/model.safetensors", b"x", model_id="something-else")
    with pytest.raises(PredictorLoadError, match="not a model"):
        tb.read_bundle_files(other)
    unlisted = write_bundle(tmp_path / "u", "model/other.safetensors", b"x", model_id="small-cnn")
    with pytest.raises(PredictorLoadError, match="lists no artifact"):
        tb.read_bundle_files(unlisted)


def test_the_thread_limit_is_the_active_profile_for_both_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_small_cnn_bundle(tmp_path / "b")
    # lite: 2 threads
    for bad in (0, 3, -1, True, 2.0, "2"):
        with pytest.raises(PredictorLoadError):
            tb.TorchBackend().load(root, threads=bad)  # type: ignore[arg-type]
        with pytest.raises(PredictorLoadError):
            ob.OnnxBackend().load_bytes(good(), threads=bad)  # type: ignore[arg-type]
    monkeypatch.setenv("FACTORY_PROFILE", "standard")  # 4 threads
    assert check_threads(4) == 4
    with pytest.raises(PredictorLoadError):
        check_threads(5)
    monkeypatch.delenv("FACTORY_PROFILE")  # undetermined: 1
    monkeypatch.setattr("mlops_factory.backends.matrix_backend.active_profile", lambda environ=None: None)
    with pytest.raises(PredictorLoadError, match="FACTORY_PROFILE"):
        tb.TorchBackend().load(root, threads=2)
    assert check_threads(1) == 1


def test_torch_runs_inside_the_loaded_thread_count_and_restores_the_process_setting(tmp_path: Path) -> None:
    import torch

    root = write_small_cnn_bundle(tmp_path / "b")
    backend = tb.TorchBackend()
    backend.load(root, threads=2)
    assert backend.info.threads == 2 and backend.device == "cpu" and backend.family == "cnn"
    seen: list[int] = []
    backend.module.register_forward_hook(lambda *_a: seen.append(torch.get_num_threads()))
    before = torch.get_num_threads()
    torch.set_num_threads(1 if before != 1 else 2)
    outside = torch.get_num_threads()
    try:
        out = backend.predict(np.zeros((9, 1, 28, 28), dtype="float32"))
        assert out.shape == (9, 10) and out.dtype == np.float64
        assert seen == [2, 2]  # two fixed chunks, each inside the loaded count
        assert torch.get_num_threads() == outside  # restored
    finally:
        torch.set_num_threads(before)


def test_torch_batches_are_chunked_and_do_not_depend_on_the_neighbours(tmp_path: Path) -> None:
    backend = tb.TorchBackend()
    backend.load(write_small_cnn_bundle(tmp_path / "b"), threads=1)
    x = np.random.default_rng(1).normal(size=(11, 1, 28, 28)).astype("float32")
    full = backend.predict(x)
    assert np.array_equal(np.concatenate([backend.predict(x[i : i + 1]) for i in range(11)]), full)
    assert np.array_equal(backend.predict(x[3:8]), full[3:8])
    for bad in (x.astype("float64"), x[:, 0], x[:, :, :14], np.where(x > 1, np.nan, x).astype("float32")):
        with pytest.raises(ValueError):
            backend.predict(bad)


class FakeDevice(tb.DeviceOps):  # type: ignore[misc]
    """A device that is "available" and fails on demand, recording every placement."""

    def __init__(self, *, available: bool = True, fail_on: int | None = None) -> None:
        self.is_available = available
        self.fail_on = fail_on
        self.placed: list[str] = []

    def available(self, device: str) -> bool:
        return device == "cpu" or self.is_available

    def place(self, obj: Any, device: str) -> Any:
        self.placed.append(device)
        if device != "cpu" and self.fail_on is not None and len(self.placed) >= self.fail_on:
            raise RuntimeError("MPS backend out of memory (simulated)")
        return obj  # the "device" is the CPU underneath; only the policy is under test


def test_device_selection_never_falls_back() -> None:
    fake = FakeDevice(available=False)
    assert tb.select_device("cpu", fake, {}) == "cpu"
    with pytest.raises(tb.DeviceUnavailable, match="no fallback"):
        tb.select_device("mps", fake, {})
    with pytest.raises(tb.DeviceUnavailable):
        tb.select_device("cuda", FakeDevice(), {})
    assert tb.select_device("mps", FakeDevice(), {}) == "mps"
    for value in ("1", "true", "yes"):  # PyTorch would run unsupported ops on the CPU silently
        with pytest.raises(tb.DeviceUnavailable, match="FALLBACK"):
            tb.select_device("mps", FakeDevice(), {"PYTORCH_ENABLE_MPS_FALLBACK": value})
    assert tb.select_device("mps", FakeDevice(), {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}) == "mps"


def test_an_mps_failure_is_not_continued_on_the_cpu(tmp_path: Path) -> None:
    root = write_small_cnn_bundle(tmp_path / "b")
    x = np.zeros((2, 1, 28, 28), dtype="float32")
    # not available: load refuses (and nothing was placed anywhere)
    off = FakeDevice(available=False)
    with pytest.raises(tb.DeviceUnavailable):
        tb.TorchBackend(device="mps", ops=off, environ={}).load(root, threads=1)
    assert off.placed == []
    # failing while placing the model
    at_load = FakeDevice(fail_on=1)
    with pytest.raises(tb.DeviceFailure):
        tb.TorchBackend(device="mps", ops=at_load, environ={}).load(root, threads=1)
    assert at_load.placed == ["mps"]  # one attempt, no second try on "cpu"
    # failing during a request: the failure is raised, later calls refuse, nothing is retried on the CPU
    dev = FakeDevice(
        fail_on=3
    )  # placement of the model (1), a first request (2) ok, a second request fails (3)
    backend = tb.TorchBackend(device="mps", ops=dev, environ={})
    backend.load(root, threads=1)
    assert backend.device == "mps"
    first = backend.predict(x)
    assert first.shape == (2, 10)
    with pytest.raises(tb.DeviceFailure):
        backend.predict(x)
    placed = list(dev.placed)
    with pytest.raises(tb.DeviceFailure, match="not continued on the CPU"):
        backend.predict(x)
    assert dev.placed == placed and "cpu" not in dev.placed  # nothing was placed or run on the CPU
    # an explicit CPU backend is a new object and works
    cpu = tb.TorchBackend()
    cpu.load(root, threads=1)
    assert cpu.device == "cpu" and np.array_equal(cpu.predict(x), first)


def test_the_registry_factory_always_builds_a_cpu_backend(tmp_path: Path) -> None:
    from mlops_factory.backends.torch_backend import make_torch_backend

    backend = make_torch_backend()
    backend.load(write_small_cnn_bundle(tmp_path / "b"), threads=1)
    assert backend.device == "cpu"  # type: ignore[attr-defined]
    assert backend.info.kind == "torch" and backend.info.format == "safetensors"


def test_a_backend_record_that_differs_from_what_loaded_is_refused(tmp_path: Path) -> None:
    backend = tb.TorchBackend()
    backend.load(write_small_cnn_bundle(tmp_path / "b"), threads=1)
    info = backend.info
    exact = Recorded(kind="torch", library=info.library, version=info.version, format="safetensors")
    assert verify_loaded("cnn", exact, info) == "torch"
    for change in ({"version": info.version + ".1"}, {"library": "pytorch"}):
        wrong = Recorded(**{**exact.model_dump(), **change})
        with pytest.raises(BackendMismatch):
            verify_loaded("cnn", wrong, info)


# --------------------------------------------------------------------------------------------------
# the layout rules that both backends share


def test_token_rows_need_a_mask_of_ones_then_zeros() -> None:
    ok = np.asarray(
        [[[5, 6, 7, 0], [1, 1, 1, 0], [0, 0, 0, 0]], [[5, 6, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]],
        dtype=np.int64,
    )
    assert ob.token_lengths(ok) == [3, 2]
    for bad_mask in ([1, 0, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1], [2, 1, 0, 0]):
        bad = ok.copy()
        bad[0, 1] = bad_mask
        with pytest.raises(ValueError):
            ob.token_lengths(bad)
    with pytest.raises(ValueError):
        ob.check_tokens(ok.astype(np.int32))
    with pytest.raises(ValueError):
        ob.check_tokens(ok[:, :2])


def test_chunk_constants_equal_the_vision_runtime() -> None:
    from mlops_factory.cases.vision_demo.runtime import CHUNK

    assert ob.CHUNK == tb.CHUNK == CHUNK


# --------------------------------------------------------------------------------------------------
# registry / measurement consistency
#
# MEASURED holds the numbers measured on the REAL weights (task V03, 2026-11-21): the frozen M5 small-cnn
# and minilm bundles, and the trained MobileNet head on the fetched backbone. Each value is the median of
# three fresh processes (lite profile: 2 threads, MiniLM 1 as the legacy encoder), 300 batch-1 calls.
# Agreement is measured on synthetic inputs (random images, neutral words), not on real data.

MEASURED: dict[str, dict[str, float | bool]] = {
    "small-cnn": {
        "p50_torch_ms": 0.584,
        "p50_onnx_ms": 0.157,
        "thr_torch": 13722.7,
        "thr_onnx": 49025.9,
        "rss_torch_mib": 213.1,
        "rss_onnx_mib": 73.8,
        "max_abs_diff": 3.8147e-06,
        "atol": 1e-4,
        "label_agreement": 1.0,
        "serving_needs_torch_for_onnx": False,
    },
    "mobilenetv3-transfer": {
        "p50_torch_ms": 79.434,
        "p50_onnx_ms": 18.453,
        "thr_torch": 111.2,
        "thr_onnx": 422.7,
        "rss_torch_mib": 431.7,
        "rss_onnx_mib": 156.4,
        "max_abs_diff": 1.7166e-05,
        "atol": 1e-4,
        "label_agreement": 1.0,
        "serving_needs_torch_for_onnx": True,  # the preprocessing (bicubic resize) is torch work
    },
    "minilm-logreg": {
        "p50_torch_ms": 3.418,
        "p50_onnx_ms": 3.431,
        "thr_torch": 309.9,
        "thr_onnx": 306.0,
        "rss_torch_mib": 636.2,
        "rss_onnx_mib": 339.0,
        "max_abs_diff": 1.9744e-07,
        "atol": 1e-5,
        "label_agreement": 1.0,
        "serving_needs_torch_for_onnx": False,
    },
}
MATERIAL = 3.0  # the project's own rule (m7-serving-selection.md 1): only ~3x differences are evidence


def onnx_default_allowed(m: dict[str, float | bool]) -> bool:
    """The V03 adoption rule: parity within tolerance AND a material (>= 3x) gain in batch-1 latency, batch
    throughput or RSS AND no torch needed at serving."""
    parity = float(m["max_abs_diff"]) <= float(m["atol"]) and float(m["label_agreement"]) == 1.0
    gain = (
        float(m["p50_torch_ms"]) / float(m["p50_onnx_ms"]) >= MATERIAL
        or float(m["thr_onnx"]) / float(m["thr_torch"]) >= MATERIAL
        or float(m["rss_torch_mib"]) / float(m["rss_onnx_mib"]) >= MATERIAL
    )
    return parity and gain and not bool(m["serving_needs_torch_for_onnx"])


def test_the_measured_numbers_decide_which_models_qualify_for_an_onnx_default() -> None:
    verdict = {k: onnx_default_allowed(v) for k, v in MEASURED.items()}
    assert verdict == {"small-cnn": True, "mobilenetv3-transfer": False, "minilm-logreg": False}
    for model_id, m in MEASURED.items():  # every measured conversion is inside its tolerance
        assert float(m["max_abs_diff"]) <= float(m["atol"]), model_id
        assert float(m["label_agreement"]) == 1.0, model_id
    # the tolerances are the ones the backend defines (no case contract states one)
    assert MEASURED["small-cnn"]["atol"] == MEASURED["mobilenetv3-transfer"]["atol"] == tb.PARITY_ATOL["cnn"]
    assert MEASURED["minilm-logreg"]["atol"] == tb.PARITY_ATOL["minilm_embedding"]
    assert set(tb.PARITY_ATOL) <= set(FAMILIES)


def test_the_registry_follows_the_measurements() -> None:
    """The `cnn` registry family holds the small CNN and MobileNet. Its default is ONNX only if EVERY model
    of the family qualifies (a family default must hold for all of them); MobileNet does not (its
    preprocessing needs torch), and MiniLM shows no gain of 3x. So both families keep `torch` as the default
    and allow `onnxruntime` as an explicit, per-candidate choice. The small CNN qualifies on its own: that is
    a recommendation for a human to split the family, not a registry fact."""
    cnn_family = ("small-cnn", "mobilenetv3-transfer")
    family_default_onnx = all(onnx_default_allowed(MEASURED[m]) for m in cnn_family)
    assert not family_default_onnx
    assert DEFAULT_KIND["cnn"] == ("onnxruntime" if family_default_onnx else "torch")
    assert DEFAULT_KIND["minilm_embedding"] == (
        "onnxruntime" if onnx_default_allowed(MEASURED["minilm-logreg"]) else "torch"
    )
    for family in ("cnn", "minilm_embedding"):
        assert {"torch", "onnxruntime", "legacy"} == set(ALLOWED_KINDS[family])
        assert family not in ONNX_MODELS  # no narrowing: the models of these families were all measured
    # nothing was measured for TF-IDF + LogisticRegression: it stays on the legacy path
    assert ALLOWED_KINDS["tfidf_linear"] == ("legacy",) and DEFAULT_KIND["tfidf_linear"] == "legacy"


def test_the_rule_is_not_vacuous() -> None:
    """Flip each condition of the rule on the measured small CNN and the verdict must change."""
    base = dict(MEASURED["small-cnn"])
    assert onnx_default_allowed(base)
    assert not onnx_default_allowed({**base, "max_abs_diff": 1.0})  # parity
    assert not onnx_default_allowed({**base, "label_agreement": 0.99})
    assert not onnx_default_allowed({**base, "serving_needs_torch_for_onnx": True})  # torch at serving
    assert not onnx_default_allowed(
        {**base, "p50_onnx_ms": 0.5, "thr_onnx": 15000.0, "rss_onnx_mib": 150.0}
    )  # no gain


def test_the_measured_constants_are_the_medians_of_the_recorded_runs() -> None:
    """MEASURED above is not typed from memory: it equals the medians of docs/dev/report/m7-v03/bench.jsonl
    and the conversion numbers of prep.json (3 fresh processes per model and backend)."""
    import statistics

    evidence = Path(__file__).resolve().parents[2] / "docs" / "dev" / "report" / "m7-v03"
    rows = [json.loads(line) for line in (evidence / "bench.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 18
    prep = json.loads((evidence / "prep.json").read_text())
    key = {"cnn": "small-cnn", "mobilenet": "mobilenetv3-transfer", "minilm": "minilm-logreg"}
    for short, model_id in key.items():
        t = [r for r in rows if r["model"] == short and r["backend"] == "torch"]
        o = [r for r in rows if r["model"] == short and r["backend"] == "onnx"]
        assert len(t) == len(o) == 3
        assert all(r["torch_imported"] for r in t) and not any(r["torch_imported"] for r in o)
        med = statistics.median
        m = MEASURED[model_id]
        assert m["p50_torch_ms"] == med(r["p50_ms"] for r in t)
        assert m["p50_onnx_ms"] == med(r["p50_ms"] for r in o)
        assert m["thr_torch"] == med(r["batch32_items_per_s"] for r in t)
        assert m["thr_onnx"] == med(r["batch32_items_per_s"] for r in o)
        assert m["rss_torch_mib"] == med(r["rss_after_load_mib"] for r in t)
        assert m["rss_onnx_mib"] == med(r["rss_after_load_mib"] for r in o)
        assert float(m["max_abs_diff"]) == pytest.approx(prep[model_id]["max_abs_diff"], rel=1e-3)
        assert (
            m["atol"] == prep[model_id]["atol"] and prep[model_id]["label_agreement"] == m["label_agreement"]
        )
