"""The `torch` backend: PyTorch CPU models whose weights are safetensors (never pickle), and the build-time
conversion to ONNX (V03, ADR-0070).

Torch is imported lazily (inside methods), so this module can be imported by a process that never runs a
torch model. The ONNX *serving* path is `onnx_backend.py`, which never imports torch; the conversion helpers
below run in a torch process at build time (`convert_small_cnn`, `convert_with_exporter`).

Models (a closed table keyed by the candidate's `model_id`; candidate data never names a class or a module):

* `small-cnn` (`model/model.safetensors`): the two-block CNN of `cases.vision_demo.cnn`, channels read from
  the tensor shapes, rebuilt by that module's own `load`; input float32 `(n, 1, 28, 28)` (already
  normalised by the Predictor), output `(n, 10)` logits as float64;
* `mobilenetv3-transfer` (`model/backbone.safetensors` + `model/head.safetensors`): the frozen timm
  MobileNetV3-Small backbone and the trained head, rebuilt by `cases.vision_demo.transfer`; the backbone
  must be the one the head was trained on; input float32 `(n, 3, s, s)`, output `(n, 10)` logits;
* `minilm-logreg` (`model/encoder/model.safetensors` + `model/encoder/config.json`): the frozen MiniLM
  encoder (BERT, mean pooling, L2 normalisation) built from config + weights exactly as the legacy
  `cases.nlp_demo.encoder.Encoder` does; input int64 `(n, 3, t)` (ids, attention mask, token types; zero
  padded), output `(n, 384)` embeddings as float64. Each text runs alone on its own unpadded length.

Computation is the legacy computation: fixed chunks of `CHUNK` images (the last padded) inside the model's
thread count (`vision.runtime.torch_threads`, restored afterwards), one text per forward pass; so the same
weights give the same numbers as the legacy Predictors and a result does not depend on the other items of
a request.

Threads: `load(threads=N)` refuses anything outside 1..the ACTIVE profile's `cpu_threads`
(`matrix_backend.check_threads`) and N is the count used inside every call.

Device: CPU by default. `device="mps"` is an explicit choice of the code that builds the backend (the
registry's factory is CPU-only; candidate data cannot choose it). It needs a successful availability check
and refuses `PYTORCH_ENABLE_MPS_FALLBACK` (PyTorch would silently run unsupported ops on the CPU). A failure
on the device raises `DeviceFailure`, the backend then refuses every later call and is NOT continued on the
CPU: a CPU run is a new backend built explicitly (docs/design/02-mac-runtime.md).

Conversion to ONNX (build time): `convert_small_cnn` writes the ONNX graph of the small CNN itself (a closed
set of standard ops, no `onnx` package needed); `convert_with_exporter` uses `torch.onnx.export` (the
TorchScript exporter, `dynamo=False`; it needs the `onnx` package, which is not a locked dependency: without
it `ConversionUnavailable` is raised, never a silent skip). Both run `check_conversion`: the ONNX file passes
the serving backend's own policy checks (no custom op, no external data) and its outputs agree with the
torch outputs within `PARITY_ATOL` and with the same labels; the measured numbers are returned
(`ParityReport`). `PARITY_ATOL` is defined here because no case contract states a tolerance for
backend-to-backend agreement: float32 logits/embeddings measured at 1e-7 on random weights (spike S4-16,
S4-18); the bound leaves ~100x headroom for real weights and is checked against the measured value on
every conversion.
"""

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from mlops_factory.backends import onnx_backend as ob
from mlops_factory.backends.matrix_backend import MAX_MODEL_BYTES, _read_regular, check_threads
from mlops_factory.backends.registry import (
    BackendError,
    BackendInfo,
    BackendUnavailable,
    Batch,
    InferenceBackend,
    ParityError,
    assert_parity,
    backend_factory,
)
from mlops_factory.canonical import CanonicalError, digest_bytes, loads_strict
from mlops_factory.interfaces.predictor import PredictorLoadError

LIBRARY: Final = "torch"
FORMAT: Final = "safetensors"
CHUNK: Final = 8  # = cases.vision_demo.runtime.CHUNK (a test keeps them equal)
OPSET: Final = 17
# Explicit agreement bounds (see the module docstring): family -> max abs difference allowed.
PARITY_ATOL: Final[Mapping[str, float]] = MappingProxyType({"cnn": 1e-4, "minilm_embedding": 1e-5})
OFFLINE_ENV: Final = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
SMALL_CNN, MOBILENET, MINILM = "small-cnn", "mobilenetv3-transfer", "minilm-logreg"
# model id -> (registry family, files read from the bundle)
MODELS: Final[Mapping[str, tuple[str, tuple[str, ...]]]] = MappingProxyType(
    {
        SMALL_CNN: ("cnn", ("model/model.safetensors",)),
        MOBILENET: ("cnn", ("model/backbone.safetensors", "model/head.safetensors")),
        MINILM: ("minilm_embedding", ("model/encoder/model.safetensors", "model/encoder/config.json")),
    }
)
CNN_KEYS: Final = frozenset({"0.weight", "0.bias", "3.weight", "3.bias", "7.weight", "7.bias"})
N_CLASSES: Final = 10


class TorchRefused(BackendError):
    """A file or model that the torch backend does not serve; `reason` is a stable code."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


class DeviceUnavailable(BackendUnavailable):
    """The requested device cannot be used (not available, an unknown name, or a silent-fallback setting)."""


class DeviceFailure(BackendError):
    """A run on a non-CPU device failed. It is NOT retried on the CPU; the backend refuses later calls."""


class ConversionUnavailable(BackendUnavailable):
    """The ONNX conversion needs a package that is not installed (reported, never skipped)."""


class ConversionRefused(BackendError):
    """The model is outside what the converter handles."""


# ---------------------------------------------------------------------------------------------------
# device policy (testable without a device: `DeviceOps` is injectable)


class DeviceOps:
    """How the backend asks torch about a device and moves things onto it. The default talks to torch; a
    test passes a fake with the same two methods."""

    def available(self, device: str) -> bool:
        if device == "cpu":
            return True
        import torch

        return bool(device == "mps" and torch.backends.mps.is_built() and torch.backends.mps.is_available())

    def place(self, obj: Any, device: str) -> Any:
        return obj if device == "cpu" else obj.to(device)


def select_device(requested: str, ops: DeviceOps, environ: Mapping[str, str] | None = None) -> str:
    """The device to run on. `cpu` always; `mps` only after an availability check and without the
    PyTorch CPU-fallback switch. Anything else is refused; there is no fallback to the CPU here."""
    env = os.environ if environ is None else environ
    if requested == "cpu":
        return "cpu"
    if requested != "mps":
        raise DeviceUnavailable(f"device {requested!r} is not served (cpu, or an explicit mps)")
    if env.get("PYTORCH_ENABLE_MPS_FALLBACK", "") not in ("", "0"):
        raise DeviceUnavailable(
            "PYTORCH_ENABLE_MPS_FALLBACK would run unsupported MPS ops silently on the CPU; refused"
        )
    if not ops.available("mps"):
        raise DeviceUnavailable("mps was requested but is not available; no fallback to the CPU")
    return "mps"


# ---------------------------------------------------------------------------------------------------
# reading the bundle


def read_bundle_files(bundle_dir: Path, wanted: Sequence[str] | None = None) -> tuple[str, dict[str, bytes]]:
    """(model id, {artifact path: verified bytes}) of the bundle's candidate.json. Each file is read once and
    must equal the digest the candidate records; the model id must be one of `MODELS`."""
    try:
        doc = loads_strict((Path(bundle_dir) / "candidate.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, CanonicalError):
        raise PredictorLoadError("the bundle's candidate.json cannot be read") from None
    model_id = doc.get("model_id") if isinstance(doc, dict) else None
    artifacts = doc.get("artifacts") if isinstance(doc, dict) else None
    if not isinstance(model_id, str) or model_id not in MODELS or not isinstance(artifacts, list):
        raise PredictorLoadError("the candidate is not a model the torch backend serves")
    paths = tuple(wanted) if wanted is not None else MODELS[model_id][1]
    by_path = {a.get("path"): a for a in artifacts if isinstance(a, dict)}
    out: dict[str, bytes] = {}
    for rel in paths:
        entry = by_path.get(rel)
        if entry is None or not isinstance(entry.get("digest"), str):
            raise PredictorLoadError(f"the candidate lists no artifact {rel}")
        data = _read_regular(Path(bundle_dir) / "artifacts" / rel, MAX_MODEL_BYTES)
        if digest_bytes(data) != entry["digest"]:
            raise PredictorLoadError(f"{rel} does not match its digest in the candidate")
        out[rel] = data
    return model_id, out


# ---------------------------------------------------------------------------------------------------
# the torch models


def _safetensors_shapes(data: bytes) -> dict[str, tuple[int, ...]]:
    import json

    if len(data) < 8:
        raise TorchRefused("bad_weights", "the safetensors header is truncated")
    n = int.from_bytes(data[:8], "little")
    if n <= 0 or 8 + n > len(data):
        raise TorchRefused("bad_weights", "the safetensors header length is invalid")
    try:
        header = json.loads(data[8 : 8 + n])
    except ValueError:
        raise TorchRefused("bad_weights", "the safetensors header is not JSON") from None
    if not isinstance(header, dict):
        raise TorchRefused("bad_weights", "the safetensors header is not an object")
    return {k: tuple(int(d) for d in v["shape"]) for k, v in header.items() if k != "__metadata__"}


def build_small_cnn(data: bytes) -> tuple[Any, dict[str, Any]]:
    """The CNN of `cases.vision_demo.cnn` from its safetensors bytes (channels read from tensor shapes)."""
    from mlops_factory.cases.vision_demo import cnn
    from mlops_factory.cases.vision_demo.artifacts import ArtifactError

    shapes = _safetensors_shapes(data)
    if set(shapes) != CNN_KEYS:
        raise TorchRefused("bad_weights", "the weights are not those of the small CNN")
    channels = [shapes["0.weight"][0], shapes["3.weight"][0]]
    try:
        return cnn.load(data, channels)
    except (ArtifactError, ValueError, RuntimeError) as exc:
        raise TorchRefused("bad_weights", f"small-cnn weights do not fit ({type(exc).__name__})") from None


def build_mobilenet(backbone: bytes, head: bytes) -> Any:
    from mlops_factory.cases.vision_demo import transfer
    from mlops_factory.cases.vision_demo.artifacts import ArtifactError

    shapes = _safetensors_shapes(head)
    if set(shapes) != {"weight", "bias"} or len(shapes["weight"]) != 2 or shapes["weight"][0] != N_CLASSES:
        raise TorchRefused("bad_weights", "the head weights are not a Linear(num_features, 10)")
    features = shapes["weight"][1]
    try:
        head_net, meta = transfer.load_head(head, features)
        if meta.get("backbone_weights_digest") != digest_bytes(backbone):
            raise TorchRefused(
                "backbone_mismatch", "the bundled backbone is not the one the head was trained on"
            )
        net, _info = transfer.build_backbone(backbone, features)
    except (ArtifactError, ValueError, RuntimeError) as exc:
        raise TorchRefused("bad_weights", f"mobilenet weights do not fit ({type(exc).__name__})") from None
    return transfer.TransferNet(net, head_net)


@functools.cache
def _embedder_class() -> Any:
    import torch
    from torch import nn

    class MiniLMEmbedder(nn.Module):
        """tokens `(n, 3, t)` int64 -> mean-pooled, L2-normalised `(n, dim)` (the legacy encoder's ops)."""

        def __init__(self, bert: Any) -> None:
            super().__init__()
            self.bert = bert

        def forward(self, tokens: Any) -> Any:
            ids, mask, types = tokens[:, 0], tokens[:, 1], tokens[:, 2]
            hidden = self.bert(input_ids=ids, attention_mask=mask, token_type_ids=types).last_hidden_state
            m = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            return torch.nn.functional.normalize(pooled, p=2, dim=1)

    return MiniLMEmbedder


def build_minilm(weights: bytes, config: bytes) -> Any:
    """The frozen encoder as `cases.nlp_demo.encoder.Encoder._build` builds it: BertModel from the config,
    strict weights (only `embeddings.position_ids` may be extra), eval mode, no gradients, offline."""
    from mlops_factory.cases.nlp_demo.encoder import IGNORED_WEIGHT_KEYS, scoped_env

    try:
        cfg = loads_strict(config.decode("utf-8"))
    except (ValueError, CanonicalError):
        raise TorchRefused("bad_config", "config.json is not valid JSON") from None
    if not isinstance(cfg, dict) or cfg.get("model_type") != "bert" or "auto_map" in cfg:
        raise TorchRefused("bad_config", "config.json is not a plain BERT config (remote code is refused)")
    with scoped_env(OFFLINE_ENV):
        from safetensors.torch import load as load_tensors
        from transformers import BertConfig, BertModel

        try:
            state = load_tensors(weights)
            bert = BertModel(BertConfig.from_dict(cfg), add_pooling_layer=True)
            unexpected = sorted(set(state) - set(bert.state_dict()) - IGNORED_WEIGHT_KEYS)
            if unexpected:
                raise TorchRefused(
                    "bad_weights", f"{len(unexpected)} tensors are not part of the BERT encoder"
                )
            bert.load_state_dict(
                {k: v for k, v in state.items() if k not in IGNORED_WEIGHT_KEYS}, strict=True
            )
        except TorchRefused:
            raise
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise TorchRefused("bad_weights", f"encoder weights do not fit ({type(exc).__name__})") from None
    bert.eval()  # type: ignore[no-untyped-call]
    for p in bert.parameters():
        p.requires_grad_(False)
    embedder = _embedder_class()(bert)
    embedder.eval()
    return embedder


# ---------------------------------------------------------------------------------------------------
# the backend


class TorchBackend:
    def __init__(
        self,
        *,
        device: str = "cpu",
        ops: DeviceOps | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._ops = ops or DeviceOps()
        self._device_name = device
        self._environ = environ
        self._device = "cpu"
        self._net: Any = None
        self._model_id = ""
        self._layout = ""
        self._image_channels = 0
        self._threads = 0
        self._failure: DeviceFailure | None = None
        self._info: BackendInfo | None = None
        self._lock = threading.Lock()

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            import torch

            return BackendInfo("torch", LIBRARY, str(torch.__version__), FORMAT)
        return self._info

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_id(self) -> str:
        self._loaded()
        return self._model_id

    @property
    def family(self) -> str:
        self._loaded()
        return MODELS[self._model_id][0]

    @property
    def layout(self) -> str:
        self._loaded()
        return self._layout

    @property
    def module(self) -> Any:
        """The torch module (for the build-time conversion and its parity check)."""
        return self._loaded()

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        check_threads(threads)
        device = select_device(self._device_name, self._ops, self._environ)
        model_id, files = read_bundle_files(bundle_dir)
        net = self._build(model_id, files)
        try:
            net = self._ops.place(net, device)
        except Exception as exc:  # noqa: BLE001 - any placement failure is a device failure, not a CPU run
            self._failure = DeviceFailure(f"placing the model on {device!r} failed ({type(exc).__name__})")
            raise self._failure from None
        import torch

        self._net, self._model_id, self._device, self._threads = net, model_id, device, int(threads)
        self._layout = ob.TOKENS if model_id == MINILM else ob.IMAGES
        self._image_channels = 3 if model_id == MOBILENET else 1
        self._info = BackendInfo("torch", LIBRARY, str(torch.__version__), FORMAT, threads=int(threads))

    @staticmethod
    def _build(model_id: str, files: Mapping[str, bytes]) -> Any:
        paths = MODELS[model_id][1]
        if model_id == SMALL_CNN:
            return build_small_cnn(files[paths[0]])[0]
        if model_id == MOBILENET:
            return build_mobilenet(files[paths[0]], files[paths[1]])
        return build_minilm(files[paths[0]], files[paths[1]])

    def _loaded(self) -> Any:
        if self._net is None:
            raise BackendUnavailable("the torch backend is not loaded")
        return self._net

    def warmup(self) -> None:
        self._loaded()
        if self._layout == ob.IMAGES:
            size = 28 if self._model_id == SMALL_CNN else 224
            self.predict(np.zeros((1, self._image_channels, size, size), dtype=np.float32))
        else:
            self.predict(np.asarray([[[101, 102], [1, 1], [0, 0]]], dtype=np.int64))

    def predict(self, batch: Batch) -> Batch:
        net = self._loaded()
        if self._failure is not None:
            raise DeviceFailure(
                f"this backend failed on {self._device!r} earlier and is not continued on the CPU; "
                "build a new CPU backend explicitly"
            )
        import torch

        from mlops_factory.cases.vision_demo.runtime import torch_threads

        with self._lock, torch_threads(self._threads), torch.inference_mode():
            try:
                if self._layout == ob.IMAGES:
                    return self._images(net, batch, torch)
                return self._tokens(net, batch, torch)
            except (ValueError, ParityError):
                raise
            except Exception as exc:
                if self._device == "cpu":
                    raise
                self._failure = DeviceFailure(f"a run on {self._device!r} failed ({type(exc).__name__})")
                raise self._failure from None

    def _images(self, net: Any, batch: Batch, torch: Any) -> np.ndarray:
        x = np.asarray(batch)
        if (
            x.dtype != np.float32
            or x.ndim != 4
            or x.shape[1] != self._image_channels
            or x.shape[2] != x.shape[3]
            or not 8 <= x.shape[2] <= 512
        ):
            raise ValueError(
                f"need a float32 (n, {self._image_channels}, s, s) batch, got {x.dtype} {x.shape}"
            )
        if self._model_id == SMALL_CNN and x.shape[2] != 28:
            raise ValueError("the small CNN takes 28x28 images")
        if not np.isfinite(x).all():
            raise ValueError("the batch contains a non-finite value")
        out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)
        for start in range(0, x.shape[0], CHUNK):
            part = x[start : start + CHUNK]
            k = part.shape[0]
            if k < CHUNK:
                part = np.concatenate([part, np.zeros((CHUNK - k, *x.shape[1:]), dtype=np.float32)])
            logits = net(self._ops.place(torch.from_numpy(np.ascontiguousarray(part)), self._device))
            out[start : start + k] = logits[:k].to("cpu", torch.float64).numpy()
        return out

    def _tokens(self, net: Any, batch: Batch, torch: Any) -> np.ndarray:
        x = ob.check_tokens(batch)
        lengths = ob.token_lengths(x)
        rows = []
        for i, n in enumerate(lengths):
            tokens = torch.from_numpy(np.ascontiguousarray(x[i : i + 1, :, :n]))
            vec = net(self._ops.place(tokens, self._device))
            rows.append(vec[0].to("cpu").numpy().astype(np.float64))
        return np.stack(rows) if rows else np.zeros((0, 0), dtype=np.float64)


@backend_factory("torch")
def make_torch_backend() -> InferenceBackend:
    return TorchBackend()


# ---------------------------------------------------------------------------------------------------
# conversion to ONNX (build time, in a torch process)


@dataclass(frozen=True)
class ParityReport:
    """What a conversion measured: not a verdict by itself (`check_conversion` raises on a violation)."""

    family: str
    n: int
    max_abs_diff: float
    atol: float
    label_agreement: float | None  # share of rows with the same argmax (logits only)
    onnx_bytes: int


def check_conversion(
    family: str,
    onnx_bytes: bytes,
    reference: Callable[[Batch], Batch],
    probe: Batch,
    *,
    atol: float | None = None,
    threads: int = 1,
) -> ParityReport:
    """The ONNX file must pass the serving backend's policy checks and agree with `reference` on `probe`.

    Raises `ParityError` (difference above `atol`, or a different label) or `OnnxRefused`."""
    bound = PARITY_ATOL[family] if atol is None else float(atol)
    backend = ob.OnnxBackend()
    backend.load_bytes(onnx_bytes, threads=threads)
    p = np.asarray(probe)
    diff = assert_parity(reference, backend, p, atol=bound)
    expected, got = np.asarray(reference(p.copy())), np.asarray(backend.predict(p.copy()))
    agreement: float | None = None
    if family == "cnn":
        agreement = float(np.mean(np.argmax(expected, axis=1) == np.argmax(got, axis=1)))
        if agreement != 1.0:
            raise ParityError(f"the converted model changes {round((1 - agreement) * len(p))} labels")
    return ParityReport(family, int(p.shape[0]), float(diff), bound, agreement, len(onnx_bytes))


def convert_with_exporter(
    module: Any,
    example: Any,
    *,
    input_name: str,
    output_name: str,
    dynamic_axes: Mapping[str, Mapping[int, str]],
) -> bytes:
    """`torch.onnx.export` (TorchScript exporter, fixed opset `OPSET`) of `module` to ONNX bytes. Needs the
    `onnx` package; without it `ConversionUnavailable`."""
    import io

    import torch

    try:
        import onnx  # noqa: F401
    except ImportError:
        raise ConversionUnavailable(
            "torch.onnx.export needs the `onnx` package, which is not installed (not a locked dependency)"
        ) from None
    buf = io.BytesIO()
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            (example,),
            buf,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={k: dict(v) for k, v in dynamic_axes.items()},
            opset_version=OPSET,
            dynamo=False,
        )
    return buf.getvalue()


def convert_minilm(embedder: Any, *, example_len: int = 16) -> bytes:
    import torch

    example = torch.zeros((1, 3, example_len), dtype=torch.long)
    example[:, 0, 0], example[:, 0, -1], example[:, 1, :] = 101, 102, 1
    return convert_with_exporter(
        embedder,
        example,
        input_name="tokens",
        output_name="embedding",
        dynamic_axes={"tokens": {0: "n", 2: "t"}, "embedding": {0: "n"}},
    )


def convert_mobilenet(net: Any, *, size: int = 224) -> bytes:
    """ONNX of backbone + head (`net` is the `TransferNet` of `build_mobilenet`, or a module)."""
    import torch

    module = torch.nn.Sequential(net.backbone, net.head) if hasattr(net, "backbone") else net
    return convert_with_exporter(
        module,
        torch.zeros((1, 3, size, size), dtype=torch.float32),
        input_name="x",
        output_name="logits",
        dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
    )


# ---- the small CNN: an ONNX graph written directly (closed op set; no `onnx` package) ----------------


def _vi(number: int, value: int) -> bytes:
    return _key(number, 0) + _varint(value)


def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(number: int, wire: int) -> bytes:
    return _varint((number << 3) | wire)


def _ld(number: int, payload: bytes) -> bytes:
    return _key(number, 2) + _varint(len(payload)) + payload


def _s(number: int, text: str) -> bytes:
    return _ld(number, text.encode("utf-8"))


def _tensor(name: str, array: np.ndarray) -> bytes:
    a = np.ascontiguousarray(array, dtype="<f4")
    return b"".join(_vi(1, int(d)) for d in a.shape) + _vi(2, 1) + _s(8, name) + _ld(9, a.tobytes())


def _attr_ints(name: str, values: Sequence[int]) -> bytes:
    return _s(1, name) + b"".join(_vi(8, int(v)) for v in values) + _vi(20, 7)


def _attr_int(name: str, value: int) -> bytes:
    return _s(1, name) + _vi(3, int(value)) + _vi(20, 2)


def _node(op: str, ins: Sequence[str], out: str, name: str, attrs: Sequence[bytes] = ()) -> bytes:
    return (
        b"".join(_s(1, i) for i in ins)
        + _s(2, out)
        + _s(3, name)
        + _s(4, op)
        + b"".join(_ld(5, a) for a in attrs)
    )


def _value_info(name: str, dims: Sequence[int | str]) -> bytes:
    shape = b"".join(_ld(1, _vi(1, d) if isinstance(d, int) else _s(2, d)) for d in dims)
    tensor_type = _vi(1, 1) + _ld(2, shape)  # float32
    return _s(1, name) + _ld(2, _ld(1, tensor_type))


def _small_cnn_layers(net: Any) -> list[Any]:
    from torch import nn

    layers = list(net.children())
    pattern = [nn.Conv2d, nn.ReLU, nn.MaxPool2d, nn.Conv2d, nn.ReLU, nn.MaxPool2d, nn.Flatten, nn.Linear]
    if [type(m) for m in layers] != pattern:
        raise ConversionRefused(
            "the module is not the small CNN (conv, relu, pool, conv, relu, pool, flatten, linear)"
        )
    for conv in (layers[0], layers[3]):
        if (
            conv.kernel_size != (3, 3)
            or conv.padding != (1, 1)
            or conv.stride != (1, 1)
            or conv.dilation != (1, 1)
            or conv.groups != 1
            or conv.bias is None
        ):
            raise ConversionRefused("a convolution is not 3x3, padding 1, stride 1, dense, with bias")
    for pool in (layers[2], layers[5]):
        if (
            pool.kernel_size != 2
            or pool.stride != 2
            or pool.padding != 0
            or pool.dilation != 1
            or pool.ceil_mode
        ):
            raise ConversionRefused("a max pool is not 2x2, stride 2")
    if layers[0].in_channels != 1 or layers[7].bias is None:
        raise ConversionRefused("the small CNN takes one input channel and a biased classifier")
    return layers


def export_small_cnn(net: Any, *, size: int = 28) -> bytes:
    """ONNX (opset `OPSET`, dynamic batch) of the small CNN, written without the `onnx` package. Standard ops
    only: Conv, Relu, MaxPool, Flatten, Gemm. All weights are in the file (no external data)."""
    layers = _small_cnn_layers(net)
    c1, c2, lin = layers[0], layers[3], layers[7]
    init = {
        "w1": c1.weight,
        "b1": c1.bias,
        "w2": c2.weight,
        "b2": c2.bias,
        "wf": lin.weight,
        "bf": lin.bias,
    }
    conv_attrs = [
        _attr_ints("kernel_shape", [3, 3]),
        _attr_ints("pads", [1, 1, 1, 1]),
        _attr_ints("strides", [1, 1]),
    ]
    pool_attrs = [_attr_ints("kernel_shape", [2, 2]), _attr_ints("strides", [2, 2])]
    nodes = [
        _node("Conv", ["x", "w1", "b1"], "c1", "conv1", conv_attrs),
        _node("Relu", ["c1"], "r1", "relu1"),
        _node("MaxPool", ["r1"], "p1", "pool1", pool_attrs),
        _node("Conv", ["p1", "w2", "b2"], "c2", "conv2", conv_attrs),
        _node("Relu", ["c2"], "r2", "relu2"),
        _node("MaxPool", ["r2"], "p2", "pool2", pool_attrs),
        _node("Flatten", ["p2"], "f", "flatten", [_attr_int("axis", 1)]),
        _node("Gemm", ["f", "wf", "bf"], "logits", "classifier", [_attr_int("transB", 1)]),
    ]
    graph = (
        b"".join(_ld(1, n) for n in nodes)
        + _s(2, "small_cnn")
        + b"".join(_ld(5, _tensor(k, v.detach().cpu().numpy())) for k, v in init.items())
        + _ld(11, _value_info("x", ["n", 1, size, size]))
        + _ld(12, _value_info("logits", ["n", int(lin.out_features)]))
    )
    return _vi(1, 8) + _s(2, "mlops-factory") + _ld(7, graph) + _ld(8, _vi(2, OPSET))


def convert_small_cnn(
    net: Any, probe: Batch, *, atol: float | None = None, threads: int = 1
) -> tuple[bytes, ParityReport]:
    """Export the small CNN and check it against the torch module on `probe` (float32 `(n, 1, 28, 28)`).
    The reference is the module run in the backend's fixed chunks."""
    import torch

    data = export_small_cnn(net)
    net.eval()

    def reference(batch: Batch) -> Batch:
        x = np.asarray(batch)
        out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, x.shape[0], CHUNK):
                part = x[start : start + CHUNK]
                k = part.shape[0]
                if k < CHUNK:
                    part = np.concatenate([part, np.zeros((CHUNK - k, *x.shape[1:]), dtype=np.float32)])
                out[start : start + k] = (
                    net(torch.from_numpy(np.ascontiguousarray(part)))[:k].to(torch.float64).numpy()
                )
        return out

    return data, check_conversion("cnn", data, reference, probe, atol=atol, threads=threads)


__all__ = [
    "CHUNK",
    "MODELS",
    "OPSET",
    "PARITY_ATOL",
    "ConversionRefused",
    "ConversionUnavailable",
    "DeviceFailure",
    "DeviceOps",
    "DeviceUnavailable",
    "ParityReport",
    "TorchBackend",
    "TorchRefused",
    "build_minilm",
    "build_mobilenet",
    "build_small_cnn",
    "check_conversion",
    "convert_minilm",
    "convert_mobilenet",
    "convert_small_cnn",
    "convert_with_exporter",
    "export_small_cnn",
    "read_bundle_files",
    "select_device",
]
