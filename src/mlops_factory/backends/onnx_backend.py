"""The `onnxruntime` backend: an ONNX model served with ONNX Runtime ONLY (V03, ADR-0070).

Serving never imports torch here. Converting a model to ONNX is a build-time job that needs torch and
lives in `torch_backend.py` (`convert_to_onnx`); this module only reads the finished `.onnx` file.

What is refused, before ONNX Runtime sees a byte (a closed, structural check with a small protobuf reader
of our own: the `onnx` package is not a dependency of serving):

* `pickle`: a file that is a pickle / joblib stream or a zip archive (torch.save) is never an ONNX model;
* `not_onnx`: bytes that do not parse as a ModelProto with a graph;
* `custom_op`: any node, or any `opset_import`, outside the standard `ai.onnx` domain (a custom op needs a
  shared library to be registered; this backend never registers one), also in subgraphs;
* `local_function`: functions defined inside the model (they can hide a custom domain);
* `external_data`: any tensor that lives in another file (the model must be one self-contained, digest-
  checked file: nothing is read from a path the candidate names);
* `unsupported_signature`: not exactly one input and one output of a supported layout;
* `non_cpu_provider`: a provider other than the CPU provider, unless the code constructing the backend asks
  for it explicitly (`allow_non_cpu=True`). Candidate data cannot ask for it: the registry's factory is
  CPU-only. When an explicitly requested provider cannot be used, loading fails: ONNX Runtime would
  otherwise drop it silently and run on the CPU (the same rule as "an MPS failure is never continued on the
  CPU", docs/design/02-mac-runtime.md).

The model is created from the verified bytes (`InferenceSession(bytes)`), so there is no path to resolve and
no external file to find. The thread limit is the ACTIVE profile's (`matrix_backend.check_threads`).

Two input layouts are served, chosen by the model's declared input (never by candidate data):

* images: float32 `(n, 1|3, h, w)`, run in chunks of exactly `CHUNK` images (the last chunk padded with zero
  images and cut afterwards), the rule `vision/runtime.py` measured for a result that does not depend on the
  other images of a request; the output is the `(n, k)` float32 model output returned as float64;
* tokens: int64 `(n, 3, t)` = rows (input ids, attention mask, token type ids), zero padded; every text is
  run alone on its own unpadded length (one text per pass, as the legacy encoder), output `(n, dim)`.
"""

from __future__ import annotations

import importlib.metadata
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from mlops_factory.backends.matrix_backend import check_threads, read_bundle_model
from mlops_factory.backends.registry import (
    BackendError,
    BackendInfo,
    BackendUnavailable,
    Batch,
    InferenceBackend,
    backend_factory,
)

LIBRARY: Final = "onnxruntime"
FORMAT: Final = "onnx"
CPU_PROVIDER: Final = "CPUExecutionProvider"
STANDARD_DOMAINS: Final = frozenset({"", "ai.onnx"})
CHUNK: Final = 8  # = cases.vision_demo.runtime.CHUNK (kept equal by a test; that module is not imported here)
MAX_DEPTH: Final = 12
FLOAT, INT64 = 1, 7  # TensorProto.DataType
_ELEM = {FLOAT: np.dtype("float32"), INT64: np.dtype("int64")}


class OnnxRefused(BackendError):
    """The ONNX file or the requested provider is refused; `reason` is a stable code."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


# ---------------------------------------------------------------------------------------------------
# a small protobuf reader (enough of onnx.proto to check what the model contains)


def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result, shift = 0, 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise ValueError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf: memoryview) -> Iterator[tuple[int, int, int | memoryview]]:
    """(field number, wire type, value) of one message; value is an int or the length-delimited bytes."""
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("field number 0")
        if wire == 0:
            value, pos = _varint(buf, pos)
            yield number, wire, value
        elif wire == 2:
            length, pos = _varint(buf, pos)
            if pos + length > len(buf):
                raise ValueError("length-delimited field past the end")
            yield number, wire, buf[pos : pos + length]
            pos += length
        elif wire == 1:
            if pos + 8 > len(buf):
                raise ValueError("truncated fixed64")
            yield number, wire, int.from_bytes(buf[pos : pos + 8], "little")
            pos += 8
        elif wire == 5:
            if pos + 4 > len(buf):
                raise ValueError("truncated fixed32")
            yield number, wire, int.from_bytes(buf[pos : pos + 4], "little")
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire}")


def _text(value: int | memoryview) -> str:
    if isinstance(value, int):
        raise ValueError("expected a string field")
    return bytes(value).decode("utf-8")


@dataclass(frozen=True)
class IoSpec:
    name: str
    elem_type: int
    shape: tuple[int | str | None, ...]


@dataclass(frozen=True)
class OnnxFacts:
    ir_version: int
    opset_domains: tuple[str, ...]
    ops: frozenset[tuple[str, str]]  # (domain, op_type)
    external_tensors: int
    functions: int
    inputs: tuple[IoSpec, ...]
    outputs: tuple[IoSpec, ...]


def _scan_tensor(body: memoryview, acc: dict[str, Any]) -> None:
    for number, _wire, value in _fields(body):
        # 13: external_data (StringStringEntryProto); 14: data_location, 1 == EXTERNAL
        if number == 13 or (number == 14 and value == 1):
            acc["external"] += 1


def _scan_sparse(body: memoryview, acc: dict[str, Any]) -> None:
    for number, wire, value in _fields(body):
        if number in (1, 2) and wire == 2 and isinstance(value, memoryview):
            _scan_tensor(value, acc)


def _value_info(body: memoryview) -> IoSpec:
    name, elem, dims = "", 0, []
    for number, _wire, value in _fields(body):
        if number == 1:
            name = _text(value)
        elif number == 2 and isinstance(value, memoryview):  # TypeProto
            for tn, _w, tv in _fields(value):
                if tn == 1 and isinstance(tv, memoryview):  # tensor_type
                    for sn, _sw, sv in _fields(tv):
                        if sn == 1:
                            elem = int(sv) if isinstance(sv, int) else 0
                        elif sn == 2 and isinstance(sv, memoryview):  # TensorShapeProto
                            for dn, _dw, dv in _fields(sv):
                                if dn != 1 or not isinstance(dv, memoryview):
                                    continue
                                dim: int | str | None = None
                                for en, _ew, ev in _fields(dv):
                                    if en == 1 and isinstance(ev, int):
                                        dim = ev
                                    elif en == 2:
                                        dim = _text(ev)
                                dims.append(dim)
    return IoSpec(name, elem, tuple(dims))


def _scan_node(body: memoryview, acc: dict[str, Any], depth: int) -> None:
    domain, op = "", ""
    for number, _wire, value in _fields(body):
        if number == 4:
            op = _text(value)
        elif number == 7:
            domain = _text(value)
        elif number == 5 and isinstance(value, memoryview):  # AttributeProto
            for an, _aw, av in _fields(value):
                if an in (5, 10) and isinstance(av, memoryview):
                    _scan_tensor(av, acc)
                elif an in (6, 11) and isinstance(av, memoryview):
                    _scan_graph(av, acc, depth + 1)
    acc["ops"].add((domain, op))


def _scan_graph(body: memoryview, acc: dict[str, Any], depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ValueError("subgraphs nested too deeply")
    for number, _wire, value in _fields(body):
        if not isinstance(value, memoryview):
            continue
        if number == 1:
            _scan_node(value, acc, depth)
        elif number == 5:
            _scan_tensor(value, acc)
        elif number == 15:
            _scan_sparse(value, acc)
        elif number == 11 and depth == 0:
            acc["inputs"].append(_value_info(value))
        elif number == 12 and depth == 0:
            acc["outputs"].append(_value_info(value))


def _pickle_like(data: bytes) -> bool:
    return (len(data) >= 2 and data[0] == 0x80 and 2 <= data[1] <= 5) or data[:2] == b"PK"


def scan_onnx(data: bytes) -> OnnxFacts:
    """Parse the model structure and return what the checks need. Raises `OnnxRefused` (`pickle`,
    `not_onnx`); the policy refusals are in `check_policy`."""
    if _pickle_like(data):
        raise OnnxRefused("pickle", "the file is a pickle or archive stream, not an ONNX model")
    acc: dict[str, Any] = {"external": 0, "ops": set(), "inputs": [], "outputs": []}
    ir_version, domains, functions, has_graph = 0, [], 0, False
    try:
        for number, _wire, value in _fields(memoryview(data)):
            if number == 1 and isinstance(value, int):
                ir_version = value
            elif number == 7 and isinstance(value, memoryview):
                has_graph = True
                _scan_graph(value, acc, 0)
            elif number == 8 and isinstance(value, memoryview):
                domain = ""
                for dn, _dw, dv in _fields(value):
                    if dn == 1:
                        domain = _text(dv)
                domains.append(domain)
            elif number == 25:
                functions += 1
    except (ValueError, UnicodeDecodeError, IndexError):
        raise OnnxRefused("not_onnx", "the bytes are not a well-formed ONNX protobuf") from None
    if not has_graph or ir_version < 1:
        raise OnnxRefused("not_onnx", "the bytes are not a well-formed ONNX protobuf with a graph")
    return OnnxFacts(
        ir_version=ir_version,
        opset_domains=tuple(domains),
        ops=frozenset(acc["ops"]),
        external_tensors=int(acc["external"]),
        functions=functions,
        inputs=tuple(acc["inputs"]),
        outputs=tuple(acc["outputs"]),
    )


def check_policy(facts: OnnxFacts) -> None:
    """The structural refusals: custom ops, local functions, external data, unsupported signature."""
    outside = sorted({d for d in facts.opset_domains if d not in STANDARD_DOMAINS})
    custom = sorted({f"{d}:{op}" for d, op in facts.ops if d not in STANDARD_DOMAINS})
    if outside or custom:
        raise OnnxRefused(
            "custom_op", f"domains {outside[:4]} / ops {custom[:4]} are outside the standard ai.onnx domain"
        )
    if facts.functions:
        raise OnnxRefused("local_function", f"the model defines {facts.functions} local functions")
    if facts.external_tensors:
        raise OnnxRefused(
            "external_data", f"{facts.external_tensors} tensors are stored outside the model file"
        )
    if len(facts.inputs) != 1 or len(facts.outputs) != 1:
        raise OnnxRefused("unsupported_signature", "the model must have exactly one input and one output")
    layout_of(facts.inputs[0])  # raises unsupported_signature
    out = facts.outputs[0]
    if len(out.shape) != 2 or (isinstance(out.shape[1], int) and out.shape[1] < 1):
        raise OnnxRefused("unsupported_signature", "the output must be (n, k)")


# ---------------------------------------------------------------------------------------------------
# layouts

IMAGES, TOKENS = "images", "tokens"


def layout_of(spec: IoSpec) -> str:
    rank = len(spec.shape)
    if spec.elem_type == FLOAT and rank == 4:
        if not all(isinstance(d, int) and d >= 1 for d in spec.shape[1:]):
            raise OnnxRefused("unsupported_signature", "an image input needs fixed channel/height/width")
        return IMAGES
    if spec.elem_type == INT64 and rank == 3 and spec.shape[1] == 3:
        return TOKENS
    raise OnnxRefused(
        "unsupported_signature",
        f"input of element type {spec.elem_type} and rank {rank} is not a served layout",
    )


def token_lengths(batch: np.ndarray) -> list[int]:
    """Length of each text of an `(n, 3, t)` token batch = its attention mask, which must be ones then zeros
    (the unpadded text) and at least 1."""
    lengths: list[int] = []
    for row in range(batch.shape[0]):
        mask = batch[row, 1]
        n = int(mask.sum())
        if n < 1 or not bool(np.all(mask[:n] == 1)) or not bool(np.all(mask[n:] == 0)):
            raise ValueError("a token row's attention mask must be ones followed by zeros")
        lengths.append(n)
    return lengths


def check_images(batch: np.ndarray, shape: Sequence[int | str | None]) -> np.ndarray:
    x = np.asarray(batch)
    want = tuple(shape[1:])
    if x.dtype != np.float32 or x.ndim != 4 or tuple(x.shape[1:]) != want:
        raise ValueError(f"need a float32 (n, {', '.join(map(str, want))}) batch, got {x.dtype} {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("the batch contains a non-finite value")
    return x


def check_tokens(batch: np.ndarray) -> np.ndarray:
    x = np.asarray(batch)
    if x.dtype != np.int64 or x.ndim != 3 or x.shape[1] != 3 or x.shape[2] < 1:
        raise ValueError(f"need an int64 (n, 3, t) token batch, got {x.dtype} {x.shape}")
    return x


# ---------------------------------------------------------------------------------------------------
# the backend


class OnnxBackend:
    """One ONNX model file (`model/model.onnx` of the bundle) served by ONNX Runtime."""

    def __init__(self, *, providers: Sequence[str] = (CPU_PROVIDER,), allow_non_cpu: bool = False) -> None:
        self._providers = tuple(providers)
        if not self._providers or len(set(self._providers)) != len(self._providers):
            raise OnnxRefused("non_cpu_provider", "providers must be a non-empty list without duplicates")
        if self._providers != (CPU_PROVIDER,) and not allow_non_cpu:
            raise OnnxRefused(
                "non_cpu_provider",
                f"providers {list(self._providers)} are not the CPU provider and were not asked for",
            )
        self._session: Any = None
        self._layout = ""
        self._input = IoSpec("", 0, ())
        self._width = 0
        self._info: BackendInfo | None = None
        self._lock = threading.Lock()

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            try:
                version = importlib.metadata.version(LIBRARY)
            except importlib.metadata.PackageNotFoundError:
                raise BackendUnavailable(
                    "onnxruntime is not installed (the `onnx` dependency group)"
                ) from None
            return BackendInfo("onnxruntime", LIBRARY, version, FORMAT)
        return self._info

    @property
    def providers(self) -> tuple[str, ...]:
        return self._providers

    @property
    def layout(self) -> str:
        self._loaded()
        return self._layout

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        check_threads(threads)
        found = read_bundle_model(bundle_dir, (".onnx",))
        self.load_bytes(found.data, threads=threads)

    def load_bytes(self, data: bytes, *, threads: int) -> None:
        """Check the structure of `data` and create the session from those bytes."""
        check_threads(threads)
        facts = scan_onnx(data)
        check_policy(facts)
        layout = layout_of(facts.inputs[0])
        try:
            import onnxruntime as ort
        except ImportError:
            raise BackendUnavailable("onnxruntime cannot be imported on this host") from None
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        try:
            session = ort.InferenceSession(data, sess_options=options, providers=list(self._providers))
        except Exception as exc:  # noqa: BLE001 - a model ORT cannot run is refused, with the class name only
            raise OnnxRefused(
                "session_failed", f"ONNX Runtime cannot create a session ({type(exc).__name__})"
            ) from None
        used = tuple(session.get_providers())
        if used != self._providers:
            raise OnnxRefused(
                "provider_unavailable",
                f"requested providers {list(self._providers)}, the session runs {list(used)}: "
                "no silent fallback to another provider",
            )
        self._session, self._layout, self._input = session, layout, facts.inputs[0]
        known = facts.outputs[0].shape[1]
        self._width = known if isinstance(known, int) else 0  # 0: not declared, taken from the output
        self._info = BackendInfo("onnxruntime", LIBRARY, str(ort.__version__), FORMAT, threads=int(threads))

    def _loaded(self) -> Any:
        if self._session is None:
            raise BackendUnavailable("the onnxruntime backend is not loaded")
        return self._session

    def warmup(self) -> None:
        self._loaded()
        if self._layout == IMAGES:
            shape = tuple(int(d) for d in self._input.shape[1:])  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            self.predict(np.zeros((1, *shape), dtype=np.float32))
        else:
            self.predict(np.asarray([[[101, 102], [1, 1], [0, 0]]], dtype=np.int64))

    def _run(self, x: np.ndarray) -> np.ndarray:
        session = self._loaded()
        with self._lock:
            (out,) = session.run(None, {self._input.name: x})
        return np.asarray(out)

    def predict(self, batch: Batch) -> Batch:
        self._loaded()
        if self._layout == IMAGES:
            x = check_images(batch, self._input.shape)
            n = x.shape[0]
            parts: list[np.ndarray] = []
            for start in range(0, n, CHUNK):
                part = x[start : start + CHUNK]
                k = part.shape[0]
                if k < CHUNK:
                    part = np.concatenate([part, np.zeros((CHUNK - k, *x.shape[1:]), dtype=np.float32)])
                parts.append(self._run(np.ascontiguousarray(part)).reshape(CHUNK, -1)[:k])
            if not parts:
                return np.zeros((0, self._width), dtype=np.float64)
            return np.asarray(np.concatenate(parts), dtype=np.float64)
        x = check_tokens(batch)
        lengths = token_lengths(x)
        rows = [
            self._run(np.ascontiguousarray(x[i : i + 1, :, :n])).reshape(-1) for i, n in enumerate(lengths)
        ]
        if not rows:
            return np.zeros((0, self._width), dtype=np.float64)
        return np.asarray(np.stack(rows), dtype=np.float64)


@backend_factory("onnxruntime")
def make_onnx_backend() -> InferenceBackend:
    return OnnxBackend()


__all__ = [
    "CHUNK",
    "CPU_PROVIDER",
    "IMAGES",
    "TOKENS",
    "IoSpec",
    "OnnxBackend",
    "OnnxFacts",
    "OnnxRefused",
    "check_policy",
    "layout_of",
    "scan_onnx",
    "token_lengths",
]
