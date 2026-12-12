"""Explanation units of the vision case (E02, ADR-0044): 49 patches of 4x4 pixels.

Units (`vision-patches/1`, one fixed list for reports and local explanations): `patch_r<R>_c<C>` for
R, C in 0..6 (row-major), the pixels `[4R, 4R+4) x [4C, 4C+4)` of the 28x28 image. Reference: 0 (the
background of Fashion-MNIST). 49 units > 6, so Shapley values are sampled (32 seeded permutations).

- V1: a replaced image is re-encoded exactly as the trusted builder encodes images
  (`evaluation.builders.vision_request`: IHDR 28x28, bit depth 8, colour type 0, one zlib level-9 IDAT,
  standard base64); the request itself (every patch present) is passed on unchanged. V2: pixels are
  the raw uint8 values; only replaced patches change.
- Explained score (anchored): the probability (`score_<c>`) of the class `c` the candidate predicts for
  the request (`label`), so a patch's contribution is the change of that class's probability; the
  randomization control scrambles all ten class scores.
- Metric (permutation importance): the primary metric (`macro_f1`, `n_classes` = 10 as the evaluator
  uses it) of the predicted labels; rows are independent (`paired_bootstrap`). The sample check counts
  the smallest class as "positives" (the gate requires `min_samples.positives` rows of every class).

The decoder below is the explainer's own (no general image decoder): signature, IHDR (28x28, 8-bit
grayscale, no interlace), only IHDR/IDAT/IEND chunks with valid CRCs, a bounded decompression and the
five PNG filter types. Pixels and PNG strings are kept in memory only; nothing derived from them except
unit names and numbers leaves this module.
"""

from __future__ import annotations

import base64
import binascii
import io
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mlops_factory import caseids
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.bootstrap import RowSampler, Sampler
from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.explain import data as dd
from mlops_factory.explain.cases import common as cm
from mlops_factory.explain.contracts import UnitReference
from mlops_factory.explain.scoring import Evaluator, ExplanationError, ScoreFn, field_score
from mlops_factory.explain.shapley import Game
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, full
from mlops_factory.interfaces.cases import VISION_CLASSES, VISION_MAX_PNG_BYTES, VISION_SIZE
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("vision_demo")
UNIT_SET = "vision-patches/1"
PATCH = 4
GRID = VISION_SIZE // PATCH
UNITS: tuple[str, ...] = tuple(f"patch_r{r}_c{c}" for r in range(GRID) for c in range(GRID))
SCORE_FIELDS: tuple[str, ...] = tuple(f"score_{k}" for k in range(VISION_CLASSES))
DEV_FILE = "data/splits/vision_demo/dev.npz"
_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_RAW = VISION_SIZE * (VISION_SIZE + 1)
_CACHE = 4096


def decode_png(value: Any) -> np.ndarray:
    """The 28x28 uint8 pixels of a V1 `image_png` value (ExplanationError otherwise, without the value)."""
    if type(value) is not str:
        raise ExplanationError("image_png: must be a string")
    try:
        data = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise ExplanationError("image_png: not standard base64") from exc
    if len(data) > VISION_MAX_PNG_BYTES or not data.startswith(_SIGNATURE):
        raise ExplanationError("image_png: not a PNG within the size limit")
    pos, idat, ihdr, ended = len(_SIGNATURE), bytearray(), None, False
    while pos < len(data):
        if pos + 12 > len(data):
            raise ExplanationError("image_png: truncated chunk")
        length = int.from_bytes(data[pos : pos + 4], "big")
        tag = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        crc = data[pos + 8 + length : pos + 12 + length]
        if len(body) != length or len(crc) != 4 or zlib.crc32(tag + body).to_bytes(4, "big") != crc:
            raise ExplanationError("image_png: truncated chunk or CRC mismatch")
        pos += 12 + length
        if tag == b"IHDR" and ihdr is None and not idat:
            ihdr = body
        elif tag == b"IDAT" and ihdr is not None:
            idat += body
        elif tag == b"IEND" and pos == len(data):
            ended = True
        else:
            raise ExplanationError("image_png: chunks other than IHDR, IDAT, IEND (in this order)")
    want = VISION_SIZE.to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
    if not ended or ihdr != want:
        raise ExplanationError("image_png: not a 28x28 8-bit grayscale PNG")
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(bytes(idat), _RAW + 1)
    except zlib.error as exc:
        raise ExplanationError("image_png: corrupt image data") from exc
    if len(raw) != _RAW or inflater.unconsumed_tail or not inflater.eof:
        raise ExplanationError("image_png: image data of the wrong size")
    return _unfilter(raw)


def _unfilter(raw: bytes) -> np.ndarray:
    out = np.zeros((VISION_SIZE, VISION_SIZE), dtype=np.uint8)
    prev = [0] * VISION_SIZE
    for r in range(VISION_SIZE):
        kind = raw[r * (VISION_SIZE + 1)]
        line = list(raw[r * (VISION_SIZE + 1) + 1 : (r + 1) * (VISION_SIZE + 1)])
        if kind > 4:
            raise ExplanationError("image_png: unknown filter type")
        cur = [0] * VISION_SIZE
        for i, x in enumerate(line):
            a = cur[i - 1] if i else 0
            b = prev[i]
            c = prev[i - 1] if i else 0
            if kind == 0:
                v = x
            elif kind == 1:
                v = x + a
            elif kind == 2:
                v = x + b
            elif kind == 3:
                v = x + (a + b) // 2
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                v = x + (a if pa <= pb and pa <= pc else b if pb <= pc else c)
            cur[i] = v & 0xFF
        out[r] = cur
        prev = cur
    return out


def encode(pixels: np.ndarray) -> dict[str, Any]:
    """The trusted builder's request for these pixels (V1)."""
    try:
        return bd.vision_request(np.ascontiguousarray(pixels, dtype=np.uint8))
    except AcceptanceDataError as exc:
        raise ExplanationError(f"a replaced image cannot be encoded: {exc}") from exc


@dataclass(frozen=True)
class PatchUnits:
    """The 49 patches; decoded pixels are cached per PNG string (in memory only)."""

    _cache: OrderedDict[str, np.ndarray] = field(default_factory=OrderedDict, compare=False, repr=False)

    @property
    def name(self) -> str:
        return UNIT_SET

    def pixels(self, request: Mapping[str, Any]) -> np.ndarray:
        if "image_png" not in request:
            raise UnitError("request lacks the unit field image_png")
        value = request["image_png"]
        if type(value) is str and value in self._cache:
            self._cache.move_to_end(value)
            return self._cache[value]
        arr = decode_png(value)
        arr.setflags(write=False)
        self._cache[value] = arr
        if len(self._cache) > _CACHE:
            self._cache.popitem(last=False)
        return arr

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        self.pixels(request)
        return UNITS

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        pixels = self.pixels(request)
        if present == full(len(UNITS)):
            return dict(request)
        out = pixels.copy()
        for i in range(len(UNITS)):
            if not (present >> i) & 1:
                r, c = divmod(i, GRID)
                out[PATCH * r : PATCH * (r + 1), PATCH * c : PATCH * (c + 1)] = 0
        return encode(out)

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        out = self.pixels(request).copy()
        r, c = divmod(unit, GRID)
        rows, cols = slice(PATCH * r, PATCH * (r + 1)), slice(PATCH * c, PATCH * (c + 1))
        out[rows, cols] = self.pixels(donor)[rows, cols]
        return encode(out)

    def references(self) -> tuple[UnitReference, ...]:
        return tuple(
            UnitReference(
                unit=u, rule="the 4x4 patch set to 0 (background), re-encoded by the trusted builder", value=0
            )
            for u in UNITS
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": UNIT_SET,
            "kind": "vision_patch_units",
            "units": list(UNITS),
            "patch": [PATCH, PATCH],
            "reference": 0,
            "encoding": "evaluation.builders.vision_request (IHDR 28x28 8-bit grayscale, zlib level 9)",
            "score": "probability of the class the candidate predicts for the request",
        }


def predicted_class(output: Mapping[str, Any]) -> int:
    label = output.get("label")
    if (
        isinstance(label, bool)
        or not isinstance(label, int | np.integer)
        or not 0 <= int(label) < VISION_CLASSES
    ):
        raise ExplanationError("predictor output field 'label' is not a class 0..9")
    return int(label)


def class_probability(output: Mapping[str, Any]) -> ScoreFn:
    """Anchor: the probability of the class predicted for the request."""
    return field_score(f"score_{predicted_class(output)}")


def top_probability(output: Mapping[str, Any]) -> float:
    """Unanchored score (not used by the reports): the largest class probability."""
    return max(field_score(f)(output) for f in SCORE_FIELDS)


def predicted_labels(evaluator: Evaluator, requests: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([predicted_class(o) for o in evaluator.outputs(requests)], dtype=np.int64)


def local_detail(game: Game) -> dict[str, Any]:
    assert game.outputs is not None
    return {"explained": f"score_{predicted_class(game.outputs[game.full])}"}


class VisionSpec:
    @property
    def case(self) -> str:
        return CASE

    @property
    def score_field(self) -> str:
        return SCORE_FIELDS[0]

    def score(self, output: Mapping[str, Any]) -> float:
        return top_probability(output)

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        return None

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        cm.require_case(manifest, CASE)
        contracts = dd.case_contracts(paths, manifest)
        if contracts.evaluation.ci.method != "paired_bootstrap":
            raise ExplanationError("vision rows are independent; only paired_bootstrap is supported here")
        raw, digest = dd.split_file(paths, manifest, DEV_FILE)
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                images, labels, ids = (
                    np.asarray(z["images"]),
                    np.asarray(z["labels"]),
                    np.asarray(z["row_ids"]),
                )
        except (OSError, ValueError, KeyError) as exc:
            raise ExplanationError(f"{DEV_FILE} is unreadable ({type(exc).__name__})") from exc
        n = len(ids)
        if (
            images.shape != (n, VISION_SIZE, VISION_SIZE)
            or images.dtype != np.uint8
            or len(labels) != n
            or not n
        ):
            raise ExplanationError("vision dev images, labels and row ids do not match")
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= VISION_CLASSES:
            raise ExplanationError(f"vision dev labels must be integers 0..{VISION_CLASSES - 1}")
        row_ids = tuple(str(r) for r in ids)
        if len(set(row_ids)) != n:
            raise ExplanationError("vision dev row ids are not unique")
        units = PatchUnits()
        return CaseContext(
            contracts=contracts,
            dev_file=digest,
            row_ids=row_ids,
            requests=bd.LazyRequests(n, lambda i: encode(images[i])),
            y_true=labels.astype(np.int64),
            units=units,
            metric=cm.primary_metric(contracts),
            metric_params={"n_classes": float(VISION_CLASSES)},
            anchor=class_probability,
            predictions=predicted_labels,
            score_fields=SCORE_FIELDS,
            local_detail=local_detail,
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        r = cm.record_fields(record, ("image_png",))
        decode_png(r["image_png"])
        return {"image_png": r["image_png"]}

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        """(rows of the smallest class, None): every class needs `min_samples.positives` rows."""
        counts = np.bincount(np.asarray(y_true, dtype=np.int64), minlength=VISION_CLASSES)
        return int(counts.min()), None

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        return RowSampler(len(rows))


SPEC = VisionSpec()
