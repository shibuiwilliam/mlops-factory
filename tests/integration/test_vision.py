"""U05: vision adapter — strict PNG input, the lite subset, three models, dev report, determinism,
pipeline/MLflow evidence, frozen candidates, online/batch agreement and the smoke check.

Every project is a temporary copy built by `mlops_factory.testing.vision_demo`: synthetic look-alike
images (`testing.fixtures.vision`) and a seeded random *stand-in* of the timm MobileNetV3 backbone
(same architecture and file format, never downloaded). These are structure and behaviour checks,
never performance evidence. One trained-and-frozen template is built per test session (shared by
the xdist workers under a file lock); tests that change files work on a copy.
"""

from __future__ import annotations

import base64
import fcntl
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import tracemalloc
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json
from mlops_factory.cases import case_module
from mlops_factory.cases.vision_demo import (
    BACKBONE_ARCH,
    BACKBONE_ASSET,
    MODELS,
    STAGE_DEPS,
    cnn,
    devmetrics,
    linear,
    transfer,
)
from mlops_factory.cases.vision_demo import data as vd
from mlops_factory.cases.vision_demo import pipeline as vp
from mlops_factory.cases.vision_demo import png as vpng
from mlops_factory.cases.vision_demo import preprocess as pp
from mlops_factory.cases.vision_demo.artifacts import array_digest, read_safetensors
from mlops_factory.cases.vision_demo.builder import FIELD, batch_table, request_records
from mlops_factory.cases.vision_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.cases.vision_demo.predictor import VisionPredictor, load
from mlops_factory.contracts.manifests import CandidateManifest, DataManifest
from mlops_factory.interfaces.cases import (
    MAX_BATCH,
    VISION_MAX_PNG_BYTES,
    input_schema,
    output_fields,
    output_schema,
)
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorLoadError, resolve_loader
from mlops_factory.lineage.docs import DocStore, doc_bytes
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate, verify_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import run
from mlops_factory.testing import fixtures
from mlops_factory.testing import vision_demo as vt
from mlops_factory.testing.pipeline_spec import stage_deps
from mlops_factory.tracking.mlflow_adapter import TAG_BASELINE, TAG_TRIAL, MlflowTracking

ROOT = Path(__file__).resolve().parents[2]
CASE = "vision_demo"
PKG = "src/mlops_factory/cases/vision_demo"
SCORES = [f"score_{k}" for k in range(10)]
MARKER = "ZZMARKER7"  # an invalid request value that must never appear in logs or records


# --------------------------------------------------------------------------- template project


@dataclass(frozen=True)
class Template:
    root: Path
    candidates: dict[str, str]  # model dir -> candidate digest


SUBSET = 150  # the template's lite subset: smaller than its 270 train images (subset-only checks)


def _build_template(base: Path) -> Template:
    root = vt.make_project(base, subset_size=SUBSET)
    vt.stage_inputs(root)
    store = vt.local_store(root)
    vt.train(root, store)
    kw = {"request_id": "req-u05-test", "budget_reservation_id": "res-u05-test"}
    return Template(root, {m: freeze_candidate(root, m, store, **kw).digest for m in MODELS})


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    """One trained project per session: under xdist the workers share it (built once, under a lock)."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return _build_template(tmp_path_factory.mktemp("u05"))
    shared = tmp_path_factory.getbasetemp().parent / f"u05-template-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "template.json"
        if marker.is_file():
            doc = json.loads(marker.read_text())
            return Template(Path(doc["root"]), doc["candidates"])
        t = _build_template(shared / "build")
        marker.write_text(json.dumps({"root": str(t.root), "candidates": t.candidates}))
        return t


@dataclass
class Trained:
    root: Path
    paths: FactoryPaths
    store: MlflowTracking
    candidates: dict[str, str]
    docs: dict[str, dict[str, Any]]
    predictors: dict[str, VisionPredictor]
    train: vd.ImageSplit
    dev: vd.ImageSplit

    def model_dir(self, model: str) -> Path:
        return Path(self.paths.work / CASE / "model" / model)

    def dev_predictions(self, model: str) -> pd.DataFrame:
        return pd.read_parquet(self.paths.work / CASE / "predictions" / model / "dev.parquet")

    def manifest(self, model: str) -> CandidateManifest:
        return load_candidate(self.paths, self.candidates[model])

    def bundle(self, model: str) -> Path:
        return Path(object_dir(self.paths.objects, bundle_object_digest(self.manifest(model))))


@pytest.fixture(scope="module")
def trained(template: Template) -> Trained:
    """A read-only view of the template (tests that change files copy it first)."""
    paths = FactoryPaths(template.root)
    docs = {m: json.loads((paths.work / CASE / "model" / m / "train.json").read_text()) for m in MODELS}
    return Trained(
        template.root,
        paths,
        vt.local_store(template.root),
        template.candidates,
        docs,
        {m: load_frozen(paths, d) for m, d in template.candidates.items()},
        vd.load_split(paths.work / CASE / "features" / "train.npz"),
        vd.load_split(paths.work / CASE / "features" / "dev.npz"),
    )


def _copy(trained: Trained, tmp_path: Path, *, fresh_tracking: bool = False) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(trained.root, root, symlinks=True)
    if fresh_tracking:  # new runs must not write artifacts into the template's MLflow directory
        shutil.rmtree(FactoryPaths(root).mlflow)
    return root


def _frame(preds: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(preds)[["label", *SCORES]]


# --------------------------------------------------------------------------- PNG helpers


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _chunk(tag: bytes, body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + tag + body + zlib.crc32(tag + body).to_bytes(4, "big")


def _crafted(
    width: int = 28,
    height: int = 28,
    depth: int = 8,
    colour: int = 0,
    *,
    interlace: int = 0,
    idat: bytes | None = None,
    extra: bytes = b"",
    tail: bytes = b"",
) -> bytes:
    """A PNG with valid chunk CRCs and the given header/body (to reach each check on its own)."""
    if idat is None:
        idat = zlib.compress(b"".join(b"\x00" + bytes(28) for _ in range(28)))
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([depth, colour, 0, 0, interlace])
    body = _chunk(b"IHDR", ihdr) + extra + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return bytes(vpng.SIGNATURE + body + tail)


def _pil_png(array: np.ndarray, mode: str) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _with_chunks(img: np.ndarray, *chunks: bytes) -> bytes:
    """The builder's PNG of `img` with extra chunks between IHDR and IDAT (all CRCs valid)."""
    good = vpng.encode_png(img)
    return good[:33] + b"".join(chunks) + good[33:]


def _ancillary_pngs(img: np.ndarray) -> dict[str, bytes]:
    """PNGs within the byte limit whose IHDR is valid but that carry chunks a general decoder would
    act on: APNG frames, compressed text and ICC profiles (each inflating to 1 MiB), plain metadata."""
    z = zlib.compress(b"A" * (1 << 20), 9)
    fctl = (0).to_bytes(4, "big") + (1).to_bytes(4, "big") * 2 + (0).to_bytes(4, "big") * 2
    fctl += (1).to_bytes(2, "big") * 2 + bytes(2)
    actl = _chunk(b"acTL", (1).to_bytes(4, "big") + (0).to_bytes(4, "big"))
    ztxt = _chunk(b"zTXt", b"k\x00\x00" + z)
    n = (VISION_MAX_PNG_BYTES - 1200) // len(ztxt)
    return {
        "apng_fctl_1x1": _with_chunks(img, actl, _chunk(b"fcTL", fctl)),
        "fctl_only": _with_chunks(img, _chunk(b"fcTL", fctl)),
        "fdat": _with_chunks(img, actl, _chunk(b"fdAT", (1).to_bytes(4, "big") + zlib.compress(bytes(2)))),
        f"ztxt_x{n}": _with_chunks(img, *[ztxt] * n),
        "itxt": _with_chunks(img, _chunk(b"iTXt", b"k\x00\x01\x00\x00\x00" + z)),
        "iccp": _with_chunks(img, _chunk(b"iCCP", b"p\x00\x00" + z)),
        "text": _with_chunks(img, _chunk(b"tEXt", b"Comment\x00hello")),
        "gama": _with_chunks(img, _chunk(b"gAMA", (45455).to_bytes(4, "big"))),
        "phys": _with_chunks(img, _chunk(b"pHYs", bytes(9))),
        "srgb": _with_chunks(img, _chunk(b"sRGB", bytes(1))),
    }


def _bad_pngs(img: np.ndarray) -> dict[str, bytes]:
    """Every way rule V1 is violated, each with valid CRCs where the check is not about the CRC."""
    from PIL import Image

    good = vpng.encode_png(img)
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(28))
    broken = fixtures.broken_pngs(img[None])
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    buf16 = io.BytesIO()
    Image.fromarray(img.astype(np.uint16) * 257).save(buf16, format="PNG")
    pal = io.BytesIO()
    Image.fromarray(img, mode="L").convert("P").save(pal, format="PNG")
    bit1 = io.BytesIO()
    Image.fromarray(img, mode="L").convert("1").save(bit1, format="PNG")
    bad_crc = bytearray(good)
    bad_crc[40] ^= 0x01  # inside the IDAT data
    text = _chunk(b"tEXt", b"comment\x00" + b"x" * (VISION_MAX_PNG_BYTES + 10))
    return {
        "truncated": broken["truncated.png"],
        "not_png": broken["not_png.png"],
        "huge_dims_fixture": broken["huge_dims.png"],
        "huge_dims_valid_crc": _crafted(100_000, 100_000),
        "wrong_size_32": _pil_png(np.zeros((32, 32), dtype=np.uint8), "L"),
        "wrong_size_28x27": _crafted(28, 27),
        "rgb": _pil_png(rgb, "RGB"),
        "rgba": _pil_png(np.concatenate([rgb, rgb[:, :, :1]], axis=2), "RGBA"),
        "gray_alpha": _pil_png(np.stack([img, img], axis=2), "LA"),
        "palette": pal.getvalue(),
        "16bit": buf16.getvalue(),
        "1bit": bit1.getvalue(),
        "interlaced": _crafted(interlace=1),
        "bomb_10mb": _crafted(idat=zlib.compress(bytes(10_000_000), 9)),
        "short_stream": _crafted(idat=zlib.compress(raw[:400])),
        "stream_cut": _crafted(idat=zlib.compress(raw)[:-6]),
        "data_after_stream": _crafted(idat=zlib.compress(raw) + b"\x00\x01"),
        "bad_filter_byte": _crafted(idat=zlib.compress(b"\x07" + raw[1:])),
        "bad_crc": bytes(bad_crc),
        "after_iend": good + b"trailing",
        "no_iend": good[:-12],
        "palette_chunk": _crafted(extra=_chunk(b"PLTE", bytes(3))),
        "transparency": _crafted(extra=_chunk(b"tRNS", bytes(2))),
        "unknown_critical": _crafted(extra=_chunk(b"ZZZZ", b"")),
        "oversized_bytes": _crafted(extra=text),
        **_ancillary_pngs(img),
    }


# --------------------------------------------------------------------------- U05-S1


def test_malformed_and_oversized_images_are_rejected_before_decoding(
    trained: Trained, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    img = trained.dev.images[0]
    good = vpng.encode_png(img)
    opened: list[int] = []  # Pillow is never asked to decode a request image
    real_open = Image.open

    def spy_open(*a: Any, **k: Any) -> Any:
        opened.append(1)
        return real_open(*a, **k)

    unfiltered: list[int] = []  # the pixel reconstruction runs only after every check passed
    real_unfilter = vpng.unfilter

    def spy_unfilter(raw: bytes) -> np.ndarray:
        unfiltered.append(1)
        return real_unfilter(raw)

    monkeypatch.setattr(Image, "open", spy_open)
    monkeypatch.setattr(vpng, "unfilter", spy_unfilter)
    assert np.array_equal(vpng.image_from_base64(_b64(good)), img) and unfiltered == [1]
    bad = _bad_pngs(img)
    assert all(len(bad[k]) <= VISION_MAX_PNG_BYTES for k in _ancillary_pngs(img))  # accepted sizes
    for name, data in bad.items():
        tracemalloc.start()
        try:
            with pytest.raises(vpng.PngError):
                vpng.image_from_base64(_b64(data))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert unfiltered == [1], f"{name}: pixels were reconstructed from a refused PNG"
        # nothing is inflated beyond one 28x28 image: a full inflation of the bomb needs 10 MB,
        # the zTXt chunks 1 MiB each
        assert peak < 2 * 2**20 + 8 * len(data), (name, peak)
    assert opened == []
    # the encoded value is bounded before base64 decoding; base64 must be standard and canonical
    decoded: list[int] = []
    real_decode = vpng.base64.b64decode

    def spy_decode(*a: Any, **k: Any) -> bytes:
        decoded.append(1)
        return bytes(real_decode(*a, **k))

    monkeypatch.setattr(vpng.base64, "b64decode", spy_decode)
    with pytest.raises(vpng.PngError, match="exceeds"):
        vpng.image_from_base64("A" * (vpng.MAX_B64_CHARS + 4))
    assert decoded == []
    s = _b64(good)
    variants = [
        "data:image/png;base64," + s,
        s[:20] + "\n" + s[20:],
        s[:-1],
        s + "=",
        s + "====",
        "",
        "é" + s,
    ]
    if s.endswith("="):
        variants.append(s.rstrip("="))  # unpadded
    for bad in variants:
        with pytest.raises(vpng.PngError):
            vpng.image_from_base64(bad)

    # through every Predictor: record index and field, the valid record is not blamed, no mutation
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({FIELD: _b64(_bad_pngs(img)["rgb"])}, FIELD, "colour type"),
        ({FIELD: _b64(_bad_pngs(img)["16bit"])}, FIELD, "bit depth"),
        ({FIELD: _b64(_bad_pngs(img)["huge_dims_valid_crc"])}, FIELD, "size"),
        ({FIELD: _b64(_bad_pngs(img)["bomb_10mb"])}, FIELD, "exceeds"),
        ({FIELD: _b64(_bad_pngs(img)["truncated"])}, FIELD, "truncated"),
        ({FIELD: MARKER}, FIELD, "base64"),
        ({FIELD: 123}, FIELD, "must be a string"),
        ({FIELD: None}, FIELD, "missing value"),
        ({}, FIELD, "missing field"),
        ({FIELD: s, "label": 3}, "label", "unexpected field"),
        ({FIELD: s, "row_id": "dev-1"}, "row_id", "unexpected field"),
    ]
    good_rec = {FIELD: s}
    for model, pred in trained.predictors.items():
        assert isinstance(pred, Predictor)
        for rec, field, error in cases:
            before = dict(rec)
            with pytest.raises(InvalidInput) as info:
                pred.predict([good_rec, rec])
            errs = info.value.errors
            assert any(e["index"] == 1 and e["field"] == field and error in e["error"] for e in errs), (
                model,
                errs,
            )
            assert all(e["index"] == 1 for e in errs), errs
            assert all(MARKER not in str(e) for e in errs)  # the value is never quoted
            assert rec == before
        with pytest.raises(InvalidInput):
            pred.predict([good_rec] * (MAX_BATCH + 1))
        with pytest.raises(InvalidInput):
            pred.validate(good_rec)  # type: ignore[arg-type]  # one record, not a list
        with pytest.raises(InvalidInput):
            pred.validate(["not a record"])  # type: ignore[list-item]
        assert pred.predict([]) == []


def _rewrite_bundle(
    bundle: Path,
    man: CandidateManifest,
    dest: Path,
    name: str,
    new: bytes,
    *,
    transforms: dict[str, str] | None = None,
    **cfg: Any,
) -> CandidateManifest:
    """A copy of a bundle with one artifact replaced and a manifest re-digested to match it
    (`cfg` updates `inference_config`, `transforms` maps transform names to new params digests)."""
    if not dest.exists():
        shutil.copytree(bundle, dest)
        for p in dest.rglob("*"):
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
    (dest / "artifacts" / name).write_bytes(new)
    arts = [
        a.model_copy(update={"digest": digest_bytes(new)}) if a.path == name else a for a in man.artifacts
    ]
    refs = [
        t.model_copy(update={"params_digest": (transforms or {})[t.name]})
        if t.name in (transforms or {})
        else t
        for t in man.transforms
    ]
    other = man.model_copy(
        update={"artifacts": arts, "transforms": refs, "inference_config": {**man.inference_config, **cfg}}
    )
    other = CandidateManifest.model_validate(other.model_dump())
    (dest / "candidate.json").write_bytes(doc_bytes(other))
    return other


def test_normalisation_belongs_to_the_bundle(trained: Trained, tmp_path: Path) -> None:
    import torch
    import torch.nn.functional as F

    from mlops_factory.skops_io import skops_io

    images = trained.dev.images[:12]
    records = request_records(images)
    for pred in trained.predictors.values():  # validation keeps the raw uint8 pixels (V2)
        rows = pred.validate(records)
        assert all(r["image"].dtype == np.uint8 for r in rows)
        assert np.array_equal(np.stack([r["image"] for r in rows]), images)

    # linear / CNN: mean and std fitted on the lite subset only (150 of the 270 train images here)
    subset = trained.docs["baseline"]["subset"]
    assert not subset["complete"] and subset["rows"] == SUBSET < len(trained.train)
    in_subset = np.isin(trained.train.row_ids, subset["row_ids"])
    sub_mean = float((trained.train.images[in_subset].astype(np.float64) / 255).mean())
    sub_std = float((trained.train.images[in_subset].astype(np.float64) / 255).std())
    train_mean = float((trained.train.images.astype(np.float64) / 255).mean())
    with_dev = np.concatenate([trained.train.images, trained.dev.images]).astype(np.float64) / 255
    for model in ("baseline", "cnn"):
        spec = json.loads((trained.bundle(model) / "artifacts" / "transform" / "preprocess.json").read_text())
        assert spec["version"] == pp.PIXELS_VERSION and spec["scale"] == 255.0
        assert spec["mean"][0] == pytest.approx(sub_mean, rel=1e-12)
        assert spec["std"][0] == pytest.approx(sub_std, rel=1e-12)
        assert spec["mean"][0] != pytest.approx(train_mean, rel=1e-9)  # not the rest of train
        assert spec["mean"][0] != pytest.approx(float(with_dev.mean()), rel=1e-9)  # nor dev
    # MobileNet: the model card's transform (the asset's config.json): resize floor(224 / crop_pct),
    # center crop 224, bicubic, 3 channels, the card's mean/std
    cfg = json.loads((trained.paths.models / BACKBONE_ARCH / "config.json").read_text())["pretrained_cfg"]
    mspec = json.loads(
        (trained.bundle("mobilenet") / "artifacts" / "transform" / "preprocess.json").read_text()
    )
    assert (mspec["mean"], mspec["std"]) == (cfg["mean"], cfg["std"])
    assert (mspec["image_size"], mspec["channels"], mspec["interpolation"]) == (224, 3, "bicubic")
    assert mspec["resize"] == int(224 / cfg["crop_pct"]) == 256 and mspec["crop"] == cfg["crop_mode"]

    # the Predictor applies exactly the bundle's normalisation: recomputed here without the adapter
    base = trained.bundle("baseline") / "artifacts"
    lr = skops_io().load(base / "model" / "model.skops", trusted=[])
    spec = json.loads((base / "transform" / "preprocess.json").read_text())
    x = images.reshape(len(images), -1).astype(np.float64) / 255
    for xin, close in (((x - spec["mean"][0]) / spec["std"][0], True), (x, False)):
        z = xin @ lr.coef_.T + lr.intercept_
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        got = _frame(trained.predictors["baseline"].predict(records))[SCORES].to_numpy()
        assert np.allclose(got, p, rtol=0, atol=1e-9) is close

    mb = trained.bundle("mobilenet") / "artifacts" / "model"
    weights, _ = read_safetensors((mb / "backbone.safetensors").read_bytes())
    head, _ = read_safetensors((mb / "head.safetensors").read_bytes())
    net = transfer._timm().create_model(BACKBONE_ARCH, pretrained=False, num_classes=0).eval()
    net.load_state_dict({k: v for k, v in weights.items() if not k.startswith("classifier.")})
    t0 = torch.from_numpy(images.astype(np.float32) / 255).unsqueeze(1)
    t = F.interpolate(t0, size=(256, 256), mode="bicubic", align_corners=False)[:, :, 16:240, 16:240]
    t = t.clamp(0, 1).repeat(1, 3, 1, 1)
    uncropped = F.interpolate(t0, size=(224, 224), mode="bicubic", align_corners=False)
    uncropped = uncropped.clamp(0, 1).repeat(1, 3, 1, 1)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    got = _frame(trained.predictors["mobilenet"].predict(records))[SCORES].to_numpy()
    with torch.inference_mode():
        for tin, close in (((t - mean) / std, True), (t, False), ((uncropped - mean) / std, False)):
            logits = (net(tin) @ head["weight"].T + head["bias"]).double().numpy()
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            assert np.allclose(got, p, rtol=0, atol=1e-5) is close

    # a bundle whose preprocessing differs from the one the model was trained with is refused, even
    # when the candidate manifest is re-digested consistently
    for model in MODELS:
        man, bundle = trained.manifest(model), trained.bundle(model)
        spec = json.loads((bundle / "artifacts" / "transform" / "preprocess.json").read_text())
        changed = {**spec, "mean": [v + 0.01 for v in spec["mean"]]}
        new = canonical_bytes(changed)
        other = _rewrite_bundle(
            bundle,
            man,
            tmp_path / f"{model}-norm",
            "transform/preprocess.json",
            new,
            transforms={spec["version"].split("/")[0]: digest_json(changed)},
            preprocess_digest=digest_json(changed),
        )
        with pytest.raises(PredictorLoadError, match="trained with"):
            load(tmp_path / f"{model}-norm", other)
        stale = _rewrite_bundle(bundle, man, tmp_path / f"{model}-stale", "transform/preprocess.json", new)
        with pytest.raises(PredictorLoadError, match="preprocessing"):
            load(tmp_path / f"{model}-stale", stale)


# --------------------------------------------------------------------------- U05-S2


def _proportional(per_class: list[int], counts: list[int], size: int) -> bool:
    n = sum(counts)
    return all(abs(q - size * c / n) < 1 + 1e-9 for q, c in zip(per_class, counts, strict=True))


def test_lite_subset_is_class_stratified_and_imbalance_is_reported(
    trained: Trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(5)
    for _ in range(60):  # the selection rule on random imbalanced label vectors
        counts = rng.integers(1, 80, 10)
        labels = np.repeat(np.arange(10), counts)
        ids = np.array([f"r{i}" for i in rng.permutation(labels.size)])
        size = int(rng.integers(10, labels.size + 20))
        idx = vd.stratified_subset(ids, labels, size, 7)
        got = vd.class_counts(labels[idx])
        assert len(idx) == min(size, labels.size) == sum(got)
        assert len(set(idx.tolist())) == len(idx)
        assert all(g >= 1 for g in got)
        assert _proportional(got, [int(c) for c in counts], min(size, labels.size)) or min(got) == 1
        perm = rng.permutation(labels.size)  # file order does not matter, the seed does
        again = vd.stratified_subset(ids[perm], labels[perm], size, 7)
        assert set(ids[perm][again]) == set(ids[idx])
        if size < labels.size // 2:
            assert set(ids[vd.stratified_subset(ids, labels, size, 8)]) != set(ids[idx])
    assert not vd.balance(np.repeat(np.arange(10), 20), 1.5)["imbalanced"]
    report = vd.balance(np.repeat(np.arange(10), [20] * 9 + [5]), 1.5)
    assert report["imbalanced"] and report["max_min_ratio"] == 4.0 and report["missing_classes"] == []
    assert vd.balance(np.repeat(np.arange(9), 20), 1.5)["missing_classes"] == [9]

    # the template (balanced fixture, 27 train images per class): recorded as balanced, and the
    # 150-image subset keeps the class proportions (15 per class)
    sub = trained.docs["baseline"]["subset"]
    assert not sub["train_balance"]["imbalanced"] and not sub["complete"] and sub["rows"] == SUBSET
    assert set(sub["row_ids"]) < set(trained.train.row_ids.tolist())
    by_id = dict(zip(trained.train.row_ids.tolist(), trained.train.labels.tolist(), strict=True))
    assert vd.class_counts(np.array([by_id[r] for r in sub["row_ids"]])) == [15] * 10

    # an imbalanced train split and a subset smaller than train, trained by the stage code
    root = _copy(trained, tmp_path, fresh_tracking=True)
    work = vt.work(root)
    tr = trained.train
    keep = np.ones(len(tr), dtype=bool)
    keep[np.flatnonzero(tr.labels == 3)[7:]] = False  # class 3 keeps 7 of 27 images
    from mlops_factory.cases.vision_demo.artifacts import npz_bytes

    f = work / "features" / "train.npz"
    f.write_bytes(
        npz_bytes({"images": tr.images[keep], "labels": tr.labels[keep], "row_ids": tr.row_ids[keep]})
    )
    meta = json.loads((work / "features.json").read_text())
    meta["files"]["train"] = digest_file(f)
    (work / "features.json").write_text(json.dumps(meta))
    pfile = root / "pipelines" / CASE / "params.yaml"
    params = yaml.safe_load(pfile.read_text())
    params["train"]["subset"]["size"] = 100
    pfile.write_text(yaml.safe_dump(params, sort_keys=False))

    seen: list[int] = []  # every image cnn.augment receives (only train subset images)
    flipped: list[int] = []
    real = cnn.augment

    def spy(x: Any, generator: Any, hflip_p: float) -> Any:
        out = real(x, generator, hflip_p)
        seen.append(int(x.shape[0]))
        flipped.append(int((out != x).flatten(1).any(1).sum()))
        assert hflip_p == 0.5
        return out

    monkeypatch.setattr(cnn, "augment", spy)
    store = vt.local_store(root)
    docs = vt.train(root, store, only=("baseline", "cnn"))
    assert sum(seen) == 100 * int(params["train"]["cnn"]["epochs"])  # train subset only, once per epoch
    assert 0 < sum(flipped) < sum(seen)  # the augmentation really flips (some) train images
    labels_by_id = dict(zip(tr.row_ids[keep].tolist(), tr.labels[keep].tolist(), strict=True))
    counts = vd.class_counts(tr.labels[keep])
    for model in ("baseline", "cnn"):
        s = docs[model]["subset"]
        assert s["train_balance"]["imbalanced"] and s["train_balance"]["per_class"] == counts
        assert s["train_balance"]["max_min_ratio"] == pytest.approx(27 / 7, rel=1e-5)
        assert s["rows"] == 100 and not s["complete"] and set(s["row_ids"]) <= set(labels_by_id)
        per_class = vd.class_counts(np.array([labels_by_id[r] for r in s["row_ids"]]))
        assert per_class == s["subset_balance"]["per_class"] and _proportional(per_class, counts, 100)
        run = store.get_run(docs[model]["mlflow_run_id"])
        assert run.params["subset.train_imbalanced"] == "true" and run.params["subset.rows"] == "100"
        assert run.metrics["subset.train_max_min_ratio"] == pytest.approx(27 / 7, rel=1e-5)
        assert docs[model]["augmentation"] == {
            "train": "train_only_hflip" if model == "cnn" else "none",
            "dev": "none",
            "inference": "none",
        }
    assert docs["baseline"]["subset"]["row_ids"] == docs["cnn"]["subset"]["row_ids"]
    # dev scoring and the Predictor never augment
    n_aug = len(seen)
    vp.predict_dev(root, work, vt.params(root), only=("cnn",))
    cnn_pred = load_frozen(trained.paths, trained.candidates["cnn"])
    out = cnn_pred.predict(request_records(trained.dev.images))
    assert len(seen) == n_aug and cnn_pred.predict(request_records(trained.dev.images)) == out

    # a class without train images stops the stage
    gone = tr.labels != 3
    f.write_bytes(
        npz_bytes({"images": tr.images[gone], "labels": tr.labels[gone], "row_ids": tr.row_ids[gone]})
    )
    with pytest.raises(vp.TrainError, match="classes without train images"):
        vp.train(root, work, vt.params(root), tracking=store, only=("baseline",))


# --------------------------------------------------------------------------- U05-S3


def test_three_models_train_on_the_same_subset_with_backbone_lineage(
    trained: Trained, tmp_path: Path
) -> None:
    from safetensors.numpy import load_file

    docs = trained.docs
    subset_ids = np.array(docs["baseline"]["subset"]["row_ids"])
    assert {d["subset"]["rows_digest"] for d in docs.values()} == {vd.rows_digest(subset_ids)}
    assert set(subset_ids.tolist()) < set(trained.train.row_ids.tolist())
    assert len({json.dumps(d["subset"]["row_ids"]) for d in docs.values()}) == 1
    contract = yaml.safe_load((ROOT / "contracts" / "cases" / CASE / "experiment.yaml").read_text())
    loaders = {m["id"]: m["loader"] for m in contract["models"]}
    expect = {
        "baseline": {"model/model.skops": "skops"},
        "cnn": {"model/model.safetensors": "safetensors"},
        "mobilenet": {"model/backbone.safetensors": "safetensors", "model/head.safetensors": "safetensors"},
    }
    for model, files in expect.items():
        man = trained.manifest(model)
        arts = {a.path: a for a in man.artifacts}
        assert {p: arts[p].loader for p in files} == files
        assert set(files.values()) == {loaders[MODELS[model]]}
        assert {arts["transform/preprocess.json"].loader, arts["config/model.json"].loader} == {"json"}
        assert all(not a.path.endswith((".pt", ".pth", ".pkl", ".bin", ".joblib")) for a in man.artifacts)
        assert man.inference_config["subset_rows_digest"] == docs[model]["subset"]["rows_digest"]
    assert trained.manifest("baseline").artifacts[0].trusted_types == []

    # the bundled backbone is the fetched asset unchanged (frozen: same tensors, same digest)
    asset_man = json.loads((trained.paths.data / "manifests" / f"{BACKBONE_ASSET}.manifest.json").read_text())
    asset_files = {f["path"]: f["digest"] for f in asset_man["files"]}
    asset_weights = trained.paths.models / BACKBONE_ARCH / "model.safetensors"
    bundled = trained.bundle("mobilenet") / "artifacts" / "model" / "backbone.safetensors"
    assert digest_file(bundled) == asset_files["model.safetensors"] == digest_file(asset_weights)
    a, b = load_file(str(asset_weights)), load_file(str(bundled))
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    fit = docs["mobilenet"]["fit"]
    assert fit["trainable_parameters"] == 0 and fit["dropped_tensors"] == [
        "classifier.bias",
        "classifier.weight",
    ]
    head, _ = read_safetensors((bundled.parent / "head.safetensors").read_bytes())
    assert tuple(head["weight"].shape) == (10, docs["mobilenet"]["fit"]["num_features"]) == (10, 1024)

    # lineage: revision (from the source URL), license, transform and weight digests
    man = trained.manifest("mobilenet")
    cfg = man.inference_config
    revision = re.search(r"/tree/([0-9a-f]{40})$", asset_man["source"]["url"])
    assert revision is not None and cfg["backbone_revision"] == revision.group(1)
    assert cfg["backbone_license"] == asset_man["source"]["license"]
    assert cfg["backbone_weights_digest"] == asset_files["model.safetensors"]
    assert cfg["backbone_config_digest"] == asset_files["config.json"]
    backbone_manifest = DataManifest.model_validate(asset_man)
    assert cfg["backbone_manifest"] == backbone_manifest.content_digest()
    stored = DocStore.for_paths(trained.paths).get(str(cfg["backbone_manifest"]), DataManifest)
    assert stored.asset_id == BACKBONE_ASSET
    assert (cfg["image_size"], cfg["interpolation"], cfg["channel_rule"]) == (224, "bicubic", "repeat_gray")
    spec_file = trained.bundle("mobilenet") / "artifacts" / "transform" / "preprocess.json"
    transforms = {t.name: t for t in man.transforms}
    assert transforms["vision-mobilenet"].params_digest == digest_bytes(spec_file.read_bytes())
    assert cfg["preprocess_digest"] == digest_bytes(spec_file.read_bytes())
    bb = transforms[f"backbone.{BACKBONE_ARCH}"]
    assert bb.version == revision.group(1) and bb.params_digest == asset_files["model.safetensors"]
    run = trained.store.get_run(docs["mobilenet"]["mlflow_run_id"])
    assert run.params["backbone.revision"] == revision.group(1)
    assert run.params["backbone.license"] == asset_man["source"]["license"]
    assert run.params["backbone.weights_digest"] == asset_files["model.safetensors"]
    x = pp.mobilenet_tensor(trained.dev.images[:2], json.loads(spec_file.read_text()))
    assert tuple(x.shape) == (2, 3, 224, 224) and bool(
        (x[:, 0] * 0.229 + 0.485 - x[:, 1] * 0.224 - 0.456).abs().max() < 1e-5
    )

    # a backbone asset that does not match its manifest, has no pinned revision or names another
    # architecture is refused before anything is trained
    other = tmp_path / "other"
    paths = FactoryPaths(other).ensure()
    vt.write_standin_backbone(other)
    assert transfer.resolve_backbone(paths, BACKBONE_ASSET).revision == revision.group(1)
    w = paths.models / BACKBONE_ARCH / "model.safetensors"
    data = bytearray(w.read_bytes())
    data[-1] ^= 0x01
    w.write_bytes(bytes(data))
    with pytest.raises(transfer.BackboneError, match="do not match"):
        transfer.resolve_backbone(paths, BACKBONE_ASSET)
    vt.write_standin_backbone(other)
    mp = paths.data / "manifests" / f"{BACKBONE_ASSET}.manifest.json"
    doc = json.loads(mp.read_text())
    mp.write_text(json.dumps({**doc, "source": {**doc["source"], "url": "https://example.invalid/main"}}))
    with pytest.raises(transfer.BackboneError, match="revision"):
        transfer.resolve_backbone(paths, BACKBONE_ASSET)
    vt.write_standin_backbone(other)
    with pytest.raises(transfer.BackboneError, match="no manifest"):
        transfer.resolve_backbone(paths, "model-missing")


# --------------------------------------------------------------------------- U05-S4

_OPENED: list[str] | None = None
_HOOKED = False


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if _OPENED is not None and event == "open" and args and isinstance(args[0], str | bytes | os.PathLike):
        _OPENED.append(os.fsdecode(args[0]))


def test_dev_report_has_per_class_metrics_and_confusion_matrix(trained: Trained, tmp_path: Path) -> None:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

    global _OPENED, _HOOKED
    y = trained.dev.labels
    labels = list(range(10))
    for model, doc in trained.docs.items():
        report = json.loads((trained.model_dir(model) / "dev_report.json").read_text())
        pred = trained.dev_predictions(model)
        assert pred["row_id"].tolist() == trained.dev.row_ids.tolist() and "y_true" not in pred
        p = pred["label"].to_numpy()
        m = report["metrics"]
        assert report["rows"] == len(trained.dev) and report["per_class_rows"] == vd.class_counts(y)
        assert m["macro_f1"]["value"] == pytest.approx(f1_score(y, p, average="macro", labels=labels))
        assert m["accuracy"]["value"] == pytest.approx(accuracy_score(y, p))
        recalls = recall_score(y, p, average=None, labels=labels, zero_division=0)
        for k in labels:
            assert m[f"recall.class_{k}"]["value"] == pytest.approx(recalls[k]), (model, k)
        assert report["confusion_matrix"]["counts"] == confusion_matrix(y, p, labels=labels).tolist()
        assert doc["dev_metrics"] == m
        run = trained.store.get_run(doc["mlflow_run_id"])
        assert run.metrics["dev.macro_f1"] == m["macro_f1"]["value"]
        assert all(run.metrics[f"dev.recall.class_{k}"] == m[f"recall.class_{k}"]["value"] for k in labels)
    # only official-train rows are used for training and dev; acceptance rows are official test
    for split in (trained.train, trained.dev):
        assert not any(str(r).startswith("test-") for r in split.row_ids)
    acceptance = np.load(trained.paths.operator / "acceptance" / CASE / "acceptance.npz", allow_pickle=False)
    assert all(str(r).startswith("test-") for r in acceptance["row_ids"])

    # the trusted-side dev inputs (G01 drafts): dev labels joined to the saved predicted labels
    from mlops_factory.contracts.contracts import EvaluationContract
    from mlops_factory.contracts.registry import load_document

    contract = load_document(
        ROOT / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract
    )
    assert isinstance(contract, EvaluationContract)
    d = case_module(CASE, "evaldata").dev_inputs(trained.root, "baseline", contract)
    order = {r: i for i, r in enumerate(trained.dev.row_ids.tolist())}
    at = [order[r] for r in d.row_ids]
    assert np.array_equal(d.y_true, y[at])
    assert np.array_equal(d.scores, trained.dev_predictions("baseline")["label"].to_numpy()[at])
    assert d.metric_params == {"macro_f1": {"n_classes": 10.0}, "accuracy": {"n_classes": 10.0}}
    assert all(np.array_equal(d.slices[f"class_{k}"], d.y_true == k) for k in labels)

    # undefined metrics are inconclusive, never 0
    few = devmetrics.dev_report(np.array([0, 1, 1]), np.array([0, 1, 0]))
    assert (
        few["metrics"]["macro_f1"]["status"] == "inconclusive" and few["metrics"]["macro_f1"]["value"] is None
    )
    assert few["metrics"]["recall.class_5"]["status"] == "inconclusive"
    assert few["metrics"]["recall.class_1"]["value"] == 0.5 and few["metrics"]["accuracy"]["value"] == 2 / 3

    # training and dev prediction never open the acceptance area, even when it is unreadable
    root = _copy(trained, tmp_path, fresh_tracking=True)
    operator = FactoryPaths(root).operator
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED = True
    operator.chmod(0)
    _OPENED = []
    try:
        docs = vt.train(root, vt.local_store(root), only=("baseline",))
        opened = list(_OPENED)
    finally:
        _OPENED = None
        operator.chmod(0o755)
    assert opened and not [o for o in opened if "/.factory/operator" in o or "acceptance" in o]
    assert docs["baseline"]["artifacts"] == trained.docs["baseline"]["artifacts"]
    # a row of the official test set in the training input stops the stage
    work = vt.work(root)
    tr = trained.train
    ids = tr.row_ids.copy()
    ids[0] = "test-17"
    from mlops_factory.cases.vision_demo.artifacts import npz_bytes

    (work / "features" / "train.npz").write_bytes(
        npz_bytes({"images": tr.images, "labels": tr.labels, "row_ids": ids})
    )
    with pytest.raises(vp.TrainError, match="official test"):
        vp.train(root, work, vt.params(root), tracking=vt.local_store(root), only=("baseline",))


# --------------------------------------------------------------------------- U05-S5


_SUBPROCESS = """
import json, sys
from pathlib import Path
from mlops_factory.cases.vision_demo.candidate import load_frozen
from mlops_factory.paths import FactoryPaths
paths = FactoryPaths(Path(sys.argv[1]))
req = json.loads(Path(sys.argv[2]).read_text())
out = {m: load_frozen(paths, d).predict(req["records"]) for m, d in req["candidates"].items()}
Path(sys.argv[3]).write_text(json.dumps(out))
"""


def test_cpu_save_load_is_deterministic(trained: Trained, tmp_path: Path) -> None:
    # re-saving a loaded model gives the same bytes
    work = {m: trained.model_dir(m) for m in MODELS}
    data = (work["baseline"] / "model.skops").read_bytes()
    assert linear.to_bytes(linear.loads(data)) == data
    data = (work["cnn"] / "model.safetensors").read_bytes()
    net, meta = cnn.load(data, trained.docs["cnn"]["params"]["channels"])
    assert cnn.to_bytes(net, meta) == data
    data = (work["mobilenet"] / "head.safetensors").read_bytes()
    head, meta = transfer.load_head(data, 1024)
    assert transfer.head_bytes(head, meta) == data
    # predict_dev reloaded the saved files and reproduced the training-time probabilities exactly
    for model, doc in trained.docs.items():
        probs = trained.dev_predictions(model)[SCORES].to_numpy()
        assert array_digest(probs) == doc["dev_predictions"]["digest"]

    # a prediction does not depend on the other images of the request
    records = request_records(trained.dev.images)
    expected = {m: p.predict(records) for m, p in trained.predictors.items()}
    for model, pred in trained.predictors.items():
        single = [pred.predict([r])[0] for r in records[:9]]
        rev = pred.predict(records[::-1])[::-1]
        threes = [o for i in range(0, len(records), 3) for o in pred.predict(records[i : i + 3])]
        assert single == expected[model][:9] and rev == expected[model] and threes == expected[model]

    # another process loading the same bundles returns the same bytes
    req = tmp_path / "req.json"
    req.write_text(json.dumps({"records": records, "candidates": trained.candidates}))
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS, str(trained.root), str(req), str(out)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "FACTORY_NO_NETWORK": "1"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(out.read_text()) == json.loads(json.dumps(expected))

    # training the same trial again (here in another process than the template's when run under
    # xdist) writes byte-identical artifacts and re-sends the same MLflow record
    root = _copy(trained, tmp_path)
    again = vp.train(root, vt.work(root), vt.params(root), tracking=vt.local_store(root))
    for model, doc in trained.docs.items():
        assert again[model]["artifacts"] == doc["artifacts"], model
        assert again[model]["trial_key"] == doc["trial_key"] and again[model]["mlflow_run_reused"]
        assert again[model]["mlflow_run_id"] == doc["mlflow_run_id"]
        assert again[model]["dev_predictions"] == doc["dev_predictions"]
        for name in doc["artifacts"]:
            assert (vt.work(root) / "model" / model / name).read_bytes() == (
                trained.model_dir(model) / name
            ).read_bytes()

    # predict_dev refuses to publish probabilities that differ from the training-time ones
    tj = vt.work(root) / "model" / "baseline" / "train.json"
    doc = json.loads(tj.read_text())
    doc["dev_predictions"]["digest"] = "sha256:" + "0" * 64
    tj.write_text(json.dumps(doc))
    with pytest.raises(vp.TrainError, match="differ"):
        vp.predict_dev(root, vt.work(root), vt.params(root), only=("baseline",))


# --------------------------------------------------------------------------- U05-S6


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_pipeline_trains_baseline_and_comparisons_with_mlflow_evidence(tmp_path: Path) -> None:
    root = vt.make_project(tmp_path, n_train=200, n_test=20)
    spec_deps = stage_deps(root, CASE)
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    for name in ("train", "predict_dev"):
        assert set(STAGE_DEPS[name]) <= set(spec_deps[name]["deps"])
    # freeze, serving and the trusted-side evaluation inputs are not training inputs
    not_train = {f"{PKG}/candidate.py", f"{PKG}/predictor.py", f"{PKG}/evaldata.py"}
    assert package - set(spec_deps["train"]["deps"]) == not_train
    assert f".factory/models/{BACKBONE_ARCH}/model.safetensors" in spec_deps["train"]["deps"]

    rec = run(root, CASE)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["ran"] == ["validate", "split", "features", "train", "predict_dev"]
    paths = FactoryPaths(root)
    work = paths.work / CASE
    store = vt.local_store(root)
    dev = vd.load_split(work / "features" / "dev.npz")
    runs = {}
    for model, model_id in MODELS.items():
        doc = json.loads((work / "model" / model / "train.json").read_text())
        found = store.find_runs(TAG_TRIAL, doc["trial_key"])
        assert [r.run_id for r in found] == [doc["mlflow_run_id"]]
        r = runs[model] = found[0]
        assert r.status == "FINISHED" and r.experiment == "vision_demo"
        assert r.tags[TAG_BASELINE] == ("true" if model == "baseline" else "false")
        assert r.params["model_id"] == model_id and r.params["device"] == "cpu"
        assert r.params["subset.rows_digest"] == runs["baseline"].params["subset.rows_digest"]
        for name in ("dev.macro_f1", "dev.accuracy", *(f"dev.recall.class_{k}" for k in range(10))):
            assert 0.0 <= r.metrics[name] <= 1.0, (model, name)
        assert r.metrics["dev.rows"] == len(dev) and r.metrics["resource.wall_seconds"] >= 0
        for split in ("train", "dev"):
            assert r.tags[f"factory.dataset.vision-features.{split}"] == digest_file(
                work / "features" / f"{split}.npz"
            )
        art = Path(store.client.get_run(r.run_id).info.artifact_uri.removeprefix("file://")) / "model"
        for name, digest in doc["artifacts"].items():
            assert r.params[f"artifact.{name}"] == digest == digest_file(art / name)
        assert (art / "signature.json").is_file()
        pred = pd.read_parquet(work / "predictions" / model / "dev.parquet")
        assert list(pred.columns) == ["row_id", "label", *SCORES]
        assert pred["row_id"].tolist() == dev.row_ids.tolist() and pred["label"].dtype == np.int64
        assert np.allclose(pred[SCORES].sum(axis=1), 1.0, atol=1e-9)
    assert len({r.run_id for r in runs.values()}) == 3

    # a cache hit is not a new training run: nothing re-runs and MLflow has the same three runs
    again = run(root, CASE)
    assert again["exit_code"] == 0 and again["ran"] == [], again
    for model, r in runs.items():
        doc = json.loads((work / "model" / model / "train.json").read_text())
        assert [x.run_id for x in store.find_runs(TAG_TRIAL, doc["trial_key"])] == [r.run_id]


# --------------------------------------------------------------------------- U05-S7


def test_frozen_candidate_loads_with_the_interface_schemas(trained: Trained, tmp_path: Path) -> None:
    from mlops_factory.serving.loader import load_predictor

    records = request_records(trained.dev.images[:16])
    names = list(output_fields(CASE))
    for model, digest in trained.candidates.items():
        check = verify_candidate(trained.paths, digest, data=True)
        assert check.ok, check.problems
        man, bundle = trained.manifest(model), trained.bundle(model)
        assert (bundle / "schema" / "input.json").read_bytes() == canonical_bytes(input_schema(CASE))
        assert (bundle / "schema" / "output.json").read_bytes() == canonical_bytes(output_schema(CASE))
        assert man.input_schema == digest_json(input_schema(CASE))
        assert man.output_schema == digest_json(output_schema(CASE))
        mv = trained.store.get_model_version(
            f"vision_demo-{MODELS[model]}", int(man.run.mlflow_model_version or 0)
        )
        assert mv.run_id == man.run.mlflow_run_id == trained.docs[model]["mlflow_run_id"]

        pred = resolve_loader(CASE)(bundle, man)
        assert isinstance(pred, Predictor)
        info = pred.info
        assert info.case == CASE and info.candidate == digest and info.model_id == MODELS[model]
        assert info.model_version == mv.version and info.max_batch == MAX_BATCH
        assert (info.input_schema, info.output_schema) == (man.input_schema, man.output_schema)
        pred.warmup()
        out = pred.predict(records)
        for o in out:
            assert list(o) == names
            assert type(o["label"]) is int and 0 <= o["label"] <= 9
            assert all(type(o[s]) is float and 0.0 <= o[s] <= 1.0 for s in SCORES)
            assert abs(sum(o[s] for s in SCORES) - 1.0) <= 1e-6
            assert o["label"] == int(np.argmax([o[s] for s in SCORES]))
        json.dumps(out, allow_nan=False)
        served = load_predictor(trained.paths, digest)
        assert served.warmed and served.manifest == man and served.predictor.info == info
        assert served.predictor.predict(records) == out

        broken = tmp_path / f"bundle-{model}"
        shutil.copytree(bundle, broken)
        target = broken / "artifacts" / man.artifacts[0].path
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(broken, man)
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(
                bundle, CandidateManifest.model_validate({**man.model_dump(), "case": "nlp_demo"})
            )
        other = "small-cnn" if model == "baseline" else "linear-pixels"
        with pytest.raises(PredictorLoadError):
            resolve_loader(CASE)(
                bundle, CandidateManifest.model_validate({**man.model_dump(), "model_id": other})
            )


def test_predictor_on_built_requests_matches_dev_predictions(trained: Trained) -> None:
    from PIL import Image

    records = request_records(trained.dev.images)
    for rec, img in zip(records, trained.dev.images, strict=True):
        assert list(rec) == [FIELD]  # no row id, no label
        raw = base64.b64decode(rec[FIELD], validate=True)
        assert len(raw) <= VISION_MAX_PNG_BYTES and raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert raw[12:16] == b"IHDR" and raw[16:29] == (28).to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
        # decoded by hand (one IDAT, filter 0 on every row) and by Pillow: the source pixels
        n = int.from_bytes(raw[33:37], "big")
        assert raw[37:41] == b"IDAT" and raw[41 + n + 4 + 4 : 41 + n + 4 + 8] == b"IEND"
        rows = zlib.decompress(raw[41 : 41 + n])
        assert len(rows) == 28 * 29 and set(rows[::29]) == {0}
        expected = np.frombuffer(b"".join(rows[r * 29 + 1 : r * 29 + 29] for r in range(28)), np.uint8)
        assert np.array_equal(expected.reshape(28, 28), img)
        with Image.open(io.BytesIO(raw)) as im:
            assert im.mode == "L" and np.array_equal(np.array(im), img)
    table = batch_table(trained.dev.images, trained.dev.row_ids.tolist())
    assert table.column_names == ["row_id", FIELD]  # type: ignore[attr-defined]
    for model, pred in trained.predictors.items():
        got = _frame(pred.predict(records))
        file = trained.dev_predictions(model)
        assert got["label"].tolist() == file["label"].tolist(), model
        assert np.array_equal(got[SCORES].to_numpy(), file[SCORES].to_numpy()), model  # identical floats


# --------------------------------------------------------------------------- U05-S8


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(client: Any, proc: subprocess.Popen[bytes], timeout: float = 300.0) -> dict[str, Any]:
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"worker exited early with {proc.returncode}"
        try:
            r = client.get("/readyz")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.TransportError:
            pass
        time.sleep(0.25)
    raise AssertionError("worker did not become ready")


@pytest.mark.timeout(900)
def test_online_records_and_batch_agree(trained: Trained, tmp_path: Path) -> None:
    import httpx

    from mlops_factory.batch.run import run_batch
    from mlops_factory.interfaces.batch import BatchRequest

    root = _copy(trained, tmp_path)
    paths = FactoryPaths(root)
    candidate = trained.candidates["cnn"]
    images, ids = trained.dev.images[:20], trained.dev.row_ids[:20].tolist()
    records = request_records(images)
    expected = trained.predictors["cnn"].predict(records)
    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [
        sys.executable,
        "-m",
        "mlops_factory.serving.worker",
        "--candidate",
        candidate,
        "--port",
        str(port),
    ]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client:
            ready = _wait_ready(client, proc)
            assert ready["candidate"] == candidate and ready["case"] == CASE
            r = client.post("/v1/predict", json={"records": records}, headers={"Idempotency-Key": "u05-s8"})
            assert r.status_code == 200, r.text
            online = r.json()
            assert online["predictions"] == expected
            bad = client.post("/v1/predict", json={"records": [{FIELD: MARKER}]})
            assert bad.status_code == 422 and bad.json()["errors"][0]["field"] == FIELD
            rgb = _b64(_bad_pngs(images[0])["rgb"])
            assert client.post("/v1/predict", json={"records": [{FIELD: rgb}]}).status_code == 422
    finally:
        proc.terminate()
        try:
            code = proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait(10)
    assert code == 0, log.read_text()[-2000:]

    # S02: the request and one event per record are durable; no image bytes are recorded
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        req = dict(
            conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key='u05-s8'").fetchone()
        )
        events = [
            json.loads(e["event_json"]) for e in conn.execute("SELECT event_json FROM prediction_events")
        ]
        dump = "\n".join(conn.iterdump())
    finally:
        conn.close()
    ok = [e for e in events if e["idempotency_key"] == "u05-s8"]
    assert req["state"] == "ok" and req["n_records"] == len(records) and len(ok) == len(records)
    assert all(e["feature_summary"] == {} for e in ok)
    stored = dump + "".join(
        p.read_bytes().decode("latin-1") for p in paths.factory.glob("control.sqlite*") if p.is_file()
    )
    texts = [log.read_text()]
    for rec, img in zip(records, images, strict=True):
        mid = len(rec[FIELD]) // 2
        probe = rec[FIELD][mid : mid + 40]  # compressed pixel data, different for every image
        pixels = img.tobytes()[300:340].decode("latin-1")
        assert probe not in stored and pixels not in stored and all(probe not in t for t in texts)
    assert MARKER not in stored and MARKER not in log.read_text()

    # S03: batch scores the same candidate with identical values, chunked differently
    inp = tmp_path / "batch.parquet"
    import pyarrow.parquet as pq

    pq.write_table(batch_table(images, ids), inp)  # type: ignore[arg-type]
    result = run_batch(paths, BatchRequest(case=CASE, candidate=candidate, input_path=inp, chunk_rows=7))
    assert result.state == "completed" and result.output_manifest is not None
    man = json.loads(result.output_manifest.read_text())
    out = pq.read_table(result.output_manifest.parent / man["output_file"]).to_pylist()
    assert [o.pop("row_id") for o in out] == ids
    assert out == online["predictions"]
    published = "".join(
        f.read_bytes().decode("latin-1") for f in result.output_manifest.parent.rglob("*") if f.is_file()
    )
    for rec in records:
        mid = len(rec[FIELD]) // 2
        assert rec[FIELD][mid : mid + 40] not in published  # outputs only, never the request images
    assert man["candidate"] == online["candidate"] == candidate
    assert man["model_version"] == online["model_version"] == ready["model_version"]
    assert (man["input_schema"], man["output_schema"]) == (ready["input_schema"], ready["output_schema"])
    # the record the server rejects is a failed row in batch (with the contract's tolerance raised)
    dpath = root / "contracts" / "cases" / CASE / "deployment.yaml"
    dep = yaml.safe_load(dpath.read_text())
    dpath.write_text(yaml.safe_dump({**dep, "batch_max_failed_row_rate": 1.0}, sort_keys=False))
    import pyarrow as pa

    one = pa.table({"row_id": ["x1", "x2"], FIELD: [rgb, records[0][FIELD]]})
    pq.write_table(one, tmp_path / "bad.parquet")
    failed = run_batch(
        paths, BatchRequest(case=CASE, candidate=candidate, input_path=tmp_path / "bad.parquet")
    )
    assert failed.state == "completed" and failed.failed_rows == 1 and failed.failed_manifest is not None
    entries = json.loads(failed.failed_manifest.read_text())["entries"]
    assert entries == [{"row_id": "x1", "errors": [{"field": FIELD, "code": "invalid_input"}]}]
    mid = len(rgb) // 2
    assert rgb[mid : mid + 40] not in failed.failed_manifest.read_text()


# --------------------------------------------------------------------------- U05-S9


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_smoke_vision_runs_end_to_end(tmp_path: Path) -> None:
    assert case_module(CASE, package="mlops_factory.testing").run_smoke is vt.run_smoke  # `make smoke`
    out = vt.run_smoke(tmp_path)
    assert out["case"] == CASE and "not performance evidence" in out["data"]
    assert set(out["models"]) == set(MODELS)
    for model, m in out["models"].items():
        assert m["candidate"].startswith("sha256:") and isinstance(m["model_version"], int), model
        assert m["predicted"] == 20 and m["matches_dev_predictions"] is True
    assert len({m["candidate"] for m in out["models"].values()}) == 3
    assert out["subset_rows"] == 180


# --------------------------------------------------------------------------- review regressions (U05)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def _filter_row(kind: int, line: np.ndarray, prev: np.ndarray) -> bytes:
    """The PNG encoder's filter of one scanline (the inverse of what the reader must undo)."""
    out = bytearray([kind])
    for i in range(28):
        a = int(line[i - 1]) if i else 0
        b = int(prev[i])
        c = int(prev[i - 1]) if i else 0
        pred = (0, a, b, (a + b) // 2, _paeth(a, b, c))[kind]
        out.append((int(line[i]) - pred) % 256)
    return bytes(out)


def test_png_reader_reconstructs_every_filter_type(trained: Trained) -> None:
    """Review fix 1: the pixels are reconstructed by the adapter itself (filter types 0..4)."""
    from PIL import Image

    rng = np.random.default_rng(11)
    gradient = (np.add.outer(np.arange(28), np.arange(28)) * 4).astype(np.uint8)
    images = [trained.dev.images[0], rng.integers(0, 256, (28, 28), dtype=np.uint8), gradient]
    plans = [[k] * 28 for k in range(5)] + [[r % 5 for r in range(28)], rng.integers(0, 5, 28).tolist()]
    for img in images:
        for kinds in plans:
            zero = np.zeros(28, dtype=np.uint8)
            raw = b"".join(_filter_row(int(kinds[r]), img[r], img[r - 1] if r else zero) for r in range(28))
            data = _crafted(idat=zlib.compress(raw))
            assert np.array_equal(vpng.image_from_base64(_b64(data)), img), kinds
            with Image.open(io.BytesIO(data)) as im:  # Pillow, as an outside oracle, agrees
                assert np.array_equal(np.array(im), img)
            stream = zlib.compress(raw)  # the stream split over three consecutive IDAT chunks
            thirds = [stream[: len(stream) // 3], stream[len(stream) // 3 : 2 * len(stream) // 3]]
            parts = [*thirds, stream[2 * len(stream) // 3 :]]
            split = _crafted(extra=b"".join(_chunk(b"IDAT", x) for x in parts[:2]), idat=parts[2])
            assert np.array_equal(vpng.image_from_base64(_b64(split)), img)
        for optimize in (False, True):  # whatever filters Pillow's encoder picks
            buf = io.BytesIO()
            Image.fromarray(img, mode="L").save(buf, format="PNG", optimize=optimize)
            assert np.array_equal(vpng.image_from_base64(_b64(buf.getvalue())), img)


def test_apng_and_ancillary_chunks_are_refused_by_the_predictor(trained: Trained) -> None:
    """Review fixes 1 and 3: an APNG frame control chunk changed the decoded image; compressed
    text chunks were inflated by Pillow. Only IHDR/IDAT/IEND are accepted now."""
    pred = trained.predictors["cnn"]
    images = trained.dev.images
    clean = pred.predict(request_records(images))
    for i, img in enumerate(images):
        good = {FIELD: _b64(vpng.encode_png(img))}
        for name, data in _ancillary_pngs(img).items():
            with pytest.raises(InvalidInput) as info:
                pred.predict([good, {FIELD: _b64(data)}])
            errs = info.value.errors
            assert errs == [{"index": 1, "field": FIELD, "error": errs[0]["error"]}], (i, name)
            assert "chunk other than IHDR, IDAT and IEND" in errs[0]["error"]
    # a full batch of accepted-size PNGs, each with 14 zTXt chunks (1 MiB each when inflated)
    ztxt = next(v for k, v in _ancillary_pngs(images[0]).items() if k.startswith("ztxt_x"))
    batch = [{FIELD: _b64(ztxt)}] * MAX_BATCH
    tracemalloc.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(InvalidInput) as info:
            pred.validate(batch)
        elapsed = time.monotonic() - t0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [e["index"] for e in info.value.errors] == list(range(MAX_BATCH))
    assert peak < 16 * 2**20 and elapsed < 20.0, (peak, elapsed)  # inflated: 14 MiB per record
    assert pred.predict(request_records(images)) == clean


def test_bundled_backbone_is_tied_to_its_lineage(trained: Trained, tmp_path: Path) -> None:
    """Review fix 2: a swapped backbone with a re-digested manifest entry loaded and predicted under
    the recorded revision. Every record of the backbone must name the bundled file."""
    from safetensors.torch import load as st_load
    from safetensors.torch import save as st_save

    man, bundle = trained.manifest("mobilenet"), trained.bundle("mobilenet")
    tensors = st_load((bundle / "artifacts" / "model" / "backbone.safetensors").read_bytes())
    tensors["conv_stem.weight"] = tensors["conv_stem.weight"] + 0.25  # another backbone, same shapes
    forged = bytes(st_save(tensors))
    fd = digest_bytes(forged)
    assert fd != man.inference_config["backbone_weights_digest"]
    dest = tmp_path / "forged"
    bb = f"backbone.{BACKBONE_ARCH}"
    layers: list[tuple[dict[str, Any], dict[str, str] | None]] = [
        ({}, None),  # the manifest's artifact entry only (the reviewer's reproduction)
        ({"backbone_weights_digest": fd}, None),  # + inference_config
        ({"backbone_weights_digest": fd}, {bb: fd}),  # + the backbone transform
    ]
    other = man
    for cfg, transforms in layers:
        other = _rewrite_bundle(
            bundle, man, dest, "model/backbone.safetensors", forged, transforms=transforms, **cfg
        )
        with pytest.raises(PredictorLoadError, match="backbone"):
            load(dest, other)
    # + config/model.json rewritten to the forged digest: the head's own metadata still names the
    # backbone it was trained on
    doc = json.loads((dest / "artifacts" / "config" / "model.json").read_text())
    doc["architecture"]["backbone_weights_digest"] = fd
    final = _rewrite_bundle(bundle, other, dest, "config/model.json", canonical_bytes(doc))
    with pytest.raises(PredictorLoadError, match="the one the head was trained on"):
        load(dest, final)
    # the untouched bundle loads and predicts as before
    records = request_records(trained.dev.images[:4])
    assert load(bundle, man).predict(records) == trained.predictors["mobilenet"].predict(records)


def test_scoring_leaves_process_state_unchanged(trained: Trained) -> None:
    """Review fix 4: thread count, global RNG, environment and the deterministic-algorithms flag are
    left as found, and the predictions stay identical whatever the caller's thread count."""
    import threading

    import torch

    records = request_records(trained.dev.images)
    initial = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        rng = torch.random.get_rng_state().clone()
        env = dict(os.environ)
        det = torch.are_deterministic_algorithms_enabled()
        for model, pred in trained.predictors.items():
            got = _frame(pred.predict(records))
            file = trained.dev_predictions(model)
            assert np.array_equal(got[SCORES].to_numpy(), file[SCORES].to_numpy()), model
        spec = json.loads((trained.bundle("cnn") / "artifacts" / "transform" / "preprocess.json").read_text())
        cnn.fit(trained.train.images[:16], trained.train.labels[:16], spec, seed=0, params={"batch_size": 8})
        transfer.fit_head(torch.ones(16, 1024), trained.train.labels[:16], seed=0, params={"epochs": 1})
        for digest in trained.candidates.values():
            load_frozen(trained.paths, digest)
        assert torch.get_num_threads() == 3
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert dict(os.environ) == env
        assert torch.are_deterministic_algorithms_enabled() == det
        # two inference threads of one process at once (the serving worker runs up to two)
        results: dict[int, list[dict[str, Any]]] = {}
        pred = trained.predictors["mobilenet"]

        def work(i: int) -> None:
            results[i] = pred.predict(records)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results[0] == results[1] == pred.predict(records)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(initial)


_IMPORTS = """
import json, sys
import mlops_factory.cases.vision_demo.pipeline, mlops_factory.cases.vision_demo.transfer
import mlops_factory.cases.vision_demo.builder, mlops_factory.lineage.docs, mlops_factory.contracts.manifests
import mlops_factory.contracts.contracts, mlops_factory.contracts.registry
print(json.dumps(sorted(m.__file__ for k, m in sys.modules.items() if k.startswith("mlops_factory"))))
"""
# imported by the train stage but they only parse the contracts it checks or declare types
_NOT_SHAPING = {
    "src/mlops_factory/__init__.py",
    "src/mlops_factory/_psutil_compat.py",  # psutil SystemError as AccessDenied (H02-R2)
    "src/mlops_factory/cases/__init__.py",
    "src/mlops_factory/caseids.py",
    "src/mlops_factory/contracts/__init__.py",
    "src/mlops_factory/evaluation/__init__.py",
    "src/mlops_factory/interfaces/__init__.py",
    "src/mlops_factory/lineage/__init__.py",
    "src/mlops_factory/contracts/contracts.py",
    "src/mlops_factory/contracts/registry.py",
    "src/mlops_factory/contracts/tasks.py",
    "src/mlops_factory/contracts/experiment_diff.py",  # C03: contract diff and tuning checks (validation)
    "src/mlops_factory/contracts/pipeline_spec.py",  # C03: pipeline.spec models and cache key (validation)
    "src/mlops_factory/interfaces/evaluation.py",
}


def test_stage_deps_cover_the_shared_modules(trained: Trained, tmp_path: Path) -> None:
    """Review fix 5: every project module the train stage imports that shapes what it writes or
    logs is a stage dependency and part of the code digest (hence of the trial key)."""
    proc = subprocess.run([sys.executable, "-c", _IMPORTS], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    imported = {str(Path(f).resolve().relative_to(ROOT)) for f in json.loads(proc.stdout)}
    assert "src/mlops_factory/evaluation/metrics.py" in imported  # the check is not vacuous
    assert imported - _NOT_SHAPING <= set(STAGE_DEPS["train"]), sorted(
        imported - _NOT_SHAPING - set(STAGE_DEPS["train"])
    )
    for shared in ("canonical.py", "skops_io.py", "evaluation/metrics.py", "lineage/docs.py"):
        assert f"src/mlops_factory/{shared}" in STAGE_DEPS["train"]
    for shared in ("canonical.py", "skops_io.py", "interfaces/cases.py"):
        assert f"src/mlops_factory/{shared}" in STAGE_DEPS["predict_dev"]
    spec_deps = stage_deps(trained.root, CASE)
    assert set(STAGE_DEPS["train"]) <= set(spec_deps["train"]["deps"])
    root = _copy(trained, tmp_path)
    before = vp.code_digest(root)
    settings = vp._settings(vt.params(root))
    meta = json.loads((vt.work(root) / "features.json").read_text())
    key = vp.trial_key("baseline", meta, settings, before)
    metrics = root / "src" / "mlops_factory" / "evaluation" / "metrics.py"
    metrics.write_text(metrics.read_text() + "\n# a change to the metric library\n")
    after = vp.code_digest(root)
    assert after != before and vp.trial_key("baseline", meta, settings, after) != key


def test_mobilenet_transform_follows_the_model_card() -> None:
    """Review fix 7: resize floor(input_size / crop_pct), center crop to input_size, the card's
    interpolation and mean/std; anything this adapter does not implement is refused."""
    cfg = vt.STANDIN_CONFIG
    spec = pp.mobilenet_spec(cfg, BACKBONE_ARCH)
    card = cfg["pretrained_cfg"]
    assert (spec["resize"], spec["image_size"], spec["crop"]) == (256, 224, "center")
    assert (spec["mean"], spec["std"], spec["interpolation"]) == (card["mean"], card["std"], "bicubic")
    pp.check_spec(spec)
    full = pp.mobilenet_spec({"pretrained_cfg": {**card, "crop_pct": 1.0}}, BACKBONE_ARCH)
    assert full["resize"] == 224
    x = pp.mobilenet_tensor(np.zeros((2, 28, 28), dtype=np.uint8), spec)
    assert tuple(x.shape) == (2, 3, 224, 224)
    for change in ({"crop_mode": "squash"}, {"interpolation": "bilinear"}, {"crop_pct": 0.0}):
        with pytest.raises(pp.PreprocessError):
            pp.mobilenet_spec({"pretrained_cfg": {**card, **change}}, BACKBONE_ARCH)
    with pytest.raises(pp.PreprocessError):
        pp.check_spec({**spec, "crop": "none"})
