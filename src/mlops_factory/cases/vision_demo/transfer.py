"""Comparison `mobilenetv3-transfer`: a frozen timm MobileNetV3-Small backbone + a trained head (U05).

Backbone (never downloaded, never fine-tuned):
- `resolve_backbone` reads the fetched asset's manifest (`.factory/data/manifests/<asset>.manifest.json`,
  B02), re-hashes its files with the shared lineage check (`lineage.docs.verify_data_manifest`,
  which resolves `model-*` assets to `.factory/models/<arch>/`) and refuses any mismatch. The
  revision is the commit in the manifest's source URL (`.../tree/<40 hex>`); the license and
  publisher come from the manifest. `config.json` must name the expected architecture.
- `build_backbone` creates `timm.create_model(<arch>, pretrained=False, num_classes=0)` (no hub, no
  network, no `trust_remote_code`; the global RNG state is restored afterwards), loads the
  safetensors weights without the 1000-class `classifier.*` tensors (strict for every other
  tensor), puts it in eval mode and freezes every parameter. The weights file is bundled unchanged
  (`model/backbone.safetensors`, the asset's digest), so a candidate is self-contained and its
  backbone is identified by that digest.

Head: `Linear(num_features -> 10)` trained with Adam on the backbone features of the lite train
subset (computed once, in eval mode, through the fixed-chunk path). No augmentation: the features
are computed once, so a random flip would need the backbone in the training loop.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_file, loads_strict
from mlops_factory.cases.vision_demo import BACKBONE_ARCH, BACKBONE_FILES, N_CLASSES
from mlops_factory.cases.vision_demo.artifacts import ArtifactError, read_safetensors, safetensors_bytes
from mlops_factory.cases.vision_demo.preprocess import mobilenet_tensor
from mlops_factory.cases.vision_demo.runtime import global_rng_kept, padded_chunks, seeded_init, torch_threads
from mlops_factory.paths import FactoryPaths

FAMILY = "frozen_mobilenetv3_small_head"
DEFAULTS: dict[str, Any] = {"epochs": 30, "batch_size": 64, "lr": 0.001, "weight_decay": 0.0001}
CLASSIFIER_PREFIX = "classifier."
_REVISION = re.compile(r"/tree/([0-9a-f]{40})/?$")


class BackboneError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackboneAsset:
    asset_id: str
    manifest_digest: str
    revision: str
    license: str
    publisher: str
    source_url: str
    architecture: str
    weights: Path
    weights_digest: str
    config: dict[str, Any]
    config_digest: str
    manifest: Any  # the DataManifest

    def lineage(self) -> dict[str, str]:
        return {
            "backbone_asset": self.asset_id,
            "backbone_manifest": self.manifest_digest,
            "backbone_revision": self.revision,
            "backbone_license": self.license,
            "backbone_publisher": self.publisher,
            "backbone_architecture": self.architecture,
            "backbone_weights_digest": self.weights_digest,
            "backbone_config_digest": self.config_digest,
        }


def resolve_backbone(paths: FactoryPaths, asset_id: str) -> BackboneAsset:
    from pydantic import ValidationError

    from mlops_factory.contracts.manifests import DataManifest
    from mlops_factory.lineage.docs import data_base, verify_data_manifest

    mp = paths.data / "manifests" / f"{asset_id}.manifest.json"
    if not mp.is_file():
        raise BackboneError(f"{asset_id}: no manifest; run `factory fetch --case vision` first")
    try:
        man = DataManifest.model_validate_json(mp.read_text())
    except ValidationError as exc:
        raise BackboneError(f"{asset_id}: invalid manifest ({exc.error_count()} errors)") from exc
    if man.asset_id != asset_id or man.case not in (
        None,
        "vision",
        "vision_demo",
    ):  # a manifest of the old id reads
        raise BackboneError(f"{mp.name} describes {man.asset_id} for case {man.case}")
    check = verify_data_manifest(paths, man)
    if check.problems:
        raise BackboneError("backbone files do not match their manifest: " + "; ".join(check.problems))
    names = {f.path: f for f in man.files}
    missing = [n for n in BACKBONE_FILES if n not in names]
    if missing:
        raise BackboneError(f"{asset_id}: the manifest lists no {missing}")
    m = _REVISION.search(man.source.url)
    if m is None:
        raise BackboneError(f"{asset_id}: the source URL does not pin a 40-hex revision")
    revision = m.group(1)
    noted = [n.split(" ", 1)[1] for n in man.notes if n.startswith("revision ")]
    if noted and noted[0] != revision:
        raise BackboneError(f"{asset_id}: the noted revision differs from the source URL")
    base = data_base(paths, man)
    config_path, weights = base / "config.json", base / "model.safetensors"
    config = loads_strict(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("architecture") != BACKBONE_ARCH:
        raise BackboneError(f"{asset_id}: config.json does not describe {BACKBONE_ARCH}")
    # the files were re-hashed above; the digests recorded are the manifest's (== the files')
    return BackboneAsset(
        asset_id=asset_id,
        manifest_digest=man.content_digest(),
        revision=revision,
        license=man.source.license,
        publisher=man.source.publisher,
        source_url=man.source.url,
        architecture=BACKBONE_ARCH,
        weights=weights,
        weights_digest=names["model.safetensors"].digest,
        config=config,
        config_digest=names["config.json"].digest,
        manifest=man,
    )


def _timm() -> Any:
    """timm, used only with `pretrained=False` (it then never contacts the hub; the environment is
    not changed)."""
    import timm

    return timm


def output_features(net: Any) -> int:
    """Width of the pooled output with `num_classes=0`: MobileNetV3's `conv_head` widens the
    576 block features to `head_hidden_size` (1024)."""
    width = getattr(net, "head_hidden_size", None) or net.num_features
    return int(width)


def build_backbone(weights_bytes: bytes, num_features: int | None = None) -> tuple[Any, dict[str, Any]]:
    """The frozen backbone from the bytes of a safetensors weights file (asset or bundle)."""
    tensors, _meta = read_safetensors(weights_bytes)
    with global_rng_kept():  # the random init is overwritten below; the global RNG is left as found
        net = _timm().create_model(BACKBONE_ARCH, pretrained=False, num_classes=0)
    body = {k: v for k, v in tensors.items() if not k.startswith(CLASSIFIER_PREFIX)}
    try:
        net.load_state_dict(body, strict=True)
    except RuntimeError as exc:
        raise ArtifactError(f"backbone weights do not fit {BACKBONE_ARCH}: {str(exc)[:300]}") from exc
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    features = output_features(net)
    if num_features is not None and features != int(num_features):
        raise ArtifactError(f"backbone gives {features} features, the head expects {num_features}")
    info = {
        "architecture": BACKBONE_ARCH,
        "num_features": features,
        "frozen_tensors": len(body),
        "dropped_tensors": sorted(k for k in tensors if k.startswith(CLASSIFIER_PREFIX)),
        "trainable_parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }
    return net, info


def extract_features(backbone: Any, images: np.ndarray, spec: Mapping[str, Any], threads: int) -> Any:
    """(n, num_features) float32 features through the same fixed-chunk path as inference."""
    import torch

    parts = []
    with torch_threads(threads), torch.inference_mode():
        for _start, k, part in padded_chunks(images):
            parts.append(backbone(mobilenet_tensor(part, spec))[:k].clone())
    return torch.cat(parts) if parts else torch.zeros((0, output_features(backbone)))


def fit_head(
    features: Any, labels: np.ndarray, *, seed: int, params: Mapping[str, Any]
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    p = {**DEFAULTS, **dict(params)}
    with global_rng_kept():
        head = nn.Linear(int(features.shape[1]), N_CLASSES)
    seeded_init(head, torch.Generator().manual_seed(int(seed)))
    opt = torch.optim.Adam(head.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    shuffle = torch.Generator().manual_seed(int(seed) + 1)
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    x = features.detach().clone()
    batch = int(p["batch_size"])
    steps, last = 0, float("nan")
    head.train()
    for _ in range(int(p["epochs"])):
        order = torch.randperm(x.shape[0], generator=shuffle)
        for start in range(0, x.shape[0], batch):
            idx = order[start : start + batch]
            loss = F.cross_entropy(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            steps += 1
            last = float(loss.detach())
    head.eval()
    for q in head.parameters():
        q.requires_grad_(False)
    return head, {"steps": steps, "last_batch_loss": round(last, 6), "augmentation": "none"}


def head_bytes(head: Any, meta: Mapping[str, Any]) -> bytes:
    return safetensors_bytes(dict(head.state_dict()), meta)


def load_head(data: bytes, num_features: int) -> tuple[Any, dict[str, Any]]:
    import torch.nn as nn

    tensors, meta = read_safetensors(data)
    if set(tensors) != {"weight", "bias"} or tuple(tensors["weight"].shape) != (N_CLASSES, int(num_features)):
        raise ArtifactError("head weights do not match the recorded architecture")
    with global_rng_kept():
        head = nn.Linear(int(num_features), N_CLASSES)
    head.load_state_dict(tensors, strict=True)
    head.eval()
    for q in head.parameters():
        q.requires_grad_(False)
    return head, meta


class TransferNet:
    """backbone -> head, as one callable for `runtime.chunked_logits`."""

    def __init__(self, backbone: Any, head: Any) -> None:
        self.backbone = backbone
        self.head = head

    def __call__(self, x: Any) -> Any:
        return self.head(self.backbone(x))


def weights_digest(path: Path) -> str:
    return digest_file(path)
