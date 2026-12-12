"""Comparison `small-cnn`: a two-block CNN trained on CPU (U05).

Architecture: conv3x3(1->c1)+ReLU+maxpool2 -> conv3x3(c1->c2)+ReLU+maxpool2 -> linear(c2*7*7 -> 10),
FP32. Training: Adam, cross-entropy, `epochs` passes (lite: 1) over the lite train subset in
mini-batches. Parameter init, shuffling and augmentation each draw from their own local
`torch.Generator` seeded from the experiment seed (no global seed is set), with deterministic
algorithms and the trained thread count, so the same trial gives the same weights.
Augmentation is applied by `augment` inside `fit` only (train images): a random horizontal flip
with probability `hflip_p`. Dev scoring and the Predictor never augment. Saved as safetensors
(weights only; the architecture is rebuilt from `config/model.json`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mlops_factory.cases.vision_demo import N_CLASSES, SIZE
from mlops_factory.cases.vision_demo.artifacts import ArtifactError, read_safetensors, safetensors_bytes
from mlops_factory.cases.vision_demo.preprocess import pixels_tensor
from mlops_factory.cases.vision_demo.runtime import global_rng_kept, seeded_init

FAMILY = "small_cnn"
DEFAULTS: dict[str, Any] = {"epochs": 1, "batch_size": 64, "lr": 0.001, "channels": [16, 32], "hflip_p": 0.5}


def build(channels: Sequence[int]) -> Any:
    """The network with PyTorch's default (global-RNG) init; the global RNG state is restored."""
    with global_rng_kept():
        return _build(channels)


def _build(channels: Sequence[int]) -> Any:
    import torch.nn as nn

    c1, c2 = (int(c) for c in channels)
    if not (1 <= c1 <= 256 and 1 <= c2 <= 256):
        raise ValueError("channels must be two integers in 1..256")
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(c2 * (SIZE // 4) * (SIZE // 4), N_CLASSES),
    )


def augment(x: Any, generator: Any, hflip_p: float) -> Any:
    """Train-only augmentation: flip each image horizontally with probability `hflip_p`."""
    import torch

    if hflip_p <= 0:
        return x
    flip = torch.rand(x.shape[0], generator=generator) < float(hflip_p)
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)


def fit(
    images: np.ndarray,
    labels: np.ndarray,
    spec: Mapping[str, Any],
    *,
    seed: int,
    params: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    p = {**DEFAULTS, **dict(params)}
    net = build(p["channels"])
    seeded_init(net, torch.Generator().manual_seed(int(seed)))
    shuffle = torch.Generator().manual_seed(int(seed) + 1)
    aug = torch.Generator().manual_seed(int(seed) + 2)
    opt = torch.optim.Adam(net.parameters(), lr=float(p["lr"]))
    x_all = pixels_tensor(images, spec)
    y_all = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    batch = int(p["batch_size"])
    steps, last = 0, float("nan")
    net.train()
    for _ in range(int(p["epochs"])):
        order = torch.randperm(x_all.shape[0], generator=shuffle)
        for start in range(0, x_all.shape[0], batch):
            idx = order[start : start + batch]
            xb = augment(x_all[idx], aug, float(p["hflip_p"]))
            loss = F.cross_entropy(net(xb), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            steps += 1
            last = float(loss.detach())
    net.eval()
    return net, {"steps": steps, "last_batch_loss": round(last, 6), "augmentation": "train_only_hflip"}


def to_bytes(net: Any, meta: Mapping[str, Any]) -> bytes:
    return safetensors_bytes(dict(net.state_dict()), meta)


def load(data: bytes, channels: Sequence[int]) -> tuple[Any, dict[str, Any]]:
    tensors, meta = read_safetensors(data)
    net = build(channels)
    want = net.state_dict()
    if set(tensors) != set(want) or any(tuple(tensors[k].shape) != tuple(want[k].shape) for k in want):
        raise ArtifactError("small-cnn weights do not match the recorded architecture")
    net.load_state_dict(tensors, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, meta
