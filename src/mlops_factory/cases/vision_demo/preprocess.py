"""The bundled preprocessing of the vision case (rule V2): raw uint8 pixels in, model input out.

Two specs, each saved as `preprocess.json` next to the model and bundled as
`transform/preprocess.json`. The Predictor applies the bundle's spec; a model records the digest of
the spec it was trained with (`config/model.json`, safetensors metadata), and a bundle whose spec
differs is refused at load (a normalisation mismatch is detected, not served).

- `vision-pixels/1` (linear-pixels, small-cnn): `x = (pixel / 255 - mean) / std`, one channel,
  28x28. `mean` and `std` are fitted on the lite train subset only (never dev or acceptance).
- `vision-mobilenet/2` (mobilenetv3-transfer): the model card's evaluation transform, from the
  backbone's `config.json` (`pretrained_cfg`, as timm's `resolve_data_config` +
  `create_transform` build it): `pixel / 255` -> resize to `floor(input_size / crop_pct)` (256)
  with the card's interpolation (bicubic; torch `interpolate`, `align_corners=False`, clamped to
  [0, 1]) -> center crop to `input_size` (224) -> the gray channel repeated to 3 channels ->
  `(x - mean_c) / std_c` with the card's per-channel mean/std. Implemented in torch so that it is
  deterministic on CPU; it differs from timm's PIL path only in the bicubic kernel (torch a=-0.75,
  Pillow a=-0.5) and in not rounding the resized image to uint8.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_json
from mlops_factory.cases.vision_demo import SIZE

PIXELS_VERSION = "vision-pixels/1"
MOBILENET_VERSION = "vision-mobilenet/2"
VERSIONS = (PIXELS_VERSION, MOBILENET_VERSION)
SCALE = 255.0
_INPUT = {"height": SIZE, "width": SIZE, "channels": 1, "dtype": "uint8"}


class PreprocessError(ValueError):
    pass


def pixel_stats(images: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of `pixel / 255` over the given (train subset) images."""
    x = np.asarray(images, dtype=np.float64) / SCALE
    if x.size == 0:
        raise PreprocessError("no images to fit the normalisation on")
    mean, std = float(x.mean()), float(x.std())
    return mean, (std if std > 0 else 1.0)


def pixels_spec(mean: float, std: float, fitted_on: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "version": PIXELS_VERSION,
        "input": dict(_INPUT),
        "scale": SCALE,
        "mean": [float(mean)],
        "std": [float(std)],
        "fitted_on": dict(fitted_on),
    }


def mobilenet_spec(config: Mapping[str, Any], architecture: str) -> dict[str, Any]:
    """The model card's evaluation transform from the backbone's `config.json` (`pretrained_cfg`)."""
    cfg = config.get("pretrained_cfg")
    if not isinstance(cfg, Mapping):
        raise PreprocessError("backbone config.json has no pretrained_cfg")
    size = cfg.get("input_size")
    if not isinstance(size, list) or len(size) != 3 or size[0] != 3 or size[1] != size[2]:
        raise PreprocessError("backbone input_size must be [3, n, n]")
    if cfg.get("interpolation") != "bicubic":
        raise PreprocessError("only the bicubic interpolation of the model card is implemented")
    if cfg.get("crop_mode", "center") != "center":
        raise PreprocessError("only the center crop of the model card is implemented")
    crop_pct = cfg.get("crop_pct", 0.875)
    if isinstance(crop_pct, bool) or not isinstance(crop_pct, int | float) or not 0 < crop_pct <= 1:
        raise PreprocessError("backbone crop_pct must be in (0, 1]")
    image_size = int(size[1])
    return {
        "version": MOBILENET_VERSION,
        "input": dict(_INPUT),
        "scale": SCALE,
        "resize": math.floor(image_size / float(crop_pct)),
        "crop_pct": float(crop_pct),
        "crop": "center",
        "image_size": image_size,
        "interpolation": "bicubic",
        "align_corners": False,
        "channels": 3,
        "channel_rule": "repeat_gray",
        "mean": [float(v) for v in cfg.get("mean", [])],
        "std": [float(v) for v in cfg.get("std", [])],
        "source": f"{architecture} config.json pretrained_cfg",
    }


def check_spec(spec: object) -> dict[str, Any]:
    """A spec read from a bundle or model directory, checked before it is applied."""
    if not isinstance(spec, dict) or spec.get("version") not in VERSIONS:
        raise PreprocessError("preprocessing spec has an unknown version")
    if spec.get("input") != _INPUT or spec.get("scale") != SCALE:
        raise PreprocessError("preprocessing spec does not take raw 28x28 uint8 pixels")
    channels = 1 if spec["version"] == PIXELS_VERSION else 3
    for key in ("mean", "std"):
        values = spec.get(key)
        if (
            not isinstance(values, list)
            or len(values) != channels
            or not all(isinstance(v, float) and math.isfinite(v) for v in values)
        ):
            raise PreprocessError(f"preprocessing {key} must be {channels} finite numbers")
    if any(v <= 0 for v in spec["std"]):
        raise PreprocessError("preprocessing std must be positive")
    if spec["version"] == MOBILENET_VERSION:
        size, resize = spec.get("image_size"), spec.get("resize")
        if not isinstance(size, int) or not 32 <= size <= 512:
            raise PreprocessError("image_size must be an integer in 32..512")
        if not isinstance(resize, int) or not size <= resize <= 1024:
            raise PreprocessError("resize must be an integer between image_size and 1024")
        rule = (spec.get("interpolation"), spec.get("channels"), spec.get("crop"), spec.get("align_corners"))
        if rule != ("bicubic", 3, "center", False):
            raise PreprocessError("unsupported resize/crop/channel rule")
    return spec


def spec_digest(spec: Mapping[str, Any]) -> str:
    return digest_json(dict(spec))


def pixels_matrix(images: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """(n, 784) float64 inputs of the linear model."""
    x = np.asarray(images, dtype=np.float64).reshape(len(images), -1) / SCALE
    return (x - float(spec["mean"][0])) / float(spec["std"][0])


def pixels_tensor(images: np.ndarray, spec: Mapping[str, Any]) -> Any:
    """(n, 1, 28, 28) float32 tensor of the small CNN."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.uint8)).to(torch.float32) / SCALE
    x = (x - float(spec["mean"][0])) / float(spec["std"][0])
    return x.unsqueeze(1)


def mobilenet_tensor(images: np.ndarray, spec: Mapping[str, Any]) -> Any:
    """(n, 3, s, s) float32 tensor of the MobileNet backbone (resize, center crop, 3 channels, normalise)."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.uint8)).to(torch.float32) / SCALE
    resize, size = int(spec["resize"]), int(spec["image_size"])
    x = F.interpolate(x.unsqueeze(1), size=(resize, resize), mode="bicubic", align_corners=False)
    top = round((resize - size) / 2.0)  # torchvision's center_crop offset
    x = x[:, :, top : top + size, top : top + size].clamp(0.0, 1.0).repeat(1, 3, 1, 1)
    mean = torch.tensor(spec["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(spec["std"], dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std
