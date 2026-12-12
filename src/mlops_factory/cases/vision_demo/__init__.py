"""Vision case adapter (U05): Fashion-MNIST 28x28 grayscale images, ten classes.

Modules
- `png`: the strict PNG reader of rule V1 (signature, IHDR, chunk CRCs, an IHDR/IDAT/IEND-only
  chunk whitelist and the byte limit are checked before any pixel data is inflated; inflation is
  bounded; the pixels are reconstructed from the checked stream, no general decoder runs) and a
  deterministic encoder;
- `builder`: the agent-side request builder (images -> `{"image_png": <base64 PNG>}`) used for the
  dev parity check, batch inputs and tests (the trusted builder of G04 is separate, ADR-0034);
- `data`: the image arrays of the split, the class-stratified lite train subset and the class
  balance report;
- `preprocess`: the bundled preprocessing (V2): `vision-pixels/1` (scale, train-subset mean/std)
  and `vision-mobilenet/2` (the model card's transform: resize 256, center crop 224, bicubic,
  gray -> 3 channels, the card's mean/std);
- `linear` (`linear-pixels`, skops), `cnn` (`small-cnn`, safetensors), `transfer`
  (`mobilenetv3-transfer`: frozen timm backbone from the fetched asset + trained head, safetensors);
- `runtime`: fixed CPU threads, fixed-size inference chunks and per-row softmax, so that a
  prediction does not depend on the other images of a request;
- `models`: one scoring interface (used by `predict_dev`, the dev metrics and the Predictor);
- `devmetrics`: macro-F1, accuracy, per-class recall and the confusion matrix on dev;
- `pipeline`: the DVC `train` / `predict_dev` stages and their MLflow runs;
- `candidate`: freezing one trained model (R02); `predictor`: the `Predictor` of a frozen bundle;
- `evaldata`: dev labels joined to the saved dev predictions on the trusted side (G01 drafts).

CPU only (MPS is a separate experiment). Pixels and labels are never printed or logged; only
aggregates (counts, metrics, digests) leave these modules. See docs/dev/adr/0039-vision-adapter.md.
"""

from __future__ import annotations

from typing import Any

from mlops_factory.interfaces.cases import VISION_CLASSES, VISION_SIZE

CASE = "vision_demo"
EXPERIMENT = "vision_demo"
N_CLASSES = VISION_CLASSES
SIZE = VISION_SIZE
# directory name under .factory/work/vision_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {
    "baseline": "linear-pixels",
    "cnn": "small-cnn",
    "mobilenet": "mobilenetv3-transfer",
}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
DEFAULT_MODEL = "cnn"
LABEL_RULE = "argmax_of_class_probabilities"

# the pretrained backbone: fetched by `factory fetch --case vision` (B02) into .factory/models
BACKBONE_ASSET = "model-mobilenetv3_small_100"
BACKBONE_ARCH = "mobilenetv3_small_100"
BACKBONE_FILES = ("model.safetensors", "config.json")
_BACKBONE_DIR = f".factory/models/{BACKBONE_ARCH}"

_PKG = "src/mlops_factory/cases/vision_demo"
# Project files each DVC stage of this case imports or reads, beyond the generic stage code
# (pipelines/runner.py adds them to the rendered dvc.yaml; a change re-runs that stage).
_SCORING = (
    "__init__",
    "artifacts",
    "cnn",
    "data",
    "linear",
    "models",
    "preprocess",
    "runtime",
    "transfer",
)
# shared modules the stages import that shape what they write or log: digests and canonical JSON,
# the skops import, paths, the V1 constants, the metric library (macro-F1/accuracy), the manifest
# check and digest of the backbone asset
_SHARED_SCORING = (
    "src/mlops_factory/canonical.py",
    "src/mlops_factory/interfaces/cases.py",
    "src/mlops_factory/paths.py",
    "src/mlops_factory/skops_io.py",
)
_SHARED_TRAIN = (
    *_SHARED_SCORING,
    "src/mlops_factory/contracts/base.py",
    "src/mlops_factory/contracts/manifests.py",
    "src/mlops_factory/evaluation/metrics.py",
    "src/mlops_factory/lineage/docs.py",
)
CODE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "builder", "devmetrics", "pipeline", "png"})),
        *sorted(_SHARED_TRAIN),
        "contracts/cases/vision_demo/data.yaml",
        "contracts/cases/vision_demo/experiment.yaml",
    ),
    "predict_dev": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "pipeline"})),
        *sorted(_SHARED_SCORING),
    ),
}
# the backbone's manifest and files: a different fetched revision re-runs `train`
BACKBONE_DEPS: tuple[str, ...] = (
    f".factory/data/manifests/{BACKBONE_ASSET}.manifest.json",
    *(f"{_BACKBONE_DIR}/{name}" for name in BACKBONE_FILES),
)
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (*CODE_DEPS["train"], *BACKBONE_DEPS),
    "predict_dev": CODE_DEPS["predict_dev"],
}

# pipelines/vision_demo/params.yaml (design-decisions §2.4, lite: a class-preserving 2,000-image
# subset, the CNN for one epoch; the same subset for all three models)
PARAMS: dict[str, Any] = {
    "assets": ["fashion-mnist", "vision_demo-split"],
    "features": [],
    "train": {
        "seed": 0,  # experiment contract seeds[0]
        "torch_threads": 2,  # lite: 2 CPU threads (docs/design/02-mac-runtime.md)
        "subset": {"size": 2000, "seed": 20261114, "imbalance_ratio_limit": 1.5},
        "linear": {"c": 1.0, "max_iter": 200, "tol": 0.0001},
        "cnn": {"epochs": 1, "batch_size": 64, "lr": 0.001, "channels": [16, 32], "hflip_p": 0.5},
        "mobilenet": {
            "backbone_asset": BACKBONE_ASSET,
            "epochs": 30,
            "batch_size": 64,
            "lr": 0.001,
            "weight_decay": 0.0001,
        },
    },
}
PARAM_NOTES: tuple[str, ...] = (
    "lite: the three models train on the same class-stratified subset of train (subset.size, its own",
    "seed, so a change of the model seed does not change the subset). The backbone is read from the",
    f"fetched asset {BACKBONE_ASSET} after its manifest digests are checked (no network, no hub).",
)
