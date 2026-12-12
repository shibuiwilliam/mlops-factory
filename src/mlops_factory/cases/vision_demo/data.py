"""Image arrays of the vision split, the lite train subset and the class balance report (U05).

- `load_split`: `{train,dev}.npz` (written by D02, copied through by the generic features stage):
  `images` uint8 (n, 28, 28), `labels` integers 0..9, `row_ids` unique strings. Read without pickle.
- `stratified_subset`: the fixed lite train sample. Each class gets its share of `size` by the
  largest-remainder rule (at least one image for every class present); inside a class, images are
  ordered by `sha256("<seed>:<row id>")`, so the subset depends only on the row ids, labels, size
  and seed — not on the file order or on a model's seed. The same subset feeds all three models.
- `balance`: per-class counts, the max/min ratio and the missing classes. A ratio above the limit
  or a missing class is reported as `imbalanced` (recorded, never silently corrected).

Only aggregates leave this module (counts, digests); pixels and row-level labels are never printed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_json
from mlops_factory.cases.vision_demo import N_CLASSES, SIZE
from mlops_factory.cases.vision_demo.artifacts import ArtifactError, read_npz

OFFICIAL_TEST_PREFIX = "test-"  # row ids of the official test set (acceptance), data/cases.py


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class ImageSplit:
    images: np.ndarray  # (n, 28, 28) uint8
    labels: np.ndarray  # (n,) int64
    row_ids: np.ndarray  # (n,) str

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def take(self, idx: np.ndarray) -> ImageSplit:
        return ImageSplit(self.images[idx], self.labels[idx], self.row_ids[idx])


def load_split(path: Path) -> ImageSplit:
    try:
        arrays = read_npz(path)
    except ArtifactError as exc:
        raise DataError(str(exc)) from exc
    missing = sorted({"images", "labels", "row_ids"} - set(arrays))
    if missing:
        raise DataError(f"{path.name}: missing arrays {missing}")
    images, labels, row_ids = arrays["images"], arrays["labels"], arrays["row_ids"]
    if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != (SIZE, SIZE):
        raise DataError(f"{path.name}: images must be (n, {SIZE}, {SIZE}) uint8")
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise DataError(f"{path.name}: labels must be a 1-d integer array")
    if row_ids.ndim != 1 or row_ids.dtype.kind != "U":
        raise DataError(f"{path.name}: row_ids must be a 1-d string array")
    n = images.shape[0]
    if labels.shape[0] != n or row_ids.shape[0] != n:
        raise DataError(f"{path.name}: images, labels and row ids are not aligned")
    if n and (int(labels.min()) < 0 or int(labels.max()) >= N_CLASSES):
        raise DataError(f"{path.name}: labels outside 0..{N_CLASSES - 1}")
    if len(set(row_ids.tolist())) != n:
        raise DataError(f"{path.name}: row ids are not unique")
    return ImageSplit(images, labels.astype(np.int64), row_ids.astype(str))


def rows_digest(row_ids: np.ndarray) -> str:
    return digest_json(sorted(str(r) for r in row_ids))


def class_counts(labels: np.ndarray) -> list[int]:
    return [int(c) for c in np.bincount(np.asarray(labels, dtype=np.int64), minlength=N_CLASSES)]


def balance(labels: np.ndarray, ratio_limit: float) -> dict[str, Any]:
    counts = class_counts(labels)
    present = [c for c in counts if c > 0]
    missing = [k for k, c in enumerate(counts) if c == 0]
    ratio = (max(present) / min(present)) if present else None
    return {
        "per_class": counts,
        "rows": int(sum(counts)),
        "min_class": min(counts),
        "max_class": max(counts),
        "max_min_ratio": round(ratio, 6) if ratio is not None else None,
        "missing_classes": missing,
        "ratio_limit": float(ratio_limit),
        "imbalanced": bool(missing) or ratio is None or ratio > ratio_limit,
    }


def _quotas(counts: list[int], size: int) -> list[int]:
    n = sum(counts)
    if size >= n:
        return list(counts)
    exact = [size * c / n for c in counts]
    quota = [int(np.floor(e)) for e in exact]
    order = sorted(range(len(counts)), key=lambda k: (-(exact[k] - quota[k]), k))
    for k in order[: size - sum(quota)]:
        quota[k] += 1
    # every present class keeps at least one image (taken from the largest quota)
    for k, c in enumerate(counts):
        if c > 0 and quota[k] == 0:
            donor = max(range(len(quota)), key=lambda j: (quota[j], -j))
            if quota[donor] > 1:
                quota[donor] -= 1
                quota[k] = 1
    return quota


def _rank(seed: int, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()


def stratified_subset(row_ids: np.ndarray, labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Indices (ascending) of the class-stratified subset of at most `size` rows."""
    if size < 1:
        raise DataError("subset size must be positive")
    labels = np.asarray(labels, dtype=np.int64)
    quota = _quotas(class_counts(labels), int(size))
    chosen: list[int] = []
    for k in range(N_CLASSES):
        idx = np.flatnonzero(labels == k)
        ranked = sorted(idx.tolist(), key=lambda i: _rank(seed, str(row_ids[i])))
        chosen.extend(ranked[: quota[k]])
    return np.array(sorted(chosen), dtype=np.int64)


def subset_record(
    train: ImageSplit, idx: np.ndarray, size: int, seed: int, ratio_limit: float
) -> dict[str, Any]:
    sub = train.take(idx)
    return {
        "size": int(size),
        "seed": int(seed),
        "rows": len(sub),
        "rows_digest": rows_digest(sub.row_ids),
        "complete": len(sub) == len(train),
        "train_rows": len(train),
        "train_balance": balance(train.labels, ratio_limit),
        "subset_balance": balance(sub.labels, ratio_limit),
        "row_ids": sorted(str(r) for r in sub.row_ids),  # identifiers only (no pixels, no labels)
    }
