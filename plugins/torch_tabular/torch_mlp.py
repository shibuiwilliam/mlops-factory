"""A small PyTorch MLP for tabular data, run as a plugin of Quick modeling (task V06, design 19 §4).

The plugin host starts this file in a separate process (`python -I -S -B`, `environment = "project"`: the
host puts the site-packages directory of the factory's locked environment on the path, which provides numpy
and torch; the factory's own package is not on the path by default, and this file does not import it). It
exchanges files only, in its input and output directories:

- `config.json` (always): `{"op": "fit" | "predict", "task": "binary" | "multiclass" | "regression",
  "n_classes": int | null, "seed": int, "threads": int, "params": {...}}` (`params` for `fit` only:
  `hidden`, `layers`, `learning_rate`, `weight_decay`, `epochs`).
- `fit`: reads `train.npz` (`X` float (n, d), `y` labels 0..K-1 or float targets) and writes `model.npz`.
- `predict`: reads `model.npz` and `rows.npz` (`X`, float32) and writes `scores.npz` (`scores`: P(class 1)
  (n,) for binary, (n, K) probabilities for multiclass, values (n,) for regression; float64). `X` may also
  be a batch of matrices (b, n, d): then `scores` has one leading axis more, one entry per matrix (quick's
  permutation importance scores every permuted matrix in one process).

The model file is an `.npz` of plain arrays (no pickle: `torch.save` and `torch.load` are never used):
`arch` (int64: format version, inputs, outputs, width, hidden layers, task code, classes), `target`
(float64: the mean and scale of a regression target, else 0 and 1) and `w<i>` / `b<i>` (float32: the weight
and bias of each linear layer). Its bytes are deterministic (fixed time stamps in the archive), so the same
fit gives the same file and digest. Every array is read with `allow_pickle=False`.

Training is on the CPU only and deterministic for a given seed, data and thread count:
`torch.manual_seed`, a seeded generator for the mini-batch order, `torch.use_deterministic_algorithms(True)`
and `torch.set_num_threads(threads)` (quick passes the profile's thread limit). The inputs are quick's
standardised (`linear`) feature matrix. Nothing is printed: a failure exits with a nonzero code, and its text
stays in the run's working directory (no data value is written there).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

FORMAT_VERSION = 1
TASK_CODES = {"binary": 0, "multiclass": 1, "regression": 2}
BATCH_SIZE = 128
PREDICT_BATCH = 8192
MAX_BATCH = 100_000  # matrices in one batched prediction
MAX_CLASSES = 50
MAX_FEATURES = 100_000
MAX_THREADS = 64
# the bounds the plugin accepts (quick's search space lies inside them)
BOUNDS: dict[str, tuple[float, float]] = {
    "hidden": (2, 256),
    "layers": (1, 3),
    "learning_rate": (1e-5, 1.0),
    "weight_decay": (0.0, 1.0),
    "epochs": (1, 500),
}
INTEGER_PARAMS = frozenset({"hidden", "layers", "epochs"})
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


class Refused(Exception):
    """An input this plugin does not accept (the message names a field or rule, never a value)."""


# ------------------------------------------------------------------------------------------- files


def _read_config(in_dir: Path) -> dict[str, Any]:
    raw = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise Refused("config is not an object")
    op, task = raw.get("op"), raw.get("task")
    if op not in ("fit", "predict") or task not in TASK_CODES:
        raise Refused("config: op or task")
    seed, threads, k = raw.get("seed"), raw.get("threads"), raw.get("n_classes")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise Refused("config: seed")
    if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= MAX_THREADS:
        raise Refused("config: threads")
    if task == "regression":
        if k is not None:
            raise Refused("config: n_classes")
    elif (
        not isinstance(k, int)
        or isinstance(k, bool)
        or not 2 <= k <= MAX_CLASSES
        or (task == "binary" and k != 2)
    ):
        raise Refused("config: n_classes")
    return raw


def _params(raw: Any) -> dict[str, float | int]:
    if not isinstance(raw, dict) or set(raw) != set(BOUNDS):
        raise Refused("config: params")
    out: dict[str, float | int] = {}
    for name, (low, high) in BOUNDS.items():
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Refused(f"config: params.{name}")
        if name in INTEGER_PARAMS:
            if value != int(value):
                raise Refused(f"config: params.{name}")
            value = int(value)
        if not low <= value <= high:
            raise Refused(f"config: params.{name}")
        out[name] = value
    return out


def _read_npz(path: Path, names: set[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != names:
            raise Refused(f"{path.name}: members")
        arrays = {name: np.asarray(archive[name]) for name in names}
    for name, array in arrays.items():
        if array.dtype.kind not in "iuf" or array.dtype.hasobject:
            raise Refused(f"{path.name}: {name} is not numeric")
    return arrays


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """An `.npz` with fixed time stamps (the same arrays are the same bytes), arrays without pickle."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, member.getvalue())
    path.write_bytes(buffer.getvalue())


def _matrix(array: np.ndarray, what: str) -> np.ndarray:
    if array.ndim != 2 or array.shape[0] < 1 or not 1 <= array.shape[1] <= MAX_FEATURES:
        raise Refused(f"{what}: shape")
    x = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(x).all():
        raise Refused(f"{what}: not finite")
    return x


# ------------------------------------------------------------------------------------------- model


def _setup(threads: int, seed: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def _network(n_in: int, n_out: int, hidden: int, layers: int) -> torch.nn.Sequential:
    parts: list[torch.nn.Module] = [torch.nn.Linear(n_in, hidden), torch.nn.ReLU()]
    for _ in range(layers - 1):
        parts += [torch.nn.Linear(hidden, hidden), torch.nn.ReLU()]
    parts.append(torch.nn.Linear(hidden, n_out))
    return torch.nn.Sequential(*parts)


def _linear_layers(net: torch.nn.Sequential) -> list[torch.nn.Linear]:
    return [m for m in net if isinstance(m, torch.nn.Linear)]


def fit(config: dict[str, Any], in_dir: Path, out_dir: Path) -> None:
    params = _params(config.get("params"))
    task, seed = config["task"], int(config["seed"])
    data = _read_npz(in_dir / "train.npz", {"X", "y"})
    x = _matrix(data["X"], "train.X")
    y_raw = np.asarray(data["y"])
    if y_raw.ndim != 1 or len(y_raw) != len(x):
        raise Refused("train.y: shape")
    _setup(int(config["threads"]), seed)
    k = config["n_classes"]
    mean, scale = 0.0, 1.0
    if task == "regression":
        y64 = y_raw.astype(np.float64)
        if not np.isfinite(y64).all():
            raise Refused("train.y: not finite")
        mean = float(y64.mean())
        scale = float(y64.std()) or 1.0
        target = torch.from_numpy(((y64 - mean) / scale).astype(np.float32)).unsqueeze(1)
        n_out, loss_fn = 1, torch.nn.MSELoss()
    else:
        labels = y_raw.astype(np.int64)
        if not np.array_equal(labels, y_raw) or labels.min() < 0 or labels.max() >= k:
            raise Refused("train.y: labels")
        if task == "binary":
            target = torch.from_numpy(labels.astype(np.float32)).unsqueeze(1)
            n_out, loss_fn = 1, torch.nn.BCEWithLogitsLoss()
        else:
            target = torch.from_numpy(labels)
            n_out, loss_fn = int(k), torch.nn.CrossEntropyLoss()
    hidden, layers, epochs = int(params["hidden"]), int(params["layers"]), int(params["epochs"])
    net = _network(x.shape[1], n_out, hidden, layers)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"])
    )
    inputs = torch.from_numpy(x)
    order = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(inputs), generator=order)
        for start in range(0, len(inputs), BATCH_SIZE):
            batch = permutation[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(net(inputs[batch]), target[batch])
            if not torch.isfinite(loss):
                raise Refused("the training loss is not finite")
            loss.backward()
            optimizer.step()
    arrays: dict[str, np.ndarray] = {
        "arch": np.asarray(
            [FORMAT_VERSION, x.shape[1], n_out, hidden, layers, TASK_CODES[task], int(k or 0)], dtype=np.int64
        ),
        "target": np.asarray([mean, scale], dtype=np.float64),
    }
    for i, layer in enumerate(_linear_layers(net)):
        arrays[f"w{i}"] = layer.weight.detach().numpy().astype(np.float32)
        arrays[f"b{i}"] = layer.bias.detach().numpy().astype(np.float32)
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise Refused(f"model.{name}: not finite")
    _write_npz(out_dir / "model.npz", arrays)


def _load_network(in_dir: Path, task: str, k: int | None) -> tuple[torch.nn.Sequential, float, float, int]:
    with np.load(in_dir / "model.npz", allow_pickle=False) as archive:
        names = set(archive.files)
        if not {"arch", "target"} <= names:
            raise Refused("model: members")
        arch = np.asarray(archive["arch"])
        if arch.dtype != np.int64 or arch.shape != (7,) or int(arch[0]) != FORMAT_VERSION:
            raise Refused("model: arch")
        _, n_in, n_out, hidden, layers, task_code, classes = (int(v) for v in arch)
        if task_code != TASK_CODES[task] or classes != int(k or 0):
            raise Refused("model: task or classes")
        if not (1 <= n_in <= MAX_FEATURES and 2 <= hidden <= 256 and 1 <= layers <= 3):
            raise Refused("model: arch")
        net = _network(n_in, n_out, hidden, layers)
        linear = _linear_layers(net)
        if names != {"arch", "target"} | {f"{p}{i}" for i in range(len(linear)) for p in ("w", "b")}:
            raise Refused("model: members")
        target = np.asarray(archive["target"])
        if target.dtype != np.float64 or target.shape != (2,) or not np.isfinite(target).all():
            raise Refused("model: target")
        for i, layer in enumerate(linear):
            weight, bias = np.asarray(archive[f"w{i}"]), np.asarray(archive[f"b{i}"])
            if weight.dtype != np.float32 or tuple(weight.shape) != tuple(layer.weight.shape):
                raise Refused("model: weight")
            if bias.dtype != np.float32 or tuple(bias.shape) != tuple(layer.bias.shape):
                raise Refused("model: bias")
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(weight))
                layer.bias.copy_(torch.from_numpy(bias))
    return net, float(target[0]), float(target[1]), n_in


def _scores(net: torch.nn.Sequential, x: np.ndarray, task: str, mean: float, scale: float) -> np.ndarray:
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), PREDICT_BATCH):
            out = net(torch.from_numpy(x[start : start + PREDICT_BATCH]))
            if task == "binary":
                out = torch.sigmoid(out[:, 0])
            elif task == "multiclass":
                out = torch.softmax(out, dim=1)
            else:
                out = out[:, 0]
            parts.append(out.numpy().astype(np.float64))
    scores = np.concatenate(parts)
    if task == "regression":
        scores = scores * scale + mean
    if not np.isfinite(scores).all():
        raise Refused("scores: not finite")
    return scores


def predict(config: dict[str, Any], in_dir: Path, out_dir: Path) -> None:
    """`rows.X` is one matrix (n, d) -> `scores` (n,) or (n, K); or a batch of matrices (b, n, d) -> one
    score array per matrix (b, n) or (b, n, K), in the same order (quick's permutation importance)."""
    task, k = config["task"], config["n_classes"]
    _setup(int(config["threads"]), int(config["seed"]))
    net, mean, scale, n_in = _load_network(in_dir, task, k)
    rows = _read_npz(in_dir / "rows.npz", {"X"})["X"]
    batch = rows.ndim == 3
    if batch and not 1 <= rows.shape[0] <= MAX_BATCH:
        raise Refused("rows.X: batch")
    matrices = [_matrix(m, "rows.X") for m in rows] if batch else [_matrix(rows, "rows.X")]
    if any(m.shape[1] != n_in for m in matrices):
        raise Refused("rows.X: columns")
    net.eval()
    scores = [_scores(net, m, task, mean, scale) for m in matrices]
    _write_npz(out_dir / "scores.npz", {"scores": np.stack(scores) if batch else scores[0]})


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="torch-mlp")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    try:
        config = _read_config(in_dir)
        (fit if config["op"] == "fit" else predict)(config, in_dir, out_dir)
    except Refused as exc:
        sys.stderr.write(f"refused: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
