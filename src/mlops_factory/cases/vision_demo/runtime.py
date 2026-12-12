"""Deterministic CPU inference and training helpers of the vision models (U05-S5).

A prediction must not depend on the other images of a request: the dev prediction file, an online
request of one image and a batch chunk of 256 must give the same bytes for the same image. On CPU,
PyTorch picks kernels by input shape, and a batch of one or three images can take another path than
a batch of eight (measured: the logits of one image differed in the last bits). So:
- torch models always run on chunks of exactly `CHUNK` images, the last chunk padded with black
  images (measured: with a fixed chunk size the result of an image does not depend on its position
  or its neighbours);
- every torch call runs inside `torch_threads(n)`: the intra-op thread count is set to the trained
  value and restored afterwards. A process-wide lock serialises these sections, so two inference
  threads of one worker cannot change the count under each other;
- the linear model's logits are computed one row at a time, and the softmax runs per row in float64.

Process state is left as found: the thread count is restored, module construction runs under
`torch.random.fork_rng` (the global RNG state is restored), and the trained weights are initialised
from a local `torch.Generator` (`seeded_init`) instead of `torch.manual_seed`. The test suite
checks the properties on the trained models (`test_cpu_save_load_is_deterministic`,
`test_scoring_leaves_process_state_unchanged`).
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from mlops_factory.cases.vision_demo import N_CLASSES, SIZE

CHUNK = 8
_TORCH_LOCK = threading.RLock()


@contextlib.contextmanager
def torch_threads(threads: int) -> Iterator[None]:
    """Run the block with `threads` intra-op threads; the previous count is restored."""
    import torch

    n = int(threads)
    if n < 1:
        raise ValueError("torch_threads must be >= 1")
    with _TORCH_LOCK:
        before = torch.get_num_threads()
        if before != n:
            torch.set_num_threads(n)
        try:
            yield
        finally:
            if torch.get_num_threads() != before:
                torch.set_num_threads(before)


@contextlib.contextmanager
def global_rng_kept() -> Iterator[None]:
    """Module construction draws from torch's global RNG; this restores its state afterwards."""
    import torch

    with torch.random.fork_rng(devices=[]):
        yield


def seeded_init(module: Any, generator: Any) -> None:
    """PyTorch's default init of every Conv2d/Linear in `module`, drawn from `generator` (in module
    order: weight, then bias), so that no global seed is set."""
    import torch.nn as nn

    for m in module.modules():
        if isinstance(m, nn.Conv2d | nn.Linear):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), generator=generator)
            if m.bias is not None:
                fan_in = m.weight[0].numel()
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(m.bias, -bound, bound, generator=generator)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float64, one row at a time (independent of the number of rows)."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(z)
    for i in range(z.shape[0]):
        row = np.array(z[i], dtype=np.float64)
        e = np.exp(row - row.max())
        out[i] = e / e.sum()
    return out


def padded_chunks(images: np.ndarray) -> Iterator[tuple[int, int, np.ndarray]]:
    """(start, real images, chunk of exactly CHUNK images) over `images`, padded with black images."""
    n = int(images.shape[0])
    for start in range(0, n, CHUNK):
        part = images[start : start + CHUNK]
        k = int(part.shape[0])
        if k < CHUNK:
            part = np.concatenate([part, np.zeros((CHUNK - k, SIZE, SIZE), dtype=np.uint8)])
        yield start, k, part


def chunked_logits(
    forward: Callable[[Any], Any],
    to_tensor: Callable[[np.ndarray], Any],
    images: np.ndarray,
    threads: int,
) -> np.ndarray:
    """(n, 10) float64 logits of `forward(to_tensor(chunk))` over fixed-size padded chunks."""
    import torch

    out = np.empty((int(images.shape[0]), N_CLASSES), dtype=np.float64)
    with torch_threads(threads), torch.inference_mode():
        for start, k, part in padded_chunks(images):
            logits = forward(to_tensor(part))
            out[start : start + k] = logits[:k].to(torch.float64).numpy()
    return out
