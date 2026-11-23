"""Injected synthetic transforms of the O03 scenarios. Every result is `simulated`: a replay device,
not a statement about how often or how strongly such a change happens in operation.

Images (uint8, N x 28 x 28): brightness offset, contrast scaling around the mean, quarter-turn rotation.
Texts: new-scam vocabulary of the same token lengths (only the words change), longer messages (the
text repeated, all tokens known), out-of-scope language (made-up Japanese notices). The generated
texts are synthetic and are never printed or stored: only their summaries enter a window.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

# ----------------------------------------------------------------------------- images


def brightness(images: np.ndarray, offset: float) -> np.ndarray:
    return np.clip(np.asarray(images, dtype=np.float64) + offset, 0, 255).astype(np.uint8)


def contrast(images: np.ndarray, factor: float) -> np.ndarray:
    x = np.asarray(images, dtype=np.float64)
    mean = x.mean(axis=(1, 2), keepdims=True)
    out: np.ndarray = np.clip(mean + factor * (x - mean), 0, 255).round().astype(np.uint8)
    return out


def rotate(images: np.ndarray, quarter_turns: int = 1) -> np.ndarray:
    out: np.ndarray = np.ascontiguousarray(np.rot90(np.asarray(images), k=quarter_turns, axes=(1, 2)))
    return out


# ----------------------------------------------------------------------------- texts

NEW_SCAM_WORDS: tuple[str, ...] = (
    "qx",
    "zor",
    "vexo",
    "zelta",
    "parcel",
    "wallet",
    "cryptox",
    "customsq",
    "verifyzxq",
    "trackingzq",
    "unlockvaultx",
)
"""Made-up words (none occurs in the fixture vocabulary): stand-ins for a new scam's vocabulary."""
_WORD = re.compile(r"[A-Za-z]+")


def _new_word(length: int, k: int) -> str:
    candidates = [w for w in NEW_SCAM_WORDS if len(w) == length]
    if candidates:
        return candidates[k % len(candidates)]
    base = NEW_SCAM_WORDS[-1]
    return (base * (length // len(base) + 1))[:length]


def new_vocabulary(texts: Sequence[str], share: float, seed: int) -> list[str]:
    """Each Latin word is replaced, with probability `share`, by a made-up word of the same length:
    the character and token counts stay those of the source text, only the vocabulary changes."""
    rng = np.random.default_rng(seed)
    out = []
    for text in texts:
        k = int(rng.integers(0, 1 << 16))

        def swap(m: re.Match[str], k: int = k) -> str:
            return _new_word(len(m.group(0)), k + m.start()) if rng.random() < share else m.group(0)

        out.append(_WORD.sub(swap, text))
    return out


def longer(texts: Sequence[str], repeats: int = 3) -> list[str]:
    """The message repeated (`repeats` times, one space apart): longer, with the same vocabulary."""
    return [" ".join([t] * repeats) for t in texts]


OUT_OF_SCOPE_TEXTS: tuple[str, ...] = (
    "お荷物のお届けについて確認が必要です",
    "本日のご利用ありがとうございました",
    "会議は午後三時からに変更になりました",
    "明日の予定を確認してください",
    "アカウント情報の更新をお願いします",
)
"""Made-up Japanese notices (the case's model is for English SMS: an out-of-scope input)."""


def out_of_scope(texts: Sequence[str], share: float, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return [
        OUT_OF_SCOPE_TEXTS[int(rng.integers(0, len(OUT_OF_SCOPE_TEXTS)))] if rng.random() < share else t
        for t in texts
    ]
