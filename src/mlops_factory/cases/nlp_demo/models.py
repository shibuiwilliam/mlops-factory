"""One scoring interface over the two NLP models (used by train, `predict_dev` and the Predictor).

A model directory holds `model.skops` (the TF-IDF pipeline or the MiniLM head) and, for the
comparison model, `encoder.json` plus the verified encoder files under `encoder/`. The same loader
reads the work directory (`.factory/work/nlp_demo/model/<dir>/`) and a candidate bundle (whose layout
puts the files under `model/`, `transform/`), so dev predictions and served predictions come from
one code path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mlops_factory.cases.nlp_demo import minilm, tfidf
from mlops_factory.cases.nlp_demo.encoder import Encoder

# both models are one skops file (loader `skops` in contracts/cases/nlp_demo/experiment.yaml)
MODEL_FILE = "model.skops"
FAMILIES: dict[str, str] = {"tfidf-logreg": tfidf.FAMILY, "minilm-logreg": minilm.FAMILY}
TRUSTED: dict[str, tuple[str, ...]] = {
    "tfidf-logreg": tfidf.TRUSTED_TYPES,
    "minilm-logreg": minilm.TRUSTED_TYPES,
}


class Scorer(Protocol):
    def score(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class TfidfScorer:
    pipe: Pipeline

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return tfidf.score(self.pipe, texts)


@dataclass(frozen=True)
class MinilmScorer:
    head: LogisticRegression
    encoder: Encoder

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return minilm.score(self.head, self.encoder.encode(texts))

    def truncated(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.truncated(texts)


def load_scorer(
    model_id: str,
    model_file: Path,
    *,
    encoder_dir: Path | None = None,
    encoder_doc: Mapping[str, Any] | None = None,
    trusted: tuple[str, ...] | None = None,
) -> TfidfScorer | MinilmScorer:
    allow = TRUSTED.get(model_id, ()) if trusted is None else trusted
    if model_id == "tfidf-logreg":
        return TfidfScorer(tfidf.load(model_file, allow))
    if model_id == "minilm-logreg":
        if encoder_dir is None or encoder_doc is None:
            raise ValueError("the MiniLM model needs its encoder directory and encoder.json")
        enc = Encoder(encoder_dir, encoder_doc)
        return MinilmScorer(minilm.load(model_file, dim=enc.dim, trusted=allow), enc)
    raise ValueError(f"unknown nlp model {model_id!r}")
