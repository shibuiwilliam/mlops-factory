"""nlp scenarios (O03): new scam vocabulary, message length, out-of-scope language.

The texts are summarized (`summaries.nlp_frame`) as soon as they are scored; a window holds lengths,
the share of tokens outside the train vocabulary and the script scope, never a text. The generated
texts (`transforms.py`) are synthetic and never leave this module.

- `nlp-no-drift`: kind: control; transform of dev texts (simulated): none (the fixture has no period
  vocabulary to replay); expected: keep monitoring
- `nlp-new-scam-vocabulary`: kind: injected; transform of dev texts (simulated): words replaced by made-up
  words of the same length; expected: review (unknown-token rate)
- `nlp-message-length`: kind: injected; transform of dev texts (simulated): each message repeated three
  times (known tokens); expected: review (lengths)
- `nlp-out-of-scope-language`: kind: injected; transform of dev texts (simulated): half of the messages in
  Japanese; expected: quarantine (quality, refused)
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import timedelta

import numpy as np
import pandas as pd

from mlops_factory.paths import FactoryPaths

from . import transforms as tf
from .frames import ROW_ID, Frame
from .summaries import nlp_frame, vocabulary
from .world import CaseWorld, Scorer, label_rule, timeless_scenario

CASE = "nlp_demo"
VOCAB_SHARE = 0.6
LANGUAGE_SHARE = 0.5
SPACING = timedelta(minutes=1)
WINDOWS = 2
CONCEPT_SHARE = 0.4
"""Share of the dev texts kept for the concept reference (out of sample for the model)."""


def _split(paths: FactoryPaths, name: str) -> pd.DataFrame:
    return pd.read_parquet(
        paths.data / "splits" / CASE / f"{name}.parquet", columns=["row_id", "text", "label"]
    )


def _frame(
    texts: Sequence[str], labels: np.ndarray, scorer: Scorer, vocab: frozenset[str], ids: list[str] | None
) -> Frame:
    from mlops_factory.cases.nlp_demo.builder import build_requests

    records = build_requests(pd.DataFrame({"text": list(texts)}))
    outputs = scorer(records)
    inputs = nlp_frame(texts, vocab)
    if ids is not None:
        inputs.insert(0, ROW_ID, ids)
    out = pd.DataFrame(
        {
            "spam_score": [float(o["spam_score"]) for o in outputs],
            "label": [str(o["label"]) for o in outputs],
        }
    )
    return Frame(inputs, out, labels, out["spam_score"].to_numpy(dtype=float))


def vocabulary_half(row_ids: pd.Series) -> np.ndarray:
    """Train rows whose words form the vocabulary (a fixed half by row id digest). The other half is
    the reference: measured against a vocabulary it did not build, its unknown-token rate is that of
    new messages (an in-sample rate would be 0 by construction)."""
    return np.array([hashlib.sha256(str(r).encode()).digest()[0] % 2 == 0 for r in row_ids], dtype=bool)


def build(paths: FactoryPaths, candidate: str, *, seed: int = 71) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    train, dev_all = _split(paths, "train"), _split(paths, "dev")
    pick = np.random.default_rng(seed).permutation(len(dev_all))
    k = round(CONCEPT_SHARE * len(dev_all))
    held, dev = (dev_all.iloc[np.sort(part)].reset_index(drop=True) for part in (pick[:k], pick[k:]))
    half = vocabulary_half(train["row_id"])
    vocab = vocabulary(train.loc[half, "text"].astype(str))
    train = train.loc[~half].reset_index(drop=True)
    spam = {"spam": 1, "ham": 0}
    train_y = train["label"].map(spam).astype(np.int64).to_numpy()
    dev_y = dev["label"].map(spam).astype(np.int64).to_numpy()
    reference = _frame(
        train["text"].astype(str).tolist(), train_y, scorer, vocab, train["row_id"].astype(str).tolist()
    )
    dev_frame = _frame(
        dev["text"].astype(str).tolist(), dev_y, scorer, vocab, dev["row_id"].astype(str).tolist()
    )
    concept = _frame(
        held["text"].astype(str).tolist(),
        held["label"].map(spam).astype(np.int64).to_numpy(),
        scorer,
        vocab,
        held["row_id"].astype(str).tolist(),
    )
    texts = dev["text"].astype(str).tolist()
    rule = label_rule(paths, CASE)

    def plain(pos: np.ndarray, _k: int) -> Frame:
        return dev_frame.take(pos)

    def changed(fn: Callable[[list[str], int], list[str]]) -> Callable[[np.ndarray, int], Frame]:
        def make(pos: np.ndarray, k: int) -> Frame:
            return _frame(fn([texts[i] for i in pos], k), dev_y[pos], scorer, vocab, None)

        return make

    specs: list[tuple[str, str, str, Callable[[np.ndarray, int], Frame], bool]] = [
        ("nlp-no-drift", "control", "dev texts replayed unchanged", plain, False),
        (
            "nlp-new-scam-vocabulary",
            "injected",
            "messages with a new scam vocabulary (made-up words, same lengths)",
            changed(lambda t, k: tf.new_vocabulary(t, VOCAB_SHARE, seed + k)),
            True,
        ),
        (
            "nlp-message-length",
            "injected",
            "longer messages with known words",
            changed(lambda t, _k: tf.longer(t)),
            False,
        ),
        (
            "nlp-out-of-scope-language",
            "injected",
            "messages in a language the case does not cover",
            changed(lambda t, k: tf.out_of_scope(t, LANGUAGE_SHARE, seed + k)),
            False,
        ),
    ]
    scenarios = tuple(
        timeless_scenario(
            scenario_id=sid,
            case=CASE,
            kind=kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            summary=summary,
            index=i,
            windows=WINDOWS,
            rows=50,
            n_source=len(dev_frame),
            make=make,
            rule=rule,
            spacing=SPACING,
            seed=seed + 97 * i,
            labels_due=due,
        )
        for i, (sid, kind, summary, make, due) in enumerate(specs)
    )
    return CaseWorld(
        CASE,
        candidate,
        reference,
        dev_frame,
        scenarios,
        rule,
        concept,
        f"dev texts held out from calibration and scenarios ({CONCEPT_SHARE:.0%}, fixed random subset)",
    )
