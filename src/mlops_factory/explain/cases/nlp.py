"""Explanation units of the nlp case (E02, ADR-0044): the words of one SMS text.

A word is a maximal run of non-whitespace characters (`privacy.words`). Removing words keeps N1: the
text only gets shorter, no character is added except that a text without any remaining word becomes
the reference text `"."` (an empty or whitespace-only text is not a valid request). A removed word
takes the whitespace before it along (the first word takes none), so the request itself is
reproduced exactly when every word is present.

- Global units (`nlp-token-classes/1`, fixed, exact Shapley over 6 units): every word belongs to the
  first class it matches: `url_like` (`http://`, `https://`, `www.` or a `.com`-like suffix),
  `currency` (a currency sign, or digits followed by `p` such as `150p`), `number_like` (any digit),
  `all_caps` (at least two letters, all upper case), `short_words` (at most 3 characters),
  `other_words`. A unit removes all words of its class. The report names classes only: it contains no
  word (k-anonymity holds trivially).
- Local units (`nlp-words/1`, per request): `word_01` .. `word_64`, the first 64 words by position
  (the explanation is marked truncated when the text has more; later words stay in every
  coalition). The local explanation names positions, never words, and is returned to the caller only.
- Explained score: `spam_score` (the counterfactual cue uses the frozen `threshold`); metric = the
  primary metric (`average_precision`, spam = positive); CI = duplicate-group clusters (`dup_group`).

Permutation importance (`transplant`) puts another dev text's words of a class in place of the
recipient's words of that class (in order; extra words are appended, missing ones removed, the text is
cut at `NLP_MAX_CHARS`).

Dev requests: `evaluation.builders.nlp_request` (G04) over the digest-checked dev texts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mlops_factory import caseids
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.bootstrap import ClusterSampler, Sampler
from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.explain import data as dd
from mlops_factory.explain.cases import common as cm
from mlops_factory.explain.contracts import UnitReference
from mlops_factory.explain.scoring import ExplanationError, field_score
from mlops_factory.explain.shapley import Game
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, full
from mlops_factory.interfaces.cases import NLP_MAX_CHARS
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("nlp_demo")
GLOBAL_SET = "nlp-token-classes/1"
LOCAL_SET = "nlp-words/1"
SCORE_FIELD = "spam_score"
THRESHOLD_FIELD = "threshold"
MAX_WORDS = 64
EMPTY_TEXT = "."
CLASSES: tuple[str, ...] = ("url_like", "currency", "number_like", "all_caps", "short_words", "other_words")
SHORT = 3
_URL = re.compile(r"(?i)(?:https?://|www\.|\.(?:com|net|org|biz|info|co\.uk|uk|tv|mobi)(?:\W|$))")
_CURRENCY = re.compile(r"[£$€¥]|(?i:\d+p(?:\W|$))")
_DIGIT = re.compile(r"\d")
_WORD = re.compile(r"\S+")
CLASS_RULES: dict[str, str] = {
    "url_like": "contains http://, https://, www. or a .com/.net/.org/.biz/.info/.co.uk/.uk/.tv/.mobi suffix",
    "currency": "contains a currency sign (£ $ € ¥) or digits followed by p",
    "number_like": "contains a digit",
    "all_caps": "at least two letters, all upper case",
    "short_words": f"at most {SHORT} characters",
    "other_words": "every other word",
}
SPLIT = "data/splits/nlp_demo"


def word_class(word: str) -> int:
    if _URL.search(word):
        return 0
    if _CURRENCY.search(word):
        return 1
    if _DIGIT.search(word):
        return 2
    letters = [ch for ch in word if ch.isalpha()]
    if len(letters) >= 2 and all(ch.isupper() for ch in letters):
        return 3
    if len(word) <= SHORT:
        return 4
    return 5


def spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _WORD.finditer(text)]


def remove_words(text: str, drop: set[int]) -> str:
    """`text` without the words at the positions in `drop` (each with the whitespace before it; the
    first word without); a text left without any word becomes `EMPTY_TEXT`."""
    if not drop:
        return text
    sp = spans(text)
    out: list[str] = []
    pos = 0
    kept = 0
    for i, (start, end) in enumerate(sp):
        if i in drop:
            if i == 0:
                out.append(text[pos:start])  # the leading whitespace stays
            pos = end
            continue
        out.append(text[pos:end])
        pos = end
        kept += 1
    out.append(text[pos:])
    return "".join(out) if kept else EMPTY_TEXT


def _check(request: Mapping[str, Any]) -> str:
    text = request.get("text")
    if type(text) is not str:
        raise UnitError("request lacks a text")
    return text


@dataclass(frozen=True)
class TokenClassUnits:
    """Fixed global units: the words of each token class."""

    @property
    def name(self) -> str:
        return GLOBAL_SET

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        _check(request)
        return CLASSES

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        text = _check(request)
        if present == full(len(CLASSES)):
            return dict(request)
        classes = [word_class(text[a:b]) for a, b in spans(text)]
        drop = {i for i, c in enumerate(classes) if not (present >> c) & 1}
        return {**request, "text": remove_words(text, drop)}

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        text, other = _check(request), _check(donor)
        moved = [other[a:b] for a, b in spans(other) if word_class(other[a:b]) == unit]
        sp = spans(text)
        slots = [i for i, (a, b) in enumerate(sp) if word_class(text[a:b]) == unit]
        pieces: list[str] = []
        pos = 0
        for i, (a, b) in enumerate(sp):
            pieces.append(text[pos:a])
            if i in slots:
                j = slots.index(i)
                pieces.append(moved[j] if j < len(moved) else "")
            else:
                pieces.append(text[a:b])
            pos = b
        pieces.append(text[pos:])
        extra = moved[len(slots) :]
        result = "".join(pieces)
        if extra:
            result = result.rstrip() + " " + " ".join(extra)
        result = result[:NLP_MAX_CHARS]
        if not result.strip():
            result = EMPTY_TEXT
        return {**request, "text": result}

    def references(self) -> tuple[UnitReference, ...]:
        return tuple(
            UnitReference(
                unit=c,
                rule=f"every word of the class removed ({CLASS_RULES[c]}); a text without words becomes "
                f"{EMPTY_TEXT!r}",
                value=None,
            )
            for c in CLASSES
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": GLOBAL_SET,
            "kind": "nlp_token_class_units",
            "units": list(CLASSES),
            "classes": dict(CLASS_RULES),
            "word": "maximal run of non-whitespace characters; a removed word takes the whitespace before it",
            "empty_text": EMPTY_TEXT,
        }


@dataclass(frozen=True)
class WordUnits:
    """Per-request local units: the first 64 words, by position."""

    @property
    def name(self) -> str:
        return LOCAL_SET

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        n = min(len(spans(_check(request))), MAX_WORDS)
        return tuple(f"word_{i:02d}" for i in range(1, n + 1))

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        text = _check(request)
        n = min(len(spans(text)), MAX_WORDS)
        drop = {i for i in range(n) if not (present >> i) & 1}
        return {**request, "text": remove_words(text, drop)}

    def references(self) -> tuple[UnitReference, ...]:
        return (UnitReference(unit="word_<i>", rule="the i-th word removed", value=None),)

    def references_for(self, request: Mapping[str, Any]) -> tuple[UnitReference, ...]:
        return tuple(
            UnitReference(
                unit=u, rule=f"word {i} (by position) removed with the whitespace before it", value=None
            )
            for i, u in enumerate(self.units(request), start=1)
        )

    def truncation_note(self, request: Mapping[str, Any]) -> str | None:
        n = len(spans(_check(request)))
        if n <= MAX_WORDS:
            return None
        return (
            f"the text has {n} words; only the first {MAX_WORDS} are units, the rest stays in every coalition"
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": LOCAL_SET,
            "kind": "nlp_word_units",
            "units": f"word_01..word_{MAX_WORDS} by position",
            "word": "maximal run of non-whitespace characters; a removed word takes the whitespace before it",
            "empty_text": EMPTY_TEXT,
        }


def local_detail(game: Game) -> dict[str, Any]:
    return {"explained": SCORE_FIELD}


class NlpSpec:
    _score = staticmethod(field_score(SCORE_FIELD))

    @property
    def case(self) -> str:
        return CASE

    @property
    def score_field(self) -> str:
        return SCORE_FIELD

    def score(self, output: Mapping[str, Any]) -> float:
        return self._score(output)

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        value = output.get(THRESHOLD_FIELD)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        cm.require_case(manifest, CASE)
        contracts = dd.case_contracts(paths, manifest)
        cm.require_ci(contracts, "cluster_bootstrap", "dup_group")
        label = contracts.data.label.column
        dev, digest = cm.read_frame(
            paths, manifest, f"{SPLIT}/dev.parquet", [dd.ROW_ID, "text", "dup_group", label]
        )
        if dev.empty or dev[dd.ROW_ID].duplicated().any() or dev["dup_group"].isna().any():
            raise ExplanationError("the dev split of nlp is empty, has repeated row ids or missing groups")
        texts = dev["text"].tolist()
        try:
            requests = [bd.nlp_request(t) for t in texts]
        except AcceptanceDataError as exc:
            raise ExplanationError(f"dev requests of nlp cannot be built: {exc}") from exc
        y = dd.binary_labels(dev[label], contracts.data.label.positive_value, "dev labels of nlp")
        return CaseContext(
            contracts=contracts,
            dev_file=digest,
            row_ids=tuple(dev[dd.ROW_ID]),
            requests=requests,
            y_true=y,
            units=TokenClassUnits(),
            metric=cm.primary_metric(contracts),
            metric_params={},
            local_units=WordUnits(),
            clusters=dev["dup_group"].astype(str).to_numpy(dtype=object),
            local_detail=local_detail,
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        r = cm.record_fields(record, ("text",))
        problem = bd.n1_problem(r["text"]) if type(r["text"]) is str else "not a string"
        if problem is not None:
            raise ExplanationError(f"text: violates N1 ({problem})")
        return {"text": r["text"]}

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        positives = int(np.sum(y_true == 1))
        return positives, int(len(y_true) - positives)

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        assert context.clusters is not None
        return ClusterSampler(np.asarray(context.clusters, dtype=object)[np.asarray(rows, dtype=np.int64)])


SPEC = NlpSpec()
