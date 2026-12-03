"""Privacy rules of explanations (E02, ADR-0044, docs/design/13-explainability.md).

- Reports, lineage documents, error texts and every stored file hold no raw SMS text, word, image pixel
  or customer history: units are named by position or class (`word_03`, `patch_r1_c4`, `basket_2`,
  `url_like`), references are rules or aggregates, inputs enter only as digests.
- Local explanations of nlp words and vision patches are returned to the caller only (never stored);
  even they name words and patches by position, never by content.
- A word may appear in a *global* output only in its masked form (digits replaced by `#`, case folded:
  `word_key`) and only when that form is k-anonymous: it occurs in at least `K_ANONYMITY` (20) distinct
  duplicate groups of the candidate's train split. A word shown unmasked (e.g. a phone number whose
  masked form is common) is refused, and `k` can be raised but never lowered below 20 (review of E02).
  The current global nlp units are token classes and contain no word at all; `k_anonymous_words` is the
  rule any future global word list must pass (`require_k_anonymous` refuses one that does not).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from mlops_factory.explain.scoring import ExplanationError

K_ANONYMITY = 20
DIGIT_MASK = "#"
_DIGIT = re.compile(r"\d")
_WORD = re.compile(r"\S+")


class PrivacyError(ExplanationError):
    """An output would show a word that is not k-anonymous (the word itself is never echoed)."""


def mask_digits(word: str) -> str:
    """Every (Unicode) decimal digit replaced by `DIGIT_MASK`."""
    return _DIGIT.sub(DIGIT_MASK, word)


def word_key(word: str) -> str:
    """The form under which a word is counted and shown: digits masked, case folded."""
    return mask_digits(word).casefold()


def words(text: str) -> list[str]:
    """Whitespace-separated words (maximal runs of non-whitespace), as the nlp units define them."""
    found: list[str] = _WORD.findall(text)
    return found


def group_counts(texts: Sequence[str], groups: Sequence[str]) -> dict[str, int]:
    """{word key: number of distinct duplicate groups whose texts contain it}."""
    if len(texts) != len(groups):
        raise ExplanationError("texts and duplicate groups are not aligned")
    seen: dict[str, set[str]] = {}
    for text, group in zip(texts, groups, strict=True):
        for key in {word_key(w) for w in words(text)}:
            seen.setdefault(key, set()).add(str(group))
    return {k: len(v) for k, v in seen.items()}


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < K_ANONYMITY:
        raise PrivacyError(f"k must be an integer of at least {K_ANONYMITY}; a caller cannot lower it")


def k_anonymous_words(
    candidates: Iterable[str], texts: Sequence[str], groups: Sequence[str], *, k: int = K_ANONYMITY
) -> list[str]:
    """The keys (digit-masked, case-folded) of `candidates` that occur in at least `k` (>= 20) distinct
    groups of the given (train) texts, sorted: the forms that may be shown; every other candidate is
    withheld."""
    _check_k(k)
    counts = group_counts(texts, groups)
    return sorted({word_key(w) for w in candidates if counts.get(word_key(w), 0) >= k})


def require_k_anonymous(
    shown: Iterable[str], texts: Sequence[str], groups: Sequence[str], *, k: int = K_ANONYMITY
) -> None:
    """Refuse a global word list with a word that is not shown in its masked form (`word_key`) or whose
    form occurs in fewer than `k` (>= 20) groups. Only the number of such words is reported."""
    _check_k(k)
    words_shown = list(shown)
    unmasked = sum(1 for w in words_shown if w != word_key(w))
    if unmasked:
        raise PrivacyError(
            f"{unmasked} words of a global output are not in their masked form (digits as {DIGIT_MASK!r}, "
            "case folded); refused"
        )
    wanted = set(words_shown)
    allowed = set(k_anonymous_words(wanted, texts, groups, k=k))
    bad = len(wanted - allowed)
    if bad:
        raise PrivacyError(
            f"{bad} words of a global output occur in fewer than {k} duplicate groups; refused"
        )
