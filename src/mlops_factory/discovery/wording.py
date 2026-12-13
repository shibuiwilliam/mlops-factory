"""A conservative check that a text does not ASSERT that a KPI will improve (ADR-0088 decision 3).

An option the tool is given is a hypothesis: nothing offline can show that the KPI moves. The check refuses
wording that states the outcome as a fact or a promise. It is applied only to the fields that CLAIM a
benefit (`options.CLAIM_FIELDS`: the title, the lever, the assumption-chain links and the proxy metric and
bar), not to risk, cost, data coverage, falsification or what can only be learned online: `The campaign will
increase unsubscribes` is a risk and `We will drop rows with nulls` is a plan.

The text is normalised first: Unicode NFKC, format characters (zero width, bidi) removed, case folding and a
table of Cyrillic and Greek look-alikes folded to ASCII. It is then read one sentence at a time. A question
(`Will the KPI improve?`, a sentence that ends in `?` or in the Japanese question particle, or that opens
with `will`, `does`, `can` ...) is skipped. Any other sentence is refused when:

1. it holds a WORD OF CERTAINTY (`guarantee`, `certainly`, `definitely`, `surely`, `without doubt`, `100%`,
   and the Japanese words for "always", "certain", "absolutely", "without a doubt" and "guarantee"), unless
   a negation stands right before it (`no guarantee`, `cannot guarantee`, `not certain`) or, in Japanese,
   right after it. A hedge does NOT cancel a certainty word: `if it works, it will certainly improve` is an
   overclaim. The Japanese "not necessarily" and "uncertain" are not words of certainty. Rule
   `certainty_word`;
2. it holds a MODAL CLAIM of an effect: `will`, `shall`, `must`, `'ll`, `is going to`, `is bound to` (also
   the typos `wil` and `wll`) followed within three words by an effect verb (`improve`, `increase`, `raise`,
   `reduce`, `boost`, `lift`, `drive`, `lead to`, `ensure`, `deliver`, `go up` ...). A negation inside the
   claim (`will not improve`, `will never raise`) makes it no claim. Rule `will_effect`;
3. it holds a PRESENT-TENSE claim: an effect verb in the third person (`improves`, `increases`, `drives`,
   `ensures`, `leads to`, `goes up` ...) in a sentence that names an outcome (kpi, rate, revenue, sales,
   conversion, retention, churn ...). Rule `present_effect`;
4. it holds a Japanese claim: an effect verb in the plain, polite or past form ("improve", "increase",
   "rise", "decrease" ...), "leads to", "can be expected to", "pushes up" or a loan word for "up". It is no
   claim when a Japanese "whether or not" or "not necessarily" follows it directly. Rule `ja_effect`.

Only a NARROW list of hedges cancels the claims of rules 2 to 4: `may`, `might`, `could`, `possibly`,
`perhaps`, `maybe`, `hypothesis`, `assume`, `suppose`, `if`, `whether`, `unless`, `unknown`, `unclear`,
`uncertain`, `unverified`, `likely`, `probably`, `to be tested`, a disclaimer (`no guarantee`, `cannot say`)
and, in Japanese, "might", "possibility", "hypothesis", "assumption", "think that", "if", "in case of",
"whether or not", "unknown", "uncertain", "unverified". Words that only look like hedges do NOT cancel
anything: `no`, `not`, `can`, `would`, `should`, `because`, `expect`. `The reminder may raise the open
rate`, `If the offer is seen, the KPI could improve`, `Whether the KPI improves can only be learned online`
and `How much the rate will rise is unknown` pass; `The KPI will improve`, `This guarantees more sales` and
`Revenue goes up` are refused.

THIS IS A CONSERVATIVE HINT, NOT A PROOF. It does not catch: a claim in other words (`the uplift is a
given`), in a language other than English and Japanese, a claim in the past tense in English (`it improved
sales`), a number as a promise (`+10%`), a comparison (`better than today`), a passive (`is expected to
improve`), a claim split over two sentences, an effect verb that is not on the list, a hedge word used as a
label (`(hypothesis H1)` hedges its sentence), letters spaced out or look-alikes outside the table,
combining marks, and every claim outside the claim fields. It can refuse a harmless sentence (`a definite
plan`: rephrase it). It never reads a number or a table. What the stored document says about the KPI is the
caller's text, which stays `untrusted_data`. The text of a refused sentence is never echoed: the refusal
names the rule and the field.

The rules are versioned (`WORDING_VERSION`). The version is stored in `options.json`; a file made under an
older version is read structurally only, so a later change of the rules never turns a stored file into an
error.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

__all__ = ["CHECKS", "RULES", "WORDING_V1", "WORDING_VERSION", "assertive_rule"]

WORDING_V1 = "factory.discovery.wording/v1"  # the first rules: every free text, no question rule
WORDING_VERSION = "factory.discovery.wording/v2"
RULES = ("certainty_word", "will_effect", "present_effect", "ja_effect")

_CONFUSABLES = str.maketrans(
    {
        # Cyrillic
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "к": "k",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "һ": "h",
        "ԁ": "d",
        "ԛ": "q",
        "ԝ": "w",
        "ӏ": "l",
        "ѵ": "v",
        "ɡ": "g",
        # Greek
        "ο": "o",
        "α": "a",
        "ν": "v",
        "ρ": "p",
        "ι": "i",
        "κ": "k",
        "υ": "u",
        "χ": "x",
        "ε": "e",
        "η": "n",
        "ω": "w",
        "τ": "t",
    }
)

_EFFECT_VERBS = (
    r"improv\w*|increas\w*|rais\w*|boost\w*|lift\w*|grow\w*|reduc\w*|decreas\w*|lower\w*|cut|driv\w*"
    r"|lead|result|ensur\w*|deliver\w*|achiev\w*|enhanc\w*|doubl\w*|win|beat|outperform\w*|generat\w*"
    r"|bring|yield\w*|multipl\w*|ris(?:e|es)|climb\w*|jump\w*|soar\w*|surg\w*|fall|drop|shrink\w*|save|exceed\w*"
    r"|go\s+(?:up|down)"
)
_MODAL = (
    r"(?:\bwill|\bwil|\bwll|\bshall|\bmust|\w'll"
    r"|\b(?:is|are)\s+(?:going|bound|sure|certain|guaranteed|set)\s+to)"
)
_MODAL_EFFECT = re.compile(_MODAL + r"\s+(?:[\w%-]+\s+){0,3}?(?:" + _EFFECT_VERBS + r")\b")
_INSIDE_NEGATION = re.compile(r"\b(?:not|never|no)\b|n't")
_PRESENT_VERBS = re.compile(
    r"\b(?:improves|increases|raises|boosts|lifts|drives|ensures|enhances|grows|rises|reduces|lowers|cuts"
    r"|brings|delivers|generates|doubles|multiplies|leads?\s+to|goes\s+up|goes\s+down|pushes\s+up"
    r"|results?\s+in|translates?\s+(?:in)?to)\b"
)
_OUTCOME_NOUN = re.compile(
    r"\b(?:kpis?|metrics?|rates?|revenue|sales|conversions?|retention|churn|ctr|profit|margin|engagement"
    r"|repeat|purchases?|orders?|satisfaction|accuracy|outcomes?|results?|costs?|losses?|errors?|clicks?"
    r"|sign-?ups?|traffic|uptake|adoption)\b"
)
_NEGATION_BEFORE_VERB = re.compile(r"\b(?:never|not|no|neither)\s+(?:\w+\s+)?$|n't\s+(?:\w+\s+)?$")
# a certainty that no negation takes back
_CERTAIN_FIXED = re.compile(
    r"\bundoubtedly\b|\bwithout\s+(?:a\s+)?doubt\b|\bwithout\s+fail\b|\bfor\s+sure\b|\bno\s+doubt\b"
    r"|\b100\s?%|百パーセント|間違いなく"
)
# a certainty that a negation right before (English) or after (Japanese) takes back
_CERTAIN_EN = re.compile(
    r"\bguarant\w*|\bcertainly\b|\bdefinite(?:ly)?\b|\bsurely\b|\b(?:is|are|be|was|were)\s+certain\b"
    r"|\bcertain\s+(?:to|that)\b|\bassured\b|\bsure\s+to\b"
)
_CERTAIN_JA = re.compile(r"必ず(?!しも)|(?<!不)確実|絶対|保証|確約")
_NEGATION_BEFORE = re.compile(
    r"(?:\bno|\bnot|\bnor|\bnever|\bnothing|\bcannot|\bcan't|\bcant|\bwon't|\bwont|n't|\bneither"
    r"|\bwithout\s+any|\bhardly|\bnone)\W+(?:\w+\W+){0,2}$"
)
_NEGATION_AFTER_JA = re.compile(r"ない|ません|できず|とは言えない|いえない|ではなく|限らない")
_JA_WINDOW = 14

_HEDGE_EN = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|maybe|hypothes\w*|hypothetical\w*|assum(?:e|es|ed|ing)"
    r"|suppos(?:e|ed|ing)|presum\w*|if|whether|unless|unknown|unclear|uncertain|unverified|likely|probably"
    r"|potentially|tbd)\b|\bto\s+be\s+(?:tested|verified|validated|checked)\b"
)
_DISCLAIMER_EN = re.compile(
    r"\b(?:no|not|without|cannot|can't|never)\b\W+(?:\w+\W+){0,2}?"
    r"(?:guarantee[ds]?|certain(?:ty)?|proof|evidence|assurance|promise[ds]?|sure)\b"
    r"|\b(?:cannot|can't|do\s+not|don't|does\s+not|doesn't|unable\s+to)\s+(?:say|know|tell|predict|promise|claim)\b"
)
_HEDGE_JA = re.compile(
    r"かもしれ|可能性|仮説|仮定|と考え|もし|仮に|場合|ならば|であれば|かどうか|不明|不確|未検証|分からない|わからない"
)
_JA_EFFECT = re.compile(
    r"(?:改善|向上|増加|上昇|増大|減少|低下|拡大|伸長|成長|増進|アップ)(?:する|します|され|できる|できます|した|しました)"
    r"|増える|増えます|増えた|上がる|上がります|上がった|下がる|下がります|下がった|減る|減ります|減った"
    r"|伸びる|伸びます|伸びた|高まる|高まります|につながる|につながります|につながった|が見込める|が見込めます"
    r"|を押し上げる|を押し上げます|を押し上げた|アップ"
)
_JA_CANCELLED_AFTER = re.compile(r"^(?:か(?:どうか|は)|とは|わけでは|ことはな)")
_SENTENCE_BREAK = re.compile(r"((?:(?<!\d)\.|\.(?!\d)|[!?。！？;；\n])+)")
_QUESTION_OPENING = re.compile(r"^(?:will|would|shall|does|do|did|can|could|may|might)\s+\S")


def _normalise(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    return plain.casefold().replace("’", "'").replace("`", "'").translate(_CONFUSABLES)


def _negated_before(sentence: str, start: int) -> bool:
    return _NEGATION_BEFORE.search(sentence[:start]) is not None


def _negated_after_ja(sentence: str, end: int) -> bool:
    return _NEGATION_AFTER_JA.search(sentence[end : end + _JA_WINDOW]) is not None


def _certainty(sentence: str) -> bool:
    if _CERTAIN_FIXED.search(sentence):
        return True
    if any(not _negated_before(sentence, m.start()) for m in _CERTAIN_EN.finditer(sentence)):
        return True
    return any(not _negated_after_ja(sentence, m.end()) for m in _CERTAIN_JA.finditer(sentence))


def _hedged(sentence: str) -> bool:
    return bool(_HEDGE_EN.search(sentence) or _DISCLAIMER_EN.search(sentence) or _HEDGE_JA.search(sentence))


def _modal_claim(sentence: str) -> bool:
    return any(_INSIDE_NEGATION.search(m.group(0)) is None for m in _MODAL_EFFECT.finditer(sentence))


def _present_claim(sentence: str) -> bool:
    if _OUTCOME_NOUN.search(sentence) is None:
        return False
    return any(
        not _NEGATION_BEFORE_VERB.search(sentence[: m.start()]) for m in _PRESENT_VERBS.finditer(sentence)
    )


def _ja_claim(sentence: str) -> bool:
    return any(
        _JA_CANCELLED_AFTER.match(sentence[m.end() : m.end() + 8]) is None
        for m in _JA_EFFECT.finditer(sentence)
    )


def _is_question(sentence: str, terminator: str) -> bool:
    return "?" in terminator or sentence.endswith("か") or _QUESTION_OPENING.match(sentence) is not None


def assertive_rule(text: str) -> str | None:
    """The rule (`RULES`) the first offending sentence of `text` breaks, or None. Never the text."""
    parts = _SENTENCE_BREAK.split(_normalise(text))
    for i in range(0, len(parts), 2):
        sentence = parts[i].strip()
        terminator = parts[i + 1] if i + 1 < len(parts) else ""
        if not sentence or _is_question(sentence, terminator):
            continue
        if _certainty(sentence):
            return "certainty_word"
        if _hedged(sentence):
            continue
        if _modal_claim(sentence):
            return "will_effect"
        if _present_claim(sentence):
            return "present_effect"
        if _ja_claim(sentence):
            return "ja_effect"
    return None


# the checks by the version stored in `options.json`; a version that is not here is not re-run on load
CHECKS: dict[str, Callable[[str], str | None]] = {WORDING_VERSION: assertive_rule}
