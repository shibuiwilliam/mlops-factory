"""Y27-S1: the English glossary (`console/src/glossary/entries/en/*.json`) says what the Japanese one says.

The glossary is data (ADR-0073 decision 1, ADR-0074 decision 2). The Japanese files (`entries/*.json`) are
the home of every id and of its source (the design document and heading an entry rests on); the English files
repeat the ids, the English `term` (the name shown in the chip's title: the same as the Japanese one), and
the three texts `meaning`, `reading`, `caution` (and, for an operation, its four facts `happens`, `who`,
`undo`, `audit`). The English entry has NO `source`: it is shared with the Japanese entry.

Checked here as data, with no Node needed:

* the English files are exactly the Japanese files, each with exactly the same keys (an entry missing in a
  language is a failure: the loader never falls back to the other language);
* every entry has exactly the fields it should, none empty; `term` equals the Japanese `term`; an operation
  has its four facts and nothing else has them;
* no Japanese character (kana, kanji, full-width forms) is in an English entry;
* the Japanese entries are UNCHANGED: each file has a pinned SHA-256 (this task adds English and does not edit
  Japanese; a legitimate later edit updates the digest);
* an English entry DESCRIBES and never decides, as the Japanese one does (docs/design/13-explainability.md,
  the Y13 checks): no automatic retraining or promotion, no guarantee, no production claim, no advice to act,
  no cause stated as a fact, no capability the design documents say is not implemented, no login word and no
  word that reads the open operations as safe, except in a sentence that denies it. Each checker is also run
  on bad text, so a check that finds nothing is not a blind one;
* the Y13 checks of the sources (`tests/unit/test_y13_glossary_sources.py`) still pass.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRIES = ROOT / "console" / "src" / "glossary" / "entries"
EN = ENTRIES / "en"
TEXT_FIELDS = ("meaning", "reading", "caution")
OPERATION_FACTS = ("happens", "who", "undo", "audit")
# kana, kanji, CJK punctuation and the full-width forms
JAPANESE = re.compile(r"[　-ヿ㐀-鿿＀-￯]")


def load(path: Path) -> dict[str, dict[str, Any]]:
    """One entries file; a repeated key is refused (json keeps the last one silently)."""

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        assert len(keys) == len(set(keys)), f"{path.name}: a key is repeated"
        return dict(pairs)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)  # type: ignore[no-any-return]


def japanese_files() -> dict[str, dict[str, dict[str, Any]]]:
    files = sorted(ENTRIES.glob("*.json"))
    assert files, f"no Japanese glossary file in {ENTRIES}"
    return {p.name: load(p) for p in files}


def english_files() -> dict[str, dict[str, dict[str, Any]]]:
    assert EN.is_dir(), f"{EN} does not exist"
    files = sorted(EN.glob("*.json"))
    assert files, f"no English glossary file in {EN}"
    return {p.name: load(p) for p in files}


# --------------------------------------------------------------------------- the checks, as functions over da


def parity_problems(ja: dict[str, dict[str, Any]], en: dict[str, dict[str, Any]]) -> list[str]:
    """Why the keys of one English file are not exactly the keys of its Japanese file."""
    out = [f"missing in English: {k}" for k in ja if k not in en]
    out += [f"only in English: {k}" for k in en if k not in ja]
    return out


def entry_problems(key: str, entry: dict[str, Any], japanese: dict[str, Any]) -> list[str]:
    """Why an English entry has the wrong shape (empty: it is right)."""
    expected = {"term", *TEXT_FIELDS} | ({"operation"} if "operation" in japanese else set())
    if set(entry) != expected:
        return [
            f"{key}: the fields are {sorted(entry)}, not {sorted(expected)} (no `source`: it is the Japanese entry's)"  # noqa: E501
        ]
    out: list[str] = []
    for field in ("term", *TEXT_FIELDS):
        if not isinstance(entry[field], str) or not entry[field].strip():
            out.append(f"{key}: {field} is empty")
    if entry["term"] != japanese["term"]:
        out.append(f"{key}: term {entry['term']!r} is not the Japanese one {japanese['term']!r}")
    if "operation" in japanese:
        facts = entry["operation"]
        if not isinstance(facts, dict) or set(facts) != set(OPERATION_FACTS):
            out.append(f"{key}: an operation needs exactly happens, who, undo and audit")
        else:
            for fact in OPERATION_FACTS:
                if not isinstance(facts[fact], str) or len(facts[fact].strip()) <= 10:
                    out.append(f"{key}: operation.{fact} is empty or too short")
    return out


def texts_of(entry: dict[str, Any]) -> list[str]:
    parts = [entry["term"], *(entry[f] for f in TEXT_FIELDS)]
    operation = entry.get("operation")
    if operation:
        parts.extend(operation[k] for k in OPERATION_FACTS)
    return [p for p in parts if isinstance(p, str)]


def japanese_in(entry: dict[str, Any]) -> list[str]:
    return [t for t in texts_of(entry) if JAPANESE.search(t)]


# What an entry must not say (the English counterpart of the Y13 checks). The STRICT ones are refused
# wherever they stand. The others are checked by CLAUSE: a sentence is split at ; : and at so / because /
# but into segments, and a segment at commas into parts. A part that carries a negation ("is not a decision
# to deploy"), and the parts that follow it in the same segment ("... not a basis for a cause, a pass or
# fail, or ..."), may name the thing, because a description may say what a word does NOT mean. A part with
# no negation before it may not: a negation in ANOTHER segment, or after the part, does not excuse it
# ("It is caused by drift, not by noise." is refused for its first part).
STRICT: tuple[tuple[str, str], ...] = (
    (r"(?i)automatic(?:ally)? (?:retrain|promot|deploy)", "an automatic retraining, promotion or deployment"),
    (r"(?i)guarantee", "a guarantee"),
    (r"(?i)\bproduction\b", "a production claim"),
    (r"(?i)certainly|definitely|absolutely", "an absolute"),
)
CLAUSE_RULES: tuple[tuple[str, str], ...] = (
    (
        r"(?i)\b(?:safe|safely|secure|secured|protected|trusted|guarded|authori[sz]ed)\b",
        "a word that reads the open operations as safe",
    ),
    (
        r"(?i)sign[ -]?in|\blog[ -]?in\b|password|credential|anonymous|authenticated|session (?:token|cookie)",  # noqa: E501
        "a login word (there is no login)",
    ),
    (
        r"(?i)\bshould\b|\bmust\b(?! not)|\bwe recommend\b|\b(?:is|are) recommended\b|\brecommended to\b|advisable|ought to|best to",  # noqa: E501
        "advice to act",
    ),
    (r"(?i)\bready to (?:deploy|promote|use|ship|go)\b", "a verdict that it is ready"),
    (
        r"(?i)\b(?:deploy|promote|adopt) (?:it|this|that|the candidate|now|only)\b|\bretrain(?:ing)? (?:it|now|the model)\b",  # noqa: E501
        "advice to deploy, promote or retrain",
    ),
    (r"(?i)\bnothing (?:is )?wrong\b", "a verdict that all is well"),
    (
        r"(?i)caused by|\bthe cause (?:is|was)\b|\bis the cause\b|\b(?:it|this|that)(?:'s|\u2019s| is| was) the cause\b",  # noqa: E501
        "a cause stated as a fact",
    ),
    (
        r"(?i)(?:because|due to)[^.]{0,30}(?:accuracy|performance|quality) (?:improved|degraded|dropped|rose|fell)",  # noqa: E501
        "a causal claim about quality",
    ),
    (
        r"(?i)\b(?:passed|failed)\b[^.]*\b(?:evaluation|acceptance|verdict)\b",
        "a pass or fail verdict in words",
    ),
    (
        r"(?i)correct(?:ed|ing)? or assign|assign(?:ed|ing)? labels|labels? (?:can|may) be (?:corrected|assigned)|second review",  # noqa: E501
        "17 section 4: the console records only hold and reject; labelling is on the :8200 screen",
    ),
    (
        r"(?i)(?:console|this screen|here)\b[^.]{0,40}\b(?:issues?|revokes?)\b[^.]{0,20}permit",
        "ADR-0073 decision 4: permits are not issued or revoked from the console",
    ),
    (
        r"(?i)(?:console|this screen|here)\b[^.]{0,40}\b(?:runs?|performs?|does) (?:an )?acceptance evaluation",  # noqa: E501
        "ADR-0067: M7 and M9 run no acceptance evaluation",
    ),
    (r"(?i)Temporal UI[^.]{0,15}(?:embedded|linked)", "17 section 5: the Temporal UI is not embedded"),
    (r"(?i)parallel trials?|\bpruner\b", "15 section 7: no parallel trial and no pruner"),
    (r"(?i)ONNX[^.]{0,10}\bdefault", "16 section 5: ONNX is not the default"),
    (r"Firefox|WebKit", "17 section 7: only chromium was checked"),
    (
        r"(?i)\b(?:resum|restart)\w* (?:a |the )?(?:stopped|cancelled) (?:job|workflow)",
        "the console has no operation that restarts a stopped job or workflow",
    ),
)
# a sentence that BEGINS with an order or a recommendation ("Deploy only when ...", "Recommended: retrain.")
SENTENCE_START = re.compile(r"(?i)^(?:deploy|retrain|promote|adopt|use|recommended)\b")
# the words that NAME the verdicts: the entries about them say "pass" and "fail" (and nothing else decides)
VERDICT_WORD = re.compile(r"(?i)\bpass\b|\bfail\b|pass or fail")
VERDICT_ENTRIES = frozenset({"word.pass", "word.fail", "metric.evaluation_verdict"})
NEGATION = re.compile(r"(?i)\b(?:not|no|cannot|never|without|neither|nor)\b|n't")
SEGMENT_SPLIT = re.compile(r"[;:]|\b(?:so|because|but)\b", re.IGNORECASE)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def unnegated_parts(sentence: str) -> list[str]:
    """The parts of a sentence that no negation precedes in their own segment."""
    out: list[str] = []
    for segment in SEGMENT_SPLIT.split(sentence):
        negated = False
        for part in segment.split(","):
            negated = negated or bool(NEGATION.search(part))
            if not negated and part.strip():
                out.append(part.strip())
    return out


def forbidden_in(key: str, text: str) -> list[str]:
    out = [why for pattern, why in STRICT if re.search(pattern, text)]
    for sentence in sentences(text):
        if SENTENCE_START.search(sentence.strip()):
            out.append("a sentence that begins with an order or a recommendation")
        for clause in unnegated_parts(sentence):
            out += [why for pattern, why in CLAUSE_RULES if re.search(pattern, clause)]
            if key not in VERDICT_ENTRIES and VERDICT_WORD.search(clause):
                out.append("a pass or fail verdict in words (only the entries that name the verdict words)")
    return out


def description_problems(key: str, entry: dict[str, Any]) -> list[str]:
    # (the `term` is the name shared with the Japanese entry, checked there; the texts are what is described)
    return [f"{key}: {why}: {text!r}" for text in texts_of(entry)[1:] for why in forbidden_in(key, text)]


# --------------------------------------------------------------------------- the entries


def test_the_english_files_are_exactly_the_japanese_files() -> None:
    ja, en = japanese_files(), english_files()
    assert sorted(en) == sorted(ja), f"English files {sorted(en)} differ from Japanese files {sorted(ja)}"
    assert sum(len(v) for v in en.values()) > 500  # every entry is translated, not a sample


def test_each_english_file_has_exactly_the_keys_of_its_japanese_file() -> None:
    ja, en = japanese_files(), english_files()
    bad = {name: p for name in ja if (p := parity_problems(ja[name], en.get(name, {})))}
    assert bad == {}, "\n".join(f"{n}: {p[:5]} ({len(p)} in all)" for n, p in bad.items())


def test_every_english_entry_has_its_fields_none_empty_and_the_japanese_term() -> None:
    ja, en = japanese_files(), english_files()
    bad: list[str] = []
    for name, entries in en.items():
        for key, entry in entries.items():
            bad += entry_problems(key, entry, ja[name][key])
    assert bad == [], "\n".join(bad[:20])


def test_no_english_entry_holds_a_japanese_character() -> None:
    bad = [
        f"{key}: {text[:60]!r}"
        for entries in english_files().values()
        for key, entry in entries.items()
        for text in japanese_in(entry)
    ]
    assert bad == [], "\n".join(bad[:20])


# SHA-256 of each Japanese entries file. They equalled git HEAD when Y27 added the English
# glossary. Then (Y28 sweep) entries that quoted ENGLISH screen strings, which are Japanese on
# the ja screen now, were made to follow the UI and the digests of concepts, dimensions, fields
# and words were re-pinned. Changed ids (wording only, the meaning is the same):
#   concept.operations_bar  Operations are open -> 「操作は開放されています」
#   concept.freshness       ledger not present -> 「台帳: なし」
#   concept.permit, dimension.status   not yet valid -> the state value not_yet_valid
#   control.model           All models of (project) -> 「（プロジェクト名） のすべてのモデル」
#   field.marks             best dev value -> 「dev 値が最良（楽観的）」
#   field.adopted_chain     no trial was adopted -> 「採用された試行はありません」
#   word.invalid            sample ratio mismatch -> サンプル比の不一致（SRM）
# Later (K10), one sentence of concepts.json only, concept.chart_budget_meter (field reading): the old
# sentence said a budget whose limit was used up was not read as within the limit; the meter
# (console/src/charts/Meter.tsx) counts committed + held against the limit, so the sentence now says
# that a large hold is not read as within the limit even when the committed amount fits.
# Later (Y31), entries were ADDED (not edited) for the Quick screens: screen.quick, screen.quick_detail,
# concept.quick_*, field.quick_*, metric.* of a quick run (test_value, train_count ...) and word.better and
# word.worse; the digests of concepts, fields, metrics, screens and words were re-pinned. No existing entry
# was changed.
# Later (Y32), entries were ADDED (not edited) for the Tracking screens: screen.tracking*,
# concept.tracking_*, field.tracking_*, metric.run_count, deleted_run_count, version_count, metric_value,
# point_count and hidden_*, and word.finished, scheduled, killed and other; the digests of concepts, fields,
# metrics, screens and words were re-pinned. No existing entry was changed.
# Later (Y33), entries were ADDED (not edited) for the Evaluations screens and a candidate's dev metrics:
# screen.evaluations, screen.evaluation_detail, concept.evaluation_* and concept.candidate_dev_metrics,
# field.evaluation_*, metric.estimate, lower_bound and upper_bound, and word.<reason code> of the evaluator
# (threshold_pending ... test_hook); the digests of concepts, fields, metrics, screens and words were
# re-pinned. No existing entry was changed. The Y33 review then reworded Y33's own new entries (a digest
# proves content only; reason codes carry no count) and added field.evaluation_integrity.
# Later (Y34), entries were ADDED (not edited) for the experiment loop screen: screen.loop_detail,
# concept.loop_proposal and loop_start, field.loop_*, metric.min_effect, metric.loop_*, unreadable_events,
# iteration_count and withheld_values; the digests of concepts, fields, metrics and screens were re-pinned. No
# existing entry was changed.
# The Y34 review then reworded Y34's own new entries metric.unreadable_events and metric.withheld_values and
# added metric.not_listed_values; the digest of metrics was re-pinned.
# Later (Y35), entries were ADDED (not edited) for the Data & Reports screen: screen.data_reports,
# concept.data_manifests, report_cards, local_model_cards and case_run_records, field.manifest_*, card_*,
# local_card_* and run_*, metric.case_record_count, unattributed_records and unlisted_records; the digests of
# concepts, fields, metrics and screens were re-pinned. No existing entry was changed.
# The Y35 review then reworded Y35's own new entries concept.case_run_records (no step record, not no
# record), field.run_profile and metric.unlisted_records; the digests of concepts, fields and metrics were
# re-pinned. Then the meaning of one existing entry, concept.unfiltered_candidate_scan (and nothing else),
# was reworded: the word now also stands for a candidate file that cannot be read, and for the count of
# candidates, not only for a scan cut off at the limit; the digest of concepts was re-pinned.
# Later (Y36), entries were ADDED for the Inference supplement: concept.inference_groups,
# inference_job_results, inference_explanations and chart_inference_groups, field.inference_*,
# metric.ok_responses, served_candidates, served_releases, recorded_attempts, grouped_attempts,
# unassigned_attempts, summary_jobs, summary_items, summary_failed, unassigned_jobs, recorded_jobs and
# online_*. One existing entry, screen.inference (and nothing else), was reworded because the screen now
# covers more: its meaning also names the breakdown by candidate, release and backend, the job result
# counts and the explanation state, and its caution says that no record of one request is shown and that an
# explanation state is a diagnostic. The digests of concepts, fields, metrics and screens were re-pinned.
# Later (Y37), entries were ADDED for the Activity time series and the two Overview counts:
# screen.activity, concept.activity_sources, activity_series and activity_recent, field.activity_*,
# metric.recorded_run_count, recent_quick_run_count and mlflow_experiment_count. No existing entry was
# changed. The digests of concepts, fields, metrics and screens were re-pinned.
# The Y37 review then reworded Y37's own new entry field.activity_time (one row per pipeline run); the
# digest of fields was re-pinned.
# Any other edit of a Japanese entry is a decision of its own and must update the digest in the
# same change.
JAPANESE_DIGESTS = {
    "concepts.json": "48d79229e93163fee47ca3941746c43796d4fa0f4558fad01d00516c02966b08",
    "dimensions.json": "d121dcc636cf70f4421a7d7e81d3fc442f915ff8bb3cacf46c866e5547b37ac3",
    "fields.json": "f763fc3cc26abf1656d836e499f7f37afa5bb6abad8693979e59f48a62c6d7d0",
    "metrics.json": "8b1ba897a45c3b8e229cb23a4ef65e0d1a843ba1acda4b777bc3344829aba86b",
    "operations.json": "923948b1070033e10cb509dff9cbf4e613ec249ca9dc3aa978c95a64b7f29813",
    "screens.json": "23a61d3811e6f8b02c80366ff392ffe24467259056317351f544bd7335462aca",
    "vocabulary.json": "1dce10b07c872e290cccaf3635cac43a0d9ef87469f093ccbf6604885dc22fd3",
    "words.json": "f6d4a08079f071562e6f5122953aa5b0f744885eb6ecc8ec1634c4ebe89b79ec",
}


def digest_problems(files: dict[str, bytes], pinned: dict[str, str]) -> list[str]:
    out = [f"{name}: not pinned" for name in files if name not in pinned]
    out += [f"{name}: pinned but missing" for name in pinned if name not in files]
    out += [
        f"{name}: digest {hashlib.sha256(raw).hexdigest()[:12]} is not the pinned {pinned[name][:12]}"
        for name, raw in files.items()
        if name in pinned and hashlib.sha256(raw).hexdigest() != pinned[name]
    ]
    return out


def test_the_japanese_entries_are_the_pinned_ones() -> None:
    """The Japanese files are byte for byte what they were (a digest, so the check survives a commit)."""
    files = {p.name: p.read_bytes() for p in sorted(ENTRIES.glob("*.json"))}
    assert digest_problems(files, JAPANESE_DIGESTS) == []


def test_the_digest_check_finds_an_edit_an_addition_and_a_removal() -> None:
    files = {p.name: p.read_bytes() for p in sorted(ENTRIES.glob("*.json"))}
    edited = {**files, "words.json": files["words.json"].replace(b"running", b"runnin", 1)}
    assert any("words.json: digest" in p for p in digest_problems(edited, JAPANESE_DIGESTS))
    assert digest_problems({**files, "extra.json": b"{}"}, JAPANESE_DIGESTS) == ["extra.json: not pinned"]
    without = {k: v for k, v in files.items() if k != "fields.json"}
    assert digest_problems(without, JAPANESE_DIGESTS) == ["fields.json: pinned but missing"]


def test_an_english_entry_describes_and_never_decides() -> None:
    bad = [
        p
        for entries in english_files().values()
        for key, entry in entries.items()
        for p in description_problems(key, entry)
    ]
    assert bad == [], "\n".join(bad[:20])


def test_an_english_entry_has_no_markup_and_no_address() -> None:
    for path in sorted(EN.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        assert not re.search(r"<[a-zA-Z/]|https?://|javascript:", raw), (
            f"{path.name}: markup or a URL in the glossary"
        )


def test_the_english_term_is_shared_with_the_japanese_entry_and_the_source_is_not_repeated() -> None:
    ja, en = japanese_files(), english_files()
    for name, entries in en.items():
        for key, entry in entries.items():
            assert "source" not in entry, f"{key} repeats the source"
            assert entry["term"] == ja[name][key]["term"], key


# --------------------------------------------------------------------------- the checks find each fault


def good_entry() -> dict[str, Any]:
    return {
        "term": "Overview",
        "meaning": "A screen.",
        "reading": "Each value has a state.",
        "caution": "It is a copy.",
    }


def test_the_parity_check_finds_a_missing_and_an_extra_key() -> None:
    ja = {"a.b": {}, "a.c": {}}
    assert parity_problems(ja, {"a.b": {}, "a.c": {}}) == []
    assert parity_problems(ja, {"a.b": {}}) == ["missing in English: a.c"]
    assert parity_problems(ja, {"a.b": {}, "a.c": {}, "a.d": {}}) == ["only in English: a.d"]


@pytest.mark.parametrize(
    ("label", "mutate", "expected"),
    [
        ("an empty meaning", lambda e: e.update(meaning="  "), "meaning is empty"),
        ("a missing caution", lambda e: e.pop("caution"), "the fields are"),
        ("a repeated source", lambda e: e.update(source={"doc": "x", "heading": "y"}), "the fields are"),
        ("a changed term", lambda e: e.update(term="Overview page"), "is not the Japanese one"),
    ],
)
def test_the_shape_check_finds_each_fault(label: str, mutate: Any, expected: str) -> None:
    entry = good_entry()
    mutate(entry)
    found = entry_problems("screen.overview", entry, {"term": "Overview"})
    assert found and expected in found[0], (label, found)
    assert entry_problems("screen.overview", good_entry(), {"term": "Overview"}) == []


def test_the_shape_check_asks_an_operation_for_its_four_facts() -> None:
    entry = good_entry()
    japanese = {"term": "Overview", "operation": {}}
    assert any(
        "exactly happens, who, undo and audit" in p
        for p in entry_problems("operation.x", {**entry, "operation": {"happens": "a"}}, japanese)
    )
    assert entry_problems("operation.x", entry, japanese)  # an operation with no facts at all
    full = {k: "a sentence of some length" for k in OPERATION_FACTS}
    assert entry_problems("operation.x", {**entry, "operation": full}, japanese) == []
    assert any(
        "too short" in p
        for p in entry_problems("operation.x", {**entry, "operation": {**full, "undo": "no"}}, japanese)
    )


def test_the_japanese_check_finds_kana_kanji_and_full_width_forms() -> None:
    for text in ("かな", "カナ", "漢字", "full（width）", "a、b"):
        assert japanese_in({**good_entry(), "meaning": text}), text
    assert japanese_in(good_entry()) == []


@pytest.mark.parametrize(
    "text",
    [
        "The model is automatically retrained when it drifts.",
        "This is a guarantee.",
        "Use this value in production.",
        "This is certainly the reason.",
        "You should deploy the candidate.",
        "The drop is caused by a new season.",
        "The candidate gives a pass.",
        "Anyone can log in with a password.",
        "The operation is protected.",
        "The console issues the permit.",
        "Labels can be corrected or assigned here.",
        "The console runs an acceptance evaluation.",
        "It resumes a stopped job.",
        # the cases a reviewer found that a sentence-wide exemption let through
        "Deploy only when the value is good.",
        "It is caused by drift, not by noise.",
        "The model passed the evaluation, so it is ready to deploy.",
        "The candidate failed the evaluation.",
        "Recommended: retrain.",
        "It's the cause of the drop.",
        "Nothing is wrong, so deploy it.",
    ],
)
def test_the_description_check_refuses_a_judgement(text: str) -> None:
    assert description_problems("x.y", {**good_entry(), "caution": text}), text


def test_the_description_check_allows_denials_and_the_verdict_words_in_their_own_entries() -> None:
    entry = {
        **good_entry(),
        "caution": "Not a decision to deploy. There is no login. It is not protected or approved.",
    }
    assert description_problems("x.y", entry) == []
    for denial in (
        "It does not decide anything.",
        "This is not a basis to deploy, retrain or promote.",
        "No advice is given; it does not say whether deployment is allowed.",
        "It is not caused by anything we know of.",
        "It does not mean that the candidate passed the evaluation.",
    ):
        assert description_problems("x.y", {**good_entry(), "caution": denial}) == [], denial
    verdict = {**good_entry(), "meaning": "The judgement of an evaluation is pass."}
    assert description_problems("word.pass", verdict) == []
    assert description_problems("word.running", verdict) != []


# --------------------------------------------------------------------------- the Y13 source checks still pass


def test_the_y13_checks_of_the_sources_still_pass() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "tests/unit/test_y13_glossary_sources.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-1000:]
    assert re.search(r"\d+ passed", result.stdout), result.stdout[-500:]
