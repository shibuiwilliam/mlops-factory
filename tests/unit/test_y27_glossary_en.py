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
* the Japanese entries are UNCHANGED: each entry has a pinned digest in the snapshot at the end of this
  file (this task adds English and does not edit Japanese; I09 replaced the per-file SHA-256 with the
  per-entry snapshot: the update command adds a new entry, a changed or removed one must be named with
  `--accept`);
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
# Any other edit of a Japanese entry is a decision of its own and must be named in the same change
# (since I09: `--accept` of the snapshot at the end of this file).
# I09 (ADR-0078 decision 5) replaced the eight per-file digests above with a per-ENTRY snapshot: a digest
# of each Japanese entry (its canonical JSON: the text and the source, not the layout of the file). A new
# entry (a new screen, a new metric) no longer forces a hand edit of a digest: the update command adds it.
# An existing entry that changed, or one that was removed, is refused by the check AND by the update
# command unless it is named with `--accept "<file> <key>"` (a rewording is a decision of its own, named in
# the change, as the history above records). The snapshot was first taken (I09) from files whose SHA-256
# equalled the eight pinned digests. Command:
#   uv run python tests/unit/test_y27_glossary_en.py --update-ja-snapshot [--accept "words.json word.x"]
UPDATE_COMMAND = "uv run python tests/unit/test_y27_glossary_en.py --update-ja-snapshot"
# the markers of the generated block, matched at the start of a line (so these definitions do not match)
BLOCK_BEGIN = re.compile(r"^# @generated ja-snapshot begin\b.*$", re.M)
BLOCK_END = re.compile(r"^# @generated ja-snapshot end$", re.M)
DIGEST_CHARS = 16  # 64 bits: finds an unintended edit (the check is not a defence against a forger)


def entry_digest(entry: Any) -> str:
    """The digest of one entry: its canonical JSON (sorted keys, no spaces): any change of a text counts."""
    raw = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:DIGEST_CHARS]


def snapshot_of(files: dict[str, dict[str, Any]]) -> dict[str, str]:
    """`"<file> <key>"` -> the digest of the entry, for every entry of every Japanese file."""
    return {
        f"{name} {key}": entry_digest(entry)
        for name, entries in files.items()
        for key, entry in entries.items()
    }


CHANGED = "the Japanese entry changed (an unnamed rewording)"
REMOVED = "the Japanese entry was removed"
NEW = "a new entry is not in the snapshot"


def snapshot_problems(current: dict[str, str], pinned: dict[str, str]) -> list[str]:
    """Why the Japanese entries are not the snapshot: an entry changed, removed, or not yet in it."""
    out = [f"{k}: {CHANGED}" for k in pinned if k in current and current[k] != pinned[k]]
    out += [f"{k}: {REMOVED}" for k in pinned if k not in current]
    out += [f"{k}: {NEW} (run `{UPDATE_COMMAND}`)" for k in current if k not in pinned]
    return out


def updated_snapshot(current: dict[str, str], pinned: dict[str, str], accept: set[str]) -> dict[str, str]:
    """The new snapshot: new entries are added; a changed or removed entry must be named in `accept`."""
    problems = snapshot_problems(current, pinned)
    refused = [p for p in problems if NEW not in p and p.split(":")[0] not in accept]
    if refused:
        raise ValueError("refused (name each with --accept): " + "; ".join(refused))
    unknown = sorted(accept - {p.split(":")[0] for p in problems})
    if unknown:
        raise ValueError(f"--accept names no changed or removed entry: {unknown}")
    return dict(sorted(current.items()))


def _block(source: str) -> tuple[int, int]:
    begin, end = list(BLOCK_BEGIN.finditer(source)), list(BLOCK_END.finditer(source))
    if len(begin) != 1 or len(end) != 1 or begin[0].end() > end[0].start():
        raise ValueError("the ja-snapshot block is missing or repeated")
    return begin[0].start(), end[0].end()


def pinned_snapshot(source: str) -> dict[str, str]:
    """The snapshot of the generated block of this file's text."""
    start, end = _block(source)
    return dict(re.findall(r'^\s*"([^"\n]+)": "([0-9a-f]+)",$', source[start:end], re.M))


def render_snapshot(snapshot: dict[str, str]) -> str:
    lines = [
        f"# @generated ja-snapshot begin (update: {UPDATE_COMMAND})",
        "JAPANESE_SNAPSHOT: dict[str, str] = {",
    ]
    lines += [f'    "{k}": "{v}",' for k, v in sorted(snapshot.items())]
    lines += ["}", "# @generated ja-snapshot end"]
    return "\n".join(lines)


def replace_snapshot(source: str, snapshot: dict[str, str]) -> str:
    start, end = _block(source)
    return source[:start] + render_snapshot(snapshot) + source[end:]


def japanese_raw() -> dict[str, dict[str, Any]]:
    return {p.name: load(p) for p in sorted(ENTRIES.glob("*.json"))}


def test_the_japanese_entries_are_the_snapshot() -> None:
    """Every Japanese entry is the one in the snapshot: none was reworded, removed or added unrecorded."""
    assert pinned_snapshot(Path(__file__).read_text(encoding="utf-8")) == JAPANESE_SNAPSHOT
    assert len(JAPANESE_SNAPSHOT) > 500, "every entry is in the snapshot, not a sample"
    assert snapshot_problems(snapshot_of(japanese_raw()), JAPANESE_SNAPSHOT) == []


def _with(files: dict[str, dict[str, Any]], name: str, key: str, entry: Any) -> dict[str, dict[str, Any]]:
    entries = {k: v for k, v in files[name].items() if k != key}
    if entry is not None:
        entries[key] = entry
    return {**files, name: entries}


def test_the_snapshot_check_finds_an_edit_a_removal_and_an_addition() -> None:
    files = japanese_raw()
    pinned = snapshot_of(files)
    key = next(iter(files["words.json"]))
    entry = files["words.json"][key]
    edited = _with(files, "words.json", key, {**entry, "meaning": entry["meaning"].replace("。", "", 1)})
    assert snapshot_problems(snapshot_of(edited), pinned) == [f"words.json {key}: {CHANGED}"]
    removed = _with(files, "words.json", key, None)
    assert snapshot_problems(snapshot_of(removed), pinned) == [f"words.json {key}: {REMOVED}"]
    added = {**files, "extra.json": {"word.extra": {"term": "x"}}}
    assert [p.split(":")[0] for p in snapshot_problems(snapshot_of(added), pinned)] == [
        "extra.json word.extra"
    ]
    # a change of the source is a change too; the order of the entries in the file is not
    sourced = _with(files, "words.json", key, {**entry, "source": {}})
    assert snapshot_problems(snapshot_of(sourced), pinned) == [f"words.json {key}: {CHANGED}"]
    reordered = {**files, "words.json": dict(reversed(list(files["words.json"].items())))}
    assert snapshot_problems(snapshot_of(reordered), pinned) == []


def test_the_update_adds_new_entries_and_refuses_an_unnamed_rewording() -> None:
    files = japanese_raw()
    pinned = snapshot_of(files)
    key = next(iter(files["words.json"]))
    added = snapshot_of({**files, "extra.json": {"word.extra": {"term": "x"}}})
    assert updated_snapshot(added, pinned, set()) == dict(sorted(added.items()))
    edited = snapshot_of(_with(files, "words.json", key, {"term": "x"}))
    with pytest.raises(ValueError, match="refused"):
        updated_snapshot(edited, pinned, set())
    accepted = updated_snapshot(edited, pinned, {f"words.json {key}"})
    assert accepted[f"words.json {key}"] == edited[f"words.json {key}"] != pinned[f"words.json {key}"]
    removed = snapshot_of(_with(files, "words.json", key, None))
    with pytest.raises(ValueError, match="refused"):
        updated_snapshot(removed, pinned, set())
    assert f"words.json {key}" not in updated_snapshot(removed, pinned, {f"words.json {key}"})
    with pytest.raises(ValueError, match="names no changed"):
        updated_snapshot(pinned, pinned, {f"words.json {key}"})
    # the rendered block reads back as the same snapshot, and is replaced in place
    source = "a\n" + render_snapshot({"x.json k": "00"}) + "\nb\n"
    assert pinned_snapshot(replace_snapshot(source, pinned)) == pinned
    assert replace_snapshot(source, pinned).startswith("a\n") and replace_snapshot(source, pinned).endswith(
        "\nb\n"
    )
    with pytest.raises(ValueError, match="missing"):
        pinned_snapshot("no block")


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


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="update the snapshot of the Japanese glossary entries")
    parser.add_argument("--update-ja-snapshot", action="store_true", required=True)
    parser.add_argument("--accept", action="append", default=[], help='"<file> <key>" of a changed entry')
    args = parser.parse_args(argv)
    path = Path(__file__)
    source = path.read_text(encoding="utf-8")
    try:
        snapshot = updated_snapshot(snapshot_of(japanese_raw()), pinned_snapshot(source), set(args.accept))
    except ValueError as exc:
        print(f"test_y27_glossary_en: {exc}", file=sys.stderr)
        return 1
    path.write_text(replace_snapshot(source, snapshot), encoding="utf-8")
    print(f"test_y27_glossary_en: the snapshot holds {len(snapshot)} entries")
    return 0


# The snapshot of the Japanese entries: GENERATED, do not edit by hand (run the update command above).
# @generated ja-snapshot begin (update: uv run python tests/unit/test_y27_glossary_en.py --update-ja-snapshot)
JAPANESE_SNAPSHOT: dict[str, str] = {
    "concepts.json concept.ab_experiment": "9eebff15bb0ef6f1",
    "concepts.json concept.activity_recent": "20638b68521b9b45",
    "concepts.json concept.activity_series": "a7487785616371f8",
    "concepts.json concept.activity_sources": "bcc8ae5b33913910",
    "concepts.json concept.async_job": "558412fa8cdb8ecf",
    "concepts.json concept.batch_job": "ad974323a1e969f0",
    "concepts.json concept.budget": "8146f174271aa70a",
    "concepts.json concept.cancel": "eebec12fbec9205c",
    "concepts.json concept.candidate": "569d721653a0c69b",
    "concepts.json concept.candidate_dev_metrics": "adda508509a02125",
    "concepts.json concept.case": "4cc6a504a4d6c8e8",
    "concepts.json concept.case_run_records": "be87fe4e183f5173",
    "concepts.json concept.chart_async_status": "166ef2b206f9f3f3",
    "concepts.json concept.chart_budget_meter": "5639118afff3e12b",
    "concepts.json concept.chart_cases_candidates": "171360e4d28cc710",
    "concepts.json concept.chart_drift_evidence": "15240823ee4ddfbd",
    "concepts.json concept.chart_inference_groups": "49b073e60456cac2",
    "concepts.json concept.chart_inference_latency": "7178d63c33435545",
    "concepts.json concept.chart_job_states": "c0d08b936055bc5d",
    "concepts.json concept.chart_lineage": "13476594ebd955eb",
    "concepts.json concept.chart_loop_counters": "9c0e144f93775e17",
    "concepts.json concept.chart_loop_timeline": "2fdd65362b8f7859",
    "concepts.json concept.chart_release_timeline": "caf11e7c25899ffd",
    "concepts.json concept.chart_route": "07a98f079393e9d0",
    "concepts.json concept.chart_stage_flow": "b43e497a2adb3731",
    "concepts.json concept.chart_trial_trend": "1101a992785a59c7",
    "concepts.json concept.data_manifests": "6ae8dfe9aec0c270",
    "concepts.json concept.deploy_rollback": "0620e0eeda7127db",
    "concepts.json concept.drift": "501fe5cadb2cc833",
    "concepts.json concept.evaluation_acceptance_values": "577a7ca029f88da1",
    "concepts.json concept.evaluation_intakes": "96205e030340c2fd",
    "concepts.json concept.evaluation_metrics": "ece95b8f2fc1729b",
    "concepts.json concept.evaluation_reports": "c177c9612f704cd8",
    "concepts.json concept.evaluation_slices": "adf73f582ed2642c",
    "concepts.json concept.feedback": "4c8f5631b5b1fd1c",
    "concepts.json concept.freshness": "bcfebdc67e8ccd99",
    "concepts.json concept.glossary_lookup": "af648f61f5734d19",
    "concepts.json concept.inference_aggregates": "e830c72381cd89bc",
    "concepts.json concept.inference_explanations": "94607fed057e82d8",
    "concepts.json concept.inference_groups": "d00e0a034c9a8d8c",
    "concepts.json concept.inference_job_results": "cf54dfcd17e3ee35",
    "concepts.json concept.info_chip": "89b6521211f2d9b9",
    "concepts.json concept.job": "222f07500bd334e7",
    "concepts.json concept.job_queue": "2b7e70df7b042f20",
    "concepts.json concept.job_store": "7a8edd122d3d2f64",
    "concepts.json concept.kill_switch": "148169554eb36de7",
    "concepts.json concept.kill_switch_read_now": "48ec2243de524096",
    "concepts.json concept.last_operation": "3e13de68301ebb57",
    "concepts.json concept.latest_runs": "c78d0774bab7051c",
    "concepts.json concept.ledger_jobs": "96da4cb73e846bbe",
    "concepts.json concept.local_model_cards": "2697477bd83682b2",
    "concepts.json concept.loop": "82516f3c9718a915",
    "concepts.json concept.loop_proposal": "26775606c9cbbb49",
    "concepts.json concept.loop_start": "132afa16435f0e74",
    "concepts.json concept.operating_actor": "617ee3df4bb18386",
    "concepts.json concept.operations_bar": "ea2fafa198887a34",
    "concepts.json concept.optimistic_dev_value": "8d9f11813faca72a",
    "concepts.json concept.overview_state": "6f3d7bb25f32a2d5",
    "concepts.json concept.permit": "fe0a72fa983bb5ec",
    "concepts.json concept.queue_aggregates": "d2709d3fa1bb4d06",
    "concepts.json concept.quick_classes": "e51e484641046f66",
    "concepts.json concept.quick_commands": "85a24763d6ab6373",
    "concepts.json concept.quick_comparison": "2fb817063e2e8af0",
    "concepts.json concept.quick_events": "d4800dd0ce4565e6",
    "concepts.json concept.quick_importance": "10bf469fd5339788",
    "concepts.json concept.quick_model": "23275ae8c31e0bfd",
    "concepts.json concept.quick_run": "88e53fd3978657d7",
    "concepts.json concept.quick_search": "873c40a951264b75",
    "concepts.json concept.quick_split": "ee9a48cbb2306244",
    "concepts.json concept.quick_steps": "95ce7d99b78f6e46",
    "concepts.json concept.quick_warnings": "b7552fa377738240",
    "concepts.json concept.refused_row": "e34d6ce8566383b1",
    "concepts.json concept.related_resources": "66562a14a1022970",
    "concepts.json concept.release_operations_in_progress": "b978bf9499b5e2d8",
    "concepts.json concept.release_record": "df9b2435737f9eb3",
    "concepts.json concept.release_timeline": "f8383aed17f8c87e",
    "concepts.json concept.report_cards": "5cb6b7fd14c5da12",
    "concepts.json concept.request_budget": "32909a085399db11",
    "concepts.json concept.requests": "4cda73a7bb9efb19",
    "concepts.json concept.review_queue": "9a4548425e125e07",
    "concepts.json concept.routes": "50bb6b50f4ca5e11",
    "concepts.json concept.running_processes": "e175348e6aefe097",
    "concepts.json concept.scope_detail": "f69c0847ee3a8c1c",
    "concepts.json concept.scope_filtered": "7d40c653ea063392",
    "concepts.json concept.scope_global": "e6ae242a611b3d70",
    "concepts.json concept.scope_ignored": "34ae90a1051a27f3",
    "concepts.json concept.scope_mismatch": "7a270da5f6e62893",
    "concepts.json concept.scope_partial": "cbca014d7e5ab0f9",
    "concepts.json concept.scope_unapplied": "791e96858003c455",
    "concepts.json concept.scope_whole_read": "d1dbc028bac6f8b6",
    "concepts.json concept.search": "f439f9ea9f71b905",
    "concepts.json concept.sources": "78d9dd22badfd710",
    "concepts.json concept.start_banner": "b33aa1b9749397da",
    "concepts.json concept.start_formats": "a9bb80d40d5289d1",
    "concepts.json concept.start_operating": "6cb68226b478c501",
    "concepts.json concept.start_scope": "78fbf4c54e8c928b",
    "concepts.json concept.start_screen_map": "51ba9c5ac323f9e0",
    "concepts.json concept.start_walkthrough": "041c4b502f45d854",
    "concepts.json concept.temporal_server": "271ef8608928b3e7",
    "concepts.json concept.tracking_experiments": "15d23907d6712785",
    "concepts.json concept.tracking_hidden": "b87810427cc35529",
    "concepts.json concept.tracking_metrics": "ed364f5af8dc9937",
    "concepts.json concept.tracking_params": "b3773ee270f9b390",
    "concepts.json concept.tracking_registry": "e1ceec4a32fb1d69",
    "concepts.json concept.tracking_runs": "a89b40baf1a78f9e",
    "concepts.json concept.tracking_store": "bc277c79be02282f",
    "concepts.json concept.tracking_tags": "a61cd3691fef2777",
    "concepts.json concept.unfiltered_aggregates": "4e5f7f7adccd2bbd",
    "concepts.json concept.unfiltered_baseline_model": "f96225aaebdc45c6",
    "concepts.json concept.unfiltered_candidate_scan": "5b12000995a076cf",
    "concepts.json concept.unfiltered_contracts": "9de5a9801dac7883",
    "concepts.json concept.unfiltered_model": "15d76ddc9f60a72f",
    "concepts.json concept.unfiltered_temporal": "fc7abf960b327eb1",
    "concepts.json concept.unfiltered_unattributed_candidates": "cb93a2c8f661591c",
    "concepts.json concept.unreadable": "96d4dd40bef9acc6",
    "concepts.json concept.workflow": "c1b76bbe613cc418",
    "concepts.json control.case_filter": "cb72ef421e6b33e7",
    "concepts.json control.glossary_search": "080d238373441071",
    "concepts.json control.kind_filter": "a60a8adbc3798136",
    "concepts.json control.model": "c7a736c4f2e69cde",
    "concepts.json control.paging": "764fc91c93604076",
    "concepts.json control.project": "d67a814cde337407",
    "concepts.json control.state_filter": "013eba8b135dc49f",
    "concepts.json control.status_filter": "9b33699c20e7b115",
    "dimensions.json dimension.alias_state": "e8d7e65ed74c5ef7",
    "dimensions.json dimension.approved_by": "69bc8672cc09e46e",
    "dimensions.json dimension.arm": "6567c57221f547b8",
    "dimensions.json dimension.cancel_requested": "b0c37ccec8c93b73",
    "dimensions.json dimension.candidate": "65e6bfac2b8f2efa",
    "dimensions.json dimension.case": "489562b5ff8af044",
    "dimensions.json dimension.config_status": "0868acce797ed5b3",
    "dimensions.json dimension.coverage_policy": "1aa879651387dd81",
    "dimensions.json dimension.created_at": "e7745f44bfdc0a4f",
    "dimensions.json dimension.current": "e86b9ece1a523709",
    "dimensions.json dimension.dimension": "f65b63f533c2a38e",
    "dimensions.json dimension.effect": "e9150b2c5edf5db9",
    "dimensions.json dimension.ended_at": "b6af0e8d9539e848",
    "dimensions.json dimension.evaluation_report": "7a06f9a77dff20ae",
    "dimensions.json dimension.evidence": "fdb1f5af6bed7b22",
    "dimensions.json dimension.experiment_id": "1a716cd3a4f607eb",
    "dimensions.json dimension.expires_at": "9e7477563d1e42d8",
    "dimensions.json dimension.failed": "30cbb9f51787c5b7",
    "dimensions.json dimension.failure_class": "39ad1713df1660f5",
    "dimensions.json dimension.family": "67b9a0a758f65872",
    "dimensions.json dimension.from_release": "6135cd5c310feed2",
    "dimensions.json dimension.heartbeat_at": "6271aa0dc1bea383",
    "dimensions.json dimension.incident": "80812cbc1cf7882d",
    "dimensions.json dimension.issued_at": "370f0b42c8d225a9",
    "dimensions.json dimension.job_id": "28e59674618fbcf4",
    "dimensions.json dimension.kind": "86267b17ef0511b2",
    "dimensions.json dimension.last_changed_at": "e4bffcac9336789d",
    "dimensions.json dimension.last_changed_by": "17b23a34da22ac4d",
    "dimensions.json dimension.layer": "a485821bed030179",
    "dimensions.json dimension.limit_source": "2752452c8eebb6ff",
    "dimensions.json dimension.loop": "bbaeba11850afdc1",
    "dimensions.json dimension.metric": "e3eb47be7464bc52",
    "dimensions.json dimension.name": "302582c6945ad8a9",
    "dimensions.json dimension.online": "5265395d1fd7fe54",
    "dimensions.json dimension.op_id": "8836c0a0159aa09f",
    "dimensions.json dimension.operation": "376b951c8e1ef5ff",
    "dimensions.json dimension.permit_digest": "3f09319c657384ee",
    "dimensions.json dimension.permit_id": "a0921f37658c35d4",
    "dimensions.json dimension.plan_digest": "b3e68e5aec848307",
    "dimensions.json dimension.plan_version": "dd79d0fdbefc1e03",
    "dimensions.json dimension.provenance": "dc78ff8f1b7271e8",
    "dimensions.json dimension.recorded_at": "c7317b0c6bc3a6aa",
    "dimensions.json dimension.registered_at": "c1bb5357f8560ea1",
    "dimensions.json dimension.release_id": "f6c6374d40af8cea",
    "dimensions.json dimension.revoked_at": "ca3b09ddd72ccc31",
    "dimensions.json dimension.role": "d554598ae6331825",
    "dimensions.json dimension.run_state": "48ca0e3ca4536a11",
    "dimensions.json dimension.scope": "01fc57954c569c33",
    "dimensions.json dimension.set_by": "adda2ec5b52715b3",
    "dimensions.json dimension.signal": "cc1feec7e7c99185",
    "dimensions.json dimension.started_at": "0441e16c19c27f4b",
    "dimensions.json dimension.state": "7d07fc8ede8eac66",
    "dimensions.json dimension.status": "35e2a4e538f70389",
    "dimensions.json dimension.stop_kind": "d6e6b11568b59b55",
    "dimensions.json dimension.stopped_at": "5c5a8bb28b6aa3c6",
    "dimensions.json dimension.stream": "28dfbd07d2ec674d",
    "dimensions.json dimension.target": "1d8ff2f0f9d83886",
    "dimensions.json dimension.to_release": "8e7eb27821daf58c",
    "dimensions.json dimension.to_state": "5d1929e600133882",
    "dimensions.json dimension.updated_at": "463d98c40f1ce3f7",
    "dimensions.json dimension.upstream": "bfdd6ffcfa514771",
    "dimensions.json dimension.used_at": "475684b651e9593a",
    "dimensions.json dimension.used_by_release": "663b7f858a0e21e1",
    "dimensions.json dimension.watermark": "9b18778027e91b9c",
    "dimensions.json dimension.window_end": "0737ef1f9732409a",
    "dimensions.json dimension.written_at": "65e0bed8e6b140fc",
    "fields.json field.activity_cut": "0990e7f186828d00",
    "fields.json field.activity_kind": "5ad05b761da6263c",
    "fields.json field.activity_listed": "2be2070fb0f5ccd4",
    "fields.json field.activity_run": "ae443a3a80bd871d",
    "fields.json field.activity_source": "3de3d1067f6e152d",
    "fields.json field.activity_source_state": "49a4c7ed344df7e7",
    "fields.json field.activity_state": "9c7b8371fabf3c4f",
    "fields.json field.activity_time": "987b6e8d5f2076e8",
    "fields.json field.activity_unreadable_rows": "f1a0582b1e7d2dc7",
    "fields.json field.adopted_chain": "bc5793de5eb1af8e",
    "fields.json field.at": "57a6db82daf96853",
    "fields.json field.cache_key": "f642f3dc912f4ab0",
    "fields.json field.card_candidate": "da052a99f5acfab2",
    "fields.json field.card_file_facts": "0bd12e533b41d1ac",
    "fields.json field.card_file_place": "835168fd3a50740b",
    "fields.json field.card_model": "6baa20283594b92b",
    "fields.json field.card_sections": "05afab71ea8f1eb9",
    "fields.json field.card_state": "a1e0e72ce4fb9c01",
    "fields.json field.card_title": "46fe31324ff1db5c",
    "fields.json field.case": "9ab950b566bb492f",
    "fields.json field.case_and_model": "5930aaa65e39f1f6",
    "fields.json field.client_chosen_key": "7ac50ab0b80d9aff",
    "fields.json field.contract": "80d82e69928ee5bc",
    "fields.json field.decision": "bd8bee808a8539a7",
    "fields.json field.digest": "1d4251e3fa3688e3",
    "fields.json field.dimensions": "0fa7c8d138bdb25c",
    "fields.json field.evaluation_admitted": "419ff99c7209d584",
    "fields.json field.evaluation_attempts": "05a124c1b8c2c1bd",
    "fields.json field.evaluation_baseline": "1c78d20e44e91e55",
    "fields.json field.evaluation_ci_method": "c0f25abccdebeb50",
    "fields.json field.evaluation_contract": "57ee35a6ee947713",
    "fields.json field.evaluation_contract_version": "55d2b2408c3c8242",
    "fields.json field.evaluation_data_manifest": "7cd3a18ea7364af5",
    "fields.json field.evaluation_estimate": "5774f263f25fa8b8",
    "fields.json field.evaluation_evaluator": "3c9a0df5b15a1258",
    "fields.json field.evaluation_holdout_seq": "d6094a2b09650bdd",
    "fields.json field.evaluation_intake": "e458f5a2cd1f222f",
    "fields.json field.evaluation_intake_state": "3c67c01f10a3a203",
    "fields.json field.evaluation_integrity": "ef6ebcec3273f7c0",
    "fields.json field.evaluation_ledger_match": "c4c0187a0f9248f6",
    "fields.json field.evaluation_lower": "1ace850d976767fb",
    "fields.json field.evaluation_metric": "7504841cb6598534",
    "fields.json field.evaluation_primary_metric": "2e98a4e5bb00d641",
    "fields.json field.evaluation_reason_codes": "46d67346057737f2",
    "fields.json field.evaluation_refusal": "c748531cf955505f",
    "fields.json field.evaluation_report": "06de69b077901d81",
    "fields.json field.evaluation_request_seq": "da237b4e0b0dae02",
    "fields.json field.evaluation_role": "acb7aeb2affc5aa7",
    "fields.json field.evaluation_sample_count": "8bb825fe289a8e70",
    "fields.json field.evaluation_slice": "71f26f4274185767",
    "fields.json field.evaluation_upper": "7aa63f57150880ef",
    "fields.json field.evaluation_verdict": "92d584a04b387276",
    "fields.json field.expected_revision": "60c6f6c5f1e99d69",
    "fields.json field.inference_attribution": "376140d798e18e9f",
    "fields.json field.inference_candidate": "ae795db67ce86007",
    "fields.json field.inference_failures": "44c27c27b41248d5",
    "fields.json field.inference_group": "8d13add322f0b005",
    "fields.json field.inference_job_status": "a411b67da3131863",
    "fields.json field.inference_job_store": "622a845513c4ff34",
    "fields.json field.inference_latency": "0d41b05980e9cfe9",
    "fields.json field.inference_online": "1735a671f1f5fe68",
    "fields.json field.inference_reports": "e308170957a72545",
    "fields.json field.inference_responses": "da7a50d84389f3ad",
    "fields.json field.inference_serving": "cbeabd00fad1cb94",
    "fields.json field.integrity": "a9322fe8add05f46",
    "fields.json field.item_id": "02c97edc3e5c0902",
    "fields.json field.job_id": "47238e468bd8101f",
    "fields.json field.job_kind": "e0e0a91877e01bb2",
    "fields.json field.jobs_handled": "e43dfec4c4fb6294",
    "fields.json field.kill_switch_state": "fdefa86883db3363",
    "fields.json field.last_recorded_state": "b4f3d02dd399f818",
    "fields.json field.local_card_directory": "74a27656a63e627a",
    "fields.json field.local_card_files": "3527e1c335797b53",
    "fields.json field.local_card_not_listed": "ce4cf048f514e8b6",
    "fields.json field.local_card_other_files": "1b1805651f4077dd",
    "fields.json field.loop_attempts": "e17bc5198fccca11",
    "fields.json field.loop_best_trial": "46f15fdd4c75fad6",
    "fields.json field.loop_claim": "6c96af53ca562e7e",
    "fields.json field.loop_expected": "3f463847389fb80f",
    "fields.json field.loop_failure": "c979076fff6e2c90",
    "fields.json field.loop_outcome": "94fdf2882dc5c91d",
    "fields.json field.loop_primary_metric": "63f6c189071eb6d5",
    "fields.json field.loop_progress": "a3a666871b38c112",
    "fields.json field.loop_proposer": "747fc2fe0c3f8bda",
    "fields.json field.loop_refusal": "70991ac46ef5d7cb",
    "fields.json field.loop_scope_paths": "30ac341c76bc9262",
    "fields.json field.loop_sentence": "8a4d357f3f167634",
    "fields.json field.loop_sentence_length": "71eef0a13b97ca52",
    "fields.json field.loop_sentence_marker": "4aa0cb5a01bc07cc",
    "fields.json field.loop_setting": "719125d9959a250a",
    "fields.json field.loop_trial": "eb89844c8601fb87",
    "fields.json field.loop_verdict": "aa8e97ff3cbe605e",
    "fields.json field.manifest_asset": "7353dabfca66899c",
    "fields.json field.manifest_counts": "a9a5958873e64276",
    "fields.json field.manifest_digests": "614b2888a3197137",
    "fields.json field.manifest_files": "deaad2a40361cfce",
    "fields.json field.manifest_license": "15e0e9424ba2634a",
    "fields.json field.manifest_origin": "26269d9180a9c37b",
    "fields.json field.manifest_source": "9d5fe2bf5a07c30a",
    "fields.json field.manifest_state": "84ef77e48044108b",
    "fields.json field.manifest_times": "6468c4295fc92d50",
    "fields.json field.marks": "019c0f0f02b2a25d",
    "fields.json field.model_id": "e0473abe5db4a72d",
    "fields.json field.operations_state": "3e783bc893711ede",
    "fields.json field.parameter": "cb0567c35f0ba715",
    "fields.json field.parameters": "d670b5e3238e3502",
    "fields.json field.permit_id": "fa7b18dfbb728b46",
    "fields.json field.points_drawn": "3b1dd895105cf72c",
    "fields.json field.present": "a1953932ade02aed",
    "fields.json field.proposal_range": "fdd4b5ae839c5cc3",
    "fields.json field.quick_attempt": "e13884bab24f1883",
    "fields.json field.quick_class_counts": "34ce8e7b90396252",
    "fields.json field.quick_column": "11d1aa6fd00ebbb4",
    "fields.json field.quick_command": "137407d5f9924299",
    "fields.json field.quick_counts": "e16a0e70cd378844",
    "fields.json field.quick_difference": "c89eded2b7bce432",
    "fields.json field.quick_digest": "fabd524c05b9f927",
    "fields.json field.quick_event_kind": "8a6af73ac1a4523e",
    "fields.json field.quick_event_values": "6aa711f56d2bfa23",
    "fields.json field.quick_experiment": "89333550ceaa194d",
    "fields.json field.quick_family": "7c6c79d9a2686d87",
    "fields.json field.quick_importance_value": "5247d55e7285a994",
    "fields.json field.quick_interval": "5c4b2f1f42be7155",
    "fields.json field.quick_metric": "18df70e0ea822edb",
    "fields.json field.quick_profile": "76faf1e552e25bda",
    "fields.json field.quick_reason": "f11c40d809d1a990",
    "fields.json field.quick_report_path": "bfe540182dc7599c",
    "fields.json field.quick_run_id": "537249a500b65439",
    "fields.json field.quick_state": "401de963f5a38711",
    "fields.json field.quick_step": "8a4d2f478c21616a",
    "fields.json field.quick_strategy": "44c6170114c244a5",
    "fields.json field.quick_task": "f7febbe61ebd7537",
    "fields.json field.quick_test_value": "0d5324b56f3b4735",
    "fields.json field.quick_trials": "40064fc8d653d7e4",
    "fields.json field.quick_valid_value": "2ce38056ed1b40b5",
    "fields.json field.quick_verdict": "e4b2bf1f170147ae",
    "fields.json field.quick_warning_code": "c1b77ae0b61c27b4",
    "fields.json field.range_bounds": "717d3d4d2cfb154f",
    "fields.json field.range_kind": "fc2e7e4634fd107c",
    "fields.json field.reason": "3af0bf717cc9a4cb",
    "fields.json field.reason_text": "d9ea92025f452386",
    "fields.json field.registry": "49bd24475a2cd62e",
    "fields.json field.release_and_candidate": "5ce6feafa910e70c",
    "fields.json field.release_id": "5046c0abc71af7f2",
    "fields.json field.release_operations_active": "0c55d02c158a172a",
    "fields.json field.request_digest": "eead9a3148ffdae5",
    "fields.json field.request_id": "da953ab80e4d6123",
    "fields.json field.request_state": "46c6ea83658e4773",
    "fields.json field.result": "a8d991b827a8916a",
    "fields.json field.result_stored": "5de40085e39b9887",
    "fields.json field.review_decision": "473cb4ce0cab30b9",
    "fields.json field.review_reason_code": "958a73e4133f4c36",
    "fields.json field.role": "4e1705608a6c7829",
    "fields.json field.route_slot": "2d01a320de99b216",
    "fields.json field.row": "941929c14f20978b",
    "fields.json field.rows": "ceab3ef695473519",
    "fields.json field.run_profile": "e37d8559140b4cca",
    "fields.json field.run_step": "36efab8e5ad29637",
    "fields.json field.run_summary": "8b26c5f4fdf7d988",
    "fields.json field.sampler": "0d416568f8d7f844",
    "fields.json field.schema_version": "3b3c0f18ca2014e8",
    "fields.json field.source": "534a6f361789c40d",
    "fields.json field.source_kind": "01813e9e5eab104a",
    "fields.json field.stage": "39982f354a66af8f",
    "fields.json field.stage_jobs": "ba8dd45ceb89b708",
    "fields.json field.stages_ran": "4e22985a55242be3",
    "fields.json field.status": "be8fce17dbdad719",
    "fields.json field.status_basis": "862996487cfb14f8",
    "fields.json field.stop_reason": "dc02b16bd98cd490",
    "fields.json field.study_database": "04616e0259d4a104",
    "fields.json field.table_or_path": "3d130b64e96b7f54",
    "fields.json field.target": "886477fa4bc98b5b",
    "fields.json field.temporal_ui": "f2508e5221637970",
    "fields.json field.times": "3e42fe0d2bc343e6",
    "fields.json field.tracking_alias": "92b1171d5cdd1d4d",
    "fields.json field.tracking_experiment": "f6ab0104177a9165",
    "fields.json field.tracking_experiment_name": "c789dac844ec1c6e",
    "fields.json field.tracking_kind": "ecfa9de46d5e7272",
    "fields.json field.tracking_lifecycle": "0ec88a3938e3ca16",
    "fields.json field.tracking_metric_name": "8aa134fe02dccf11",
    "fields.json field.tracking_metric_value": "d15de3d6c5f37e36",
    "fields.json field.tracking_model": "4884825cbb060c8c",
    "fields.json field.tracking_name": "f7b8caddeee6c954",
    "fields.json field.tracking_point_count": "3666a4d05b4446de",
    "fields.json field.tracking_run": "d4624d4721b4aaf6",
    "fields.json field.tracking_run_count": "97bc32ff9fce99f3",
    "fields.json field.tracking_run_name": "4b93b20dcab8de5c",
    "fields.json field.tracking_run_state": "158513e66b2b0296",
    "fields.json field.tracking_setting": "b5b8e412c8963a7c",
    "fields.json field.tracking_stage": "a00e147853aaa09d",
    "fields.json field.tracking_step": "7ce3264d2588d2cb",
    "fields.json field.tracking_value_kind": "8148113d35ba5bab",
    "fields.json field.tracking_version": "26ac8c2bfa0a9e86",
    "fields.json field.tracking_version_state": "022b46d79e80fac6",
    "fields.json field.trained": "0af5f6bee388787b",
    "fields.json field.trial": "22121e4cc9c1d7ba",
    "fields.json field.values": "3d9a2c5f52c954e8",
    "fields.json field.workflow_experiments": "fdbca3d2a0b82326",
    "fields.json field.workflow_id": "9b4efccccdfd228b",
    "metrics.json metric.accuracy": "0e9f79b1f9590c57",
    "metrics.json metric.analysis_verdict": "88208c0b80cec818",
    "metrics.json metric.assignments": "85911f4c3489b257",
    "metrics.json metric.attempt": "48b2522401ca9b31",
    "metrics.json metric.attempts": "78c12475faf1545b",
    "metrics.json metric.attempts_without_router_record": "bb376cfab7bb4a38",
    "metrics.json metric.audit_estimate": "d35ae55622ee7c1c",
    "metrics.json metric.average_precision": "4f705cdcaf882a27",
    "metrics.json metric.backend_format": "ca4d61f5dcaaa1c5",
    "metrics.json metric.baseline_model": "150842d010b40cee",
    "metrics.json metric.best_dev_value": "b9fba871270ba628",
    "metrics.json metric.best_search_value": "0fcd3046cfa90aca",
    "metrics.json metric.best_value": "493794867bc7617c",
    "metrics.json metric.cache_hits": "3370193c2e186d27",
    "metrics.json metric.candidate_count": "5938e4431d88aad3",
    "metrics.json metric.candidate_model": "39ee42ad02e71716",
    "metrics.json metric.case_record_count": "3337507b9ec2690a",
    "metrics.json metric.catalog_coverage": "8c2607d617cba928",
    "metrics.json metric.chunk_count": "0c1cf28f259968ba",
    "metrics.json metric.claude_cost_held_usd": "0db9a185e7482a8b",
    "metrics.json metric.claude_cost_usd": "cf541e460a659588",
    "metrics.json metric.committed": "6a30fe8630a7fcd0",
    "metrics.json metric.committed_chunk_count": "d41e5b58642ce957",
    "metrics.json metric.comparison_model": "64ac9f453fea84fc",
    "metrics.json metric.concept_signal": "d57f8ba91581933c",
    "metrics.json metric.contract_digest": "89ac0c3005a3cef6",
    "metrics.json metric.contract_version": "c494489f7c6f7403",
    "metrics.json metric.coverage_due": "c6e08e42c6b0024d",
    "metrics.json metric.current_candidate": "2bc83fdc50019b6f",
    "metrics.json metric.db_trials": "97fe8dbaa7a29b55",
    "metrics.json metric.deleted_run_count": "c0c7b65d8e09c1b4",
    "metrics.json metric.dev_objective_value": "1cc3e82c0e916313",
    "metrics.json metric.difference": "350267c1c79b0734",
    "metrics.json metric.dummy_value": "8482346552336fa8",
    "metrics.json metric.error_rate": "7b10cc02347f8aa4",
    "metrics.json metric.escalations": "9381972a5961701c",
    "metrics.json metric.estimate": "7ee4c68134f8bb6a",
    "metrics.json metric.evaluation_isolation": "9b1cab6779a9242a",
    "metrics.json metric.evaluation_verdict": "4ac0730a56e18033",
    "metrics.json metric.events_in_export_files": "5a256c3ebe8de08e",
    "metrics.json metric.events_not_exported": "2b251ebf622482cf",
    "metrics.json metric.events_recorded": "cdb6a8985d7069ec",
    "metrics.json metric.exit_code": "3509a1ff2c460a0f",
    "metrics.json metric.expired": "3b80da30caaeb931",
    "metrics.json metric.explanation_reports": "6bff052d80fc4a4f",
    "metrics.json metric.explanation_status": "bc73c534295760e7",
    "metrics.json metric.export_high_water": "9bcf850ac7741e37",
    "metrics.json metric.exposures_not_shown": "9d99caca0a5d29a2",
    "metrics.json metric.exposures_shown": "d3eea0496abd1d07",
    "metrics.json metric.failed": "0263dd222a3a796a",
    "metrics.json metric.failed_row_count": "84425e4a4dc11444",
    "metrics.json metric.fallbacks": "d85434d9947e123e",
    "metrics.json metric.feature_count": "f356d229ac1d725f",
    "metrics.json metric.fixes": "d4d530ecb02cae04",
    "metrics.json metric.from_generation": "5341b30049555754",
    "metrics.json metric.grouped_attempts": "159df2de30305e24",
    "metrics.json metric.ham_false_positive_rate": "a8083cb5f86f6568",
    "metrics.json metric.held": "d528954244536a57",
    "metrics.json metric.hidden_metrics": "735822d2d1b40e12",
    "metrics.json metric.hidden_params": "bf4857bb5345b34e",
    "metrics.json metric.hidden_tags": "e38aad8f8a319fb9",
    "metrics.json metric.http_4xx": "22e972df0d91fc10",
    "metrics.json metric.http_504": "d7c5d76c88917a5a",
    "metrics.json metric.http_5xx": "0f8e6f63956be3e1",
    "metrics.json metric.http_5xx_rate": "ac6dd6fa30f07a87",
    "metrics.json metric.hypotheses": "93110576eb66c90a",
    "metrics.json metric.immature_cohorts": "193422d64329f2c5",
    "metrics.json metric.importance": "0ffa9f349c3f7c21",
    "metrics.json metric.improvement_cases": "4c25fed4195def01",
    "metrics.json metric.in_flight": "88a79f101261ad25",
    "metrics.json metric.incident_open": "aa51a0d5d0adc497",
    "metrics.json metric.incidents": "7fdde1b72b4c06d8",
    "metrics.json metric.incidents_open": "d7bbacddc265c526",
    "metrics.json metric.inference_backend": "9939657a5aeab90f",
    "metrics.json metric.inference_errors": "1fdc0851913201f2",
    "metrics.json metric.inference_latency_p50": "f0bc03010270997a",
    "metrics.json metric.inference_latency_p95": "f0c97979df96d616",
    "metrics.json metric.input_signal": "5a80c2d5a36552e8",
    "metrics.json metric.insufficient_cohorts": "2acc651ce055e380",
    "metrics.json metric.interval_high": "3ff8a584ca22ef2a",
    "metrics.json metric.interval_low": "d7be273e436f7280",
    "metrics.json metric.items": "7664a51d32c3a9ee",
    "metrics.json metric.iteration_count": "ae80d8fe912c7c2d",
    "metrics.json metric.job_count": "a43f684dcff6c05a",
    "metrics.json metric.jobs": "0c759eef30b18b3b",
    "metrics.json metric.kill_switch": "8f9f6ad65ec5f6cf",
    "metrics.json metric.label_prior_signal": "9086a95729d7a045",
    "metrics.json metric.labelled": "e946098de732bac5",
    "metrics.json metric.labels_not_arrived": "92a4d05cfcf2138b",
    "metrics.json metric.labels_unobserved": "02a58ca3f438133e",
    "metrics.json metric.last_changed_at": "afd72dba5ae88d65",
    "metrics.json metric.last_changed_by": "ea534150a0979f1a",
    "metrics.json metric.limit": "e7657ba8869cc824",
    "metrics.json metric.linear_value": "a191b03ad068f08c",
    "metrics.json metric.loop_adopt_threshold": "1ca9e0700d9e8468",
    "metrics.json metric.loop_delta": "31ca0f255c340ce2",
    "metrics.json metric.loop_delta_lower_bound": "09dc0816c9cecf75",
    "metrics.json metric.loop_delta_upper_bound": "e3a7c58a481c521e",
    "metrics.json metric.loop_dev_lower_bound": "ecd0aa54f6597e79",
    "metrics.json metric.loop_dev_row_count": "121e66419ff370ec",
    "metrics.json metric.loop_dev_upper_bound": "46e086f9c989b4a8",
    "metrics.json metric.loop_dev_value": "d4a3593bf89734ce",
    "metrics.json metric.loop_incumbent_value": "d743b2b29d649940",
    "metrics.json metric.lost": "d682a1d8ebea4608",
    "metrics.json metric.lower_bound": "5ce3b51f369a65b1",
    "metrics.json metric.macro_f1": "77fc328d55a9e47e",
    "metrics.json metric.mae": "dbc0b1ba2d318ab2",
    "metrics.json metric.mature_cohorts": "d262e475ecb49599",
    "metrics.json metric.metric_value": "b7259b3a6983f7b7",
    "metrics.json metric.min_effect": "f21ba4b0c4104b30",
    "metrics.json metric.mlflow_experiment_count": "f352822566795130",
    "metrics.json metric.model_card": "04a74ed0f0c54b2d",
    "metrics.json metric.ndcg_at_10": "eb34e0671a10d3c4",
    "metrics.json metric.newest_candidate": "c000ed0bbf686474",
    "metrics.json metric.not_listed_values": "85d6ecaedc6b4e97",
    "metrics.json metric.observations": "1cef069d7e31d6d6",
    "metrics.json metric.ok_responses": "3d765044651c82a2",
    "metrics.json metric.oldest_waiting": "1708868206f4c3ba",
    "metrics.json metric.online_explanation_requests": "a6d7fbd833d7f033",
    "metrics.json metric.online_explanations": "ed599016697c58c2",
    "metrics.json metric.online_files": "73e16b1a776f6de4",
    "metrics.json metric.online_files_unread": "2c8cfeb7ffea90ab",
    "metrics.json metric.online_truncated": "82a9ec209fd50ae2",
    "metrics.json metric.online_unreadable_lines": "4c356e2f241f14f2",
    "metrics.json metric.operational_signal": "6973213798b5f889",
    "metrics.json metric.operations_active": "65f48e456f763dab",
    "metrics.json metric.outcomes": "efeb58e66209ec7a",
    "metrics.json metric.peak_rss_mib": "d09cf3c23457ed77",
    "metrics.json metric.pending_effects": "881ba26bfb115393",
    "metrics.json metric.pid": "1c8e5ff8a26eb7da",
    "metrics.json metric.plan_version": "d91770e756bf2dd4",
    "metrics.json metric.point_count": "82e0ca1bba6505f7",
    "metrics.json metric.prediction_signal": "fa00b1c965c73d81",
    "metrics.json metric.predictions": "fad7303bb3266b26",
    "metrics.json metric.predictions_assigned": "d2002e7a71de16e1",
    "metrics.json metric.predictions_served": "f20f7c2cb852fd7b",
    "metrics.json metric.profile": "fbf5f12422223531",
    "metrics.json metric.quality": "3b81ad69f4953c8c",
    "metrics.json metric.quality_signal": "a101b07cf1fc1f86",
    "metrics.json metric.queue_wait_p50": "41edd61f91dadaae",
    "metrics.json metric.queue_wait_p95": "5a86ae27ab9ed854",
    "metrics.json metric.recall_at_10": "5b91f367b33df356",
    "metrics.json metric.recall_at_alert_rate": "399e813053a6efe1",
    "metrics.json metric.recall_at_daily_review_cap": "1b24644a9847dab8",
    "metrics.json metric.recent_quick_run_count": "2d057d367a898b07",
    "metrics.json metric.record_count": "5dc92d5921715254",
    "metrics.json metric.recorded_attempts": "e8b1b1d2e8148889",
    "metrics.json metric.recorded_jobs": "e6da32ac3aa4cdee",
    "metrics.json metric.recorded_run_count": "404e8c350b22da7c",
    "metrics.json metric.refused": "92f429c0ff48d9e2",
    "metrics.json metric.registry_model": "31efa0277321e11f",
    "metrics.json metric.registry_version": "37221e9dc47d851d",
    "metrics.json metric.rejected": "9181dc45d9d8b346",
    "metrics.json metric.remaining": "82ab863260c01b95",
    "metrics.json metric.reports": "f3a7f2c28d8a7be6",
    "metrics.json metric.requests": "935e2083cbd14fca",
    "metrics.json metric.reservations": "f03120c287b31784",
    "metrics.json metric.resolved": "087b7abf184ac2c0",
    "metrics.json metric.result_bytes": "26f128e1f4de57d3",
    "metrics.json metric.resumes": "d86cad0039aea2be",
    "metrics.json metric.rmse": "243fcbfc3aa4f6e9",
    "metrics.json metric.route_generation": "d7043237438c960a",
    "metrics.json metric.router_latency_p50": "dba0813af85188e7",
    "metrics.json metric.router_latency_p95": "496ac8acffc7fc75",
    "metrics.json metric.router_requests": "200d4446cb0a90d8",
    "metrics.json metric.row_count": "ece4af881e324ca0",
    "metrics.json metric.run_count": "b631e13bb36a4e93",
    "metrics.json metric.running": "b9464f7524bf3368",
    "metrics.json metric.running_count": "c42af1bc17c0598c",
    "metrics.json metric.running_total": "39f1da6a2b98fe76",
    "metrics.json metric.scanned": "4ef7ca4057581545",
    "metrics.json metric.search_count": "5b160991278230f4",
    "metrics.json metric.served_candidates": "6c7eabf9c2eb9830",
    "metrics.json metric.served_releases": "1d988b81c26bf66c",
    "metrics.json metric.set_by": "fd1941d32dc185d6",
    "metrics.json metric.since": "3513ddbfea1a30f2",
    "metrics.json metric.stagnation": "b4b6a42345391238",
    "metrics.json metric.studies": "bb16da77bd4a490e",
    "metrics.json metric.succeeded": "a12ba9250d4028eb",
    "metrics.json metric.summary_failed": "bf2d0e7c51ac2cba",
    "metrics.json metric.summary_items": "2eca1e0b24b27504",
    "metrics.json metric.summary_jobs": "a57bdb795b26ba24",
    "metrics.json metric.test_count": "3f74bf3c60cb33d5",
    "metrics.json metric.test_value": "dfa39ce6a1de47cd",
    "metrics.json metric.time_to_first_decision_p50": "93a432de84ce5171",
    "metrics.json metric.time_to_first_decision_p95": "fa52d631d1f46ba8",
    "metrics.json metric.timeouts": "3070c471377110f3",
    "metrics.json metric.to_generation": "a1d9ee6121d2ddcc",
    "metrics.json metric.total": "3569b535a75d43b6",
    "metrics.json metric.train_count": "a7a50c7a30003602",
    "metrics.json metric.training_runs": "fc2c3593f29828bc",
    "metrics.json metric.trial_count": "ded94a59f6d7b97c",
    "metrics.json metric.trials": "0b0d863e0fb3d5d2",
    "metrics.json metric.trials_completed": "30d7287c7409d60b",
    "metrics.json metric.trials_failed": "dd1d7d9526896eba",
    "metrics.json metric.trials_requested": "90ee8e7164f53314",
    "metrics.json metric.unassigned_attempts": "3b28b49ffa1a4b2d",
    "metrics.json metric.unassigned_jobs": "6c0256251dfb0146",
    "metrics.json metric.unattributed_records": "1283cc86952a7316",
    "metrics.json metric.unlisted_records": "0c5e41eff8e356ab",
    "metrics.json metric.unreadable_events": "08c815054a0c3ef0",
    "metrics.json metric.upper_bound": "fd5a4da3c794033a",
    "metrics.json metric.valid_count": "dd89d6f0514fc735",
    "metrics.json metric.valid_value": "266777f26ac1e122",
    "metrics.json metric.validity_s": "81459d7cd3a1019d",
    "metrics.json metric.verdict": "8a388a8859f98752",
    "metrics.json metric.version_count": "04b91020598c3f58",
    "metrics.json metric.waiting": "f6ec5b9a31bf02b8",
    "metrics.json metric.waiting_age_p50": "bf5832d8f1c05225",
    "metrics.json metric.waiting_age_p95": "695b78e6434df62a",
    "metrics.json metric.wall_seconds": "3c2622c5bb2f732a",
    "metrics.json metric.withheld_values": "97fd4fa11ad4c0f7",
    "operations.json operation.cancel_job": "41abc85df1944e4c",
    "operations.json operation.cancel_workflow": "6165fa3638803476",
    "operations.json operation.resume": "d3f99c03bac5a7fe",
    "operations.json operation.review_decide": "6ebd0bfbfb963de9",
    "operations.json operation.stop": "3c32f1dbee1e1273",
    "screens.json screen.activity": "6a450c6242c31ae5",
    "screens.json screen.candidate": "b0df229897f9eb39",
    "screens.json screen.case_detail": "74d3d1a53540dcb9",
    "screens.json screen.cases": "827a15323f44ff74",
    "screens.json screen.data_reports": "6fadaa80e7dd7a2e",
    "screens.json screen.development": "c7a4c1eba83b84fa",
    "screens.json screen.evaluation_detail": "dc1cf057e3983fb7",
    "screens.json screen.evaluations": "7064eb66637914a7",
    "screens.json screen.experiment_detail": "d5e647125985252f",
    "screens.json screen.getting_started": "6b38348e4ff73d89",
    "screens.json screen.inference": "66ae2ceecadb48b1",
    "screens.json screen.job_detail": "9acf319e0cc6e346",
    "screens.json screen.jobs": "15d623d322b443c4",
    "screens.json screen.ledger": "23cd6bd78224a2c4",
    "screens.json screen.loop_detail": "aa6f290201a40c41",
    "screens.json screen.models": "6e8263dec6d6fd1c",
    "screens.json screen.monitoring": "8fbd1338420867d3",
    "screens.json screen.operations": "bcbeb0daa5670716",
    "screens.json screen.overview": "3045ca821bdb165e",
    "screens.json screen.permit_detail": "f2ddc2a3a6f6e4bd",
    "screens.json screen.pipelines": "e39a2dd4991ee117",
    "screens.json screen.quick": "21e7b7620424a9b7",
    "screens.json screen.quick_detail": "41e89eaeb64db67a",
    "screens.json screen.release": "a7b841167dbce0c4",
    "screens.json screen.release_detail": "dee104ac0c758662",
    "screens.json screen.search": "2f28ebf285fda099",
    "screens.json screen.tracking": "efb872ae2a89b4ff",
    "screens.json screen.tracking_experiment": "06b5e1b29f6fb415",
    "screens.json screen.tracking_run": "a2e427f245653808",
    "screens.json screen.workflow_detail": "2d84800012372b91",
    "vocabulary.json family.budget": "a510c10ac8db32e5",
    "vocabulary.json family.experiment": "da68173299684d2b",
    "vocabulary.json family.human": "773f290404931885",
    "vocabulary.json family.ledger": "bd5a39c0bb73a52d",
    "vocabulary.json family.operational": "0876476bc66b4242",
    "vocabulary.json family.quality": "2f5692817eeffbde",
    "vocabulary.json family.release": "3bd04783e799e070",
    "vocabulary.json reason.immature": "9b95265190e8f6fc",
    "vocabulary.json reason.insufficient": "59c683cd68251a06",
    "vocabulary.json reason.integrity_mismatch": "073d0a5e543599be",
    "vocabulary.json reason.not_applicable": "f14e2d01eabbed3d",
    "vocabulary.json reason.not_arrived": "c5309b8150291773",
    "vocabulary.json reason.not_measured": "1713fec8c330f759",
    "vocabulary.json reason.not_recorded": "316022ad23dbc7c0",
    "vocabulary.json reason.unavailable": "64da5955a8d2f88c",
    "vocabulary.json reason.unknown": "61c8d777e6c41e77",
    "vocabulary.json reason.unreadable": "11a1a5fe765ca71a",
    "vocabulary.json section.budget": "2b61b2f48af4b5fb",
    "vocabulary.json section.drift": "c68703a4a07ad848",
    "vocabulary.json section.errors": "e613733fa29bfed3",
    "vocabulary.json section.experiments": "2b277d7da3f46450",
    "vocabulary.json section.jobs": "410c5c523d2e6364",
    "vocabulary.json section.labels": "b0255f47c3a120eb",
    "vocabulary.json section.latency": "ca3ce411f104a0c0",
    "vocabulary.json section.operations": "72166ceac78c6d0c",
    "vocabulary.json section.permits": "092bd6457df80982",
    "vocabulary.json section.processes": "cf4e3a3634c0f78f",
    "vocabulary.json section.quality": "9913f37bf5f2c537",
    "vocabulary.json section.queues": "276592364606b36c",
    "vocabulary.json section.records": "ca3f80606c674d38",
    "vocabulary.json section.releases": "e1dd2014fdb1b9b5",
    "vocabulary.json section.requests": "a9707eb565fe19e2",
    "vocabulary.json section.review": "f982febeacab4ae7",
    "vocabulary.json section.routes": "37d65a216657f88b",
    "vocabulary.json state.measured": "989a6eac2cbfdd72",
    "vocabulary.json state.not_measured": "8e5195fe92cb0d3a",
    "vocabulary.json state.refused": "92bde9dc59aae280",
    "words.json word.Contracted": "50940158547a351e",
    "words.json word.Deploying": "5d1277738bc403e2",
    "words.json word.Evaluating": "7064e6f29ad3b3e8",
    "words.json word.Exploring": "6115098fdc68ddf7",
    "words.json word.Frozen": "204a4bd178a4e46f",
    "words.json word.Inconclusive": "340f5cd4cd196d52",
    "words.json word.Operating": "86cb6fb7eceab58a",
    "words.json word.Rejected": "02d7edce90a49df3",
    "words.json word.Restored": "27943f6d58260997",
    "words.json word.Stopped": "1dd9658e2619b146",
    "words.json word.WaitingHuman": "b48beacede922c4b",
    "words.json word.abandoned": "f6fc91595d333f58",
    "words.json word.aborted": "fce5ca8875950c5f",
    "words.json word.absent": "585f38d695aabc0b",
    "words.json word.active": "80affe2522d37e45",
    "words.json word.admitted": "97026c603d4f848e",
    "words.json word.below_floor": "f10b1f4eb51403bf",
    "words.json word.better": "1d1c31155d6846db",
    "words.json word.cancelled": "b84458445d0c4049",
    "words.json word.checked": "555289c0165a54cd",
    "words.json word.checking": "9eba51760a060d4b",
    "words.json word.ci_too_wide": "8cf687e59bdb45f4",
    "words.json word.class_missing": "b98cec8ce699091a",
    "words.json word.clear": "cd0feab7f4c67242",
    "words.json word.comparing": "6f1e1a28bef1c21b",
    "words.json word.complete": "06824de7d69abdd2",
    "words.json word.completed": "646d8e61e41e31c2",
    "words.json word.current": "199293d13b061392",
    "words.json word.deleted": "54bc44de9d4ecb75",
    "words.json word.diff_checks": "b1e05ccf5928ce99",
    "words.json word.digest_mismatch": "bf1787dbec4bf04e",
    "words.json word.done": "74a30842c2b351b7",
    "words.json word.drift": "23399984825785a2",
    "words.json word.estimated": "792e7272eb865379",
    "words.json word.evidence_missing": "0981d48438e7acf1",
    "words.json word.expired": "1436323b41f261e1",
    "words.json word.extended": "96e1d9ad9099dfa9",
    "words.json word.fail": "d2b84a62601ca6ac",
    "words.json word.failed": "6c81299d982e496f",
    "words.json word.faithful": "1548658bf2c8921a",
    "words.json word.fast_checks": "9bd8f0f82a529cfc",
    "words.json word.finished": "edcfb8b29d84a9e9",
    "words.json word.fixing": "fce47dc87da1e0a2",
    "words.json word.floor_met": "22dfd55dbed94aaf",
    "words.json word.floor_uncertain": "19a0c4eb185c45ff",
    "words.json word.frozen": "843111621c389e3e",
    "words.json word.green_ready": "f2651cac58470182",
    "words.json word.halted": "7df114ed99d99822",
    "words.json word.hit": "4fffc0546a6719a1",
    "words.json word.holdout_reuse": "abcbb9d468e3ecae",
    "words.json word.implementing": "84d68f9405415518",
    "words.json word.improved": "f8761ec50e330ae7",
    "words.json word.inconclusive": "72dbac3d87cda61a",
    "words.json word.invalid": "a9be1a998b39d86f",
    "words.json word.isolated_vm": "1f27626bc1e059f1",
    "words.json word.isolation": "5afab514247d6477",
    "words.json word.json": "a220de16a0ceee2e",
    "words.json word.kept": "a859ba36c6055e15",
    "words.json word.killed": "50e12a1aa76e0913",
    "words.json word.legacy": "df948cef1836c7ec",
    "words.json word.lightgbm": "6d70040f65454e5d",
    "words.json word.lightgbm_text": "52f745ca9f64b6b5",
    "words.json word.lite": "272ff8717c508809",
    "words.json word.live": "9f7f4b552571a1dd",
    "words.json word.lost": "270617f9e80056fa",
    "words.json word.mechanism_checked": "12e2e709b86b2a7f",
    "words.json word.metric_undefined": "aa2713f4906d65d0",
    "words.json word.min_samples": "87186b97d823a5c0",
    "words.json word.missing": "f6cd286694fcd138",
    "words.json word.mixed": "18d1277caee53376",
    "words.json word.native_logical": "988f36bd6754669b",
    "words.json word.no_clear_difference": "13a60ad9f8bccf78",
    "words.json word.no_detectable_difference": "9be80be8d6de4ff9",
    "words.json word.no_drift": "083c7f3704ed3cc5",
    "words.json word.not_recorded": "f5b4d1af922aeb46",
    "words.json word.not_routed": "8eecd000b6a3f0b3",
    "words.json word.not_yet_valid": "b024c71f5c138ade",
    "words.json word.note": "938824d30fa80a28",
    "words.json word.npz": "5f32c3914beef193",
    "words.json word.numpy": "39be6cd783fba505",
    "words.json word.observing": "6c9fc309900d7c67",
    "words.json word.ok": "5c7c65e9d89f4074",
    "words.json word.onnx": "9f78c970be465077",
    "words.json word.onnxruntime": "8f93bd48c1baadcf",
    "words.json word.other": "f93afdae4352a403",
    "words.json word.pass": "6b167c381ef840c9",
    "words.json word.pending": "341643312397a37d",
    "words.json word.planned": "be055d8ed7bc143a",
    "words.json word.present": "ecccd3110b32c059",
    "words.json word.proposing": "6ac1ddf613a317f0",
    "words.json word.pruned": "3daf7db9909f936a",
    "words.json word.quality_failure": "f3e3d693c9ed1aaf",
    "words.json word.queued": "731268c889fcf32b",
    "words.json word.ran": "a1a1a82a0fc9585b",
    "words.json word.recomputed": "993cd760d4a7a694",
    "words.json word.recorded": "cbd2c748c15f8b53",
    "words.json word.refused": "048ef8f2ea6b51b1",
    "words.json word.regressed": "ddd869556f652aa1",
    "words.json word.reserved": "288e69a253566127",
    "words.json word.retained": "07f175175ee26167",
    "words.json word.revoked": "c9050f65bf3a0dc4",
    "words.json word.rolled_back": "ac3a020a2ab349ff",
    "words.json word.routed": "c36bbd9e0d4a1201",
    "words.json word.running": "8f9dd65a95f12257",
    "words.json word.safetensors": "d4f3e53b848d54b6",
    "words.json word.scenarios": "a963143c643a7c02",
    "words.json word.scheduled": "8d8bf7740abaa0b8",
    "words.json word.secondary_skipped": "c76e36c5620b8592",
    "words.json word.selected": "d4e4b77498d9c398",
    "words.json word.set": "13dee2271c03809c",
    "words.json word.shadowed": "a5c4539e27271f83",
    "words.json word.simulated": "63436e9c7d53f966",
    "words.json word.sklearn": "58120eb98e8c24d7",
    "words.json word.skops": "470a098c2f39a895",
    "words.json word.slice_inconclusive": "258e73fb08b22be1",
    "words.json word.slice_regression": "b6f3679994debd8e",
    "words.json word.slice_too_small": "3ae1c254e7db4472",
    "words.json word.slice_undefined": "2eb83595d5a4b064",
    "words.json word.stale": "192d36764456cf31",
    "words.json word.standard": "23016c0970e2d463",
    "words.json word.started": "f34078ac1ebe7049",
    "words.json word.stopped": "2628d8070acb6749",
    "words.json word.succeeded": "ddb0d48fe76e8047",
    "words.json word.switching": "cbe320c24f28e65e",
    "words.json word.test_hook": "0d30178c3d368c31",
    "words.json word.threshold_pending": "49fed567b3bbec12",
    "words.json word.tolerance_exceeded": "40c271ea248683eb",
    "words.json word.too_large": "478f74d6b6995f8d",
    "words.json word.torch": "7adc0ccd09658ff5",
    "words.json word.ubjson": "3fd43a6037306e41",
    "words.json word.unfaithful": "e75ecb3e8164019e",
    "words.json word.unfinished": "1430f5e1edcc653f",
    "words.json word.unknown": "b66c63cb6687b666",
    "words.json word.unreadable": "df7880305780af1a",
    "words.json word.used": "45c196828de90750",
    "words.json word.verified": "5025abfdc4fe0a8b",
    "words.json word.waiting_human": "69a372ed6f0c61a2",
    "words.json word.winner": "9ea80f127efc3c76",
    "words.json word.worse": "881962c06af5c752",
    "words.json word.xgboost": "b02031c8f2e84ea2",
}
# @generated ja-snapshot end


if __name__ == "__main__":
    sys.exit(main())
