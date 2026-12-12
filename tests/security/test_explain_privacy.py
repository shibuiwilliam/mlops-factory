"""E02-S5: explanations never store or echo raw SMS texts, words, images or customer histories (ADR-0044).

Reports are built and attached on private copies of the M3 fixture projects (`testing.m3`); every file
the attachment writes is scanned. The scan is structural (review of E02): every key must be a field of
the document's schema, and every string must be one of what the explainer itself can put there -- a
digest, an identifier from the explainer's code or the candidate's manifest/contract, a unit name, the
unit set's own rule text, the fixed limitations, or generated text whose words all come from the
explainer's message templates (string literals of its code, docstrings excluded) and the unit names.
So any word of the data is found, whether or not the explainer's source happens to contain it
elsewhere. Positive controls plant data into real documents and check that the scan reports them.
Assertion messages carry document paths and counts only, never the data that is looked for; pytest's
assertion rewriting is switched off for this module (PYTEST_DONT_REWRITE), so a failing assertion never
prints the values it compared.
"""

from __future__ import annotations

import ast
import base64
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import BaseModel

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.explain import privacy
from mlops_factory.explain.cases import nlp as nl
from mlops_factory.explain.cases import vision as vi
from mlops_factory.explain.contracts import LIMITATIONS, ExplanationReport, LocalExplanation, UnitReference
from mlops_factory.explain.registry import spec_for
from mlops_factory.explain.report import explain_candidate, explain_local
from mlops_factory.explain.scoring import BudgetExceeded, ExplanationError
from mlops_factory.explain.units import UnitError, references_of, request_digest
from mlops_factory.interfaces.cases import RECO_FALLBACKS, output_fields
from mlops_factory.interfaces.predictor import InvalidInput
from mlops_factory.lineage.docs import DocStore
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import m3

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
EXPLAIN_SRC = SRC / "explain"
PNG_B64 = "iVBORw0KGgo"  # base64 of the PNG signature
LETTERS = re.compile(r"[^\W\d_]+")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
CLOCK = re.compile(r"^\d\d:\d\d:\d\d$")  # an aggregate reference (fraud's median time of day)
QUOTED = re.compile(r"'([^']*)'")


# ----------------------------------------------------------------------------- the explainer's vocabulary


def _literals(files: Iterable[Path]) -> set[str]:
    """Every string literal of the files except docstrings (f-string parts included)."""
    out: set[str] = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
                and node.body
            ):
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docs.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                out.add(node.value)
    return out


def words_of(strings: Iterable[str]) -> set[str]:
    return {w.casefold() for s in strings for w in LETTERS.findall(s)}


EXPLAIN_FILES = sorted(EXPLAIN_SRC.rglob("*.py"))
BOOTSTRAP = SRC / "evaluation" / "bootstrap.py"
IDENTIFIERS = _literals([*EXPLAIN_FILES, BOOTSTRAP]) | set(RECO_FALLBACKS)
# generated report texts (check details, reasons, warnings, interval reasons) come from these templates
REPORT_TEMPLATES = words_of(_literals([EXPLAIN_SRC / "checks.py", EXPLAIN_SRC / "contracts.py", BOOTSTRAP]))
# local-explanation notes and error texts come from the explainer's (and the trusted builders') messages
MESSAGE_TEMPLATES = words_of(_literals([*EXPLAIN_FILES, BOOTSTRAP, SRC / "evaluation" / "builders.py"]))


def schema_keys(model: type[BaseModel]) -> set[str]:
    schema = model.model_json_schema()
    keys: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            keys.update(node.get("properties", {}))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return keys


@dataclass
class Allowed:
    """What the explainer itself may write into one document."""

    units: set[str]
    rules: set[str]
    identifiers: set[str]
    keys: set[str]
    templates: set[str]
    items: set[str] = field(default_factory=set)
    ids_in_use: set[str] = field(default_factory=set)
    """Identifiers of this document's candidate and contract (model id, case, metric, fallback names)."""

    def words(self) -> set[str]:
        """The words generated text may contain besides quoted unit names and numbers."""
        return self.templates | words_of(self.ids_in_use)

    def text_ok(self, text: str) -> bool:
        rest = QUOTED.sub(lambda m: " " if m.group(1) in self.units else m.group(0), text)
        return words_of([rest]) <= self.words()


TEXT_FIELDS = {"detail", "reason", "reasons", "warnings", "notes", "truncation_note"}
ID_FIELDS = {
    "schema_version", "case", "model_id", "unit_set", "profile", "status", "split", "name", "version",
    "direction", "method", "basis", "fallback", "reference_fallback", "names", "ci_method", "explained",
}  # fmt: skip


def violations(doc: Any, allow: Allowed, path: str = "") -> list[str]:
    """Paths (never values) of the keys and strings the explainer cannot have written itself."""
    out: list[str] = []
    last = path.rsplit(".", 1)[-1].removesuffix("[]")
    if isinstance(doc, dict):
        for k, v in doc.items():
            if not (k in allow.keys or (last in ("params", "value") and k in allow.identifiers)):
                out.append(f"{path}.<key>")
            out += violations(v, allow, f"{path}.{k}")
    elif isinstance(doc, list):
        if len(doc) >= 16 and all(isinstance(v, int | float) and not isinstance(v, bool) for v in doc):
            out.append(f"{path}: a list of {len(doc)} numbers")
        for v in doc:
            out += violations(v, allow, f"{path}[]")
    elif isinstance(doc, str):
        ok = (
            DIGEST.fullmatch(doc) is not None
            or (last in ID_FIELDS and doc in allow.identifiers | allow.ids_in_use)
            or (last in ("unit", "fallback_units") and doc in allow.units)
            or (last == "rule" and doc in allow.rules)
            or (last == "value" and CLOCK.fullmatch(doc) is not None)
            or (last == "limitations" and doc in LIMITATIONS)
            or (last == "item" and doc in allow.items)
            or (last in TEXT_FIELDS and allow.text_ok(doc))
        )
        if not ok:
            out.append(path)
    return out


def report_allow(
    report: ExplanationReport, references: Iterable[UnitReference], manifest_ids: set[str]
) -> Allowed:
    refs = list(references)
    fallback = set(report.fallback.names) if report.fallback is not None else set()
    return Allowed(
        units={r.unit for r in refs},
        rules={r.rule for r in refs},
        identifiers=IDENTIFIERS,
        keys=schema_keys(ExplanationReport),
        templates=REPORT_TEMPLATES,
        ids_in_use=manifest_ids | {report.metric.name, report.case, report.unit_set} | fallback,
    )


def local_allow(
    loc: LocalExplanation, references: Iterable[UnitReference], items: Iterable[str] = ()
) -> Allowed:
    refs = list(references)
    return Allowed(
        units={r.unit for r in refs},
        rules={r.rule for r in refs},
        identifiers=IDENTIFIERS,
        keys=schema_keys(LocalExplanation),
        templates=MESSAGE_TEMPLATES,
        items=set(items),
        # the explained output is one of the case's declared output fields (`score_3`, `spam_score`, ...)
        ids_in_use={loc.model_id, loc.case, loc.unit_set, *output_fields(loc.case)},
    )


# ----------------------------------------------------------------------------- projects and documents


@pytest.fixture(scope="session")
def project(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], m3.Trained]:
    built: dict[str, m3.Trained] = {}

    def get(case: str) -> m3.Trained:
        if case not in built:
            built[case] = m3.shared_trained(tmp_path_factory, case)
        return built[case]

    return get


def files_of(root: Path) -> dict[Path, float]:
    return {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def attach(t: m3.Trained, which: str, dest: Path) -> tuple[m3.Trained, ExplanationReport, list[Any]]:
    """Build + attach a report on a private copy; returns the documents the attachment wrote."""
    copy = m3.copy_project(t, dest)
    before = files_of(copy.root / ".factory")
    report, att = explain_candidate(copy.paths, copy.baseline if which == "baseline" else copy.comparison)
    after = files_of(copy.root / ".factory")
    written = sorted(p for p, m in after.items() if before.get(p) != m)
    stores = (copy.paths.reports, copy.root / ".factory" / "lineage")
    assert att.lineage_doc and att.path in written and len(written) == 2  # the report file, the lineage doc
    assert all(any(p.is_relative_to(s) for s in stores) for p in written), "a write outside the stores"
    return copy, report, [json.loads(p.read_text(encoding="utf-8")) for p in written]


def context_of(copy: m3.Trained, case: str, which: str) -> Any:
    digest = copy.baseline if which == "baseline" else copy.comparison
    manifest = DocStore.for_paths(copy.paths).get(digest, CandidateManifest)
    return spec_for(case), spec_for(case).context(copy.paths, manifest), manifest


def nlp_texts(paths: FactoryPaths) -> tuple[list[str], list[str]]:
    frames = [pd.read_parquet(m3.split_file(paths, "nlp_demo", f"{s}.parquet")) for s in ("train", "dev")]
    frame = pd.concat(frames, ignore_index=True)
    return frame["text"].tolist(), frame["dup_group"].astype(str).tolist()


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def planted(doc: dict[str, Any], where: str, value: Any) -> dict[str, Any]:
    """A deep copy of a report document with `value` put at a place a leak could take."""
    out: dict[str, Any] = json.loads(json.dumps(doc))
    if where == "detail":
        out["checks"][0]["detail"] += f" {value}"
    elif where == "reason":
        out["reasons"].append(value)
    elif where == "rule":
        out["unit_references"][0]["rule"] = value
    elif where == "unit":
        out["importance"][0]["unit"] = value
    elif where == "key":
        out["sample"][value] = 1
    elif where == "reference":
        out["unit_references"][0]["value"] = value
    return out


# ----------------------------------------------------------------------------- E02-S5


def test_reports_and_records_hold_no_raw_text_images_or_histories(
    project: Callable[[str], m3.Trained], tmp_path: Path
) -> None:
    # nlp: the stored report and lineage document hold nothing but the explainer's own strings
    t = project("nlp_demo")
    texts, _groups = nlp_texts(t.paths)
    copy, report, docs = attach(t, "baseline", tmp_path / "nlp_demo")
    spec, ctx, manifest = context_of(copy, "nlp_demo", "baseline")
    allow = report_allow(report, ctx.units.references(), {manifest.model_id})
    assert [violations(d, allow) for d in docs] == [[], []]
    # positive controls: every data word the templates do not also use is found, wherever it is planted
    data_words = words_of(texts)
    foreign = sorted(data_words - allow.words())
    assert len(foreign) > 100 and {"free", "call", "entry"} <= set(foreign), "positive controls"
    long_text = next(x for x in texts if len(x) >= 12)
    customer = "c0035"
    png = bd.vision_request(m3.split_images(project("vision_demo").paths, "dev")[1][0])["image_png"]
    cases = [
        ("detail", "free"),
        ("detail", "Call"),
        ("reason", long_text),
        ("rule", "entry"),
        ("unit", customer),
        ("key", customer),
        ("reference", png),
        ("reference", list(range(28))),
    ]
    found = [violations(planted(docs[0], where, value), allow) for where, value in cases]
    assert [len(v) for v in found] == [1] * len(cases)
    caught = sum(1 for w in foreign if violations(planted(docs[0], "detail", w), allow))
    assert caught == len(foreign)  # every one of the data words outside the templates
    shared = sorted(data_words & allow.words())  # words a template also writes (e.g. "the", "of")
    assert len(shared) < len(foreign) / 2

    # nlp local explanation (returned to the caller only): positional units, request digest, no word
    record = {"text": texts[-1]}
    loc = explain_local(copy.paths, copy.baseline, [record])[0]
    local = json.loads(loc.model_dump_json())
    assert violations(local, local_allow(loc, references_of(ctx.local_units, record))) == []
    assert loc.input == request_digest(record) and all(
        re.fullmatch(r"word_\d\d", c.unit) for c in loc.contributions
    )

    # vision: no PNG, pixel or image id in the stored documents nor in a local explanation
    t = project("vision_demo")
    copy, report, docs = attach(t, "baseline", tmp_path / "vision_demo")
    spec, ctx, manifest = context_of(copy, "vision_demo", "baseline")
    allow = report_allow(report, ctx.units.references(), {manifest.model_id})
    assert [violations(d, allow) for d in docs] == [[], []]
    assert PNG_B64 not in json.dumps(docs)
    _ids, images = m3.split_images(copy.paths, "dev")
    loc = explain_local(copy.paths, copy.baseline, [bd.vision_request(images[0])])[0]
    assert violations(json.loads(loc.model_dump_json()), local_allow(loc, ctx.units.references())) == []

    # recommendation: no customer, invoice or item code in the stored documents; the local explanation
    # names baskets by position and lists the candidate's recommended items (its output) only
    t = project("recommendation_demo")
    copy, report, docs = attach(t, "comparison", tmp_path / "recommendation_demo")
    spec, ctx, manifest = context_of(copy, "recommendation_demo", "comparison")
    allow = report_allow(report, ctx.units.references(), {manifest.model_id})
    assert [violations(d, allow) for d in docs] == [[], []]
    reco = ctx.requests[0]
    loc = explain_local(copy.paths, copy.comparison, [reco])[0]
    assert loc.items is not None
    items = {e.item for e in loc.items}
    allow = local_allow(loc, references_of(ctx.local_units, reco), items)
    assert violations(json.loads(loc.model_dump_json()), allow) == []
    history = {str(reco["customer_id"])} | {x["invoice_no"] for x in reco["history"]}
    assert not history & set(strings(json.loads(loc.model_dump_json())))

    # fraud: no customer, terminal or transaction id
    t = project("fraud_demo")
    copy, report, docs = attach(t, "comparison", tmp_path / "fraud_demo")
    fspec, fctx, manifest = context_of(copy, "fraud_demo", "comparison")
    allow = report_allow(report, fctx.units.references(), {manifest.model_id})
    assert [violations(d, allow) for d in docs] == [[], []]
    loc = explain_local(copy.paths, copy.comparison, [fctx.requests[0]])[0]
    assert violations(json.loads(loc.model_dump_json()), local_allow(loc, fctx.units.references())) == []

    # error texts: field names, counts and the explainer's own message words only, never the value
    secret = "zqxsecretword"
    nlp_copy = m3.copy_project(project("nlp_demo"), tmp_path / "errors")
    nlp_spec, nlp_ctx, _ = context_of(nlp_copy, "nlp_demo", "baseline")
    ours: list[BaseException] = []
    for bad in ({"text": f"{secret}\x00"}, {"text": 7}, {"text": secret, secret: 1}):
        with pytest.raises(ExplanationError) as exc:
            nlp_spec.request(nlp_ctx, bad)
        ours.append(exc.value)
    with pytest.raises(BudgetExceeded) as budget:
        explain_local(nlp_copy.paths, nlp_copy.baseline, [{"text": " ".join([secret] * 70)}])
    ours.append(budget.value)
    with pytest.raises(UnitError) as unit:
        nl.WordUnits().units({"txt": secret})
    ours.append(unit.value)
    for bad_png in (f"{secret}==", base64.b64encode(b"\x89PNG\r\n\x1a\n" + secret.encode()).decode("ascii")):
        with pytest.raises(ExplanationError) as exc:
            vi.decode_png(bad_png)
        ours.append(exc.value)
    with pytest.raises(ExplanationError) as exc:
        spec.request(
            ctx, {**reco, "history": [{**reco["history"][0], "stock_code": 5, "invoice_no": secret}]}
        )
    ours.append(exc.value)
    with pytest.raises(ExplanationError) as exc:
        fspec.request(fctx, {**fctx.requests[0], "customer_id": 12, "terminal_id": secret})
    ours.append(exc.value)
    for shown in ([secret], ["07700900007"]):
        with pytest.raises(privacy.PrivacyError) as exc:
            privacy.require_k_anonymous(shown, ["a " + secret], ["g1"])
        ours.append(exc.value)
    assert len(ours) == 11, "error cases"
    unexplained = [i for i, e in enumerate(ours) if not words_of([str(e)]) <= MESSAGE_TEMPLATES]
    assert unexplained == [] and sum(secret in str(e) for e in ours) == 0
    # positive control: a data word in an error text is found
    assert not words_of(["refused: free entry"]) <= MESSAGE_TEMPLATES
    # the candidate's own input check (agent side, before the explainer) does not echo either
    with pytest.raises(InvalidInput) as invalid:
        explain_local(nlp_copy.paths, nlp_copy.baseline, [{"text": secret, "extra": secret}])
    assert secret not in str(invalid.value)


def test_global_words_are_k_anonymous(project: Callable[[str], m3.Trained], tmp_path: Path) -> None:
    # the global nlp units are token classes: the report holds no word of the data at all
    t = project("nlp_demo")
    texts, _groups = nlp_texts(t.paths)
    train = pd.read_parquet(m3.split_file(t.paths, "nlp_demo", "train.parquet"))
    copy, report, docs = attach(t, "comparison", tmp_path / "nlp_demo")
    _spec, ctx, manifest = context_of(copy, "nlp_demo", "comparison")
    assert [u.unit for u in report.importance] == list(nl.CLASSES) == [r.unit for r in report.unit_references]
    assert [
        violations(d, report_allow(report, ctx.units.references(), {manifest.model_id})) for d in docs
    ] == [
        [],
        [],
    ]
    readable = [
        *(r.rule for r in report.unit_references),
        *(c.detail for c in report.checks),
        *report.reasons,
        *report.warnings,
    ]
    shown = words_of(readable)
    # every word shown is a word of the explainer's templates or of the unit set's own rules
    rules = words_of(r.rule for r in ctx.units.references()) | words_of(nl.CLASSES)
    outside = shown - (REPORT_TEMPLATES | rules | words_of([manifest.model_id, report.metric.name]))
    assert not outside, f"{len(outside)} words of the report are not the explainer's"
    data_keys = {privacy.word_key(w) for t in texts for w in privacy.words(t)}
    allowed = set(
        privacy.k_anonymous_words(data_keys, train["text"].tolist(), train["dup_group"].astype(str).tolist())
    )
    assert len(data_keys - allowed) > 100 and allowed  # the rule withholds most fixture words
    assert not [s for s in strings(docs) if s in set(texts)]

    # the k-anonymity rule on crafted texts: distinct duplicate groups, digits masked, case folded
    crafted: list[str] = []
    crafted_groups: list[str] = []
    for g in range(25):
        crafted += [f"FREE prize {g}", f"free entry call 0800{g:04d}"]  # two texts of one group
        crafted_groups += [f"g{g}", f"g{g}"]
    for g in range(20):
        crafted.append(f"winner txt WIN{1000 + g} call 0770090{g:04d}")  # 20 different phone numbers
        crafted_groups.append(f"h{g}")
    for g in range(19):
        crafted.append(f"rare{g % 1} word")
        crafted_groups.append(f"r{g}")
    crafted += ["rare0 word"] * 5  # five more texts, all in one group: still 19 groups
    crafted_groups += ["r0"] * 5
    counts = privacy.group_counts(crafted, crafted_groups)
    assert counts["free"] == 25 and counts["win####"] == 20 and counts["rare#"] == 19
    assert counts["########"] == 25 and counts["###########"] == 20 and counts["prize"] == 25
    got = privacy.k_anonymous_words(["FREE", "Win2024", "rare7", "unseen", "WIN"], crafted, crafted_groups)
    assert got == ["free", "win####"]  # the masked forms: what may be shown
    privacy.require_k_anonymous(["free", "win####", "###########"], crafted, crafted_groups)
    # a word shown unmasked is refused, even when its masked form is common (review of E02)
    for unmasked in (["07700900007"], ["WIN9999"], ["free", "Win####"], ["FREE"]):
        with pytest.raises(
            privacy.PrivacyError, match=r"^1 words of a global output are not in their masked"
        ):
            privacy.require_k_anonymous(unmasked, crafted, crafted_groups)
    with pytest.raises(privacy.PrivacyError, match=r"^1 words of a global output occur in fewer than 20"):
        privacy.require_k_anonymous(["free", "rare#"], crafted, crafted_groups)
    # k is at least 20: a caller cannot lower it (raising it is allowed)
    for k in (1, 19, 0):
        with pytest.raises(privacy.PrivacyError, match="k must be an integer of at least 20"):
            privacy.k_anonymous_words(["rare3"], crafted, crafted_groups, k=k)
        with pytest.raises(privacy.PrivacyError, match="k must be an integer of at least 20"):
            privacy.require_k_anonymous(["rare#"], crafted, crafted_groups, k=k)
    assert privacy.k_anonymous_words(["free", "WIN1"], crafted, crafted_groups, k=21) == ["free"]
    assert privacy.mask_digits("call ٣٤ now 12") == "call ## now ##"  # every decimal digit is masked
    assert privacy.word_key("WIN2024") == privacy.word_key("win1999") == "win####"
