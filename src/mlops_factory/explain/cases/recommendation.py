"""Explanation units of the recommendation case (E02, ADR-0044): the baskets of the customer's history.

A basket is one invoice of the history; baskets are ranked by recency (the position of the invoice's
last line in the history, latest = 1). Removing baskets keeps the request rules: R1 the remaining
lines keep their order and are all before `as_of`; R2 lines are never cleaned or altered; R3 an emptied
history leaves `customer_id` as it is (the candidate then uses its popularity fallback); R4 `country`
becomes the Country of the latest *remaining* line (the invoice's Country in the candidate's split;
null when no line remains). When the latest remaining line is the request's own latest line, the
request's `country` is that Country already (R4 of the builder). When the latest remaining invoice is not
in the split (a caller's own record), its Country is unknown: `country` is set to null, never to the
Country of a removed basket, and the local explanation says so in `notes`; permutation importance
refuses such a transplant (dev requests always have their invoices in the split).

- Global units (`recommendation-recency/1`, fixed, exact Shapley over 4 units): `latest_basket`
  (rank 1), `baskets_2_3`, `baskets_4_10`, `older_baskets` (rank > 10). A unit with no basket in a
  request changes nothing there (its contribution is 0).
- Local units (`recommendation-baskets/1`, per request): `basket_1` .. `basket_m`, the latest
  `m <= 10` baskets, each removed on its own (leave-one-basket-out ablations) and in Shapley coalitions;
  older baskets stay in every coalition (the explanation is marked truncated). A request without any
  line has the single unit `history` (nothing to remove).
- Explained score (anchored): the share of the request's own recommended items that are still
  recommended when units are removed (1.0 for the request itself). The local explanation also lists,
  for every recommended item, its rank and score without each basket (`items`), and says
  `basis: popularity` when the candidate used its popularity fallback (`unknown_customer`,
  `no_usable_history`).
- Metric (permutation importance): the primary metric (`recall_at_10`) of the ranked items against the
  items of each customer's first dev basket; CI = customer clusters. The randomization control returns
  pseudo-random sentinel items (unrelated to the model).

Dev requests: `evaluation.builders.recommendation_requests` (G04) over the digest-checked train and
dev lines of the candidate's split, one per customer (its first dev basket), `k` = 10.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd

from mlops_factory import caseids
from mlops_factory.canonical import canonical_bytes
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.bootstrap import ClusterSampler, Sampler
from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.evaluation.metrics import as_ranking_array
from mlops_factory.explain import data as dd
from mlops_factory.explain.cases import common as cm
from mlops_factory.explain.checks import fallback_detail
from mlops_factory.explain.contracts import ItemEffect, RankChange, UnitReference
from mlops_factory.explain.scoring import Evaluator, ExplanationError, ScoreFn
from mlops_factory.explain.shapley import Game
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, full
from mlops_factory.interfaces.cases import RECO_DEFAULT_K, RECO_FALLBACKS, RECO_MAX_HISTORY_LINES, RECO_MAX_K
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("recommendation_demo")
GLOBAL_SET = "recommendation-recency/1"
LOCAL_SET = "recommendation-baskets/1"
BUCKETS: tuple[str, ...] = ("latest_basket", "baskets_2_3", "baskets_4_10", "older_baskets")
MAX_LOCAL_BASKETS = 10
EMPTY_UNIT = "history"
FIELDS: tuple[str, ...] = ("customer_id", "country", "as_of", "k", "history")
LINE_FIELDS: tuple[str, ...] = ("invoice_no", "invoice_date", "stock_code", "quantity", "unit_price")
SPLIT = "data/splits/recommendation_demo"
EXPLAINED = "share of the request's recommended items still recommended"
SENTINEL = "~control-item-{:02d}"


def bucket_of(rank: int) -> int:
    if rank == 1:
        return 0
    if rank <= 3:
        return 1
    if rank <= MAX_LOCAL_BASKETS:
        return 2
    return 3


def basket_ranks(history: Sequence[Mapping[str, Any]]) -> list[int]:
    """Recency rank (1 = latest) of every line's basket: invoices ordered by their last line."""
    last: dict[str, int] = {}
    for i, line in enumerate(history):
        last[str(line["invoice_no"])] = i
    order = sorted(last, key=lambda inv: -last[inv])
    rank = {inv: r for r, inv in enumerate(order, start=1)}
    return [rank[str(line["invoice_no"])] for line in history]


def _check(request: Mapping[str, Any]) -> None:
    missing = [f for f in FIELDS if f not in request]
    if missing:
        raise UnitError(f"request lacks the unit fields {missing}")
    if not isinstance(request["history"], list):
        raise UnitError("history must be a list")


@dataclass(frozen=True)
class _Countries:
    """Country of every invoice of the candidate's split (R4 of the remaining history). In memory only:
    the unit definitions name the rule, never the table."""

    by_invoice: Mapping[str, str] = field(default_factory=dict)

    def remaining(self, request: Mapping[str, Any], kept: Sequence[int]) -> str | None:
        """R4 for the kept lines: null without lines; the request's own `country` when its latest line is
        kept; else the split's Country of the latest kept invoice, null when the split does not have it
        (never the Country of a removed basket)."""
        if not kept:
            return None
        history = request["history"]
        if kept[-1] == len(history) - 1:  # the request's own latest line: its country is R4's already
            value = request["country"]
            return None if value is None else str(value)
        return self.by_invoice.get(str(history[kept[-1]]["invoice_no"]))

    def unknown_baskets(self, request: Mapping[str, Any], latest: int) -> int:
        """How many of the baskets that can become the latest remaining one (ranks 2..latest+1) have an
        invoice the split does not know (their Country would be unknown)."""
        order: list[str] = []
        for line in reversed(request["history"]):
            if str(line["invoice_no"]) not in order:
                order.append(str(line["invoice_no"]))
        return sum(1 for inv in order[1 : latest + 1] if inv not in self.by_invoice)


def _without(countries: _Countries, request: Mapping[str, Any], keep_line: Sequence[bool]) -> dict[str, Any]:
    kept = [i for i, k in enumerate(keep_line) if k]
    history = request["history"]
    out = dict(request)
    out["history"] = [dict(history[i]) for i in kept]
    out["country"] = countries.remaining(request, kept)
    return out


@dataclass(frozen=True)
class RecencyUnits:
    """Fixed global units: baskets grouped by recency."""

    countries: _Countries

    @property
    def name(self) -> str:
        return GLOBAL_SET

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        _check(request)
        return BUCKETS

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        _check(request)
        if present == full(len(BUCKETS)):
            out = dict(request)
            out["history"] = [dict(line) for line in request["history"]]
            return out
        keep = [bool((present >> bucket_of(r)) & 1) for r in basket_ranks(request["history"])]
        return _without(self.countries, request, keep)

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        """The recipient's baskets of bucket `unit` replaced by the donor's, moved by the difference of
        the two `as_of` (so they keep their distance to the prediction time), then sorted by
        (invoice_date, invoice_no) and cut to the latest `RECO_MAX_HISTORY_LINES` lines (R1)."""
        _check(request)
        _check(donor)
        as_of = cm.micros(request["as_of"], "as_of")
        delta = as_of - cm.micros(donor["as_of"], "as_of")
        lines: list[tuple[int, str, int, int, dict[str, Any]]] = []
        for i, (line, r) in enumerate(zip(request["history"], basket_ranks(request["history"]), strict=True)):
            if bucket_of(r) != unit:
                lines.append((cm.micros(line["invoice_date"]), str(line["invoice_no"]), 0, i, dict(line)))
        for i, (line, r) in enumerate(zip(donor["history"], basket_ranks(donor["history"]), strict=True)):
            if bucket_of(r) == unit:
                t = cm.micros(line["invoice_date"]) + delta
                lines.append((t, str(line["invoice_no"]), 1, i, {**line, "invoice_date": cm.time_text(t)}))
        lines.sort(key=lambda x: x[:4])
        history = [x[4] for x in lines[-RECO_MAX_HISTORY_LINES:]]
        out = dict(request)
        out["history"] = history
        if history and str(history[-1]["invoice_no"]) not in self.countries.by_invoice:
            raise UnitError("the latest line of a transplanted history has no Country in the split; refused")
        out["country"] = None if not history else self.countries.by_invoice[str(history[-1]["invoice_no"])]
        return out

    def references(self) -> tuple[UnitReference, ...]:
        what = {
            "latest_basket": "the latest basket",
            "baskets_2_3": "the 2nd and 3rd latest baskets",
            "baskets_4_10": "the 4th to 10th latest baskets",
            "older_baskets": "every basket older than the 10th latest",
        }
        return tuple(
            UnitReference(
                unit=b,
                rule=f"{what[b]} removed from the history (R1 order kept); country = Country of the latest "
                "remaining line, null without lines (R4)",
                value=None,
            )
            for b in BUCKETS
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": GLOBAL_SET,
            "kind": "recommendation_recency_units",
            "units": list(BUCKETS),
            "references": [r.model_dump(mode="json") for r in self.references()],
            "basket": "invoice of the history, ranked by its last line (latest = 1)",
            "score": EXPLAINED,
            "transplant": "a bucket's baskets from another dev request, moved by the difference of as_of, "
            "sorted by (invoice_date, invoice_no), the latest 5000 lines",
        }


@dataclass(frozen=True)
class BasketUnits:
    """Per-request local units: each of the latest <= 10 baskets."""

    countries: _Countries

    @property
    def name(self) -> str:
        return LOCAL_SET

    def _baskets(self, request: Mapping[str, Any]) -> tuple[list[int], int]:
        ranks = basket_ranks(request["history"])
        return ranks, (max(ranks) if ranks else 0)

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        _check(request)
        _, n = self._baskets(request)
        if n == 0:
            return (EMPTY_UNIT,)
        return tuple(f"basket_{r}" for r in range(1, min(n, MAX_LOCAL_BASKETS) + 1))

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        _check(request)
        ranks, n = self._baskets(request)
        if n == 0 or present == full(min(n, MAX_LOCAL_BASKETS)):
            out = dict(request)
            out["history"] = [dict(line) for line in request["history"]]
            return out
        keep = [r > MAX_LOCAL_BASKETS or bool((present >> (r - 1)) & 1) for r in ranks]
        return _without(self.countries, request, keep)

    def references(self) -> tuple[UnitReference, ...]:
        return (
            UnitReference(
                unit="basket_<r>",
                rule="the r-th latest basket removed (leave-one-basket-out); country follows the remaining "
                "history (R4)",
                value=None,
            ),
        )

    def references_for(self, request: Mapping[str, Any]) -> tuple[UnitReference, ...]:
        names = self.units(request)
        if names == (EMPTY_UNIT,):
            return (
                UnitReference(
                    unit=EMPTY_UNIT,
                    rule="the history is empty: nothing to remove (the candidate's popularity fallback)",
                    value=None,
                ),
            )
        return tuple(
            UnitReference(
                unit=n,
                rule=f"the {_ordinal(i)} latest basket removed; country follows the remaining history (R4)",
                value=None,
            )
            for i, n in enumerate(names, start=1)
        )

    def truncation_note(self, request: Mapping[str, Any]) -> str | None:
        _, n = self._baskets(request)
        if n <= MAX_LOCAL_BASKETS:
            return None
        return (
            f"the history has {n} baskets; only the latest {MAX_LOCAL_BASKETS} are units, the older ones "
            "stay in every coalition"
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": LOCAL_SET,
            "kind": "recommendation_basket_units",
            "units": f"basket_1..basket_{MAX_LOCAL_BASKETS} (latest first), or {EMPTY_UNIT!r} without lines",
            "references": [r.model_dump(mode="json") for r in self.references()],
            "score": EXPLAINED,
        }


def _ordinal(i: int) -> str:
    suffix = "th" if 10 <= i % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(i % 10, "th")
    return f"{i}{suffix}"


# ----------------------------------------------------------------------------- scores and controls


def _items(output: Mapping[str, Any]) -> list[str]:
    items = output.get("items")
    if not isinstance(items, list) or not items or not all(isinstance(i, str) for i in items):
        raise ExplanationError("predictor output field 'items' is not a non-empty list of strings")
    return cast("list[str]", items)


def _scores(output: Mapping[str, Any], n: int) -> list[float]:
    scores = output.get("scores")
    if not isinstance(scores, list) or len(scores) != n:
        raise ExplanationError("predictor output field 'scores' does not match its items")
    return [float(s) for s in scores]


def kept_share(output: Mapping[str, Any]) -> ScoreFn:
    """Anchor: the share of this request's recommended items that another output still recommends."""
    anchor = set(_items(output))

    def score(other: Mapping[str, Any]) -> float:
        return len(anchor & set(_items(other))) / len(anchor)

    return score


def top_score(output: Mapping[str, Any]) -> float:
    """Unanchored score (not used by the reports): the best item's model score."""
    items = _items(output)
    return _scores(output, len(items))[0]


def ranked_items(evaluator: Evaluator, requests: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return as_ranking_array(_items(o) for o in evaluator.outputs(requests))


def scramble(record: Mapping[str, Any], output: dict[str, Any], seed: int) -> dict[str, Any]:
    """Randomization control: as many sentinel items as the real output, drawn from a pool of twice
    that size by a seeded hash of the request, with random non-increasing scores (model-free)."""
    n = len(_items(output))
    h = hashlib.sha256(seed.to_bytes(8, "big", signed=False) + canonical_bytes(dict(record))).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    picked = rng.choice(2 * n, size=n, replace=False)
    out = dict(output)
    out["items"] = [SENTINEL.format(int(i)) for i in picked]
    out["scores"] = sorted((float(v) for v in rng.random(n)), reverse=True)
    return out


def local_detail(game: Game) -> dict[str, Any]:
    """`items`, `basis` and `fallback` of a local explanation (outputs kept by the game)."""
    assert game.outputs is not None
    base = game.outputs[game.full]
    items = _items(base)
    scores = _scores(base, len(items))
    effects = []
    for rank, (item, s) in enumerate(zip(items, scores, strict=True), start=1):
        changes = []
        for i, name in enumerate(game.names):
            other = game.outputs.get(game.full ^ (1 << i))
            if other is None:
                raise ExplanationError("a leave-one-basket-out output is missing")
            o_items = _items(other)
            o_scores = _scores(other, len(o_items))
            pos = o_items.index(item) if item in o_items else None
            changes.append(
                RankChange(
                    unit=name,
                    rank=None if pos is None else pos + 1,
                    score=None if pos is None else o_scores[pos],
                )
            )
        effects.append(ItemEffect(item=item, rank=rank, score=s, changes=changes))
    out: dict[str, Any] = {
        "explained": EXPLAINED,
        **fallback_detail(game, fallback_of, "popularity"),
        "items": effects,
    }
    units = game.units
    if isinstance(units, BasketUnits):
        unknown = units.countries.unknown_baskets(game.request, min(game.k, MAX_LOCAL_BASKETS))
        if unknown:
            out["notes"] = [
                f"{unknown} of the baskets that can become the latest remaining one have an invoice that is "
                "not in the candidate's split: their Country is unknown, so country is null in those "
                "coalitions (R4 cannot be looked up)"
            ]
    return out


def fallback_of(output: Mapping[str, Any]) -> str:
    value = output.get("fallback")
    if value not in RECO_FALLBACKS:
        raise ExplanationError("predictor output field 'fallback' is not a declared value")
    return str(value)


# ----------------------------------------------------------------------------- the spec


def _line(value: Any) -> dict[str, Any]:
    line = cm.record_fields(value, LINE_FIELDS, "history line")
    return {
        "invoice_no": cm.strict_str(line["invoice_no"], "history.invoice_no"),
        "invoice_date": cm.strict_time(line["invoice_date"], "history.invoice_date"),
        "stock_code": cm.strict_str(line["stock_code"], "history.stock_code"),
        "quantity": cm.strict_int(line["quantity"], "history.quantity"),
        "unit_price": cm.strict_float(line["unit_price"], "history.unit_price"),
    }


def invoice_countries(lines: pd.DataFrame) -> dict[str, str]:
    """Country of every invoice: the Country of its last line in (InvoiceDate, InvoiceNo, row) order."""
    frame = lines.loc[lines["Country"].notna(), ["InvoiceNo", "InvoiceDate", "Country", dd.ROW_ID]].copy()
    frame["row"] = pd.to_numeric(frame[dd.ROW_ID], errors="coerce")
    frame = frame.sort_values(["InvoiceDate", "InvoiceNo", "row"], kind="mergesort")
    last = frame.groupby(frame["InvoiceNo"].astype(str), sort=False)["Country"].last()
    return {str(k): str(v) for k, v in last.items()}


class RecommendationSpec:
    @property
    def case(self) -> str:
        return CASE

    @property
    def score_field(self) -> str:
        return "items"

    def score(self, output: Mapping[str, Any]) -> float:
        return top_score(output)

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        return None

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        cm.require_case(manifest, CASE)
        contracts = dd.case_contracts(paths, manifest)
        cm.require_ci(contracts, "cluster_bootstrap", "CustomerID")
        train, _ = cm.read_frame(paths, manifest, f"{SPLIT}/train.parquet", bd.LINE_COLUMNS)
        dev, dev_digest = cm.read_frame(paths, manifest, f"{SPLIT}/dev.parquet", bd.LINE_COLUMNS)
        # lines without a customer belong to no history and no subject (data contract)
        train = train.loc[train["CustomerID"].notna()]
        dev = dev.loc[dev["CustomerID"].notna()]
        if dev.empty:
            raise ExplanationError("the dev split of recommendation has no customer lines")
        try:
            req = bd.recommendation_requests(
                train, dev, dev.loc[:, list(bd.BASKET_COLUMNS)], k=RECO_DEFAULT_K
            )
        except AcceptanceDataError as exc:
            raise ExplanationError(f"dev requests of recommendation cannot be built: {exc}") from exc
        basket = dev.loc[dev["InvoiceNo"].astype(str).isin(set(req.row_ids))]
        items = basket.groupby(basket["InvoiceNo"].astype(str))["StockCode"].agg(
            lambda s: sorted({str(v) for v in s})
        )
        if set(items.index) != set(req.row_ids):
            raise ExplanationError("dev items do not cover the subjects' first baskets exactly once")
        countries = _Countries(invoice_countries(pd.concat([train, dev], ignore_index=True)))
        return CaseContext(
            contracts=contracts,
            dev_file=dev_digest,
            row_ids=req.row_ids,
            requests=req.records,
            y_true=as_ranking_array(items.loc[list(req.row_ids)].tolist()),
            units=RecencyUnits(countries),
            metric=cm.primary_metric(contracts),
            metric_params={},
            local_units=BasketUnits(countries),
            anchor=kept_share,
            predictions=ranked_items,
            score_fields=("items", "scores"),
            scramble=scramble,
            clusters=np.asarray(req.customers, dtype=object),
            local_detail=local_detail,
            fallback_of=fallback_of,
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        r = cm.record_fields(record, FIELDS)
        return {
            "customer_id": cm.strict_str(r["customer_id"], "customer_id", nullable=True, max_chars=64),
            "country": cm.strict_str(r["country"], "country", nullable=True, max_chars=64),
            "as_of": cm.strict_time(r["as_of"], "as_of"),
            "k": cm.strict_int(r["k"], "k", values=range(1, RECO_MAX_K + 1)),
            "history": [_line(x) for x in cm.strict_list(r["history"], "history", RECO_MAX_HISTORY_LINES)],
        }

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        return None, None

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        assert context.clusters is not None
        return ClusterSampler(np.asarray(context.clusters, dtype=object)[np.asarray(rows, dtype=np.int64)])


SPEC = RecommendationSpec()
