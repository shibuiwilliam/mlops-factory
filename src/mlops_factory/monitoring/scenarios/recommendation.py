"""recommendation scenarios (O03): year-end catalog drift, stock-out, new-customer surge.

Rows are baskets: one request per customer invoice (`as_of` = the invoice time, history = the
customer's earlier lines, label = the invoice's items), built by the case's own request builder from
the train/dev split lines. Item codes never enter a window: the inputs are the history length and the
cold-start flag, the outputs the fallback and the mean train-popularity percentile of the recommended
items, the label the mean popularity percentile of the basket (items outside the frozen train catalog
count as the least popular). Each step also reports window aggregates (`extras`): catalog coverage
of the recommendations, cold-start, fallback and unseen-item rates, and the share of recommended items
that are out of stock.

The real year-end period (Nov-Dec) lies in the acceptance holdout, which O03 never reads: the year-end
replay is synthesized from dev baskets (new seasonal items replace part of each basket). Simulated.

- `recommendation-no-drift`: kind: control; change (simulated): dev baskets; expected: keep monitoring
- `recommendation-year-end`: kind: synthesized; change (simulated): `YEAR_END_NEW_SHARE` of basket items are
  new seasonal items; expected: review (label prior: catalog drift)
- `recommendation-stock-out`: kind: injected; change (simulated): the most popular quarter of the catalog
  is out of stock; buyers take new substitutes; expected: review
- `recommendation-new-customer-surge`: kind: injected; change (simulated): `NEW_CUSTOMER_SHARE` of
  requests come from new customers; expected: review (cold start, popularity fallback)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.paths import FactoryPaths

from .frames import ROW_ID, Frame
from .summaries import Popularity, recommendation_inputs, recommendation_outputs
from .world import CaseWorld, Scorer, label_rule, timeless_scenario

CASE = "recommendation_demo"
K = 10
YEAR_END_NEW_SHARE = 0.5
NEW_CUSTOMER_SHARE = 0.6
STOCK_OUT_SHARE = 0.25
REFERENCE_BASKETS = 600
SPACING = timedelta(minutes=1)
WINDOWS = 2
SEASONAL_ITEMS = tuple(f"XMAS{i:03d}" for i in range(12))
SUBSTITUTES = tuple(f"SUB{i:03d}" for i in range(12))


@dataclass(frozen=True)
class Basket:
    row_id: str
    customer: str
    as_of: pd.Timestamp
    items: tuple[str, ...]


def _lines(paths: FactoryPaths, split: str) -> pd.DataFrame:
    from mlops_factory.cases.recommendation_demo import data as dt

    frame = pd.read_parquet(paths.data / "splits" / CASE / f"{split}.parquet", columns=list(dt.LINE_COLUMNS))
    return dt.check_lines(frame, split)


def _baskets(lines: pd.DataFrame) -> list[Basket]:
    """One basket per customer invoice (cancellations and lines without a customer excluded)."""
    ok = lines[lines["CustomerID"].notna() & ~lines["InvoiceNo"].astype(str).str.startswith("C")]
    ok = ok.sort_values(["InvoiceDate", "InvoiceNo", "row_id"], kind="stable")
    out = []
    for (_inv, cust), g in ok.groupby(["InvoiceNo", "CustomerID"], sort=False):
        out.append(
            Basket(
                str(g["row_id"].iloc[0]),
                str(cust),
                pd.Timestamp(g["InvoiceDate"].iloc[0]),
                tuple(sorted(set(map(str, g["StockCode"])))),
            )
        )
    return out


class _Rows:
    def __init__(self, paths: FactoryPaths, scorer: Scorer) -> None:
        from mlops_factory.cases.recommendation_demo import data as dt
        from mlops_factory.cases.recommendation_demo.requests import RequestBuilder

        self.train, self.dev = _lines(paths, "train"), _lines(paths, "dev")
        kept, _ = dt.clean(self.train)
        per_item = kept.groupby("StockCode")["InvoiceNo"].nunique()
        self.pop = Popularity.of([c for c, n in per_item.items() for _ in range(int(n))])
        self.build = RequestBuilder(pd.concat([self.train, self.dev], ignore_index=True))
        self.scorer = scorer

    def frame(
        self,
        baskets: Sequence[Basket],
        *,
        ids: bool,
        customers: Sequence[str] | None = None,
    ) -> tuple[Frame, list[dict[str, Any]]]:
        custs = customers if customers is not None else [b.customer for b in baskets]
        records = [self.build.request(c, b.as_of, K) for c, b in zip(custs, baskets, strict=True)]
        outputs = self.scorer(records)
        inputs = recommendation_inputs(records)
        if ids:
            inputs.insert(0, ROW_ID, [b.row_id for b in baskets])
        labels = np.array([self.pop.of_items(b.items) for b in baskets], dtype=float)
        return Frame(inputs, recommendation_outputs(outputs, self.pop), labels, None), outputs


def window_extras(
    pop: Popularity,
    catalog_size: int,
    inputs: pd.DataFrame,
    outputs: Sequence[Mapping[str, Any]],
    baskets: Sequence[Basket],
    out_of_stock: frozenset[str] = frozenset(),
) -> dict[str, float]:
    """Aggregates of one window (rates and shares only; no item code)."""
    recommended = [str(i) for o in outputs for i in o["items"]]
    return {
        "catalog_coverage": len(set(recommended)) / max(catalog_size, 1),
        "cold_start_rate": float((inputs["cold_start"] == "true").mean()),
        "fallback_rate": float(np.mean([o["fallback"] != "none" for o in outputs])),
        "basket_unseen_share": float(np.mean([pop.unseen_share(b.items) for b in baskets])),
        "out_of_stock_recommended_share": float(np.mean([i in out_of_stock for i in recommended]))
        if recommended
        else 0.0,
    }


def build(paths: FactoryPaths, candidate: str, *, seed: int = 89) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    rows = _Rows(paths, scorer)
    train_b = _baskets(rows.train)
    pick = np.sort(
        np.random.default_rng(seed).choice(
            len(train_b), size=min(REFERENCE_BASKETS, len(train_b)), replace=False
        )
    )
    reference, _ = rows.frame([train_b[i] for i in pick], ids=True)
    dev_b = _baskets(rows.dev)
    dev, dev_out = rows.frame(dev_b, ids=True)
    rule = label_rule(paths, CASE)
    ranked = sorted(rows.pop.percentile, key=lambda c: rows.pop.percentile[c])
    stock_out = frozenset(ranked[: max(1, round(STOCK_OUT_SHARE * len(ranked)))])
    catalog = len(rows.pop)
    Made = tuple[Frame, dict[str, float]]

    def remember(
        frame: Frame, baskets: Sequence[Basket], outputs: Sequence[Mapping[str, Any]], oos: frozenset[str]
    ) -> Made:
        return frame, window_extras(rows.pop, catalog, frame.inputs, outputs, baskets, oos)

    def plain(pos: np.ndarray, _k: int) -> Made:
        f = dev.take(pos)
        return remember(f, [dev_b[i] for i in pos], [dev_out[i] for i in pos], frozenset())

    def relabel(
        new_items: Callable[[Basket, np.random.Generator], Basket], oos: frozenset[str] = frozenset()
    ) -> Callable[[np.ndarray, int], Made]:
        def make(pos: np.ndarray, k: int) -> Made:
            rng = np.random.default_rng(seed + 300 + k)
            baskets = [new_items(dev_b[i], rng) for i in pos]
            f = dev.take(pos)
            labels = np.array([rows.pop.of_items(b.items) for b in baskets], dtype=float)
            f = Frame(f.inputs, f.outputs, labels, None)
            return remember(f, baskets, [dev_out[i] for i in pos], oos)

        return make

    def year_end(b: Basket, rng: np.random.Generator) -> Basket:
        items = tuple(
            sorted(
                {
                    str(SEASONAL_ITEMS[int(rng.integers(0, len(SEASONAL_ITEMS)))])
                    if rng.random() < YEAR_END_NEW_SHARE
                    else i
                    for i in b.items
                }
            )
        )
        return Basket(b.row_id, b.customer, b.as_of, items)

    def out_of_stock(b: Basket, rng: np.random.Generator) -> Basket:
        items = {
            str(SUBSTITUTES[int(rng.integers(0, len(SUBSTITUTES)))]) if i in stock_out else i for i in b.items
        }
        return Basket(b.row_id, b.customer, b.as_of, tuple(sorted(items)))

    def surge(pos: np.ndarray, k: int) -> Made:
        rng = np.random.default_rng(seed + 700 + k)
        baskets = [dev_b[i] for i in pos]
        new = rng.random(len(pos)) < NEW_CUSTOMER_SHARE
        custs = [f"NEW{k:02d}{j:04d}" if new[j] else b.customer for j, b in enumerate(baskets)]
        f, outs = rows.frame(baskets, ids=False, customers=custs)
        return remember(f, baskets, outs, frozenset())

    specs = [
        ("recommendation-no-drift", "control", "dev baskets replayed unchanged", plain),
        (
            "recommendation-year-end",
            "synthesized",
            "year-end: new seasonal items enter the baskets",
            relabel(year_end),
        ),
        (
            "recommendation-stock-out",
            "injected",
            "the most popular quarter of the catalog is out of stock (substitutes bought)",
            relabel(out_of_stock, stock_out),
        ),
        ("recommendation-new-customer-surge", "injected", "a surge of new customers without history", surge),
    ]
    scenarios = tuple(
        timeless_scenario(
            scenario_id=sid,
            case=CASE,
            kind=kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            summary=summary,
            index=i,
            windows=WINDOWS,
            rows=40,
            n_source=len(dev),
            make=make,
            rule=rule,
            spacing=SPACING,
            seed=seed + 97 * i,
        )
        for i, (sid, kind, summary, make) in enumerate(specs)
    )
    return CaseWorld(CASE, candidate, reference, dev, scenarios, rule)
