"""The Evidently offline page of a drift check the operations loop used (L02).

The page is rendered by O02's generator (`monitoring.drift.html.render_html`: the config's numeric and
categorical inputs only, a banner naming the DriftReport of record; Evidently's thresholds decide
nothing). For a simulated loop a second banner says the data are a simulated replay (synthetic
fixtures and injected changes, not observed production data). The page is written once,
content-addressed, into the report's store (a replay workspace for a replay, never the live report
directory), and the loop records `offline_report` (path, digest, simulated). Evidently is imported only
here, when a page is rendered.

The frames are the caller's: the reference must come from train/dev rows (never acceptance), the
current frame is the window's monitored inputs. Neither is stored by the loop.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_factory.canonical import digest_bytes
from mlops_factory.control.ledger import Ledger
from mlops_factory.lineage.docs import write_once
from mlops_factory.paths import FactoryPaths

from . import sources, store
from .model import DriftCheck
from .store import OpsError

SIMULATED_BANNER = (
    '<div style="padding:8px;border:2px solid #a00;font-family:sans-serif">SIMULATED replay (L02 operations'
    " loop {loop}): synthetic fixture data and injected changes, not observed production data; not"
    " evidence of real drift, frequency or effect.</div>"
)


def offline_report(
    root: Path,
    case: str,
    stream: str,
    *,
    report: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> dict[str, Any]:
    """Render and record the Evidently page of a drift check the loop processed."""
    from mlops_factory.monitoring.drift.html import render_html

    paths = FactoryPaths(root.resolve())
    lid = store.loop_id(case, stream)
    with Ledger(paths.control_db) as led:
        view = store.fold(led, lid)
        seen = [o for o in view.processed.values() if o.get("report") == report]
        if not seen:
            raise OpsError("the loop has not processed a drift check of this report")
        obs = DriftCheck.model_validate(
            {
                "at": seen[0]["at"],
                "report": report,
                "store": seen[0].get("store"),
                "labels": {"source": "replay_rule", "status": "unknown"},
            }
        )
        drift, config = sources.load_drift(paths, obs)
        page = render_html(config, reference, current, report_digest=report)
        if view.simulated or drift.simulated:
            banner = SIMULATED_BANNER.format(loop=html.escape(lid))
            page = page.replace("<body>", "<body>" + banner, 1) if "<body>" in page else banner + page
        data = page.encode("utf-8")
        where = sources.store_paths(paths, obs.store)
        path = where.reports / "drift" / "html" / f"{digest_bytes(data).removeprefix('sha256:')}.html"
        write_once(path, data)
        rel = sources.relative(paths, path)
        detail = {
            "report": report,
            "path": rel,
            "digest": digest_bytes(data),
            "simulated": bool(view.simulated or drift.simulated),
            "renderer": "evidently (O02 render_html)",
        }
        store.append(led, view, [("offline_report", detail)], "ops-loop")
        return detail


__all__ = ["SIMULATED_BANNER", "offline_report"]
