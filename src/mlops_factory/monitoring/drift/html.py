"""Offline HTML drift report rendered with Evidently (O02, optional).

Evidently only renders: the verdicts of record are those of the `DriftReport` the HTML names, computed
by this package (Evidently's own default thresholds decide nothing). The page is written once,
content-addressed, under `.factory/reports/drift/html/<hex>.html`, local only (never committed).

Only the config's numeric and categorical input fields are passed to Evidently, under their report
keys: no identifier, text, image, label or output column. The page still shows binned distributions
of those fields, so it stays a local artifact like the D03 EDA report. Evidently is imported only
when a page is rendered (it is slow to import).
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from mlops_factory.canonical import digest_bytes, is_digest
from mlops_factory.lineage.docs import write_once
from mlops_factory.monitoring.drift.config import MonitoringConfig
from mlops_factory.monitoring.drift.report import reports_dir
from mlops_factory.paths import FactoryPaths


def _columns(config: MonitoringConfig, *frames: pd.DataFrame) -> tuple[dict[str, str], list[str], list[str]]:
    rename: dict[str, str] = {}
    numeric: list[str] = []
    categorical: list[str] = []
    for spec in config.inputs:
        if spec.kind not in ("numeric", "categorical") or not all(spec.name in f.columns for f in frames):
            continue
        rename[spec.name] = spec.key
        (numeric if spec.kind == "numeric" else categorical).append(spec.key)
    return rename, numeric, categorical


def render_html(
    config: MonitoringConfig, reference: pd.DataFrame, current: pd.DataFrame, *, report_digest: str
) -> str:
    """The Evidently data-drift page for the monitored input fields, with a banner naming the report."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    if not is_digest(report_digest):
        raise ValueError("report_digest must be a DriftReport digest")
    rename, numeric, categorical = _columns(config, reference, current)
    if not rename:
        raise ValueError("no monitored numeric or categorical field is present in both frames")
    cols = list(rename)
    ref = reference[cols].rename(columns=rename).reset_index(drop=True)
    cur = current[cols].rename(columns=rename).reset_index(drop=True)
    for c in categorical:
        ref[c] = ref[c].astype("string")
        cur[c] = cur[c].astype("string")
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )
    page = str(snapshot.get_html_str(as_iframe=False))
    banner = (
        '<div style="padding:8px;border:2px solid #444;font-family:sans-serif">'
        f"Rendered by Evidently for inspection only. Case {html.escape(config.case)}; the verdicts of record"
        f" are in DriftReport {html.escape(report_digest)} (monitoring config v{config.version},"
        f" {html.escape(config.status)}); Evidently's default thresholds decide nothing.</div>"
    )
    marker = "<body>"
    return page.replace(marker, marker + banner, 1) if marker in page else banner + page


def write_html_report(
    paths: FactoryPaths,
    config: MonitoringConfig,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    report_digest: str,
) -> Path:
    page = render_html(config, reference, current, report_digest=report_digest).encode("utf-8")
    path = reports_dir(paths) / "html" / f"{digest_bytes(page).removeprefix('sha256:')}.html"
    write_once(path, page)
    return path
