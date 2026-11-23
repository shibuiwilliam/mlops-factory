"""Writing the dashboard: HTML page, JSON document and CSV metrics (O01).

- `dashboard.json`: `Dashboard.as_dict()` (sections, traces, sources, the snapshot and guarantees);
- `metrics.csv`: one line per value (section, family, provenance, labels, metric, state, value, unit,
  n, simulated, estimated, note, sources). A text cell that a spreadsheet would read as a formula
  (starting with `=`, `+`, `-`, `@`, tab or carriage return) is prefixed with `'`; numbers are written
  as numbers;
- `dashboard.html`: `render.render_html`.

Each file is written to a temporary name, fsynced and renamed, so a reader never sees half a file.
The output directory is the dashboard's own (default `.factory/reports/dashboard/`); nothing is written
next to the sources.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from .model import FAMILY, Dashboard, safe_note, safe_text
from .render import render_html

FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
CSV_COLUMNS = (
    "row",
    "section",
    "family",
    "provenance",
    "labels",
    "metric",
    "state",
    "value",
    "unit",
    "n",
    "simulated",
    "estimated",
    "note",
    "sources",
)


def cell(value: object) -> object:
    """A CSV cell: numbers as numbers, text never starting like a formula."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return value
    text = str(value)
    return "'" + text if text.startswith(FORMULA_START) else text


def to_csv(d: Dashboard) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in d.rows:
        labels = ";".join(f"{k}={safe_text(v) or ''}" for k, v in r.labels)
        for v in r.values:
            w.writerow(
                [
                    cell(x)
                    for x in (
                        r.id,
                        r.section,
                        FAMILY[r.section],
                        r.provenance,
                        labels,
                        v.metric,
                        v.state,
                        v.value if v.state == "measured" else None,
                        v.unit,
                        v.n,
                        v.simulated,
                        v.estimated,
                        safe_note(v.note),
                        " ".join(v.sources),
                    )
                ]
            )
    return buf.getvalue()


def to_json(d: Dashboard) -> str:
    return json.dumps(d.as_dict(), ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_all(d: Dashboard, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "html": out_dir / "dashboard.html",
        "json": out_dir / "dashboard.json",
        "csv": out_dir / "metrics.csv",
    }
    _write(files["json"], to_json(d))
    _write(files["csv"], to_csv(d))
    _write(files["html"], render_html(d))
    return files
