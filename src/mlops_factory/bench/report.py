"""Content-addressed bench reports and their short Markdown rendering (Q03).

A report (`factory.bench.report/v1`) is one canonical-JSON document: kind (`load`, `phases`,
`calibration`, `reproduction`), case, candidate, machine and conditions, results, the SLO verdicts
with the contract they were judged under (load and phases), and notes. Its identity is the SHA-256 of
its canonical JSON (`canonical.digest_json`); it is stored once under
`.factory/reports/bench/<64 hex>.json` and never rewritten (`save_report` refuses different bytes
under an existing name). `load_report` re-hashes what it reads, so an edited report is refused.

`render_markdown` turns reports into a short Markdown section for `docs/dev/report/` (the main session
writes that file after the real measurement; this module never writes there by itself). It prints
what the reports say: n with every percentile, the contract digest with every verdict, misses as
misses, and the machine and its load average.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.bench.slo import ReportInconsistent
from mlops_factory.canonical import canonical_bytes, digest_json, is_digest, loads_strict
from mlops_factory.paths import FactoryPaths

SCHEMA = "factory.bench.report/v1"
KINDS = ("load", "phases", "calibration", "reproduction")
FIXTURE_NOTE = "synthetic fixture or scripted stub: checks the mechanism only, never performance evidence"


def reports_dir(paths: FactoryPaths) -> Path:
    return paths.reports / "bench"


def build_report(
    kind: str,
    *,
    case: str,
    candidate: str | None,
    machine: dict[str, Any],
    conditions: dict[str, Any],
    results: dict[str, Any],
    slo: dict[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown report kind {kind!r}")
    doc: dict[str, Any] = {
        "schema_version": SCHEMA,
        "kind": kind,
        "case": case,
        "candidate": candidate,
        "created_at": datetime.now(UTC).isoformat(),
        "machine": machine,
        "conditions": conditions,
        "results": results,
        "notes": list(notes),
    }
    if slo is not None:
        doc["slo"] = slo
    canonical_bytes(doc)  # fails now (not at save time) on a value canonical JSON cannot carry
    return doc


def report_digest(report: dict[str, Any]) -> str:
    return digest_json(report)


def report_path(paths: FactoryPaths, digest: str) -> Path:
    if not is_digest(digest):
        raise ReportInconsistent(f"not a digest: {digest!r}")
    return reports_dir(paths) / f"{digest.removeprefix('sha256:')}.json"


def save_report(paths: FactoryPaths, report: dict[str, Any]) -> tuple[str, Path]:
    data = canonical_bytes(report)
    digest = digest_json(report)
    path = report_path(paths, digest)
    if path.exists():
        if path.read_bytes() != data:
            raise ReportInconsistent(f"{path.name} exists with other content; nothing was overwritten")
        return digest, path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return digest, path


def load_report(paths: FactoryPaths, digest: str) -> dict[str, Any]:
    path = report_path(paths, digest)
    try:
        doc = loads_strict(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReportInconsistent(f"no bench report {digest}") from exc
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
        raise ReportInconsistent(f"{path.name} is not a bench report")
    if digest_json(doc) != digest:
        raise ReportInconsistent(f"{path.name} does not match its digest (changed after it was written)")
    return doc


# ----------------------------------------------------------------------------- Markdown


def _ms(v: Any) -> str:
    return "–" if v is None else f"{float(v):.1f}"


def _gib(v: Any) -> str:
    return "–" if v is None else f"{int(v) / 1024**3:.2f} GiB"


def _mib(v: Any) -> str:
    return "–" if v is None else f"{int(v) / 1024**2:.0f} MiB"


def _machine(m: dict[str, Any]) -> str:
    cores = f"{m.get('cores_logical')} logical / {m.get('cores_physical')} physical"
    chip = m.get("cpu") or m.get("arch")
    return f"{m.get('model') or '?'} ({chip}), {cores}, RAM {_gib(m.get('ram_bytes'))}, {m.get('os')}"


def _quiet(c: dict[str, Any]) -> str:
    q = c.get("quiet") or {}
    flag = {True: "quiet", False: "NOT quiet", None: "unknown"}[q.get("quiet")]
    return (
        f"{flag} (load1 before {q.get('load_before')}, after {q.get('load_after')}, "
        f"limit {q.get('limit_load1')})"
    )


def _slo_lines(slo: dict[str, Any]) -> list[str]:
    c = slo["contract"]
    lines = [
        f"SLO from `{c['path']}` `{c['digest']}` (p95 {c['slo']['p95_latency_ms']} ms, "
        f"error rate {c['slo']['max_error_rate']}, rollback {c['slo']['rollback_seconds']} s, "
        f"load {c['slo']['load_rps']} req/s x {c['slo']['load_seconds']} s):",
        "",
        "| SLO | verdict | value | limit | n | reasons |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in slo["verdicts"].items():
        value = v.get("value_ms", v.get("value", v.get("value_s")))
        limit = v.get("limit_ms", v.get("limit", v.get("limit_s")))
        reasons = "; ".join(v.get("reasons", [])) or "–"
        lines.append(f"| {name} | **{v['verdict']}** | {value} | {limit} | {v.get('n', '–')} | {reasons} |")
    return lines


def _load_lines(r: dict[str, Any]) -> list[str]:
    s, c, lat = r["spec"], r["counts"], r["latency_ms"]
    body = r.get("input", {}).get("body", {})
    return [
        f"Load: {s['rate_rps']} req/s for {s['duration_s']} s after {s['warmup_s']} s warm-up "
        f"({r['warmup']['requests']} requests excluded), concurrency {s['concurrency']}, "
        f"timeout {s['timeout_s']} s, "
        f"{r.get('input', {}).get('records_per_request', 1)} record(s) per request, body "
        f"{body.get('min_bytes')}–{body.get('max_bytes')} bytes (median {body.get('median_bytes')}).",
        "",
        "| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| {c['requests']} | {c['ok']} | {c['http_5xx']} | {c['http_4xx']} | {c['timeout']} | "
        f"{c['transport_error']} | {r['server_error_rate']} | {_ms(lat.get('p50_ms'))} | "
        f"{_ms(lat.get('p95_ms'))} | "
        f"{_ms(lat.get('max_ms'))} |",
        "",
        f"Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank "
        f"{lat.get('p95_rank')} of {lat.get('n')}. Achieved send rate {r['achieved_send_rate_rps']} req/s.",
    ]


def _phase_lines(r: dict[str, Any]) -> list[str]:
    out = ["| phase | result |", "|---|---|"]
    cl = r.get("cold_load")
    if cl:
        out.append(
            f"| cold load | {cl.get('state')}: {cl.get('cold_load_s')} s "
            f"to /readyz (first /livez {cl.get('first_livez_s')} s) |"
        )
    wp = r.get("warm_predict")
    if wp:
        lat = wp["latency_ok_ms"]
        out.append(
            f"| warm predict | n={lat.get('n')}, p50 {_ms(lat.get('p50_ms'))} ms, "
            f"p95 {_ms(lat.get('p95_ms'))} ms, "
            f"max {_ms(lat.get('max_ms'))} ms, outcomes {wp['outcomes']} |"
        )
    b = r.get("batch")
    if b:
        out.append(
            f"| batch | {b.get('state')}: {b.get('rows')} rows in {b.get('wall_s')} s "
            f"({b.get('rows_per_s')} rows/s), peak RSS {_mib(b.get('rss', {}).get('peak_total_bytes'))} |"
        )
    for rb in r.get("rollback", []):
        out.append(
            f"| rollback {rb['op_id']} | {rb['state']}, router confirmed {rb['router_confirmed']}, "
            f"recovery {rb['recovery_s']} s, cold start {rb['cold_start']} |"
        )
    rss = r.get("rss")
    if rss:
        out.append(
            f"| RSS (Factory processes) | peak {_mib(rss.get('peak_total_bytes'))} of target "
            f"{_gib(rss.get('rss_target_bytes'))} ({rss.get('samples')} samples) |"
        )
    st = r.get("storage")
    if st:
        out.append(f"| .factory storage | {_gib(st['factory_bytes'])} of cap {_gib(st['cap_bytes'])} |")
    return out


def _repro_lines(r: dict[str, Any]) -> list[str]:
    parts = r["parts"]
    out = ["| part | verdict | detail |", "|---|---|---|"]
    for name in ("provenance", "execution", "metrics", "conclusions"):
        p = parts[name]
        detail = "; ".join(p.get("differences", [])) or "–"
        out.append(f"| {name} | **{p['verdict']}** | {detail} |")
    out.append("")
    out.append(f"Summary: {r['summary']}. Calibration `{r['calibration']['digest']}`.")
    return out


def render_markdown(reports: Sequence[tuple[str, dict[str, Any]]], *, title: str = "Q03 measurements") -> str:
    lines = [f"## {title}", ""]
    for digest, rep in reports:
        lines.append(f"### {rep['kind']} — {rep['case']} (`{digest}`)")
        lines.append("")
        lines.append(f"- created {rep['created_at']}; candidate `{rep.get('candidate')}`")
        lines.append(f"- machine: {_machine(rep['machine'])}")
        lines.append(
            f"- conditions: {_quiet(rep.get('conditions', {}))}; profile {rep['conditions'].get('profile')}"
        )
        for note in rep.get("notes", []):
            lines.append(f"- note: {note}")
        lines.append("")
        res = rep["results"]
        if rep["kind"] == "load":
            lines += _load_lines(res["load"])
            lines.append("")
            if res.get("rss"):
                lines += _phase_lines({"rss": res["rss"]})
                lines.append("")
        elif rep["kind"] == "phases":
            lines += _phase_lines(res)
            lines.append("")
        elif rep["kind"] == "reproduction":
            lines += _repro_lines(res)
            lines.append("")
        elif rep["kind"] == "calibration":
            lines.append(f"Tolerances: {json.dumps(res.get('tolerance', {}), sort_keys=True)}")
            lines.append("")
        if "slo" in rep:
            lines += _slo_lines(rep["slo"])
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
