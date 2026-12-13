"""`factory console-e2e`: the console in a REAL browser (Playwright chromium) over real HTTP (Y07, ADR-0071).

What it runs, with no network (every address is `127.0.0.1`):

1. a project: a private copy of the G03 anomaly fixture (synthetic readings; structure checks only) with
   releases and permits, prediction records, jobs, a budget, a pipeline workflow, a parameter search and
   an Optuna study, and CANARY strings (fake: raw SMS text, image bytes, customer history, evaluation
   labels, a secret, job payloads, model outputs) plus HOSTILE strings (`<img onerror>`, `<script>` ...)
   written where such data could live (`build_fixture_project`);
2. the frontend, built fresh (`npm run build`) into a temp directory, checked by `static.validate_dist`
   and copied to `<project>/console/dist`;
3. the console as a separate process, started like a person does it, `factory console serve`, on a free
   loopback port, serving that bundle over that project (`ConsoleProcess`). There is no login (ADR-0073): it
   is started with `--as operator` (the fixture has three human actors, so the console would otherwise be
   read-only), and a second one with no `--as` (it resolves nobody, so it is read-only: `start_console`);
4. the Playwright specs in `console/e2e/` in chromium against those two processes (`run_playwright`):
   `open`, `flow`, `agent`, `attack`, `scan` (the screens with the bar that says the operations are open, the
   operations with their confirmation step, the read-only console and its reason, a hostile page on another
   origin, DNS rebinding with a name the browser resolves to loopback, every screen's rendered DOM written to
   disk), `m9` (what M9 added, point by point: Project selection, chips, charts, number and time formats, the
   light theme, resource links, Getting Started, one real write) and `m9-self` (those checks run on pages that
   are broken on purpose, to show each can fail: Y23). There is no sign-in in any of them (Y22);
   `m19` (Y43) is also in that first group: the activity pane and the external links, over stubbed server
   answers (no real MLflow or Temporal server, no link is followed);
5. then the M12 records are added to the same project (`plant_m12`, `e2efixture`), a console is started over
   it again and `m12` runs: every screen M12 added or extended, its links, and that it only reads (Y38);
6. a scan of everything the browser rendered and of the console processes' output for the canaries and
   the actor tokens (`scan_texts`).

A pass means every spec ran and passed (a skipped or missing spec fails) and the scan found nothing.

| reason code | exit | when |
|---|---|---|
| (none) | 0 | everything above ran and passed |
| `check_failed` | 1 | a spec or the scan failed |
| `no_console_dir` | 3 | `console/package.json` is not there |
| `node_missing` .. `npm_unsupported` | 10..15 | as `factory console-check` (webcheck) |
| `playwright_missing` | 16 | `@playwright/test` is not installed (or is not the version the lock pins) |
| `browser_missing` | 17 | the chromium revision this Playwright needs is not in the browser cache |
| `fixture_failed` | 18 | the fixture project or the bundle could not be built |
| `server_failed` | 19 | the console process did not become ready |

The browser is NOT downloaded here: it is acquired by a human, with the network, by
`npx playwright install chromium` (`make console-setup` documents it). A missing browser is a nonzero
exit with that remedy, never a skip. The browser cache is `PLAYWRIGHT_BROWSERS_PATH` when set, else
Playwright's default cache for the platform. Nothing here installs, downloads or contacts a registry.

The browser is given no token (there is no login): the specs get the two console addresses by environment
variables of that one child process, never by argument. The actor tokens of the fixture stay on the Python
side, where the scan looks for them in everything the browser rendered and every console process wrote.
Playwright runs with tracing, video and screenshots off.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mlops_factory.doctor import _node_problem, _node_version
from mlops_factory.paths import ROOT_ENV, ProjectRootError, find_project_root

from .screens_generated import DETAIL_ROUTES
from .static import validate_dist
from .webcheck import (
    EXIT_CODES as WEBCHECK_EXIT_CODES,
)
from .webcheck import (
    _engines,
    _lower_bound,
    _tail,
    _version_of,
    lock_differences,
    offline_env,
    run_in_group,
    terminate_group,
)

if TYPE_CHECKING:
    from mlops_factory.paths import FactoryPaths

    from .e2efixture import M12Data

LOOPBACK = "127.0.0.1"
CASE = "anomaly_demo"
OPERATOR = "operator"  # the fixture's human whose role the policy lets stop and cancel: the console's `--as`
SPEC_DIR = "e2e"
CONFIG_FILE = "playwright.config.ts"
SPECS: tuple[str, ...] = (
    "open.spec.ts",
    "flow.spec.ts",
    "agent.spec.ts",
    "attack.spec.ts",
    "scan.spec.ts",
    "m9.spec.ts",
    "m9-self.spec.ts",
    "m10.spec.ts",
    "m10-security.spec.ts",
    "m10-self.spec.ts",
    "m12.spec.ts",
    "m19.spec.ts",
)
# The specs of M12 (Y38): they run after the other specs, over the same project with the M12 records added
# (`plant_m12`) and a console started after that, so what the earlier specs expect of the project is
# unchanged.
M12_SPECS: tuple[str, ...] = ("m12.spec.ts",)
# the screens M12 added or extended that `m12.spec.ts` renders and dumps (a test compares them with the spec)
M12_SCREENS: tuple[str, ...] = (
    "/",
    "/quick",
    "/tracking",
    "/evaluations",
    "/development",
    "/data",
    "/inference",
    "/async-jobs",
    "/search",
    "/activity",
)
M12_DETAILS: tuple[str, ...] = (
    "/quick/:run",
    "/tracking/:experiment",
    "/tracking/runs/:run",
    "/evaluations/:report",
    "/development/:loop",
    "/models/:digest",
)
EXIT_CODES: dict[str, int] = {
    **WEBCHECK_EXIT_CODES,
    "playwright_missing": 16,
    "browser_missing": 17,
    "fixture_failed": 18,
    "server_failed": 19,
}
REMEDY: dict[str, str] = {
    "no_console_dir": "run inside the project; console/package.json is the frontend",
    "node_missing": "a human installs Node (^22.13 or ^24); setup does not install it",
    "node_unsupported": "a human installs a supported Node (^22.13 or ^24)",
    "npm_missing": "npm comes with Node; a human reinstalls Node",
    "npm_unsupported": "a human installs a newer npm (it comes with Node)",
    "console_deps_missing": "run `make console-setup` (needs the network once)",
    "console_deps_stale": "run `make console-setup` (needs the network once)",
    "playwright_missing": "run `make console-setup`: the lock pins @playwright/test",
    "browser_missing": (
        "a human fetches the browser once, with the network: `cd console && npx playwright install chromium`"
    ),
}

# --------------------------------------------------------------------------------------- canaries

CANARIES: dict[str, str] = {
    "sms": "CANARY-SMS-win-a-free-prize-7f3a9c",
    "image": "CANARY-IMAGE-BYTES-91be44",
    "history": "CANARY-CUSTOMER-HISTORY-c0ffee12",
    "label": "CANARY-EVAL-LABEL-5d2e77",
    "secret": "CANARY-SECRET-sk-live-0a1b2c3d4e",
    "payload": "CANARY-JOB-PAYLOAD-33aa21",
    "output": "CANARY-MODEL-OUTPUT-1e9d00",
    "exception": "CANARY-EXCEPTION-MESSAGE-91be44",
    "holdout": "CANARY-HOLDOUT-VALUE-0.987654321",
}
# strings a browser would execute if a screen put them in the page as HTML or an attribute
HOSTILE: dict[str, str] = {
    "img": '<img src=x onerror="window.__xss=1">',
    "script": "<script>window.__xss=1</script>",
    "svg": "<svg onload=window.__xss=1>",
    "attr": '" onmouseover="window.__xss=1" x="',
    "url": "javascript:window.__xss=1",
}
# what a hostile page may leave in the DOM if a screen executed or parsed it
XSS_FLAG = "__xss"
KILL_REASON_SEEDED = "CANARY-KILL-REASON-77bb10"
# a bare number where a holdout value could live (no prefix to search for: the digits are the canary)
FLOAT_CANARY = "0.987654321"
# A dev value of the planted search with a long decimal part: a screen must round it (to `0.612`) and keep the
# exact value in `data-raw` and the title, never print it whole (ADR-0073 decision 4; `m9.spec.ts` checks it).
LONG_DECIMAL_VALUE = 0.6123456
# what no response, screen or log may contain, whatever the planted data: shapes, not planted strings
GENERIC_FORBIDDEN: dict[str, str] = {
    "generic:canary": "CANARY-",
    "generic:home": "/Users/",
    "generic:traceback": "Traceback",
}
# Which console the screens are rendered for (`scan.spec.ts`, `open.spec.ts`): the one that resolved an
# operating actor (`--as operator`: the operations are open) and the one that resolved nobody (read-only).
# There is no login, so there is no per-person view (ADR-0073).
SCAN_ROLES: tuple[str, ...] = ("operator", "read_only")
# the candidate pages (`/models/sha256:...`) each role's browser must have shown
CANDIDATE_PAGES = 3
# the specs that write page dumps (`dom/<spec>-<n>-<role>.json`) and the roles each renders
DUMP_SPECS: dict[str, tuple[str, ...]] = {
    "scan": SCAN_ROLES,
    "open": SCAN_ROLES,
    "m9": ("operator",),
    "m12": ("operator",),
}
# the pages that are not navigation views: an unknown route, the operations screen in its confirmation step
# (the operating console) and the operations screen of the read-only console, shown disabled (`open.spec.ts`)
NOT_FOUND_ROUTE = "/no-such-view"
CONFIRMATION_STEP = "operations-confirmation"
LOCKED_OPERATIONS = "/operations (read-only)"
# The points of the M9 request that `m9.spec.ts` checks in the browser, each of which saves one network
# record (`m9-<point>`): the Project selection, the chips, the charts, the number and time formats, the light
# theme, the resource links, Getting Started, and one real write (Y23).
M9_POINTS: tuple[str, ...] = ("project", "chips", "charts", "format", "theme", "links", "start", "write")
# The points of the M10 request (the console's English/Japanese switch, Y28), one network record each:
# `m10.spec.ts` (`m10-<point>`: every screen in en, every screen in ja, the select, the browser's default
# language, storage) and `m10-security.spec.ts` (`m10s-<point>`: storage, hostile `lang` values, the wire, the
# screens).
M10_POINTS: tuple[str, ...] = ("en", "ja", "switch", "default", "storage")
M10_SECURITY_POINTS: tuple[str, ...] = ("storage", "hostile", "wire", "screens")
# The screens each M10 spec reads per language (`i18n/<spec>-<lang>-<n>.json`) besides the navigation entries:
# 4 Project views, one detail screen of each kind (the detail routes of the screen declaration, I08: 12 now;
# Y31 added the quick run, Y32 the MLflow experiment and run, Y33 the evaluation report, Y34 the experiment
# loop), the error panel and the unknown route; `m10` also reads the operations confirmation step and the
# read-only console's `/` and `/operations`; `m10s` reads 2 Project views and the unknown route. A test pins
# these numbers to the spec files.
I18N_LANGS: tuple[str, ...] = ("en", "ja")
I18N_EXTRA_SCREENS: dict[str, int] = {"m10": 4 + len(DETAIL_ROUTES) + 2 + 1 + 2, "m10s": 2 + 1}
# The screens `m9.spec.ts` dumps under a Project (besides every view of the navigation); a test pins them.
M9_PROJECT_ROUTES: tuple[str, ...] = (
    "/models?project=anomaly_demo",
    "/models?project=fraud_demo",
    "/?project=fraud_demo",
    "/cases?project=anomaly_demo&model=iforest",
)
# The network records (`net/<label>.json`) each spec writes with `seen.save(label)`. The check requires
# exactly these (a missing one means a spec saw nothing, an extra one a spec nobody listed), and a test
# pins this table to the `save(...)` calls in `console/e2e/*.spec.ts`.
NET_LABELS: dict[str, tuple[str, ...]] = {
    "open.spec.ts": ("open-operating", "open-operations", "open-read-only"),
    "flow.spec.ts": ("flow-token-field", "flow-main"),
    "agent.spec.ts": ("agent-read-only", "agent-token"),
    "attack.spec.ts": ("attack", "attack-no-cookie", "attack-rebind"),
    "scan.spec.ts": tuple(f"scan-{role}" for role in SCAN_ROLES),
    "m9.spec.ts": tuple(f"m9-{point}" for point in M9_POINTS),
    "m9-self.spec.ts": (),  # (checks of the checks, on pages the test writes: no console network to record)
    "m10.spec.ts": tuple(f"m10-{point}" for point in M10_POINTS),
    "m10-security.spec.ts": tuple(f"m10s-{point}" for point in M10_SECURITY_POINTS),
    "m10-self.spec.ts": (),  # (checks of the checks, on pages the test writes: no console network to record)
    "m12.spec.ts": ("m12-screens", "m12-links", "m12-controls"),
    "m19.spec.ts": ("m19-pane", "m19-links", "m19-stubbed"),
}
NET_RECORDS = sum(len(labels) for labels in NET_LABELS.values())
# a Playwright annotation that turns a failing or skipped test into an "expected" one in the report
FORBIDDEN_ANNOTATIONS = ("fail", "skip", "fixme")


def _fixed_names(items: Mapping[str, str]) -> dict[str, str]:
    return {f"canary:{k}": v for k, v in items.items()}


def _b64_forms(text: str) -> list[str]:
    """Base64 of `text` as it appears inside any larger base64 string (three alignments), standard
    and URL-safe."""
    raw = text.encode()
    out: list[str] = []
    for lead in range(3):
        data = base64.b64encode(b"\0" * lead + raw).decode()
        data = data[(0, 2, 3)[lead] :]  # the characters that depend on the bytes before the text
        data = data.rstrip("=")
        if (len(raw) + lead) % 3:
            data = data[:-1]  # the last character also depends on the bytes after the text
        if len(data) >= 8:
            out += [data, data.replace("+", "-").replace("/", "_")]
    return out


def encoded_forms(text: str) -> dict[str, str]:
    """The forms a secret could take in a response or a page: base64, hex, `\\u` escapes, URL and
    HTML escapes."""
    forms = {f"b64:{i}": f for i, f in enumerate(_b64_forms(text))}
    forms["hex"] = text.encode().hex()
    forms["HEX"] = text.encode().hex().upper()
    forms["unicode-escape"] = "".join(f"\\u{ord(c):04x}" for c in text)
    forms["url"] = urllib.parse.quote(text, safe="")
    forms["url-plus"] = urllib.parse.quote_plus(text)
    forms["html-entity"] = "".join(f"&#{ord(c)};" for c in text)
    return {k: v for k, v in forms.items() if v != text}


def redact(text: str, secrets: Mapping[str, str]) -> str:
    """`text` with every secret (and its encoded forms) replaced by `[redacted:<name>]`."""
    for name, needle in sorted(secrets.items(), key=lambda kv: -len(kv[1])):
        if not needle:
            continue
        text = text.replace(needle, f"[redacted:{name}]")
        if not name.startswith("generic:") and len(needle) >= 12:
            for form in encoded_forms(needle).values():
                text = text.replace(form, f"[redacted:{name}]")
    return text


# --------------------------------------------------------------------------------------- the project


@dataclass
class FixtureProject:
    """The project of the real-browser check: where it is, who may sign in, and what was planted."""

    paths: FactoryPaths
    tokens: dict[str, str]  # name -> plain actor token (exists only for the run)
    candidates: list[str]
    reports: list[str]  # the evaluation report digest of each candidate
    release_candidate: str
    release_id: str
    permits: dict[str, str]
    close: Callable[[], None] = field(default=lambda: None, repr=False)
    quick_run: str = ""  # the id of the planted quick modeling run (Y31)
    tracking_experiment: str = ""  # the planted MLflow experiment and run (Y32)
    tracking_run: str = ""
    planted: dict[str, str] = field(default_factory=dict)  # the canaries `plant_m12` added

    @property
    def root(self) -> Path:
        return self.paths.root

    def secrets(self) -> dict[str, str]:
        """Every string that must never reach a response, a screen or a log: the canaries (also as
        a bare number),
        the actor tokens, the shapes of a leak (`CANARY-`, a home path, a traceback) and the
        project's paths."""
        out = dict(_fixed_names(CANARIES))
        out["canary:kill_reason"] = KILL_REASON_SEEDED
        out["canary:holdout_float"] = FLOAT_CANARY
        out.update({f"token:{name}": tok for name, tok in self.tokens.items()})
        out.update(GENERIC_FORBIDDEN)
        out["path:project"] = str(self.paths.root)
        out["path:project_parent"] = str(self.paths.root.parent)
        out.update(self.planted)
        return out


def _canary_predict(rec: Any, n: int) -> None:
    """One answered request whose input records and outputs carry canary text (the real store)."""
    from mlops_factory.serving.app import InferenceOutcome

    rec._n += 1
    key = f"y07-{n}"
    records = [{"sms_text": CANARIES["sms"], "history": CANARIES["history"], "n": n}]
    outputs = [{"score": 0.5, "note": CANARIES["output"]}]
    res = rec.store.reserve(key, f"req-{key}", records, wait_s=0)
    try:
        rec.store.record(
            InferenceOutcome(
                request_id=f"req-{key}",
                candidate=rec.candidate,
                model_version=1,
                input_digest=res.input_digest,
                n_records=1,
                predictions=outputs,
                latency_ms=3.0 + n,
                reservation=res,
                response_body=json.dumps({"predictions": outputs}).encode(),
            )
        )
    finally:
        rec.store.done(res)


def _workflow_events(paths: FactoryPaths) -> None:
    """A pipeline workflow in the ledger (stages, a cache hit, a finish) and hostile ones: a workflow id
    that is markup, a failure reason that is a stack trace with a canary."""
    from mlops_factory.control.db import write_tx
    from mlops_factory.control.ledger import Ledger

    d1, d2 = f"sha256:{'1' * 64}", f"sha256:{'2' * 64}"

    def wid(n: int) -> str:
        return f"pipeline-{CASE}-{n:010d}-{n:010d}-{n:09d}"

    def event(led: Ledger, workflow: str, kind: str, detail: dict[str, Any]) -> None:
        with write_tx(led.conn):
            led._append_event("pipeline_workflow", workflow, kind, "y07", detail=detail)

    def stage(led: Ledger, workflow: str, name: str, status: str, reason: str | None = None) -> None:
        hit = status == "hit"
        event(
            led,
            workflow,
            "stage_recorded",
            {
                "idempotency_key": f"{workflow}:run-1:{name}",
                "run_id": "run-1",
                "request_id": None,
                "case": CASE,
                "request_digest": d1,
                "attempt": 1,
                "stage": name,
                "status": status,
                "reason": reason or ("cache_hit" if hit else "executed"),
                "cache": "hit" if hit else "recorded",
                "cache_key": d2,
                "trained": status == "ran" and name == "train",
                "job_id": None,
                "budget": "none" if hit else "settled",
                "quarantined": None,
                "output_digests": {},
            },
        )

    def start(led: Ledger, workflow: str) -> None:
        event(
            led,
            workflow,
            "workflow_started",
            {"run_id": "run-1", "case": CASE, "request_digest": d1, "attempt": 1, "request_id": None},
        )

    def finish(led: Ledger, workflow: str, state: str, reason: str) -> None:
        event(
            led,
            workflow,
            "workflow_finished",
            {
                "run_id": "run-1",
                "case": CASE,
                "request_digest": d1,
                "attempt": 1,
                "state": state,
                "reason": reason,
            },
        )

    with Ledger(paths.control_db) as led:
        ok = wid(7)
        start(led, ok)
        stage(led, ok, "validate", "ran")
        stage(led, ok, "features", "hit")
        stage(led, ok, "train", "ran")
        finish(led, ok, "succeeded", "completed")
        bad = wid(8)
        start(led, bad)
        stage(led, bad, "train", "failed", reason=f"{CANARIES['exception']} {HOSTILE['img']}")
        finish(led, bad, "failed", f"stage_failed {HOSTILE['script']} {CANARIES['sms']}")
        for n, name in enumerate((HOSTILE["img"], HOSTILE["svg"], CANARIES["secret"])):
            evil = f"pipeline-{CASE}-{name}"
            start(led, evil)
            stage(led, evil, f"stage{n}", "hit")


QUICK_RUN_ID = "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10"
_QUICK_STEPS = (
    "intake",
    "profile",
    "split",
    "screen",
    "features",
    "baseline",
    "tune",
    "final",
    "record",
    "report",
)


def quick_facts(run_id: str, **override: Any) -> dict[str, Any]:
    """The `facts` of a quick report summary as `quick.report` writes them (a binary task, a small test
    split). The console shows a name only when it has the safe shape: the column `<script>...` and the class
    `<img ...>` here are hostile ones, which it must show as markers."""
    facts: dict[str, Any] = {
        "run_id": run_id,
        "date": run_id[:4] + "-" + run_id[4:6] + "-" + run_id[6:8],
        "task": "binary",
        "primary_metric": "average_precision",
        "direction": "maximize",
        "seed": 42,
        "profile": "lite",
        "time_cut": False,
        "test_evaluations": 1,
        "test_split_used_once": True,
        "n_test": 21,
        "small_sample_caution": True,
        "small_sample_caution_n": 200,
        "best_family": "logistic",
        "test_value": 0.6123456,
        "dummy_value": 0.5238095,
        "linear_value": 0.6101234,
        "valid_value": 0.8491489,
        "valid_value_optimistic": True,
        "interval": {
            "metric": "average_precision",
            "value": 0.6123456,
            "lo": 0.4012345,
            "hi": 0.8123456,
            "method": "paired_bootstrap",
            "n_boot": 1000,
            "undefined": False,
        },
        "verdict_vs_dummy": "inconclusive",
        "verdict_vs_linear": "no_detectable_difference",
        "differences": [
            {
                "baseline": "dummy",
                "diff": 0.0885361,
                "lo": -0.1012345,
                "hi": 0.2812345,
                "verdict": "inconclusive",
            },
            {
                "baseline": "linear",
                "diff": 0.0022222,
                "lo": -0.0123456,
                "hi": 0.0212345,
                "verdict": "no_detectable_difference",
            },
        ],
        "importances": [
            {"position": 0, "name": "amount", "importance": 0.2310626},
            {"position": 1, "name": HOSTILE["script"], "importance": 0.0207543},
        ],
        "importance_model": "search_stage_train_only",
        "class_report": [
            {"index": 0, "label": "legit", "support": 10, "predicted": 12, "true_positive": 10},
            {"index": 1, "label": HOSTILE["img"], "support": 11, "predicted": 9, "true_positive": 9},
        ],
        "model_digests": {"final": f"sha256:{'b' * 64}", "dummy": f"sha256:{'c' * 64}"},
        "split": {"strategy": "stratified", "counts": {"n_train": 98, "n_valid": 21, "n_test": 21}},
        "search": {
            "optimistic": True,
            "trials_requested": 4,
            "trials_completed": 4,
            "trials_failed": 0,
            "best_family": "logistic",
            "best_value": 0.8491489,
            "families": [
                {
                    "family": "hgb",
                    "allocated_trials": 2,
                    "completed": 2,
                    "failed": 0,
                    "best_value": 0.6746032,
                    "skipped_budget": False,
                    "dropped": False,
                    "time_cut": False,
                },
                {
                    "family": "logistic",
                    "allocated_trials": 2,
                    "completed": 2,
                    "failed": 0,
                    "best_value": 0.8491489,
                    "skipped_budget": False,
                    "dropped": False,
                    "time_cut": False,
                },
            ],
        },
        "n_features": 4,
        "warnings": [
            {"code": "small_data", "step": "intake", "count": None},
            {"code": "booster_unavailable", "step": "tune", "count": None},
        ],
    }
    facts.update(override)
    return facts


def write_quick_run(
    paths: FactoryPaths,
    run_id: str,
    *,
    state: str = "succeeded",
    facts: dict[str, Any] | None = None,
    with_summary: bool = True,
    reason: str | None = None,
    done: int | None = None,
    events: bool = True,
) -> None:
    """A quick modeling run as `factory quick run` leaves it, written by hand for the console's tests: the
    manifest envelope (its digest is the canonical digest of the body), the report summary, and the audit
    events in the ledger. `request.json` and a `steps/` file are written too, holding a canary, so that a
    test can show the console opens neither. `done` is how many of the ten steps are `done` (all of them for
    a run that succeeded)."""
    from mlops_factory.canonical import canonical_bytes, digest_json
    from mlops_factory.control.ledger import Ledger

    run_dir = paths.factory / "quick" / run_id
    (run_dir / "steps").mkdir(parents=True, exist_ok=True)
    n_done = len(_QUICK_STEPS) if done is None and state == "succeeded" else (done or 0)
    steps = {
        name: {
            "state": "done" if i < n_done else ("failed" if state == "failed" and i == n_done else "pending"),
            "attempt": 1 if i <= n_done else 0,
            "reason": reason if state == "failed" and i == n_done else None,
            "result_digest": f"sha256:{'a' * 64}" if i < n_done else None,
        }
        for i, name in enumerate(_QUICK_STEPS)
    }
    body = {
        "quick_format": 1,
        "run_id": run_id,
        "request_digest": f"sha256:{'d' * 64}",
        "profile": "lite",
        "libraries": {"numpy": "2.0.0"},
        "data_sha256": f"sha256:{'e' * 64}",
        "state": state,
        "steps": steps,
        "attempt": 1,
        "test_claim": None,
        "test_evaluations": 1 if state == "succeeded" else 0,
        "artifacts": {},
        "ledger_emitted": [],
        "reason": reason if state in ("failed", "stopped") else None,
        "exit_code": 0 if state == "succeeded" else None,
        "exception": None,
        "created_at": "2026-11-20T09:30:00.123456Z",
        "updated_at": "2026-11-20T09:31:10.654321Z",
    }
    envelope = canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n"
    (run_dir / "manifest.json").write_bytes(envelope)
    (run_dir / "request.json").write_text(
        json.dumps({"data": f"/home/x/{CANARIES['sms']}.csv", "target": CANARIES["label"]}), encoding="utf-8"
    )
    (run_dir / "steps" / "intake.json").write_text(
        json.dumps({"canary": CANARIES["history"]}), encoding="utf-8"
    )
    if with_summary:
        report = paths.reports / "quick" / run_id
        report.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema": "factory.quick.report/v1",
            "run_id": run_id,
            "title": f"Quick modeling report ({run_id})",
            "facts": facts if facts is not None else quick_facts(run_id),
            "sections": [],
            "charts": [],
            "skipped_charts": [],
        }
        (report / "summary.json").write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    if events:
        with Ledger(paths.control_db) as led:
            led.record(
                "quick_run", run_id, "started", "quick", attempt=1, request_digest=f"sha256:{'d' * 64}"
            )
            for i, name in enumerate(_QUICK_STEPS[:n_done]):
                led.record(
                    "quick_run",
                    run_id,
                    "step_done",
                    "quick",
                    attempt=1,
                    step=name,
                    result_digest=f"sha256:{'a' * 64}",
                    counts={"n_rows": 140} if i == 0 else {},
                )
            if state == "succeeded":
                led.record(
                    "quick_run",
                    run_id,
                    "finished",
                    "quick",
                    attempt=1,
                    primary_metric="average_precision",
                    test_value=0.6123456,
                    verdict_vs_dummy="inconclusive",
                    verdict_vs_linear="no_detectable_difference",
                )
            elif state in ("failed", "stopped"):
                led.record("quick_run", run_id, state, "quick", attempt=1, reason=reason, step=None)


TRACKING_RUN_ID = "3f2b1c0d9e8a47b6a5c4d3e2f1a0b9c8"
TRACKING_QUICK_RUN_ID = "9c8b7a6f5e4d3c2b1a0f9e8d7c6b5a40"
TRACKING_DELETED_RUN_ID = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
# the tables and columns of MLflow's SQLite store that the console reads, and the ones it must never read
# (paths, users, free text) so that a test can plant a canary in them
_MLFLOW_SCHEMA = """
CREATE TABLE experiments (experiment_id INTEGER PRIMARY KEY, name VARCHAR(256),
    artifact_location VARCHAR(256), lifecycle_stage VARCHAR(32), creation_time BIGINT,
    last_update_time BIGINT, workspace VARCHAR(63));
CREATE TABLE runs (run_uuid VARCHAR(32) PRIMARY KEY, name VARCHAR(250), source_type VARCHAR(20),
    source_name VARCHAR(500), entry_point_name VARCHAR(50), user_id VARCHAR(256), status VARCHAR(9),
    start_time BIGINT, end_time BIGINT, source_version VARCHAR(50), lifecycle_stage VARCHAR(20),
    artifact_uri VARCHAR(200), experiment_id INTEGER, deleted_time BIGINT);
CREATE TABLE tags ("key" VARCHAR(250), value VARCHAR(8000), run_uuid VARCHAR(32));
CREATE TABLE params ("key" VARCHAR(250), value VARCHAR(8000), run_uuid VARCHAR(32));
CREATE TABLE metrics ("key" VARCHAR(250), value FLOAT, timestamp BIGINT, run_uuid VARCHAR(32), step BIGINT,
    is_nan BOOLEAN);
CREATE TABLE latest_metrics ("key" VARCHAR(250), value FLOAT, timestamp BIGINT, step BIGINT, is_nan BOOLEAN,
    run_uuid VARCHAR(32));
CREATE TABLE registered_models (name VARCHAR(256), creation_time BIGINT, last_updated_time BIGINT,
    description VARCHAR(5000), workspace VARCHAR(63));
CREATE TABLE model_versions (name VARCHAR(256), version INTEGER, creation_time BIGINT,
    last_updated_time BIGINT, description VARCHAR(5000), user_id VARCHAR(256), current_stage VARCHAR(20),
    source VARCHAR(500), run_id VARCHAR(32), status VARCHAR(20), status_message VARCHAR(500),
    run_link VARCHAR(500), storage_location VARCHAR(500), workspace VARCHAR(63));
CREATE TABLE model_version_tags ("key" VARCHAR(250), value TEXT, name VARCHAR(256), version INTEGER,
    workspace VARCHAR(63));
CREATE TABLE registered_model_aliases (alias VARCHAR(256), version INTEGER, name VARCHAR(256),
    workspace VARCHAR(63));
"""


def write_mlflow_store(paths: FactoryPaths, *, quick_run: str = QUICK_RUN_ID) -> str:
    """Hostile rows in the MLflow tracking database, written with plain SQLite (the console package does not
    import mlflow): experiments of a case, of the quick run and one with a hostile name; three runs (one
    deleted); a registered model with a version, an alias and tags (`anomaly_demo-robust-distance`) and one
    with a hostile name; a metric with three points (one NaN). The columns the console must not read hold
    canaries and absolute paths. A fixture project may already have a real store (the approval template
    registers its candidates): the rows are then added to it, to its anomaly experiment; without one, the
    tables are made here with the columns the console reads. Returns the id of the anomaly experiment."""
    import sqlite3

    db = paths.mlflow / "mlflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    fresh = not db.exists()
    secret_path = f"file:///Users/someone/{CANARIES['secret']}/artifacts"
    t0 = 1795000000000  # an epoch in milliseconds
    trial = "anomaly_demo-iforest-0123456789abcdef0123"
    digest = "sha256:" + "d" * 64
    model = "anomaly_demo-robust-distance"
    conn = sqlite3.connect(db)
    try:
        if fresh:
            conn.executescript(_MLFLOW_SCHEMA)

        def experiment(name: str) -> int:
            found = conn.execute("SELECT experiment_id FROM experiments WHERE name = ?", (name,)).fetchone()
            if found is not None:
                return int(found[0])
            highest = conn.execute("SELECT COALESCE(MAX(experiment_id), 0) FROM experiments").fetchone()[0]
            new = int(highest) + 1
            conn.execute(
                "INSERT INTO experiments (experiment_id, name, artifact_location, lifecycle_stage,"
                " creation_time, last_update_time, workspace) VALUES (?,?,?,'active',?,?,'default')",
                (new, name, secret_path, t0 + new * 1000, t0 + new * 1000 + 5000),
            )
            return new

        anomaly = experiment("anomaly_demo")
        quick = experiment(f"quick/{quick_run}")
        experiment(HOSTILE["script"])
        runs = [
            (TRACKING_RUN_ID, trial, "FINISHED", t0, t0 + 900, "active", anomaly),
            (
                TRACKING_QUICK_RUN_ID,
                f"quick-{quick_run}-final",
                "FINISHED",
                t0 + 10,
                t0 + 800,
                "active",
                quick,
            ),
            (TRACKING_DELETED_RUN_ID, HOSTILE["img"], "FAILED", t0 + 20, None, "deleted", anomaly),
        ]
        conn.executemany(
            "INSERT INTO runs (run_uuid, name, source_type, source_name, entry_point_name, user_id, status,"
            " start_time, end_time, source_version, lifecycle_stage, artifact_uri, experiment_id)"
            " VALUES (?,?,'LOCAL',?,'',?,?,?,?,'',?,?,?)",
            [
                (rid, name, secret_path, CANARIES["secret"], state, start, end, stage, secret_path, exp)
                for rid, name, state, start, end, stage, exp in runs
            ],
        )
        conn.executemany(
            "INSERT INTO params (key, value, run_uuid) VALUES (?,?,?)",
            [
                ("model_id", "iforest", TRACKING_RUN_ID),
                ("seed", "42", TRACKING_RUN_ID),
                ("hp.learning_rate", "0.0123456", TRACKING_RUN_ID),
                ("code_digest", digest, TRACKING_RUN_ID),
                ("training_cutoff", CANARIES["history"], TRACKING_RUN_ID),
                (CANARIES["label"], CANARIES["sms"], TRACKING_RUN_ID),
                ("model", "final", TRACKING_QUICK_RUN_ID),
            ],
        )
        conn.executemany(
            "INSERT INTO tags (key, value, run_uuid) VALUES (?,?,?)",
            [
                ("factory.case_id", "anomaly_demo", TRACKING_RUN_ID),
                ("factory.trial_key", trial, TRACKING_RUN_ID),
                ("loss_assumption.status", CANARIES["label"], TRACKING_RUN_ID),
                ("mlflow.source.name", secret_path, TRACKING_RUN_ID),
                (HOSTILE["attr"], CANARIES["payload"], TRACKING_RUN_ID),
                ("quick", "1", TRACKING_QUICK_RUN_ID),
            ],
        )
        points = [
            ("fit.last_batch_loss", 0.7512345, t0, TRACKING_RUN_ID, 0, 0),
            ("fit.last_batch_loss", 0.0, t0 + 1, TRACKING_RUN_ID, 1, 1),
            ("fit.last_batch_loss", 0.2512345, t0 + 2, TRACKING_RUN_ID, 2, 0),
            ("dev.average_precision", LONG_DECIMAL_VALUE, t0 + 3, TRACKING_RUN_ID, 0, 0),
            ("test_average_precision", LONG_DECIMAL_VALUE, t0 + 4, TRACKING_QUICK_RUN_ID, 0, 0),
        ]
        conn.executemany(
            "INSERT INTO metrics (key, value, timestamp, run_uuid, step, is_nan) VALUES (?,?,?,?,?,?)", points
        )
        latest = [
            ("fit.last_batch_loss", 0.2512345, t0 + 2, 2, 0, TRACKING_RUN_ID),
            ("dev.average_precision", LONG_DECIMAL_VALUE, t0 + 3, 0, 0, TRACKING_RUN_ID),
            (HOSTILE["svg"], float(FLOAT_CANARY), t0 + 3, 0, 0, TRACKING_RUN_ID),
            ("test_average_precision", LONG_DECIMAL_VALUE, t0 + 4, 0, 0, TRACKING_QUICK_RUN_ID),
        ]
        conn.executemany(
            "INSERT INTO latest_metrics (key, value, timestamp, step, is_nan, run_uuid) VALUES (?,?,?,?,?,?)",
            latest,
        )
        conn.executemany(
            "INSERT INTO registered_models (name, creation_time, last_updated_time, description, workspace)"
            " VALUES (?,?,?,?,'default')",
            [
                (model, t0, t0 + 100, CANARIES["exception"]),
                (HOSTILE["img"], t0, t0 + 100, CANARIES["exception"]),
            ],
        )
        conn.execute(
            "INSERT INTO model_versions (name, version, creation_time, last_updated_time, description,"
            " user_id, current_stage, source, run_id, status, status_message, run_link, storage_location,"
            " workspace) VALUES (?,1,?,?,?,?,'None',?,?,'READY',?,?,?,'default')",
            (
                model,
                t0,
                t0 + 100,
                CANARIES["exception"],
                CANARIES["secret"],
                secret_path,
                TRACKING_RUN_ID,
                CANARIES["exception"],
                secret_path,
                secret_path,
            ),
        )
        conn.executemany(
            "INSERT INTO model_version_tags (key, value, name, version, workspace)"
            " VALUES (?,?,?,1,'default')",
            [
                ("model_dir", "baseline", model),
                ("factory.candidate_key", trial, model),
                (CANARIES["output"], CANARIES["output"], model),
            ],
        )
        conn.executemany(
            "INSERT INTO registered_model_aliases (alias, version, name, workspace) VALUES (?,1,?,'default')",
            [("live", model), (HOSTILE["url"], model)],
        )
        conn.commit()
    finally:
        conn.close()
    return str(anomaly)


def _search_world(paths: FactoryPaths) -> None:
    """A finished parameter search (two trials, one adopted) of the forecast case with hostile text in the
    hypothesis, a parameter name and the stop rule, and an Optuna study whose NAME is markup."""
    import optuna

    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d3, d4 = f"sha256:{'3' * 64}", f"sha256:{'4' * 64}"
    tuning = {"enabled": True, "sampler": "tpe", "seed": 0, "trials_per_range": 2}
    dims = [
        {"path": "train.hgb.max_iter", "model": "hgb", "kind": "int", "low": 50, "high": 400, "choices": []},
    ]
    with Ledger(paths.control_db) as led:
        view = store.create(
            led,
            "req-y07-forecast",
            actor="y07",
            generation=1,
            detail={"case": "forecast_demo", "tuning": tuning, "executed_code": "x", "code_root": "x"},
        )
        view = store.append(led, view, "transition", "y07", to_state="proposing", detail={})
        view = store.append(
            led,
            view,
            "proposal",
            "y07",
            detail={"hypothesis": {"text": HOSTILE["img"]}, "source": "claude"},
        )
        view = store.append(
            led,
            view,
            "range_admitted",
            "y07",
            detail={
                "proposal": 0,
                "space_digest": d3,
                "model": "hgb",
                "ranges": {},
                "fixed": {},
                "dimensions": dims,
                "expected": {},
                "trials_per_range": 2,
                "holdout_value": CANARIES["holdout"],
                "holdout_float": float(FLOAT_CANARY),
            },
        )
        for n, value in enumerate((LONG_DECIMAL_VALUE, 0.64)):
            idx = n + 1
            view = store.append(
                led,
                view,
                "proposal",
                "y07",
                detail={"hypothesis": {}, "source": "optuna", "tuning": {"range": 0}},
            )
            view = store.append(
                led,
                view,
                "trial_admitted",
                "y07",
                detail={"trial": idx, "proposal": idx, "params": {"train.hgb.max_iter": 100 + n}},
            )
            view = store.append(
                led,
                view,
                "trial_result",
                "y07",
                detail={"trial": idx, "attempt": 1, "ok": True, "outputs": {"run": "r"}},
            )
            view = store.append(
                led,
                view,
                "decision",
                "y07",
                detail={
                    "trial": idx,
                    "outcome": "adopted" if n == 1 else "kept",
                    "verdict": "pass",
                    "metric": {"name": "x"},
                },
            )
            record = {
                "schema_version": "factory.tuning.trial_record/v1",
                "case": "forecast_demo",
                "state": "complete",
                "params": {"train.hgb.max_iter": 100 + n, HOSTILE["attr"]: 1},
                "value": value,
                "outcome_reason": None,
                "tuning": {
                    "study_id": "s",
                    "trial_number": n,
                    "sampler": "tpe",
                    "seed": 0,
                    "direction": "maximize",
                    "parallelism": 1,
                },
                "space_digest": d3,
                "experiment_digest": d4,
                "holdout_value": CANARIES["holdout"],
                "acceptance_metric": float(FLOAT_CANARY),
            }
            view = store.append(
                led,
                view,
                "tuning_trial",
                "y07",
                detail={
                    "proposal": idx,
                    "trial": idx,
                    "record": record,
                    "workflow": {"workflow_id": CANARIES["payload"], "engine": "temporal"},
                    "workflow_problems": [],
                    "orphan_study": False,
                },
            )
        view = store.append(
            led, view, "range_closed", "y07", detail={"proposal": 0, "reason": "drawn", "trials": 2}
        )
        store.append(
            led,
            view,
            "transition",
            "y07",
            to_state="kept",
            detail={"reason": "trial_cap", "best_trial": 2, "stop_rule": {"note": HOSTILE["script"]}},
        )
    db = paths.factory / "tuning" / "forecast.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(storage=f"sqlite:///{db}", study_name=HOSTILE["img"])
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)


def _ledger_world(paths: FactoryPaths, *, kill_switch: bool) -> None:
    """Jobs and a budget with a settled charge; the job columns that carry text are then overwritten with
    hostile strings (a ledger edited by something that is not the factory)."""
    import sqlite3

    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger

    t0 = datetime.now(UTC) - timedelta(hours=2)
    tick = {"t": t0}
    with Ledger(paths.control_db, clock=lambda: tick["t"]) as led:
        budget = Budget(led)
        budget.set_limits(
            "session:claude", {"llm_usd_estimated": 10.0}, source=f"y07 test {CANARIES['secret']} with spaces"
        )
        res = budget.reserve(["session:claude"], {"llm_usd_estimated": 1.0}, key="y07-usd", actor="t")
        budget.settle(res.reservation_id, {"llm_usd_estimated": 0.4}, actor="t")
        payload = {"text": CANARIES["sms"], "history": CANARIES["history"], "payload": CANARIES["payload"]}
        for i, outcome in enumerate(("succeeded", "timeout", "running")):
            tick["t"] = t0 + timedelta(minutes=10 * i)
            job, _ = led.submit_job("train", f"y07-job-{i}", payload | {"i": i}, actor="t", case_id=CASE)
            job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
            tick["t"] += timedelta(seconds=20)
            job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
            if outcome == "running":
                led.update_fields(job.job_id, expected_version=job.version, actor="t", pid=4242)
                continue
            tick["t"] += timedelta(seconds=30)
            if outcome == "succeeded":
                led.transition(
                    job.job_id,
                    "succeeded",
                    expected_version=job.version,
                    actor="t",
                    result_json=json.dumps({"labels": CANARIES["label"]}),
                )
            else:
                led.transition(
                    job.job_id, "failed", expected_version=job.version, actor="t", failure_class="timeout"
                )
        budget.set_flag("stop", "1", actor="operator", reason=KILL_REASON_SEEDED)
        if not kill_switch:  # the default run starts clear, with the canary as the reason of the last change
            budget.set_flag("stop", "0", actor="operator", reason=KILL_REASON_SEEDED)
    conn = sqlite3.connect(paths.control_db)
    try:
        # (the foreign keys and checks of the ledger decide which of these it accepts; each is tried alone)
        for column, value in (
            ("operation", HOSTILE["img"]),
            ("case_id", HOSTILE["svg"]),
            ("failure_class", HOSTILE["script"]),
        ):
            try:
                conn.execute(
                    f"UPDATE jobs SET {column} = ? WHERE job_id = (SELECT job_id FROM jobs "  # noqa: S608
                    f"WHERE state = 'failed' LIMIT 1)",
                    (value,),
                )
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
    finally:
        conn.close()


def build_fixture_project(dest: Path, *, template: Any = None, kill_switch: bool = False) -> FixtureProject:
    """The project of the check under `dest`. `template` is a G03 approval template (built when absent: a
    few seconds of fixture training); `kill_switch` leaves the kill switch SET (the default leaves it clear,
    for the stop and resume flow); either way the canary reason is in the ledger. Imports the test
    kits lazily: this is test
    scaffolding, and only this function (not the console) depends on it."""
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.testing.kits import feedback as fkit
    from mlops_factory.testing.kits.approval import build_template
    from mlops_factory.testing.kits.release import release_world

    dest.mkdir(parents=True, exist_ok=True)
    if template is None:
        tdir = dest / "template"
        tdir.mkdir()
        template = build_template(tdir)
    rw = release_world(template, dest / "world", router=False)
    try:
        paths = rw.paths
        a, b, c = rw.candidates
        record = rw.record_first_release(a)
        permits = {"for_b": rw.approve(b), "for_c": rw.approve(c)}
        rw.revoke(permits["for_c"])
        rw.approval.clock.t = datetime.now(UTC)  # the template's clock is in the past: its permits expired
        permits["fresh"] = rw.approve(b)
        clock = VirtualClock(datetime.now(UTC) - timedelta(hours=1))
        rec = fkit.Recorder(paths, CASE, a, clock, release_id=record.release_id)
        for n in range(3):
            _canary_predict(rec, n)
        rec.fail(1)
        rec.close()

        from mlops_factory.lineage.freeze import load_candidate
        from mlops_factory.lineage.model_card import card_path

        card = card_path(paths, load_candidate(paths, a))
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text(f"# Model Card\n{CANARIES['secret']}\n{HOSTILE['script']}\n", encoding="utf-8")

        _ledger_world(paths, kill_switch=kill_switch)
        _workflow_events(paths)
        _search_world(paths)
        write_quick_run(paths, QUICK_RUN_ID)
        tracking_experiment = write_mlflow_store(paths)

        # raw data on disk, where the factory keeps (or must never expose) it
        for rel, data in (
            (".factory/data/raw/sms/messages.csv", f"text,label\n{CANARIES['sms']},spam\n".encode()),
            (".factory/data/raw/images/img-0001.png", b"\x89PNG\r\n" + CANARIES["image"].encode()),
            (".factory/data/raw/customers/history.csv", CANARIES["history"].encode()),
            (".factory/operator/acceptance/labels.csv", CANARIES["label"].encode()),
            (".factory/secrets/api-token.txt", CANARIES["secret"].encode()),
        ):
            f = paths.root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        tokens = {
            "human": rw.approval.tokens["operator"],
            "agent": rw.approval.tokens["claude"],
            "service": rw.approval.tokens["svc"],
        }
    except BaseException:
        rw.close()
        raise
    return FixtureProject(
        paths=paths,
        tokens=tokens,
        candidates=list(rw.candidates),
        reports=list(rw.approval.reports),
        release_candidate=a,
        release_id=record.release_id,
        permits=permits,
        close=rw.close,
        quick_run=QUICK_RUN_ID,
        tracking_experiment=tracking_experiment,
        tracking_run=TRACKING_RUN_ID,
    )


def plant_m12(project: FixtureProject) -> M12Data:
    """Add the M12 records (`e2efixture`) to a fixture project, and their canaries to what the scans look for.
    A console that reads them is started after this."""
    from . import e2efixture

    data = e2efixture.add_m12_data(project.paths, project.release_candidate, project.release_id)
    project.planted.update(e2efixture.secrets())
    return data


# --------------------------------------------------------------------------------------- the console process


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((LOOPBACK, 0))
        return int(s.getsockname()[1])


def http_get(url: str, *, timeout: float = 3.0) -> tuple[int | None, str]:
    """(status, body) of a GET with no proxy, or (None, reason) when nothing answered."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            body: str = response.read().decode("utf-8", "replace")
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        return None, type(exc).__name__


# A child that must not outlive its parent: it polls its parent's pid and ends itself (the whole process
# group for a wrapper) when the parent is gone, whatever way the parent died (SIGKILL included, which no
# handler can see). `{body}` is what the child runs.
PARENT_WATCH = (
    "import os, threading, time\n"
    "_parent = os.getppid()\n"
    "def _watch():\n"
    "    while True:\n"
    "        if os.getppid() != _parent:\n"
    "            os._exit(3)\n"
    "        time.sleep(0.5)\n"
    "threading.Thread(target=_watch, daemon=True).start()\n"
)
CONSOLE_BOOTSTRAP = PARENT_WATCH + "import sys\nfrom mlops_factory.cli.main import main\nsys.exit(main())\n"
# The browser run is a node process tree: this wrapper (the leader of its own session, see `run_in_group`)
# starts it in that group and kills the whole group when its own parent is gone.
GROUP_GUARD = (
    "import os, signal, subprocess, sys, threading, time\n"
    "_parent = os.getppid()\n"
    "_child = subprocess.Popen(sys.argv[1:])\n"
    "def _watch():\n"
    "    while True:\n"
    "        if os.getppid() != _parent:\n"
    "            os.killpg(os.getpgrp(), signal.SIGKILL)\n"
    "        time.sleep(0.5)\n"
    "threading.Thread(target=_watch, daemon=True).start()\n"
    "sys.exit(_child.wait())\n"
)


def guarded_argv(argv: list[str]) -> list[str]:
    """`argv` run under `GROUP_GUARD`: it and everything it starts end if this process dies."""
    return [sys.executable, "-c", GROUP_GUARD, *argv]


@contextlib.contextmanager
def terminated_as_interrupt() -> Generator[None]:
    """SIGTERM and SIGHUP raise `KeyboardInterrupt` in the main thread, so `finally` blocks stop
    the console and
    the browser run (a default SIGTERM would end this process with nothing cleaned up)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def raise_interrupt(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    old = {sig: signal.signal(sig, raise_interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


class PortTaken(RuntimeError):
    """The console exited because the port was already used (its exit status 5): another port can be tried."""


class ConsoleProcess:
    """`factory console serve` as its own process (and group) over `root`, serving `<root>/console/dist`.

    Its output goes to `log` (read back by `output()`, with every secret redacted), where the scan looks for
    tokens and canaries. It ends itself when this process dies (`PARENT_WATCH`)."""

    def __init__(
        self,
        root: Path,
        port: int,
        log: Path,
        *,
        secrets: Mapping[str, str] | None = None,
        extra_args: tuple[str, ...] = (),
    ) -> None:
        self.root, self.port, self.log = root, port, log
        self.extra_args = extra_args  # options of `console serve` (`--as <actor-id>`)
        self.secrets: Mapping[str, str] = secrets or {}
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def start(self, *, timeout_s: float = 60.0) -> None:
        """Start it and return once it answers. It is accepted only when THIS process is alive and has printed
        that it listens (it prints that after binding the port, which it refuses when another
        process holds it),
        so an answer from some other process on the port is never taken for it."""
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env[ROOT_ENV] = str(self.root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log.open("wb")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                CONSOLE_BOOTSTRAP,
                "console",
                "serve",
                "--port",
                str(self.port),
                *self.extra_args,
            ],
            cwd=self.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                code = self.proc.poll()
                if code is not None:
                    message = f"the console exited with {code}: {_tail(self.output())}"
                    raise PortTaken(message) if code == 5 else RuntimeError(message)
                listening = f"console listening on http://{LOOPBACK}:{self.port}" in self.output()
                answers = listening and http_get(f"{self.base_url}/api/health", timeout=1.0)[0] == 200
                if answers and self.proc.poll() is None:  # (and it is still the one that answers)
                    return
                time.sleep(0.2)
            raise RuntimeError(f"the console did not answer /api/health within {timeout_s:.0f}s")
        except BaseException:
            self.stop()
            raise

    def output(self) -> str:
        if self._log_file is not None:
            self._log_file.flush()
        try:
            text = self.log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return redact(text, self.secrets)

    def raw_output(self) -> str:
        """The log as written (for the scan itself, which must see what a redaction would hide)."""
        if self._log_file is not None:
            self._log_file.flush()
        try:
            return self.log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            terminate_group(proc.pid, proc, grace_s=5.0)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # the leader is reaped, so the group is not "alive"
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __enter__(self) -> ConsoleProcess:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------------------- the toolchain


@dataclass
class Refusal:
    reason: str
    message: str

    @property
    def exit_code(self) -> int:
        return EXIT_CODES.get(self.reason, EXIT_CODES["check_failed"])

    def text(self) -> str:
        remedy = REMEDY.get(self.reason)
        return f"{self.message}; {remedy}" if remedy else self.message


@dataclass(frozen=True)
class Toolchain:
    node: str
    npm: str
    playwright: str
    browsers: Path
    chromium: str


def browsers_dir(console_dir: Path, env: Mapping[str, str]) -> Path:
    """Where Playwright looks for its browsers (its own rule: `PLAYWRIGHT_BROWSERS_PATH`, else the cache)."""
    configured = env.get("PLAYWRIGHT_BROWSERS_PATH")
    if configured == "0":
        return console_dir / "node_modules" / "playwright-core" / ".local-browsers"
    if configured:
        return Path(configured).expanduser()
    home = Path(env.get("HOME") or Path.home())
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "ms-playwright"
    if sys.platform.startswith("win"):
        return Path(env.get("LOCALAPPDATA", home / "AppData" / "Local")) / "ms-playwright"
    return Path(env.get("XDG_CACHE_HOME", home / ".cache")) / "ms-playwright"


def _browser_revisions(console_dir: Path) -> dict[str, str]:
    try:
        data = json.loads(
            (console_dir / "node_modules" / "playwright-core" / "browsers.json").read_text(encoding="utf-8")
        )
        return {b["name"]: str(b["revision"]) for b in data["browsers"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def check_toolchain(
    console_dir: Path, base_env: Mapping[str, str], python: str | None = None
) -> Toolchain | Refusal:
    """Node, npm, installed dependencies (as `console-check`), the pinned Playwright and its chromium."""
    if not (console_dir / "package.json").is_file():
        return Refusal("no_console_dir", f"{console_dir} has no package.json")
    path = base_env.get("PATH", "")
    node = shutil.which("node", path=path)
    if node is None:
        return Refusal("node_missing", "node is not on PATH")
    env = offline_env(base_env, python or sys.executable)
    engines = _engines(console_dir / "package.json")
    node_version = _version_of([node, "--version"], env)
    parsed = _node_version(node_version)
    problem = _node_problem(parsed)
    minimum = _lower_bound(engines, "node")
    if problem is None and minimum is not None and parsed is not None and parsed < minimum:
        problem = "too_old_for_package"
    if problem is not None:
        return Refusal(
            "node_unsupported",
            f"node {node_version or 'with an unreadable version'} is not supported ({problem})",
        )
    npm = shutil.which("npm", path=path)
    if npm is None:
        return Refusal("npm_missing", "npm is not on PATH")
    npm_version = _version_of([npm, "--version"], env)
    npm_parsed = _node_version(npm_version)
    npm_minimum = _lower_bound(engines, "npm")
    if npm_parsed is None or (npm_minimum is not None and npm_parsed < npm_minimum):
        return Refusal(
            "npm_unsupported", f"npm {npm_version or '?'} is not supported by package.json engines"
        )
    modules = console_dir / "node_modules"
    if not (modules / ".bin").is_dir() or not (modules / ".package-lock.json").is_file():
        return Refusal("console_deps_missing", "console/node_modules is absent or incomplete")
    stale = lock_differences(console_dir)
    if stale:
        return Refusal(
            "console_deps_stale", "node_modules does not match package-lock.json: " + "; ".join(stale[:3])
        )
    try:
        declared = json.loads((console_dir / "package.json").read_text(encoding="utf-8"))["devDependencies"][
            "@playwright/test"
        ]
        installed = json.loads(
            (modules / "@playwright" / "test" / "package.json").read_text(encoding="utf-8")
        )["version"]
    except (OSError, ValueError, KeyError, TypeError):
        return Refusal("playwright_missing", "@playwright/test is not in package.json or not installed")
    if declared != installed or not (modules / ".bin" / "playwright").exists():
        return Refusal(
            "playwright_missing", f"@playwright/test {declared} is declared, {installed} is installed"
        )
    revisions = _browser_revisions(console_dir)
    cache = browsers_dir(console_dir, base_env)
    missing = []
    for name, folder in (("chromium", "chromium"), ("chromium-headless-shell", "chromium_headless_shell")):
        revision = revisions.get(name)
        found = revision is not None and (cache / f"{folder}-{revision}" / "INSTALLATION_COMPLETE").is_file()
        if not found:
            missing.append(f"{folder}-{revision or '?'}")
    if missing:
        return Refusal(
            "browser_missing",
            f"Playwright {installed} needs {', '.join(missing)} in {cache}, which is not there. "
            "This check never downloads a browser and never falls back to another engine: "
            "nothing was run in a real browser",
        )
    return Toolchain(
        node_version or "?", npm_version or "?", installed, cache, revisions.get("chromium", "?")
    )


def build_dist(
    console_dir: Path, out: Path, env: Mapping[str, str], *, timeout_s: float = 300.0
) -> list[str]:
    """Build the frontend into `out` (a fresh directory, never `console/dist`); the problems (none: ok)."""
    run = run_in_group(
        [
            shutil.which("npm", path=env.get("PATH", "")) or "npm",
            "run",
            "build",
            "--",
            "--outDir",
            str(out),
            "--emptyOutDir",
        ],
        cwd=console_dir,
        env=env,
        timeout_s=timeout_s,
    )
    if run.timed_out or run.returncode != 0:
        return [f"npm run build failed (exit {run.returncode}): {_tail(run.output)}"]
    return validate_dist(out)


# --------------------------------------------------------------------------------------- Playwright


@dataclass(frozen=True)
class SpecResult:
    file: str
    title: str
    status: str  # expected | unexpected | flaky | skipped
    project: str = ""  # the Playwright project (the browser engine) the test ran in
    annotations: tuple[str, ...] = ()  # types of the test's annotations (`fail`, `skip`, `fixme`, `slow`)


@dataclass
class PlaywrightRun:
    returncode: int | None
    results: list[SpecResult]
    output: str
    out_dir: Path
    timed_out: bool = False

    def problems(self, expected_files: tuple[str, ...]) -> list[str]:
        """Why this is not a pass: a spec that failed, was skipped, was flaky, or did not run at all."""
        out: list[str] = []
        if self.timed_out:
            out.append("playwright timed out; its process group was stopped")
        if self.returncode != 0:
            out.append(f"playwright exited {self.returncode}")
        if not self.results:
            out.append("no spec result was reported (the report is missing or empty)")
        for r in self.results:
            if r.status != "expected":
                out.append(f"{r.file} :: {r.title}: {r.status}")
            # `test.fail()` makes a failing test "expected", and `test.skip()`/`test.fixme()` inside a
            # body can hide a check: neither is a pass here
            hidden = sorted(set(r.annotations) & set(FORBIDDEN_ANNOTATIONS))
            if hidden:
                out.append(f"{r.file} :: {r.title}: annotated {', '.join(hidden)} (a check that cannot fail)")
        for name in expected_files:
            if not any(r.file.endswith(name) for r in self.results):
                out.append(f"{name} reported no test")
        return out


def _flatten(suite: dict[str, Any], out: list[SpecResult]) -> None:
    for spec in suite.get("specs", []):
        for test in spec.get("tests", []):
            out.append(
                SpecResult(
                    str(spec.get("file", suite.get("file", ""))),
                    str(spec.get("title", "")),
                    str(test.get("status", "")),
                    str(test.get("projectName", "")),
                    tuple(str(a.get("type", "")) for a in test.get("annotations", []) if isinstance(a, dict)),
                )
            )
    for child in suite.get("suites", []):
        _flatten(child, out)


def parse_report(path: Path) -> list[SpecResult]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    results: list[SpecResult] = []
    for suite in data.get("suites", []):
        _flatten(suite, results)
    return results


def playwright_env(
    base_env: Mapping[str, str],
    *,
    base_url: str,
    out_dir: Path,
    read_only_base_url: str | None = None,
) -> dict[str, str]:
    """The environment of the Playwright process: the console addresses and the output directory. No token
    goes in (there is no login); whatever an earlier run left in the caller's environment is removed."""
    env = offline_env(base_env, sys.executable)
    for gone in (
        "E2E_BASE_URL_REQUIRE_LOGIN",
        "E2E_TOKEN_HUMAN",
        "E2E_TOKEN_AGENT",
        "E2E_BASE_URL_READ_ONLY",
    ):
        env.pop(gone, None)  # (the flag and the tokens are gone: ADR-0073)
    env.update(
        {
            "E2E_BASE_URL": base_url,
            "E2E_OUT_DIR": str(out_dir),
            "PLAYWRIGHT_SKIP_BROWSER_GC": "1",
            "PWDEBUG": "0",
        }
    )
    if read_only_base_url is not None:
        env["E2E_BASE_URL_READ_ONLY"] = read_only_base_url
    for key in ("DEBUG", "PWTEST_DEBUG", "NODE_OPTIONS"):
        env.pop(key, None)
    return env


def run_playwright(
    console_dir: Path,
    *,
    base_url: str,
    tokens: Mapping[str, str],
    out_dir: Path,
    specs: tuple[str, ...] = SPECS,
    base_env: Mapping[str, str] | None = None,
    timeout_s: float = 600.0,
    secrets: Mapping[str, str] | None = None,
    read_only_base_url: str | None = None,
) -> PlaywrightRun:
    """Run the named specs of `console/e2e` in chromium against the console at `base_url` (and, when given,
    the read-only console at `read_only_base_url`, which the specs of the read-only start need).

    The run is guarded (`GROUP_GUARD`): if this process dies, node and the browser die with it. Its output is
    redacted with `secrets` (and always with the tokens given and the canaries) before anyone can print it."""
    base = dict(os.environ if base_env is None else base_env)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = playwright_env(base, base_url=base_url, out_dir=out_dir, read_only_base_url=read_only_base_url)
    argv = [
        str(console_dir / "node_modules" / ".bin" / "playwright"),
        "test",
        "--config",
        f"{SPEC_DIR}/{CONFIG_FILE}",
        *specs,
    ]
    hidden = {
        **_fixed_names(CANARIES),
        **{f"token:{k}": v for k, v in tokens.items()},
        "canary:kill_reason": KILL_REASON_SEEDED,
        "canary:holdout_float": FLOAT_CANARY,
        **(secrets or {}),
    }
    run = run_in_group(guarded_argv(argv), cwd=console_dir, env=env, timeout_s=timeout_s)
    return PlaywrightRun(
        run.returncode,
        parse_report(out_dir / "report.json"),
        redact(run.output, hidden),
        out_dir,
        timed_out=run.timed_out,
    )


# --------------------------------------------------------------------------------------- the scan


def scan_texts(
    texts: Mapping[str, str], forbidden: Mapping[str, str], *, encodings: bool = True
) -> list[str]:
    """Where any forbidden string occurs: `<where> contains <name>` (never the string itself). Besides the
    string as it is, its base64, hex, `\\u`-escaped, URL-encoded and HTML-entity forms are looked for (for the
    planted strings of 12 characters or more; a short generic shape such as `Traceback` is looked
    for as it is)."""
    needles: dict[str, str] = {name: n for name, n in forbidden.items() if n}
    if encodings:
        for name, n in list(needles.items()):
            if not name.startswith("generic:") and not name.startswith("path:") and len(n) >= 12:
                needles.update({f"{name} ({form})": e for form, e in encoded_forms(n).items()})
    problems = []
    for where, text in texts.items():
        for name, needle in needles.items():
            if needle in text:
                problems.append(f"{where} contains {name}")
    return problems


def read_dumps(out_dir: Path) -> dict[str, str]:
    """The rendered pages the `scan` spec wrote (`dom/*.json`), as text by file name."""
    dumps = {}
    for f in sorted((out_dir / "dom").glob("*.json")):
        dumps[f"dom/{f.name}"] = f.read_text(encoding="utf-8", errors="replace")
    return dumps


def read_network(out_dir: Path) -> dict[str, str]:
    """What the browser saw on the wire and in its console (`net/*.json`, written by every spec): response
    status, headers, cookies and body of each answer of the console, and each console message."""
    seen = {}
    for f in sorted((out_dir / "net").glob("*.json")):
        seen[f"net/{f.name}"] = f.read_text(encoding="utf-8", errors="replace")
    return seen


def read_i18n_dumps(out_dir: Path) -> dict[str, str]:
    """The screens the M10 specs read in each language (`i18n/*.json`), as text by file name: the console
    texts, what the browser's rules found and the visible text (scanned for canaries and tokens)."""
    dumps = {}
    for f in sorted((out_dir / "i18n").glob("*.json")):
        dumps[f"i18n/{f.name}"] = f.read_text(encoding="utf-8", errors="replace")
    return dumps


def english_runs(text: str, minimum: int = 3) -> list[str]:
    """The runs of `minimum` or more ASCII words in a row (a word: letters, with `'` `’` `-` inside) that are
    separated by whitespace only. Written by walking the words, not by the browser spec's regular expression,
    so it is a second implementation of the rule of `console/src/i18n/mixed.ts`: three words in a row are an
    English sentence, one or two are a term."""
    words = list(re.finditer(r"[A-Za-z][A-Za-z'’-]*", text))
    runs: list[str] = []
    start = 0
    for i in range(1, len(words) + 1):
        gap = text[words[i - 1].end() : words[i].start()] if i < len(words) else "x"
        if gap != "" and gap.strip() == "":
            continue  # the next word follows after whitespace only: the run goes on
        if i - start >= minimum:
            runs.append(text[words[start].start() : words[i - 1].end()])
        start = i
    return runs


def has_japanese(text: str) -> bool:
    """Hiragana, katakana, CJK ideographs or half-width katakana (the ranges of `mixed.ts`)."""
    return any(
        "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uff66" <= ch <= "\uff9f" for ch in text
    )


def i18n_problems(out_dir: Path) -> list[str]:
    """The screens the M10 specs read, read again here: each screen's `<html lang>` is its language, it holds
    text, and the console texts the browser kept hold no English sentence in `ja` (found by `english_runs`)
    and no Japanese in `en`. The spec's own assertions are the first check; this is the second one."""
    problems: list[str] = []
    for f in sorted((out_dir / "i18n").glob("*.json")):
        try:
            page = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            problems.append(f"{f.name} is not JSON")
            continue
        lang, where = str(page.get("lang")), f"{page.get('spec')} {page.get('lang')} {page.get('route')}"
        if page.get("html_lang") != lang:
            problems.append(f"{where}: <html lang> is {page.get('html_lang')!r}")
        if len(page.get("texts") or []) < 5 or not page.get("text"):
            problems.append(f"{where}: the screen was read as (almost) empty")
        for text in page.get("texts") or []:
            if lang == "ja":
                problems += [f"{where}: English sentence in ja: {run[:120]!r}" for run in english_runs(text)]
            elif has_japanese(text):
                problems.append(f"{where}: Japanese in en: {text[:120]!r}")
    return problems


def required_i18n(console_dir: Path, specs: tuple[str, ...] = SPECS) -> dict[tuple[str, str], int]:
    """How many screens each (spec, language) of the M10 specs reads: the navigation (from `nav.ts`) plus the
    extras (`I18N_EXTRA_SCREENS`). `i18n_screen_problems` compares the dumps to this."""
    nav = len(nav_routes(console_dir))
    need: dict[tuple[str, str], int] = {}
    for spec, file in (("m10", "m10.spec.ts"), ("m10s", "m10-security.spec.ts")):
        if file in specs:
            for lang in I18N_LANGS:
                need[(spec, lang)] = nav + I18N_EXTRA_SCREENS[spec]
    return need


def i18n_screen_problems(out_dir: Path, required: dict[tuple[str, str], int]) -> list[str]:
    """Each (spec, language) in `required` wrote exactly that many screens, and nothing else wrote any."""
    counts: dict[tuple[str, str], int] = {}
    for f in (out_dir / "i18n").glob("*.json"):
        try:
            page = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        key = (str(page.get("spec")), str(page.get("lang")))
        counts[key] = counts.get(key, 0) + 1
    problems = [
        f"{key[0]} read {counts.get(key, 0)} screens in {key[1]}, not the {n} its address list names"
        for key, n in sorted(required.items())
        if counts.get(key, 0) != n
    ]
    problems += [
        f"{key[0]} wrote screens in {key[1]}, which this run does not expect"
        for key in sorted(set(counts) - set(required))
    ]
    return problems


def nav_routes(console_dir: Path) -> tuple[str, ...]:
    """The routes of the console's navigation, read from `src/nav.ts` (a view added there is required)."""
    text = (console_dir / "src" / "nav.ts").read_text(encoding="utf-8")
    routes: tuple[str, ...] = tuple(re.findall(r'path: "([^"]+)"', text))
    if len(routes) < 12:
        raise ValueError(f"{len(routes)} routes were found in nav.ts; the console has at least 12 views")
    return routes


@dataclass(frozen=True)
class DumpNeed:
    """What the dumps of one (spec, role) must hold: these routes, and this many candidate pages."""

    routes: frozenset[str]
    candidates: int = CANDIDATE_PAGES


def required_dumps(console_dir: Path, specs: tuple[str, ...] = SPECS) -> dict[tuple[str, str], DumpNeed]:
    """Per (spec, role) the pages the browser must have rendered, for the specs that ran: every view of the
    navigation, an unknown route and the candidate pages; in `open` the operating console's operations screen
    in its confirmation step, and the read-only console's disabled operations screen (that console is only
    looked at there: no candidate page). Removing a role or a screen from a spec leaves a page missing
    here."""
    views = frozenset((*nav_routes(console_dir), NOT_FOUND_ROUTE))
    need: dict[tuple[str, str], DumpNeed] = {}
    for spec, roles in DUMP_SPECS.items():
        if f"{spec}.spec.ts" not in specs:
            continue
        for role in roles:
            if spec == "open" and role == "read_only":
                need[(spec, role)] = DumpNeed(frozenset({LOCKED_OPERATIONS}), candidates=0)
            elif spec == "open":
                need[(spec, role)] = DumpNeed(views | {CONFIRMATION_STEP})
            elif spec == "m12":  # the screens of M12 and one pattern per kind of detail screen
                need[(spec, role)] = DumpNeed(frozenset((*M12_SCREENS, *M12_DETAILS)), candidates=0)
            elif spec == "m9":  # every view and the screens under a Project; no candidate pages
                need[(spec, role)] = DumpNeed(
                    frozenset((*nav_routes(console_dir), *M9_PROJECT_ROUTES)), candidates=0
                )
            else:
                need[(spec, role)] = DumpNeed(views)
    return need


def dump_problems(
    out_dir: Path, minimum: int = 0, required: dict[tuple[str, str], DumpNeed] | None = None
) -> list[str]:
    """The specs' own findings in each dump (script that ran, injected elements, external requests, CSP
    violations), that there are at least `minimum` dumps and, with `required` (`required_dumps`), that every
    (spec, role) in it has every page it needs, that no dump is empty and that no (spec, role) outside it
    wrote one."""
    problems = []
    dumps = sorted((out_dir / "dom").glob("*.json"))
    if len(dumps) < minimum:
        problems.append(f"the scan wrote {len(dumps)} page dumps, fewer than the {minimum} screens")
    seen: dict[tuple[str, str], list[str]] = {}
    for f in dumps:
        try:
            page = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            problems.append(f"{f.name} is not JSON")
            continue
        if page.get("xss_executed"):
            problems.append(f"{f.name}: script from the data ran in the page")
        if page.get("injected_elements"):
            problems.append(f"{f.name}: markup from the data became elements ({page['injected_elements']})")
        if page.get("external_requests"):
            problems.append(f"{f.name}: the page asked another origin: {page['external_requests']}")
        if page.get("csp_violations"):
            problems.append(f"{f.name}: the browser reported CSP violations: {page['csp_violations']}")
        if required is not None:
            spec = f.name.split("-", 1)[0]
            seen.setdefault((spec, str(page.get("role", ""))), []).append(str(page.get("route", "")))
            if not page.get("text") or not page.get("html"):
                problems.append(f"{f.name}: the dump holds no text or no DOM (an empty page was scanned)")
    if required is not None:
        for key, need in sorted(required.items()):
            routes = seen.get(key, [])
            for route in sorted(need.routes - set(routes)):
                problems.append(f"no dump of {route} for {key[1]} in the {key[0]} spec")
            candidates = len({r for r in routes if r.startswith("/models/sha256:")})
            if candidates < need.candidates:
                problems.append(
                    f"{candidates} candidate pages for {key[1]} in the {key[0]} spec, "
                    f"fewer than {need.candidates}"
                )
        for key in sorted(set(seen) - set(required)):
            problems.append(f"a dump for {key[1]} in the {key[0]} spec, which this run does not expect")
    return problems


# --------------------------------------------------------------------------------------- the whole check


@dataclass
class E2EReport:
    refusal: Refusal | None = None
    toolchain: Toolchain | None = None
    results: list[SpecResult] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    output_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.refusal is None and not self.problems and bool(self.results)

    @property
    def exit_code(self) -> int:
        if self.refusal is not None:
            return self.refusal.exit_code
        return 0 if self.ok else EXIT_CODES["check_failed"]


def net_labels(specs: tuple[str, ...] = SPECS) -> tuple[str, ...]:
    """The network records the given specs write (`NET_LABELS`)."""
    return tuple(label for spec in specs for label in NET_LABELS.get(spec, ()))


def network_problems(out_dir: Path, minimum_files: int, labels: tuple[str, ...] | None = None) -> list[str]:
    """The `net/*.json` files must exist (a spec that wrote none saw nothing) and hold answers. With `labels`
    (`net_labels`) exactly those records must be there: a missing one and an unexpected one are problems."""
    files = sorted((out_dir / "net").glob("*.json"))
    problems = []
    if len(files) < minimum_files:
        problems.append(
            f"the specs wrote {len(files)} network records, fewer than the {minimum_files} expected"
        )
    if labels is not None:
        found = {f.stem for f in files}
        problems += [f"the network record {label} is missing" for label in sorted(set(labels) - found)]
        problems += [
            f"the network record {label} is not one a spec is listed to write"
            for label in sorted(found - set(labels))
        ]
    for f in files:
        try:
            record = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            problems.append(f"{f.name} is not JSON")
            continue
        if not record.get("responses"):
            problems.append(f"{f.name} holds no response")
    return problems


def prepare_stack(
    console_dir: Path,
    work: Path,
    *,
    base_env: Mapping[str, str],
    template: Any = None,
    kill_switch: bool = False,
) -> tuple[FixtureProject, ConsoleProcess] | Refusal:
    """Fixture project + fresh bundle + console process (started). The caller stops the process and closes
    the project. Whatever ends this function early (an error, KeyboardInterrupt, SIGTERM through
    `terminated_as_interrupt`), nothing it started is left running."""
    env = offline_env(base_env, sys.executable)
    dist = work / "dist"
    problems = build_dist(console_dir, dist, env)
    if problems:
        return Refusal("fixture_failed", "the frontend bundle is not acceptable: " + "; ".join(problems[:3]))
    project: FixtureProject | None = None
    console: ConsoleProcess | None = None
    try:
        try:
            project = build_fixture_project(work / "project", template=template, kill_switch=kill_switch)
        except Exception as exc:  # noqa: BLE001 - reported with its type, never its text (it may hold fixture strings)
            return Refusal("fixture_failed", f"the fixture project could not be built ({type(exc).__name__})")
        shutil.copytree(dist, project.root / "console" / "dist")
        last = ""
        for attempt in range(3):  # a free port can be taken between the choice and the bind
            console = ConsoleProcess(
                project.root,
                free_port(),
                work / f"console-{attempt}.log",
                secrets=project.secrets(),
                extra_args=("--as", OPERATOR),
            )
            try:
                console.start()
                break
            except PortTaken as exc:
                last, console = str(exc)[:300], None
            except Exception as exc:  # noqa: BLE001
                project.close()
                return Refusal("server_failed", redact(str(exc), project.secrets())[:500])
        if console is None:
            project.close()
            return Refusal("server_failed", f"no free port was kept for the console: {last}")
        result = project, console
        project = console = None  # handed over: the caller owns them now
        return result
    except BaseException:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()
        raise


def start_console(
    project: FixtureProject, work: Path, *, operate_as: str | None = OPERATOR, name: str = "console"
) -> ConsoleProcess:
    """Another console process over the fixture project of `prepare_stack` (it serves the same bundle), on a
    free port; `operate_as` is its `--as` (None: none given, so with several human actors it is read-only).
    It is started and answering; the caller stops it. A port taken between the choice and the bind is retried
    (3 times)."""
    last = ""
    for attempt in range(3):
        console = ConsoleProcess(
            project.root,
            free_port(),
            work / f"{name}-{attempt}.log",
            secrets=project.secrets(),
            extra_args=("--as", operate_as) if operate_as is not None else (),
        )
        try:
            console.start()
            return console
        except PortTaken as exc:
            last = str(exc)[:300]
    raise RuntimeError(f"no free port was kept for the {name} console: {last}")


def _browser_run(
    report: E2EReport,
    console_dir: Path,
    project: FixtureProject,
    out_dir: Path,
    specs: tuple[str, ...],
    *,
    console: ConsoleProcess,
    read_only: ConsoleProcess,
    base_env: Mapping[str, str],
    timeout_s: float,
    logs: Mapping[str, ConsoleProcess],
) -> None:
    """One browser run of `specs`, and the scan of what it rendered, saw and made the consoles in `logs`
    print; the results and the problems are added to `report`."""
    run = run_playwright(
        console_dir,
        base_url=console.base_url,
        tokens=project.tokens,
        out_dir=out_dir,
        specs=specs,
        base_env=base_env,
        timeout_s=timeout_s,
        secrets=project.secrets(),
        read_only_base_url=read_only.base_url,
    )
    report.results += run.results
    found = run.problems(specs)
    if found:
        report.output_tail = _tail(run.output)
    report.problems += found
    texts = {
        **read_dumps(out_dir),
        **read_i18n_dumps(out_dir),
        **read_network(out_dir),
        **{name: process.raw_output() for name, process in logs.items()},
    }
    report.problems += scan_texts(texts, project.secrets())
    report.problems += dump_problems(out_dir, required=required_dumps(console_dir, specs))
    report.problems += i18n_problems(out_dir)
    report.problems += i18n_screen_problems(out_dir, required_i18n(console_dir, specs))
    labels = net_labels(specs)
    report.problems += network_problems(out_dir, minimum_files=len(labels), labels=labels)


def run_console_e2e(
    console_dir: Path, *, base_env: Mapping[str, str] | None = None, timeout_s: float = 600.0
) -> E2EReport:
    base = dict(os.environ if base_env is None else base_env)
    report = E2EReport()
    started = time.monotonic()
    tool = check_toolchain(console_dir, base)
    if isinstance(tool, Refusal):
        report.refusal = tool
        return report
    report.toolchain = tool
    report.seconds["toolchain"] = time.monotonic() - started
    with tempfile.TemporaryDirectory(prefix="console-e2e-") as tmp:
        work = Path(tmp)
        mark = time.monotonic()
        stack = prepare_stack(console_dir, work, base_env=base)
        report.seconds["stack"] = time.monotonic() - mark
        if isinstance(stack, Refusal):
            report.refusal = stack
            return report
        project, console = stack
        read_only: ConsoleProcess | None = None
        try:
            try:
                # the second console, over the same project and bundle, with no `--as`: it resolves nobody
                read_only = start_console(project, work, operate_as=None, name="console-read-only")
            except Exception as exc:  # noqa: BLE001 - reported with its type, never its text
                report.refusal = Refusal(
                    "server_failed",
                    redact(f"the read-only console did not start ({type(exc).__name__})", project.secrets()),
                )
                return report
            mark = time.monotonic()
            first = tuple(name for name in SPECS if name not in M12_SPECS)
            _browser_run(
                report,
                console_dir,
                project,
                work / "playwright",
                first,
                console=console,
                read_only=read_only,
                base_env=base,
                timeout_s=timeout_s,
                logs={"console.log": console, "console-read-only.log": read_only},
            )
            # the second run: the M12 records are added to the project and a console started after that
            console.stop()
            try:
                plant_m12(project)
                console = start_console(project, work, name="console-m12")
            except Exception as exc:  # noqa: BLE001 - reported with its type, never its text
                report.problems.append(f"the M12 records or their console failed ({type(exc).__name__})")
            else:
                _browser_run(
                    report,
                    console_dir,
                    project,
                    work / "playwright-m12",
                    M12_SPECS,
                    console=console,
                    read_only=read_only,
                    base_env=base,
                    timeout_s=timeout_s,
                    logs={"console-m12.log": console},
                )
            report.seconds["playwright"] = time.monotonic() - mark
        finally:
            if read_only is not None:
                read_only.stop()
            console.stop()
            project.close()
    return report


REPO_CONSOLE = Path(__file__).resolve().parents[3] / "console"
TEMP_ROOTS = ("/tmp", "/private/tmp")


def console_dir_from_env(env: Mapping[str, str], variable: str = "Y07_CONSOLE_DIR") -> tuple[Path, str]:
    """The console directory a test uses, and a sentence saying which and why. The override named
    by `variable` is
    honoured only for the repository's own `console/` or a directory under a temp root (a pre-release check of
    a patched copy); anything else is ignored, and the sentence says so. The verify run sets no override."""
    given = env.get(variable)
    if not given:
        return REPO_CONSOLE, f"console dir: {REPO_CONSOLE} (no override)"
    path = Path(given).expanduser().resolve()
    temp_roots = [Path(tempfile.gettempdir()).resolve(), *(Path(t).resolve() for t in TEMP_ROOTS)]
    if path == REPO_CONSOLE.resolve() or any(path.is_relative_to(root) for root in temp_roots):
        return path, f"console dir: {path} (override {variable})"
    return (
        REPO_CONSOLE,
        f"console dir: {REPO_CONSOLE} ({variable}={path} is outside the repository and the temp dirs: "
        "ignored)",
    )


def default_console_dir() -> Path:
    return find_project_root() / "console"


def console_e2e(
    console_dir: Annotated[
        Path | None,
        typer.Option("--console-dir", help="the frontend directory (default: <project root>/console)"),
    ] = None,
    timeout: Annotated[float, typer.Option(help="seconds allowed for the browser run")] = 600.0,
) -> None:
    """The console in a real browser (Playwright chromium) over a fixture project, over real loopback HTTP.

    Needs Node, the installed console dependencies and the chromium that Playwright pins (a human fetches
    it once). Without them it fails with a reason; it never skips and never uses another engine."""
    if console_dir is None:
        try:
            console_dir = default_console_dir()
        except ProjectRootError as exc:
            typer.echo(f"console-e2e: reason=no_console_dir: {exc}", err=True)
            raise typer.Exit(EXIT_CODES["no_console_dir"]) from exc
    typer.echo(f"console dir: {console_dir}")
    try:
        with terminated_as_interrupt():
            report = run_console_e2e(console_dir, timeout_s=timeout)
    except KeyboardInterrupt:
        typer.echo("console-e2e: interrupted; the console, node and the browser were stopped", err=True)
        raise typer.Exit(130) from None
    if report.toolchain is not None:
        tool = report.toolchain
        typer.echo(
            f"node {tool.node} · npm {tool.npm} · @playwright/test {tool.playwright} · "
            f"chromium r{tool.chromium} "
            f"in {tool.browsers} (a real browser)"
        )
    for r in report.results:
        mark = "ok  " if r.status == "expected" else "FAIL"
        typer.echo(f"[{mark}] {r.file} :: {r.title}")
    for step, seconds in report.seconds.items():
        typer.echo(f"      {step:<10} {seconds:6.1f}s")
    if report.ok:
        typer.echo("console-e2e: PASS (every spec ran in chromium and passed; the scan found nothing)")
        raise typer.Exit(0)
    if report.refusal is not None:
        typer.echo(f"console-e2e: FAIL reason={report.refusal.reason}: {report.refusal.text()}", err=True)
    else:
        for problem in report.problems:
            typer.echo(f"  problem: {problem}", err=True)
        if report.output_tail:
            typer.echo("      " + report.output_tail.replace("\n", "\n      "), err=True)
        typer.echo("console-e2e: FAIL reason=check_failed", err=True)
    raise typer.Exit(report.exit_code)
