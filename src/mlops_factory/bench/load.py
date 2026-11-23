"""Open-loop load at a fixed request rate with a bounded concurrency (Q03).

    result = run_load(url, bodies, LoadSpec(rate_rps=5, duration_s=120, warmup_s=10, concurrency=4))

Schedule. Request `i` is *scheduled* at `start + i / rate` for `i = 0 .. n_warmup + n_measured - 1`
with `n_warmup = round(warmup_s * rate)` and `n_measured = round(duration_s * rate)`; the first
`n_warmup` requests are the warm-up and are excluded from every result (they are counted, nothing
else). A scheduler thread hands each index to a queue at its scheduled time whatever the server
does (open loop); `concurrency` client threads, each with one keep-alive connection, take indices
from the queue. When all of them are busy a request waits in the queue - and that wait is part of
its latency, because **latency is measured from the scheduled send time**, not from the moment a
client thread got around to sending it (no coordinated omission: a stalled server cannot hide the
requests it delayed).

Deadline. Every request has the deadline `scheduled + timeout_s`. A request still queued at its
deadline is not sent and counts as a timeout (`timeouts_not_sent`); a request whose answer is not
complete by its deadline counts as a timeout even if an answer arrives later. A timeout is a failure,
never a success, and its latency enters the latency summary at the time the client gave up (a lower
bound: `latency_censored` says how many). The run therefore ends at most `timeout_s` after the last
scheduled time.

Outcomes: `ok` (2xx within the deadline), `http_5xx`, `http_4xx`, `http_other`, `timeout`,
`transport_error` (connection refused or dropped). `server_error_rate` = (5xx + other non-2xx +
timeouts + transport errors) / n is the rate the deployment contract's `max_error_rate` is judged
on; 4xx answers are counted separately (the bench sent an input the server refused, so the run did
not measure "normal input"; `slo.judge` makes the error verdict inconclusive). `error_rate` counts
every non-ok request.

Only the loopback interface is allowed as a target. Bodies are sent as they are; the result keeps
their sizes and counts, never their content.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from mlops_factory.bench.stats import size_summary, summarize

LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
MAX_CONCURRENCY = 64
MAX_REQUESTS = 200_000
START_LEAD_S = 0.2  # the schedule starts this long after the threads are created
OUTCOMES = ("ok", "http_5xx", "http_4xx", "http_other", "timeout", "transport_error")


class BenchRefused(ValueError):
    """A measurement that must not run as asked (non-loopback target, impossible spec, ...)."""


def check_loopback(url: str) -> httpx.URL:
    try:
        u = httpx.URL(url)
    except (httpx.InvalidURL, TypeError) as exc:
        raise BenchRefused(f"not a URL: {url!r}") from exc
    if u.scheme != "http" or u.host not in LOOPBACK_HOSTS or u.port is None:
        raise BenchRefused(f"only http://127.0.0.1:<port> (or localhost) targets are measured, not {url!r}")
    return u


def predict_url(base: str, *, mode: str, case: str) -> str:
    """The predict endpoint of a worker (`/v1/predict`) or of the router (`/v1/<case>/predict`)."""
    check_loopback(base)
    base = base.rstrip("/")
    if mode == "worker":
        return base + "/v1/predict"
    if mode == "router":
        return f"{base}/v1/{case}/predict"
    raise BenchRefused(f"target mode must be worker or router, not {mode!r}")


@dataclass(frozen=True)
class LoadSpec:
    rate_rps: float
    duration_s: float
    warmup_s: float = 10.0
    concurrency: int = 4
    timeout_s: float = 10.0

    @property
    def n_warmup(self) -> int:
        return round(self.warmup_s * self.rate_rps)

    @property
    def n_measured(self) -> int:
        return round(self.duration_s * self.rate_rps)

    def check(self) -> None:
        for name in ("rate_rps", "duration_s", "timeout_s"):
            v = getattr(self, name)
            if not (isinstance(v, int | float) and math.isfinite(v) and v > 0):
                raise BenchRefused(f"{name} must be a positive finite number, got {v!r}")
        if not (math.isfinite(self.warmup_s) and self.warmup_s >= 0):
            raise BenchRefused(f"warmup_s must be >= 0, got {self.warmup_s!r}")
        if not 1 <= int(self.concurrency) <= MAX_CONCURRENCY:
            raise BenchRefused(f"concurrency must be 1..{MAX_CONCURRENCY}, got {self.concurrency!r}")
        if self.n_measured < 1:
            raise BenchRefused("the measured window holds no request (duration_s x rate_rps < 0.5)")
        if self.n_warmup + self.n_measured > MAX_REQUESTS:
            raise BenchRefused(f"more than {MAX_REQUESTS} requests")

    def as_dict(self) -> dict[str, Any]:
        return {
            "rate_rps": self.rate_rps,
            "duration_s": self.duration_s,
            "warmup_s": self.warmup_s,
            "concurrency": self.concurrency,
            "timeout_s": self.timeout_s,
        }


@dataclass
class Sample:
    index: int
    scheduled: float  # seconds after the schedule start
    sent: float | None  # None: never sent (deadline passed in the queue)
    done: float
    status: int | None
    outcome: str
    body_bytes: int
    candidate: str | None = None

    @property
    def latency_ms(self) -> float:
        return (self.done - self.scheduled) * 1000.0


def _outcome(status: int) -> str:
    if 200 <= status < 300:
        return "ok"
    if 500 <= status < 600:
        return "http_5xx"
    if 400 <= status < 500:
        return "http_4xx"
    return "http_other"


def run_load(
    url: str,
    bodies: Sequence[bytes],
    spec: LoadSpec,
    *,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run the schedule against `url` (a predict endpoint on loopback) and summarize it."""
    check_loopback(url)
    spec.check()
    if not bodies:
        raise BenchRefused("no request bodies")
    n_warm, n_meas = spec.n_warmup, spec.n_measured
    total = n_warm + n_meas
    rate, timeout_s = float(spec.rate_rps), float(spec.timeout_s)
    work: queue.SimpleQueue[int | None] = queue.SimpleQueue()
    samples: list[Sample | None] = [None] * total
    sched_lag = [0.0] * total
    hdrs = {"content-type": "application/json", **dict(headers or {})}
    clock = time.perf_counter
    started_at = datetime.now(UTC)
    start = clock() + START_LEAD_S

    def scheduler() -> None:
        for i in range(total):
            t = start + i / rate
            while (d := t - clock()) > 0:
                time.sleep(d)
            sched_lag[i] = clock() - t
            work.put(i)
        for _ in range(spec.concurrency):
            work.put(None)

    def client_thread() -> None:
        limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
        with httpx.Client(trust_env=False, follow_redirects=False, limits=limits) as client:
            while (i := work.get()) is not None:
                body = bodies[i % len(bodies)]
                scheduled = start + i / rate
                deadline = scheduled + timeout_s
                now = clock()
                if now >= deadline:
                    samples[i] = Sample(i, scheduled - start, None, now - start, None, "timeout", len(body))
                    continue
                left = deadline - now
                status: int | None = None
                candidate = None
                try:
                    r = client.post(
                        url, content=body, headers=hdrs, timeout=httpx.Timeout(left, connect=min(left, 2.0))
                    )
                    done = clock()
                    status = r.status_code
                    candidate = r.headers.get("x-factory-candidate")
                    outcome = _outcome(status) if done <= deadline else "timeout"
                except httpx.TimeoutException:
                    done, outcome = clock(), "timeout"
                except httpx.HTTPError:
                    done, outcome = clock(), "transport_error"
                samples[i] = Sample(
                    i, scheduled - start, now - start, done - start, status, outcome, len(body), candidate
                )

    threads = [
        threading.Thread(target=client_thread, name=f"bench-client-{k}", daemon=True)
        for k in range(spec.concurrency)
    ]
    for t in threads:
        t.start()
    sched = threading.Thread(target=scheduler, name="bench-scheduler", daemon=True)
    sched.start()
    sched.join()
    for t in threads:
        t.join()
    wall = clock() - start
    done_samples = [s for s in samples if s is not None]
    if len(done_samples) != total:  # pragma: no cover - every index is answered or timed out
        raise RuntimeError(f"{total - len(done_samples)} requests have no outcome")
    return summarize_run(
        done_samples,
        spec,
        n_warmup=n_warm,
        scheduler_lag_s=sched_lag,
        wall_s=wall,
        started_at=started_at,
        url=url,
    )


def summarize_run(
    samples: Sequence[Sample],
    spec: LoadSpec,
    *,
    n_warmup: int,
    scheduler_lag_s: Sequence[float],
    wall_s: float,
    started_at: datetime,
    url: str,
) -> dict[str, Any]:
    warm = [s for s in samples if s.index < n_warmup]
    meas = [s for s in samples if s.index >= n_warmup]
    n = len(meas)
    counts = Counter(s.outcome for s in meas)
    not_sent = sum(1 for s in meas if s.sent is None)
    ok = [s for s in meas if s.outcome == "ok"]
    server_errors = counts["http_5xx"] + counts["http_other"] + counts["timeout"] + counts["transport_error"]
    window = (n_warmup / spec.rate_rps, (n_warmup + spec.n_measured) / spec.rate_rps)
    sent_in_window = sum(1 for s in meas if s.sent is not None)
    return {
        "target": {"url": url},
        "spec": spec.as_dict(),
        "schedule": {
            "open_loop": True,
            "latency_from": "scheduled_send_time",
            "n_warmup": n_warmup,
            "n_measured": spec.n_measured,
            "window_s": [round(window[0], 6), round(window[1], 6)],
        },
        "started_at": started_at.isoformat(),
        "wall_s": round(wall_s, 3),
        "counts": {
            "requests": n,
            **{k: counts.get(k, 0) for k in OUTCOMES},
            "timeouts_not_sent": not_sent,
        },
        "status_counts": {str(k): v for k, v in sorted(Counter(s.status for s in meas if s.status).items())},
        "error_rate": round((n - len(ok)) / n, 6) if n else None,
        "server_error_rate": round(server_errors / n, 6) if n else None,
        "achieved_send_rate_rps": round(sent_in_window / spec.duration_s, 4),
        "latency_ms": summarize([s.latency_ms for s in meas]),
        "latency_ok_ms": summarize([s.latency_ms for s in ok]),
        "latency_censored": counts.get("timeout", 0),
        "send_lag_ms": summarize([(s.sent - s.scheduled) * 1000.0 for s in meas if s.sent is not None]),
        "scheduler_lag_ms": summarize([x * 1000.0 for x in scheduler_lag_s]),
        "input": {"body": size_summary([s.body_bytes for s in meas])},
        "served_by": dict(sorted(Counter(s.candidate or "unknown" for s in ok).items())),
        "warmup": {
            "requests": len(warm),
            "ok": sum(1 for s in warm if s.outcome == "ok"),
            "excluded_from_results": True,
        },
    }
