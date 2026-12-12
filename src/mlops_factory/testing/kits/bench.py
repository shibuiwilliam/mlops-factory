"""Test helpers for Q03: a scripted Predictor behind the real serving app, and a memory holder.

    python -I -m mlops_factory.testing.kits.bench serve --port P [--warmup-ms 0] [--cold-calls 0]
        [--cold-ms 0] [--max-concurrency 32] [--timeout-s 10]
    python -I -m mlops_factory.testing.kits.bench hold --mib N [--seconds 30]

`serve` runs `serving.app.create_app` (the same app, limits and error answers as a worker; no
prediction records) under Uvicorn on 127.0.0.1 with `ScriptedPredictor`, whose behaviour is chosen
per record, so a test knows what every request does independently of the bench:

- `{"x": float, "delay_ms": float >= 0, "fail": bool}`; `predict` sleeps the largest `delay_ms` of
  its records and then raises (the app answers 500 `inference_failed`) if any record has `fail`;
- the first `--cold-calls` predict calls of the process sleep `--cold-ms` more (a cold cache);
- `warmup()` sleeps `--warmup-ms` (the app answers `/readyz` 200 only afterwards, `/livez` at once).

`hold` allocates `N` MiB and writes one byte per 4 KiB page (resident memory the RSS sampler must
see), prints `held` and sleeps. Neither is a model: their timings are scripted, never evidence.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo

STUB_CANDIDATE = "sha256:" + "ab" * 32
FIELDS = ("x", "delay_ms", "fail")


def record(x: float = 0.0, *, delay_ms: float = 0.0, fail: bool = False) -> dict[str, Any]:
    return {"x": float(x), "delay_ms": float(delay_ms), "fail": bool(fail)}


class ScriptedPredictor:
    def __init__(self, *, warmup_ms: float = 0.0, cold_calls: int = 0, cold_ms: float = 0.0) -> None:
        self._info = PredictorInfo(
            case="anomaly_demo",
            candidate=STUB_CANDIDATE,
            model_id="bench-scripted",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="bench-1",
            max_batch=64,
        )
        self.warmup_ms = warmup_ms
        self.cold_calls = cold_calls
        self.cold_ms = cold_ms
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        errors: list[dict[str, Any]] = []
        out = []
        for i, r in enumerate(records):
            if set(r) != set(FIELDS):
                errors.append({"index": i, "field": "*", "error": "fields must be x, delay_ms, fail"})
                continue
            x, d, f = r["x"], r["delay_ms"], r["fail"]
            num = all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in (x, d)
            )
            if not num or float(d) < 0 or not isinstance(f, bool):
                errors.append({"index": i, "field": "*", "error": "invalid value"})
                continue
            out.append({"x": float(x), "delay_ms": float(d), "fail": f})
        if errors:
            raise InvalidInput(errors)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        with self._lock:
            self.calls += 1
            cold = self.calls <= self.cold_calls
        delay = max(r["delay_ms"] for r in rows) + (self.cold_ms if cold else 0.0)
        if delay > 0:
            time.sleep(delay / 1000.0)
        if any(r["fail"] for r in rows):
            raise RuntimeError("scripted failure")
        return [{"score": r["x"]} for r in rows]

    def warmup(self) -> None:
        if self.warmup_ms > 0:
            time.sleep(self.warmup_ms / 1000.0)


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mlops_factory.serving.app import create_app
    from mlops_factory.serving.worker import LOOPBACK_HOST, bind_listener, build_config

    pred = ScriptedPredictor(warmup_ms=args.warmup_ms, cold_calls=args.cold_calls, cold_ms=args.cold_ms)
    app = create_app(pred, timeout_s=args.timeout_s, max_concurrency=args.max_concurrency, warm_up=True)
    sock = bind_listener(LOOPBACK_HOST, args.port)
    config = build_config(
        app,
        LOOPBACK_HOST,
        args.port,
        timeout_s=args.timeout_s,
        max_concurrency=args.max_concurrency,
        log_level="warning",
    )
    config.access_log = False
    uvicorn.Server(config).run(sockets=[sock])
    return 0


def hold(args: argparse.Namespace) -> int:
    buf = bytearray(args.mib * 1024 * 1024)
    for i in range(0, len(buf), 4096):
        buf[i] = 1
    print("held", flush=True)
    time.sleep(args.seconds)
    return 0 if buf[0] == 1 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.testing.kits.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--warmup-ms", type=float, default=0.0)
    s.add_argument("--cold-calls", type=int, default=0)
    s.add_argument("--cold-ms", type=float, default=0.0)
    s.add_argument("--max-concurrency", type=int, default=32)
    s.add_argument("--timeout-s", type=float, default=10.0)
    h = sub.add_parser("hold")
    h.add_argument("--mib", type=int, required=True)
    h.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args(argv)
    return serve(a) if a.cmd == "serve" else hold(a)


if __name__ == "__main__":
    sys.exit(main())
