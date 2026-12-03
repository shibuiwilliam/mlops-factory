"""Loopback-only Uvicorn worker for one frozen candidate (S01).

    python -m mlops_factory.serving.worker --candidate sha256:<64 hex> --port 8101 \
        [--timeout-s 10] [--max-concurrency 2] [--max-body-bytes 1048576] [--warmup-timeout-s 300] \
        [--record-timeout-s 2]

The project root is resolved like every other command (`FACTORY_PROJECT_ROOT` or the nearest
pyproject with `[tool.mlops-factory] root = true`). There is no host option and no loader
option: the worker binds 127.0.0.1 only and resolves the case loader only through
`interfaces.predictor.LOADERS`.

Start sequence: arguments -> project root -> the port must be free (probe connect + bind; an
occupied port is never touched) -> verify the bundle and build the Predictor
(`serving.loader`) -> open the prediction record store in `.factory/control.sqlite` (S02: every
prediction is reserved before inference and recorded before its 200, `serving.records`) -> bind +
listen on 127.0.0.1:<port> -> Uvicorn (one process, no reload, access log without bodies) ->
background warm-up (`/readyz` turns 200 afterwards; a failed warm-up stops the worker).
SIGTERM/SIGINT stop it gracefully with exit code 0.

Exit codes: 0 stopped normally, 1 unexpected server failure, 2 bad arguments (argparse),
3 project boundary error, 64 invalid option value or non-loopback host, 65 bundle/loader refused
(PredictorLoadError), 70 warm-up failed, 74 prediction record store unavailable at start,
75 port already in use.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import signal
import socket
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import FrameType
from typing import Any

import uvicorn
from fastapi import FastAPI
from uvicorn.config import LOGGING_CONFIG

from mlops_factory.interfaces.predictor import Predictor, PredictorLoadError
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.serving.app import (
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_TIMEOUT_S,
    DEFAULT_WARMUP_TIMEOUT_S,
    ExplanationService,
    InferenceRecorder,
    check_limits,
    create_app,
)
from mlops_factory.serving.explain import (
    DEFAULT_EXPLAIN_CONCURRENCY,
    DEFAULT_EXPLAIN_RECORDS,
    DEFAULT_EXPLAIN_TIMEOUT_S,
    ExplainLimits,
    ExplanationLog,
    explainer_for,
)
from mlops_factory.serving.jobs import JobLimits, JobService
from mlops_factory.serving.loader import load_predictor
from mlops_factory.serving.records import (
    DEFAULT_RECORD_TIMEOUT_S,
    PredictionStore,
    ReleaseRef,
    bundle_summary_fields,
)

LOOPBACK_HOST = "127.0.0.1"
BACKLOG = 128
EXIT_OK, EXIT_FAIL, EXIT_ROOT = 0, 1, 3
EXIT_USAGE, EXIT_LOAD, EXIT_WARMUP, EXIT_RECORDS, EXIT_PORT_IN_USE = 64, 65, 70, 74, 75

log = logging.getLogger("mlops_factory.serving")


class ServingError(RuntimeError):
    exit_code = EXIT_FAIL


class NotLoopback(ServingError):
    """Only 127.0.0.1 is served (docs/design/07-serving.md)."""

    exit_code = EXIT_USAGE


class InvalidOption(ServingError):
    exit_code = EXIT_USAGE


class PortInUse(ServingError):
    """Something holds the port; it was not touched."""

    exit_code = EXIT_PORT_IN_USE


def check_loopback(host: str) -> None:
    if host != LOOPBACK_HOST:
        raise NotLoopback(f"the serving worker binds {LOOPBACK_HOST} only, not {host!r}")


def check_port(port: int) -> None:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise InvalidOption(f"an explicit port 1-65535 is required, got {port!r}")


def ensure_port_free(host: str, port: int) -> None:
    """Refuse an occupied port without touching its owner: a listener on it (also a wildcard one,
    which a specific bind with SO_REUSEADDR could shadow) or an address that cannot be bound."""
    check_loopback(host)
    check_port(port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        if probe.connect_ex((host, port)) == 0:
            raise PortInUse(f"port {port} on {host} is already in use (another process accepts connections)")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as exc:
            raise PortInUse(f"port {port} on {host} is already in use ({exc.strerror or exc})") from exc


def bind_listener(host: str, port: int) -> socket.socket:
    """The listening socket handed to Uvicorn (bound and listening before Uvicorn starts)."""
    ensure_port_free(host, port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # like Uvicorn: a TIME_WAIT left by a previous worker on this port is not "in use"
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(BACKLOG)
    except OSError as exc:
        sock.close()
        raise PortInUse(f"port {port} on {host} is already in use ({exc.strerror or exc})") from exc
    return sock


ACCESS_ROUTES = frozenset({"/livez", "/readyz", "/v1/predict", "/v1/explain", "/v1/jobs"})


class AccessRouteFilter(logging.Filter):
    """Access lines keep client, method, route and status. Query strings and unknown paths are
    client-chosen text: the query is dropped and an unknown path becomes `/<other>`."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            client, method, path, version, status = args
            route = str(path).split("?", 1)[0]
            record.args = (client, method, route if route in ACCESS_ROUTES else "/<other>", version, status)
        return True


def log_config() -> dict[str, Any]:
    """Uvicorn's logging (access lines: method, known route, status; never bodies) plus ours."""
    cfg: dict[str, Any] = copy.deepcopy(LOGGING_CONFIG)
    for formatter in cfg["formatters"].values():
        formatter["use_colors"] = False
    cfg["filters"] = {"access_route": {"()": AccessRouteFilter}}
    cfg["handlers"]["access"]["filters"] = ["access_route"]
    cfg["loggers"]["mlops_factory.serving"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    return cfg


def build_config(
    app: FastAPI,
    host: str,
    port: int,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    log_level: str = "info",
    explain_timeout_s: float = 0.0,
) -> uvicorn.Config:
    check_loopback(host)
    check_port(port)
    return uvicorn.Config(
        app,
        host=host,
        port=port,
        reload=False,
        workers=1,
        lifespan="on",
        access_log=True,
        log_config=log_config(),
        log_level=log_level,
        use_colors=False,
        proxy_headers=False,
        server_header=False,
        # connections + tasks before Uvicorn itself answers 503 (bounds idle/slow clients too)
        limit_concurrency=max(64, 8 * max_concurrency),
        # a running explanation may finish (and be recorded) within the shutdown grace (E04)
        timeout_graceful_shutdown=math.ceil(max(timeout_s, explain_timeout_s)) + 1,
    )


def _ignore_signal(signum: int, frame: FrameType | None) -> None:
    """Uvicorn re-raises the stop signal after its graceful shutdown; we then exit with 0."""


@contextmanager
def _graceful_signals() -> Generator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {sig: signal.signal(sig, _ignore_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def serve(
    predictor: Predictor,
    host: str,
    port: int,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    warm_up: bool = True,
    warmup_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S,
    recorder: InferenceRecorder | None = None,
    explainer: ExplanationService | None = None,
    jobs: JobService | None = None,
    log_level: str = "info",
) -> int:
    """Serve `predictor` on 127.0.0.1:`port` until SIGTERM/SIGINT (blocks).

    Raises NotLoopback, InvalidOption or PortInUse before anything is served. Returns EXIT_OK
    after a normal stop, EXIT_WARMUP if warm-up failed (the worker never became ready) and
    EXIT_FAIL if Uvicorn could not start.
    """
    check_loopback(host)
    check_port(port)
    fatal: list[str] = []
    servers: list[uvicorn.Server] = []

    def on_fatal(reason: str) -> None:
        fatal.append(reason)
        for server in servers:
            server.should_exit = True

    try:
        app = create_app(
            predictor,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            max_body_bytes=max_body_bytes,
            warm_up=warm_up,
            warmup_timeout_s=warmup_timeout_s,
            on_fatal=on_fatal,
            recorder=recorder,
            explainer=explainer,
            jobs=jobs,
        )
    except ValueError as exc:
        raise InvalidOption(str(exc)) from exc
    sock = bind_listener(host, port)
    try:
        config = build_config(
            app,
            host,
            port,
            timeout_s=timeout_s,
            max_concurrency=max_concurrency,
            log_level=log_level,
            explain_timeout_s=explainer.timeout_s if explainer is not None and explainer.available else 0.0,
        )
        server = uvicorn.Server(config)
        servers.append(server)
        info = predictor.info
        log.info(
            "serving candidate %s (model version %s) on http://%s:%d",
            info.candidate,
            info.model_version,
            host,
            port,
        )
        with _graceful_signals():
            try:
                server.run(sockets=[sock])
            except SystemExit as exc:  # Uvicorn's startup failure exit
                log.error("uvicorn could not start (exit %s)", exc.code)
                return EXIT_FAIL
    finally:
        sock.close()
    if fatal:
        log.error("worker stopped: %s", fatal[0])
        return EXIT_WARMUP
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m mlops_factory.serving.worker",
        description="Serve one frozen candidate on 127.0.0.1 (S01).",
        allow_abbrev=False,
    )
    ap.add_argument("--candidate", required=True, help="candidate digest sha256:<64 hex> (no aliases)")
    ap.add_argument("--port", type=int, required=True, help="explicit loopback port")
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="inference timeout")
    ap.add_argument("--max-concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    ap.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    ap.add_argument("--warmup-timeout-s", type=float, default=DEFAULT_WARMUP_TIMEOUT_S)
    ap.add_argument(
        "--record-timeout-s",
        type=float,
        default=DEFAULT_RECORD_TIMEOUT_S,
        help="upper bound of one prediction record write (S02); past it the request is answered 503",
    )
    ap.add_argument(
        "--explain", choices=("on", "off"), default="on", help="serve POST /v1/explain (E04); off answers 501"
    )
    ap.add_argument(
        "--explain-max-concurrency",
        type=int,
        default=DEFAULT_EXPLAIN_CONCURRENCY,
        help="explanations at once (1-2), apart from the prediction slots",
    )
    ap.add_argument(
        "--explain-timeout-s",
        type=float,
        default=DEFAULT_EXPLAIN_TIMEOUT_S,
        help="explanation deadline (0 < s <= 120)",
    )
    ap.add_argument(
        "--explain-max-records",
        type=int,
        default=DEFAULT_EXPLAIN_RECORDS,
        help="records per explanation request (1-64)",
    )
    ap.add_argument(
        "--jobs",
        choices=("on", "off"),
        default="off",
        help="serve /v1/jobs (V04); needs the Temporal dev server and a router",
    )
    return ap


def _say(message: str) -> None:
    print(f"serving: {message}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        check_port(args.port)
        check_limits(
            timeout_s=args.timeout_s,
            max_concurrency=args.max_concurrency,
            max_body_bytes=args.max_body_bytes,
            warmup_timeout_s=args.warmup_timeout_s,
        )
        rt = args.record_timeout_s
        if not (math.isfinite(rt) and 0 < rt < args.timeout_s):
            raise ValueError(f"record_timeout_s must be positive and below timeout_s, got {rt!r}")
        explain_limits = ExplainLimits(
            max_records=args.explain_max_records,
            timeout_s=args.explain_timeout_s,
            max_concurrency=args.explain_max_concurrency,
        )
    except (ServingError, ValueError) as exc:
        _say(f"invalid option: {exc}")
        return EXIT_USAGE
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        _say(f"project boundary error: {exc}")
        return EXIT_ROOT
    try:
        ensure_port_free(LOOPBACK_HOST, args.port)
        loaded = load_predictor(FactoryPaths(root), args.candidate, warmup=False)
    except ServingError as exc:
        _say(f"refused to start: {exc}")
        return exc.exit_code
    except PredictorLoadError as exc:
        _say(f"refused to start: {exc}")
        return EXIT_LOAD
    _say(
        f"verified candidate {loaded.candidate} (case {loaded.manifest.case}, "
        f"model version {loaded.manifest.run.mlflow_model_version}, bundle {loaded.object_digest})"
    )
    paths = FactoryPaths(root)
    try:
        # until S05 the route is this worker's single release (route generation 0)
        release = ReleaseRef.single(
            loaded.predictor.info,
            artifact_digest=loaded.object_digest,
            bundle=loaded.object_digest,
            # only the input fields the verified bundle declares numeric are summarised in events
            summary_fields=bundle_summary_fields(loaded.bundle_dir),
        )
        store = PredictionStore.open(
            paths.control_db, release, record_timeout_s=args.record_timeout_s, timeout_s=args.timeout_s
        )
    except Exception as exc:  # noqa: BLE001 - without durable records no prediction may be served
        _say(f"refused to start: prediction record store unavailable ({type(exc).__name__}: {exc})"[:600])
        return EXIT_RECORDS
    # explanations of this verified candidate (E04); a case without units answers 501, never empty
    explainer = explainer_for(
        paths,
        loaded,
        limits=explain_limits,
        log=ExplanationLog.for_paths(paths, store.digester),
        enabled=args.explain == "on",
    )
    jobs: JobService | None = None
    if args.jobs == "on":
        from mlops_factory.batch.steps import active_profile_name
        from mlops_factory.orchestration.inference import build_job_service

        jobs = build_job_service(paths, limits=JobLimits.for_profile(active_profile_name()))
    try:
        return serve(
            loaded.predictor,
            LOOPBACK_HOST,
            args.port,
            timeout_s=args.timeout_s,
            max_concurrency=args.max_concurrency,
            max_body_bytes=args.max_body_bytes,
            warm_up=True,
            warmup_timeout_s=args.warmup_timeout_s,
            recorder=store,
            explainer=explainer,
            jobs=jobs,
        )
    except ServingError as exc:
        _say(f"refused to start: {exc}")
        return exc.exit_code
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
