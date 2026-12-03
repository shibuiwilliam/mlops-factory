"""The control/review process of the local runtime (S04).

    python -m mlops_factory.runtime.review --port 8200 [--tracking-uri http://127.0.0.1:5001]

G03's loopback review page and permit API (`approval.app`), with the release records
(`runtime.releases`) as the source of the current release: the review shows the real rollback
target and a permit is issued against the release that serves the case now.

Operator tokens are read from the token registry once at start (`approval.tokens`); a token added
later needs a restart. Model Cards read the tracking run lazily, at the first review page, from the
given loopback MLflow server, else from the running factory server or its SQLite file, so the page is
up before MLflow is imported. Exit codes: 0 stopped, 3 project boundary error, 64 bad option.
"""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import FrameType
from typing import TYPE_CHECKING, Any

from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.runtime import releases

if TYPE_CHECKING:
    from mlops_factory.approval.review import ModelCardSource

EXIT_OK, EXIT_ROOT, EXIT_USAGE = 0, 3, 64


def _tracking(paths: FactoryPaths, tracking_uri: str | None) -> Any:
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking
    from mlops_factory.tracking.server import health, is_owned, read_state

    if tracking_uri is not None:
        return MlflowTracking.for_server(tracking_uri, lock_dir=paths.locks / "tracking")
    handle = read_state(paths.mlflow)
    if handle is not None and is_owned(handle) and health(handle.host, handle.port):
        return MlflowTracking.for_server(handle.url, lock_dir=paths.locks / "tracking")
    return MlflowTracking.local(paths.mlflow)


def lazy_model_cards(paths: FactoryPaths, tracking_uri: str | None) -> ModelCardSource:
    """G03's tracked Model Cards; the tracking store (and mlflow) is opened at the first card. One
    `TrackedModelCards`, so a review checks the explanation reports once for the panel and the card
    (E03 review)."""
    from mlops_factory.approval.review import TrackedModelCards

    return TrackedModelCards(paths, opener=lambda: _tracking(paths, tracking_uri))


def _ignore(signum: int, frame: FrameType | None) -> None:
    """Uvicorn re-raises the stop signal after its graceful shutdown; we then exit with 0."""


@contextmanager
def _graceful_signals() -> Generator[None]:
    previous = {sig: signal.signal(sig, _ignore) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.runtime.review", allow_abbrev=False)
    ap.add_argument("--port", type=int, required=True, help="explicit 127.0.0.1 port")
    ap.add_argument("--tracking-uri", default=None, help="loopback MLflow server for Model Cards")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        print("review: an explicit port 1-65535 is required", file=sys.stderr)
        return EXIT_USAGE
    if args.tracking_uri is not None and not args.tracking_uri.startswith("http://127.0.0.1:"):
        print("review: --tracking-uri must be a loopback http://127.0.0.1:<port> URL", file=sys.stderr)
        return EXIT_USAGE
    try:
        paths = FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        print(f"review: project boundary error: {exc}", file=sys.stderr)
        return EXIT_ROOT
    from mlops_factory.approval.app import serve
    from mlops_factory.approval.permits import PermitDesk
    from mlops_factory.approval.tokens import load_token_hashes

    desk = PermitDesk(
        paths,
        tokens=load_token_hashes(paths),
        current_release=releases.provider(paths),
        model_card=lazy_model_cards(paths, args.tracking_uri),
    )
    try:
        with _graceful_signals():
            serve(desk, port=args.port)
    finally:
        desk.close()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
