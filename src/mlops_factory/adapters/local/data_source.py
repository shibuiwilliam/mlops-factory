"""The local DataSource: `data.fetch.fetch_asset` behind the DataSource port (design 19 §3, P04).

`fetch` calls `fetch_asset(root, asset_id, offline=...)` with today's registry (`assets/assets.yaml`) and lock
(`assets/assets.lock.json`), so the files under `.factory/data/raw/<asset>`, the lock and the manifest
(`.factory/data/manifests/<asset>.manifest.json`) are the ones a direct call writes. The only thing the
adapter adds:

- the HTTP client: today's client (`httpx.Client(timeout=60.0, follow_redirects=False)`, built by the same
  arguments) that also gives up once the call's stop event is set (`BoundedCalls`): a fetch that timed out
  stops at its next request or chunk, and `download` removes its partial file;
- `fetch_asset`'s `should_stop`, the same stop event: a fetch that timed out after its last byte arrived
  (while it waited for the end of the body, extracted an archive, or was about to publish) stops before it
  writes the manifest and the lock (`assets/assets.lock.json`). Files it had already published stay, each
  verified, as the port says. The one window left is a stop between that last check and the writes;
- one fetch of an asset at a time: an exclusive `flock` on `.factory/locks/fetch-<hash of the asset id>.lock`.
  A call that timed out keeps running until it notices its stop; a re-send waits for it (within its own time
  limit) instead of sharing its `.partial` file, which the stale call would otherwise remove. The lock also
  holds against another process that fetches through this adapter (a direct `fetch_asset` does not take it).

A read that blocks inside the socket is bounded by the client's own 60 s timeout, not by `timeout_s`; while
it blocks, the stale call keeps the asset's lock, and re-sends time out.

`resolve` reads the registry and the lock: the asset's downloaded files (`files` of `assets.yaml`; extracted
members are not listed there, they appear in `FetchResult.files`) with their cap and locked digest.

Error mapping (the port's docstring, by the kind `fetch.py` raises): `FetchNotFound` is `NotFound`,
`FetchRefused` is `Refused`, `FetchCorrupt` is `CorruptData`, `FetchUnavailable` (an HTTP error status, a
transport or file error) is `PortUnavailable`. A truncated body is `CorruptData` only when the transport
delivered it without an error (`fetch.py`'s Content-Length check); a connection closed before the declared
length is reported by httpx as `RemoteProtocolError`, a transport error, so it is `PortUnavailable`. Errors
`fetch_asset` lets through today are mapped as well: a damaged archive (`zipfile.BadZipFile`) and a registry,
lock or manifest that cannot be read are `CorruptData`, any other `OSError` is `PortUnavailable`.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import threading
import zipfile
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import httpx
import yaml

from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.data.fetch import (
    FetchCorrupt,
    FetchError,
    FetchNotFound,
    FetchRefused,
    asset_dir,
    fetch_asset,
    load_assets,
    load_lock,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.data_source import AssetDescriptor, AssetFile, FetchResult
from mlops_factory.ports.errors import CorruptData, NotFound, PortError, PortTimeout, PortUnavailable, Refused

# today's client arguments (`data.fetch.download`'s default client)
CLIENT_TIMEOUT_S = 60.0
LOCK_POLL_S = 0.02


@contextlib.contextmanager
def _one_fetch_per_asset(paths: FactoryPaths, asset_id: str, stop: threading.Event) -> Generator[None]:
    """Hold the asset's fetch lock; give up (`PortTimeout`) once `stop` is set while waiting for it."""
    name = hashlib.sha256(asset_id.encode()).hexdigest()[:16]
    paths.locks.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.locks / f"fetch-{name}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if stop.wait(LOCK_POLL_S):
                    raise PortTimeout(
                        f"fetch {asset_id}: another fetch of the asset is still running"
                    ) from None
        yield
    finally:
        os.close(fd)  # releases the lock


class _Stopped(httpx.TransportError):
    """The fetch's time limit passed; the transfer gives up (`download` removes the partial file)."""


class _StoppableStream(httpx.SyncByteStream):
    def __init__(self, inner: httpx.SyncByteStream, stop: threading.Event) -> None:
        self._inner = inner
        self._stop = stop

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._inner:
            if self._stop.is_set():
                raise _Stopped("the fetch was stopped (its time limit passed)")
            yield chunk

    def close(self) -> None:
        self._inner.close()


class _StoppableClient(httpx.Client):
    """Today's download client; it starts no request and hands over no chunk once `stop` is set."""

    def __init__(self, stop: threading.Event, transport: httpx.BaseTransport | None) -> None:
        super().__init__(timeout=CLIENT_TIMEOUT_S, follow_redirects=False, transport=transport)
        self._stop = stop

    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if self._stop.is_set():
            raise _Stopped("the fetch was stopped (its time limit passed)", request=request)
        response = super().send(request, **kwargs)
        if isinstance(response.stream, httpx.SyncByteStream):
            response.stream = _StoppableStream(response.stream, self._stop)
        return response


def _port_error(exc: BaseException) -> PortError:
    if isinstance(exc, PortError):
        return exc
    if isinstance(exc, FetchNotFound):
        return NotFound(str(exc))
    if isinstance(exc, FetchRefused):
        return Refused(str(exc))
    if isinstance(exc, FetchCorrupt):
        return CorruptData(str(exc))
    if isinstance(exc, FetchError):  # FetchUnavailable (and any kind added later: the outcome is unknown)
        return PortUnavailable(str(exc))
    if isinstance(exc, zipfile.BadZipFile):
        return CorruptData(f"damaged archive: {exc}")
    if isinstance(exc, OSError):
        return PortUnavailable(f"{type(exc).__name__}: {exc}")
    # yaml.YAMLError, pydantic's ValidationError (a ValueError), json errors, a malformed registry entry
    return CorruptData(f"the asset registry, lock or manifest cannot be read ({type(exc).__name__})")


_MAPPED = (FetchError, zipfile.BadZipFile, OSError, yaml.YAMLError, ValueError, KeyError, TypeError)


class LocalDataSource:
    """The DataSource port over `fetch_asset` and the project at `root`."""

    def __init__(
        self,
        root: Path,
        *,
        allow_loopback: bool = False,
        transport: httpx.BaseTransport | None = None,
        calls: BoundedCalls | None = None,
    ) -> None:
        """`allow_loopback` and `transport` are `fetch_asset`'s test switches (a loopback or in-memory
        source); the composition root leaves both at their defaults."""
        self.root = Path(root)
        self._allow_loopback = allow_loopback
        self._transport = transport
        self._calls = calls or BoundedCalls()

    def __repr__(self) -> str:
        return f"LocalDataSource({str(self.root)!r})"

    def resolve(self, asset_id: str, *, timeout_s: float) -> AssetDescriptor:
        check_timeout("resolve", timeout_s)

        def call(stop: threading.Event) -> AssetDescriptor:
            try:
                _allowed, specs = load_assets(self.root)
                if asset_id not in specs:
                    raise NotFound(f"unknown asset {asset_id!r}")
                pins = load_lock(self.root)["files"]
                files = tuple(
                    AssetFile(name=f.name, max_bytes=f.max_bytes, digest=pins.get(f"{asset_id}/{f.name}"))
                    for f in specs[asset_id].files
                )
            except _MAPPED as exc:
                raise _port_error(exc) from exc
            return AssetDescriptor(asset_id=asset_id, files=files)

        return self._calls.run("resolve", call, timeout_s)

    def fetch(self, asset_id: str, *, offline: bool = False, timeout_s: float) -> FetchResult:
        """Fetch (or verify the local copy of) one asset with `fetch_asset`."""
        check_timeout("fetch", timeout_s)

        def call(stop: threading.Event) -> FetchResult:
            try:
                with _one_fetch_per_asset(FactoryPaths(self.root), asset_id, stop):
                    manifest, how = fetch_asset(
                        self.root,
                        asset_id,
                        offline=offline,
                        allow_loopback=self._allow_loopback,
                        client_factory=lambda: _StoppableClient(stop, self._transport),
                        should_stop=stop.is_set,
                    )
            except _MAPPED as exc:
                raise _port_error(exc) from exc
            location = asset_dir(FactoryPaths(self.root), asset_id).relative_to(self.root).as_posix()
            return FetchResult(
                asset_id=asset_id,
                files={e.path: e.digest for e in manifest.files},
                fetched="cached" if how == "cached" else "downloaded",
                location=location,
            )

        return self._calls.run("fetch", call, timeout_s)
