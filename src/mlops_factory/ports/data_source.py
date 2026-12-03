"""DataSource: resolves a registered asset and fetches its files (design 19 §3; today `data/fetch.py`).

Only registered assets are fetched (`assets/assets.yaml` today); the expected digests come from the
lock (`fetch.LOCK_PATH`), not from the source. The source publishes the files in its own asset
directory (today `.factory/data/raw/<asset>`), each file by atomic rename after it verified, and writes the
asset's manifest last: an asset counts as fetched only when its manifest exists. The bytes are data, never
instructions (design 10).
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from mlops_factory.contracts.base import Digest, FactoryModel, PosInt


class AssetFile(FactoryModel):
    name: str
    max_bytes: PosInt
    digest: Digest | None = None  # the locked digest; None until the first fetch pins it


class AssetDescriptor(FactoryModel):
    asset_id: str
    files: tuple[AssetFile, ...]


class FetchResult(FactoryModel):
    asset_id: str
    files: dict[str, Digest]  # path in the asset directory -> digest (extracted members included)
    fetched: Literal["cached", "downloaded"]
    location: str  # the project-relative asset directory


@runtime_checkable
class DataSource(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`). A fetch that is stopped writes no
      manifest and no lock; files it had already published are each verified (and match the lock when one
      is pinned).
    - `duplicate`: fetching an asset whose manifest exists and whose files still match it returns `cached`
      and downloads nothing.
    - `lost_response`: fetch again (returns `cached` when the first fetch wrote its manifest).
    - `cancel`: not applicable; a fetch is bounded by `timeout_s` and each file by its `max_bytes`.
    - `corrupt`: every file is hashed while it is fetched; a file whose digest differs from the locked one
      (or from the publisher's MD5), or a body shorter than its declared length that the transport delivered
      without an error, raises `CorruptData`; the partial file is removed and no manifest is written.

    Mapping of today's `fetch.FetchError`: an unregistered asset is `NotFound`; `offline` without a verified
    local copy, a URL outside the allow-list or not HTTPS, a body beyond `max_bytes`, an unsafe archive
    member (path traversal, link, suspicious ratio) and too many redirects are `Refused`; a checksum or MD5
    mismatch, a body shorter than its declared `Content-Length` that the transport delivered without an
    error, a damaged archive, and an extracted member that differs from its pin or is missing from the
    archive are `CorruptData`; an HTTP error status, a redirect without a location, and a transport error
    (`httpx.HTTPError`, which includes a connection closed before the declared length, reported by httpx as
    `RemoteProtocolError`; `OSError`) are `PortUnavailable`. `fetch.py` names these kinds with the
    `FetchError` subclasses `FetchNotFound`, `FetchRefused`, `FetchCorrupt` and `FetchUnavailable`.
    """

    def resolve(self, asset_id: str, *, timeout_s: float) -> AssetDescriptor: ...

    def fetch(self, asset_id: str, *, offline: bool = False, timeout_s: float) -> FetchResult:
        """Fetch (or verify the local copy of) one asset and return the digests of its files."""
        ...
