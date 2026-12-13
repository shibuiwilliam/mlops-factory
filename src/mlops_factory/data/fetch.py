"""Guarded download, verification and extraction of allow-listed public assets (D01).

Rules
- Only URLs declared in assets/assets.yaml, only hosts in `allowed_hosts`;
  every redirect hop is checked against the same allowlist; HTTPS is required
  (loopback is accepted only for tests).
- Streaming with a byte cap and Content-Length check into a `.partial` file;
  SHA-256 is computed while streaming; the file is published by atomic rename
  only after it matches the pinned digest (assets/assets.lock.json) and, when the
  publisher provides one, the publisher's MD5. A failure leaves nothing behind.
- Zip extraction accepts only the declared members, rejects absolute paths,
  `..`, symlinks, oversized members and suspicious compression ratios.
- Offline mode never touches the network; it verifies the local copy instead.
Downloaded content is data: nothing from it is executed or interpreted as an instruction.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
import yaml

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.paths import FactoryPaths

LOCK_PATH = "assets/assets.lock.json"
MAX_REDIRECTS = 5
MAX_RATIO = 200  # uncompressed/compressed
MAX_MEMBER_BYTES = 500 * 1024 * 1024
CHUNK = 1 << 16


class FetchError(RuntimeError):
    pass


# The kind of a failure (P04): every error below is raised as one of these subclasses, with the same message
# as before, so `except FetchError` callers are unaffected; the local DataSource adapter maps each kind to a
# port exception (`ports.data_source`) without reading messages.
class FetchNotFound(FetchError):
    """The asset is not registered."""


class FetchRefused(FetchError):
    """Outside what the fetcher permits (offline without a verified copy, a URL outside the allow-list or
    not HTTPS, a body beyond its cap, an unsafe archive member, too many redirects). Nothing was published."""


class FetchCorrupt(FetchError):
    """Bytes differ from their pin or from what was declared (checksum or publisher MD5 mismatch, a truncated
    body, an extracted member that differs from its pin or is missing). Nothing corrupt was published."""


class FetchUnavailable(FetchError):
    """The source could not be read: an HTTP error status, a redirect without a location, or a transport or
    file-system error."""


class FetchStopped(FetchUnavailable):
    """The caller's `should_stop` said stop: the asset was not published (no manifest, no lock written)."""


@dataclass(frozen=True)
class FileSpec:
    url: str
    name: str
    max_bytes: int
    extract: tuple[str, ...] = ()
    publisher_md5: str | None = None


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    case: str
    publisher: str
    license: str
    page: str
    files: tuple[FileSpec, ...]


def load_assets(root: Path) -> tuple[list[str], dict[str, AssetSpec]]:
    data = yaml.safe_load((root / "assets/assets.yaml").read_text())
    out: dict[str, AssetSpec] = {}
    for aid, a in data["datasets"].items():
        files = tuple(
            FileSpec(
                url=f["url"],
                name=f["name"],
                max_bytes=int(f["max_bytes"]),
                extract=tuple(f.get("extract", ())),
                publisher_md5=f.get("publisher_md5"),
            )
            for f in a["files"]
        )
        out[aid] = AssetSpec(aid, a["case"], a["publisher"], a["license"], a["page"], files)
    return list(data["allowed_hosts"]), out


def load_lock(root: Path) -> dict[str, Any]:
    p = root / LOCK_PATH
    if not p.exists():
        return {"schema_version": "factory.assets-lock/v1", "files": {}}
    data: dict[str, Any] = json.loads(p.read_text())
    return data


def save_lock(root: Path, lock: dict[str, Any]) -> None:
    (root / LOCK_PATH).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


MAX_MESSAGE_TEXT = 200
_URL_IN_TEXT = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?:[^/@\s'\"]*@)?(?P<rest>[^\s?#'\"]*)(?:[?#][^\s'\"]*)?"
)


def scrub_text(text: str) -> str:
    """Remote or caller-supplied text made safe for a message: URLs lose their userinfo, query and fragment
    (a redirect target is often a signed URL), control and format characters are escaped, and the length is
    bounded. Nothing a remote host sent reaches a message or a log unscrubbed."""
    text = _URL_IN_TEXT.sub(lambda m: m.group("scheme") + m.group("rest"), text)
    out = []
    for ch in text:
        if unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"):
            out.append(f"\\u{ord(ch):04x}" if ord(ch) > 0xFF else f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    clean = "".join(out)
    return clean if len(clean) <= MAX_MESSAGE_TEXT else clean[:MAX_MESSAGE_TEXT] + "..."


def scrub_url(url: str) -> str:
    """`url` as scheme, host and path only, scrubbed for a message."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return scrub_text("<unparsable URL>")
    return scrub_text(f"{parts.scheme}://{host}{parts.path}")


def _check_url(url: str, allowed: list[str], *, allow_loopback: bool) -> None:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError as exc:
        raise FetchRefused("unparsable URL") from exc
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if loopback and not allow_loopback:
        raise FetchRefused(f"loopback URL not allowed: {scrub_url(url)}")
    if not loopback and parts.scheme != "https":
        raise FetchRefused(f"HTTPS required: {scrub_url(url)}")
    if host not in allowed and not (loopback and allow_loopback):
        raise FetchRefused(f"host not in allowlist: {scrub_text(host)}")


def download(
    url: str,
    dest: Path,
    *,
    allowed: list[str],
    max_bytes: int,
    expected_sha256: str | None,
    publisher_md5: str | None = None,
    allow_loopback: bool = False,
    client_factory: Callable[[], httpx.Client] | None = None,
) -> dict[str, Any]:
    """Download `url` to `dest` atomically. Returns {"digest", "bytes", "final_url", "hops"}."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    partial.unlink(missing_ok=True)
    hops: list[str] = []
    current = url
    client = (client_factory or (lambda: httpx.Client(timeout=60.0, follow_redirects=False)))()
    try:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(current, allowed, allow_loopback=allow_loopback)
            with client.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise FetchUnavailable("redirect without Location")
                    hops.append(current)
                    try:
                        current = urljoin(current, loc)
                    except ValueError as exc:
                        raise FetchRefused("redirect to an unparsable URL") from exc
                    continue
                if resp.status_code != 200:
                    raise FetchUnavailable(f"HTTP {resp.status_code} for {scrub_url(current)}")
                declared = resp.headers.get("content-length")
                if declared is not None and not (declared.isascii() and declared.isdigit()):
                    raise FetchCorrupt("the Content-Length header is not a number")
                if declared is not None and int(declared) > max_bytes:
                    raise FetchRefused(f"declared size {int(declared)} exceeds cap {max_bytes}")
                sha, md5, n = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
                with partial.open("wb") as fh:
                    for chunk in resp.iter_bytes(CHUNK):
                        n += len(chunk)
                        if n > max_bytes:
                            raise FetchRefused(f"download exceeds cap {max_bytes}")
                        sha.update(chunk)
                        md5.update(chunk)
                        fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                if declared is not None and int(declared) != n:
                    raise FetchCorrupt(f"truncated download: {n} of {int(declared)} bytes")
                digest = "sha256:" + sha.hexdigest()
                if expected_sha256 is not None and digest != expected_sha256:
                    raise FetchCorrupt(f"checksum mismatch: {digest} != pinned {expected_sha256}")
                if publisher_md5 is not None and md5.hexdigest() != publisher_md5:
                    raise FetchCorrupt(f"publisher MD5 mismatch: {md5.hexdigest()} != {publisher_md5}")
                os.replace(partial, dest)
                return {"digest": digest, "bytes": n, "final_url": current, "hops": hops}
        raise FetchRefused("too many redirects")
    except (httpx.HTTPError, OSError) as exc:
        raise FetchUnavailable(f"{type(exc).__name__}: {scrub_text(str(exc))}") from exc
    finally:
        partial.unlink(missing_ok=True)
        client.close()


def safe_extract(
    archive: Path, members: tuple[str, ...], out_dir: Path, pinned: dict[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    """Extract only `members`; refuse traversal, links, bombs. Returns {member: {digest, bytes}}.

    A member is published (renamed into place) only after its digest matches `pinned`
    (review fix: mismatching members used to stay published)."""
    pinned = pinned or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        for info in zf.infolist():
            name = info.filename
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or name.startswith(("/", "\\")) or "\\" in name:
                raise FetchRefused(f"unsafe path in archive: {name!r}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise FetchRefused(f"symlink in archive: {name!r}")
        for m in members:
            found = infos.get(m)
            if found is None:
                raise FetchCorrupt(f"expected member {m!r} missing from {archive.name}")
            info = found
            if info.file_size > MAX_MEMBER_BYTES:
                raise FetchRefused(f"member {m!r} too large ({info.file_size})")
            if info.compress_size and info.file_size / max(info.compress_size, 1) > MAX_RATIO:
                raise FetchRefused(f"member {m!r} has a suspicious compression ratio")
            target = out_dir / PurePosixPath(m).name
            tmp = target.with_name(target.name + ".partial")
            sha, n = hashlib.sha256(), 0
            with zf.open(info) as src, tmp.open("wb") as dst:
                while chunk := src.read(CHUNK):
                    n += len(chunk)
                    if n > info.file_size or n > MAX_MEMBER_BYTES:
                        tmp.unlink(missing_ok=True)
                        raise FetchRefused(f"member {m!r} expands beyond its declared size")
                    sha.update(chunk)
                    dst.write(chunk)
            digest = "sha256:" + sha.hexdigest()
            if pinned.get(m) not in (None, digest):
                tmp.unlink(missing_ok=True)
                raise FetchCorrupt(f"extracted {m} differs from pinned digest")
            os.replace(tmp, target)
            result[m] = {"digest": "sha256:" + sha.hexdigest(), "bytes": n, "path": target.name}
    return result


def asset_dir(paths: FactoryPaths, asset_id: str) -> Path:
    return paths.raw / asset_id


def manifest_path(paths: FactoryPaths, asset_id: str) -> Path:
    return paths.data / "manifests" / f"{asset_id}.manifest.json"


def verify_local(paths: FactoryPaths, asset_id: str) -> DataManifest | None:
    """The cached manifest if every listed file still matches its digest, else None."""
    mp = manifest_path(paths, asset_id)
    if not mp.exists():
        return None
    man = DataManifest.model_validate_json(mp.read_text())
    base = asset_dir(paths, asset_id)
    for f in man.files:
        p = base / f.path
        if not p.is_file() or digest_file(p) != f.digest:
            return None
    return man


def fetch_asset(
    root: Path,
    asset_id: str,
    *,
    offline: bool = False,
    allow_loopback: bool = False,
    spec_override: tuple[list[str], dict[str, AssetSpec]] | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[DataManifest, str]:
    """Fetch (or verify) one asset. Returns (manifest, "cached" | "downloaded").

    `should_stop` (P04; None: never) is asked after each file is downloaded, after each extraction and right
    before the manifest and the lock are written; when it says stop, `FetchStopped` is raised and neither is
    written (files already published stay, each verified)."""

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise FetchStopped(f"{asset_id}: the fetch was stopped before it was published")

    paths = FactoryPaths(root).ensure()
    allowed, specs = spec_override or load_assets(root)
    if asset_id not in specs:
        raise FetchNotFound(f"unknown asset {asset_id!r}")
    spec = specs[asset_id]
    cached = verify_local(paths, asset_id)
    lock = load_lock(root)
    if cached is not None and all(
        lock["files"].get(f"{asset_id}/{e.path}") in (None, e.digest) for e in cached.files
    ):
        return cached, "cached"
    if offline:
        raise FetchRefused(f"{asset_id}: no verified local copy and offline mode is on")
    base = asset_dir(paths, asset_id)
    entries: list[FileEntry] = []
    retrieved = datetime.now(UTC)
    final_urls = []
    for f in spec.files:
        key = f"{asset_id}/{f.name}"
        info = download(
            f.url,
            base / f.name,
            allowed=allowed,
            max_bytes=f.max_bytes,
            expected_sha256=lock["files"].get(key),
            publisher_md5=f.publisher_md5,
            allow_loopback=allow_loopback,
            client_factory=client_factory,
        )
        lock["files"][key] = info["digest"]
        entries.append(FileEntry(path=f.name, digest=info["digest"], bytes=info["bytes"]))
        final_urls.append(info["final_url"])
        check_stop()
        if f.extract:
            pins = {
                m: lock["files"][f"{asset_id}/extracted/{PurePosixPath(m).name}"]
                for m in f.extract
                if f"{asset_id}/extracted/{PurePosixPath(m).name}" in lock["files"]
            }
            extracted = safe_extract(base / f.name, f.extract, base / "extracted", pins)
            for _m, meta in extracted.items():
                mkey = f"{asset_id}/extracted/{meta['path']}"
                lock["files"][mkey] = meta["digest"]
                entries.append(
                    FileEntry(path=f"extracted/{meta['path']}", digest=meta["digest"], bytes=meta["bytes"])
                )
            check_stop()
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=asset_id,
        kind="raw",
        case=spec.case,  # ty: ignore[invalid-argument-type]
        source=SourceRef(
            url=spec.files[0].url, license=spec.license, publisher=spec.publisher, retrieved_at=retrieved
        ),
        files=entries,
        created_at=retrieved,
        notes=[
            f"page: {spec.page}",
            *[f"final url: {u}" for u in final_urls],
            "license as declared by the publisher; confirmation by the data owner is pending",
        ],
    )
    mp = manifest_path(paths, asset_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    check_stop()
    mp.write_text(man.model_dump_json(indent=2))
    save_lock(root, lock)
    return man, "downloaded"
