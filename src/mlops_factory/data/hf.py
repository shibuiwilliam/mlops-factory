"""Import of a person-registered Hugging Face dataset or model: `inspect` and `fetch` (D05, ADR-0087).

Only an entry of the human-held allow-list (`data.hf_allowlist`, `contracts/hf/allow-list.yaml`) is fetched,
and only the repo, the commit SHA and the files that entry lists. Each file goes through the existing
download route (`data.fetch.download`: host allow-list, HTTPS, redirect checks, a byte cap that is the
listed size, SHA-256 while streaming) into a staging directory. Size, SHA-256 and a content check (Parquet and
safetensors framing; JSON without `auto_map` or `trust_remote_code`) pass before anything is published: the
staging directory is renamed into place whole, so a failure leaves nothing behind.

No credential is ever sent: the client has no auth, a request hook refuses an `Authorization` or
`Proxy-Authorization` header, and no environment token, token file, netrc entry or proxy setting is read
(`trust_env=False`: a machine that needs an environment proxy cannot use this route; that is accepted, a
credential in the environment is the risk it removes). Cookies are not kept or sent: a cookie a host sets
(on a redirect, for instance) is not a credential of ours, so the cookie jar is disabled and a `Cookie`
header is removed from every request. v1 does not handle gated or private repos. The records hold no token
and no query string (redirect targets are signed URLs; only the hosts are kept), and an error message holds
no text the remote sent but a scrubbed URL (`data.fetch.scrub_url`).

`inspect` reads repo metadata only, and prints a registration proposal: names, sizes, hashes, the license and
verdicts. It never prints a row or the card text. It registers nothing; a person edits the allow-list.

The redirect hosts of the hub's file store are not measured here (ADR-0087, limits): `HF_DOWNLOAD_HOSTS` is a
starting point that a person's real connection (D08) must measure and may extend; the match is exact and
HTTPS only (no suffix match). Nothing here ran against the real hub.

A published tree is the entry's files plus `provenance.json` and `manifest.json`, exactly, written into the
staging directory and renamed into place with it; `data/manifests/hf-<id>.manifest.json` is a copy for the
tools that look there, rewritten from the tree. A copy is "cached" only if the tree, listing included, is
exactly that (no extra file, no link) and every digest matches.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.fetch import (
    FetchCorrupt,
    FetchStopped,
    FetchUnavailable,
    download,
    manifest_path,
)
from mlops_factory.data.hf_allowlist import (
    ALLOW_LIST_PATH,
    COMMIT_HEX,
    MANIFEST_FILE,
    MAX_JSON_SCAN_BYTES,
    PROVENANCE_FILE,
    RESERVED_NAMES,
    HfAllowList,
    HfEntry,
    HfRefused,
    check_entry,
    check_file_name,
    license_verdict,
    load_allow_list,
)
from mlops_factory.paths import FactoryPaths

HF_ENDPOINT = "https://huggingface.co"
# the hub and the hosts its file redirects are known to use; NOT measured by this task (see the module doc):
# D08's real connection must measure the redirect hosts. Exact match, HTTPS only; no suffix match, so a new
# host is a person's decision and an unmeasured one is refused.
HF_DOWNLOAD_HOSTS = ["huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co"]
PROVENANCE_SCHEMA = "factory.hf-provenance/v1"
ASSET_PREFIX = "hf:"
MAX_METADATA_BYTES = 4 * 1024 * 1024
MAX_PROPOSED_FILES = 1000
_REFUSED_CREDENTIAL_HEADERS = ("authorization", "proxy-authorization")
_FORBIDDEN_JSON_KEYS = frozenset({"auto_map", "trust_remote_code", "custom_pipelines"})
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]{0,199}")  # fullmatch only: `$` lets a newline through
_STAGING_PREFIX = ".hf-staging-"

ClientFactory = Callable[[], httpx.Client]


class _NoCookies(httpx.Cookies):
    """A cookie jar that keeps nothing and adds nothing."""

    def extract_cookies(self, response: httpx.Response) -> None:
        return None

    def set_cookie_header(self, request: httpx.Request) -> None:
        return None


def _refuse_credentials(request: httpx.Request) -> None:
    """Request hook: refuse a credential, drop a cookie (it is never ours: a host set it)."""
    for header in _REFUSED_CREDENTIAL_HEADERS:
        if header in request.headers:
            raise HfRefused("credentials", f"a request carries a {header} header; no credential is sent")
    if request.url.username or request.url.password:
        raise HfRefused("credentials", "a request URL carries credentials; no credential is sent")
    if "cookie" in request.headers:
        del request.headers["cookie"]


def _no_cookie_jar(client: httpx.Client) -> httpx.Client:
    client._cookies = _NoCookies()  # httpx has no public way to install a jar of another class
    return client


def default_client(*, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """An anonymous client: no auth, no environment (`trust_env=False`: no proxy setting, no netrc, no
    certificate path from the environment), no cookie jar, no redirect following (the download loop checks
    every hop), and the credential refusal as a request hook. `transport` is the seam of the tests."""
    return _no_cookie_jar(
        httpx.Client(
            transport=transport,
            timeout=60.0,
            follow_redirects=False,
            trust_env=False,
            auth=httpx.Auth(),
            headers={"User-Agent": "mlops-factory-hf-import", "Accept-Encoding": "identity"},
            event_hooks={"request": [_refuse_credentials]},
        )
    )


def _anonymous(factory: ClientFactory | None) -> ClientFactory:
    """`factory` (default: `default_client`) with the credential refusal and the empty cookie jar added to
    whatever client it makes."""

    def make() -> httpx.Client:
        client = _no_cookie_jar((factory or default_client)())
        hooks = client.event_hooks
        if _refuse_credentials not in hooks["request"]:
            hooks["request"] = [_refuse_credentials, *hooks["request"]]
            client.event_hooks = hooks
        return client

    return make


# ---- locations -----


def _repo_path(kind: str, repo: str) -> str:
    return f"datasets/{repo}" if kind == "dataset" else repo


def resolve_url(kind: str, repo: str, commit: str, name: str) -> str:
    return f"{HF_ENDPOINT}/{_repo_path(kind, repo)}/resolve/{commit}/{quote(name, safe='/')}"


def asset_name(entry_id: str) -> str:
    """The directory and manifest id of an entry: `hf-<id>` (`hf:<id>` is what the command line says)."""
    return f"hf-{entry_id}"


def asset_dir(paths: FactoryPaths, entry_id: str) -> Path:
    return paths.raw / asset_name(entry_id)


_ENTRY_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def parse_asset_ref(ref: str) -> str:
    """The id of `hf:<id>`; a malformed name is refused without being echoed."""
    if not ref.startswith(ASSET_PREFIX) or not _ENTRY_ID.fullmatch(ref[len(ASSET_PREFIX) :]):
        raise HfRefused("unlisted", "an asset is named hf:<id> (lowercase letters, digits, - and _)")
    return ref[len(ASSET_PREFIX) :]


def _bare_url(url: str) -> str:
    """scheme, host and path only: a redirect target is a signed URL whose query is not recorded."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}{parts.path}"


# ---- content checks -----


def _walk_keys(value: Any, depth: int = 0) -> bool:
    if depth > 200:
        raise RecursionError
    if isinstance(value, dict):
        return any(k in _FORBIDDEN_JSON_KEYS or _walk_keys(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return any(_walk_keys(v, depth + 1) for v in value)
    return False


def check_content(kind: str, name: str, path: Path) -> None:
    """The framing of one downloaded file, before it is published. Never reads the file into a message."""
    lower = name.lower()
    size = path.stat().st_size
    if lower.endswith(".parquet"):
        with path.open("rb") as fh:
            head = fh.read(4)
            fh.seek(max(size - 4, 0))
            tail = fh.read(4)
        if head != b"PAR1" or tail != b"PAR1" or size < 12:
            raise HfRefused("content", f"{name}: not a Parquet file")
    elif lower.endswith(".safetensors"):
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                raise HfRefused("content", f"{name}: not a safetensors file")
            n = int.from_bytes(raw_len, "little")
            if n < 2 or n > 100 * 1024 * 1024 or n + 8 > size:
                raise HfRefused("content", f"{name}: not a safetensors file")
            header = fh.read(n)
        try:
            doc = json.loads(header.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise HfRefused("content", f"{name}: not a safetensors file") from exc
        if not isinstance(doc, dict):
            raise HfRefused("content", f"{name}: not a safetensors file")
    elif lower.endswith(".json"):
        if size > MAX_JSON_SCAN_BYTES:
            raise HfRefused("content", f"{name}: too large to check for remote code")
        try:
            doc = json.loads(path.read_bytes().decode("utf-8"))
            found = _walk_keys(doc)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise HfRefused("content", f"{name}: not JSON that can be checked") from exc
        if found:
            raise HfRefused(
                "remote_code", f"{name}: names auto_map, trust_remote_code or custom pipelines (code to run)"
            )


# ---- local verification and provenance -----


def _entry_files(entry: HfEntry) -> list[dict[str, Any]]:
    return [{"name": f.name, "size": f.size, "sha256": f.sha256} for f in entry.files]


def _provenance(entry: HfEntry, retrieved_at: datetime, final_hosts: list[str]) -> dict[str, Any]:
    return {
        "schema_version": PROVENANCE_SCHEMA,
        "asset": f"{ASSET_PREFIX}{entry.id}",
        "kind": entry.kind,
        "repo": entry.repo,
        "commit": entry.commit,
        "source_url": f"{HF_ENDPOINT}/{_repo_path(entry.kind, entry.repo)}/tree/{entry.commit}",
        "files": _entry_files(entry),
        "license": entry.license,
        "purpose": entry.purpose,
        "personal_data": entry.personal_data,
        "personal_data_accepted_by": entry.personal_data_accepted_by,
        "approver": entry.approver,
        "approved_on": entry.date,
        "entry_digest": digest_json(entry.model_dump(mode="json")),
        "retrieved_at": retrieved_at.isoformat(),
        "download_hosts": sorted(set(final_hosts)),
        "anonymous": True,
        "rights_note": (
            "the license is as the approver recorded it; it is not a check of the rights to the training data"
        ),
    }


def _manifest_of(entry: HfEntry, retrieved: datetime, source_url: str) -> DataManifest:
    return DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=asset_name(entry.id),
        kind="raw",
        source=SourceRef(
            url=source_url,
            license=entry.license,
            publisher=entry.repo.split("/")[0],
            retrieved_at=retrieved,
        ),
        files=[FileEntry(path=f.name, digest=f.sha256, bytes=f.size) for f in entry.files],
        created_at=retrieved,
        notes=[
            f"revision {entry.commit}",
            f"huggingface {entry.kind} {entry.repo}",
            f"approved by {entry.approver} on {entry.date}; purpose: {entry.purpose}",
            f"personal data: {entry.personal_data}",
            "license as recorded by the approver; confirmation of the rights to the data is theirs",
            f"provenance: {asset_name(entry.id)}/{PROVENANCE_FILE}",
        ],
    )


def _tree_is_exactly(base: Path, files: set[str]) -> bool:
    """Whether `base` holds exactly `files` (posix paths below it): regular files only, no link of any kind
    (a symlinked directory included), no other file, no directory that holds none of them."""
    if base.is_symlink() or not base.is_dir():
        return False
    wanted_dirs = {
        PurePosixPath(n).parents[i].as_posix()
        for n in files
        for i in range(len(PurePosixPath(n).parents) - 1)
    }
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        here = Path(dirpath)
        for d in dirnames:
            rel = (here / d).relative_to(base).as_posix()
            if (here / d).is_symlink() or rel not in wanted_dirs:
                return False
        for fn in filenames:
            p = here / fn
            if not stat.S_ISREG(p.lstat().st_mode):
                return False
            seen.add(p.relative_to(base).as_posix())
    return seen == files


def verify_local(paths: FactoryPaths, entry: HfEntry) -> DataManifest | None:
    """The manifest of the published tree when that tree is exactly this entry, else None.

    Exactly: the directory holds the entry's files plus `provenance.json` and `manifest.json` and nothing
    else (no extra file, no link); the provenance names the same repo, commit, kind, license and files; the
    manifest names the same asset, license, commit, digests and sizes; every file has its listed size and
    digest. A changed entry, an extra file or a changed byte is not cached. The tree is the authority: the
    copy under `data/manifests/` is not read."""
    base = asset_dir(paths, entry.id)
    names = {f.name for f in entry.files}
    if not _tree_is_exactly(base, names | set(RESERVED_NAMES)):
        return None
    try:
        prov = json.loads((base / PROVENANCE_FILE).read_text())
        man = DataManifest.model_validate_json((base / MANIFEST_FILE).read_text())
    except (ValueError, OSError):
        return None
    same = (
        prov.get("repo") == entry.repo
        and prov.get("commit") == entry.commit
        and prov.get("kind") == entry.kind
        and prov.get("license") == entry.license
        and prov.get("files") == _entry_files(entry)
        and prov.get("entry_digest") == digest_json(entry.model_dump(mode="json"))
        and man.asset_id == asset_name(entry.id)
        and man.source.license == entry.license
        and f"revision {entry.commit}" in man.notes
        and {e.path: (e.digest, e.bytes) for e in man.files}
        == {f.name: (f.sha256, f.size) for f in entry.files}
    )
    if not same:
        return None
    for f in entry.files:
        p = base / f.name
        if p.stat().st_size != f.size or digest_file(p) != f.sha256:
            return None
    return man


# ---- fetch -----


def _load(root: Path, allow_list: HfAllowList | None) -> HfAllowList:
    return allow_list if allow_list is not None else load_allow_list(root / ALLOW_LIST_PATH)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path, ignore_errors=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: it exists, owned by another user
        return True
    return True


def _clean_stale_staging(raw: Path) -> None:
    """Remove the staging directories of processes that are gone (a crash leaves one behind)."""
    for p in raw.glob(f"{_STAGING_PREFIX}*"):
        m = re.fullmatch(rf"{re.escape(_STAGING_PREFIX)}.+-(\d+)", p.name)
        if m is not None and not _pid_alive(int(m.group(1))):
            _remove(p)


def _recover_old(final: Path) -> None:
    """A crash between the two renames of a publish leaves the previous tree as `<final>.old` and no
    `final`: put it back (it is verified like any copy before it is served). Else drop a leftover `.old`."""
    old = final.with_name(final.name + ".old")
    if not (old.exists() or old.is_symlink()):
        return
    if final.exists() or final.is_symlink():
        _remove(old)
    else:
        old.rename(final)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    tmp.write_text(text)
    os.replace(tmp, path)


def _publish_copy(paths: FactoryPaths, entry: HfEntry, man: DataManifest) -> None:
    """The conventional manifest location, rewritten from the tree's manifest (a copy, not the authority)."""
    _write_atomic(manifest_path(paths, asset_name(entry.id)), man.model_dump_json(indent=2))


def fetch_hf_asset(
    root: Path,
    ref: str,
    *,
    offline: bool = False,
    allow_list: HfAllowList | None = None,
    client_factory: ClientFactory | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[DataManifest, str]:
    """Fetch (or verify) the entry `ref` (`hf:<id>`). Returns (manifest, "cached" | "downloaded").

    Refuses (`HfRefused`, with a `code`) an id that is not on the list, a failed gate, a gated repo; nothing
    is requested before the gates pass. `FetchCorrupt` for bytes that differ from the listed size or
    digest."""
    entry_id = parse_asset_ref(ref)
    lst = _load(root, allow_list)
    entry = lst.entry(entry_id)
    if entry is None:
        raise HfRefused("unlisted", f"{ref}: not on the Hugging Face allow-list (a person registers entries)")
    check_entry(entry, lst.allowed_licenses)
    paths = FactoryPaths(root).ensure()
    final = asset_dir(paths, entry.id)
    _clean_stale_staging(paths.raw)
    _recover_old(final)
    cached = verify_local(paths, entry)
    if cached is not None:
        _publish_copy(paths, entry, cached)
        return cached, "cached"
    if offline:
        raise HfRefused("offline", f"{ref}: no verified local copy and offline mode is on")

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise FetchStopped(f"{ref}: the fetch was stopped before it was published")

    staging = paths.raw / f"{_STAGING_PREFIX}{entry.id}-{os.getpid()}"
    _remove(staging)
    make_client = _anonymous(client_factory)
    hosts: list[str] = []
    try:
        for f in entry.files:
            url = resolve_url(entry.kind, entry.repo, entry.commit, f.name)
            try:
                info = download(
                    url,
                    staging / f.name,
                    allowed=HF_DOWNLOAD_HOSTS,
                    max_bytes=f.size,
                    expected_sha256=f.sha256,
                    client_factory=make_client,
                )
            except FetchUnavailable as exc:
                status = re.match(r"HTTP (401|403)\b", str(exc))
                if status is not None:
                    # not "gated": the entry is not marked gated, and a file host (a CDN) refuses for its
                    # own reasons (an expired signed link, its rules); only the hub's metadata says gated
                    raise HfRefused(
                        "host_refused",
                        f"{ref}: a host refused an anonymous request (HTTP {status.group(1)}); "
                        "the entry is not marked gated, so this is the host's decision",
                    ) from exc
                raise
            except httpx.InvalidURL as exc:
                raise HfRefused("usage", f"{ref}: a request URL is invalid") from exc
            if info["bytes"] != f.size:
                raise FetchCorrupt(f"{f.name}: {info['bytes']} bytes, the entry lists {f.size}")
            hosts.extend(urlsplit(u).hostname or "" for u in [*info["hops"], info["final_url"]])
            check_content(entry.kind, f.name, staging / f.name)
            check_stop()
        retrieved = datetime.now(UTC)
        prov = _provenance(entry, retrieved, [h for h in hosts if h])
        man = _manifest_of(entry, retrieved, prov["source_url"])
        (staging / PROVENANCE_FILE).write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
        (staging / MANIFEST_FILE).write_text(man.model_dump_json(indent=2))
        check_stop()
        # the tree, its provenance and its manifest become visible in one rename. If that fails, the
        # previous copy is put back (a crash in between is repaired by `_recover_old` on the next fetch)
        old = final.with_name(final.name + ".old")
        _remove(old)
        moved = False
        try:
            if final.exists() or final.is_symlink():
                final.rename(old)
                moved = True
            staging.rename(final)
        except OSError as exc:
            if moved and not (final.exists() or final.is_symlink()):
                old.rename(final)
            raise FetchUnavailable(f"{ref}: the tree could not be published ({type(exc).__name__})") from exc
        _remove(old)
    finally:
        _remove(staging)
    _publish_copy(paths, entry, man)
    return man, "downloaded"


# ---- inspect -----


def _read_json(client: httpx.Client, url: str) -> dict[str, Any]:
    with client.stream("GET", url, headers={"Accept": "application/json"}) as resp:
        if resp.status_code in (401, 403):
            raise HfRefused(
                "host_refused",
                f"the hub refused an anonymous request (HTTP {resp.status_code}); it may be gated or private",
            )
        if resp.status_code == 404:
            raise HfRefused("not_found", "no such repo or commit on the hub")
        if resp.status_code != 200:
            raise FetchUnavailable(f"HTTP {resp.status_code} for the metadata request")
        body = bytearray()
        for chunk in resp.iter_bytes(1 << 16):
            body.extend(chunk)
            if len(body) > MAX_METADATA_BYTES:
                raise HfRefused("metadata", "the metadata answer is too large")
    try:
        doc = json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise HfRefused("metadata", "the metadata answer is not JSON") from exc
    if not isinstance(doc, dict):
        raise HfRefused("metadata", "the metadata answer is not an object")
    return doc


def _license_of(doc: dict[str, Any]) -> str:
    card = doc.get("cardData")
    candidate: Any = card.get("license") if isinstance(card, dict) else None
    if candidate is None:
        for tag in doc.get("tags") or ():
            if isinstance(tag, str) and tag.startswith("license:"):
                candidate = tag.removeprefix("license:")
                break
    if isinstance(candidate, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+\-]{0,63}", candidate):
        return candidate
    return "unknown"


def inspect_repo(
    repo: str,
    revision: str,
    *,
    kind: str = "dataset",
    allowed_licenses: tuple[str, ...] = (),
    client_factory: ClientFactory | None = None,
) -> dict[str, Any]:
    """A registration proposal for `repo` at the commit `revision`, from metadata only (one anonymous GET).

    `revision` must be a full commit SHA (a branch or a tag is refused: it moves). The answer's own `sha`
    must equal it. The proposal carries names, sizes, hashes, the license and verdicts; never a row or the
    card text. Fields a person must supply (purpose, personal_data, approver, date, and a sha256 the hub
    does not give) are left empty or null, so the proposal is not a valid entry until a person fills it."""
    if kind not in ("dataset", "model"):
        raise HfRefused("usage", "kind is dataset or model")
    if not COMMIT_HEX.fullmatch(revision):
        raise HfRefused(
            "revision", "the revision must be a full 40-hex commit SHA; a branch or a tag is refused"
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}", repo):
        raise HfRefused("usage", "the repo is owner/name")
    api = "datasets" if kind == "dataset" else "models"
    client = _anonymous(client_factory)()
    try:
        try:
            doc = _read_json(client, f"{HF_ENDPOINT}/api/{api}/{repo}/revision/{revision}?blobs=true")
        except httpx.HTTPError as exc:
            raise FetchUnavailable(f"{type(exc).__name__}") from exc
        except httpx.InvalidURL as exc:
            raise HfRefused("usage", "the metadata URL is invalid") from exc
    finally:
        client.close()
    if doc.get("sha") != revision:
        raise HfRefused("revision", "the hub resolved a different commit than the one asked for")
    gated = doc.get("gated") not in (None, False) or doc.get("private") is True
    license_id = _license_of(doc)
    files: list[dict[str, Any]] = []
    refused = 0
    refused_named: list[dict[str, str]] = []
    siblings = doc.get("siblings")
    for sib in (siblings if isinstance(siblings, list) else [])[:MAX_PROPOSED_FILES]:
        name = sib.get("rfilename") if isinstance(sib, dict) else None
        if not isinstance(name, str):
            refused += 1
            continue
        why = check_file_name(kind, name)
        if why is not None:
            refused += 1
            if _SAFE_NAME.fullmatch(name):
                refused_named.append({"name": name, "reason": why})
            continue
        size = sib.get("size")
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        sha = lfs.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            size = None
        digest = f"sha256:{sha}" if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) else None
        files.append({"name": name, "size": size, "sha256": digest})
    reason = license_verdict(license_id, allowed_licenses)
    return {
        "note": (
            "a proposal from metadata only; nothing is registered. A person fills the empty fields, checks "
            "the license and the rights to the data, and adds the entry to contracts/hf/allow-list.yaml. A "
            "null sha256 is a file the hub gives no SHA-256 for: the person pins it after reading the file."
        ),
        "entry": {
            "id": "",
            "kind": kind,
            "repo": repo,
            "commit": revision,
            "files": files,
            "license": license_id,
            "purpose": "",
            "personal_data": "unknown",
            "personal_data_accepted_by": None,
            "gated": gated,
            "approver": "",
            "date": "",
        },
        "verdicts": {
            "license": "passes the allowed licenses" if reason is None else reason,
            "gated": "gated or private: refused (no token is sent)" if gated else "open",
            "files_refused_by_kind": refused,
        },
        "refused_files": refused_named,
    }
