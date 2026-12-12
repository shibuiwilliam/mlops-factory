"""D01: guarded downloads and extraction against a local HTTP server (no internet)."""

from __future__ import annotations

import http.server
import io
import json
import stat
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from mlops_factory.data.fetch import (
    AssetSpec,
    FetchCorrupt,
    FetchError,
    FetchNotFound,
    FetchRefused,
    FetchStopped,
    FetchUnavailable,
    FileSpec,
    fetch_asset,
    load_lock,
    save_lock,
)
from mlops_factory.paths import FactoryPaths

MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'


def _zip(members: dict[str, bytes], *, symlink: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
    return buf.getvalue()


ROUTES: dict[str, bytes] = {
    "/good.zip": _zip({"data.csv": b"a,b\n1,2\n"}),
    "/traversal.zip": _zip({"../evil.txt": b"x", "data.csv": b"a\n"}),
    "/absolute.zip": _zip({"/tmp/evil.txt": b"x", "data.csv": b"a\n"}),
    "/symlink.zip": _zip({"data.csv": b"a\n"}, symlink="link"),
    "/bomb.zip": _zip({"data.csv": b"\0" * 5_000_000}),
}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # quiet
        pass

    def do_GET(self) -> None:
        if self.path == "/redirect-ok":
            self.send_response(302)
            self.send_header("Location", "/good.zip")
            self.end_headers()
        elif self.path == "/redirect-bad":
            self.send_response(302)
            self.send_header("Location", "https://evil.example/x.zip")
            self.end_headers()
        elif self.path == "/error":
            self.send_response(500)
            self.end_headers()
        elif self.path == "/truncated":
            self.send_response(200)
            self.send_header("Content-Length", "100000")
            self.end_headers()
            self.wfile.write(b"PK\x03\x04 only a little")
        elif self.path in ROUTES:
            body = ROUTES[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "pyproject.toml").write_text(MARKER)
    return tmp_path


def _spec(
    url: str,
    *,
    extract: tuple[str, ...] = ("data.csv",),
    max_bytes: int = 10_000_000,
    allowed: list[str] | None = None,
) -> tuple[list[str], dict[str, AssetSpec]]:
    spec = AssetSpec(
        "toy", "anomaly_demo", "test", "CC0", "http://test", (FileSpec(url, "toy.zip", max_bytes, extract),)
    )
    return (allowed if allowed is not None else ["127.0.0.1"]), {"toy": spec}


def _fetch(root: Path, url: str, **kw: object) -> tuple[object, str]:
    offline = bool(kw.pop("offline", False))
    return fetch_asset(root, "toy", offline=offline, allow_loopback=True, spec_override=_spec(url, **kw))  # type: ignore[arg-type]


def _raw_files(root: Path) -> list[str]:
    base = FactoryPaths(root).raw / "toy"
    return sorted(p.name for p in base.rglob("*") if p.is_file()) if base.exists() else []


def test_download_extract_manifest_and_cache(root: Path, server: str) -> None:
    _man, how = _fetch(root, f"{server}/good.zip")
    assert how == "downloaded"
    assert (FactoryPaths(root).raw / "toy/extracted/data.csv").read_bytes() == b"a,b\n1,2\n"
    lock = load_lock(root)["files"]
    assert set(lock) == {"toy/toy.zip", "toy/extracted/data.csv"}
    assert _fetch(root, f"{server}/good.zip")[1] == "cached"
    assert _fetch(root, f"{server}/good.zip", offline=True)[1] == "cached"


def test_allowed_redirect_is_followed(root: Path, server: str) -> None:
    assert _fetch(root, f"{server}/redirect-ok")[1] == "downloaded"


def test_offline_without_cache_fails(root: Path, server: str) -> None:
    with pytest.raises(FetchError, match="offline"):
        _fetch(root, f"{server}/good.zip", offline=True)


def test_checksum_mismatch_is_refused_and_leaves_nothing(root: Path, server: str) -> None:
    save_lock(
        root, {"schema_version": "factory.assets-lock/v1", "files": {"toy/toy.zip": "sha256:" + "0" * 64}}
    )
    with pytest.raises(FetchError, match="checksum mismatch"):
        _fetch(root, f"{server}/good.zip")
    assert _raw_files(root) == []


def test_tampered_local_copy_is_not_trusted(root: Path, server: str) -> None:
    _fetch(root, f"{server}/good.zip")
    (FactoryPaths(root).raw / "toy/extracted/data.csv").write_bytes(b"tampered")
    with pytest.raises(FetchError, match="offline"):
        _fetch(root, f"{server}/good.zip", offline=True)
    assert _fetch(root, f"{server}/good.zip")[1] == "downloaded"  # restored from the pinned source


@pytest.mark.parametrize(
    ("path", "fragment"),
    [
        ("/redirect-bad", "allowlist"),
        ("/error", "HTTP 500"),
        ("/missing", "HTTP 404"),
        ("/truncated", "truncated|peer closed"),
    ],
)
def test_network_failures(root: Path, server: str, path: str, fragment: str) -> None:
    with pytest.raises(FetchError, match=fragment):
        _fetch(root, f"{server}{path}")
    assert _raw_files(root) == []
    assert "toy/toy.zip" not in load_lock(root)["files"]


@pytest.mark.parametrize(
    ("path", "fragment"),
    [
        ("/traversal.zip", "unsafe path"),
        ("/absolute.zip", "unsafe path"),
        ("/symlink.zip", "symlink"),
        ("/bomb.zip", "ratio"),
    ],
)
def test_hostile_archives(root: Path, server: str, path: str, fragment: str) -> None:
    with pytest.raises(FetchError, match=fragment):
        _fetch(root, f"{server}{path}")
    assert not (root.parent / "evil.txt").exists()
    assert not (FactoryPaths(root).raw / "toy/extracted/data.csv").exists() or path == "/bomb.zip"


def test_size_cap(root: Path, server: str) -> None:
    with pytest.raises(FetchError, match="exceeds cap"):
        _fetch(root, f"{server}/good.zip", max_bytes=10)


def test_host_and_scheme_rules(root: Path) -> None:
    with pytest.raises(FetchError, match="allowlist"):
        fetch_asset(
            root, "toy", spec_override=_spec("https://evil.example/a.zip", allowed=["archive.ics.uci.edu"])
        )
    with pytest.raises(FetchError, match="HTTPS required"):
        fetch_asset(
            root,
            "toy",
            spec_override=_spec("http://archive.ics.uci.edu/a.zip", allowed=["archive.ics.uci.edu"]),
        )
    with pytest.raises(FetchError, match="loopback"):
        fetch_asset(root, "toy", allow_loopback=False, spec_override=_spec("http://127.0.0.1:9/a.zip"))


def test_manifest_records_source_license_and_digests(root: Path, server: str) -> None:
    _fetch(root, f"{server}/good.zip")
    m = json.loads((FactoryPaths(root).data / "manifests/toy.manifest.json").read_text())
    assert m["source"]["license"] == "CC0" and m["kind"] == "raw"
    assert {f["path"] for f in m["files"]} == {"toy.zip", "extracted/data.csv"}
    assert any("pending" in n for n in m["notes"])


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/redirect-bad", FetchRefused),
        ("/error", FetchUnavailable),
        # httpx sees the short body first (RemoteProtocolError): a broken transfer, not corrupt bytes
        ("/truncated", FetchUnavailable),
        ("/traversal.zip", FetchRefused),
        ("/symlink.zip", FetchRefused),
        ("/bomb.zip", FetchRefused),
    ],
)
def test_failure_kinds_are_fetch_errors(root: Path, server: str, path: str, kind: type[FetchError]) -> None:
    """P04: each failure has a kind (a FetchError subclass) the local DataSource adapter maps to a port error;
    `except FetchError` keeps catching all of them."""
    with pytest.raises(kind):
        _fetch(root, f"{server}{path}")


def test_failure_kinds_of_lock_offline_cap_and_registry(root: Path, server: str) -> None:
    with pytest.raises(FetchRefused, match="offline"):
        _fetch(root, f"{server}/good.zip", offline=True)
    with pytest.raises(FetchRefused, match="exceeds cap"):
        _fetch(root, f"{server}/good.zip", max_bytes=10)
    with pytest.raises(FetchNotFound, match="unknown asset"):
        fetch_asset(root, "nope", spec_override=_spec(f"{server}/good.zip"))
    save_lock(
        root, {"schema_version": "factory.assets-lock/v1", "files": {"toy/toy.zip": "sha256:" + "0" * 64}}
    )
    with pytest.raises(FetchCorrupt, match="checksum mismatch"):
        _fetch(root, f"{server}/good.zip")
    assert all(
        issubclass(k, FetchError) for k in (FetchNotFound, FetchRefused, FetchCorrupt, FetchUnavailable)
    )


def test_should_stop_after_the_download_publishes_no_manifest_and_no_lock(root: Path, server: str) -> None:
    """P04: `should_stop` is asked after each download, after each extraction and before the manifest and the
    lock are written. Saying stop once the archive is in place leaves it (verified) and writes neither."""
    archive = FactoryPaths(root).raw / "toy" / "toy.zip"
    with pytest.raises(FetchStopped):
        fetch_asset(
            root,
            "toy",
            allow_loopback=True,
            spec_override=_spec(f"{server}/good.zip"),
            should_stop=archive.is_file,
        )
    assert _raw_files(root) == ["toy.zip"]
    assert not (FactoryPaths(root).data / "manifests/toy.manifest.json").exists()
    assert not (root / "assets/assets.lock.json").exists()
    # never saying stop is the call without `should_stop`
    man, how = fetch_asset(
        root, "toy", allow_loopback=True, spec_override=_spec(f"{server}/good.zip"), should_stop=lambda: False
    )
    assert how == "downloaded" and {f.path for f in man.files} == {"toy.zip", "extracted/data.csv"}
    assert issubclass(FetchStopped, FetchUnavailable)
