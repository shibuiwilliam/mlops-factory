"""P04-S2: the paths through the local adapters write what today's code writes.

- DataSource: a fetch through `LocalDataSource` and a direct `fetch_asset` against the same local HTTP source
  (a loopback server, no internet) leave byte-identical asset files and lock, and manifests that differ only
  in their timestamps; failures raise the mapped port error with today's message and leave the same state.
  A fetch whose time limit passes stops and publishes nothing.
- ObjectStore: put / verify / materialize through the composition root's store equal `objects.put` /
  `objects.verify` / a copy from `objects.object_dir`, down to the bytes and modes on disk; the evaluator
  bundle stored through the port is the bundle `evaluation.bundle` exports and verifies.
"""

from __future__ import annotations

import http.server
import io
import json
import shutil
import stat
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from pydantic import JsonValue

from mlops_factory import composition, objects
from mlops_factory.adapters.local import LocalDataSource
from mlops_factory.data.fetch import (
    FetchCorrupt,
    FetchError,
    FetchNotFound,
    FetchRefused,
    FetchUnavailable,
    fetch_asset,
    load_lock,
    manifest_path,
    save_lock,
)
from mlops_factory.evaluation.bundle import (
    BUNDLE_META,
    evaluator_digest,
    evaluator_files,
    export_bundle,
    member_digests,
    verify_bundle,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.data_source import DataSource
from mlops_factory.ports.errors import (
    CorruptData,
    NotFound,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
)

CSV = b"a,b\n1,2\n3,4\n"
README = b"toy asset for P04\n"
SLOW_CHUNKS, SLOW_CHUNK, SLOW_PAUSE_S = 40, 4096, 0.05  # a transfer of at least 2 s
LATE_EOF_S = 1.0


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


ROUTES: dict[str, bytes] = {
    "/toy/data.zip": _zip({"data.csv": CSV}),
    "/toy/readme.txt": README,
    "/bad/traversal.zip": _zip({"../evil.txt": b"x", "data.csv": CSV}),
}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # quiet
        pass

    def do_GET(self) -> None:
        try:
            if self.path == "/error":
                self.send_response(500)
                self.end_headers()
            elif self.path == "/eof/late.zip":  # the whole body, then the end of it only after a pause
                self.send_response(200)
                self.end_headers()  # no Content-Length: the body ends when the connection closes
                self.wfile.write(ROUTES["/toy/data.zip"])
                self.wfile.flush()
                time.sleep(LATE_EOF_S)
            elif self.path == "/slow/big.bin":
                self.send_response(200)
                self.send_header("Content-Length", str(SLOW_CHUNKS * SLOW_CHUNK))
                self.end_headers()
                for _ in range(SLOW_CHUNKS):
                    self.wfile.write(b"\x01" * SLOW_CHUNK)
                    self.wfile.flush()
                    time.sleep(SLOW_PAUSE_S)
            elif self.path in ROUTES:
                body = ROUTES[self.path]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()
        except (BrokenPipeError, ConnectionResetError):  # the client gave up (the stopped fetch)
            pass


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _project(root: Path, server: str, files: dict[str, list[dict[str, Any]]]) -> Path:
    """A project root whose `assets/assets.yaml` registers `files` per asset, served by `server`."""
    (root / "assets").mkdir(parents=True)
    datasets = {
        asset: {
            "case": "anomaly_demo",
            "publisher": "test",
            "license": "CC0-1.0",
            "page": "http://test",
            "files": [{**f, "url": server + f["url"]} for f in entries],
        }
        for asset, entries in files.items()
    }
    doc = {"allowed_hosts": ["127.0.0.1"], "datasets": datasets}
    (root / "assets" / "assets.yaml").write_text(yaml.safe_dump(doc, sort_keys=True))
    return root


TOY = {
    "toy": [
        {"url": "/toy/data.zip", "name": "data.zip", "max_bytes": 1_000_000, "extract": ["data.csv"]},
        {"url": "/toy/readme.txt", "name": "readme.txt", "max_bytes": 1000},
    ]
}


def _tree(base: Path) -> dict[str, tuple[bytes, int]]:
    if not base.exists():
        return {}
    return {
        p.relative_to(base).as_posix(): (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def _evidence(root: Path, asset: str) -> dict[str, Any]:
    """What a fetch leaves: the asset files, the lock bytes, the manifest without its two timestamps."""
    paths = FactoryPaths(root)
    mp = manifest_path(paths, asset)
    manifest = json.loads(mp.read_text()) if mp.is_file() else None
    if manifest is not None:
        assert manifest.pop("created_at") and manifest["source"].pop("retrieved_at")
    lock = root / "assets" / "assets.lock.json"
    return {
        "files": _tree(paths.raw / asset),
        "lock": lock.read_bytes() if lock.is_file() else None,
        "manifest": manifest,
    }


def _pair(tmp_path: Path, server: str, files: dict[str, list[dict[str, Any]]]) -> tuple[Path, Path]:
    return _project(tmp_path / "direct", server, files), _project(tmp_path / "adapter", server, files)


# ============================================================================== DataSource


def test_p04_s2_fetch_through_the_adapter_writes_what_fetch_asset_writes(tmp_path: Path, server: str) -> None:
    direct, through = _pair(tmp_path, server, TOY)
    port = LocalDataSource(through, allow_loopback=True)
    man, how = fetch_asset(direct, "toy", allow_loopback=True)
    got = port.fetch("toy", timeout_s=30)
    assert (got.fetched, how) == ("downloaded", "downloaded")
    assert got.files == {e.path: e.digest for e in man.files}
    assert set(got.files) == {"data.zip", "extracted/data.csv", "readme.txt"}
    assert (
        got.location
        == ".factory/data/raw/toy"
        == FactoryPaths(direct).raw.joinpath("toy").relative_to(direct).as_posix()
    )
    first = _evidence(direct, "toy")
    assert first["files"]["extracted/data.csv"][0] == CSV
    assert _evidence(through, "toy") == first
    # the lock the first fetch pinned is what resolve reports
    pins = load_lock(through)["files"]
    descriptor = port.resolve("toy", timeout_s=5)
    assert [(f.name, f.max_bytes, f.digest) for f in descriptor.files] == [
        ("data.zip", 1_000_000, pins["toy/data.zip"]),
        ("readme.txt", 1000, pins["toy/readme.txt"]),
    ]
    # a held copy: both answer cached (online and offline) and rewrite nothing
    manifests = {r: manifest_path(FactoryPaths(r), "toy").read_bytes() for r in (direct, through)}
    for offline in (False, True):
        again, how = fetch_asset(direct, "toy", offline=offline, allow_loopback=True)
        cached = port.fetch("toy", offline=offline, timeout_s=30)
        assert (cached.fetched, how) == ("cached", "cached")
        assert cached.files == {e.path: e.digest for e in again.files} == got.files
    assert {r: manifest_path(FactoryPaths(r), "toy").read_bytes() for r in (direct, through)} == manifests
    # the composition root builds this adapter over the project root
    assert isinstance(composition.data_source(FactoryPaths(through)), LocalDataSource)


TRAVERSAL = {
    "toy": [{"url": "/bad/traversal.zip", "name": "t.zip", "max_bytes": 10**6, "extract": ["data.csv"]}]
}


def _wrong_pin(root: Path) -> None:
    save_lock(
        root, {"schema_version": "factory.assets-lock/v1", "files": {"toy/data.zip": "sha256:" + "0" * 64}}
    )


FAILURES: list[tuple[str, dict[str, list[dict[str, Any]]], Callable[[Path], None] | None, bool, str]] = [
    # (name, registry, setup of the root, offline, asset)
    ("checksum", TOY, _wrong_pin, False, "toy"),
    ("traversal", TRAVERSAL, None, False, "toy"),
    ("http-500", {"toy": [{"url": "/error", "name": "e.bin", "max_bytes": 1000}]}, None, False, "toy"),
    ("cap", {"toy": [{"url": "/toy/readme.txt", "name": "readme.txt", "max_bytes": 4}]}, None, False, "toy"),
    ("offline", TOY, None, True, "toy"),
    ("unknown", TOY, None, False, "nope"),
]  # fmt: skip
EXPECTED: dict[str, tuple[type[FetchError], type[PortError], str]] = {
    "checksum": (FetchCorrupt, CorruptData, "checksum mismatch"),
    "traversal": (FetchRefused, Refused, "unsafe path"),
    "http-500": (FetchUnavailable, PortUnavailable, "HTTP 500"),
    "cap": (FetchRefused, Refused, "exceeds cap"),
    "offline": (FetchRefused, Refused, "offline"),
    "unknown": (FetchNotFound, NotFound, "unknown asset"),
}


@pytest.mark.parametrize(
    ("name", "registry", "setup", "offline", "asset"), FAILURES, ids=[f[0] for f in FAILURES]
)
def test_p04_s2_a_failure_raises_the_mapped_port_error_and_leaves_the_same_state(
    tmp_path: Path,
    server: str,
    name: str,
    registry: dict[str, list[dict[str, Any]]],
    setup: Callable[[Path], None] | None,
    offline: bool,
    asset: str,
) -> None:
    direct, through = _pair(tmp_path, server, registry)
    for root in (direct, through):
        if setup is not None:
            setup(root)
    kind, port_error, fragment = EXPECTED[name]
    with pytest.raises(FetchError) as today:
        fetch_asset(direct, asset, offline=offline, allow_loopback=True)
    with pytest.raises(PortError) as via_port:
        LocalDataSource(through, allow_loopback=True).fetch(asset, offline=offline, timeout_s=30)
    assert type(today.value) is kind and fragment in str(today.value)
    assert type(via_port.value) is port_error
    assert str(via_port.value) == str(today.value)  # today's message, unchanged
    assert _evidence(through, "toy") == _evidence(direct, "toy")
    assert _evidence(through, "toy")["manifest"] is None


def _fetch_workers() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "local-adapter-fetch"}


def test_p04_s2_a_fetch_that_runs_out_of_time_stops_and_publishes_nothing(
    tmp_path: Path, server: str
) -> None:
    slow = {"slow": [{"url": "/slow/big.bin", "name": "big.bin", "max_bytes": 10**6}]}
    root = _project(tmp_path / "p", server, slow)
    port = LocalDataSource(root, allow_loopback=True)
    before = _fetch_workers()
    t0 = time.monotonic()
    with pytest.raises(PortTimeout):
        port.fetch("slow", timeout_s=0.3)
    assert time.monotonic() - t0 < 1.5  # the caller is answered at its limit, not after the transfer
    for worker in _fetch_workers() - before:
        worker.join(10)  # the abandoned transfer gives up at its next chunk
        assert not worker.is_alive()
    assert _evidence(root, "slow") == {"files": {}, "lock": None, "manifest": None}
    assert not list((FactoryPaths(root).raw / "slow").glob("*.partial"))
    # nothing poisoned: with enough time the same fetch completes
    done = port.fetch("slow", timeout_s=30)
    assert done.fetched == "downloaded" and set(done.files) == {"big.bin"}


# ============================================================================== ObjectStore


def _sources(base: Path) -> dict[str, Path]:
    files = {"model/weights.bin": b"\x00\x01\x02weights", "card.json": b'{"x": 1}', "a/b/c.txt": b"c"}
    out = {}
    for rel, data in files.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out[rel] = p
    return out


def test_p04_s2_object_put_verify_materialize_equal_todays_store(tmp_path: Path) -> None:
    files = _sources(tmp_path / "src")
    meta: dict[str, JsonValue] = {"kind": "candidate", "case": "fraud_demo", "n": 3}
    today, through = FactoryPaths(tmp_path / "today"), FactoryPaths(tmp_path / "through")
    port = composition.object_store(through)
    want = objects.put(today.objects, files, meta=meta)
    got = port.put(files, meta=meta, timeout_s=30)
    assert got == want
    assert _tree(through.objects) == _tree(today.objects)
    assert port.exists(got, timeout_s=5) and objects.object_dir(through.objects, got).is_dir()
    manifest = port.verify(got, timeout_s=30)
    assert manifest.files == objects.verify(today.objects, want)
    assert manifest.meta == objects.read_meta(today.objects, want)
    # today's readers read what the port wrote
    assert objects.verify(through.objects, got) == manifest.files
    # materialize equals a copy of today's object directory (members only)
    out = tmp_path / "out"
    port.materialize(got, out, timeout_s=30)
    expected = tmp_path / "expected"
    shutil.copytree(objects.object_dir(today.objects, want), expected)
    (expected / objects.MANIFEST).unlink()
    assert {k: v[0] for k, v in _tree(out).items()} == {k: v[0] for k, v in _tree(expected).items()}
    assert {k: v[0] for k, v in _tree(out).items()} == {k: p.read_bytes() for k, p in files.items()}
    # putting again is a no-op on both
    assert port.put(files, meta=meta, timeout_s=30) == objects.put(today.objects, files, meta=meta) == want
    assert _tree(through.objects) == _tree(today.objects)


def test_p04_s2_the_evaluator_bundle_through_the_port_is_todays_bundle(tmp_path: Path) -> None:
    today, through = FactoryPaths(tmp_path / "today"), FactoryPaths(tmp_path / "through")
    exported = export_bundle(today)
    stored = composition.object_store(through).put(
        evaluator_files(), meta=cast(dict[str, JsonValue], BUNDLE_META), timeout_s=60
    )
    assert stored == exported == evaluator_digest()
    assert _tree(through.objects) == _tree(today.objects)
    assert verify_bundle(through, stored) == member_digests()
    # and export_bundle accepts the object the port stored (it verifies instead of copying again)
    assert export_bundle(through) == stored


# ============================================================================== review fixes (slow calls)


def test_p04_s2_a_fetch_re_sent_after_a_timeout_is_not_broken_by_the_stale_call(
    tmp_path: Path, server: str
) -> None:
    """The first call times out while its transfer runs; the re-send the port asks for starts at once. The
    stale call must not remove the re-send's partial file (both would use `big.bin.partial`): the re-send
    waits for the asset's fetch lock and completes."""
    slow = {"slow": [{"url": "/slow/big.bin", "name": "big.bin", "max_bytes": 10**6}]}
    root = _project(tmp_path / "p", server, slow)
    port = LocalDataSource(root, allow_loopback=True)
    with pytest.raises(PortTimeout):
        port.fetch("slow", timeout_s=0.3)
    again = port.fetch("slow", timeout_s=30)
    assert again.fetched == "downloaded"
    assert (FactoryPaths(root).raw / "slow" / "big.bin").read_bytes() == b"\x01" * (SLOW_CHUNKS * SLOW_CHUNK)
    assert port.fetch("slow", offline=True, timeout_s=5).fetched == "cached"


def test_p04_s2_a_fetch_whose_time_ran_out_after_its_last_byte_writes_no_manifest_and_no_lock(
    tmp_path: Path, server: str
) -> None:
    """The body has fully arrived but its end comes late (no Content-Length, the server closes after a pause):
    no chunk is left to notice the stop. The fetch must still not extract-and-publish after PortTimeout:
    no manifest, and the tracked lock file `assets/assets.lock.json` is not written."""
    late = {
        "late": [{"url": "/eof/late.zip", "name": "late.zip", "max_bytes": 10**6, "extract": ["data.csv"]}]
    }
    root = _project(tmp_path / "p", server, late)
    port = LocalDataSource(root, allow_loopback=True)
    before = _fetch_workers()
    with pytest.raises(PortTimeout):
        port.fetch("late", timeout_s=0.3)
    for worker in _fetch_workers() - before:
        worker.join(10)
        assert not worker.is_alive()
    evidence = _evidence(root, "late")
    assert evidence["manifest"] is None and evidence["lock"] is None
    assert "extracted/data.csv" not in evidence["files"]
    assert set(evidence["files"]) <= {"late.zip"}  # a file already published stays, verified
    done = port.fetch("late", timeout_s=30)
    assert done.fetched == "downloaded" and "extracted/data.csv" in done.files


# ============================================================================== `factory fetch` (CLI)

CLI_ASSET = {"ai4i2020": [{"url": "/toy/readme.txt", "name": "readme.txt", "max_bytes": 1000}]}
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'


@pytest.fixture
def cli_project(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _project(tmp_path / "proj", server, CLI_ASSET)
    (root / "pyproject.toml").write_text(MARKER)
    monkeypatch.chdir(tmp_path)  # `factory` changes into the project root; monkeypatch changes back
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    return root


def _factory_fetch(*args: str) -> tuple[int, str, str]:
    from typer.testing import CliRunner

    from mlops_factory.cli.main import app

    result = CliRunner().invoke(app, ["fetch", "--case", "anomaly_demo", *args])
    return result.exit_code, result.stdout, result.stderr


def test_p04_s2_factory_fetch_prints_and_exits_as_before(cli_project: Path) -> None:
    """The lines and exit codes of `factory fetch --case anomaly_demo` (cli/main.py's `fetch`): written out
    here, so the same test holds before and after the command goes through the DataSource port."""
    assert _factory_fetch("--offline") == (
        1,
        "",
        "anomaly_demo    FAILED: ai4i2020: no verified local copy and offline mode is on\n",
    )
    fetch_asset(cli_project, "ai4i2020", allow_loopback=True)  # a verified local copy
    held = "anomaly_demo    ai4i2020                         cached\n"
    assert _factory_fetch("--offline") == (0, held, "")
    assert _factory_fetch() == (0, held, "")
    # a registered URL outside the allow-list is refused before any connection
    (cli_project / "assets" / "assets.yaml").write_text(
        (cli_project / "assets" / "assets.yaml")
        .read_text()
        .replace("http://127.0.0.1", "https://elsewhere.test")
    )
    manifest_path(FactoryPaths(cli_project), "ai4i2020").unlink()
    assert _factory_fetch() == (1, "", "anomaly_demo    FAILED: host not in allowlist: elsewhere.test\n")


def test_p04_s2_factory_fetch_goes_through_the_composition_roots_data_source(
    cli_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the migration (the cli/main.py and data/materialize.py patches of the P04 report), registered
    assets are fetched through `composition.data_source`: every fetch is seen by the port."""
    seen: list[tuple[str, bool]] = []
    build = composition.data_source

    class Recording:
        def __init__(self, inner: DataSource) -> None:
            self._inner = inner

        def resolve(self, asset_id: str, *, timeout_s: float) -> Any:
            return self._inner.resolve(asset_id, timeout_s=timeout_s)

        def fetch(self, asset_id: str, *, offline: bool = False, timeout_s: float) -> Any:
            seen.append((asset_id, offline))
            return self._inner.fetch(asset_id, offline=offline, timeout_s=timeout_s)

    monkeypatch.setattr(composition, "data_source", lambda paths: Recording(build(paths)))
    fetch_asset(cli_project, "ai4i2020", allow_loopback=True)
    assert _factory_fetch("--offline") == (0, "anomaly_demo    ai4i2020                         cached\n", "")
    assert seen == [("ai4i2020", True)]
