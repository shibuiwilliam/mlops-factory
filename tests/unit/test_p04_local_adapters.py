"""P04-S1: the local adapters pass their ports' conformance suites, and object digests are today's.

The harnesses below drive the real local adapters (`adapters.local`) over real files: faults are injected
into the adapter's call seam (`BoundedCalls`, the transport of a local adapter), side effects are counted
from the durable state (published objects in the store directory; rewrites of an asset manifest), and a
DataSource's source is an in-memory HTTP transport (`httpx.MockTransport`, no socket). Each check of
`testing.kits.ports.conformance` gets a fresh harness. Mutated adapters show that the checks reach the real
adapter (a check that passes on a broken adapter would prove nothing).
"""

from __future__ import annotations

import ast
import json
import os
import pickle
import stat
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, NoReturn, cast

import httpx
import pytest
import yaml
from pydantic import JsonValue, SecretStr

from mlops_factory import composition, objects
from mlops_factory.adapters.local import (
    BoundedCalls,
    LocalDataSource,
    LocalObjectStore,
    LocalSecretProvider,
)
from mlops_factory.adapters.local.secrets import SCHEMA_VERSION, _read_document
from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.data.fetch import load_lock, manifest_path, save_lock
from mlops_factory.evaluation.bundle import BUNDLE_META, evaluator_digest, evaluator_files
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import DataSource, ObjectStore, SecretProvider
from mlops_factory.ports.common import Promise
from mlops_factory.ports.errors import CorruptData, NotFound, PortTimeout, PortUnavailable, Refused
from mlops_factory.ports.object_store import ObjectManifest
from mlops_factory.ports.secrets import Secret
from mlops_factory.testing.kits.ports.conformance import (
    OBJECT,
    OBJECT_META,
    SUITES,
    TIMEOUT_BOUND_S,
    DataSourceHarness,
    NotApplicable,
    ObjectStoreHarness,
    SecretProviderHarness,
    fixture_work,
    object_digest,
    run_check,
    run_suite,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "mlops_factory"
HOLD_S = 1.5  # how long a held call waits when nobody stops it: longer than the kit's TIMEOUT_BOUND_S
SOURCE_HOST = "source.test"
LOCAL_PORTS = ("ObjectStore", "DataSource", "SecretProvider")


# ============================================================================== the fault seam


class _Held(Exception):
    """A held call ended without being applied (its caller should have timed out long before)."""


class FaultyCalls(BoundedCalls):
    """`BoundedCalls` with the transport faults of the conformance kit, and observed effects.

    - stall: the call is replaced by one that holds (not applied) until the adapter gives up (its stop event);
    - late: the call is applied in the caller's thread, then its answer is held past the limit;
    - lose: the call is applied, then its response is lost (`PortUnavailable`);
    `observe` (optional) snapshots durable state; a call that changes it counts one `kind` effect.
    `bounded=False` is the mutation of an adapter that ignores its limit (it waits for the call)."""

    def __init__(
        self,
        observe: Callable[[], object] | None = None,
        kind: str = "",
        *,
        bounded: bool = True,
    ) -> None:
        self._faults: dict[str, set[str]] = {"stall": set(), "late": set(), "lose": set()}
        self._observe = observe
        self._kind = kind
        self._bounded = bounded
        self.counts: Counter[str] = Counter()

    def arm(self, fault: str, op: str) -> None:
        self._faults[fault].add(op)

    def _take(self, fault: str, op: str) -> bool:
        found = op in self._faults[fault]
        self._faults[fault].discard(op)
        return found

    @staticmethod
    def _hold(stop: threading.Event) -> NoReturn:
        stop.wait(HOLD_S)
        raise _Held("held call released without being applied")

    def _observed[T](self, fn: Callable[[threading.Event], T]) -> Callable[[threading.Event], T]:
        observe = self._observe
        if observe is None:
            return fn

        def wrapped(stop: threading.Event) -> T:
            before = observe()
            try:
                return fn(stop)
            finally:
                if observe() != before:
                    self.counts[self._kind] += 1

        return wrapped

    def _bounded_run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        if self._bounded:
            return super().run(op, fn, timeout_s)
        return fn(threading.Event())  # mutation: waits for the call, however long it takes

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        fn = self._observed(fn)
        if self._take("stall", op):
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("late", op):
            t0 = time.monotonic()
            fn(threading.Event())  # the fixture's work in the caller's thread: not the adapter's time
            fixture_work(time.monotonic() - t0)
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("lose", op):
            fn(threading.Event())
            raise PortUnavailable(f"{op}: the response was lost")
        return self._bounded_run(op, fn, timeout_s)


class _Hooks:
    calls: FaultyCalls

    def stall_next(self, op: str) -> None:
        self.calls.arm("stall", op)

    def late_next(self, op: str) -> None:
        self.calls.arm("late", op)

    def lose_next(self, op: str) -> None:
        self.calls.arm("lose", op)


# ============================================================================== harnesses


def _published_objects(store: Path) -> int:
    return sum(1 for d in store.glob("??/*") if (d / objects.MANIFEST).is_file())


class ObjectStoreH(_Hooks):
    def __init__(
        self, store: Path, *, adapter: type[LocalObjectStore] = LocalObjectStore, bounded: bool = True
    ):
        self.store = store
        self._adapter = adapter
        self.calls = FaultyCalls(bounded=bounded)
        self._port = adapter(store, calls=self.calls)

    @property
    def port(self) -> ObjectStore:
        return self._port

    def restart(self) -> None:
        self._port = self._adapter(self.store, calls=self.calls)  # a new adapter over the same store

    def effects(self, kind: str) -> int:
        return _published_objects(self.store) if kind == "object" else 0

    def corrupt(self, digest: str) -> None:
        d = objects.object_dir(self.store, digest)
        first = sorted(p for p in d.rglob("*") if p.is_file() and p.name != objects.MANIFEST)[0]
        first.chmod(stat.S_IRUSR | stat.S_IWUSR)
        first.write_bytes(first.read_bytes() + b"\x00")


class DataSourceH(_Hooks):
    """A project root with its own `assets/assets.yaml` and lock, served by an in-memory HTTPS source."""

    def __init__(self, root: Path, *, adapter: type[LocalDataSource] = LocalDataSource) -> None:
        self.root = root
        (root / "assets").mkdir(parents=True, exist_ok=True)
        self.paths = FactoryPaths(root)
        self._served: dict[str, dict[str, bytes]] = {}
        self._max: dict[str, int] = {}
        self.requests = 0
        self._adapter = adapter
        self.calls = FaultyCalls(self._manifests, "download")
        self._port = self._new()

    def _new(self) -> LocalDataSource:
        return self._adapter(self.root, transport=httpx.MockTransport(self._serve), calls=self.calls)

    def _serve(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        asset, _, name = request.url.path.strip("/").partition("/")
        body = self._served.get(asset, {}).get(name)
        return httpx.Response(200, content=body) if body is not None else httpx.Response(404)

    def _manifests(self) -> dict[str, tuple[int, ...]]:
        """The identity of every asset manifest: a rewrite (a completed download) changes it."""
        base = self.paths.data / "manifests"
        out: dict[str, tuple[int, ...]] = {}
        for p in sorted(base.glob("*.manifest.json")) if base.is_dir() else []:
            st = p.stat()
            out[p.name] = (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        return out

    @property
    def port(self) -> DataSource:
        return self._port

    def restart(self) -> None:
        self._port = self._new()

    def effects(self, kind: str) -> int:
        return self.calls.counts[kind]

    def register(
        self, asset_id: str, files: Mapping[str, bytes], *, max_bytes: int = 1 << 20, pinned: bool = True
    ) -> None:
        self._served[asset_id] = dict(files)
        self._max[asset_id] = max_bytes
        datasets = {
            a: {
                "case": "anomaly_demo",
                "publisher": "conformance",
                "license": "CC0-1.0",
                "page": f"https://{SOURCE_HOST}/",
                "files": [
                    {"url": f"https://{SOURCE_HOST}/{a}/{n}", "name": n, "max_bytes": self._max[a]}
                    for n in served
                ],
            }
            for a, served in self._served.items()
        }
        doc = {"allowed_hosts": [SOURCE_HOST], "datasets": datasets}
        (self.root / "assets" / "assets.yaml").write_text(yaml.safe_dump(doc, sort_keys=True))
        lock = load_lock(self.root)
        for name, data in files.items():
            if pinned:
                lock["files"][f"{asset_id}/{name}"] = digest_bytes(data)
            else:
                lock["files"].pop(f"{asset_id}/{name}", None)
        save_lock(self.root, lock)

    def corrupt(self, asset_id: str, name: str) -> None:
        self._served[asset_id][name] += b"\x00"

    def damage_local(self, asset_id: str, name: str) -> None:
        p = self.paths.raw / asset_id / name
        p.write_bytes(p.read_bytes() + b"\x00")

    def published(self, asset_id: str) -> dict[str, bytes] | None:
        if not manifest_path(self.paths, asset_id).is_file():
            return None
        base = self.paths.raw / asset_id
        return {
            p.relative_to(base).as_posix(): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()
        }


def write_secret(directory: Path, ref: str, value: str, purposes: list[str], *, mode: int = 0o600) -> Path:
    """The operator's secret file (the format `adapters.local.secrets` documents), in a 0700 directory."""
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    path = directory / f"{ref}.json"
    body = json.dumps({"schema_version": SCHEMA_VERSION, "purposes": purposes, "value": value})
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(body)
    path.chmod(mode)
    return path


class SecretProviderH(_Hooks):
    def __init__(self, directory: Path, *, adapter: type[LocalSecretProvider] = LocalSecretProvider) -> None:
        self.directory = directory
        self._adapter = adapter
        self.calls = FaultyCalls()
        self._port = adapter(directory, calls=self.calls)

    @property
    def port(self) -> SecretProvider:
        return self._port

    def restart(self) -> None:
        self._port = self._adapter(self.directory, calls=self.calls)

    def effects(self, kind: str) -> int:
        return 0

    def put(self, ref: str, value: str, *, purposes: list[str]) -> None:
        write_secret(self.directory, ref, value, purposes)


# checked by mypy and ty: each harness is a harness of its port's suite
_TYPED: tuple[type[ObjectStoreHarness], type[DataSourceHarness], type[SecretProviderHarness]] = (
    ObjectStoreH,
    DataSourceH,
    SecretProviderH,
)


def _maker(port: str, base: Path, **kw: Any) -> Callable[[], Any]:
    counter = iter(range(1_000_000))

    def make() -> Any:
        state = base / f"{port}-{next(counter)}"
        state.mkdir(parents=True)
        if port == "ObjectStore":
            return ObjectStoreH(state / "objects" / "sha256", **kw)
        if port == "DataSource":
            return DataSourceH(state, **kw)
        return SecretProviderH(state / "operator" / "secrets", **kw)

    return make


def _checks() -> Iterator[tuple[str, str]]:
    for port in LOCAL_PORTS:
        yield port, "basics"
        for promise, check in SUITES[port].promises.items():
            if not isinstance(check, NotApplicable):
                yield port, promise


# ============================================================================== P04-S1: conformance


@pytest.mark.parametrize(("port", "check"), list(_checks()))
def test_p04_s1_each_local_adapter_passes_each_check_of_its_suite(
    port: str, check: str, tmp_path: Path
) -> None:
    suite = SUITES[port]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    run_check(fn, _maker(port, tmp_path / "state")(), work)


# the promises a port's docstring declares not applicable, with the reason (asserted, so a change shows)
NOT_APPLICABLE = {
    ("ObjectStore", "cancel"),
    ("DataSource", "cancel"),
    ("SecretProvider", "cancel"),
    ("SecretProvider", "corrupt"),
}


def test_p04_s1_run_suite_reports_no_failure_and_no_unsupported_capability(tmp_path: Path) -> None:
    results = {}
    for port in LOCAL_PORTS:
        report = run_suite(SUITES[port], _maker(port, tmp_path / "state"), tmp_path / "work")
        results[port] = (report.failures, report.unsupported)
    assert results == {p: ([], []) for p in LOCAL_PORTS}
    declared = {
        (p, promise)
        for p in LOCAL_PORTS
        for promise, c in SUITES[p].promises.items()
        if isinstance(c, NotApplicable)
    }
    assert declared == NOT_APPLICABLE


class _UnverifiedStore(LocalObjectStore):
    """Mutation: verify trusts the manifest and never re-hashes the members."""

    def verify(self, digest: str, *, timeout_s: float) -> ObjectManifest:
        body = json.loads((objects.object_dir(self.store, digest) / objects.MANIFEST).read_text())
        return ObjectManifest(digest=digest, files=body["files"], meta=body["meta"])


class _RedownloadingSource(LocalDataSource):
    """Mutation: never trusts its verified copy (removes the manifest first), so every fetch downloads."""

    def fetch(self, asset_id: str, *, offline: bool = False, timeout_s: float) -> Any:
        manifest_path(FactoryPaths(self.root), asset_id).unlink(missing_ok=True)
        return super().fetch(asset_id, offline=offline, timeout_s=timeout_s)


class _AnyPurposeProvider(LocalSecretProvider):
    """Mutation: ignores the purpose a secret is limited to."""

    def get(self, ref: str, *, purpose: str, timeout_s: float) -> Secret:
        secret = super().get(ref, purpose="tracking", timeout_s=timeout_s)
        return Secret(ref=secret.ref, purpose=purpose, value=secret.value)


@pytest.mark.parametrize(
    ("port", "check", "kw", "expected"),
    [
        ("ObjectStore", "timeout", {"bounded": False}, "stalled put: raised _Held"),
        ("ObjectStore", "corrupt", {"adapter": _UnverifiedStore}, "verify of corrupt bytes: returned"),
        ("DataSource", "duplicate", {"adapter": _RedownloadingSource}, "a held copy was downloaded again"),
        ("SecretProvider", "basics", {"adapter": _AnyPurposeProvider}, "a secret used for another purpose"),
    ],
)
def test_p04_s1_the_checks_reach_the_real_adapter_and_catch_a_broken_one(
    port: str, check: str, kw: dict[str, Any], expected: str, tmp_path: Path
) -> None:
    suite = SUITES[port]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(AssertionError, match=expected):
        run_check(fn, _maker(port, tmp_path / "state", **kw)(), work)


# ============================================================================== P04-S1: today's digests


def _tree(store: Path) -> dict[str, tuple[bytes, int]]:
    """Every file below the store: relative path -> (bytes, permission bits)."""
    return {
        p.relative_to(store).as_posix(): (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
        for p in sorted(store.rglob("*"))
        if p.is_file()
    }


def test_p04_s1_object_digests_and_layout_are_those_of_objects_py(tmp_path: Path) -> None:
    src = tmp_path / "src"
    files = {}
    for rel, data in {**OBJECT, "deep/er/c.json": b'{"x": 1}'}.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files[rel] = p
    meta: dict[str, JsonValue] = {**OBJECT_META, "nested": {"a": [1, 2.5, None, True]}}
    today, adapter = tmp_path / "today", tmp_path / "adapter"
    want = objects.put(today, files, meta=meta)
    got = LocalObjectStore(adapter).put(files, meta=meta, timeout_s=5)
    assert got == want
    assert got == object_digest({rel: p.read_bytes() for rel, p in files.items()}, meta)
    assert _tree(adapter) == _tree(today)  # same directory, members, manifest bytes and read-only modes
    manifest = LocalObjectStore(adapter).verify(got, timeout_s=5)
    assert manifest.files == objects.verify(today, want) and manifest.meta == objects.read_meta(today, want)
    # the protected evaluator bundle: the adapter gives the digest evaluation.bundle pins
    bundle = LocalObjectStore(tmp_path / "bundle").put(
        evaluator_files(), meta=cast(dict[str, JsonValue], BUNDLE_META), timeout_s=30
    )
    assert bundle == evaluator_digest()


def test_p04_s1_errors_of_objects_py_map_to_port_errors(tmp_path: Path) -> None:
    store = tmp_path / "store"
    port = LocalObjectStore(store)
    src = tmp_path / "a.txt"
    src.write_bytes(b"alpha")
    unknown = digest_bytes(b"nothing")
    with pytest.raises(NotFound):
        port.verify(unknown, timeout_s=5)
    with pytest.raises(NotFound):
        port.materialize(unknown, tmp_path / "out", timeout_s=5)
    for bad in ("sha256:../../etc", "md5:00", "sha256:" + "A" * 64):
        with pytest.raises(Refused):
            port.exists(bad, timeout_s=5)
        with pytest.raises(Refused):
            port.verify(bad, timeout_s=5)
    for name in ("", "/abs", "a/../b", objects.MANIFEST):
        with pytest.raises(Refused):
            port.put({name: src}, meta={}, timeout_s=5)
    with pytest.raises(Refused):
        port.put({"a": tmp_path / "missing"}, meta={}, timeout_s=5)
    with pytest.raises(Refused):
        port.put({"a": src}, meta={"x": float("nan")}, timeout_s=5)
    assert not store.exists() or _published_objects(store) == 0
    digest = port.put({"a.txt": src}, meta={}, timeout_s=5)
    d = objects.object_dir(store, digest)
    # an extra file in the object: objects.verify refuses it, so does the port
    d.chmod(stat.S_IRWXU)
    (d / "extra.txt").write_bytes(b"x")
    with pytest.raises(CorruptData, match="unexpected files"):
        port.verify(digest, timeout_s=5)
    (d / "extra.txt").unlink()
    assert port.verify(digest, timeout_s=5).files == {"a.txt": digest_bytes(b"alpha")}
    # a directory left without its manifest is not an object (NotFound, as the port says)
    (d / objects.MANIFEST).chmod(stat.S_IRUSR | stat.S_IWUSR)
    (d / objects.MANIFEST).unlink()
    assert port.exists(digest, timeout_s=5) is False
    with pytest.raises(NotFound):
        port.verify(digest, timeout_s=5)
    with pytest.raises(NotFound):
        port.put({"a.txt": src}, meta={}, timeout_s=5)
    with pytest.raises(ValueError, match="timeout_s"):
        port.exists(digest, timeout_s=0)
    with pytest.raises(ValueError, match="timeout_s"):
        port.exists(digest, timeout_s=float("inf"))


def test_p04_s1_materialize_refuses_an_existing_destination_and_writes_writable_copies(
    tmp_path: Path,
) -> None:
    port = LocalObjectStore(tmp_path / "store")
    src = tmp_path / "a.txt"
    src.write_bytes(b"alpha")
    digest = port.put({"sub/a.txt": src}, meta={"k": "v"}, timeout_s=5)
    (tmp_path / "taken").mkdir()
    with pytest.raises(Refused):
        port.materialize(digest, tmp_path / "taken", timeout_s=5)
    out = tmp_path / "out"
    manifest = port.materialize(digest, out, timeout_s=5)
    assert manifest == ObjectManifest(digest=digest, files={"sub/a.txt": digest_file(src)}, meta={"k": "v"})
    assert (out / "sub/a.txt").read_bytes() == b"alpha" and os.access(out / "sub/a.txt", os.W_OK)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "out", "store", "taken"]  # no leftovers


# ============================================================================== the bounded call, its limit


def test_p04_s1_bounded_calls_answer_within_the_limit_and_set_stop(tmp_path: Path) -> None:
    seen: list[threading.Event] = []

    def blocks(stop: threading.Event) -> None:
        seen.append(stop)
        stop.wait(HOLD_S)

    t0 = time.monotonic()
    with pytest.raises(PortTimeout):
        BoundedCalls().run("op", blocks, 0.05)
    assert time.monotonic() - t0 <= TIMEOUT_BOUND_S
    assert seen and seen[0].is_set()
    assert BoundedCalls().run("op", lambda stop: 7, 1.0) == 7
    with pytest.raises(KeyError):
        BoundedCalls().run("op", lambda stop: dict[str, int]()["missing"], 1.0)
    for bad in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_s"):
            BoundedCalls().run("op", lambda stop: None, bad)


class _SlowDisk(BoundedCalls):
    """The wrapped call starts only when `go` is set (a slow disk), after the caller's limit."""

    def __init__(self) -> None:
        self.go = threading.Event()

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        def slow(stop: threading.Event) -> T:
            self.go.wait(HOLD_S * 4)
            return fn(stop)

        return super().run(op, slow, timeout_s)


# the promise text of a port that the local adapter cannot keep (reported as such, not as a pass)
LOCAL_GAPS = {
    (
        "ObjectStore",
        "cancel",
    ): "a put that timed out keeps running in its worker thread and may still publish "
    "(atomically, the object its content names): Python cannot stop objects.put once it runs",
}


def test_p04_s1_documented_gap_a_timed_out_put_may_still_publish(tmp_path: Path) -> None:
    calls = _SlowDisk()
    store = tmp_path / "store"
    port = LocalObjectStore(store, calls=calls)
    src = tmp_path / "a.txt"
    src.write_bytes(b"alpha")
    with pytest.raises(PortTimeout):
        port.put({"a.txt": src}, meta={}, timeout_s=0.05)
    assert _published_objects(store) == 0
    calls.go.set()  # the disk catches up: the abandoned put completes after its caller gave up
    deadline = time.monotonic() + 5
    while _published_objects(store) == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _published_objects(store) == 1, LOCAL_GAPS[("ObjectStore", "cancel")]
    again = LocalObjectStore(store).put({"a.txt": src}, meta={}, timeout_s=5)  # the re-send the port asks for
    assert LocalObjectStore(store).exists(again, timeout_s=5) and _published_objects(store) == 1


# ============================================================================== SecretProvider


def test_p04_s1_secrets_are_not_serialisable_and_not_put_into_the_environment(tmp_path: Path) -> None:
    directory = tmp_path / "operator" / "secrets"
    value = "p04-secret-value-9b1c"
    write_secret(directory, "tracking-token", value, ["tracking"])
    env_before = dict(os.environ)
    provider = LocalSecretProvider(directory)
    secret = provider.get("tracking-token", purpose="tracking", timeout_s=5)
    assert isinstance(secret, Secret) and secret.value.get_secret_value() == value
    assert dict(os.environ) == env_before and value not in "".join(os.environ.values())
    for shown in (
        repr(secret),
        str(secret),
        secret.model_dump_json(),
        json.dumps(secret.model_dump(mode="json")),
    ):
        assert value not in shown
    with pytest.raises(TypeError, match="cannot be serialised"):
        pickle.dumps(secret)
    with pytest.raises(TypeError, match="cannot be serialised"):
        pickle.dumps(secret, protocol=2)
    with pytest.raises(TypeError):
        pickle.dumps(provider)
    assert value not in repr(provider)


def test_p04_s1_unsafe_or_unreadable_secret_files_are_refused_without_quoting_them(tmp_path: Path) -> None:
    directory = tmp_path / "operator" / "secrets"
    value = "p04-secret-value-77aa"
    provider = LocalSecretProvider(directory)
    write_secret(directory, "group-readable", value, ["tracking"], mode=0o640)
    write_secret(directory, "fine", value, ["tracking"])
    (directory / "linked.json").symlink_to(directory / "fine.json")
    (directory / "garbled.json").write_text(f"not json {value}")
    (directory / "garbled.json").chmod(0o600)
    for ref in ("group-readable", "linked", "garbled"):
        with pytest.raises(Refused) as err:
            provider.get(ref, purpose="tracking", timeout_s=5)
        assert value not in str(err.value)
    for ref in ("../tokens/actors", "Upper", "a/b", ""):
        with pytest.raises(Refused):
            provider.get(ref, purpose="tracking", timeout_s=5)
    with pytest.raises(Refused):
        provider.get("fine", purpose="../x", timeout_s=5)
    with pytest.raises(NotFound):
        provider.get("absent", purpose="tracking", timeout_s=5)


def test_p04_s1_the_provider_cannot_reach_the_operator_keys_and_tokens(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    keys = paths.operator / "keys"
    keys.mkdir(parents=True)
    (keys / "record-digest.key").write_text("k")
    (paths.operator / "tokens").mkdir()
    (paths.operator / "tokens" / "actors.json").write_text("{}")
    write_secret(paths.operator / "secrets", "tracking-token", "v", ["tracking"])
    provider = composition.secret_provider(paths)
    assert provider.get("tracking-token", purpose="tracking", timeout_s=5).value.get_secret_value() == "v"
    for ref in ("record-digest.key", "keys", "tokens", "actors"):
        with pytest.raises((NotFound, Refused)):
            provider.get(ref, purpose="tracking", timeout_s=5)


# ============================================================================== the composition root


def test_p04_s1_the_composition_root_builds_the_local_ports_at_todays_locations(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    ports = composition.build(paths)
    assert isinstance(ports.objects, ObjectStore) and isinstance(ports.objects, LocalObjectStore)
    assert isinstance(ports.data, DataSource) and isinstance(ports.data, LocalDataSource)
    assert isinstance(ports.secrets, SecretProvider) and isinstance(ports.secrets, LocalSecretProvider)
    assert ports.objects.store == paths.objects
    assert ports.data.root == paths.root
    assert ports.secrets.directory == paths.operator / "secrets"


def _imports_adapters(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        if any(n == "mlops_factory.adapters" or n.startswith("mlops_factory.adapters.") for n in names):
            return True
    return False


def test_p04_s1_only_the_composition_root_imports_an_adapter() -> None:
    importers = sorted(
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if not p.relative_to(SRC).as_posix().startswith("adapters/") and _imports_adapters(p)
    )
    assert importers == ["composition.py"]


# ============================================================================== review fixes (real calls)


def _write_files(base: Path, contents: Mapping[str, bytes]) -> dict[str, Path]:
    out = {}
    for rel, data in contents.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out[rel] = p
    return out


def test_p04_s1_a_forged_manifest_cannot_make_materialize_write_outside_dest(tmp_path: Path) -> None:
    """A manifest that hashes to its address but names `../../escaped.txt`: objects.verify accepts it when
    that file exists; the port refuses it (CorruptData) and writes nothing outside `dest`."""
    store = tmp_path / "store"
    body = {"files": {"../../escaped.txt": digest_bytes(b"x")}, "meta": {}}
    digest = digest_json(body)
    d = objects.object_dir(store, digest)
    d.mkdir(parents=True)
    (d / objects.MANIFEST).write_text(json.dumps(body))
    (store / "escaped.txt").write_bytes(b"x")  # what `d/../../escaped.txt` names
    assert objects.verify(store, digest) == body["files"]  # today's verify accepts the forged object
    port = LocalObjectStore(store)
    with pytest.raises(CorruptData, match="escaped"):
        port.verify(digest, timeout_s=5)
    dest = tmp_path / "out" / "a" / "dest"
    with pytest.raises(CorruptData):
        port.materialize(digest, dest, timeout_s=5)
    assert not dest.exists()
    escaped = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("escaped.txt"))
    assert escaped == ["store/escaped.txt"]  # only the planted file: nothing was written for the member


@pytest.mark.parametrize("name", ["a//b.bin", "./c.bin", "d/./e.bin", "f/", ".", "g/.."])
def test_p04_s1_put_refuses_member_names_whose_object_could_never_verify(tmp_path: Path, name: str) -> None:
    src = tmp_path / "x.bin"
    src.write_bytes(b"x")
    port = LocalObjectStore(tmp_path / "store")
    with pytest.raises(Refused, match="invalid object member name"):
        port.put({name: src}, meta={}, timeout_s=5)
    assert not (tmp_path / "store").exists() or _published_objects(tmp_path / "store") == 0


def test_p04_s1_why_those_names_are_refused_objects_py_stores_them_unverifiable(tmp_path: Path) -> None:
    src = tmp_path / "x.bin"
    src.write_bytes(b"x")
    for name in ("a//b.bin", "./c.bin", "d/./e.bin"):
        store = tmp_path / name.replace("/", "_")
        digest = objects.put(store, {name: src})  # today's put accepts the name ...
        with pytest.raises(objects.ObjectError):  # ... and the object never verifies
            objects.verify(store, digest)
    with pytest.raises(Refused, match="a directory of"):
        LocalObjectStore(tmp_path / "s").put({"a": src, "a/b": src}, meta={}, timeout_s=5)


def test_p04_s1_a_put_that_loses_the_publish_race_returns_the_published_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two writers of the same content: the other one publishes between this put's existence check and its
    rename, so objects.put's rename fails with a real OSError (ENOTEMPTY/EEXIST). The port answers with the
    object (duplicate promise), not PortUnavailable."""
    store = tmp_path / "store"
    files = _write_files(tmp_path / "src", OBJECT)
    real_rename = os.rename
    raced: list[str] = []

    def rename_after_another_writer(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if not raced and Path(src).name.startswith(".tmp-") and Path(src).parent == store:
            raced.append(str(dst))
            objects.put(store, files, meta=OBJECT_META)  # the other writer wins (its rename passes through)
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename_after_another_writer)
    digest = LocalObjectStore(store).put(files, meta=OBJECT_META, timeout_s=10)
    monkeypatch.undo()
    assert raced, "the race was not staged"
    assert digest == object_digest(OBJECT, OBJECT_META)
    assert _published_objects(store) == 1 and not list(store.glob(".tmp-*"))


def test_p04_s1_concurrent_puts_of_the_same_content_all_answer_with_one_object(tmp_path: Path) -> None:
    contents = {"big.bin": os.urandom(1 << 21), "small.txt": b"s"}
    files = _write_files(tmp_path / "src", contents)
    want = object_digest(contents, OBJECT_META)
    for round_ in range(4):
        store = tmp_path / f"store-{round_}"
        start = threading.Barrier(6)
        answers: list[object] = []

        def put(
            store: Path = store, start: threading.Barrier = start, answers: list[object] = answers
        ) -> None:
            port = LocalObjectStore(store)
            start.wait()
            try:
                answers.append(port.put(files, meta=OBJECT_META, timeout_s=30))
            except Exception as exc:  # noqa: BLE001 - recorded and asserted below
                answers.append(exc)

        workers = [threading.Thread(target=put) for _ in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(60)
        assert answers == [want] * 6, answers
        assert _published_objects(store) == 1


def _workers(name: str) -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == name}


def test_p04_s1_a_materialize_that_runs_out_of_time_publishes_nothing(tmp_path: Path) -> None:
    """One large member: `verify` hashes it once, materialize hashes it again after copying. Time limits
    between one and two verifies stop the call while it copies or hashes the copy; a stopped materialize must
    not rename its copy to `dest` afterwards (the caller was told PortTimeout)."""
    port = LocalObjectStore(tmp_path / "store")
    src = tmp_path / "big.bin"
    src.write_bytes(os.urandom(48 << 20))
    digest = port.put({"big.bin": src}, meta={}, timeout_s=60)
    spent = []
    for _ in range(3):
        t0 = time.monotonic()
        port.verify(digest, timeout_s=60)
        spent.append(time.monotonic() - t0)
    one_verify = sorted(spent)[1]
    timed_out = 0
    for i, factor in enumerate((1.1, 1.3, 1.5, 1.7)):
        dest = tmp_path / f"out-{i}"
        before = _workers("local-adapter-materialize")
        try:
            port.materialize(digest, dest, timeout_s=one_verify * factor)
        except PortTimeout:
            timed_out += 1
            for worker in _workers("local-adapter-materialize") - before:
                worker.join(30)
            assert not dest.exists(), f"published after PortTimeout (limit {factor} x one verify)"
        assert not list(tmp_path.glob(f".out-{i}.tmp-*"))
    assert timed_out, f"no limit stopped a call (one verify took {one_verify:.3f} s)"


def test_p04_s1_the_secrets_directory_must_be_private_and_not_a_link(tmp_path: Path) -> None:
    real = tmp_path / "real"
    write_secret(real, "tracking-token", "v", ["tracking"])
    assert LocalSecretProvider(real).get("tracking-token", purpose="tracking", timeout_s=5)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(Refused, match="link"):
        LocalSecretProvider(link).get("tracking-token", purpose="tracking", timeout_s=5)
    real.chmod(0o750)
    with pytest.raises(Refused, match="0700"):
        LocalSecretProvider(real).get("tracking-token", purpose="tracking", timeout_s=5)
    real.chmod(0o700)
    with pytest.raises(NotFound):
        LocalSecretProvider(tmp_path / "absent").get("tracking-token", purpose="tracking", timeout_s=5)


def test_p04_s1_the_opened_file_is_checked_again(tmp_path: Path) -> None:
    """`_read_document` is what runs after `lstat`: a link or a FIFO swapped in is refused on the descriptor
    (O_NOFOLLOW, fstat) without blocking, and a group-readable file is refused there too."""
    d = tmp_path / "secrets"
    target = write_secret(d, "target", "v", ["tracking"])
    (d / "swapped.json").symlink_to(target)
    os.mkfifo(d / "fifo.json", 0o600)
    loose = write_secret(d, "loose", "v", ["tracking"], mode=0o644)
    assert isinstance(_read_document(d / "swapped.json"), str)
    assert isinstance(_read_document(d / "fifo.json"), str)
    assert "0600" in str(_read_document(loose))
    assert _read_document(d / "gone.json") == "missing"
    parsed = _read_document(target)
    assert not isinstance(parsed, str) and parsed[0] == ["tracking"] and parsed[1].get_secret_value() == "v"


def test_p04_s1_an_error_keeps_no_secret_in_its_traceback(tmp_path: Path) -> None:
    d = tmp_path / "secrets"
    value = "p04-secret-in-traceback-31f"
    write_secret(d, "tracking-token", value, ["tracking"])
    write_secret(d, "garbled", "x", ["tracking"])
    (d / "garbled.json").write_text(
        f'{{"schema_version": "{SCHEMA_VERSION}", "value": "{value}", "purposes": 7}}'
    )
    provider = LocalSecretProvider(d)
    for ref, purpose in (("tracking-token", "permit"), ("garbled", "tracking")):
        with pytest.raises(Refused) as err:
            provider.get(ref, purpose=purpose, timeout_s=5)
        seen = []
        exc: BaseException | None = err.value
        while exc is not None:  # the error, and any error it was raised from or during
            assert value not in str(exc)
            tb = exc.__traceback__
            while tb is not None:
                frame = tb.tb_frame
                if "/adapters/" in frame.f_code.co_filename:
                    seen.append(frame.f_code.co_name)
                    for local in frame.f_locals.values():
                        shown = local.get_secret_value() if isinstance(local, SecretStr) else repr(local)
                        assert value not in shown, (frame.f_code.co_name, local)
                tb = tb.tb_next
            exc = exc.__cause__ or exc.__context__
        assert "_read" in seen
