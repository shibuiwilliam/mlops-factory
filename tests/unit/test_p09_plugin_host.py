"""P09-S2 (design 19 §4, ADR-0079): the toy plugin runs in a separate process and returns its results by
files only; the host uses no pickle, no joblib and no module name from a plugin or from data.

- The toy plugin (`plugins/toy`, standard library only) is admitted against an allow-list built in the test
  (the real list stays empty), runs in a process with another pid whose parent is this process, with the
  interpreter flags of `python -I -S -B`, an environment of allowed keys only (secrets and PYTHON* variables
  set in this process do not reach it, a `sitecustomize` on PYTHONPATH does not run), the working
  directory as cwd, and returns its predictions in a JSON file. It is never imported in this process.
- The host refuses outputs that are not JSON/Parquet/npz of the declared formats (`.pkl`, a directory, a
  symlink, invalid JSON, a fake Parquet, an npz with an object array), oversized outputs, inputs of other
  formats, a non-empty working directory; a plugin that runs too long is killed; a nonzero exit fails.
- The host's sources (AST) import no pickle-like module, call no code loader, never `EntryPoint.load`, and
  call `numpy.load` only with `allow_pickle=False`; the scan's sensitivity is checked on known bad code.
- Review fixes (each test fails without its fix): outputs are returned as bytes read after every process
  of the run was killed (a `setsid` grandchild that rewrites an output changes nothing and is killed); an
  npz is checked by its member headers and declared sizes (a compression bomb is refused, array data is
  never decoded); Parquet footers are read with limits; deeply nested JSON is refused; each written file is
  limited (RLIMIT_FSIZE) and the working directory is capped; input names that collide under casefold are
  refused; `stage` is a required keyword; the child runs with `-S`.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlops_factory.plugins import (
    ALLOW_LIST_PATH,
    ENV_ALLOW_LIST,
    AllowEntry,
    AllowList,
    PluginFailed,
    PluginHost,
    PluginRefused,
    digest_plugin_root,
    load_allow_list,
    parse_manifest,
)
from mlops_factory.plugins import host as host_module
from mlops_factory.plugins.host import HOST_SET_ENV, MIN_FILE_SIZE_LIMIT, PLATFORM_ENV

ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "plugins" / "toy"
HOST_SOURCES = sorted((ROOT / "src" / "mlops_factory" / "plugins").glob("*.py"))


def allow(plugin_id: str, digest: str) -> AllowList:
    entry = AllowEntry(
        id=plugin_id,
        distribution_digest=digest,
        approved_by="test",
        approved_on="2026-12-03",
        reason="P09 test",
    )
    return AllowList(plugins=(entry,))


def _rows(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "rows-input.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return path


# ------------------------------------------------------------------ the toy plugin


def test_the_shipped_toy_manifest_matches_its_files_and_is_not_on_the_real_list() -> None:
    manifest = parse_manifest(TOY)
    assert manifest.id == "toy-mean" and manifest.kind == "backend" and manifest.network is False
    assert manifest.formats == ("json",) and manifest.isolation.process == "separate"
    assert digest_plugin_root(TOY) == manifest.distribution_digest
    assert load_allow_list(ROOT / ALLOW_LIST_PATH).entry("toy-mean") is None
    # the toy is standard library only
    tree = ast.parse((TOY / manifest.entry).read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


def test_the_toy_runs_in_a_separate_isolated_process_and_answers_by_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # secrets and Python variables of this process must not reach the plugin
    hook = tmp_path / "hook"
    hook.mkdir()
    hook_canary = tmp_path / "sitecustomize-ran"
    (hook / "sitecustomize.py").write_text(f"open({str(hook_canary)!r}, 'w').write('x')\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "p09-secret-value-not-to-leak")
    monkeypatch.setenv("FACTORY_ACTOR_TOKEN", "p09-secret-token")
    monkeypatch.setenv("PYTHONPATH", str(hook))
    monkeypatch.setenv("PYTHONSTARTUP", str(hook / "sitecustomize.py"))
    host = PluginHost(allow("toy-mean", parse_manifest(TOY).distribution_digest))
    admitted = host.admit(TOY)
    work = tmp_path / "work"
    run = host.run(
        admitted,
        {"rows.json": _rows(tmp_path, [{"x": [1.0, 2.0, 6.0]}, {"x": [4]}])},
        work_dir=work,
        stage="dev",
    )

    assert run.plugin_id == "toy-mean" and run.exit_code == 0
    assert run.distribution_digest == parse_manifest(TOY).distribution_digest
    assert {o.name for o in run.outputs} == {"predictions.json", "process.json"}
    by_name = {o.name: o for o in run.outputs}
    assert json.loads(by_name["predictions.json"].content) == {"predictions": [3.0, 4.0]}
    assert all(o.format == "json" and not hasattr(o, "path") for o in run.outputs)
    assert "content" not in repr(run)  # the bytes of an output never reach a log line through repr

    process = json.loads(by_name["process.json"].content)
    assert process["pid"] == run.pid != os.getpid()
    assert process["ppid"] == os.getpid()
    assert process["isolated"] == 1 and process["ignore_environment"] == 1 and process["no_user_site"] == 1
    assert process["safe_path"] is True and process["dont_write_bytecode"] == 1
    assert process["no_site"] == 1  # -S: no site-packages, no .pth file runs
    assert Path(process["cwd"]).resolve() == work.resolve()
    keys = set(process["env_keys"])
    assert keys - PLATFORM_ENV == set(HOST_SET_ENV)  # the toy asks for no variable
    assert keys - PLATFORM_ENV <= ENV_ALLOW_LIST
    assert not hook_canary.exists()
    assert process["pickle_loaded"] is False
    # no secret value anywhere in what the plugin wrote or the host kept
    for path in work.rglob("*"):
        if path.is_file():
            assert b"p09-secret" not in path.read_bytes(), path
    # the plugin was executed from a staged copy, never imported here; nothing was written next to its source
    assert "toy_mean_backend" not in sys.modules
    assert (work / "plugin" / "toy_mean_backend.py").read_bytes() == (
        TOY / "toy_mean_backend.py"
    ).read_bytes()
    assert not (TOY / "__pycache__").exists()


def test_the_toy_is_deterministic_and_each_run_has_its_own_process(tmp_path: Path) -> None:
    host = PluginHost(allow("toy-mean", parse_manifest(TOY).distribution_digest))
    admitted = host.admit(TOY)
    rows = _rows(tmp_path, [{"x": [0.5, 1.5]}, {"x": []}])
    a = host.run(admitted, {"rows.json": rows}, work_dir=tmp_path / "a", stage="dev")
    b = host.run(admitted, {"rows.json": rows}, work_dir=tmp_path / "b", stage="dev")
    digest = {r.outputs[0].name: r.outputs[0].digest for r in (a, b)}
    assert len(set(digest.values())) == 1
    assert a.pid != b.pid


def test_a_requested_allowed_variable_is_passed_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "toy-env"
    root.mkdir()
    (root / "toy_mean_backend.py").write_bytes((TOY / "toy_mean_backend.py").read_bytes())
    manifest = (TOY / "factory-plugin.toml").read_text()
    manifest = manifest.replace("env = []", 'env = ["TZ", "OMP_NUM_THREADS"]')
    (root / "factory-plugin.toml").write_text(manifest, encoding="utf-8")
    digest = digest_plugin_root(root)
    (root / "factory-plugin.toml").write_text(
        manifest.replace(parse_manifest(TOY).distribution_digest, digest), encoding="utf-8"
    )
    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "p09-secret")
    host = PluginHost(allow("toy-mean", digest))
    rows = {"rows.json": _rows(tmp_path, [{"x": [1]}])}
    run = host.run(host.admit(root), rows, work_dir=tmp_path / "w", stage="dev")
    process = json.loads(next(o for o in run.outputs if o.name == "process.json").content)
    assert set(process["env_keys"]) - PLATFORM_ENV == {*HOST_SET_ENV, "TZ"}  # unset OMP_NUM_THREADS: absent


# ------------------------------------------------------------------ outputs, inputs, limits

ECHO = '''"""Test plugin: does what in/plan.json says (P09)."""
import json, os, subprocess, sys, time
from pathlib import Path

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
inp, out = Path(args["--input-dir"]), Path(args["--output-dir"])
plan = json.loads((inp / "plan.json").read_text())
for name, text in plan.get("files", {}).items():
    (out / name).write_bytes(bytes.fromhex(text))
for name, source in plan.get("copies", {}).items():
    (out / name).write_bytes((inp / source).read_bytes())
for name in plan.get("dirs", []):
    (out / name).mkdir()
for name, target in plan.get("links", {}).items():
    os.symlink(target, out / name)
if "grandchild" in plan:
    env = None if plan.get("grandchild_env", True) else {}
    gc = subprocess.Popen([sys.executable, "-I", "-S", "-c", plan["grandchild"], str(out), str(os.getpid())],
                          env=env,
                          start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
    (out / "gc.json").write_text(json.dumps({"pid": gc.pid}))
scratch = Path(os.environ["TMPDIR"])
for i in range(plan.get("many", 0)):
    (scratch / f"f{i}").write_bytes(b"x" * plan.get("many_size", 1))
if "big" in plan:
    with open(scratch / "big", "wb") as fh:
        fh.write(b"x" * plan["big"])
time.sleep(plan.get("sleep", 0))
sys.exit(plan.get("exit", 0))
'''


def echo_host(tmp_path: Path, formats: str = '["json", "parquet", "npz"]', max_out: int = 4096) -> PluginHost:
    root = tmp_path / "echo"
    root.mkdir()
    (root / "echo.py").write_text(ECHO, encoding="utf-8")
    body = (
        'schema_version = "factory.plugin-manifest/v1"\nid = "echo-test"\n'
        'version = "0.0.1"\napi_version = 1\n'
        f'kind = "compute"\nproblems = ["any"]\nformats = {formats}\ndevice = "cpu"\nnetwork = false\n'
        'deterministic = true\nentry = "echo.py"\n'
        f'[isolation]\nprocess = "separate"\nmax_seconds = 20\nmax_output_bytes = {max_out}\n'
    )
    (root / "factory-plugin.toml").write_text(body, encoding="utf-8")
    digest = digest_plugin_root(root)
    (root / "factory-plugin.toml").write_text(
        body.replace('entry = "echo.py"\n', f'entry = "echo.py"\ndistribution_digest = "{digest}"\n'),
        encoding="utf-8",
    )
    return PluginHost(allow("echo-test", digest))


def run_echo(host: PluginHost, tmp_path: Path, plan: dict[str, Any], **inputs: Path) -> Any:
    plan_path = tmp_path / "plan-input.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    admitted = host.admit(tmp_path / "echo")
    work = tmp_path / f"work-{len(list(tmp_path.glob('work-*')))}"
    return host.run(admitted, {"plan.json": plan_path, **inputs}, work_dir=work, stage="dev", timeout_s=10)


def test_valid_json_parquet_and_npz_outputs_are_accepted(tmp_path: Path) -> None:
    host = echo_host(tmp_path)
    table = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), table)
    arrays = tmp_path / "a.npz"
    np.savez(arrays, y=np.arange(3.0))
    run = run_echo(
        host,
        tmp_path,
        {"files": {"r.json": b'{"ok": true}'.hex()}, "copies": {"t.parquet": "t.parquet", "y.npz": "a.npz"}},
        **{"t.parquet": table, "a.npz": arrays},
    )
    assert [(o.name, o.format) for o in run.outputs] == [
        ("r.json", "json"),
        ("t.parquet", "parquet"),
        ("y.npz", "npz"),
    ]


@pytest.mark.parametrize(
    ("plan", "why"),
    [
        ({"files": {"model.pkl": b"\x80\x04K\x01.".hex()}}, "a pickle file"),
        ({"files": {"model.joblib": b"x".hex()}}, "a joblib file"),
        ({"files": {"model.json.pkl": b"{}".hex()}}, "a double suffix"),
        ({"files": {"notes.txt": b"x".hex()}}, "an undeclared format"),
        ({"files": {"r.json": b"{'a': 1}".hex()}}, "invalid JSON"),
        ({"files": {"r.json": b'{"a": NaN}'.hex()}}, "non-strict JSON"),
        ({"files": {"t.parquet": b"PAR1 not really".hex()}}, "a fake Parquet file"),
        ({"files": {"y.npz": b"\x80\x04K\x01.".hex()}}, "a pickle named npz"),
        ({"dirs": ["nested"]}, "a directory"),
        ({"dirs": ["nested.json"]}, "a directory with an allowed suffix"),
        ({"links": {"r.json": "/etc/hosts"}}, "a symlink"),
        ({"files": {"big.json": (b'"' + b"a" * 5000 + b'"').hex()}}, "an oversized output"),
        ({"files": {f"r{i}.json": b"[0]".hex() for i in range(70)}}, "too many outputs"),
    ],
)
def test_an_output_that_is_not_an_allowed_file_refuses_the_run(
    tmp_path: Path, plan: dict[str, Any], why: str
) -> None:
    host = echo_host(tmp_path, max_out=4096 if "big" in json.dumps(plan) else 1 << 20)
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, plan)
    assert info.value.code == "output_refused", why


def test_a_symlink_to_a_valid_json_file_is_refused(tmp_path: Path) -> None:
    """A link is refused as a link, even when its target is acceptable data."""
    host = echo_host(tmp_path)
    target = tmp_path / "outside.json"
    target.write_text('{"ok": true}', encoding="utf-8")
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"links": {"r.json": str(target)}})
    assert info.value.code == "output_refused" and "not a regular file" in info.value.detail


def test_an_npz_with_an_object_array_is_refused_without_unpickling(tmp_path: Path) -> None:
    host = echo_host(tmp_path)
    bad = tmp_path / "bad.npz"
    np.savez(bad, y=np.array([{"a": 1}], dtype=object))  # its member is a pickle
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"copies": {"y.npz": "bad.npz"}}, **{"bad.npz": bad})
    assert info.value.code == "output_refused"


def test_an_output_of_a_format_the_manifest_did_not_declare_is_refused(tmp_path: Path) -> None:
    host = echo_host(tmp_path, formats='["json"]')
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"files": {"y.npz": b"PK".hex()}})
    assert info.value.code == "output_refused"


@pytest.mark.parametrize("name", ["data.pkl", "data.csv", "../escape.json", ".hidden.json"])
def test_inputs_of_other_formats_or_names_are_refused_before_the_run(tmp_path: Path, name: str) -> None:
    host = echo_host(tmp_path)
    source = tmp_path / "anything"
    source.write_bytes(b"{}")
    admitted = host.admit(tmp_path / "echo")
    with pytest.raises(PluginRefused) as info:
        host.run(admitted, {name: source}, work_dir=tmp_path / "w", stage="dev")
    assert info.value.code == "input_refused"
    assert not list((tmp_path / "w" / "out").iterdir())


def test_a_used_working_directory_is_refused(tmp_path: Path) -> None:
    host = echo_host(tmp_path)
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "left.json").write_text("{}")
    with pytest.raises(PluginRefused) as info:
        host.run(host.admit(tmp_path / "echo"), {}, work_dir=tmp_path / "w", stage="dev")
    assert info.value.code == "work_dir_not_empty"


def test_a_plugin_that_runs_too_long_is_killed_and_a_failing_one_fails(tmp_path: Path) -> None:
    host = echo_host(tmp_path)
    plan_path = tmp_path / "plan-input.json"
    plan_path.write_text(json.dumps({"sleep": 30}), encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(PluginFailed) as info:
        host.run(
            host.admit(tmp_path / "echo"),
            {"plan.json": plan_path},
            work_dir=tmp_path / "slow",
            stage="dev",
            timeout_s=1,
        )
    assert info.value.code == "timeout"
    assert time.monotonic() - started < 25  # killed at 1 s, not at the end of the 30 s sleep (loose: load)
    with pytest.raises(PluginFailed) as failed:
        run_echo(host, tmp_path, {"exit": 3, "files": {"r.json": b"{}".hex()}})
    assert failed.value.code == "exit_nonzero"


# ------------------------------------------------------------------ review fixes (regressions)

# The grandchild waits for an event, not a fixed time: until the plugin (its parent, argv[2]) has exited
# (it is then reparented), then a further margin, and rewrites r.json. A fixed sleep let it write before
# the plugin exited on a loaded machine (load average ~40, 2026-12-04); such bytes are read and checked
# like any other output, so that run proved nothing about a rewrite after the check.
GRANDCHILD = (
    "import os, sys, time\n"
    "deadline = time.monotonic() + 30\n"
    "while os.getppid() == int(sys.argv[2]) and time.monotonic() < deadline:\n"
    "    time.sleep(0.02)\n"
    "time.sleep(5.0)\n"
    "open(sys.argv[1] + '/r.json', 'w').write('{\"tampered\": true}')\n"
    "time.sleep(60)\n"
)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("inherit_env", [True, False], ids=["marker", "cwd"])
def test_a_setsid_grandchild_is_killed_and_cannot_change_an_accepted_output(
    tmp_path: Path, inherit_env: bool
) -> None:
    """The grandchild leaves the plugin's session, waits until the plugin has exited, then rewrites an
    output. It is found (by its environment marker, or by its working directory when its environment is
    empty) and killed; the returned bytes are the ones that were checked."""
    host = echo_host(tmp_path, max_out=1 << 20)
    plan = {
        "files": {"r.json": b'{"ok": true}'.hex()},
        "grandchild": GRANDCHILD,
        "grandchild_env": inherit_env,
    }
    run = run_echo(host, tmp_path, plan)
    outputs = {o.name: o for o in run.outputs}
    gc_pid = json.loads(outputs["gc.json"].content)["pid"]
    assert run.killed_processes >= 1
    # past the moment the grandchild would have rewritten the file. It waits 5 s after the plugin exits, so
    # the host's sweep may be slow under load: a write before the sweep would be the plugin's own output
    time.sleep(6.0)
    assert not _alive(gc_pid)
    assert json.loads(outputs["r.json"].content) == {"ok": True}
    work_file = next(tmp_path.glob("work-*/out/r.json"))
    assert json.loads(work_file.read_text()) == {"ok": True}  # killed before it could write


def test_an_npz_bomb_is_refused_from_its_declared_sizes(tmp_path: Path) -> None:
    """50 MB of zeros compress to about 50 kB; the declared size exceeds the output limit (1 MiB)."""
    host = echo_host(tmp_path, max_out=1 << 20)
    bomb = tmp_path / "bomb.npz"
    np.savez_compressed(bomb, y=np.zeros(50_000_000, dtype=np.uint8))
    assert bomb.stat().st_size < 1 << 20
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"copies": {"y.npz": "bomb.npz"}}, **{"bomb.npz": bomb})
    assert info.value.code == "output_refused" and "too many bytes" in info.value.detail


def test_an_npz_is_checked_by_headers_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid npz is accepted without numpy ever loading its data; a member whose header declares more
    data than it holds is refused."""
    host = echo_host(tmp_path, max_out=1 << 20)
    good = tmp_path / "good.npz"
    np.savez_compressed(good, y=np.arange(10.0), z=np.ones((2, 3), dtype=np.int32))

    def _no_load(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("array data was loaded")

    monkeypatch.setattr(np, "load", _no_load)
    monkeypatch.setattr(np.lib.format, "read_array", _no_load)
    run = run_echo(host, tmp_path, {"copies": {"y.npz": "good.npz"}}, **{"good.npz": good})
    assert [o.name for o in run.outputs] == ["y.npz"]

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False, "shape": (1000,)})
    lying = tmp_path / "lying.npz"
    with zipfile.ZipFile(lying, "w") as archive:
        archive.writestr("y.npy", header.getvalue() + b"\x00" * 8)
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"copies": {"y.npz": "lying.npz"}}, **{"lying.npz": lying})
    assert info.value.code == "output_refused" and "inconsistent size" in info.value.detail


def test_parquet_metadata_is_read_with_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = echo_host(tmp_path, max_out=1 << 20)
    table = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), table)
    # a footer that is not Parquet metadata, between valid magic bytes
    with pytest.raises(PluginRefused) as broken:
        run_echo(host, tmp_path, {"files": {"t.parquet": (b"PAR1" + b"\x00" * 32 + b"PAR1").hex()}})
    assert broken.value.code == "output_refused" and "metadata" in broken.value.detail
    monkeypatch.setattr(host_module, "MAX_PARQUET_ROWS", 2)
    with pytest.raises(PluginRefused) as rows:
        run_echo(host, tmp_path, {"copies": {"t.parquet": "t.parquet"}}, **{"t.parquet": table})
    assert rows.value.code == "output_refused" and "rows" in rows.value.detail


def test_deeply_nested_json_output_is_refused(tmp_path: Path) -> None:
    host = echo_host(tmp_path, max_out=1 << 20)
    deep = b"[" * 100_000 + b"]" * 100_000
    with pytest.raises(PluginRefused) as info:
        run_echo(host, tmp_path, {"files": {"r.json": deep.hex()}})
    assert info.value.code == "output_refused"


def test_each_written_file_is_size_limited(tmp_path: Path) -> None:
    """RLIMIT_FSIZE: a file in the plugin's scratch directory cannot grow past the limit (the write fails
    and the plugin exits nonzero)."""
    host = echo_host(tmp_path, max_out=4096)
    with pytest.raises(PluginFailed) as info:
        run_echo(host, tmp_path, {"big": 2 * MIN_FILE_SIZE_LIMIT})
    assert info.value.code == "exit_nonzero"
    (big,) = tmp_path.glob("work-*/tmp/big")
    assert big.stat().st_size <= MIN_FILE_SIZE_LIMIT


@pytest.mark.parametrize(
    "plan",
    [
        {"many": 40, "many_size": MIN_FILE_SIZE_LIMIT - 1, "sleep": 60},
        {"many": host_module.MAX_WORK_FILES + 10, "sleep": 60},
    ],
    ids=["bytes", "files"],
)
def test_the_working_directory_is_capped(tmp_path: Path, plan: dict[str, Any]) -> None:
    host = echo_host(tmp_path, max_out=4096)
    started = time.monotonic()
    with pytest.raises(PluginFailed) as info:
        run_echo(host, tmp_path, plan)
    # stopped by the cap: not the run's 10 s timeout (code "timeout") nor the end of the 60 s sleep
    assert info.value.code == "disk_limit"
    assert time.monotonic() - started < 30


def test_input_names_equal_under_casefold_are_refused(tmp_path: Path) -> None:
    host = echo_host(tmp_path)
    source = tmp_path / "x.json"
    source.write_text("{}")
    with pytest.raises(PluginRefused) as info:
        host.run(
            host.admit(tmp_path / "echo"),
            {"a.json": source, "A.json": source},
            work_dir=tmp_path / "w",
            stage="dev",
        )
    assert info.value.code == "input_refused"


def test_the_stage_is_a_required_keyword() -> None:
    parameter = inspect.signature(PluginHost.run).parameters["stage"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


# ------------------------------------------------------------------ no pickle, no loader by name

PICKLE_LIKE = {"pickle", "cPickle", "_pickle", "joblib", "dill", "cloudpickle", "marshal", "shelve", "runpy"}
LOADER_CALLS = {
    "import_module",
    "__import__",
    "exec",
    "eval",
    "compile",
    "spec_from_file_location",
    "module_from_spec",
    "exec_module",
    "run_path",
    "run_module",
    "loads",  # allowed only as the data parsers of ALLOWED_LOADS
}
ALLOWED_LOADS = {"tomllib.loads", "json.loads", "loads_strict", "re.compile"}  # data parsers, a regex


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = func.value
        prefix = base.id + "." if isinstance(base, ast.Name) else ""
        return prefix + func.attr
    return ""


def scan(source: str) -> list[str]:
    """Problems: a pickle-like import, a code loader call, `.load()` other than `np.load(...,
    allow_pickle=False)`, `trust_remote_code`, or `shell=True`."""
    problems: list[str] = []
    if "trust_remote_code" in source:
        problems.append("trust_remote_code")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            problems += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in PICKLE_LIKE]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in PICKLE_LIKE:
            problems.append(f"from {node.module}")
        elif isinstance(node, ast.ImportFrom) and any(a.name in LOADER_CALLS for a in node.names):
            problems.append(f"from {node.module} import a loader")
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            short = name.rsplit(".", 1)[-1]
            keywords = {k.arg: k.value for k in node.keywords}
            if short in LOADER_CALLS and name not in ALLOWED_LOADS:
                problems.append(f"call {name}")
            if short == "load":
                flag = keywords.get("allow_pickle")
                if not (name == "np.load" and isinstance(flag, ast.Constant) and flag.value is False):
                    problems.append(f"call {name}")
            shell = keywords.get("shell")
            if isinstance(shell, ast.Constant) and shell.value is True:
                problems.append("shell=True")
    return problems


@pytest.mark.parametrize(
    "bad",
    [
        "import pickle\n",
        "from joblib import load\n",
        "import cloudpickle as c\n",
        "import importlib\nimportlib.import_module(name)\n",
        "__import__(name)\n",
        "ep.load()\n",
        "np.load(p)\n",
        "np.load(p, allow_pickle=True)\n",
        "pickle.loads(b)\n",
        "subprocess.run(cmd, shell=True)\n",
        "f(trust_remote_code=True)\n",
        "import runpy\n",
        "exec(code)\n",
    ],
)
def test_the_scan_sees_pickle_and_loaders(bad: str) -> None:
    assert scan(bad), bad


def test_the_host_uses_no_pickle_joblib_or_module_names() -> None:
    assert HOST_SOURCES, "the plugin package has sources"
    for path in HOST_SOURCES:
        assert scan(path.read_text(encoding="utf-8")) == [], path.name
    # the process is started with the isolated flag on a fixed argv, never through a shell
    host = (ROOT / "src/mlops_factory/plugins/host.py").read_text(encoding="utf-8")
    assert host_module.PYTHON_FLAGS == ("-I", "-S", "-B")
    assert "*PYTHON_FLAGS," in host and "Popen(" in host
