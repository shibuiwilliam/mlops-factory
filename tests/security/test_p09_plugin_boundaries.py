"""P09-S1 (design 19 §4, ADR-0079): a plugin that is not on the human-held allow-list, whose distribution
digest differs (one byte changed), whose manifest is broken, has an extra field, is oversized, or asks for
network, pickle or a secret environment variable is refused BEFORE anything of it is imported or executed.

Every plugin built here carries a canary: its package `__init__.py` and its entry file both write a canary
file at module level, so an import or an execution of any of its code leaves the file behind. Each refusal
asserts the refusal code, that the canary does not exist and that the module is not in `sys.modules`.
Entry points are simulated with a `*.dist-info` directory on a temporary path (`pyproject.toml` declares no
real entry point); discovery must find them from metadata only, so `EntryPoint.load` is made to fail.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.plugins import (
    ALLOW_LIST_PATH,
    AdmittedPlugin,
    AllowEntry,
    AllowList,
    PluginHost,
    PluginRefused,
    digest_plugin_root,
    discover,
    load_allow_list,
    parse_allow_list,
)
from mlops_factory.plugins.manifest import MAX_MANIFEST_BYTES

ROOT = Path(__file__).resolve().parents[2]
PKG = "p09_canary_plugin"


def _canary_code(canary: Path) -> str:
    return f"from pathlib import Path\nPath({str(canary)!r}).write_text('executed')\n"


def _manifest(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "factory.plugin-manifest/v1",
        "id": "canary-plugin",
        "version": "1.0.0",
        "api_version": 1,
        "kind": "backend",
        "problems": ["regression"],
        "formats": ["json"],
        "device": "cpu",
        "network": False,
        "deterministic": True,
        "isolation": {"process": "separate", "max_seconds": 10, "max_output_bytes": 4096, "env": []},
        "entry": "run.py",
    }
    base.update(overrides)
    return base


def build_plugin(root: Path, canary: Path, **overrides: Any) -> str:
    """A plugin package whose every file would write the canary when imported or executed; returns the
    distribution digest (written into its JSON manifest)."""
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_canary_code(canary), encoding="utf-8")
    (root / "run.py").write_text(_canary_code(canary), encoding="utf-8")
    manifest = _manifest(**overrides)
    (root / "factory-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = digest_plugin_root(root)
    manifest["distribution_digest"] = digest
    (root / "factory-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return digest


def allow(plugin_id: str, digest: str) -> AllowList:
    return AllowList(
        plugins=(
            AllowEntry(
                id=plugin_id,
                distribution_digest=digest,
                approved_by="test human",
                approved_on="2026-12-03",
                reason="P09 security test",
            ),
        )
    )


@pytest.fixture
def canary(tmp_path: Path) -> Path:
    return tmp_path / "canary.txt"


@pytest.fixture(autouse=True)
def _no_entry_point_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(self: metadata.EntryPoint) -> Any:
        raise AssertionError(f"EntryPoint.load called for {self.name}")

    monkeypatch.setattr(metadata.EntryPoint, "load", _refuse)


def assert_nothing_ran(canary: Path) -> None:
    assert not canary.exists(), "plugin code was imported or executed"
    assert PKG not in sys.modules and "run" not in sys.modules


def refused(fn: Callable[[], object], code: str, canary: Path) -> PluginRefused:
    with pytest.raises(PluginRefused) as info:
        fn()
    assert info.value.code == code, info.value
    assert_nothing_ran(canary)
    return info.value


def test_the_canary_is_sensitive(tmp_path: Path, canary: Path) -> None:
    """Running the plugin's entry file does write the canary (so its absence proves nothing ran)."""
    root = tmp_path / PKG
    build_plugin(root, canary)
    subprocess.run([sys.executable, "-I", str(root / "run.py")], check=True)
    assert canary.read_text() == "executed"


# ------------------------------------------------------------------ the allow-list


def test_a_plugin_not_on_the_allow_list_is_refused(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    refused(lambda: PluginHost(AllowList()).admit(root), "not_allowed", canary)
    # another id with the same digest does not admit it either
    refused(lambda: PluginHost(allow("other-plugin", digest)).admit(root), "not_allowed", canary)


# The entries of the real list, each a human decision (id -> approved digest). P09 started it empty; the
# requester approved torch-tabular on 2026-12-05 (M16 V06, ADR-0083). A new entry is a new human decision and
# is recorded here too, so an entry added without one fails this test.
HUMAN_APPROVED = {
    "torch-tabular": "sha256:1f5d84fd7e0bffebf9a0d0a3081accfadebcd3007399887d88cd95ba068950b7",
}


def test_the_real_allow_list_is_human_held_and_admits_nothing_by_default() -> None:
    listed = load_allow_list(ROOT / ALLOW_LIST_PATH)
    assert {e.id: e.distribution_digest for e in listed.plugins} == HUMAN_APPROVED
    toy = ROOT / "plugins" / "toy"
    with pytest.raises(PluginRefused) as info:
        PluginHost(listed).admit(toy)
    assert info.value.code == "not_allowed"


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("schema_version: factory.plugin-allow-list/v1\nplugins:\n  - id: x\n", "missing fields"),
        (
            "plugins:\n  - {id: toy-mean, distribution_digest: 'sha256:" + "0" * 64 + "', approved_by: h,"
            " approved_on: 2026-12-03, reason: r}\n",
            "an unquoted YAML date",
        ),
        (
            "plugins:\n"
            + "".join(
                "  - {id: toy-mean, distribution_digest: 'sha256:" + "0" * 64 + "', approved_by: h,"
                " approved_on: '2026-12-03', reason: r}\n"
                for _ in range(2)
            ),
            "an id listed twice",
        ),
        (
            "plugins:\n  - {id: toy-mean, distribution_digest: 'sha256:" + "0" * 64 + "', approved_by: h,"
            " approved_on: '2026-12-03', reason: r, trusted: true}\n",
            "an extra field",
        ),
        ("plugins: [unclosed\n", "broken YAML"),
        ("schema_version: factory.plugin-allow-list/v2\nplugins: []\n", "another schema"),
    ],
)
def test_a_broken_allow_list_is_an_error_not_an_empty_list(text: str, why: str) -> None:
    with pytest.raises(PluginRefused) as info:
        parse_allow_list(text)
    assert info.value.code == "allow_list_invalid", why


# ------------------------------------------------------------------ the digest


def test_one_changed_byte_in_a_file_is_a_digest_mismatch(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    host = PluginHost(allow("canary-plugin", digest))
    entry = root / "run.py"
    data = bytearray(entry.read_bytes())
    data[-2] ^= 0x01  # one byte of the code
    entry.write_bytes(bytes(data))
    refused(lambda: host.admit(root), "digest_mismatch", canary)


def test_an_added_file_or_a_changed_manifest_field_is_a_digest_mismatch(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    host = PluginHost(allow("canary-plugin", digest))
    (root / "sitecustomize.py").write_text(_canary_code(canary), encoding="utf-8")
    refused(lambda: host.admit(root), "digest_mismatch", canary)
    (root / "sitecustomize.py").unlink()
    # the manifest's own fields are covered: a longer time limit is another distribution
    manifest = json.loads((root / "factory-plugin.json").read_text())
    manifest["isolation"]["max_seconds"] = 11
    (root / "factory-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    refused(lambda: host.admit(root), "digest_mismatch", canary)


def test_a_listed_digest_different_from_the_manifest_is_refused(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    build_plugin(root, canary)
    refused(
        lambda: PluginHost(allow("canary-plugin", "sha256:" + "1" * 64)).admit(root),
        "digest_mismatch",
        canary,
    )


def test_a_symlink_in_the_distribution_is_refused(tmp_path: Path, canary: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text(_canary_code(canary), encoding="utf-8")
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    (root / "linked.py").symlink_to(outside)
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "distribution_invalid", canary)


# ------------------------------------------------------------------ the manifest


def _write_manifest(root: Path, text: str, name: str = "factory-plugin.json") -> None:
    for old in ("factory-plugin.json", "factory-plugin.toml"):
        (root / old).unlink(missing_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def _listed(root: Path, canary: Path) -> PluginHost:
    return PluginHost(allow("canary-plugin", build_plugin(root, canary)))


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ('{"schema_version": "factory.plugin-manifest/v1", "id": ', "factory-plugin.json"),  # truncated JSON
        ('{"id": "a", "id": "b"}', "factory-plugin.json"),  # duplicate key
        ("id = \n", "factory-plugin.toml"),  # broken TOML
        ("[1, 2]", "factory-plugin.json"),  # not a table
        ("\xff\xfe", "factory-plugin.json"),  # not UTF-8 once written as latin-1 below
    ],
)
def test_a_manifest_that_does_not_parse_is_refused(
    tmp_path: Path, canary: Path, text: str, name: str
) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    (root / "factory-plugin.json").unlink()
    (root / name).write_bytes(text.encode("latin-1") if text.startswith("\xff") else text.encode())
    refused(lambda: host.admit(root), "manifest_invalid", canary)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"trust_remote_code": True}, "an extra field"),
        ({"module": "os"}, "an extra field naming a module"),
        ({"network": "false"}, "a string for a boolean (strict)"),
        ({"api_version": "1"}, "a string for an integer (strict)"),
        ({"kind": "loader"}, "an unknown kind"),
        ({"device": "cuda"}, "an unknown device"),
        ({"id": "../etc"}, "an id that is not a name"),
        ({"version": "1.0"}, "a version that is not x.y.z"),
        ({"problems": []}, "no problem"),
        (
            {"isolation": {"process": "shared", "max_seconds": 10, "max_output_bytes": 1}},
            "no separate process",
        ),
        ({"isolation": {"process": "separate", "max_seconds": 0, "max_output_bytes": 1}}, "no time limit"),
        ({"isolation": {"process": "separate", "max_seconds": 1, "max_output_bytes": 1, "net": 1}}, "extra"),
        ({"entry": "run.sh"}, "an entry that is not a Python file"),
        ({"distribution_digest": "md5:abc"}, "a digest that is not sha256"),
    ],
)
def test_an_invalid_or_extra_field_manifest_is_refused(
    tmp_path: Path, canary: Path, change: dict[str, Any], why: str
) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    manifest = json.loads((root / "factory-plugin.json").read_text())
    manifest.update(change)
    _write_manifest(root, json.dumps(manifest))
    refused(lambda: host.admit(root), "manifest_invalid", canary)


def test_a_missing_field_and_a_toml_date_are_refused(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    manifest = json.loads((root / "factory-plugin.json").read_text())
    del manifest["network"]
    _write_manifest(root, json.dumps(manifest))
    refused(lambda: host.admit(root), "manifest_invalid", canary)
    toml = (
        (ROOT / "plugins/toy/factory-plugin.toml")
        .read_text()
        .replace('version = "0.1.0"', "version = 2026-12-03")
    )
    assert "version = 2026-12-03" in toml  # a TOML date, which is not JSON data
    _write_manifest(root, toml, "factory-plugin.toml")
    refused(lambda: host.admit(root), "manifest_invalid", canary)


def test_an_oversized_missing_doubled_or_linked_manifest_is_refused(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    text = (root / "factory-plugin.json").read_text()
    _write_manifest(root, text[:-1] + ', "x": "' + "a" * MAX_MANIFEST_BYTES + '"}')
    refused(lambda: host.admit(root), "manifest_too_large", canary)
    (root / "factory-plugin.json").unlink()
    refused(lambda: host.admit(root), "manifest_missing", canary)
    (root / "factory-plugin.json").write_text(text, encoding="utf-8")
    (root / "factory-plugin.toml").write_text("", encoding="utf-8")
    refused(lambda: host.admit(root), "manifest_invalid", canary)
    (root / "factory-plugin.toml").unlink()
    (root / "factory-plugin.json").rename(tmp_path / "real.json")
    (root / "factory-plugin.json").symlink_to(tmp_path / "real.json")
    refused(lambda: host.admit(root), "manifest_invalid", canary)


@pytest.mark.parametrize("fmt", ["pickle", "joblib", "pkl", "cloudpickle"])
def test_a_manifest_asking_for_pickle_is_refused_even_when_listed(
    tmp_path: Path, canary: Path, fmt: str
) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    manifest = json.loads((root / "factory-plugin.json").read_text())
    manifest["formats"] = ["json", fmt]
    _write_manifest(root, json.dumps(manifest))
    refused(lambda: host.admit(root), "forbidden_format", canary)


def test_a_manifest_asking_for_network_is_refused_even_when_listed(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary, network=True)  # the listed digest matches: only the network refuses
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "network_required", canary)


@pytest.mark.parametrize("key", ["ANTHROPIC_API_KEY", "PYTHONPATH", "AWS_SECRET_ACCESS_KEY", "HOME"])
def test_a_manifest_asking_for_a_secret_or_python_variable_is_refused(
    tmp_path: Path, canary: Path, key: str
) -> None:
    root = tmp_path / PKG
    isolation = {"process": "separate", "max_seconds": 10, "max_output_bytes": 4096, "env": [key]}
    digest = build_plugin(root, canary, isolation=isolation)
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "env_not_allowed", canary)


def test_an_unsupported_api_version_or_an_entry_outside_the_root_is_refused(
    tmp_path: Path, canary: Path
) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary, api_version=2)
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "api_version_unsupported", canary)
    for entry, code in (("a/../run.py", "entry_invalid"), ("missing.py", "entry_invalid")):
        other = tmp_path / f"p{len(entry)}" / PKG
        other.parent.mkdir()
        if entry == "missing.py":
            digest = build_plugin(other, canary, entry=entry)
            refused(lambda r=other, d=digest: PluginHost(allow("canary-plugin", d)).admit(r), code, canary)
        else:
            other.mkdir()
            (other / "run.py").write_text(_canary_code(canary))
            (other / "factory-plugin.json").write_text(json.dumps(_manifest(entry=entry)))
            with pytest.raises(PluginRefused) as info:
                digest_plugin_root(other)
            assert info.value.code == code
            assert_nothing_ran(canary)


def test_an_admitted_plugin_is_refused_for_acceptance(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    admitted = host.admit(root)  # admission itself executes nothing
    assert_nothing_ran(canary)
    for stage in ("acceptance", "holdout", "serving"):
        refused(
            lambda s=stage: host.run(admitted, {}, work_dir=tmp_path / f"w-{s}", stage=s),
            "stage_not_allowed",
            canary,
        )
        assert not (tmp_path / f"w-{stage}").exists()


# ------------------------------------------------------------------ entry points


def _site_with_entry_point(
    tmp_path: Path,
    canary: Path,
    value: str,
    name: str = "canary-plugin",
    *,
    record: list[str] | None = None,
) -> Path:
    site = tmp_path / "site"
    site.mkdir()
    build_plugin(site / PKG, canary)
    info = site / "p09_canary_plugin-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: p09-canary-plugin\nVersion: 1.0.0\n")
    (info / "entry_points.txt").write_text(
        f"[mlops_factory.plugins]\n{name} = {value}\n\n[other]\nx = os:sep\n"
    )
    listed = (
        [f"{PKG}/__init__.py", f"{PKG}/run.py", f"{PKG}/factory-plugin.json"] if record is None else record
    )
    if listed:
        (info / "RECORD").write_text("".join(f"{p},,\n" for p in listed))
    return site


def test_an_entry_point_whose_module_runs_code_on_import_is_found_but_never_imported(
    tmp_path: Path, canary: Path
) -> None:
    site = _site_with_entry_point(tmp_path, canary, f"{PKG}:plugin")
    found = discover([str(site)])
    assert [(f.name, f.distribution) for f in found] == [("canary-plugin", "p09-canary-plugin")]
    assert found[0].root == site / PKG and found[0].problem is None
    assert_nothing_ran(canary)
    refused(lambda: PluginHost(AllowList()).admit_discovered(found[0]), "not_allowed", canary)
    # listed with the right digest but one byte changed afterwards
    digest = digest_plugin_root(site / PKG)
    host = PluginHost(allow("canary-plugin", digest))
    (site / PKG / "__init__.py").write_bytes((site / PKG / "__init__.py").read_bytes() + b"\n")
    refused(lambda: host.admit_discovered(found[0]), "digest_mismatch", canary)


def test_an_entry_point_name_must_be_the_manifest_id(tmp_path: Path, canary: Path) -> None:
    site = _site_with_entry_point(tmp_path, canary, PKG, name="another-id")
    (found,) = discover([str(site)])
    host = PluginHost(allow("canary-plugin", digest_plugin_root(site / PKG)))
    refused(lambda: host.admit_discovered(found), "id_mismatch", canary)


@pytest.mark.parametrize("value", ["p09_canary_plugin.run", "os", "__import__('os').system('x')", "../x"])
def test_an_entry_point_that_names_no_package_directory_is_refused(
    tmp_path: Path, canary: Path, value: str
) -> None:
    site = _site_with_entry_point(tmp_path, canary, value)
    (found,) = discover([str(site)])
    assert found.root is None and found.problem
    refused(lambda: PluginHost(AllowList()).admit_discovered(found), "distribution_invalid", canary)


# ------------------------------------------------------------------ review fixes (regressions)


@pytest.mark.parametrize(
    ("record", "problem"),
    [
        ([f"{PKG}/__init__.py", "p09_canary.pth"], ".pth"),
        ([], "no RECORD"),
    ],
    ids=["pth", "no-record"],
)
def test_a_distribution_that_installs_a_pth_or_lists_no_files_is_refused(
    tmp_path: Path, canary: Path, record: list[str], problem: str
) -> None:
    """A .pth in a site directory runs at every interpreter start (also under -I)."""
    site = _site_with_entry_point(tmp_path, canary, PKG, record=record)
    (site / "p09_canary.pth").write_text(f"import os; open({str(canary)!r}, 'w')\n")
    (found,) = discover([str(site)])
    assert found.root is None and found.problem is not None and problem in found.problem
    host = PluginHost(allow("canary-plugin", digest_plugin_root(site / PKG)))
    refused(lambda: host.admit_discovered(found), "distribution_invalid", canary)


def test_discovery_needs_an_explicit_location_off_the_host_path() -> None:
    site_packages = next(p for p in sys.path if p.endswith("site-packages"))
    for paths in ([site_packages], []):
        with pytest.raises(PluginRefused) as info:
            discover(paths)
        assert info.value.code == "location_invalid"
    with pytest.raises(TypeError):
        discover()  # type: ignore[call-arg]  # no default: the host's sys.path is never searched


def test_a_pth_file_in_the_plugin_root_is_refused(tmp_path: Path, canary: Path) -> None:
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    (root / "hook.pth").write_text(f"import os; open({str(canary)!r}, 'w')\n")
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "distribution_invalid", canary)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("factory-plugin.toml", "x = " + "[" * 30_000 + "]" * 30_000 + "\n"),
        ("factory-plugin.json", "[" * 30_000 + "]" * 30_000),
    ],
    ids=["toml", "json"],
)
def test_a_deeply_nested_manifest_is_refused(tmp_path: Path, canary: Path, name: str, text: str) -> None:
    root = tmp_path / PKG
    host = _listed(root, canary)
    _write_manifest(root, text, name)
    refused(lambda: host.admit(root), "manifest_invalid", canary)


@pytest.mark.parametrize(
    "text",
    [
        "a: &x [1, 2]\nb: *x\nplugins: []\n",
        "plugins: &p []\n",
        "x: " + "[" * 5000 + "]" * 5000 + "\nplugins: []\n",
    ],
    ids=["alias", "anchor", "deep"],
)
def test_yaml_anchors_aliases_and_deep_nesting_in_the_allow_list_are_refused(text: str) -> None:
    with pytest.raises(PluginRefused) as info:
        parse_allow_list(text)
    assert info.value.code == "allow_list_invalid"


def test_distribution_names_equal_under_casefold_or_nfc_are_refused(
    tmp_path: Path, canary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a case- and normalisation-insensitive volume two such names are one file, so the digest would not
    describe what runs. The volume here may be insensitive, so the listing is substituted."""
    from mlops_factory.plugins import manifest as manifest_module

    assert manifest_module.colliding_names(["run.py", "Run.py", "é.py", "é.py", "x.py"]) == [
        "Run.py",
        "é.py",
    ]
    root = tmp_path / PKG
    digest = build_plugin(root, canary)
    real_walk = manifest_module.os.walk

    def walk(top: Any, **kwargs: Any) -> Any:
        for current, dirs, files in real_walk(top, **kwargs):
            yield current, dirs, [*files, "RUN.py"] if "run.py" in files else files

    monkeypatch.setattr(manifest_module.os, "walk", walk)
    refused(lambda: PluginHost(allow("canary-plugin", digest)).admit(root), "distribution_invalid", canary)


def test_run_does_not_trust_a_replaced_admitted_plugin(tmp_path: Path, canary: Path) -> None:
    """`dataclasses.replace` can swap the bytes or the digest of an AdmittedPlugin: run recomputes the
    digest of what it would stage and compares it with the allow-list."""
    import dataclasses

    from mlops_factory.plugins.manifest import Distribution, distribution_digest

    root = tmp_path / PKG
    host = _listed(root, canary)
    admitted = host.admit(root)
    evil = Distribution(
        root=root,
        manifest_name="factory-plugin.json",
        files=(("run.py", _canary_code(canary).encode() + b"#"),),
    )
    swapped = dataclasses.replace(admitted, distribution=evil)
    refused(lambda: host.run(swapped, {}, work_dir=tmp_path / "w1", stage="dev"), "digest_mismatch", canary)
    redigested = dataclasses.replace(swapped, digest=distribution_digest(admitted.manifest.body(), evil))
    refused(
        lambda: host.run(redigested, {}, work_dir=tmp_path / "w2", stage="dev"), "digest_mismatch", canary
    )
    network = dataclasses.replace(admitted, manifest=admitted.manifest.model_copy(update={"network": True}))
    refused(lambda: host.run(network, {}, work_dir=tmp_path / "w3", stage="dev"), "network_required", canary)
    assert not (tmp_path / "w1").exists() and not (tmp_path / "w2").exists()


def test_run_refuses_a_staged_path_that_leaves_the_plugin_root(tmp_path: Path, canary: Path) -> None:
    """Even with an allow-list entry for exactly those bytes, `..` and absolute paths are not staged."""
    from mlops_factory.plugins.manifest import Distribution, distribution_digest, parse_manifest

    root = tmp_path / PKG
    build_plugin(root, canary)
    parsed = parse_manifest(root)
    for bad in ("../escape.py", "/tmp/p09-escape.py", "a/../../escape.py"):
        files = (("run.py", (root / "run.py").read_bytes()), (bad, _canary_code(canary).encode()))
        dist = Distribution(root=root, manifest_name="factory-plugin.json", files=files)
        digest = distribution_digest(parsed.body(), dist)
        forged = AdmittedPlugin(
            manifest=parsed.model_copy(update={"distribution_digest": digest}),
            distribution=dist,
            digest=digest,
        )
        work = tmp_path / "w" / bad.replace("/", "_")
        refused(
            lambda f=forged, w=work, d=digest: PluginHost(allow("canary-plugin", d)).run(
                f, {}, work_dir=w, stage="dev"
            ),
            "distribution_invalid",
            canary,
        )
        assert not (tmp_path / "w" / "escape.py").exists() and not Path("/tmp/p09-escape.py").exists()
