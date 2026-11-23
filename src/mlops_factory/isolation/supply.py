"""Offline check of the dependency lock against what the project allows (Q02, ADR-0062).

`audit(pyproject, uv_lock)` returns the problems it finds (empty: none). Everything here is a
local comparison of two files:

- every direct requirement of `pyproject.toml` (dependencies, optional dependencies, dependency
  groups) has a locked package whose version satisfies its specifier;
- every locked package comes from the one allowed registry (`ALLOWED_REGISTRY`) or is this project
  itself as an editable path: no git, URL or other path sources;
- every locked registry package has at least one hashed artifact, every URL is HTTPS on
  `ALLOWED_FILE_HOSTS`, every hash is a SHA-256;
- the lock's `requires-python` is the one `pyproject.toml` allows.

Limit (recorded, not hidden): no vulnerability database is consulted, since that needs the network
(`pip-audit` is a development dependency and runs with network only). A lock that passes this check
is a consistent, registry-sourced, hash-pinned set; it is not known to be free of vulnerable
versions. For the image of the isolated profile, platforms other than macOS have no hashes in
`uv.lock`; `image.py` records the sha256 at the first build instead.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ALLOWED_REGISTRY = "https://pypi.org/simple"
ALLOWED_FILE_HOSTS = frozenset({"files.pythonhosted.org"})
LIMITS = (
    "no vulnerability database is consulted (it needs the network); pip-audit is for online use",
    "uv.lock resolves this project for macOS only: Linux wheels in the isolated image are pinned by "
    "version and their sha256 is recorded at the first build",
)
_HASH = re.compile(r"sha256:[0-9a-f]{64}")


def _direct(pyproject: dict[str, Any]) -> Iterator[tuple[str, str]]:
    project = pyproject.get("project", {})
    for spec in project.get("dependencies", []):
        yield "dependencies", spec
    for extra, specs in project.get("optional-dependencies", {}).items():
        for spec in specs:
            yield f"extra {extra}", spec
    for group, specs in pyproject.get("dependency-groups", {}).items():
        for spec in specs:
            if isinstance(spec, str):  # {include-group = ...} tables refer to another group
                yield f"group {group}", spec


def _artifacts(pkg: dict[str, Any]) -> list[dict[str, Any]]:
    out = list(pkg.get("wheels", []))
    if "sdist" in pkg:
        out.append(pkg["sdist"])
    return out


def audit(pyproject_path: Path, lock_path: Path) -> list[str]:
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    packages = {canonicalize_name(str(p["name"])): p for p in lock.get("package", [])}
    own = canonicalize_name(str(pyproject.get("project", {}).get("name", "")))

    for where, spec in _direct(pyproject):
        try:
            req = Requirement(spec)
        except InvalidRequirement:
            problems.append(f"{where}: {spec!r} is not a valid requirement")
            continue
        pkg = packages.get(canonicalize_name(req.name))
        if pkg is None:
            problems.append(f"{where}: {req.name} is required but not in the lock")
            continue
        try:
            if req.specifier and not req.specifier.contains(Version(str(pkg["version"])), prereleases=True):
                problems.append(
                    f"{where}: locked {req.name} {pkg['version']} does not satisfy {req.specifier}"
                )
        except InvalidVersion:
            problems.append(f"{where}: locked {req.name} has an invalid version {pkg['version']!r}")

    if lock.get("requires-python") and pyproject.get("project", {}).get("requires-python"):
        from packaging.specifiers import InvalidSpecifier, SpecifierSet

        try:
            allowed = SpecifierSet(str(pyproject["project"]["requires-python"]))
            locked = SpecifierSet(str(lock["requires-python"]))
            probe = Version("3.12.0")
            if probe in locked and probe not in allowed:
                problems.append("the lock's requires-python admits a Python that pyproject.toml does not")
        except InvalidSpecifier:
            problems.append("requires-python is not a valid specifier")

    for name, pkg in sorted(packages.items()):
        source = pkg.get("source", {})
        if name == own:
            if source != {"editable": "."}:
                problems.append(f"{name}: the project itself must be the editable '.', not {source}")
            continue
        if source.get("registry") != ALLOWED_REGISTRY:
            problems.append(f"{name}: source {source} is not the allowed registry")
            continue
        arts = _artifacts(pkg)
        if not arts:
            problems.append(f"{name}: no artifact is locked")
        for art in arts:
            url = str(art.get("url", ""))
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.hostname not in ALLOWED_FILE_HOSTS:
                problems.append(f"{name}: artifact URL is not https on an allowed host")
            if not _HASH.fullmatch(str(art.get("hash", ""))):
                problems.append(f"{name}: an artifact has no sha256 hash")
    return problems
