"""Finding plugins through entry points without loading them (design 19 §4, P09).

A plugin distribution declares an entry point in the group `mlops_factory.plugins`; its name is the
plugin id and its value names the package directory that holds the manifest (`pkg.sub` or `pkg.sub:attr`).
Discovery reads the metadata of the distributions in an explicit plugin location only: it never calls
`EntryPoint.load()`, never imports the named module and never executes a file. The value is turned into a
directory with `Distribution.locate_file` and must be a real directory holding a manifest file; whether
the plugin may be loaded is decided afterwards by the host against the human-held allow-list.

The location must not be on the host's `sys.path` (in particular not the factory's own site-packages): a
`.pth` file in a site directory runs code at every interpreter start, also under `python -I`, so a plugin
installed there would already have run before any check. For the same reason a distribution whose
`RECORD` lists a `.pth` file, or that has no `RECORD` (its files cannot be listed), is reported with a
problem and refused by the host.
"""

from __future__ import annotations

import csv
import io
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from mlops_factory.plugins.errors import PluginRefused

ENTRY_POINT_GROUP = "mlops_factory.plugins"
_VALUE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(?::[A-Za-z_][A-Za-z0-9_.]*)?$")


@dataclass(frozen=True)
class DiscoveredPlugin:
    """An entry point of the plugin group, resolved to a directory without importing anything."""

    name: str  # the entry point name (must equal the manifest id)
    distribution: str  # the distribution's name, for messages
    root: Path | None  # the plugin root, or None when it must not be used
    problem: str | None  # why `root` is None


def _root_of(dist: metadata.Distribution, value: str) -> tuple[Path | None, str | None]:
    # RECORD is read as text: `Distribution.files` leaves out listed files that do not exist (3.12)
    record = dist.read_text("RECORD")
    if record is None:
        return None, "the distribution has no RECORD: its files cannot be listed"
    try:
        listed = [row[0] for row in csv.reader(io.StringIO(record)) if row]
    except csv.Error:
        return None, "the distribution's RECORD does not parse"
    if any(path.strip().lower().endswith(".pth") for path in listed):
        return None, "the distribution installs a .pth file (code run at every Python start-up)"
    match = _VALUE.match(value.strip())
    if match is None:
        return None, "the entry point value is not a dotted package name"
    located = Path(str(dist.locate_file(match.group(1).replace(".", "/"))))
    if located.is_symlink() or not located.is_dir():
        return None, "the entry point does not name a package directory"
    return located, None


def _on_host_path(location: Path) -> bool:
    resolved = location.resolve()
    for entry in sys.path:
        if not entry:
            continue
        try:
            if Path(entry).resolve() == resolved:
                return True
        except OSError:
            continue
    return False


def discover(paths: Sequence[str]) -> tuple[DiscoveredPlugin, ...]:
    """Entry points of the plugin group in the distributions of an explicit plugin location (`paths`).
    A location on the host's `sys.path` is refused (`location_invalid`)."""
    if not paths:
        raise PluginRefused("location_invalid", "name the plugin location explicitly")
    for location in paths:
        if _on_host_path(Path(location)):
            raise PluginRefused(
                "location_invalid", "the plugin location must not be on the host's sys.path (site-packages)"
            )
    found: list[DiscoveredPlugin] = []
    for dist in metadata.distributions(path=list(paths)):
        name = str(dist.metadata["Name"] or "?")
        for ep in dist.entry_points:
            if ep.group != ENTRY_POINT_GROUP:
                continue
            root, problem = _root_of(dist, ep.value)
            found.append(DiscoveredPlugin(name=ep.name, distribution=name, root=root, problem=problem))
    found.sort(key=lambda d: (d.name, d.distribution))
    return tuple(found)
