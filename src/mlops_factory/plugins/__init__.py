"""Plugins: untrusted code behind a data-only manifest and a human-held allow-list (design 19 §4, ADR-0079,
P09).

- `manifest`: the manifest schema (read as TOML or JSON, never imported) and the distribution digest.
- `allowlist`: the human-held allow-list (`contracts/plugins/allow-list.yaml`, a protected path).
- `discovery`: entry points of the group `mlops_factory.plugins`, found from metadata without loading.
- `host`: admission (allow-listed id and digest) and execution in a separate `python -I -S -B` process that
  exchanges JSON, Parquet or npz files only; outputs are returned as checked bytes.
- `processes`: finding and killing every process of a run (best effort).

Until M17 a plugin is dev-only (quick) and is never used for acceptance (design 19 §4).

Inherent limits (there is no OS sandbox; the host is a process boundary and a set of checks, not a jail):

- Same user id. The plugin process runs as the operator's user: it can read and write whatever that user
  can (the user's files and keys, `.factory`, the control ledger, MLflow, other projects), open sockets,
  signal other processes of the user and start long-running work through them. The allow-list (a human's
  review of the code, pinned by its digest) is the control; the process boundary keeps the plugin out of
  the host's memory, environment and imports, not out of the user's account.
- Network: `network = false` is a declaration that the host checks (a plugin asking for network is
  refused); nothing blocks a socket of the child.
- Escaping processes: a process that leaves the plugin's session (`setsid`) is found through its parent
  links, its process group, its environment marker or its working directory and killed when the run ends;
  one that leaves between two samples, clears its environment and changes its directory survives. Outputs
  are read once after the kill and returned as bytes, so a survivor cannot change what was checked, but it
  can keep running and write elsewhere.
- `.pth` files: a `.pth` in a site directory runs at every interpreter start, also under `-I`. The child
  runs with `-S` (no `site`, so no `.pth` runs automatically). A plugin's import path is the standard
  library (`environment = "stdlib"`, the default) or, for `environment = "project"` (V06, ADR-0083), also
  the site-packages directory of the factory's own environment, which the host appends; the factory's own
  package (an editable `.pth`) is not on that path by default. This is a default, not a boundary: a plugin
  that runs `site` itself reaches every package of the user's interpreter, the factory's included (same
  user, no sandbox); the person's approval of the reviewed code on the allow-list is the control.
  Discovery reads an explicit plugin location that must not be on the host's `sys.path`, and a
  distribution that installs a `.pth` is refused. A `.pth` already in the host's
  own site-packages has run before any check: installing a plugin into the factory's environment is not
  supported.
- Disk: each file the child writes is limited (RLIMIT_FSIZE) and the working directory is polled for
  total bytes and files; between two polls the child can exceed the total by what it writes in that time.
  It can also write outside its directory (same user id).
- Parquet outputs are checked by their footer metadata (sizes, counts); column data is never decoded by the
  host, so a consumer decodes it with its own limits. npz outputs are checked by their member headers.
"""

from __future__ import annotations

from mlops_factory.plugins.allowlist import (
    ALLOW_LIST_PATH,
    ALLOW_LIST_SCHEMA,
    AllowEntry,
    AllowList,
    load_allow_list,
    parse_allow_list,
)
from mlops_factory.plugins.discovery import ENTRY_POINT_GROUP, DiscoveredPlugin, discover
from mlops_factory.plugins.errors import PluginError, PluginFailed, PluginRefused
from mlops_factory.plugins.host import (
    ENV_ALLOW_LIST,
    PLUGIN_STAGES,
    AdmittedPlugin,
    PluginHost,
    PluginOutput,
    PluginRun,
)
from mlops_factory.plugins.manifest import (
    DISTRIBUTION_SCHEMA,
    EXCHANGE_FORMATS,
    MANIFEST_NAMES,
    MANIFEST_SCHEMA,
    PLUGIN_KINDS,
    IsolationRequirements,
    ManifestBody,
    PluginManifest,
    digest_plugin_root,
    parse_manifest,
)

__all__ = [
    "ALLOW_LIST_PATH",
    "ALLOW_LIST_SCHEMA",
    "DISTRIBUTION_SCHEMA",
    "ENTRY_POINT_GROUP",
    "ENV_ALLOW_LIST",
    "EXCHANGE_FORMATS",
    "MANIFEST_NAMES",
    "MANIFEST_SCHEMA",
    "PLUGIN_KINDS",
    "PLUGIN_STAGES",
    "AdmittedPlugin",
    "AllowEntry",
    "AllowList",
    "DiscoveredPlugin",
    "IsolationRequirements",
    "ManifestBody",
    "PluginError",
    "PluginFailed",
    "PluginHost",
    "PluginManifest",
    "PluginOutput",
    "PluginRefused",
    "PluginRun",
    "digest_plugin_root",
    "discover",
    "load_allow_list",
    "parse_allow_list",
    "parse_manifest",
]
