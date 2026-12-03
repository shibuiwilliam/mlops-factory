"""The human-held plugin allow-list (design 19 §4, ADR-0079, P09).

The list lives at `contracts/plugins/allow-list.yaml` (a protected path; a human adds and removes entries,
an agent never does). Only a plugin whose id AND distribution digest are on the list is admitted. Format
(`factory.plugin-allow-list/v1`, YAML read with `safe_load`, validated strictly):

    schema_version: factory.plugin-allow-list/v1
    plugins:
      - id: toy-mean                # the manifest id
        distribution_digest: "sha256:<64 hex>"   # see mlops_factory.plugins.manifest
        approved_by: "<the human>"
        approved_on: "2026-12-03"   # quoted: a YAML date is refused
        reason: "why this plugin may run (dev-only, quick)"

YAML anchors and aliases are refused (no alias expansion), and so is a document of more than
MAX_ALLOW_LIST_EVENTS parser events. A missing list file admits nothing (fail closed). A list that does
not parse or validate is an error, not an empty list, so that a broken edit is noticed.
Until M17 an admitted plugin is dev-only (design 19 §4).
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from mlops_factory.plugins.errors import PluginRefused
from mlops_factory.plugins.manifest import Digest, PluginId

ALLOW_LIST_SCHEMA = "factory.plugin-allow-list/v1"
# project-relative location of the human-held list (protected path `contracts/`)
ALLOW_LIST_PATH = PurePosixPath("contracts/plugins/allow-list.yaml")
MAX_ALLOW_LIST_BYTES = 256 * 1024
MAX_ALLOW_LIST_EVENTS = 50_000

_Text = Annotated[str, StringConstraints(min_length=1, max_length=500)]
_Date = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class AllowEntry(_Strict):
    id: PluginId
    distribution_digest: Digest
    approved_by: _Text
    approved_on: _Date
    reason: _Text


class AllowList(_Strict):
    schema_version: Literal["factory.plugin-allow-list/v1"] = "factory.plugin-allow-list/v1"
    plugins: tuple[AllowEntry, ...] = Field(default=(), max_length=1000)

    @model_validator(mode="after")
    def _unique_ids(self) -> AllowList:
        ids = [e.id for e in self.plugins]
        if len(ids) != len(set(ids)):
            raise ValueError("an id is listed twice")
        return self

    def entry(self, plugin_id: str) -> AllowEntry | None:
        for e in self.plugins:
            if e.id == plugin_id:
                return e
        return None


def _refuse_aliases(text: str) -> None:
    """Walk the parser events (nothing is constructed): no anchor, no alias, a bounded number of events."""
    for count, event in enumerate(yaml.parse(text, Loader=yaml.SafeLoader), start=1):
        if count > MAX_ALLOW_LIST_EVENTS:
            raise PluginRefused("allow_list_invalid", "the allow-list is too large")
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
            raise PluginRefused("allow_list_invalid", "YAML anchors and aliases are not allowed")


def parse_allow_list(text: str) -> AllowList:
    try:
        _refuse_aliases(text)
        raw = yaml.safe_load(text)
    except (yaml.YAMLError, RecursionError) as exc:
        raise PluginRefused("allow_list_invalid", "the allow-list does not parse as YAML") from exc
    if raw is None:
        return AllowList()
    if not isinstance(raw, dict):
        raise PluginRefused("allow_list_invalid", "the allow-list is not a mapping")
    if raw.get("plugins") is None:
        raw["plugins"] = []
    try:
        return AllowList.model_validate_json(json.dumps(raw, allow_nan=False))
    except RecursionError as exc:
        raise PluginRefused("allow_list_invalid", "the allow-list is nested too deeply") from exc
    except (TypeError, ValueError) as exc:  # ValidationError is a ValueError; TypeError: a YAML date
        fields = (
            sorted({".".join(str(p) for p in err["loc"]) for err in exc.errors()})
            if isinstance(exc, ValidationError)
            else ["<a value that is not JSON data, e.g. an unquoted date>"]
        )
        raise PluginRefused("allow_list_invalid", f"the allow-list has invalid fields {fields}") from exc


def load_allow_list(path: Path) -> AllowList:
    """Read the allow-list file; a missing file is the empty list (nothing is admitted)."""
    if not path.exists():
        return AllowList()
    if not path.is_file() or path.is_symlink():
        raise PluginRefused("allow_list_invalid", "the allow-list is not a regular file")
    data = path.read_bytes()
    if len(data) > MAX_ALLOW_LIST_BYTES:
        raise PluginRefused("allow_list_invalid", "the allow-list is too large")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PluginRefused("allow_list_invalid", "the allow-list is not UTF-8") from exc
    return parse_allow_list(text)
