"""The human-held Hugging Face allow-list and its gates (D05, ADR-0087 decisions 1, 2 and 4).

The list lives at `contracts/hf/allow-list.yaml` (a protected path). A person adds the entries; an agent never
does, and nothing here registers a repo. Format (`factory.hf-allow-list/v1`, YAML read with `safe_load`,
every field required unless a default is shown, no other field allowed):

    schema_version: factory.hf-allow-list/v1
    allowed_licenses: []              # SPDX ids a person allows; empty (the default) lets nothing pass
    entries:
      - id: my-dataset                # `factory fetch --asset hf:my-dataset`
        kind: dataset                 # dataset | model
        repo: owner/name
        commit: "<40 lowercase hex>"  # a commit SHA; a branch or a tag is refused
        files:                        # only these are fetched, each pinned by size and SHA-256
          - {name: data/train.parquet, size: 12345, sha256: "sha256:<64 hex>"}
        license: apache-2.0           # as the person read it; the SPDX id
        purpose: "why it may be used (dev evaluation by quick)"
        personal_data: "no"           # "no" | "yes" | "unknown"
        personal_data_accepted_by: null   # a person's name; required unless personal_data is "no"
        gated: false                  # a gated or private repo is refused (no token is ever sent)
        approver: "<the person>"
        date: "2026-12-13"            # quoted: an unquoted YAML date is refused

A missing list file admits nothing. A list that does not parse or validate is an error, not an empty list, so
that a broken edit is noticed. YAML anchors and aliases are refused.

The gates (`check_entry`) are applied when an entry is fetched: the license (none, `other`, unknown,
non-commercial, or not in `allowed_licenses`), personal data, the file names and kinds (a dataset is Parquet
or CSV; a model is safetensors, a config and a tokenizer; never pickle, `*.py`, `.bin`, `.pt`, `.joblib`)
and the size caps. A license shown by the hub is not a check of the rights to the training data; a person
confirms that.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from mlops_factory.data.fetch import FetchRefused

ALLOW_LIST_SCHEMA = "factory.hf-allow-list/v1"
ALLOW_LIST_PATH = PurePosixPath("contracts/hf/allow-list.yaml")
MAX_ALLOW_LIST_BYTES = 256 * 1024
MAX_ALLOW_LIST_EVENTS = 50_000

# per-file and per-entry caps (bytes); the listed size is also the download cap of that file
MAX_FILE_BYTES: dict[str, int] = {"dataset": 512 * 1024 * 1024, "model": 2 * 1024 * 1024 * 1024}
MAX_ENTRY_BYTES = 4 * 1024 * 1024 * 1024
MAX_FILES = 64
MAX_JSON_SCAN_BYTES = (
    8 * 1024 * 1024
)  # a config or tokenizer larger than this is not scanned, so it is refused

# written by the import into every published tree; an entry may not list a file of the same name
PROVENANCE_FILE = "provenance.json"
MANIFEST_FILE = "manifest.json"
RESERVED_NAMES = (PROVENANCE_FILE, MANIFEST_FILE)

Kind = Literal["dataset", "model"]

_Text = Annotated[str, StringConstraints(min_length=1, max_length=500)]
_Date = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
_Id = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
_Repo = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
]
_Sha = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{40}$"),
]
_Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
_Spdx = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9.+\-]{0,63}$")]

COMMIT_HEX = re.compile(
    r"[0-9a-f]{40}"
)  # always used with fullmatch: `$` would let a trailing newline through


class HfRefused(FetchRefused):
    """A request or an entry the Hugging Face import does not permit. `code` names the rule that refused it;
    nothing was published."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class HfFile(_Strict):
    name: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    size: Annotated[int, Field(gt=0)]
    sha256: _Digest


class HfEntry(_Strict):
    id: _Id
    kind: Kind
    repo: _Repo
    commit: _Sha
    files: Annotated[tuple[HfFile, ...], Field(min_length=1, max_length=1000)]
    license: _Spdx
    purpose: _Text
    personal_data: Literal["no", "yes", "unknown"]
    personal_data_accepted_by: _Text | None = None
    gated: bool = False
    approver: _Text
    date: _Date

    @model_validator(mode="after")
    def _unique_files(self) -> HfEntry:
        names = [f.name for f in self.files]
        if len(names) != len(set(names)):
            raise ValueError("a file is listed twice")
        return self


class HfAllowList(_Strict):
    schema_version: Literal["factory.hf-allow-list/v1"] = "factory.hf-allow-list/v1"
    allowed_licenses: Annotated[tuple[_Spdx, ...], Field(max_length=200)] = ()
    entries: Annotated[tuple[HfEntry, ...], Field(max_length=1000)] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> HfAllowList:
        ids = [e.id for e in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("an id is listed twice")
        return self

    def entry(self, entry_id: str) -> HfEntry | None:
        for e in self.entries:
            if e.id == entry_id:
                return e
        return None


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a duplicate key and a merge key (`<<:`), so that what a person reads is what
    is loaded: PyYAML would otherwise keep the last of two equal keys silently."""

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise yaml.YAMLError("merge keys are not allowed")
        super().flatten_mapping(node)

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
            seen: set[Any] = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=True)
                try:
                    duplicate = key in seen
                except TypeError as exc:
                    raise yaml.YAMLError("an unhashable mapping key") from exc
                if duplicate:
                    raise yaml.YAMLError("a key is listed twice")
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _refuse_aliases(text: str) -> None:
    for count, event in enumerate(yaml.parse(text, Loader=yaml.SafeLoader), start=1):
        if count > MAX_ALLOW_LIST_EVENTS:
            raise HfRefused("allow_list_invalid", "the allow-list is too large")
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
            raise HfRefused("allow_list_invalid", "YAML anchors and aliases are not allowed")


def parse_allow_list(text: str) -> HfAllowList:
    """Parse and validate. An empty document, a null `entries` or `allowed_licenses`, a duplicate key, a merge
    key, an anchor or an alias is an error, never an empty list (a broken edit is noticed). A missing key
    takes its default (nothing allowed); `load_allow_list` treats a missing file as the empty list."""
    try:
        _refuse_aliases(text)
        raw = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a SafeLoader subclass
    except (yaml.YAMLError, RecursionError) as exc:
        raise HfRefused("allow_list_invalid", "the allow-list does not parse as YAML") from exc
    if not isinstance(raw, dict):
        raise HfRefused("allow_list_invalid", "the allow-list is empty or not a mapping")
    for key in ("entries", "allowed_licenses"):
        if key in raw and raw[key] is None:
            raise HfRefused("allow_list_invalid", f"`{key}` is null: write `{key}: []` for none")
    try:
        return HfAllowList.model_validate_json(json.dumps(raw, allow_nan=False))
    except RecursionError as exc:
        raise HfRefused("allow_list_invalid", "the allow-list is nested too deeply") from exc
    except (TypeError, ValueError) as exc:  # ValidationError is a ValueError; TypeError: a YAML date
        if isinstance(exc, ValidationError):
            # field paths only: a message may carry a value, and a value is not echoed
            fields = sorted({".".join(str(p) for p in err["loc"]) for err in exc.errors()})
            hint = ""
            if any(f.endswith("commit") for f in fields):
                hint = " (a commit must be a full 40-hex SHA: a branch or a tag is refused)"
        else:
            fields = ["<a value that is not JSON data, e.g. an unquoted date>"]
            hint = ""
        raise HfRefused("allow_list_invalid", f"the allow-list has invalid fields {fields}{hint}") from exc


def load_allow_list(path: Path) -> HfAllowList:
    """Read the allow-list file; a missing file is the empty list (nothing is admitted)."""
    if not path.exists():
        return HfAllowList()
    if not path.is_file() or path.is_symlink():
        raise HfRefused("allow_list_invalid", "the allow-list is not a regular file")
    if path.stat().st_size > MAX_ALLOW_LIST_BYTES:
        raise HfRefused("allow_list_invalid", "the allow-list is too large")
    with path.open("rb") as fh:
        data = fh.read(MAX_ALLOW_LIST_BYTES + 1)  # the file may grow after the check above
    if len(data) > MAX_ALLOW_LIST_BYTES:
        raise HfRefused("allow_list_invalid", "the allow-list is too large")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HfRefused("allow_list_invalid", "the allow-list is not UTF-8") from exc
    return parse_allow_list(text)


# ---- the gates -----

_NO_LICENSE = frozenset({"", "none", "other", "unknown", "unlicense-missing", "no-license", "noassertion"})
_NON_COMMERCIAL = re.compile(r"(^|[-_.])(nc|noncommercial|non-commercial)([-_.]|$)|non-?commercial", re.I)
_GATED_MARKERS = re.compile(
    r"gated|research-only|research_only|agreement|proprietary|custom|llama|gemma", re.I
)


def license_verdict(license_id: str, allowed: tuple[str, ...]) -> str | None:
    """None when the license passes; else the reason. A license passes only if a person put it in
    `allowed_licenses` AND it is not one of the always-refused kinds (none, `other`, unknown, non-commercial,
    gated or custom terms): putting such an id in the allowed set does not admit it."""
    lic = license_id.strip().lower()
    if lic in _NO_LICENSE:
        return f"license {license_id!r} states no usable terms"
    if _NON_COMMERCIAL.search(lic):
        return f"license {license_id!r} is non-commercial"
    if _GATED_MARKERS.search(lic):
        return f"license {license_id!r} carries gated or custom terms"
    if lic not in {a.strip().lower() for a in allowed}:
        return (
            f"license {license_id!r} is not in the allowed licenses "
            "(a person decides the set; empty admits nothing)"
        )
    return None


_FORBIDDEN_SUFFIXES = (
    ".pkl",
    ".pickle",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".joblib",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".onnx",
    ".gguf",
    ".msgpack",
    ".py",
    ".pyc",
    ".pyd",
    ".so",
    ".dylib",
    ".dll",
    ".sh",
    ".zip",
    ".tar",
    ".gz",
)
_DATASET_SUFFIXES = (".parquet", ".csv")
_MODEL_JSON_NAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "preprocessor_config.json",
        "modules.json",
        "sentence_bert_config.json",
        "config_sentence_transformers.json",
        "model.safetensors.index.json",
    }
)
_MODEL_OTHER_NAMES = frozenset({"vocab.txt", "merges.txt", "tokenizer.model", "spiece.model"})
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")  # fullmatch


def check_file_name(kind: str, name: str) -> str | None:
    """None when `name` is a file this kind may carry; else the reason (the name is not echoed when it is
    unsafe). Datasets: Parquet or CSV. Models: safetensors, a config and a tokenizer."""
    parts = name.split("/")
    if (
        not name
        or name.startswith("/")
        or "\\" in name
        or len(parts) > 3
        or any(p in ("", ".", "..") or not _SEGMENT.fullmatch(p) for p in parts)
    ):
        return "an unsafe file name (absolute, traversal, or characters outside the plain set)"
    lower = parts[-1].lower()
    if lower.endswith(_FORBIDDEN_SUFFIXES):
        return f"{PurePosixPath(lower).suffix or lower} files are refused (pickle, code or archive formats)"
    if kind == "dataset":
        if not lower.endswith(_DATASET_SUFFIXES):
            return "a dataset file must be Parquet or CSV"
        return None
    if lower.endswith(".safetensors") or lower in _MODEL_JSON_NAMES or lower in _MODEL_OTHER_NAMES:
        return None
    return "a model file must be safetensors, a config or a tokenizer file"


def check_entry(entry: HfEntry, allowed_licenses: tuple[str, ...]) -> None:
    """Refuse an entry that breaks a gate; returns None when it may be fetched. Raised before any request."""
    if entry.gated:
        raise HfRefused("gated", f"{entry.id}: a gated or private repo is refused (no token is ever sent)")
    reason = license_verdict(entry.license, allowed_licenses)
    if reason is not None:
        raise HfRefused("license", f"{entry.id}: {reason}")
    if entry.personal_data != "no" and not entry.personal_data_accepted_by:
        raise HfRefused(
            "personal_data",
            f"{entry.id}: personal_data is {entry.personal_data!r}; a person must record "
            "personal_data_accepted_by, or the entry is refused",
        )
    if len(entry.files) > MAX_FILES:
        raise HfRefused("file_too_large", f"{entry.id}: more than {MAX_FILES} files")
    total = 0
    seen: set[str] = set(RESERVED_NAMES)
    for f in entry.files:
        why = check_file_name(entry.kind, f.name)
        if why is not None:
            raise HfRefused("file_kind", f"{entry.id}: {why}")
        folded = f.name.casefold()
        if folded in seen:
            # two names that differ only in case are one file on a default macOS volume; the factory's own
            # provenance and manifest names are reserved
            raise HfRefused("file_collision", f"{entry.id}: two listed files collide or use a reserved name")
        seen.add(folded)
        if f.name.lower().endswith(".json") and f.size > MAX_JSON_SCAN_BYTES:
            raise HfRefused(
                "file_too_large",
                f"{entry.id}: a JSON file over {MAX_JSON_SCAN_BYTES} bytes cannot be checked for remote code",
            )
        if f.size > MAX_FILE_BYTES[entry.kind]:
            raise HfRefused(
                "file_too_large",
                f"{entry.id}: {f.name} is {f.size} bytes, over the {MAX_FILE_BYTES[entry.kind]} byte cap",
            )
        total += f.size
    if total > MAX_ENTRY_BYTES:
        raise HfRefused("file_too_large", f"{entry.id}: {total} bytes in all, over the {MAX_ENTRY_BYTES} cap")
