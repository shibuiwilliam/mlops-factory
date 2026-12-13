"""`factory quick run --asset hf:<id>`: a fetched, person-registered Hugging Face dataset as the input (D06,
ADR-0087 decision 5, design 18).

What this module does, and what it never does:

- It resolves `hf:<id>` against the human-held allow-list (`contracts/hf/allow-list.yaml`) and the tree that
  `factory fetch --asset hf:<id>` published under `.factory/data/raw/hf-<id>/`. It never fetches, never opens
  a connection, never reads a token (it imports `data.hf` only for the offline checks: the reference syntax,
  `verify_local`). Every refusal is `path_refused` (exit 1, an input that cannot be used) with a `why` that
  names the rule: `asset_not_fetched` (listed, not published), `asset_changed` (the tree is not exactly the
  entry: a changed byte, an extra file, a link, another commit or license), `asset_not_listed`, and
  `asset_<code>` for an entry that breaks a gate (`license`, `gated`, `personal_data`) or a rule of this
  command (`not_a_dataset`, `file_count`: not exactly one data file).
- Exactly one data file (Parquet or CSV): an entry that lists several is refused rather than concatenated
  (a rule that needs no guess about how the files relate).
- The provenance (`AssetProvenance`) is the entry as the person registered it: id, repo, commit, the file
  names, sizes and digests, the license, the approver and the date, plus the digest of the whole entry. It
  holds no data value and no path. It goes into the run manifest, the `started` audit event, the report, the
  summary and the tracking params. A free text of the entry (the approver) is shown only when it passes a
  conservative filter, else `<redacted>`.
- The resolution is repeated whenever the data is read again (start, and the intake step of a resume): a
  resumed run reads the same bytes or stops with `asset_changed`.

Nothing here connects to acceptance, permits, the holdout, deployment or the Registry: the run is a dev
evaluation like a `--data` run.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field, field_validator

from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.results import Part

if TYPE_CHECKING:
    from mlops_factory.paths import FactoryPaths

_DIGEST = r"^sha256:[0-9a-f]{64}$"
_TEXT_PUNCT = frozenset(" .-_,:/")
_TEXT_MAX = 120
REDACTED = "<redacted>"
_REPO_FILE = r"^[A-Za-z0-9][A-Za-z0-9_.\-/]{0,199}$"


def is_safe_text(value: str) -> bool:
    """Whether a free text of the allow-list may be shown as it is (report, summary, audit, tracking, ...).

    Only letters and numbers (any script: Unicode categories L* and N*), a plain space and `.-_,:/`; nothing
    else, so no Markdown-active character (`[]()*#!<>&|` and the quote characters), no control, format or
    line/paragraph separator character (Cc, Cf, Zl, Zp: a newline, U+0085, U+2028, U+202E ...) and no other
    space. It starts with a letter or a number (no list marker or rule), and it holds no `://`, `www.` or `@`
    (a bare address that a renderer would turn into a link). The text is shown as a plain word list: it can
    still say words, but it cannot make a link or a heading."""
    if not 1 <= len(value) <= _TEXT_MAX or not unicodedata.category(value[0]).startswith(("L", "N")):
        return False
    if not all(unicodedata.category(c)[0] in "LN" or c in _TEXT_PUNCT for c in value):
        return False
    folded = value.casefold()
    return "://" not in folded and "www." not in folded and value == value.strip()


def safe_text(value: str) -> str:
    """The text itself when `is_safe_text`, else `<redacted>` (the allow-list file keeps the original)."""
    return value if is_safe_text(value) else REDACTED


class AssetFile(Part):
    name: str = Field(pattern=_REPO_FILE)
    size: int = Field(gt=0)
    sha256: str = Field(pattern=_DIGEST)


class AssetProvenance(Part):
    """Where the data came from and under whose decision (the registered entry, not a check of the rights)."""

    asset: str = Field(pattern=r"^hf:[a-z0-9][a-z0-9_-]{0,63}$")
    kind: str = Field(pattern=r"^dataset$")
    repo: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: tuple[AssetFile, ...] = Field(min_length=1, max_length=1)
    license: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.+\-]{0,63}$")  # an SPDX-shaped id, as the entry
    approver: str = Field(min_length=1, max_length=_TEXT_MAX)
    approved_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    entry_digest: str = Field(pattern=_DIGEST)

    @field_validator("repo")
    @classmethod
    def _repo_has_no_dots_run(cls, value: str) -> str:
        if ".." in value:
            raise ValueError("a repo id has no '..'")
        return value

    @field_validator("approver")
    @classmethod
    def _approver_is_plain(cls, value: str) -> str:
        """A stored provenance (an edited manifest) cannot carry a text that `safe_text` would refuse."""
        if value != REDACTED and not is_safe_text(value):
            raise ValueError("the approver text is not plain")
        return value

    @property
    def data_sha256(self) -> str:
        """The digest the file must have: the registered one (a run's `data_sha256` equals it)."""
        return self.files[0].sha256


@dataclass(frozen=True)
class ResolvedAsset:
    """The single data file of a verified asset, and its provenance."""

    path: Path  # in `.factory/data/raw/hf-<id>/`; read only through `intake` with `asset_tree=True`
    provenance: AssetProvenance


def _refused(why: str, files: int | None = None) -> QuickError:
    """`path_refused` (exit 1) with the rule as `why` (`asset_<rule>`); the CLI shows the `why` on stderr."""
    return QuickError(Reason.path_refused, why=f"asset_{why}", files=files)


def resolve_asset(ref: str, fpaths: FactoryPaths) -> ResolvedAsset:
    """The verified data file and provenance of `hf:<id>`; offline. Refusals are exit 1 (a malformed reference
    is a usage error, exit 64, caught earlier by the request)."""
    from mlops_factory.canonical import digest_json
    from mlops_factory.data.hf import asset_dir, parse_asset_ref, verify_local
    from mlops_factory.data.hf_allowlist import ALLOW_LIST_PATH, HfRefused, check_entry, load_allow_list

    try:
        entry_id = parse_asset_ref(ref)
    except HfRefused:
        raise QuickError(Reason.invalid_argument, field="asset", why="bad_ref") from None
    try:
        allow = load_allow_list(Path(fpaths.root) / ALLOW_LIST_PATH)
    except HfRefused:
        raise _refused("allow_list_invalid") from None
    entry = allow.entry(entry_id)
    if entry is None:
        raise QuickError(Reason.path_refused, why="asset_not_listed")
    if entry.kind != "dataset":
        raise _refused("not_a_dataset")
    try:
        check_entry(entry, allow.allowed_licenses)
    except HfRefused as exc:
        raise _refused(exc.code) from None  # the code names the rule (license, gated, personal_data, ...)
    if ".." in entry.repo:
        raise _refused("repo")  # the allow-list pattern allows it; a path-like name is not shown or recorded
    if len(entry.files) != 1:
        # a rule without a guess: several files are not concatenated; a person registers one file
        raise _refused("file_count", len(entry.files))
    base = asset_dir(fpaths, entry.id)
    if not base.exists() and not base.is_symlink():
        raise QuickError(Reason.path_refused, why="asset_not_fetched")
    only_path = base / entry.files[0].name
    if only_path.is_file() and not only_path.is_symlink() and only_path.stat().st_nlink > 1:
        # a second name for the bytes (outside the tree) could change them under the run: refused
        raise _refused("linked")
    if verify_local(fpaths, entry) is None:
        raise QuickError(Reason.path_refused, why="asset_changed")
    only = entry.files[0]
    provenance = AssetProvenance(
        asset=f"hf:{entry.id}",
        kind="dataset",
        repo=entry.repo,
        commit=entry.commit,
        files=(AssetFile(name=only.name, size=only.size, sha256=only.sha256),),
        license=entry.license,
        approver=safe_text(entry.approver),
        approved_on=entry.date,
        entry_digest=digest_json(entry.model_dump(mode="json")),
    )
    return ResolvedAsset(path=base / only.name, provenance=provenance)


def audit_detail(provenance: AssetProvenance | None) -> dict[str, object]:
    """The provenance fields of the `started` audit event (digests, ids and codes only; the event filter
    keeps what matches its alphabet). Empty for a run made with `--data`."""
    if provenance is None:
        return {}
    return {
        "asset": provenance.asset,
        "asset_repo": provenance.repo,
        "asset_commit": provenance.commit,
        "asset_license": provenance.license,
        "asset_approver": provenance.approver,
        "asset_entry_digest": provenance.entry_digest,
        "asset_file_digests": [f.sha256 for f in provenance.files],
    }
