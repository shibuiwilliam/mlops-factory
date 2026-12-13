"""Safe intake of the input table (design 18 section 5.3).

Order, so that nothing is read before it is allowed:

1. `check_data_path`: a regular file (not a symlink), an accepted extension, and neither the realpath nor
   an inode under any `.factory` (including the operator area and `.factory/data/raw`), also on a
   case-insensitive volume (`.FACTORY`).
2. `check_file_size`: the byte cap, before the file is hashed or opened for anything else.
3. `read_header`: the header only (csv: the first record, at most 1 MiB; parquet: the schema), then
   `validate_columns`.
4. `load_frame`: size, column and (from parquet metadata or a chunked csv count that stops at the cap + 1)
   row limits, the memory estimate and the storage cap, all before the data is loaded; then only the used
   columns are read (parquet in batches under a running decoded-bytes budget).

Messages carry a reason code and counts only. Whatever pandas or pyarrow raise is dropped (`from None`):
their text can contain a cell.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import os
import re
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from mlops_factory.canonical import DIGEST_PREFIX
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import SAFE_NAME_RE, QuickError, Reason, WarningCode
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.limits import CSV_CHUNK_ROWS, Limits
from mlops_factory.quick.manifest import atomic_write_bytes
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import IntakeResult, StepWarning

if TYPE_CHECKING:
    import pandas as pd

CSV_EXTENSIONS: dict[str, str] = {".csv": ",", ".tsv": "\t"}
PARQUET_EXTENSIONS: frozenset[str] = frozenset({".parquet", ".pq"})
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(CSV_EXTENSIONS) | PARQUET_EXTENSIONS
FORMATS = Literal["csv", "tsv", "parquet"]
_HASH_CHUNK = 1 << 20
_INODE_SCAN_LIMIT = 200_000
_COUNT_CELLS_PER_CHUNK = 2_000_000
HEADER_MAX_BYTES = 1 << 20  # the first csv record (the column names) may not be longer than this
_PANDAS_INDEX = re.compile(r"^__index_level_\d+__$")  # the unnamed index pandas stores as a column
_PROBE_ROWS = 64
_BATCH_ROWS_MAX = 65_536


# ----------------------------------------------------------------------------- the path


def file_format(path: Path) -> FORMATS:
    ext = path.suffix.lower()
    if ext == ".csv":
        return "csv"
    if ext == ".tsv":
        return "tsv"
    if ext in PARQUET_EXTENSIONS:
        return "parquet"
    raise QuickError(Reason.path_refused, why="extension")


def _require_asset_tree(real: Path, paths: FactoryPaths) -> None:
    """D06: an `--asset` file is read from the published tree `.factory/data/raw/hf-<id>/` and from nowhere
    else (`quick.asset.resolve_asset` computed the path; this is the second check that it is that tree)."""
    raw = Path(os.path.realpath(paths.raw))
    try:
        top = real.relative_to(raw).parts[0]
    except (ValueError, IndexError):
        raise QuickError(Reason.path_refused, why="not_asset_tree") from None
    if not top.startswith("hf-"):
        raise QuickError(Reason.path_refused, why="not_asset_tree")


def check_data_path(path: str | Path, paths: FactoryPaths, *, asset_tree: bool = False) -> Path:
    """Accept only a regular, non-symlink file with an allowed extension that is not inside any `.factory`.

    `asset_tree=True` (a file of a verified `--asset`, D06) replaces the `.factory` rule by the opposite one:
    the file must be inside `.factory/data/raw/hf-<id>/`; every other rule (regular, no link) stays.

    Returns the real path (intermediate directory links are resolved; the file itself is never a link).
    Every refusal is `path_refused` (exit 1) with a `why` that names the rule, never the path.
    """
    if "\0" in os.fspath(path):
        raise QuickError(Reason.invalid_argument, field="data", why="nul_byte")
    candidate = Path(os.path.abspath(path))
    file_format(candidate)
    try:
        st = os.lstat(candidate)
    except OSError:
        raise QuickError(Reason.path_refused, why="not_a_file") from None
    if stat.S_ISLNK(st.st_mode):
        raise QuickError(Reason.path_refused, why="symlink")
    if not stat.S_ISREG(st.st_mode):
        raise QuickError(Reason.path_refused, why="not_a_regular_file")
    real = Path(os.path.realpath(candidate))
    if asset_tree:
        _require_asset_tree(real, paths)
        return real
    _refuse_factory(real, paths)
    if st.st_nlink > 1:
        _refuse_if_linked_into_factory(st, paths)
    return real


def _inode_key(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _refuse_factory(real: Path, paths: FactoryPaths) -> None:
    """Refuse a path inside `.factory`, `.factory/operator` or `.factory/data/raw`, however it is spelled.

    Three independent rules, because a filesystem can name one directory several ways: the realpath under
    the realpath of an area; a path component that case-folds to `.factory` (any project's runtime area, also
    one reached by a nominal path); and an ancestor directory that is the same inode (dev, ino) as an area
    (on a case-insensitive volume `.FACTORY` is the `.factory` directory under another spelling).
    """
    areas = tuple(Path(os.path.realpath(a)) for a in (paths.factory, paths.operator, paths.raw))
    for area in areas:
        if real == area or area in real.parents:
            raise QuickError(Reason.path_refused, why="inside_factory")
    if any(part.casefold() == ".factory" for part in real.parts):
        raise QuickError(Reason.path_refused, why="inside_factory")
    area_keys = {key for key in (_inode_key(a) for a in areas) if key is not None}
    if any(_inode_key(ancestor) in area_keys for ancestor in real.parents):
        raise QuickError(Reason.path_refused, why="inside_factory")


def _refuse_if_linked_into_factory(st: os.stat_result, paths: FactoryPaths) -> None:
    """A hard link to the file may live inside `.factory`: refuse when one is found, or when the scan cannot
    rule it out within its bound (the conservative reading of "the same inode")."""
    key = (st.st_dev, st.st_ino)
    seen = 0
    for dirpath, _dirs, files in os.walk(paths.factory, followlinks=False):
        for name in files:
            seen += 1
            if seen > _INODE_SCAN_LIMIT:
                raise QuickError(Reason.path_refused, why="inode_scan_limit")
            try:
                other = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if (other.st_dev, other.st_ino) == key:
                raise QuickError(Reason.path_refused, why="same_inode_as_factory_file")


def _open_regular(real: Path) -> BinaryIO:
    """Open for reading without following a link and confirm that what is open is a regular file."""
    # O_NONBLOCK: a FIFO swapped in after the lstat must not block the open (it is refused just below)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(real, flags)
    except (OSError, ValueError):
        raise QuickError(Reason.path_refused, why="not_a_file") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise QuickError(Reason.path_refused, why="not_a_regular_file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


# ----------------------------------------------------------------------------- the header


def _decode_error_or_unreadable(exc: BaseException) -> QuickError:
    if isinstance(exc, UnicodeDecodeError):
        return QuickError(Reason.encoding_unreadable)
    return QuickError(Reason.unreadable_file)


@contextmanager
def _text(stream: BinaryIO) -> Generator[io.TextIOWrapper]:
    """A strict utf-8 text view of `stream` that is detached afterwards: closing the view must not close
    the stream the next step reads."""
    view = io.TextIOWrapper(stream, encoding="utf-8-sig", errors="strict", newline="")
    try:
        yield view
    finally:
        with contextlib.suppress(ValueError):
            view.detach()


def _looks_like_data(fields: Sequence[str]) -> bool:
    """A first record whose fields are all numbers is a data row: the header is missing."""
    if not fields or any(not f.strip() for f in fields):
        return False
    try:
        for f in fields:
            float(f)
    except ValueError:
        return False
    return True


class _HeaderTooLong(Exception):
    pass


class _CappedReader(io.RawIOBase):
    """Reads at most `cap` bytes of `stream`; asking for more raises `_HeaderTooLong`. Closing it leaves the
    stream open."""

    def __init__(self, stream: BinaryIO, cap: int) -> None:
        self._stream = stream
        self._room = cap

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if self._room <= 0:
            raise _HeaderTooLong
        chunk = self._stream.read(min(len(buffer), self._room))
        buffer[: len(chunk)] = chunk
        self._room -= len(chunk)
        return len(chunk)


def _csv_header(stream: BinaryIO, sep: str) -> list[str]:
    try:
        with _text(io.BufferedReader(_CappedReader(stream, HEADER_MAX_BYTES))) as text:
            first = next(csv.reader(text, delimiter=sep), None)
    except _HeaderTooLong:
        raise QuickError(
            Reason.too_large_for_profile, limit="header_bytes", cap_kib=HEADER_MAX_BYTES // 1024
        ) from None
    except UnicodeDecodeError as exc:
        raise _decode_error_or_unreadable(exc) from None
    except csv.Error:
        raise QuickError(Reason.unreadable_file) from None
    if first is None or not any(f.strip() for f in first) or _looks_like_data(first):
        raise QuickError(Reason.header_missing)
    return list(first)


def _parquet_names(stream: BinaryIO) -> list[str]:
    import pyarrow.parquet as pq

    try:
        names = list(pq.ParquetFile(stream).schema_arrow.names)
    except Exception:  # noqa: BLE001 - pyarrow's text can echo content; only the reason code leaves
        raise QuickError(Reason.unreadable_file) from None
    columns = [
        str(n) for n in names if not _PANDAS_INDEX.fullmatch(str(n))
    ]  # pandas' unnamed index is no column
    if not columns:
        raise QuickError(Reason.header_missing)
    return columns


def read_header(path: str | Path) -> list[str]:
    """The column names from the header (csv, tsv) or the schema (parquet) only; no data row is read.

    `path` must already have passed `check_data_path`. A csv without a header row (empty, or a first
    record that is all numbers) is `header_missing`.
    """
    real = Path(path)
    fmt = file_format(real)
    with _open_regular(real) as stream:
        if fmt == "parquet":
            return _parquet_names(stream)
        return _csv_header(stream, CSV_EXTENSIONS[real.suffix.lower()])


def check_unique_columns(columns: Sequence[str]) -> None:
    if len(set(columns)) != len(columns):
        raise QuickError(Reason.unreadable_file, why="duplicate_columns")


def validate_columns(request: QuickRequest, header: Sequence[str]) -> None:
    """Every column the request names must be in the header (exit 64, `column_not_found`).

    The detail names the option and, only when it passes the safe-name rule, the column.
    """
    present = set(header)
    for option, column in request.used_option_columns():
        if column not in present:
            shown = column if SAFE_NAME_RE.fullmatch(column) else None
            raise QuickError(Reason.column_not_found, option=option, column=shown)


def used_columns(request: QuickRequest, header: Sequence[str]) -> list[str]:
    """Target, time and group columns plus every column that is not excluded, in file order.

    Nothing else is dropped here (the profile excludes columns later, with reasons). A column named
    by `--exclude` is dropped unless it is also the time or group column (the split needs it).
    """
    keep = {request.target}
    keep.update(c for c in (request.time_column, request.group_column) if c is not None)
    drop = set(request.exclude) - keep
    return [c for c in header if c not in drop]


# ----------------------------------------------------------------------------- hashing and reading


def _too_large_file(size: int, limits: Limits) -> QuickError:
    return QuickError(
        Reason.too_large_for_profile,
        limit="file_bytes",
        file_mib=size // (1024**2),
        cap_mib=limits.max_file_bytes // (1024**2),
        profile=limits.profile,
    )


def check_file_size(real: Path, limits: Limits) -> int:
    """The size of an input that passed `check_data_path`; over `max_file_bytes` is `too_large_for_profile`.

    Nothing is read: the caller runs this before it hashes, parses or copies anything."""
    with _open_regular(real) as stream:
        size = os.fstat(stream.fileno()).st_size
    if size > limits.max_file_bytes:
        raise _too_large_file(size, limits)
    return size


def hash_data_file(real: Path, limits: Limits | None = None) -> str:
    """`sha256:<hex>` of the bytes of an input that passed `check_data_path` (no link followed).

    With `limits`, a file over `max_file_bytes` (also one that grew since `check_file_size`) is refused
    before or while it is read, never hashed to the end."""
    with _open_regular(real) as stream:
        size = os.fstat(stream.fileno()).st_size
        if limits is not None and size > limits.max_file_bytes:
            raise _too_large_file(size, limits)
        return sha256_stream(stream, limits)


def sha256_stream(stream: BinaryIO, limits: Limits | None = None) -> str:
    """`sha256:<hex>` of the bytes of the original file (streamed; stops at `limits.max_file_bytes`)."""
    h = hashlib.sha256()
    stream.seek(0)
    total = 0
    while chunk := stream.read(_HASH_CHUNK):
        total += len(chunk)
        if limits is not None and total > limits.max_file_bytes:
            raise _too_large_file(total, limits)
        h.update(chunk)
    return DIGEST_PREFIX + h.hexdigest()


def _count_chunk_rows(n_columns: int, chunk_rows: int) -> int:
    """Rows per chunk of the counting pass: at most `chunk_rows` (100,000), fewer when the file is wide so
    that a chunk of strings stays near two million cells."""
    return min(chunk_rows, max(1000, _COUNT_CELLS_PER_CHUNK // max(1, n_columns)))


def _count_csv_rows(stream: BinaryIO, sep: str, header: Sequence[str], cap: int, chunk_rows: int) -> int:
    """Rows of the body, counted in chunks, stopping once more than `cap` are seen (returns <= cap + 1).

    Every column is parsed, as text and without NA conversion, on purpose: pandas silently drops the extra
    fields of a row when only some columns are requested, so a ragged file would otherwise be accepted. A
    row with more fields than the header is an error here (`unreadable_file`); the data is not kept.
    """
    import pandas as pd

    stream.seek(0)
    total = 0
    try:
        with _text(stream) as text:
            reader = pd.read_csv(
                text,
                sep=sep,
                names=list(header),
                header=0,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                chunksize=_count_chunk_rows(len(header), chunk_rows),
            )
            for chunk in reader:
                total += len(chunk)
                if total > cap:
                    return cap + 1
    except QuickError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser text can echo a cell; mapped to a reason code
        raise _decode_error_or_unreadable(exc) from None
    return total


def _is_nested(arrow_type: Any) -> bool:
    """A list, struct, map or union (also behind a dictionary). A dictionary of scalars is a categorical."""
    import pyarrow.types as pat

    if pat.is_dictionary(arrow_type):
        return _is_nested(arrow_type.value_type)
    return bool(pat.is_nested(arrow_type))


def _parquet_facts(stream: BinaryIO, used: Sequence[str]) -> tuple[int, int, bool]:
    """(rows, uncompressed bytes of the used columns, a used column is nested) from the metadata only."""
    import pyarrow.parquet as pq

    try:
        pf = pq.ParquetFile(stream)
        meta = pf.metadata
        names = list(pf.schema_arrow.names)
        want = set(used)
        size = 0
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            for c in range(rg.num_columns):
                col = rg.column(c)
                top = names[c] if meta.num_columns == len(names) else col.path_in_schema.split(".")[0]
                if top in want:
                    size += int(col.total_uncompressed_size)
        nested = any(_is_nested(pf.schema_arrow.field(name).type) for name in used if name in names)
        return int(meta.num_rows), size, nested
    except Exception:  # noqa: BLE001 - pyarrow's text can echo content; only the reason code leaves
        raise QuickError(Reason.unreadable_file) from None


def dtype_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Number of columns per kind (numeric, bool, datetime, object); no name, no value."""
    import pandas as pd

    counts = {"numeric": 0, "bool": 0, "datetime": 0, "object": 0}
    for dtype in frame.dtypes:
        if pd.api.types.is_bool_dtype(dtype):
            counts["bool"] += 1
        elif pd.api.types.is_numeric_dtype(dtype):
            counts["numeric"] += 1
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            counts["datetime"] += 1
        else:
            counts["object"] += 1
    return counts


def load_frame(
    path: str | Path,
    request: QuickRequest,
    limits: Limits,
    paths: FactoryPaths,
    *,
    chunk_rows: int = CSV_CHUNK_ROWS,
    asset_tree: bool = False,
) -> tuple[pd.DataFrame, IntakeResult]:
    """Read the used columns after every limit was checked against metadata or a bounded count.

    Refusals: `path_refused`, `header_missing`, `column_not_found` (64), `too_large_for_profile` (file
    bytes, columns, rows, estimated memory), `too_few_rows`, `storage_cap_reached` (before the copy is
    written), `encoding_unreadable`, `unreadable_file`. The data frame keeps the file's column order and
    only the used columns; the `IntakeResult` has counts and the digest of the original bytes.
    """
    real = check_data_path(path, paths, asset_tree=asset_tree)
    fmt = file_format(real)
    with _open_regular(real) as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > limits.max_file_bytes:
            raise _too_large_file(size, limits)
        header = _parquet_names(stream) if fmt == "parquet" else _csv_header(stream, _sep(real))
        check_unique_columns(header)
        validate_columns(request, header)
        if len(header) > limits.max_columns:
            raise QuickError(
                Reason.too_large_for_profile, limit="columns", columns=len(header), cap=limits.max_columns
            )
        used = used_columns(request, header)
        # the memory rule counts every column except --exclude, before the profile excludes any
        n_rows, uncompressed, nested = _row_facts(stream, real, fmt, header, limits, used, chunk_rows)
        if nested:
            raise QuickError(Reason.unreadable_file, why="nested_column")
        if n_rows > limits.max_rows:
            raise QuickError(
                Reason.too_large_for_profile, limit="rows", cap=limits.max_rows, profile=limits.profile
            )
        if n_rows < limits.min_rows:
            raise QuickError(Reason.too_few_rows, rows=n_rows, minimum=limits.min_rows)
        limits.check_intake_memory(n_rows, len(used))
        if uncompressed > limits.intake_memory_budget_bytes:
            raise QuickError(Reason.too_large_for_profile, limit="uncompressed_bytes", profile=limits.profile)
        limits.check_storage(paths, size)  # before any copy of the data
        frame = _read_used(stream, fmt, _sep(real), header, used, limits.intake_memory_budget_bytes)
        digest = sha256_stream(stream, limits)
    warnings = (StepWarning(code=WarningCode.small_data),) if n_rows < limits.warn_rows else ()
    result = IntakeResult(
        input_format=fmt,
        file_bytes=size,
        n_rows=len(frame),
        n_columns_file=len(header),
        n_columns_used=len(used),
        dtype_counts=dtype_counts(frame),
        data_sha256=digest,
        warnings=warnings,
    )
    return frame, result


def _sep(real: Path) -> str:
    return CSV_EXTENSIONS.get(real.suffix.lower(), ",")


def _row_facts(
    stream: BinaryIO,
    real: Path,
    fmt: FORMATS,
    header: Sequence[str],
    limits: Limits,
    used: Sequence[str],
    chunk_rows: int,
) -> tuple[int, int, bool]:
    if fmt == "parquet":
        stream.seek(0)
        return _parquet_facts(stream, used)
    return _count_csv_rows(stream, _sep(real), header, limits.max_rows, chunk_rows), 0, False


def _read_parquet(stream: BinaryIO, used: Sequence[str], budget: int) -> pd.DataFrame:
    """Decode the used columns in row batches under a running budget of decoded bytes.

    The metadata check (`_parquet_facts`) counts encoded bytes, which a dictionary-encoded column makes tiny
    next to its decoded size, so the decoded size is measured as the batches arrive and the read stops once
    it passes `budget`. The batch size follows a 64-row probe, so a few huge cells cost a small batch, not a
    large one. A column stored with the pandas index metadata is read as a plain column (no index, no drop).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(stream)
    probe = pf.iter_batches(batch_size=_PROBE_ROWS, columns=list(used), use_threads=False)
    first = next(probe, None)
    probe.close()
    per_row = max(1, first.nbytes // max(1, first.num_rows)) if first is not None else 1
    batch_rows = max(_PROBE_ROWS, min(_BATCH_ROWS_MAX, budget // (8 * per_row)))
    batches = []
    decoded = 0
    for batch in pf.iter_batches(batch_size=batch_rows, columns=list(used), use_threads=False):
        decoded += batch.nbytes
        if decoded > budget:
            raise QuickError(Reason.too_large_for_profile, limit="decoded_bytes")
        batches.append(batch)
    table = pa.Table.from_batches(batches, schema=pa.schema([pf.schema_arrow.field(n) for n in used]))
    return table.to_pandas(ignore_metadata=True)


def _read_used(
    stream: BinaryIO, fmt: FORMATS, sep: str, header: Sequence[str], used: Sequence[str], budget: int
) -> pd.DataFrame:
    import pandas as pd

    stream.seek(0)
    try:
        if fmt == "parquet":
            return _read_parquet(stream, used, budget).reset_index(drop=True)
        with _text(stream) as text:
            frame = pd.read_csv(
                text, sep=sep, names=list(header), header=0, usecols=list(used), low_memory=False
            )
        return frame[list(used)]
    except QuickError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser text can echo a cell; mapped to a reason code
        raise _decode_error_or_unreadable(exc) from None


def write_frame(paths: QuickPaths, frame: pd.DataFrame) -> str:
    """Write the stored copy `data/frame.parquet` atomically (temporary file, fsync, rename) and return its
    digest, which goes into `IntakeResult.frame_digest` (`steps.verify_run` checks it on every resume).

    The copy has the frame's columns in order and no index. Call it before the intake result is built."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=False)
    data = buffer.getvalue()
    atomic_write_bytes(paths.frame_path, data)
    return DIGEST_PREFIX + hashlib.sha256(data).hexdigest()
