"""A datetime that cannot be converted to UTC is a CanonicalError, never a bare OverflowError.

Found by the T07 regression (hypothesis, 2026-11-23): `datetime(1, 1, 1, 0, 0, tz=+09:00)` is year 0 in UTC,
which `datetime.astimezone` rejects with `OverflowError`. The canonical JSON is the base of every digest, so
the failure has to be a typed `CanonicalError` (a `ValueError`), like the other values it cannot represent.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from mlops_factory.canonical import CanonicalError, canonical_bytes, format_utc

PLUS_9 = timezone(timedelta(hours=9))
MINUS_9 = timezone(timedelta(hours=-9))


def test_year_one_with_a_positive_offset_is_a_canonical_error() -> None:
    value = datetime(1, 1, 1, 0, 0, tzinfo=PLUS_9)  # year 0 in UTC
    with pytest.raises(CanonicalError, match="out of range"):
        format_utc(value)
    with pytest.raises(CanonicalError, match="out of range"):
        canonical_bytes(value)
    with pytest.raises(CanonicalError, match="out of range"):
        canonical_bytes({"at": [value]})


def test_year_9999_with_a_negative_offset_is_a_canonical_error() -> None:
    value = datetime(9999, 12, 31, 23, 59, tzinfo=MINUS_9)  # year 10000 in UTC
    with pytest.raises(CanonicalError, match="out of range"):
        canonical_bytes(value)


def test_the_error_is_a_value_error_and_keeps_its_cause() -> None:
    with pytest.raises(CanonicalError) as err:
        format_utc(datetime(1, 1, 1, 0, 0, tzinfo=PLUS_9))
    assert isinstance(err.value, ValueError)
    assert isinstance(err.value.__cause__, OverflowError)


def test_the_edges_that_do_convert_are_unchanged() -> None:
    assert format_utc(datetime(1, 1, 1, 9, 0, tzinfo=PLUS_9)) == "0001-01-01T00:00:00.000000Z"
    assert (
        format_utc(datetime(9999, 12, 31, 14, 59, 59, 999999, tzinfo=MINUS_9))
        == "9999-12-31T23:59:59.999999Z"
    )
    assert canonical_bytes(datetime(2026, 11, 23, 9, 0, tzinfo=PLUS_9)) == canonical_bytes(
        datetime(2026, 11, 23, 0, 0, tzinfo=UTC)
    )
