"""C01: canonical JSON and SHA-256 are stable (property tests)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlops_factory.canonical import (
    CanonicalError,
    canonical_bytes,
    digest_json,
    is_digest,
    loads_strict,
)

scalars = (
    st.none()
    | st.booleans()
    | st.integers(-(2**63), 2**63)
    | st.text(max_size=20)
    | st.floats(allow_nan=False, allow_infinity=False)
)
json_values = st.recursive(
    scalars,
    lambda children: (
        st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4)
    ),
    max_leaves=20,
)


def _shuffle(value: Any, rnd: Any) -> Any:
    if isinstance(value, dict):
        items = list(value.items())
        rnd.shuffle(items)
        return {k: _shuffle(v, rnd) for k, v in items}
    if isinstance(value, list):
        return [_shuffle(v, rnd) for v in value]
    return value


@settings(max_examples=200, deadline=None)
@given(json_values, st.randoms(use_true_random=False))
def test_digest_independent_of_key_order(value: Any, rnd: Any) -> None:
    assert digest_json(value) == digest_json(_shuffle(value, rnd))


@settings(max_examples=200, deadline=None)
@given(json_values)
def test_roundtrip_is_fixed_point(value: Any) -> None:
    once = canonical_bytes(value)
    assert canonical_bytes(json.loads(once)) == once
    assert is_digest(digest_json(value))


@given(st.sampled_from([math.nan, math.inf, -math.inf]))
def test_non_finite_rejected(value: float) -> None:
    with pytest.raises(CanonicalError):
        canonical_bytes({"x": value})


def test_negative_zero_normalized_and_int_float_distinct() -> None:
    assert canonical_bytes(-0.0) == canonical_bytes(0.0)
    assert digest_json(1) != digest_json(1.0)


@given(st.datetimes(timezones=st.just(timezone(timedelta(hours=9)))))
def test_aware_datetimes_render_as_utc(value: datetime) -> None:
    try:
        as_utc = value.astimezone(UTC)
    except OverflowError:  # year 0 / year 10000 in UTC: not representable, so a typed error, not an overflow
        with pytest.raises(CanonicalError):
            canonical_bytes(value)
        return
    assert canonical_bytes(value) == canonical_bytes(as_utc)
    assert canonical_bytes(value).endswith(b'Z"')


def test_naive_datetime_rejected() -> None:
    with pytest.raises(CanonicalError):
        canonical_bytes(datetime(2026, 11, 14))


def test_known_vector() -> None:
    # pinned so an accidental change of the canonical rules is visible
    assert canonical_bytes({"b": [1, 2.5, "ä"], "a": None}) == '{"a":null,"b":[1,2.5,"ä"]}'.encode()
    assert digest_json({}) == "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


def test_strict_loads_rejects_duplicates_and_nan() -> None:
    with pytest.raises(CanonicalError):
        loads_strict('{"a": 1, "a": 2}')
    with pytest.raises(CanonicalError):
        loads_strict('{"a": NaN}')
