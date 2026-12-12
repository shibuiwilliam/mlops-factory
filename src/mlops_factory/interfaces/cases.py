"""Request and response contracts of the five M3 cases (U02–U06) and the trusted acceptance side (G04).

Fixed by the orchestrator before U02–U06 and G04 were developed in parallel (ADR-0014, ADR-0034).
A case's `Predictor` (agent side, `mlops_factory.cases.<case>.predictor`) serves exactly the input
and output schema returned by `input_schema(case)` / `output_schema(case)`: its bundle's
`schema/input.json` and `schema/output.json` are these documents. The trusted acceptance adapter
(`mlops_factory.evaluation`, G04) builds requests with its own code from the operator's rows and
reads only the declared output fields. Both sides implement the history rules below independently;
U07 checks that the two builders produce identical requests on the same data.

Common rules
- A request record never contains the row id, the label of the predicted row, or any forbidden column
  of the data contract. Records are JSON objects; `additional_fields` is false (an unknown field is
  `InvalidInput`).
- Times are strings `YYYY-MM-DDTHH:MM:SS[.ffffff]Z` (UTC). `canonical_time` floors to whole
  microseconds and always writes six fraction digits; both sides compare times only after
  `parse_time`, so the two spellings of one instant are equal.
- Numbers declared `float` are finite JSON numbers (an int is accepted as a float input, a bool is not).
  `int` fields are JSON integers (not bools). Nullable fields say so.
- Lists are bounded (`max_items`); longer lists are `InvalidInput`, never truncated silently.
- Outputs contain exactly the declared fields with exactly the declared types (batch and the
  evaluator store them without conversion). Output dtypes: `float`, `int`, `bool`, `str`,
  `list[str]`, `list[float]`.

fraud (U02): one transaction and the *as-of* history of its customer and terminal.
- H1 every history entry has `request.tx_time - FRAUD_HISTORY_DAYS <= entry.tx_time < request.tx_time`
  (the predicted transaction itself is never in its history);
- H2 `entry.label` is 0/1 only when `entry.label_observed_at` is not null and
  `entry.label_observed_at <= request.tx_time`; otherwise it is null (a label not yet observed, or one
  that never arrives, is unknown — never negative). The predictor refuses an entry that carries a label
  observed after the request time (`InvalidInput`, a leak);
- H3 the builder lists *every* transaction of that customer (terminal) in the window, ascending by
  `tx_time` (ties: by transaction id, which is not sent), with the latest label version observed at or
  before the request time (a correction observed later is not used);
- outputs: `fraud_score` (larger = more likely fraud), the frozen `threshold`, `review_recommended`
  (`fraud_score >= threshold`) and `policy` (identifier of the decision rule, e.g. `score_gte_threshold`);
- frozen `inference_config` read by the evaluator: `threshold` (float), `daily_review_cap` (int,
  reviews per UTC day), `score_direction` = `FRAUD_SCORE_DIRECTION`.

forecast (U03): demand of the interval `[origin, origin + 1h)` from the history known at `origin`.
- F1 history entries are on the hour with `origin - FORECAST_HISTORY_HOURS <= ts <= origin - 1h`,
  strictly increasing; the values of an entry were observed during `[ts, ts + 1h)` and are known at
  `ts + 1h <= origin` (lag >= 1h, the data contract's `available_after`);
- F2 the builder emits every hour of the window; an hour without an observation has `cnt` (and the
  weather fields it lacks) null — never interpolated from later hours;
- F3 `calendar` is the known calendar of the *target* hour (`calendar.hr` equals the hour of `origin`;
  future calendars are allowed by the contract, future weather is not);
- outputs: `target_time` (= origin, the start of the predicted interval), `prediction` (rentals in the
  hour, >= 0) and `fallback` (true when the seasonal-naive fallback was used because lags were missing).

recommendation (U04): the next basket of one customer at time `as_of`.
- R1 `history` holds the customer's own invoice lines with `invoice_date < as_of`, ascending by
  `(invoice_date, invoice_no)`, at most `RECO_MAX_HISTORY_LINES` (the most recent ones when longer);
- R2 lines are passed *uncleaned* (cancellations `C...`, non-positive quantity or price and non-product
  codes included): cleaning is the model's recorded policy, not the builder's;
- R3 `customer_id` null, or a customer without usable history, gets the popularity fallback;
- R4 `country` is the Country of the customer's latest line with `invoice_date < as_of` (the last
  entry of `history`), or null when there is none; the predicted basket is never read for it;
- outputs: `items` (exactly `min(k, catalog size)` distinct stock codes of the frozen train catalog, best
  first), `scores` (same length, non-increasing), `fallback` (`none` | `unknown_customer` |
  `no_usable_history`);
- frozen `inference_config` read by the evaluator: `catalog_size` (int), `catalog_digest` (str).

vision (U05): one 28x28 grayscale image.
- V1 `image_png` is standard base64 (no `data:` prefix, no whitespace) of at most `VISION_MAX_PNG_BYTES`
  PNG bytes whose IHDR declares width = height = 28, bit depth 8, colour type 0 (grayscale), checked
  *before* the pixel data is decompressed; anything else (other size, RGB, 16-bit, truncated or
  oversized data, a decompression bomb) is `InvalidInput`, never resized or converted;
- V2 pixels are the raw uint8 values; normalisation belongs to the bundled preprocessing;
- outputs: `label` (int 0..9) and `score_0` .. `score_9` (class probabilities, sum 1 within 1e-6).

nlp (U06): one English SMS text.
- N1 `text` is a string of 1..`NLP_MAX_CHARS` characters (code points) that is not whitespace only; a
  NUL character or a lone surrogate is `InvalidInput`; any other Unicode is accepted as data (never as
  instructions);
- outputs: `spam_score` (larger = more likely spam), the frozen `threshold`, `label` (`spam` when
  `spam_score >= threshold`, else `ham`);
- frozen `inference_config` read by the evaluator: `threshold` (float), `score_direction` =
  `NLP_SCORE_DIRECTION`.
"""

from __future__ import annotations

import copy
import re
from datetime import UTC, datetime
from typing import Any

MAX_BATCH = 256

FRAUD_HISTORY_DAYS = 30
FRAUD_MAX_HISTORY = 5000
FRAUD_SCORE_DIRECTION = "higher_is_more_likely_fraud"

FORECAST_HORIZON_HOURS = 1
FORECAST_HISTORY_HOURS = 336
FORECAST_CALENDAR = ("season", "yr", "mnth", "hr", "holiday", "weekday", "workingday")
FORECAST_WEATHER = ("weathersit", "temp", "atemp", "hum", "windspeed")

RECO_DEFAULT_K = 10
RECO_MAX_K = 50
RECO_MAX_HISTORY_LINES = 5000
RECO_FALLBACKS = ("none", "unknown_customer", "no_usable_history")

VISION_SIZE = 28
VISION_CLASSES = 10
VISION_MAX_PNG_BYTES = 16384

NLP_MAX_CHARS = 2000
NLP_LABELS = ("ham", "spam")
NLP_SCORE_DIRECTION = "higher_is_more_likely_spam"

OUTPUT_DTYPES = ("float", "int", "bool", "str", "list[str]", "list[float]")

# ASCII digits only, matched over the whole string (`$` would accept a trailing newline; review of U02)
_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?Z", re.ASCII)


class TimeFormatError(ValueError):
    pass


def parse_time(value: object) -> datetime:
    """A request time as an aware UTC datetime. Raises TimeFormatError for anything else."""
    if not isinstance(value, str):
        raise TimeFormatError("must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
    m = _TIME.fullmatch(value)
    if m is None:
        raise TimeFormatError("must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
    y, mo, d, h, mi, s, frac = m.groups()
    try:
        return datetime(
            int(y), int(mo), int(d), int(h), int(mi), int(s), int((frac or "0").ljust(6, "0")), tzinfo=UTC
        )
    except ValueError as exc:
        raise TimeFormatError("is not a valid calendar time") from exc


def canonical_time(value: datetime | Any) -> str:
    """`YYYY-MM-DDTHH:MM:SS.ffffffZ` of an aware datetime or pandas Timestamp, floored to microseconds."""
    convert = getattr(value, "to_pydatetime", None)
    ts = convert() if callable(convert) else value
    if not isinstance(ts, datetime) or ts.tzinfo is None:
        raise TimeFormatError("canonical_time needs an aware datetime")
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _f(name: str, dtype: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "dtype": dtype, **extra}


_FRAUD_ENTRY = [
    _f("tx_time", "time"),
    _f("amount", "float", min=0.0),
    _f("label", "int", nullable=True, values=[0, 1]),
    _f("label_observed_at", "time", nullable=True),
]
_FORECAST_ENTRY = [
    _f("ts", "time"),
    _f("cnt", "float", nullable=True, min=0.0),
    _f("weathersit", "int", nullable=True),
    *(_f(c, "float", nullable=True) for c in ("temp", "atemp", "hum", "windspeed")),
]
_RECO_LINE = [
    _f("invoice_no", "str"),
    _f("invoice_date", "time"),
    _f("stock_code", "str"),
    _f("quantity", "int"),
    _f("unit_price", "float"),
]

_INPUT: dict[str, list[dict[str, Any]]] = {
    "fraud_demo": [
        _f("tx_time", "time"),
        _f("customer_id", "str", max_chars=64),
        _f("terminal_id", "str", max_chars=64),
        _f("amount", "float", min=0.0),
        _f("customer_history", "list[object]", max_items=FRAUD_MAX_HISTORY, item_fields=_FRAUD_ENTRY),
        _f("terminal_history", "list[object]", max_items=FRAUD_MAX_HISTORY, item_fields=_FRAUD_ENTRY),
    ],
    "forecast_demo": [
        _f("origin", "time", on_the_hour=True),
        _f("horizon_hours", "int", values=[FORECAST_HORIZON_HOURS]),
        _f("calendar", "object", item_fields=[_f(c, "int") for c in FORECAST_CALENDAR]),
        _f("history", "list[object]", max_items=FORECAST_HISTORY_HOURS, item_fields=_FORECAST_ENTRY),
    ],
    "recommendation_demo": [
        _f("customer_id", "str", nullable=True, max_chars=64),
        _f("country", "str", nullable=True, max_chars=64),
        _f("as_of", "time"),
        _f("k", "int", min=1, max=RECO_MAX_K),
        _f("history", "list[object]", max_items=RECO_MAX_HISTORY_LINES, item_fields=_RECO_LINE),
    ],
    "vision_demo": [_f("image_png", "str", encoding="base64", max_bytes=VISION_MAX_PNG_BYTES)],
    "nlp_demo": [_f("text", "str", min_chars=1, max_chars=NLP_MAX_CHARS)],
}

_OUTPUT: dict[str, list[dict[str, Any]]] = {
    "fraud_demo": [
        _f("fraud_score", "float", direction=FRAUD_SCORE_DIRECTION),
        _f("threshold", "float"),
        _f("review_recommended", "bool", rule="fraud_score_gte_threshold"),
        _f("policy", "str"),
    ],
    "forecast_demo": [
        _f("target_time", "str", format="time"),
        _f("prediction", "float", min=0.0),
        _f("fallback", "bool"),
    ],
    "recommendation_demo": [
        _f("items", "list[str]"),
        _f("scores", "list[float]", order="non_increasing"),
        _f("fallback", "str", values=list(RECO_FALLBACKS)),
    ],
    "vision_demo": [
        _f("label", "int", values=list(range(VISION_CLASSES))),
        *(_f(f"score_{k}", "float", min=0.0, max=1.0) for k in range(VISION_CLASSES)),
    ],
    "nlp_demo": [
        _f("spam_score", "float", direction=NLP_SCORE_DIRECTION),
        _f("threshold", "float"),
        _f("label", "str", values=list(NLP_LABELS), rule="spam_if_spam_score_gte_threshold"),
    ],
}

CASES = tuple(_INPUT)


def input_schema(case: str) -> dict[str, Any]:
    """The bundle's `schema/input.json` for `case` (a fresh copy)."""
    return {
        "schema_version": f"factory.{case}.input/v1",
        "fields": copy.deepcopy(_INPUT[case]),
        "additional_fields": False,
        "max_batch": MAX_BATCH,
    }


def output_schema(case: str) -> dict[str, Any]:
    """The bundle's `schema/output.json` for `case` (a fresh copy)."""
    return {"schema_version": f"factory.{case}.output/v1", "fields": copy.deepcopy(_OUTPUT[case])}


def output_fields(case: str) -> dict[str, str]:
    """{field name: dtype} of the case's outputs, in declared order."""
    return {f["name"]: f["dtype"] for f in _OUTPUT[case]}
