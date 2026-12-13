"""Print one synthetic `/v1/predict` request body for a case (guide helper).

Usage:  uv run --frozen python scripts/user/case_sample_request.py <case> > request.json
        (a plain `python3` 3.12+ works too: it reads `src/mlops_factory/caseids.py` by its path)

Every value is invented. No dataset row, SMS, image or label is read, so the output is safe to paste
into a conversation. The shapes follow `mlops_factory.interfaces.cases.input_schema` (the forecast
history must lie in the 336 hours before `origin`; the vision image is a generated 28x28 PNG).
A synthetic input shows that the service answers; it says nothing about model quality.
"""

from __future__ import annotations

import base64
import datetime as dt
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path


def _load_caseids() -> object:
    """`src/mlops_factory/caseids.py` by its path: it imports nothing, so a plain `python3` (no virtual
    environment, none of the project's dependencies) can read the case ids. `import mlops_factory` could not:
    its package `__init__` needs psutil. A Python older than 3.12 cannot read it: the message says what
    to run."""
    path = Path(__file__).resolve().parents[2] / "src" / "mlops_factory" / "caseids.py"
    try:
        spec = importlib.util.spec_from_file_location("_factory_caseids", path)
        if spec is None or spec.loader is None:
            raise ImportError(str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # (the module's classes need to find it)
        spec.loader.exec_module(module)
    except (SyntaxError, ImportError, OSError) as exc:
        raise SystemExit(
            f"cannot read the case ids ({type(exc).__name__}); run it with the project's Python: "
            "uv run --frozen python scripts/user/case_sample_request.py <case>"
        ) from exc
    return module


_caseids = _load_caseids()
CaseIdError = _caseids.CaseIdError  # type: ignore[attr-defined]
active_case_ids = _caseids.active_case_ids  # type: ignore[attr-defined]
legacy_name = _caseids.legacy_name  # type: ignore[attr-defined]
parse_input = _caseids.parse_input  # type: ignore[attr-defined]

CASES = (
    active_case_ids()
)  # `anomaly_demo`, `fraud_demo` ...: the ids in use (an old name is refused with a hint)


def _png(width: int = 28, height: int = 28) -> bytes:
    rows = b"".join(b"\x00" + bytes((x * 9 + y * 3) % 256 for x in range(width)) for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _forecast_history(origin: dt.datetime) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for i in range(336):
        ts = origin - dt.timedelta(hours=336 - i)
        out.append(
            {
                "ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cnt": float(50 + ts.hour * 5),
                "weathersit": 1,
                "temp": 0.5,
                "atemp": 0.5,
                "hum": 0.6,
                "windspeed": 0.1,
            }
        )
    return out


def record(case: str) -> dict[str, object]:
    case = legacy_name(
        case
    )  # (the shape of the input is a property of the case, not of the name it is called by)
    if case == "anomaly":
        return {
            "Type": "M",
            "Air temperature [K]": 300.1,
            "Process temperature [K]": 310.2,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100.0,
        }
    if case == "fraud":
        return {
            "tx_time": "2026-03-01T10:00:00Z",
            "customer_id": "c-001",
            "terminal_id": "t-001",
            "amount": 42.5,
            "customer_history": [],
            "terminal_history": [],
        }
    if case == "forecast":
        origin = dt.datetime(2012, 6, 1, 9, tzinfo=dt.UTC)
        return {
            "origin": "2012-06-01T09:00:00Z",
            "horizon_hours": 1,
            "calendar": {
                "season": 2,
                "yr": 1,
                "mnth": 6,
                "hr": 9,
                "holiday": 0,
                "weekday": 5,
                "workingday": 1,
            },
            "history": _forecast_history(origin),
        }
    if case == "recommendation":
        return {
            "customer_id": "c-demo",
            "country": "United Kingdom",
            "as_of": "2011-11-01T00:00:00Z",
            "k": 5,
            "history": [
                {
                    "invoice_no": "600001",
                    "invoice_date": "2011-10-01T10:00:00Z",
                    "stock_code": "85123A",
                    "quantity": 2,
                    "unit_price": 2.55,
                },
                {
                    "invoice_no": "600001",
                    "invoice_date": "2011-10-01T10:00:00Z",
                    "stock_code": "84029G",
                    "quantity": 1,
                    "unit_price": 3.39,
                },
            ],
        }
    if case == "vision":
        return {"image_png": base64.b64encode(_png()).decode()}
    if case == "nlp":
        return {"text": "Congratulations! You have won a free ticket. Reply WIN now to claim your prize."}
    raise SystemExit(f"unknown case {case!r}; one of {', '.join(CASES)}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: case_sample_request.py <{'|'.join(CASES)}>", file=sys.stderr)
        return 64
    try:
        case = parse_input(argv[1])
    except CaseIdError as exc:  # an old name or an unknown one: the message names the id to use
        print(f"{exc}\nusage: case_sample_request.py <{'|'.join(CASES)}>", file=sys.stderr)
        return 64
    print(json.dumps({"records": [record(case)]}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
