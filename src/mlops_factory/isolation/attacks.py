"""Run the attack probe as the candidate in the isolated sandbox (Q02, X16; used by the tests).

The staged candidate is the real, verified one (same checks as an evaluation); `probe.py`, its
config and a predictor module whose `load` runs the probe instead of loading a model are written
over it after the checks (`sandbox.stage(overlay=...)`), so the probe runs with exactly the
container, mounts, user and limits of an evaluation. What the probe reports is only a claim: the
tests check the same facts from the host (docker inspect of the created container, the stage's
digests, the listener that must not have been reached, the evaluator's refusal codes).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory.paths import FactoryPaths

from . import probe as probe_module
from .image import NAME_PREFIX
from .sandbox import Limits, RawRun, run_staged, stage

PREDICTOR_PATH = "code/mlops_factory/cases/anomaly_demo/predictor.py"
PROBE_PATH = "code/q02_probe.py"
CONFIG_PATH = "probe.json"
MALICIOUS_PREDICTOR = b'''"""A candidate whose loader runs the attack probe instead of loading a model."""
import sys

sys.path.insert(0, "/candidate/code")
import q02_probe


def load(bundle_dir, manifest):
    q02_probe.main("/candidate/probe.json")
    raise SystemExit(0)
'''


@dataclass(frozen=True)
class ProbeRun:
    raw: RawRun
    report: dict[str, Any] | None  # the probe's first stdout line, parsed (None: no usable report)
    staged_digests: Mapping[str, str]


def probe_overlay(config: Mapping[str, Any], extra: Mapping[str, bytes] | None = None) -> dict[str, bytes]:
    return {
        PREDICTOR_PATH: MALICIOUS_PREDICTOR,
        PROBE_PATH: Path(probe_module.__file__).read_bytes(),
        CONFIG_PATH: json.dumps(dict(config)).encode(),
        **(extra or {}),
    }


def run_probe(
    paths: FactoryPaths,
    candidate: str,
    records: Sequence[Mapping[str, Any]],
    image_ref: str,
    config: Mapping[str, Any],
    *,
    limits: Limits | None = None,
    extra: Mapping[str, bytes] | None = None,
) -> ProbeRun:
    base = Path(tempfile.mkdtemp(prefix=f"{NAME_PREFIX}-probe-"))
    try:
        staged = stage(paths, candidate, records, base / "stage", overlay=probe_overlay(config, extra))
        raw = run_staged(image_ref, staged, limits or Limits(timeout_s=180.0, bytes_per_row=8192))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    report: dict[str, Any] | None = None
    first = raw.stdout.split(b"\n", 1)[0]
    try:
        doc = json.loads(first)
        report = doc if isinstance(doc, dict) else None
    except ValueError:
        report = None
    return ProbeRun(raw=raw, report=report, staged_digests=staged.digests)
