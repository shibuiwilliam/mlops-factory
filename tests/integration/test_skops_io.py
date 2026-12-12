"""`mlops_factory.skops_io`: skops is imported without torch, and nothing about trust changes.

Each check runs in a fresh interpreter (import side effects are process-wide).
"""

from __future__ import annotations

import json
import subprocess
import sys

_LISTS = """
import json, sys
{prelude}
import skops.io._trusted_types as t
kinds = (list, tuple, set)
names = {{k: sorted(map(str, v)) for k, v in vars(t).items() if k.isupper() and isinstance(v, kinds)}}
print(json.dumps({{"torch": "torch" in sys.modules, "lists": names}}, sort_keys=True))
"""
HELPER = _LISTS.format(prelude="from mlops_factory.skops_io import skops_io; skops_io()")
PLAIN = _LISTS.format(prelude="import skops.io")
AFTER = """
import importlib.util, sys
import mlops_factory.cases.anomaly_demo.predictor  # the anomaly serving path
print("torch" in sys.modules, importlib.util.find_spec("torch") is not None)
"""


def _start(code: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def test_skops_without_torch_keeps_the_same_trusted_types() -> None:
    helper, plain, after = _start(HELPER), _start(PLAIN), _start(AFTER)  # in parallel: torch is slow
    outs = []
    for p in (helper, plain, after):
        out, err = p.communicate(timeout=600)
        assert p.returncode == 0, err[-2000:]
        outs.append(out)
    h, pl = json.loads(outs[0]), json.loads(outs[1])
    assert h["torch"] is False  # the helper kept torch out
    assert h["lists"] == pl["lists"] and len(h["lists"]["SKLEARN_ESTIMATOR_TYPE_NAMES"]) > 100
    loaded, findable = outs[2].split()
    assert loaded == "False"  # loading the anomaly predictor does not import torch
    assert findable == "True"  # and torch stays importable afterwards (vision/nlp need it)
