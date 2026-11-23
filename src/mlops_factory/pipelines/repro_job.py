"""Executor operation `pipeline.repro` (P01): run a case pipeline inside a supervised job and
publish an atomic result manifest of the work outputs (W02/W04 verify it)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from mlops_factory.paths import FactoryPaths, find_project_root
from mlops_factory.pipelines.runner import run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--profile", default="lite")
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--job-token", default=None)
    a = ap.parse_args(argv)
    (a.workdir / "started").write_text(str(os.getpid()))
    root = find_project_root()
    rec = run(root, a.case)
    out = a.workdir / "out"
    out.mkdir(exist_ok=True)
    data = json.dumps(rec, indent=1, sort_keys=True).encode()
    if rec["exit_code"] != 0:
        # review fix: a failed pipeline publishes no result manifest, so recovery can never adopt it
        (out / "pipeline-run.failed.json").write_bytes(data)
        return 3
    (out / "pipeline-run.json").write_bytes(data)
    files = {"pipeline-run.json": "sha256:" + hashlib.sha256(data).hexdigest()}
    tmp = out / ".result.json.tmp"
    tmp.write_text(json.dumps({"files": files, "work": str(FactoryPaths(root).work / a.case)}))
    os.replace(tmp, out / "result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
