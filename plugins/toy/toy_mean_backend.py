"""A synthetic toy plugin of kind `backend` (P09; standard library only; for tests of the plugin host).

Reads `<input-dir>/rows.json` (`{"rows": [{"x": [number, ...]}, ...]}`) and writes
`<output-dir>/predictions.json` (`{"predictions": [mean of x, ...]}`), plus `<output-dir>/process.json`
describing its own process (pid, interpreter flags, the names of its environment variables, never their
values) so that tests can check the isolation. It exchanges files only and imports nothing outside the
standard library. It is not a model: the "prediction" is the mean of the given numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="toy-mean-backend")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    rows = json.loads((Path(args.input_dir) / "rows.json").read_text(encoding="utf-8"))["rows"]
    predictions = [sum(row["x"]) / len(row["x"]) if row["x"] else 0.0 for row in rows]
    out = Path(args.output_dir)
    (out / "predictions.json").write_text(json.dumps({"predictions": predictions}), encoding="utf-8")
    process = {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "isolated": sys.flags.isolated,
        "ignore_environment": sys.flags.ignore_environment,
        "no_user_site": sys.flags.no_user_site,
        "no_site": sys.flags.no_site,
        "safe_path": sys.flags.safe_path,
        "dont_write_bytecode": sys.flags.dont_write_bytecode,
        "env_keys": sorted(os.environ),
        "cwd": os.getcwd(),
        "pickle_loaded": "pickle" in sys.modules,
    }
    (out / "process.json").write_text(json.dumps(process), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
