"""Entry point inside the isolated container (Q02). Copied into the staged candidate directory.

    python3 -I -B /candidate/runner.py /candidate/<bundle dir>

Runs as the candidate: everything here (and the case code it imports) is untrusted by the host,
which only reads the bounded stdout, checks it against the frozen output schema and never forwards
stderr. Inputs: `/input/records.json` (features only; no row id, no label). Output: one JSON array,
one object per record, nothing else on stdout. Exit 3: the predictor rejected records.

This module must not import anything from the host side: the container has only the staged code
(`/candidate/code`) and the image's locked third-party packages.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = "/candidate/code"
INPUT_FILE = "/input/records.json"
EXIT_REJECTED = 3


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: runner.py <bundle dir>\n")
        return 2
    bundle = Path(argv[1])
    sys.path.insert(0, CODE_DIR)
    from mlops_factory.contracts.manifests import CandidateManifest
    from mlops_factory.interfaces.predictor import InvalidInput, resolve_loader

    manifest = CandidateManifest.model_validate_json((bundle / "candidate.json").read_bytes())
    predictor = resolve_loader(manifest.case)(bundle, manifest)
    records = json.loads(Path(INPUT_FILE).read_bytes())
    batch = int(predictor.info.max_batch)
    outputs: list[object] = []
    try:
        for start in range(0, len(records), batch):
            outputs.extend(predictor.predict(records[start : start + batch]))
    except InvalidInput as exc:
        sys.stderr.write(f"rejected records: {len(exc.errors)} errors\n")
        return EXIT_REJECTED
    sys.stdout.write(json.dumps(outputs, allow_nan=False, separators=(",", ":")))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
