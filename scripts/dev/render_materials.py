"""Render docs/dev/materials.md from docs/dev/materials.yaml (K03, ADR-0066).

Usage:  uv run --frozen python scripts/dev/render_materials.py          # write the table
        uv run --frozen python scripts/dev/render_materials.py --check  # exit 1 if it is out of date
"""

from __future__ import annotations

import sys
from pathlib import Path

from mlops_factory.testing.materials import TABLE_PATH, load, render_markdown

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str]) -> int:
    text = render_markdown(load(ROOT))
    target = ROOT / TABLE_PATH
    if "--check" in argv:
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            print(f"{TABLE_PATH} is out of date; run scripts/dev/render_materials.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(text, encoding="utf-8")
    print(f"wrote {TABLE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
