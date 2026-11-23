"""What a project's `pipeline.yaml` declares, in the shape the case tests assert on (J04).

Until J04 these tests read `dvc.yaml`: `stages[name]["deps"]` was every file a stage depends on (its code, the
case adapter files, the contract, manifests and the upstream outputs). In the pipeline spec the same set is
`code_deps` plus `inputs`, so `stage_deps` returns that, keyed the same way.
"""

from __future__ import annotations

from pathlib import Path

from mlops_factory.orchestration.spec import load_spec


def stage_deps(root: Path, case: str) -> dict[str, dict[str, list[str]]]:
    """`{stage: {"deps": code deps + inputs, "params": ..., "outs": ...}}` of the project's spec."""
    return {
        st.name: {
            "deps": [*st.code_deps, *st.inputs],
            "params": list(st.params),
            "outs": list(st.outputs),
        }
        for st in load_spec(root, case).stages
    }
