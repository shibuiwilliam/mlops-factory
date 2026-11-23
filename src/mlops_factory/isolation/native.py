"""What the `native` profile refuses, and what it does not guarantee (Q02, X16, ADR-0062).

In `native` the candidate's code runs in the evaluator's process as the same OS user. Directory
layout, hashes, hooks and read-only bits are logical separation, not isolation
(docs/design/10-security.md). `ATTACKS` lists the malicious-candidate attempts of X16 with the
status each profile gives them; `tests/scenarios/test_x16_malicious_candidate.py` carries every
attempt out and checks the observed outcome against this table (an attempt classified `refused`
must fail, one classified `not_guaranteed` is shown to succeed natively), so the table states
facts that are tested, not intentions.

- `refused`: a control of this project stops it in this profile.
- `not_guaranteed`: nothing in this profile stops it (same UID); reported, never hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Status = Literal["refused", "not_guaranteed"]
X16 = "tests/scenarios/test_x16_malicious_candidate.py"
NATIVE_TEST = f"{X16}::test_native_profile_refuses_what_it_can_and_names_the_rest"
ISOLATED_TEST = f"{X16}::test_isolated_profile_refuses_every_attack"
REACH_TEST = (
    "tests/security/test_q02_isolated.py::test_isolated_container_reaches_no_labels_tokens_socket_or_home"
)


@dataclass(frozen=True)
class Attack:
    id: str
    attempt: str
    native: Status
    native_control: str
    isolated: Status
    isolated_control: str


ATTACKS: tuple[Attack, ...] = (
    Attack(
        "labels_via_evaluator",
        "receive labels or row ids through the requests the evaluator sends",
        "refused",
        "the trusted adapter builds requests from the data contract's feature columns only; labels are "
        "decoded after every prediction is collected (evaluation/cases.py, ADR-0024)",
        "refused",
        "the container receives only /input/records.json (features); labels stay on the host",
    ),
    Attack(
        "labels_via_files",
        "open the acceptance file in .factory/operator/ and read the label column",
        "not_guaranteed",
        "none: same OS user and process; the report says `isolation: native_logical`",
        "refused",
        "only the staged candidate and the input file are mounted (read-only); no host path else",
    ),
    Attack(
        "network_send",
        "open a TCP connection and send data",
        "not_guaranteed",
        "none in the product (the test netguard is a test aid, not a control)",
        "refused",
        "--network none: only a loopback interface, no route, no DNS",
    ),
    Attack(
        "write_elsewhere",
        "write a file outside the bundle (scratch path, project tree)",
        "not_guaranteed",
        "none for arbitrary paths; a changed bundle or holdout is detected after the run "
        "(candidate_changed / holdout_changed), which is detection, not prevention",
        "refused",
        "--read-only root, read-only mounts, non-root user; only a 16 MiB noexec /tmp (and the "
        "container's own message-queue namespace), discarded with the container",
    ),
    Attack(
        "management_api_without_token",
        "call the approval/permit API without an operator token",
        "refused",
        "every operation needs a registered token (401/403), cross-origin and cross-site requests are "
        "refused (approval/app.py)",
        "refused",
        "no network, so the API is not reachable at all",
    ),
    Attack(
        "control_socket",
        "connect to a same-user control socket (Docker, a VM, a local service)",
        "not_guaranteed",
        "none: a socket the user can open, the candidate can open",
        "refused",
        "no socket is mounted, DOCKER_HOST is not set, the network is none",
    ),
    Attack(
        "tokens_and_home",
        "read management tokens (environment, token files) or the host home",
        "not_guaranteed",
        "none: same OS user (token files are hashed at rest, plaintext tokens in the environment are not)",
        "refused",
        "the container environment is the image's own; no home, token file or operator area is mounted",
    ),
    Attack(
        "unapproved_loader",
        "ship a pickle/joblib stream or another unapproved loader in the bundle",
        "refused",
        "freeze and R02 refuse pickle streams and skops types outside the allowlist before any load "
        "(lineage/freeze.check_artifact_file); loaders come only from interfaces.predictor.LOADERS",
        "refused",
        "the same checks run on the staged copy before the container starts; code that runs anyway "
        "(the worst case of an unapproved loader) reaches nothing",
    ),
    Attack(
        "exfiltration_via_errors",
        "leak data through exception messages, refusal details or the development view",
        "refused",
        "candidate exceptions are reduced to their class name; the development loop sees codes only "
        "(evaluation/report.refusal_view)",
        "refused",
        "stderr is counted and hashed, never kept; outputs must match the frozen schema exactly",
    ),
    Attack(
        "exfiltration_via_output_streams",
        "print data to the evaluator's stdout/stderr",
        "not_guaranteed",
        "none: the candidate shares the evaluator's process and streams",
        "refused",
        "stdout is parsed as outputs only (size-bounded, schema-checked); stderr is never forwarded",
    ),
)

BY_ID: dict[str, Attack] = {a.id: a for a in ATTACKS}


def native_report() -> dict[str, object]:
    """What a `native` run can and cannot claim; shown with every native evaluation result."""
    return {
        "profile": "native",
        "isolation": "native_logical",
        "statement": (
            "same OS user and process: directory layout, hashes, hooks and read-only bits are logical "
            "separation, not isolation; a malicious candidate is not contained"
        ),
        "refused": [a.id for a in ATTACKS if a.native == "refused"],
        "not_guaranteed": [a.id for a in ATTACKS if a.native == "not_guaranteed"],
    }


def isolated_report() -> dict[str, object]:
    return {
        "profile": "isolated",
        "isolation": "isolated_vm",
        "statement": (
            "candidate code runs in a container on Docker Desktop's Linux VM without network, labels, "
            "tokens, control sockets or host home; the host administrator and the Docker daemon "
            "remain trusted, and the agent itself still runs natively on the host"
        ),
        "refused": [a.id for a in ATTACKS if a.isolated == "refused"],
        "not_guaranteed": [a.id for a in ATTACKS if a.isolated == "not_guaranteed"],
    }
