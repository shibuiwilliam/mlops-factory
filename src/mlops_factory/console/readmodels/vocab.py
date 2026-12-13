"""Closed vocabularies of the read API (Y02): what a note, a dimension or a value may say.

A response string is one of: a digest, a text-digest marker (`text-sha256:<16 hex>`, what anything
else becomes), a time, a structured identifier (`job-<16 hex>`), or a word of a vocabulary below. A
string that is none of these is never shown: it is replaced by the marker of its UTF-8 bytes. So a
value that a person or a client could write (a sentence, a URL, a token, a word like `spam`) cannot
reach a response through a note or a dimension, whatever the dashboard or the ledger holds. The
vocabularies are the project's own enumerations (states, kinds, cases, failure classes ...); a word
that is not in the vocabulary of its dimension is shown as a marker, which is honest and stable.
"""

from __future__ import annotations

import re

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.caseids import active as active_case
from mlops_factory.caseids import all_known_names, legacy_names, record_names
from mlops_factory.layout import DATA_CARDS_DIR, REPORT_CARDS_DIR

# The names a record of a case may carry: a record written before the case ids were renamed (ADR-0086) holds
# the old name (`anomaly`), a later one the new (`anomaly_demo`). The console shows both under the one case in
# use: `case_word` maps either name to it, `case_names` gives the names to select the records of a case by.
CASE_RECORD_NAMES: tuple[str, ...] = (*legacy_names(), *CASES)


def case_word(raw: object) -> str | None:
    """The case (its id in use) a record names, whichever of its two names the record holds; else None.

    Exact: no trimming, no folding. What is not a built-in case's name is None (never shown as a case)."""
    return active_case(raw) if isinstance(raw, str) and raw in all_known_names() else None


def case_names(case: str) -> tuple[str, ...]:
    """Every name the records of `case` may carry (the old and the new), to select them by."""
    return record_names(case)


# `pipeline-<case>-<10>-<10>-<9>`: a workflow of the old name of a case is a workflow of that case
WORKFLOW_PATTERN = "pipeline-(?:" + "|".join(CASE_RECORD_NAMES) + ")-[0-9]{10}-[0-9]{10}-[0-9]{9}"

TEXT_MARKER = re.compile(r"text-sha256:[0-9a-f]{16}")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})"
)
UPSTREAM = re.compile(r"http://127\.0\.0\.1:[0-9]{1,5}")
NUMBER = re.compile(r"[0-9]{1,9}")
JOB_ID = re.compile(r"job-[0-9a-f]{16}")
OP_ID = re.compile(r"op-[0-9a-f]{32}")
PERMIT_ID = re.compile(r"permit-[0-9a-f]{16}")
RELEASE_ID = re.compile(r"rel-[0-9a-f]{64}")
# A strict name: lower-case words joined by `-` (at most 8 words, 64 characters; see `is_name`). A word is
# `[a-z0-9]+` or the id of a case (`anomaly_demo`): that is the only place an underscore is allowed (the
# registry and trial names, the request and loop ids carry the case id). No dot, slash or space.
NAME_WORD = "(?:" + "|".join(CASES) + "|[a-z0-9]+)"
NAME_PATTERN = NAME_WORD + "(?:-" + NAME_WORD + "){0,7}"
STRICT_NAME = re.compile(NAME_PATTERN)
SCHEMA_NAME = re.compile(r"factory\.[a-z0-9_.]{1,60}/v[0-9]{1,3}")

STRUCTURED = (DIGEST, TEXT_MARKER, TIME, UPSTREAM, NUMBER, JOB_ID, OP_ID, PERMIT_ID, RELEASE_ID)

# a secret-shaped or token-shaped string is never a name, whatever its characters
SECRET_WORD = re.compile(
    r"(?i)(^|[-_.])(sk|pk|rk|ghp|gho|ghu|ghs|github|xox[a-z]|akia|eyj|bearer|token|secret|passw[a-z]*"
    r"|apikey|api-key)([-_.]|$)|eyJ"
)
SECRET_SHAPE = re.compile(SECRET_WORD.pattern + r"|[0-9a-f]{24,}")  # (a name is not a long hex run either)

# the exact fixed phrases of obs.dashboard.collect (a test lists them from its source)
DASHBOARD_PHRASES: tuple[str, ...] = (
    "(errors+timeouts)/attempts",
    "4xx: input refused",
    "a settled charge reported this amount as unknown",
    "answered attempts (one event per record; record 0 counts the attempt)",
    "assigned arm kept (ITT)",
    "audit frames; estimate by F02 (labeling.estimates)",
    "candidate manifest (R02)",
    "candidate not in the lineage store",
    "client-side estimate, not a bill",
    "cohort status unknown",
    "cohorts mix live and simulated predictions: not measured as either",
    "content does not match its digest",
    "drift report (O02)",
    "drift reports (O02)",
    "due cohorts lack label coverage",
    "due cohorts only",
    "due, but no label has arrived",
    "evaluation contract (primary metric)",
    "evaluation report (G02)",
    "evaluation report not stored",
    "failure_class timeout",
    "first transition to running of each job",
    "inconclusive: too few resolved audit items or low response",
    "joined by the request key",
    "joined with ab_assignments by subject (counts only, no values)",
    "joined with ab_predictions by prediction id",
    "joined with reservations and charges",
    "joined with review_selections and review_decisions; items and decisions by as_of",
    "metric undefined on these labels",
    "nearest-rank",
    "never exported",
    "no analysis run",
    "no audit item resolved yet",
    "no candidate named",
    "no cohort is due yet (label delay)",
    "no digest named",
    "no drift report for this case",
    "no estimated Claude cost recorded",
    "no events",
    "no export file found",
    "no job",
    "no job waiting",
    "no label has arrived",
    "no mature cohort yet",
    "no observations",
    "no ok prediction",
    "no open reservation",
    "no operations loop",
    "no outcome recorded",
    "no random audit sample",
    "no recorded coverage decision: maturity is not decided",
    "no recorded coverage decision: no cohort is mature",
    "no release recorded",
    "no review item",
    "plan unreadable",
    "planned or reserved, not started",
    "prediction event export (JSONL)",
    "provenance per request key (see the provenance rule)",
    "random audit, inverse-probability weighted (Hajek)",
    "release record (S04/S05)",
    "reserved, not settled",
    "router or upstream timeout",
    "router records (pruned after the router's recovery window); provenance by request key",
    "settled reservations (W03); each once",
    "still live: the router record was pruned (24 h), dropped, or the worker was called directly",
    "table missing in this ledger (older ledger)",
    "the record names none",
    "the run has not started",
    "trace failed",
    "unreadable",
    "worker 504 (inference timeout)",
)
# fixed phrases of this package and of the dashboard's templated notes (`NOTE_TEMPLATES`)
OWN_PHRASES: tuple[str, ...] = (
    "nearest-rank p95 is the maximum (fewer than 20 observations)",
    "section failed",
    "ledger not read",
    "mature cohorts counted",
    "includes jobs still waiting: the time waited so far (a lower bound)",
    "some charges unknown: the known part is a lower bound",
    "the report names none",
    "the candidate of the newest release record",
    "the switch is clear: nobody holds it set",
    "the stop flag was never set",
    "the stop flag is not readable",
    "no route published",
    "no candidate frozen",
    "no candidate store",
    "no experiment contract of this case",
    "no improvement request",
    "no running job",
    "no items",
    "never run online",
    "no exit code recorded",
    "no process recorded",
    "no registry entry recorded",
    "no registry version recorded",
    "pending: no Model Card was generated",
    "pending: no explanation report is attached",
    "no explanation report",
    "the worst status among the attached reports; a diagnostic, not an acceptance criterion",
    "candidate.v1 records no backend: the per-case predictor it was frozen for loads it",
    "the dashboard has no row for this section",
    "the dashboard has no row of this project for this section",
    "the operation names none",
    "the permit's times do not parse",
    "a retained release serves only the unfinished keys of its generation",
    "the document is listed by its digest only: no field of it is shown",
    "the list is longer than what was read: only the newest documents were read",
    "one stored row cannot be read",
    "the table or the ledger cannot be read",
    "candidate documents (candidate-v1, candidate-v2)",
    "explanation reports attached to candidates",
    "Model Card (R02)",
    "contract document",
    "contract document that does not parse",
    "experiment contract (models and roles)",
    "experiment contract that does not parse",
    "route document (S04/S05)",
    "route document that does not parse",
    "dashboard read model (O01)",
    "newest candidate",
    "the newest release serves another model of this case",
    "the stored permit has no readable time",
    "the permit named by an online experiment",
    # workflow views (Y05)
    "stage run record (runner)",
    "cache hit: reused from the stage cache, nothing ran",
    "the Temporal server is not running: workflow history is not live",
    "recorded process alive; gRPC not probed",
    "the Temporal server record names no loopback UI address",
    "the Temporal server state cannot be established",
    "dev value of a search trial: optimistic after selection, not an acceptance result",
    "asynchronous job store",
    "the job store does not exist: the job API was not used here",
    # quick modeling runs (Y31)
    "quick run manifest",
    "quick run report summary",
    "quick modeling: valid value of a search-stage model, optimistic after selection",
    "quick modeling: dev result, the test split was used once",
    # the MLflow tracking store (Y32)
    "MLflow tracking store (read only)",
    "the MLflow store does not exist: nothing was recorded here",
    "the MLflow store cannot be read",
    "dev or valid value of the tracking store: optimistic after selection",
    "recorded value is not a number (NaN)",
    "recorded value is infinite",
    # evaluation reports (Y33)
    "acceptance evaluation value: computed by the evaluator on the acceptance split",
    "recorded value of a report that no matching ledger row backs: who computed it is not known",
    "recorded value of a report that records a test hook: not current acceptance evidence",
    "the candidate documents cannot be read",
    "the evaluation report holds no value",
    # one experiment loop (Y34)
    "dev value of a loop trial: optimistic after selection, not an acceptance result",
    "the loop has more events than were read",
    "an event of this loop cannot be read: this number may be incomplete",
    "a stored value outside what the console shows",
    # data manifests, cards and case runs (Y35)
    "data manifest files (read only)",
    "card files (read only)",
    "case run records of the control ledger (read only)",
    "more ledger records exist than were read",
    "refused or unreadable: not read",
    "ledger records that cannot be assigned exist: this number is not known",
    "the Model Card file is not read: a link, another kind of file, a second name or too large",
    "an explanation report cannot be read: which candidate it belongs to is not known",
    "unfaithful is the worst status there is; another report cannot be read or used",
    "a read report says faithful; another report cannot be read or used, so the worst status is not known",
    "a read report says inconclusive; another report cannot be read or used, "
    "so the worst status is not known",
    # the Inference supplement (Y36)
    "at least this many: records that cannot be assigned or used may belong here",
    "not established: records that cannot be assigned or used may belong here",
    "not shown: a record this value rests on may be missing or cannot be used",
    "several candidates, or one that cannot be read",
    "the store of these records does not exist: nothing was recorded",
    "more records than the console aggregates: not computed",
    "given only when the ledger holds more attempts than are aggregated",
    "given only when a store holds more jobs than are counted",
    "the online explanation log does not exist: nothing was logged",
    "a job of this group records no number of failed rows",
    "inference attempts of the control ledger (read only)",
    "batch jobs of the control ledger (read only)",
    "online explanation log (read only)",
    # the Activity time series and the Overview counts (Y37)
    "activity time series: run records (read only)",
    "the source of these runs cannot be read",
    "not established: only the newest runs were read",
    "not established: not every event was read, so the runs cannot be counted",
    "not established: whether a loop searches parameters cannot be read",
    "not established: a record cannot be read, so it may be a recent run",
    "quick runs created in the last 7 days",
    # what is running now (Y39)
    "not established: a run is recorded as running but its lease or deadline has passed",
    # where the MLflow UI is (Y41): the server record and its process, never a call
    "the recorded MLflow server process is alive; the server was not called",
    "the MLflow server is not running: no link is offered",
    "the MLflow server record is stale: its process is gone, so no link is offered",
    "the MLflow server record cannot be read: no link is offered",
    "the recorded process could not be shown to be this project's MLflow server: no link is offered",
    # where the Temporal UI is (Y42): the server record and its process, never a call
    "the recorded Temporal server process is alive; the server was not called",
    "the Temporal server is not running: no link is offered",
    "the Temporal server record is stale: its process is gone, so no link is offered",
    "the Temporal server record cannot be read: no link is offered",
    "the recorded process could not be shown to be this project's Temporal server: no link is offered",
)
NOTE_PHRASES: tuple[str, ...] = tuple(dict.fromkeys(DASHBOARD_PHRASES + OWN_PHRASES))
NOTE_TEMPLATES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"n=[0-9]+ < 20: nearest-rank p95 is the maximum"),
        "nearest-rank p95 is the maximum (fewer than 20 observations)",
    ),
    (re.compile(r"section failed: [A-Za-z0-9_]+"), "section failed"),
    (re.compile(r"ledger not read: .*"), "ledger not read"),
    (re.compile(r"[0-9]+ mature cohort\(s\)"), "mature cohorts counted"),
    (
        re.compile(r"includes [0-9]+ job\(s\) still waiting: the time waited so far \(a lower bound\)"),
        "includes jobs still waiting: the time waited so far (a lower bound)",
    ),
    (
        re.compile(r"[0-9]+ charge\(s\) unknown; known part .* is a lower bound"),
        "some charges unknown: the known part is a lower bound",
    ),
    (re.compile(r"the report names no [a-z_]+"), "the report names none"),
)

# -- the models of each case (Y14): the ids the case's experiment contracts name (`experiment` and
# `experiment.v2`, baseline first). The vocabulary of the `model` query; a test compares it with the
# contracts, with `cases.<case>.MODELS` and with the candidates' `model_id`.
CASE_MODELS: dict[str, tuple[str, ...]] = {
    "anomaly_demo": ("robust-distance", "iforest"),
    "fraud_demo": ("amount-rule", "logreg-weighted", "hgb-weighted", "xgboost", "lightgbm"),
    "forecast_demo": ("seasonal-naive", "hgb-lag", "xgboost", "lightgbm"),
    "recommendation_demo": ("popularity", "item-cosine", "svd-32"),
    "vision_demo": ("linear-pixels", "small-cnn", "mobilenetv3-transfer"),
    "nlp_demo": ("tfidf-logreg", "minilm-logreg"),
}
ALL_MODELS: tuple[str, ...] = tuple(dict.fromkeys(m for models in CASE_MODELS.values() for m in models))
assert tuple(CASE_MODELS) == tuple(CASES), "CASE_MODELS must list the factory's cases in order"

# -- dimension vocabularies (the project's own enumerations)
JOB_STATES = ("planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost")
OP_STATES = (
    "started",
    "green_ready",
    "checked",
    "shadowed",
    "admitted",
    "switching",
    "routed",
    "recorded",
    "completed",
    "aborted",
    "rolled_back",
)
REQUEST_STATES = (
    "Contracted",
    "Exploring",
    "Frozen",
    "Evaluating",
    "Rejected",
    "Inconclusive",
    "WaitingHuman",
    "Deploying",
    "Operating",
    "Restored",
    "Stopped",
)
PERMIT_STATUSES = ("active", "used", "expired", "revoked", "not_yet_valid", "unknown")
FAILURE_CLASSES = (
    "timeout",
    "policy_denied",
    "abandoned",
    "not_run",
    "implementation_bug",
    "lost",
    "infrastructure_transient",
    "compute_resource",
    "interrupted",
    "runner_error",
    "waiting_human",
    "nonzero_exit",
    "data_error",
    "unknown",
)
OPERATIONS = (
    "train",
    "evaluate",
    "inspect",
    "submit_trial",
    "get_job",
    "cancel_job",
    "freeze",
    "tune",
    "predict",
    "batch_predict",
    "pipeline",
    "stage",
    "export",
    "explain",
    "drift",
    "workflow",
)
STOP_KINDS = ("stopped", "emergency", "ended", "start_failed", "revoked", "inconsistent")
YES_NO = ("yes", "no")
_ALL_STATES = frozenset({*JOB_STATES, *OP_STATES, *REQUEST_STATES})

DIM_VOCAB: dict[str, frozenset[str]] = {
    "case": frozenset(CASES),
    "state": _ALL_STATES,
    "to_state": _ALL_STATES,
    "status": frozenset(PERMIT_STATUSES),
    "kind": frozenset({"deploy", "rollback", "reconcile", "uncertainty", "random_audit"}),
    "alias_state": frozenset({"none", "pending", "done", "failed", "skipped"}),
    "failure_class": frozenset(FAILURE_CLASSES),
    "operation": frozenset(OPERATIONS),
    "cancel_requested": frozenset(YES_NO),
    "current": frozenset(YES_NO),
    "online": frozenset(YES_NO),
    "layer": frozenset({"worker", "router"}),
    "provenance": frozenset({"live", "simulated", "mixed"}),
    "role": frozenset({"current", "retained", "control", "treatment", "baseline", "comparison"}),
    "arm": frozenset({"control", "treatment"}),
    "stop_kind": frozenset(STOP_KINDS),
    "run_state": frozenset({"started", "stopped", "superseded", "not_started"}),
    "evidence": frozenset({"online", "simulated", "replay", "offline"}),
    "family": frozenset({"operational", "release", "quality", "experiment", "human", "budget", "ledger"}),
    "name": frozenset({"stop"}),
    "scope": frozenset({"claude", "kill_switch", "session:claude"}),
    "dimension": frozenset({"llm_usd_estimated", "cpu_hours", "trials", "minutes"}),
    "coverage_policy": frozenset({"undecided", "decided", "recorded", "default"}),
    "config_status": frozenset({"default", "calibrated", "decided", "pending"}),
    "target": frozenset({"unattributed"}),
    "failed": frozenset(
        {
            "serving",
            "exports",
            "releases",
            "labels_and_quality",
            "drift",
            "experiments",
            "review",
            "operations",
            "queues",
            "budget",
        }
    ),
}
# dimensions whose value is an identifier of a known shape (anything else is a marker)
_TIMES = (
    "created_at",
    "updated_at",
    "heartbeat_at",
    "ended_at",
    "started_at",
    "stopped_at",
    "registered_at",
    "issued_at",
    "expires_at",
    "revoked_at",
    "used_at",
    "written_at",
    "recorded_at",
    "last_changed_at",
    "watermark",
    "window_end",
)
DIM_SHAPES: dict[str, tuple[re.Pattern[str], ...]] = {
    "job_id": (JOB_ID,),
    "op_id": (OP_ID,),
    "permit_id": (PERMIT_ID,),
    "release_id": (RELEASE_ID,),
    "from_release": (RELEASE_ID,),
    "to_release": (RELEASE_ID,),
    "used_by_release": (RELEASE_ID,),
    "candidate": (DIGEST,),
    "plan_digest": (DIGEST,),
    "permit_digest": (DIGEST,),
    "evaluation_report": (DIGEST,),
    "plan_version": (NUMBER,),
    "target": (RELEASE_ID, DIGEST),
    "upstream": (UPSTREAM,),
    **{n: (TIME,) for n in _TIMES},
}
# dimensions written by people or clients: only ever shown as a marker
DIM_ALWAYS_MARKER = frozenset(
    {
        "limit_source",
        "experiment_id",
        "incident",
        "stream",
        "loop",
        "target",
        "signal",
        "effect",
        "metric",
        "approved_by",
        "set_by",
        "last_changed_by",
    }
)
DIM_NAMES: tuple[str, ...] = tuple(sorted({*DIM_VOCAB, *DIM_SHAPES, *DIM_ALWAYS_MARKER}))

# the only words a measured string value may be, by metric (a value of another metric is a marker)
VALUE_VOCAB: dict[str, frozenset[str]] = {
    "kill_switch": frozenset({"set", "clear"}),
    "evaluation_verdict": frozenset({"pass", "fail", "inconclusive"}),
    "evaluation_isolation": frozenset({"native_logical", "isolated_vm"}),
    "inference_backend": frozenset(
        {"legacy", "sklearn", "xgboost", "lightgbm", "onnxruntime", "torch", "numpy"}
    ),
    "backend_format": frozenset(
        {"legacy", "skops", "ubjson", "json", "lightgbm_text", "onnx", "safetensors", "npz"}
    ),
    "explanation_status": frozenset({"faithful", "inconclusive", "unfaithful"}),
    # the words the A/B analysis emits (`abtest.report.Verdict`; a test compares them)
    "analysis_verdict": frozenset(
        {"winner", "no_detectable_difference", "inconclusive", "invalid", "mechanism_checked"}
    ),
    "verdict": frozenset(
        {"pass", "fail", "inconclusive", "drift", "no_drift", "ok", "failed", "quality_failure"}
    ),
    **{
        f"{kind}_signal": frozenset({"no_drift", "drift", "inconclusive", "ok", "failed"})
        for kind in ("quality", "input", "prediction", "label_prior", "concept", "operational")
    },
    "profile": frozenset({"lite", "standard", "extended"}),
}
# metrics whose value is the name of a model or registry entry (a strict name, never secret-shaped)
NAME_METRICS = frozenset(
    {"candidate_model", "registry_model", "baseline_model", "comparison_model", "set_by", "last_changed_by"}
)
# metrics whose value is a digest, a time or a schema name
SHAPED_METRICS: dict[str, tuple[re.Pattern[str], ...]] = {
    "current_candidate": (DIGEST,),
    "newest_candidate": (DIGEST,),
    "model_card": (DIGEST,),
    "contract_digest": (DIGEST,),
    "contract_version": (SCHEMA_NAME,),
    "since": (TIME,),
    "last_changed_at": (TIME,),
}


_DIGIT_RUN = re.compile(r"[0-9]{6,}")
_LONG_DIGIT_RUN = re.compile(r"[0-9]{9,}")


def digit_heavy(text: str) -> bool:
    """Whether a name that could come from data holds an identifier, a card or a phone number: a run of
    six or more digits, also when spaces, dots or dashes split it (`4111 1111 1111 1111`), or nine or more
    digits when underscores split it too (`090_1234_5678`). A date such as `sales_2023_12_31` (eight
    digits) is not one."""
    return (
        _DIGIT_RUN.search(text) is not None
        or _DIGIT_RUN.search(re.sub(r"[ .\-]", "", text)) is not None
        or _LONG_DIGIT_RUN.search(re.sub(r"[ .\-_]", "", text)) is not None
    )


def is_name(text: str) -> bool:
    """A strict name: words joined by `-` (a word may be a case id), at most 64 characters, no secret."""
    return len(text) <= 64 and STRICT_NAME.fullmatch(text) is not None and SECRET_SHAPE.search(text) is None


def vocabulary_pattern() -> str:
    """The anchored pattern of every string a dimension may hold (the response type)."""
    words = sorted({w for v in DIM_VOCAB.values() for w in v}, key=lambda w: (-len(w), w))
    parts = [rx.pattern for rx in STRUCTURED] + [re.escape(w) for w in words]
    return "^(?:" + "|".join(parts) + ")$"


def note_pattern() -> str:
    parts = [re.escape(p) for p in sorted(set(NOTE_PHRASES), key=lambda p: (-len(p), p))]
    return "^(?:" + "|".join([*parts, TEXT_MARKER.pattern]) + ")$"


# -- source paths: a closed set of directories, then a digest-named file, a contract or a Model Card
PATH_WORDS: tuple[str, ...] = (
    "reports",
    "evaluation",
    "lineage",
    "docs",
    "candidate-v1",
    "candidate-v2",
    "explanation.report-v1",
    "drift",
    "model-cards",
    "exports",
    "events",
    "runtime",
    "routes",
    "cases",
    "history",
    "quick",  # Y31: `.factory/quick/<run id>/manifest.json`, `.factory/reports/quick/<run id>/summary.json`
    "mlflow",  # Y32: `.factory/mlflow/mlflow.db`
    "data",  # Y35: `.factory/data/manifests` (the directory of the manifests; no data body is a path here)
    "manifests",
    *CASE_RECORD_NAMES,
)
CONTRACT_KINDS = ("autonomy", "business", "data", "deployment", "evaluation", "experiment")
_PATH_FILE = (
    r"[0-9a-f]{64}\.json",  # a document or report named by its digest
    "(?:" + "|".join(CONTRACT_KINDS) + r")(?:\.v[0-9]{1,2})?\.yaml",  # a contract of a case
    r"[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9a-f]{16}\.md",  # a Model Card (model name, 16 hex of the digest)
    "(?:" + "|".join(CASE_RECORD_NAMES) + r")\.json",  # a route document
    r"[0-9]{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",  # a quick run's directory
    r"(?:manifest|summary)\.json",  # a quick run's manifest and report summary
    r"mlflow\.db",  # the MLflow tracking store (Y32)
)


# Y35: the directories the card writers fix below docs/ (a closed set, written out: no other path of docs/)
CARD_DIRECTORIES: tuple[str, ...] = (DATA_CARDS_DIR, *(f"{REPORT_CARDS_DIR}/{c}" for c in CASE_RECORD_NAMES))
# Y36: the asynchronous job store and the online explanation log (written out whole: nothing else below them,
# and their names join no other path)
INFERENCE_STORE_PATHS: tuple[str, ...] = (
    ".factory/inference-jobs/jobs.sqlite",
    ".factory/events/explanations",
)


def path_pattern() -> str:
    words = "|".join(re.escape(w) for w in sorted(PATH_WORDS, key=lambda w: (-len(w), w)))
    parts = "|".join([words, *_PATH_FILE])
    fixed = "|".join(re.escape(d) for d in (*CARD_DIRECTORIES, *INFERENCE_STORE_PATHS))
    rooted = r"(?:\.factory|contracts)(?:/(?:" + parts + r")){0,10}"
    return r"^(?:obs\.dashboard\.collect\.build|" + fixed + "|" + rooted + ")$"


PATH = re.compile(path_pattern())


def path_ok(text: str) -> bool:
    return PATH.fullmatch(text) is not None and SECRET_WORD.search(text) is None
