/**
 * The write operations of the console (Y06): their request bodies, their answers and the guards that check an
 * answer before a screen shows it.
 *
 * These routes are served through `create_app(routers=...)`, not by the read router, so they are not part of
 * the OpenAPI document the typed client is generated from (the read API stays GET only and its tests say so).
 * The shapes below are therefore written by hand, and `tests/unit/test_y06_actions.py` /
 * `tests/integration/test_y06_actions.py` compare their field names with the backend's response models
 * (`OPERATION_RESPONSE_FIELDS`), so a field added on one side only fails a test.
 *
 * Rules (ADR-0071, docs/design/17-management-console.md section 4):
 * - every operation carries the actor token again (`token`): the policy re-authenticates it. It is typed into a
 *   password field, sent once and kept nowhere (this module has no state);
 * - every operation carries a request id: the same id with the same content is a replay, never a second effect;
 * - no field can hold a message, an image, a customer history or a label: ids and digests match a pattern, a
 *   review decision takes a reason *code*, and `reason` is one bounded line of plain text.
 */

export const OPERATION_NAMES = [
  "stop",
  "resume",
  "cancel_job",
  "cancel_workflow",
  "permit_preview",
  "permit_issue",
  "permit_revoke",
  "review_decide",
] as const;
export type OperationName = (typeof OPERATION_NAMES)[number];

export type Outcome = "done" | "already_done" | "replayed";
const OUTCOMES: readonly string[] = ["done", "already_done", "replayed"];
export const RESULT_CODES = [
  "set",
  "clear",
  "planned",
  "reserved",
  "running",
  "succeeded",
  "failed",
  "cancelled",
  "lost",
  "cancel_requested",
  "already_finished",
  "revoked",
  "held",
  "rejected",
] as const;
export type ResultCode = (typeof RESULT_CODES)[number];
export const CASE_NAMES = ["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"] as const;
export type OperationCase = (typeof CASE_NAMES)[number];

export const HOLD_REASONS = ["needs_context", "unsure", "escalate"] as const;
export const REJECT_REASONS = ["input_insufficient", "input_unavailable", "out_of_scope", "duplicate"] as const;
export type ReviewReason = (typeof HOLD_REASONS)[number] | (typeof REJECT_REASONS)[number];

/** The patterns of the backend's request models (`mlops_factory.console.actions`). */
export const PATTERNS = {
  requestId: /^[a-z0-9][a-z0-9._:-]{7,127}$/,
  digest: /^sha256:[0-9a-f]{64}$/,
  jobId: /^job-[0-9a-f]{16}$/,
  permitId: /^permit-[0-9a-f]{16}$/,
  itemId: /^ri-[0-9a-f]{24}$/,
  workflowId: /^pipeline-[a-z]+-[0-9]{10}-[0-9]{10}-[0-9]{9}$/,
  releaseId: /^rel-[0-9a-f]{64}$/,
} as const;
export const MAX_REASON_CHARS = 200;
export const MIN_REASON_CHARS = 3;

/** The one bounded free text of the operations: plain, printable, not token-shaped. */
export function reasonProblem(text: string): string | null {
  const trimmed = text.trim();
  if (trimmed.length < MIN_REASON_CHARS) return `at least ${String(MIN_REASON_CHARS)} characters`;
  if (trimmed.length > MAX_REASON_CHARS) return `at most ${String(MAX_REASON_CHARS)} characters`;
  // eslint-disable-next-line no-control-regex -- control characters are exactly what is refused here
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) return "plain text on one line";
  if (/fct_[A-Za-z0-9_-]{16,}/.test(trimmed)) return "looks like a token: never type a token here";
  return null;
}

/** A fresh id for one operation (lowercase, matches the backend's pattern). */
export function newRequestId(tag: string): string {
  const id = `${tag}-${globalThis.crypto.randomUUID()}`.toLowerCase();
  return id.length <= 128 ? id : id.slice(0, 128);
}

// ----------------------------------------------------------------------------- request bodies (wire names)

/** What every operation sends (the token is re-authentication; the id makes a resend a replay). */
export interface Reauth {
  readonly token: string;
  readonly request_id: string;
}
export interface Reasoned extends Reauth {
  readonly reason: string;
}
export interface CancelJobBody extends Reasoned {
  readonly job_id: string;
}
export interface CancelWorkflowBody extends Reasoned {
  readonly workflow_id: string;
}
export interface PermitPreviewBody {
  readonly request_id: string;
  readonly candidate: string;
  readonly evaluation_report: string;
}
export interface PermitIssueBody extends Reauth {
  readonly candidate: string;
  readonly evaluation_report: string;
  readonly case: OperationCase;
  readonly review: string;
  readonly expected_current_release: string | null;
  readonly expiry_hours: number | null;
}
export interface PermitRevokeBody extends Reasoned {
  readonly permit_id: string;
}
export interface ReviewDecideBody extends Reauth {
  readonly item_id: string;
  readonly expected_revision: number;
  readonly action: "hold" | "reject";
  readonly reason: ReviewReason;
}

// ----------------------------------------------------------------------------- answers

/** What a carried-out operation did (codes, ids and digests: no free text). */
export interface ActionResult {
  readonly operation: OperationName;
  readonly outcome: Outcome;
  readonly at: string;
  readonly target: string | null;
  readonly result: ResultCode | null;
  readonly permit_id: string | null;
  readonly permit_digest: string | null;
  readonly expires_at: string | null;
  readonly candidate: string | null;
  readonly evaluation_report: string | null;
  readonly jobs_handled: number | null;
}

/** The review packet of one report: what the permit would be bound to. */
export interface PermitPreview {
  readonly review: string;
  readonly candidate: string;
  readonly evaluation_report: string;
  readonly case: OperationCase;
  readonly verdict: "pass" | "fail" | "inconclusive" | null;
  readonly current_release: string | null;
  readonly issuable: boolean;
  readonly problem_count: number;
  readonly problems: { readonly error: string; readonly reasons: readonly string[] } | null;
  readonly settings_set: boolean;
  readonly default_expiry_hours: number | null;
  readonly max_expiry_hours: number | null;
  readonly at: string;
}

/** The field names of each answer; the Python tests compare them with the backend's response models. */
export const OPERATION_RESPONSE_FIELDS = {
  ActionResponse: [
    "operation",
    "outcome",
    "at",
    "target",
    "result",
    "permit_id",
    "permit_digest",
    "expires_at",
    "candidate",
    "evaluation_report",
    "jobs_handled",
  ],
  PermitPreviewResponse: [
    "review",
    "candidate",
    "evaluation_report",
    "case",
    "verdict",
    "current_release",
    "issuable",
    "problem_count",
    "problems",
    "settings_set",
    "default_expiry_hours",
    "max_expiry_hours",
    "at",
  ],
} as const;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
const text = (v: unknown): v is string => typeof v === "string" && v !== "";
const textOrNull = (v: unknown): v is string | null => v === null || text(v);
const matches = (re: RegExp) => (v: unknown) => typeof v === "string" && re.test(v);
const digestOrNull = (v: unknown): v is string | null => v === null || matches(PATTERNS.digest)(v);
const oneOf = (allowed: readonly string[]) => (v: unknown) => typeof v === "string" && allowed.includes(v);
const exactKeys = (v: Record<string, unknown>, names: readonly string[]) =>
  Object.keys(v).length === names.length && names.every((n) => n in v);

export function isActionResult(value: unknown): value is ActionResult {
  return (
    isObject(value) &&
    exactKeys(value, OPERATION_RESPONSE_FIELDS.ActionResponse) &&
    oneOf(OPERATION_NAMES)(value.operation) &&
    oneOf(OUTCOMES)(value.outcome) &&
    text(value.at) &&
    textOrNull(value.target) &&
    (value.result === null || oneOf(RESULT_CODES)(value.result)) &&
    (value.permit_id === null || matches(PATTERNS.permitId)(value.permit_id)) &&
    digestOrNull(value.permit_digest) &&
    textOrNull(value.expires_at) &&
    digestOrNull(value.candidate) &&
    digestOrNull(value.evaluation_report) &&
    (value.jobs_handled === null || (typeof value.jobs_handled === "number" && Number.isInteger(value.jobs_handled)))
  );
}

function isProblems(value: unknown): boolean {
  return (
    value === null ||
    (isObject(value) &&
      text(value.error) &&
      Array.isArray(value.reasons) &&
      value.reasons.every((r) => typeof r === "string"))
  );
}

export function isPermitPreview(value: unknown): value is PermitPreview {
  return (
    isObject(value) &&
    exactKeys(value, OPERATION_RESPONSE_FIELDS.PermitPreviewResponse) &&
    matches(PATTERNS.digest)(value.review) &&
    matches(PATTERNS.digest)(value.candidate) &&
    matches(PATTERNS.digest)(value.evaluation_report) &&
    oneOf(CASE_NAMES)(value.case) &&
    (value.verdict === null || oneOf(["pass", "fail", "inconclusive"])(value.verdict)) &&
    (value.current_release === null || matches(PATTERNS.releaseId)(value.current_release)) &&
    typeof value.issuable === "boolean" &&
    typeof value.problem_count === "number" &&
    isProblems(value.problems) &&
    typeof value.settings_set === "boolean" &&
    (value.default_expiry_hours === null || typeof value.default_expiry_hours === "number") &&
    (value.max_expiry_hours === null || typeof value.max_expiry_hours === "number") &&
    text(value.at)
  );
}

/** The words a screen says for each outcome (the same table everywhere). */
export const OUTCOME_TEXT: Readonly<Record<Outcome, string>> = {
  done: "Done",
  already_done: "Already in that state: nothing was changed",
  replayed: "This request was already carried out: nothing was done again",
};
