/**
 * The write operations of the console (Y06; no login since Y20/Y22, ADR-0073): their request bodies, their answers
 * and the guards that check an answer before a screen shows it.
 *
 * These routes are served through `create_app(routers=...)`, not by the read router, so they are not part of
 * the OpenAPI document the typed client is generated from (the read API stays GET only and its tests say so).
 * The shapes below are therefore written by hand, and `tests/unit/test_y06_actions.py` /
 * `tests/integration/test_y06_actions.py` compare their field names with the backend's response models
 * (`OPERATION_RESPONSE_FIELDS`), so a field added on one side only fails a test.
 *
 * Rules (ADR-0073 decision 9, docs/design/17-management-console.md section 4):
 * - no body carries a credential: the console runs an operation as the subject it resolved at its start (`GET
 *   /api/me` says who) and the CSRF value travels in a header (see `client.ts`), never in a body;
 * - every operation carries a request id: the same id with the same content is a replay, never a second effect;
 * - no field can hold a message, an image, a customer history or a label: ids match a pattern, a review decision
 *   takes a reason *code*, and `reason` is one bounded line of plain text;
 * - there is no permit operation: a release permit is issued and revoked with `factory permit` or on the :8200
 *   review screen, not here.
 */

export const OPERATION_NAMES = ["stop", "resume", "cancel_job", "cancel_workflow", "review_decide"] as const;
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
  "held",
  "rejected",
] as const;
export type ResultCode = (typeof RESULT_CODES)[number];
export const HOLD_REASONS = ["needs_context", "unsure", "escalate"] as const;
export const REJECT_REASONS = ["input_insufficient", "input_unavailable", "out_of_scope", "duplicate"] as const;
export type ReviewReason = (typeof HOLD_REASONS)[number] | (typeof REJECT_REASONS)[number];

/** The patterns of the backend's request models (`mlops_factory.console.actions`). */
export const PATTERNS = {
  requestId: /^[a-z0-9][a-z0-9._:-]{7,127}$/,
  jobId: /^job-[0-9a-f]{16}$/,
  itemId: /^ri-[0-9a-f]{24}$/,
  workflowId: /^pipeline-[a-z]+-[0-9]{10}-[0-9]{10}-[0-9]{9}$/,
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
  if (/fct_[A-Za-z0-9_-]{16,}/.test(trimmed)) return "looks like a secret: never type one here";
  return null;
}

/** A fresh id for one operation (lowercase, matches the backend's pattern). */
export function newRequestId(tag: string): string {
  const id = `${tag}-${globalThis.crypto.randomUUID()}`.toLowerCase();
  return id.length <= 128 ? id : id.slice(0, 128);
}

// ----------------------------------------------------------------------------- request bodies (wire names)

/** What every operation sends: the id makes a resend a replay. There is no credential in a body. */
export interface Requested {
  readonly request_id: string;
}
export interface Reasoned extends Requested {
  readonly reason: string;
}
export interface CancelJobBody extends Reasoned {
  readonly job_id: string;
}
export interface CancelWorkflowBody extends Reasoned {
  readonly workflow_id: string;
}
export interface ReviewDecideBody extends Requested {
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
  readonly jobs_handled: number | null;
}

/** The field names of each answer; the Python tests compare them with the backend's response models. */
export const OPERATION_RESPONSE_FIELDS = {
  ActionResponse: ["operation", "outcome", "at", "target", "result", "jobs_handled"],
} as const;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
const text = (v: unknown): v is string => typeof v === "string" && v !== "";
const textOrNull = (v: unknown): v is string | null => v === null || text(v);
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
    (value.jobs_handled === null || (typeof value.jobs_handled === "number" && Number.isInteger(value.jobs_handled)))
  );
}

/** The words a screen says for each outcome (the same table everywhere). */
export const OUTCOME_TEXT: Readonly<Record<Outcome, string>> = {
  done: "Done",
  already_done: "Already in that state: nothing was changed",
  replayed: "This request was already carried out: nothing was done again",
};
