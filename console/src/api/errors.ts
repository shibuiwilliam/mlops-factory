/** Failure of a console API call, named so that a screen can say what happened (never a silent success). */

export type ErrorKind =
  | "unauthenticated" // 401: no live session (or it was revoked)
  | "forbidden" // 403: origin, CSRF or a read-only role
  | "timeout" // 408: the request body did not arrive in time
  | "rate_limited" // 429
  | "too_large" // 413
  | "invalid" // 422
  | "not_found" // 404
  | "conflict" // 409: the state is not what the request assumed (inconclusive, stale, a reused request id)
  | "unavailable" // 503: the console cannot reach what it needs (registry, audit trail)
  | "server" // other 5xx
  | "network" // no answer: the console is down or the connection failed
  | "unexpected"; // an answer the typed client does not understand

export class ApiError extends Error {
  readonly kind: ErrorKind;
  readonly status: number | null;
  /** The machine code the console sent (`csrf_invalid`, `invalid_credentials` ...) or a local one. */
  readonly code: string;
  /** Reasons the console produced; they never contain an input value (Y01). Shown as text only. */
  readonly reasons: readonly string[];

  constructor(kind: ErrorKind, status: number | null, code: string, reasons: readonly string[]) {
    super(`${kind}: ${code}`);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.code = code;
    this.reasons = reasons;
  }
}

export function isApiError(value: unknown): value is ApiError {
  return value instanceof ApiError;
}

export function kindOfStatus(status: number): ErrorKind {
  switch (status) {
    case 401:
      return "unauthenticated";
    case 403:
      return "forbidden";
    case 404:
      return "not_found";
    case 408:
      return "timeout";
    case 409:
      return "conflict";
    case 413:
      return "too_large";
    case 422:
      return "invalid";
    case 429:
      return "rate_limited";
    case 503:
      return "unavailable";
    default:
      return status >= 500 ? "server" : "unexpected";
  }
}

const TITLES: Record<ErrorKind, string> = {
  unauthenticated: "Not signed in",
  forbidden: "Refused",
  timeout: "The request timed out",
  rate_limited: "Too many attempts",
  too_large: "The request was too large",
  invalid: "The request was not valid",
  not_found: "Not found",
  conflict: "Refused: the state is not what the request assumed",
  unavailable: "The console is not ready",
  server: "The console failed",
  network: "The console cannot be reached",
  unexpected: "Unexpected answer",
};

/** What a 409 of the console means for the person, by its machine code (a code it does not know has none). */
const CONFLICT_HINTS: Readonly<Record<string, string>> = {
  policy_inconclusive:
    "The policy cannot decide with the evidence it has (for example a contract value is still unknown). Nothing was changed; settle the missing evidence first.",
  stale_revision:
    "The item changed since you saw it. Nothing was changed; open it again on the review screen and use the revision shown there.",
  idempotency_conflict:
    "This request id was already used for a different request. Nothing was changed; start the operation again.",
  not_presented: "Open the item on the review screen first. Nothing was changed.",
};

export function conflictHint(code: string): string | null {
  return CONFLICT_HINTS[code] ?? null;
}

export function errorTitle(kind: ErrorKind): string {
  return TITLES[kind];
}

const MAX_CODE = 64;
const MAX_REASON = 200;
const MAX_REASONS = 10;

/** The error body of the console (`{error, reasons}`); anything else yields a generic code. */
export function parseErrorBody(body: unknown): { code: string; reasons: string[] } {
  if (typeof body === "object" && body !== null) {
    const { error, reasons } = body as { error?: unknown; reasons?: unknown };
    const code = typeof error === "string" && /^[a-z_]{1,40}$/.test(error) ? error : "http_error";
    const list = Array.isArray(reasons)
      ? reasons
          .filter((r): r is string => typeof r === "string")
          .slice(0, MAX_REASONS)
          .map((r) => r.slice(0, MAX_REASON))
      : [];
    return { code: code.slice(0, MAX_CODE), reasons: list };
  }
  return { code: "http_error", reasons: [] };
}
