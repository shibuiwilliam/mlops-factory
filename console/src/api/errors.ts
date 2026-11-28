/** Failure of a console API call, named so that a screen can say what happened (never a silent success). */
import type { MessageKey } from "../i18n/messages/en";
import { translate, type Translate } from "../i18n/translate";

export type ErrorKind =
  | "forbidden" // 403: origin, CSRF, no operating subject or the policy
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

/**
 * A sentence the console itself wrote (not the backend): a catalog key and its parameters, said at render time in the
 * language of the screen. A parameter may be another message (the name of a kind of resource).
 */
export interface Msg {
  readonly key: MessageKey;
  readonly params?: Readonly<Record<string, string | number | Msg>>;
}

function isMessageValue(value: string | number | Msg): value is Msg {
  return typeof value === "object";
}

/** A message in the language of `t` (the nested messages first). */
export function sayMsg(msg: Msg, t: Translate): string {
  const params: Record<string, string | number> = {};
  for (const [name, value] of Object.entries(msg.params ?? {})) params[name] = isMessageValue(value) ? sayMsg(value, t) : value;
  return (t as (key: MessageKey, params?: Record<string, string | number>) => string)(msg.key, params);
}

export class ApiError extends Error {
  readonly kind: ErrorKind;
  readonly status: number | null;
  /** The machine code the console sent (`csrf_invalid`, `no_operating_subject` ...) or a local one. */
  readonly code: string;
  /** Reasons the console produced; they never contain an input value (Y01). Shown as text only. */
  readonly reasons: readonly string[];
  /**
   * What the console itself says about a failure it found on its own (a call it refused to send, no answer, an answer
   * it cannot read): messages for the catalog. Empty for a failure the backend answered, whose `reasons` are the
   * backend's words and are shown as they are. `reasons` of a client failure holds the same sentences in English.
   */
  readonly messages: readonly Msg[];

  constructor(kind: ErrorKind, status: number | null, code: string, reasons: readonly string[], messages: readonly Msg[] = []) {
    super(`${kind}: ${code}`);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.code = code;
    this.reasons = reasons;
    this.messages = messages;
  }
}

/** A failure the console found itself: its sentences are catalog messages (the English ones are kept in `reasons`). */
export function clientError(kind: ErrorKind, status: number | null, code: string, messages: readonly Msg[]): ApiError {
  const english: Translate = (key, ...args) => translate("en", key, args[0]);
  return new ApiError(kind, status, code, messages.map((m) => sayMsg(m, english)), messages);
}

export function isApiError(value: unknown): value is ApiError {
  return value instanceof ApiError;
}

export function kindOfStatus(status: number): ErrorKind {
  switch (status) {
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
