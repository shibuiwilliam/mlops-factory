/**
 * Typed client of the console API (Y03). Types come from `generated/schema.d.ts` (openapi-typescript,
 * drift-checked against the backend's OpenAPI document); this file adds no route the schema lacks.
 *
 * Browser rules (ADR-0071, docs/design/10-security.md):
 * - the actor token is sent once, in the login body, and is not kept anywhere (no storage, no state here);
 * - the session is an HttpOnly, SameSite=Strict cookie (`fct_console_<port>`) the script never sees:
 *   every call uses `credentials: "same-origin"`;
 * - every unsafe call carries `X-CSRF-Token`, fetched from `GET /api/csrf` for the live session and
 *   forgotten when the session ends or the server says the value is wrong;
 * - a failure is an `ApiError` with a kind (401, 403, 408, 503, network ...); nothing is retried silently.
 */
import type { components, paths } from "./generated/schema";
import { ApiError, kindOfStatus, parseErrorBody } from "./errors";
import * as ops from "./operations";
import * as shape from "./validate";

type Schemas = components["schemas"];
export type Me = Schemas["MeResponse"];
export type Health = Schemas["HealthResponse"];
export type Csrf = Schemas["CsrfResponse"];
/** A role the console knows; `Me["role"]` is null for the anonymous viewer (ADR-0072). */
export type Role = NonNullable<Me["role"]>;
export type Measure = Schemas["Measure"];
export type Row = Schemas["Row"];
export type SourceItem = Schemas["SourceItem"];
export type CaseName = NonNullable<Schemas["CandidateItem"]["case"]>;
export type JobState = NonNullable<NonNullable<paths["/api/ledger/jobs"]["get"]["parameters"]["query"]>["state"]>;
export type Overview = Schemas["OverviewResponse"];
export type Cases = Schemas["CasesResponse"];
export type CandidateItem = Schemas["CandidateItem"];
export type Candidates = Schemas["CandidatesResponse"];
export type Candidate = Schemas["CandidateResponse"];
export type Releases = Schemas["ReleasesResponse"];
export type RowsPage = Schemas["RowsResponse"];
export type DashboardRows = Schemas["DashboardRowsResponse"];
export type Jobs = Schemas["JobsResponse"];
export type Budget = Schemas["BudgetResponse"];
export type Pipelines = Schemas["PipelinesResponse"];
export type WorkflowItem = Schemas["WorkflowItem"];
export type StageItem = Schemas["StageItem"];
export type Searches = Schemas["SearchesResponse"];
export type SearchItem = Schemas["SearchItem"];
export type Loops = Schemas["LoopsResponse"];
export type LoopItem = Schemas["LoopItem"];
export type AsyncJobs = Schemas["AsyncJobsResponse"];
export type AsyncJobItem = Schemas["AsyncJobItem"];
export type BatchJobs = Schemas["BatchJobsResponse"];
export type BatchJobItem = Schemas["BatchJobItem"];
export type LoopKind = LoopItem["kind"];
export type AsyncJobStatus = NonNullable<AsyncJobItem["status"]>;
export type BatchJobStatus = NonNullable<BatchJobItem["status"]>;
export type KillSwitch = Schemas["KillSwitchResponse"];
/**
 * What the screens get of `/api/kill-switch`. `full` is the validated answer; it is null when some other
 * field of the answer does not pass validation. `kill_switch` is always present, and is read by its own
 * minimal guard (measured, the word `set` or `clear`): a field this client does not know must never hide
 * a switch that is set.
 */
export interface KillSwitchRead {
  readonly full: KillSwitch | null;
  readonly kill_switch: Measure;
}

/** The page of a list: the backend refuses a `limit` above 100 (422), so the client never sends one. */
export const MAX_PAGE_SIZE = 100;
export const DIGEST = /^sha256:[0-9a-f]{64}$/;
export interface PageQuery {
  readonly limit: number;
  readonly offset: number;
}
export interface CandidatesQuery extends PageQuery {
  readonly case?: CaseName | undefined;
}
export interface PipelinesQuery extends PageQuery {
  readonly case?: CaseName | undefined;
}
export interface SearchQuery extends PageQuery {
  readonly case?: CaseName | undefined;
}
export interface LoopsQuery extends PageQuery {
  readonly case?: CaseName | undefined;
  readonly kind?: LoopKind | undefined;
}
export interface AsyncJobsQuery extends PageQuery {
  readonly case?: CaseName | undefined;
  readonly status?: AsyncJobStatus | undefined;
}
export interface BatchJobsQuery extends PageQuery {
  readonly case?: CaseName | undefined;
  readonly status?: BatchJobStatus | undefined;
}
export interface JobsQuery extends PageQuery {
  readonly case?: CaseName | undefined;
  readonly state?: JobState | undefined;
}

type Method = "get" | "post" | "delete";
type Json<R> = R extends { readonly content: { readonly "application/json": infer B } } ? B : never;
/** Body of the 200 response of an operation. */
type Ok<Op> = Op extends { readonly responses: { readonly 200: infer R } } ? Json<R> : never;
/** Paths that have the method, without path or query parameters (the ones this file can call). */
type PathOf<M extends Method> = {
  [P in keyof paths]: paths[P] extends { readonly [K in M]: object } ? P : never;
}[keyof paths];
type Result<P extends keyof paths, M extends Method> = paths[P] extends { readonly [K in M]: infer Op }
  ? Ok<Op>
  : never;

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

const REQUEST_TIMEOUT_MS = 15_000;

export interface ApiClient {
  health(): Promise<Health>;
  me(): Promise<Me>;
  login(token: string): Promise<Me>;
  logout(): Promise<void>;
  overview(): Promise<Overview>;
  cases(): Promise<Cases>;
  candidates(q: CandidatesQuery): Promise<Candidates>;
  candidate(digest: string): Promise<Candidate>;
  releases(q: PageQuery): Promise<Releases>;
  operations(q: PageQuery): Promise<RowsPage>;
  permits(q: PageQuery): Promise<RowsPage>;
  experiments(q: PageQuery): Promise<RowsPage>;
  inference(q: PageQuery): Promise<DashboardRows>;
  drift(q: PageQuery): Promise<DashboardRows>;
  feedback(q: PageQuery): Promise<DashboardRows>;
  reviewQueue(q: PageQuery): Promise<DashboardRows>;
  ledgerJobs(q: JobsQuery): Promise<Jobs>;
  ledgerBudget(): Promise<Budget>;
  pipelines(q: PipelinesQuery): Promise<Pipelines>;
  tuning(q: SearchQuery): Promise<Searches>;
  development(q: LoopsQuery): Promise<Loops>;
  asyncJobs(q: AsyncJobsQuery): Promise<AsyncJobs>;
  batchJobs(q: BatchJobsQuery): Promise<BatchJobs>;
  killSwitch(): Promise<KillSwitchRead>;
  /** Write operations (Y06): each carries the actor token again; nothing is kept here. */
  stopKillSwitch(body: ops.Reasoned): Promise<ops.ActionResult>;
  resumeKillSwitch(body: ops.Reasoned): Promise<ops.ActionResult>;
  cancelJob(body: ops.CancelJobBody): Promise<ops.ActionResult>;
  cancelWorkflow(body: ops.CancelWorkflowBody): Promise<ops.ActionResult>;
  previewPermit(body: ops.PermitPreviewBody): Promise<ops.PermitPreview>;
  issuePermit(body: ops.PermitIssueBody): Promise<ops.ActionResult>;
  revokePermit(body: ops.PermitRevokeBody): Promise<ops.ActionResult>;
  decideReview(body: ops.ReviewDecideBody): Promise<ops.ActionResult>;
}

/** The query string of a list call: only `limit`, `offset` and the filters the endpoint names. */
function queryString(params: Readonly<Record<string, string | number | undefined>>): string {
  const parts: string[] = [];
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) parts.push(`${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`);
  }
  return parts.length === 0 ? "" : `?${parts.join("&")}`;
}

function pageProblem(q: PageQuery): ApiError | null {
  if (!Number.isInteger(q.limit) || q.limit < 1 || q.limit > MAX_PAGE_SIZE) {
    return new ApiError("invalid", 422, "invalid_limit", [`limit must be between 1 and ${String(MAX_PAGE_SIZE)}`]);
  }
  if (!Number.isInteger(q.offset) || q.offset < 0) {
    return new ApiError("invalid", 422, "invalid_offset", ["offset must be 0 or more"]);
  }
  return null;
}

/** A list call: a page the console would refuse is rejected here (a 422 without a request), never sent. */
function paged<T>(q: PageQuery, run: () => Promise<T>): Promise<T> {
  const problem = pageProblem(q);
  return problem === null ? run() : Promise.reject(problem);
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isMe(value: unknown): value is Me {
  return (
    isObject(value) &&
    typeof value.actor_id === "string" &&
    (value.role === null || typeof value.role === "string") &&
    typeof value.read_only === "boolean" &&
    typeof value.expires_in_s === "number" &&
    typeof value.authenticated === "boolean" &&
    // the anonymous viewer has no role; a signed-in actor has one
    (value.authenticated ? typeof value.role === "string" : value.role === null && value.read_only)
  );
}

function isHealth(value: unknown): value is Health {
  return isObject(value) && value.status === "ok" && typeof value.service === "string";
}

function isCsrf(value: unknown): value is Csrf {
  return isObject(value) && typeof value.csrf === "string" && typeof value.header === "string";
}

export function createApiClient(fetchImpl?: FetchLike): ApiClient {
  const doFetch: FetchLike = fetchImpl ?? ((input, init) => fetch(input, init));
  let csrf: { value: string; header: string } | null = null;

  async function send(method: Method, path: string, body?: unknown, withCsrf = false): Promise<unknown> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (withCsrf) {
      const held = csrf ?? (await loadCsrf());
      headers[held.header] = held.value;
    }
    let response: Response;
    try {
      response = await doFetch(path, {
        method: method.toUpperCase(),
        headers,
        credentials: "same-origin",
        cache: "no-store",
        redirect: "error",
        referrerPolicy: "no-referrer",
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      });
    } catch (cause) {
      const timedOut = cause instanceof DOMException && cause.name === "TimeoutError";
      throw new ApiError("network", null, timedOut ? "client_timeout" : "network_error", [
        timedOut ? "no answer within 15 seconds" : "the connection to the console failed",
      ]);
    }
    let payload: unknown = null;
    const text = await response.text().catch(() => "");
    if (text !== "") {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }
    }
    if (!response.ok) {
      const { code, reasons } = parseErrorBody(payload);
      if (response.status === 401 || code === "csrf_invalid") csrf = null;
      throw new ApiError(kindOfStatus(response.status), response.status, code, reasons);
    }
    return payload;
  }

  async function get<P extends PathOf<"get">>(path: P, guard: (v: unknown) => v is Result<P, "get">) {
    const payload = await send("get", path);
    if (!guard(payload)) {
      throw new ApiError("unexpected", 200, "bad_response_shape", ["the answer does not match the schema"]);
    }
    return payload;
  }

  /** GET of a documented path (`template`) at a concrete `url`; the answer must pass `guard`. */
  async function getAt<P extends PathOf<"get">>(
    _template: P,
    url: string,
    guard: (v: unknown) => v is Result<P, "get">,
  ): Promise<Result<P, "get">> {
    const payload = await send("get", url);
    if (!guard(payload)) {
      throw new ApiError("unexpected", 200, "bad_response_shape", ["the answer does not match the schema"]);
    }
    return payload;
  }

  /**
   * A write operation: POST with the CSRF header, the answer checked against its shape. The body (which
   * holds the actor token) is handed to `fetch` and not retained; a failure is an `ApiError`, never retried.
   */
  async function operate<T>(path: string, body: object, guard: (v: unknown) => v is T): Promise<T> {
    const payload = await send("post", path, body, true);
    if (!guard(payload)) {
      throw new ApiError("unexpected", 200, "bad_response_shape", ["the answer does not match the schema"]);
    }
    return payload;
  }

  async function loadCsrf(): Promise<{ value: string; header: string }> {
    const payload = await get("/api/csrf", isCsrf);
    csrf = { value: payload.csrf, header: payload.header };
    return csrf;
  }

  return {
    health: () => get("/api/health", isHealth),
    me: () => get("/api/me", isMe),
    async login(token: string): Promise<Me> {
      csrf = null; // a new session has a new CSRF value
      const body: Schemas["LoginRequest"] = { token };
      const payload = await send("post", "/api/session", body);
      // a login that answers "anonymous" did not sign anyone in: it is not an answer this client accepts
      if (!isMe(payload) || !payload.authenticated) {
        throw new ApiError("unexpected", 200, "bad_response_shape", ["the answer does not match the schema"]);
      }
      return payload;
    },
    overview: () => get("/api/overview", shape.isOverview),
    cases: () => get("/api/cases", shape.isCases),
    candidates: (q) => paged(q, () => getAt(
        "/api/candidates",
        `/api/candidates${queryString({ limit: q.limit, offset: q.offset, case: q.case })}`,
        shape.isCandidates,
      )),
    candidate: (digest) =>
      DIGEST.test(digest)
        ? getAt("/api/candidates/{digest}", `/api/candidates/${digest}`, shape.isCandidate)
        : Promise.reject(new ApiError("invalid", 422, "invalid_digest", ["the identifier is not a sha256 digest"])),
    releases: (q) => paged(q, () => getAt("/api/releases", `/api/releases${queryString({ ...q })}`, shape.isReleases)),
    operations: (q) => paged(q, () => getAt("/api/releases/operations", `/api/releases/operations${queryString({ ...q })}`, shape.isRowsPage)),
    permits: (q) => paged(q, () => getAt("/api/releases/permits", `/api/releases/permits${queryString({ ...q })}`, shape.isRowsPage)),
    experiments: (q) => paged(q, () => getAt(
        "/api/releases/experiments",
        `/api/releases/experiments${queryString({ ...q })}`,
        shape.isRowsPage,
      )),
    inference: (q) => paged(q, () => getAt("/api/inference", `/api/inference${queryString({ ...q })}`, shape.isDashboardRows)),
    drift: (q) => paged(q, () => getAt("/api/drift", `/api/drift${queryString({ ...q })}`, shape.isDashboardRows)),
    feedback: (q) => paged(q, () => getAt("/api/feedback", `/api/feedback${queryString({ ...q })}`, shape.isDashboardRows)),
    reviewQueue: (q) => paged(q, () => getAt("/api/review-queue", `/api/review-queue${queryString({ ...q })}`, shape.isDashboardRows)),
    ledgerJobs: (q) => paged(q, () => getAt(
        "/api/ledger/jobs",
        `/api/ledger/jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, state: q.state })}`,
        shape.isJobs,
      )),
    ledgerBudget: () => get("/api/ledger/budget", shape.isBudget),
    pipelines: (q) => paged(q, () => getAt(
        "/api/pipelines",
        `/api/pipelines${queryString({ limit: q.limit, offset: q.offset, case: q.case })}`,
        shape.isPipelines,
      )),
    tuning: (q) => paged(q, () => getAt(
        "/api/tuning",
        `/api/tuning${queryString({ limit: q.limit, offset: q.offset, case: q.case })}`,
        shape.isSearches,
      )),
    development: (q) => paged(q, () => getAt(
        "/api/development",
        `/api/development${queryString({ limit: q.limit, offset: q.offset, case: q.case, kind: q.kind })}`,
        shape.isLoops,
      )),
    asyncJobs: (q) => paged(q, () => getAt(
        "/api/async-jobs",
        `/api/async-jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, status: q.status })}`,
        shape.isAsyncJobs,
      )),
    batchJobs: (q) => paged(q, () => getAt(
        "/api/batch-jobs",
        `/api/batch-jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, status: q.status })}`,
        shape.isBatchJobs,
      )),
    async killSwitch(): Promise<KillSwitchRead> {
      const payload = await send("get", "/api/kill-switch");
      if (shape.isKillSwitch(payload)) return { full: payload, kill_switch: payload.kill_switch };
      const state = shape.killSwitchState(payload);
      if (state === null) {
        throw new ApiError("unexpected", 200, "bad_response_shape", ["the answer does not match the schema"]);
      }
      return { full: null, kill_switch: state };
    },
    stopKillSwitch: (body) => operate("/api/operations/kill-switch/stop", body, ops.isActionResult),
    resumeKillSwitch: (body) => operate("/api/operations/kill-switch/resume", body, ops.isActionResult),
    cancelJob: (body) => operate("/api/operations/jobs/cancel", body, ops.isActionResult),
    cancelWorkflow: (body) => operate("/api/operations/workflows/cancel", body, ops.isActionResult),
    previewPermit: (body) => operate("/api/operations/permits/preview", body, ops.isPermitPreview),
    issuePermit: (body) => operate("/api/operations/permits/issue", body, ops.isActionResult),
    revokePermit: (body) => operate("/api/operations/permits/revoke", body, ops.isActionResult),
    decideReview: (body) => operate("/api/operations/review/decide", body, ops.isActionResult),
    async logout(): Promise<void> {
      try {
        await send("delete", "/api/session", undefined, true);
      } finally {
        csrf = null;
      }
    },
  };
}
