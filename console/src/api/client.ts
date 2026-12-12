/**
 * Typed client of the console API (Y03). Types come from `generated/schema.d.ts` (openapi-typescript,
 * drift-checked against the backend's OpenAPI document); this file adds no route the schema lacks.
 *
 * Browser rules (ADR-0073 decision 9, docs/design/10-security.md):
 * - there is no login and no session: the client holds no credential and keeps nothing in the browser's storage;
 * - every call uses `credentials: "same-origin"`, so the HttpOnly, SameSite=Strict CSRF cookie that `GET /api/csrf`
 *   sets goes with a write without the script ever seeing it;
 * - every unsafe call carries `X-CSRF-Token` with the value `GET /api/csrf` answered (one random value per start of
 *   the console). The value is fetched when the first write needs it, and fetched once more when the console says
 *   `csrf_invalid` (the console was restarted): the write is then sent again, once, with the SAME request id, so it
 *   can never act twice;
 * - a failure is an `ApiError` with a kind (403, 408, 503, network ...); nothing else is retried silently.
 */
import type { components, paths } from "./generated/schema";
import { ApiError, clientError, kindOfStatus, parseErrorBody } from "./errors";
import * as ops from "./operations";
import * as shape from "./validate";
import { KIND_KEYS, isResourceId, type ResourceKind } from "../links/resources";
import type { MessageKey } from "../i18n/messages/en";
import { isModelOf, isProject } from "../scope/scope";

type Schemas = components["schemas"];
export type Me = Schemas["MeResponse"];
export type Health = Schemas["HealthResponse"];
export type Csrf = Schemas["CsrfResponse"];
/** A role the console knows; `Me["role"]` is null when no operating subject was resolved (ADR-0073). */
export type Role = NonNullable<Me["role"]>;
export type Measure = Schemas["Measure"];
export type Row = Schemas["Row"];
export type SourceItem = Schemas["SourceItem"];
export type CaseName = NonNullable<Schemas["CandidateItem"]["case"]>;
/** A model id of a case (the closed vocabulary of `Scope["model"]`). */
export type ModelId = NonNullable<Schemas["Scope"]["model"]>;
export type Scope = Schemas["Scope"];
export type ScopeSection = Scope["unfiltered_sections"][number];
export type JobState = NonNullable<NonNullable<paths["/api/ledger/jobs"]["get"]["parameters"]["query"]>["state"]>;
export type Overview = Schemas["OverviewResponse"];
export type Cases = Schemas["CasesResponse"];
export type CandidateItem = Schemas["CandidateItem"];
export type CaseItem = Schemas["CaseItem"];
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
export type CaseDetail = Schemas["CaseDetailResponse"];
export type ReleaseDetail = Schemas["ReleaseDetailResponse"];
export type PermitDetail = Schemas["PermitDetailResponse"];
export type WorkflowDetail = Schemas["WorkflowDetailResponse"];
export type ExperimentDetail = Schemas["ExperimentDetailResponse"];
export type JobDetail = Schemas["JobDetailResponse"];
export type LoopDetail = Schemas["LoopDetailResponse"];
export type LoopIteration = Schemas["LoopIteration"];
export type LoopHypothesis = Schemas["LoopHypothesis"];
export type QuickRuns = Schemas["QuickRunsResponse"];
export type QuickRunItem = Schemas["QuickRunItem"];
export type QuickRunDetail = Schemas["QuickRunDetailResponse"];
export type TrackingExperiments = Schemas["TrackingExperimentsResponse"];
export type TrackingExperimentItem = Schemas["TrackingExperimentItem"];
export type TrackingExperimentDetail = Schemas["TrackingExperimentDetailResponse"];
export type TrackingRuns = Schemas["TrackingRunsResponse"];
export type TrackingServer = Schemas["TrackingServerResponse"];
export type TemporalServer = Schemas["TemporalServerResponse"];
export type TrackingRunItem = Schemas["TrackingRunItem"];
export type TrackingRunDetail = Schemas["TrackingRunDetailResponse"];
export type TrackingMetricItem = Schemas["TrackingMetricItem"];
export type TrackingModels = Schemas["TrackingModelsResponse"];
export type TrackingModelItem = Schemas["TrackingModelItem"];
export type TrackingVersionItem = Schemas["TrackingVersionItem"];
export type EvaluationReports = Schemas["EvaluationReportsResponse"];
export type EvaluationReportItem = Schemas["EvaluationReportItem"];
export type EvaluationMetricItem = Schemas["EvaluationMetricItem"];
export type EvaluationIntakes = Schemas["EvaluationIntakesResponse"];
export type EvaluationIntakeItem = Schemas["EvaluationIntakeItem"];
export type EvaluationReportDetail = Schemas["EvaluationReportResponse"];
export type CandidateDevMetrics = Schemas["CandidateDevMetricsResponse"];
export type DataManifests = Schemas["ManifestsResponse"];
export type DataManifestItem = Schemas["ManifestItem"];
export type DataCards = Schemas["CardsResponse"];
export type DataCardItem = Schemas["CardItem"];
export type LocalCardStore = Schemas["LocalCardStoreItem"];
export type CaseRuns = Schemas["RunsResponse"];
export type CaseRunItem = Schemas["CaseRunItem"];
export type CaseStepItem = Schemas["CaseStepItem"];
export type Activity = Schemas["ActivityResponse"];
export type ActivityItem = Schemas["ActivityItem"];
export type ActivityStoreItem = Schemas["ActivityStoreItem"];
export type ActivityKindCount = Schemas["ActivityKindCount"];
export type ActivityRecent = Schemas["ActivityRecentResponse"];
export type ActivityNow = Schemas["ActivityNowResponse"];
export type InferenceGroups = Schemas["InferenceGroupsResponse"];
export type InferenceGroupItem = Schemas["InferenceGroupItem"];
export type InferenceGroupBy = InferenceGroups["by"];
export type JobSummary = Schemas["JobSummaryResponse"];
export type JobSummaryItem = Schemas["JobSummaryItem"];
export type ExplanationState = Schemas["ExplanationStateResponse"];
export type ExplanationItem = Schemas["ExplanationItem"];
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
/** What every read of the factory can be narrowed by (Y14): a case, and a model of that case. */
export interface ScopeQuery {
  readonly project?: CaseName | undefined;
  readonly model?: ModelId | undefined;
}
export interface PageQuery extends ScopeQuery {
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
export interface TrackingRunsQuery extends PageQuery {
  /** the numeric id of one experiment; absent: the runs of every experiment */
  readonly experiment?: string | undefined;
}
export interface JobsQuery extends PageQuery {
  readonly case?: CaseName | undefined;
  readonly state?: JobState | undefined;
}

type Method = "get" | "post";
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
  overview(q?: ScopeQuery): Promise<Overview>;
  cases(q?: ScopeQuery): Promise<Cases>;
  candidates(q: CandidatesQuery): Promise<Candidates>;
  candidate(digest: string): Promise<Candidate>;
  /** The detail screens' reads (Y18): one resource by its id. They take no Project (the backend's `by_id` class). */
  caseDetail(name: string): Promise<CaseDetail>;
  releaseDetail(id: string): Promise<ReleaseDetail>;
  permitDetail(id: string): Promise<PermitDetail>;
  workflowDetail(id: string): Promise<WorkflowDetail>;
  experimentDetail(request: string): Promise<ExperimentDetail>;
  /** One experiment loop (Y34): its proposals, results, stop reason and search. */
  loopDetail(loop: string): Promise<LoopDetail>;
  jobDetail(id: string): Promise<JobDetail>;
  /** The Quick screens (Y31): the runs of `factory quick run` (a global list; a run is read by its id). */
  quickRuns(q: PageQuery): Promise<QuickRuns>;
  quickDetail(id: string): Promise<QuickRunDetail>;
  /** The Tracking screens (Y32): the MLflow store, read-only (global lists; an experiment and a run by their id). */
  trackingExperiments(q: PageQuery): Promise<TrackingExperiments>;
  trackingRuns(q: TrackingRunsQuery): Promise<TrackingRuns>;
  /** Where the MLflow UI is (Y41): the loopback base of the server's record, or why there is none. Not filtered by Project (the selection is only echoed). */
  trackingServer(q?: ScopeQuery): Promise<TrackingServer>;
  /** Where the Temporal UI is (Y42): the loopback base of the server's record, or why there is none. Not filtered by Project (the selection is only echoed). */
  temporalServer(q?: ScopeQuery): Promise<TemporalServer>;
  trackingModels(q: PageQuery): Promise<TrackingModels>;
  trackingExperimentDetail(id: string): Promise<TrackingExperimentDetail>;
  trackingRunDetail(id: string): Promise<TrackingRunDetail>;
  /** The Evaluations screens (Y33): published reports and intake rows, view only (a report is read by its digest). */
  evaluationReports(q: PageQuery): Promise<EvaluationReports>;
  evaluationIntakes(q: PageQuery): Promise<EvaluationIntakes>;
  evaluationReport(id: string): Promise<EvaluationReportDetail>;
  /** The dev metrics recorded for a candidate's tracking run (Y33): shown on the candidate screen. */
  candidateDevMetrics(digest: string): Promise<CandidateDevMetrics>;
  /** Data & Reports (Y35): the data manifests, the cards and the recorded case runs, view only (global lists). */
  dataManifests(q: PageQuery): Promise<DataManifests>;
  dataCards(q?: ScopeQuery): Promise<DataCards>;
  dataRuns(q?: ScopeQuery): Promise<CaseRuns>;
  /** Activity (Y37): every recorded run as one time series, and the two counts of the Overview, view only. */
  activity(q: PageQuery): Promise<Activity>;
  activityRecent(q?: ScopeQuery): Promise<ActivityRecent>;
  /** What is running now, for every screen (Y39): not filtered by Project, so no selection is sent. */
  activityNow(): Promise<ActivityNow>;
  releases(q: PageQuery): Promise<Releases>;
  operations(q: PageQuery): Promise<RowsPage>;
  permits(q: PageQuery): Promise<RowsPage>;
  experiments(q: PageQuery): Promise<RowsPage>;
  inference(q: PageQuery): Promise<DashboardRows>;
  /** The Inference supplement (Y36): aggregates by candidate, release and backend, job results, explanation state. */
  inferenceByCandidate(q: PageQuery): Promise<InferenceGroups>;
  inferenceByRelease(q: PageQuery): Promise<InferenceGroups>;
  inferenceByBackend(q: PageQuery): Promise<InferenceGroups>;
  inferenceJobSummary(q: PageQuery): Promise<JobSummary>;
  inferenceExplanations(q: PageQuery): Promise<ExplanationState>;
  drift(q: PageQuery): Promise<DashboardRows>;
  feedback(q: PageQuery): Promise<DashboardRows>;
  reviewQueue(q: PageQuery): Promise<DashboardRows>;
  ledgerJobs(q: JobsQuery): Promise<Jobs>;
  ledgerBudget(q?: ScopeQuery): Promise<Budget>;
  pipelines(q: PipelinesQuery): Promise<Pipelines>;
  tuning(q: SearchQuery): Promise<Searches>;
  development(q: LoopsQuery): Promise<Loops>;
  asyncJobs(q: AsyncJobsQuery): Promise<AsyncJobs>;
  batchJobs(q: BatchJobsQuery): Promise<BatchJobs>;
  killSwitch(): Promise<KillSwitchRead>;
  /** Write operations (Y06): they run as the console's operating subject and carry no credential. */
  stopKillSwitch(body: ops.Reasoned): Promise<ops.ActionResult>;
  resumeKillSwitch(body: ops.Reasoned): Promise<ops.ActionResult>;
  cancelJob(body: ops.CancelJobBody): Promise<ops.ActionResult>;
  cancelWorkflow(body: ops.CancelWorkflowBody): Promise<ops.ActionResult>;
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

/**
 * A selection the console would refuse (422): a project or model outside the closed vocabulary, a model without its
 * project, a model of another project, or the older `case` filter naming another case than the project. Such a call is
 * rejected here, never sent.
 */
function scopeProblem(q: ScopeQuery & { readonly case?: CaseName | undefined }): ApiError | null {
  const invalid = (key: MessageKey) => clientError("invalid", 422, "invalid_scope", [{ key }]);
  if (q.project !== undefined && !isProject(q.project)) return invalid("components.error.client.project_unknown");
  if (q.model !== undefined) {
    if (q.project === undefined) return invalid("components.error.client.model_needs_project");
    if (!isModelOf(q.project, q.model)) return invalid("components.error.client.model_not_of_project");
  }
  if (q.project !== undefined && q.case !== undefined && q.case !== q.project) {
    return invalid("components.error.client.project_case_differ");
  }
  return null;
}

function pageProblem(q: PageQuery): ApiError | null {
  if (!Number.isInteger(q.limit) || q.limit < 1 || q.limit > MAX_PAGE_SIZE) {
    return clientError("invalid", 422, "invalid_limit", [
      { key: "components.error.client.limit_range", params: { max: String(MAX_PAGE_SIZE) } },
    ]);
  }
  if (!Number.isInteger(q.offset) || q.offset < 0) {
    return clientError("invalid", 422, "invalid_offset", [{ key: "components.error.client.offset_range" }]);
  }
  return null;
}

/** A list call: a page the console would refuse is rejected here (a 422 without a request), never sent. */
function paged<T>(q: PageQuery & { readonly case?: CaseName | undefined }, run: () => Promise<T>): Promise<T> {
  const problem = pageProblem(q) ?? scopeProblem(q);
  return problem === null ? run() : Promise.reject(problem);
}

/** A call that is not a list (the overview, the cases, the budget): only its scope can be refused. */
function scoped<T>(q: ScopeQuery, run: () => Promise<T>): Promise<T> {
  const problem = scopeProblem(q);
  return problem === null ? run() : Promise.reject(problem);
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** An id the backend would refuse (422) is rejected here, never sent: the screens check it too. */
function idOr<T>(kind: ResourceKind, id: string, run: () => Promise<T>): Promise<T> {
  return isResourceId(kind, id)
    ? run()
    : Promise.reject(
        clientError("invalid", 422, "invalid_id", [
          { key: "components.error.client.id_shape", params: { kind: { key: KIND_KEYS[kind] } } },
        ]),
      );
}

const REASONS: readonly string[] = [
  "no_actor_registered",
  "no_human_actor",
  "several_human_actors",
  "subject_changed",
  "registry_unavailable",
];

/**
 * `GET /api/me` (ADR-0073): who the operations run as, or why nobody can. The two cases are exclusive and checked as
 * such: an answer that names an actor AND a reason, or that can operate without a role, is not an answer this client
 * accepts (it would show controls that the console would refuse, or refuse where it would act).
 */
function isMe(value: unknown): value is Me {
  if (
    !isObject(value) ||
    typeof value.can_operate !== "boolean" ||
    typeof value.read_only !== "boolean" ||
    typeof value.auto_selected !== "boolean" ||
    !Array.isArray(value.remedies) ||
    !value.remedies.every((r) => typeof r === "string")
  ) {
    return false;
  }
  if (value.can_operate) {
    return (
      !value.read_only &&
      typeof value.actor_id === "string" &&
      value.actor_id !== "" &&
      typeof value.role === "string" &&
      value.reason === null
    );
  }
  return (
    value.read_only &&
    value.actor_id === null &&
    value.role === null &&
    !value.auto_selected &&
    typeof value.reason === "string" &&
    REASONS.includes(value.reason)
  );
}

function isHealth(value: unknown): value is Health {
  return isObject(value) && value.status === "ok" && typeof value.service === "string";
}

function isCsrf(value: unknown): value is Csrf {
  return isObject(value) && typeof value.csrf === "string" && typeof value.header === "string";
}

/** The `project` and `model` of a call, for the query string (nothing when none is selected). */
function scopeParams(q: ScopeQuery): Record<string, string | undefined> {
  return { project: q.project, model: q.model };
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
      throw clientError("network", null, timedOut ? "client_timeout" : "network_error", [
        { key: timedOut ? "components.error.client.timeout" : "components.error.client.connection" },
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
      if (code === "csrf_invalid") csrf = null; // the next write fetches the value again
      throw new ApiError(kindOfStatus(response.status), response.status, code, reasons);
    }
    return payload;
  }

  async function get<P extends PathOf<"get">>(path: P, guard: (v: unknown) => v is Result<P, "get">) {
    const payload = await send("get", path);
    if (!guard(payload)) {
      throw clientError("unexpected", 200, "bad_response_shape", [{ key: "components.error.client.bad_shape" }]);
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
      throw clientError("unexpected", 200, "bad_response_shape", [{ key: "components.error.client.bad_shape" }]);
    }
    return payload;
  }

  /**
   * A write operation: POST with the CSRF header, the answer checked against its shape. When the console says the
   * CSRF value is wrong (`csrf_invalid`: it was restarted since the value was fetched) the value is fetched again and
   * the write is sent once more with the same request id (nothing was done the first time: the request was refused
   * before it was read). A second refusal is shown as it is. Any other failure is never retried.
   */
  async function operate<T>(path: string, body: object, guard: (v: unknown) => v is T): Promise<T> {
    let payload: unknown;
    try {
      payload = await send("post", path, body, true);
    } catch (error) {
      if (!(error instanceof ApiError) || error.code !== "csrf_invalid") throw error;
      payload = await send("post", path, body, true);
    }
    if (!guard(payload)) {
      throw clientError("unexpected", 200, "bad_response_shape", [{ key: "components.error.client.bad_shape" }]);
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
    overview: (q = {}) =>
      scoped(q, () => getAt("/api/overview", `/api/overview${queryString(scopeParams(q))}`, shape.isOverview)),
    cases: (q = {}) => scoped(q, () => getAt("/api/cases", `/api/cases${queryString(scopeParams(q))}`, shape.isCases)),
    candidates: (q) => paged(q, () => getAt(
        "/api/candidates",
        `/api/candidates${queryString({ limit: q.limit, offset: q.offset, case: q.case, ...scopeParams(q) })}`,
        shape.isCandidates,
      )),
    candidate: (digest) =>
      DIGEST.test(digest)
        ? getAt("/api/candidates/{digest}", `/api/candidates/${digest}`, shape.isCandidate)
        : Promise.reject(clientError("invalid", 422, "invalid_digest", [{ key: "components.error.client.digest_shape" }])),
    caseDetail: (name) => idOr("case", name, () => getAt("/api/cases/{case}", `/api/cases/${name}`, shape.isCaseDetail)),
    releaseDetail: (id) => idOr("release", id, () => getAt("/api/releases/{release}", `/api/releases/${id}`, shape.isReleaseDetail)),
    permitDetail: (id) => idOr("permit", id, () => getAt("/api/permits/{permit}", `/api/permits/${id}`, shape.isPermitDetail)),
    workflowDetail: (id) => idOr("workflow", id, () => getAt("/api/pipelines/{workflow}", `/api/pipelines/${id}`, shape.isWorkflowDetail)),
    experimentDetail: (request) =>
      idOr("experiment", request, () => getAt("/api/experiments/{request}", `/api/experiments/${request}`, shape.isExperimentDetail)),
    jobDetail: (id) => idOr("job", id, () => getAt("/api/jobs/{job}", `/api/jobs/${id}`, shape.isJobDetail)),
    loopDetail: (loop) => idOr("loop", loop, () => getAt("/api/development/{loop}", `/api/development/${loop}`, shape.isLoopDetail)),
    quickRuns: (q) =>
      paged(q, () => getAt("/api/quick", `/api/quick${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isQuickRuns)),
    quickDetail: (id) => idOr("quick", id, () => getAt("/api/quick/{run}", `/api/quick/${id}`, shape.isQuickDetail)),
    trackingExperiments: (q) =>
      paged(q, () => getAt("/api/tracking", `/api/tracking${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isTrackingExperiments)),
    trackingRuns: (q) =>
      q.experiment !== undefined && !isResourceId("tracking_experiment", q.experiment)
        ? Promise.reject(clientError("invalid", 422, "invalid_id", [{ key: "components.error.client.id_shape", params: { kind: { key: KIND_KEYS.tracking_experiment } } }]))
        : paged(q, () => getAt("/api/tracking/runs", `/api/tracking/runs${queryString({ limit: q.limit, offset: q.offset, experiment: q.experiment, ...scopeParams(q) })}`, shape.isTrackingRuns)),
    trackingServer: (q = {}) => scoped(q, () => getAt("/api/tracking/server", `/api/tracking/server${queryString(scopeParams(q))}`, shape.isTrackingServer)),
    temporalServer: (q = {}) => scoped(q, () => getAt("/api/temporal/server", `/api/temporal/server${queryString(scopeParams(q))}`, shape.isTemporalServer)),
    trackingModels: (q) =>
      paged(q, () => getAt("/api/tracking/models", `/api/tracking/models${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isTrackingModels)),
    trackingExperimentDetail: (id) =>
      idOr("tracking_experiment", id, () => getAt("/api/tracking/experiments/{experiment}", `/api/tracking/experiments/${id}`, shape.isTrackingExperimentDetail)),
    trackingRunDetail: (id) =>
      idOr("tracking_run", id, () => getAt("/api/tracking/runs/{mlrun}", `/api/tracking/runs/${id}`, shape.isTrackingRunDetail)),
    evaluationReports: (q) =>
      paged(q, () => getAt("/api/evaluations", `/api/evaluations${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isEvaluationReports)),
    evaluationIntakes: (q) =>
      paged(q, () => getAt("/api/evaluations/intakes", `/api/evaluations/intakes${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isEvaluationIntakes)),
    evaluationReport: (id) => idOr("evaluation", id, () => getAt("/api/evaluations/{report}", `/api/evaluations/${id}`, shape.isEvaluationReport)),
    candidateDevMetrics: (digest) =>
      DIGEST.test(digest)
        ? getAt("/api/devmetrics/{digest}", `/api/devmetrics/${digest}`, shape.isCandidateDevMetrics)
        : Promise.reject(clientError("invalid", 422, "invalid_digest", [{ key: "components.error.client.digest_shape" }])),
    dataManifests: (q) =>
      paged(q, () => getAt("/api/data/manifests", `/api/data/manifests${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isDataManifests)),
    dataCards: (q = {}) => scoped(q, () => getAt("/api/data/cards", `/api/data/cards${queryString(scopeParams(q))}`, shape.isDataCards)),
    dataRuns: (q = {}) => scoped(q, () => getAt("/api/data/runs", `/api/data/runs${queryString(scopeParams(q))}`, shape.isCaseRuns)),
    activity: (q) =>
      paged(q, () => getAt("/api/activity", `/api/activity${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isActivity)),
    activityNow: () => getAt("/api/activity/now", "/api/activity/now", shape.isActivityNow),
    activityRecent: (q = {}) =>
      scoped(q, () => getAt("/api/activity/recent", `/api/activity/recent${queryString(scopeParams(q))}`, shape.isActivityRecent)),
    releases: (q) => paged(q, () => getAt("/api/releases", `/api/releases${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isReleases)),
    operations: (q) => paged(q, () => getAt("/api/releases/operations", `/api/releases/operations${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isRowsPage)),
    permits: (q) => paged(q, () => getAt("/api/releases/permits", `/api/releases/permits${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isRowsPage)),
    experiments: (q) => paged(q, () => getAt(
        "/api/releases/experiments",
        `/api/releases/experiments${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`,
        shape.isRowsPage,
      )),
    inference: (q) => paged(q, () => getAt("/api/inference", `/api/inference${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isDashboardRows)),
    inferenceByCandidate: (q) =>
      paged(q, () => getAt("/api/inference/by-candidate", `/api/inference/by-candidate${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isInferenceGroups)),
    inferenceByRelease: (q) =>
      paged(q, () => getAt("/api/inference/by-release", `/api/inference/by-release${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isInferenceGroups)),
    inferenceByBackend: (q) =>
      paged(q, () => getAt("/api/inference/by-backend", `/api/inference/by-backend${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isInferenceGroups)),
    inferenceJobSummary: (q) =>
      paged(q, () => getAt("/api/inference/job-summary", `/api/inference/job-summary${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isJobSummary)),
    inferenceExplanations: (q) =>
      paged(q, () => getAt("/api/inference/explanations", `/api/inference/explanations${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isExplanationState)),
    drift: (q) => paged(q, () => getAt("/api/drift", `/api/drift${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isDashboardRows)),
    feedback: (q) => paged(q, () => getAt("/api/feedback", `/api/feedback${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isDashboardRows)),
    reviewQueue: (q) => paged(q, () => getAt("/api/review-queue", `/api/review-queue${queryString({ limit: q.limit, offset: q.offset, ...scopeParams(q) })}`, shape.isDashboardRows)),
    ledgerJobs: (q) => paged(q, () => getAt(
        "/api/ledger/jobs",
        `/api/ledger/jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, state: q.state, ...scopeParams(q) })}`,
        shape.isJobs,
      )),
    ledgerBudget: (q = {}) =>
      scoped(q, () => getAt("/api/ledger/budget", `/api/ledger/budget${queryString(scopeParams(q))}`, shape.isBudget)),
    pipelines: (q) => paged(q, () => getAt(
        "/api/pipelines",
        `/api/pipelines${queryString({ limit: q.limit, offset: q.offset, case: q.case, ...scopeParams(q) })}`,
        shape.isPipelines,
      )),
    tuning: (q) => paged(q, () => getAt(
        "/api/tuning",
        `/api/tuning${queryString({ limit: q.limit, offset: q.offset, case: q.case, ...scopeParams(q) })}`,
        shape.isSearches,
      )),
    development: (q) => paged(q, () => getAt(
        "/api/development",
        `/api/development${queryString({ limit: q.limit, offset: q.offset, case: q.case, kind: q.kind, ...scopeParams(q) })}`,
        shape.isLoops,
      )),
    asyncJobs: (q) => paged(q, () => getAt(
        "/api/async-jobs",
        `/api/async-jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, status: q.status, ...scopeParams(q) })}`,
        shape.isAsyncJobs,
      )),
    batchJobs: (q) => paged(q, () => getAt(
        "/api/batch-jobs",
        `/api/batch-jobs${queryString({ limit: q.limit, offset: q.offset, case: q.case, status: q.status, ...scopeParams(q) })}`,
        shape.isBatchJobs,
      )),
    async killSwitch(): Promise<KillSwitchRead> {
      const payload = await send("get", "/api/kill-switch");
      if (shape.isKillSwitch(payload)) return { full: payload, kill_switch: payload.kill_switch };
      const state = shape.killSwitchState(payload);
      if (state === null) {
        throw clientError("unexpected", 200, "bad_response_shape", [{ key: "components.error.client.bad_shape" }]);
      }
      return { full: null, kill_switch: state };
    },
    stopKillSwitch: (body) => operate("/api/operations/kill-switch/stop", body, ops.isActionResult),
    resumeKillSwitch: (body) => operate("/api/operations/kill-switch/resume", body, ops.isActionResult),
    cancelJob: (body) => operate("/api/operations/jobs/cancel", body, ops.isActionResult),
    cancelWorkflow: (body) => operate("/api/operations/workflows/cancel", body, ops.isActionResult),
    decideReview: (body) => operate("/api/operations/review/decide", body, ops.isActionResult),
  };
}
