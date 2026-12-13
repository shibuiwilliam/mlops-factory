/**
 * The resources the console can open, and where each one is (ADR-0073 decision 7, Y18).
 *
 * Every id, digest, case, model, request, workflow, permit and job on a screen is a typed link to its detail screen.
 * This file is the one place that knows (1) the SHAPE of each kind of id, (2) the ROUTE of its detail screen and (3)
 * WHY a value is not a link. A value is a link only when it has the shape of an id of its kind: a marker (the console
 * shows `text-sha256:...` for what could not be shown), a blank or an id of another shape is plain text with the reason
 * in words, so no link leads to an address that cannot name anything. The shapes are the ones the backend's detail
 * routes validate (`mlops_factory.console.readmodels.detail_models`; a Python test compares them).
 *
 * Detail screens are addressed by an id: they take no Project (the `by_id` class of the backend's route table), but a
 * link keeps the selection of the address (`?project=&model=`), so going back to a list shows the same Project. A model
 * is the exception: it is a part of a case, so its link SETS the selection to that case and model (`/models` filtered).
 */
import type { CaseName } from "../api/client";
import { NAME_PATTERN, RECORD_CASE_NAMES } from "../components/CaseList";
import type { MessageKey, Translate } from "../i18n/translate";
import { parseLang } from "../i18n/locale";
import { carriedSearch, isModelOf, isProject, selectionSearch } from "../scope/scope";

export type ResourceKind =
  | "case"
  | "model"
  | "candidate"
  | "release"
  | "workflow"
  | "experiment"
  | "permit"
  | "job"
  | "quick"
  | "tracking_experiment"
  | "tracking_run"
  | "evaluation"
  | "loop";

export const RESOURCE_KINDS: readonly ResourceKind[] = [
  "case",
  "model",
  "candidate",
  "release",
  "workflow",
  "experiment",
  "permit",
  "job",
  "quick",
  "tracking_experiment",
  "tracking_run",
  "evaluation",
  "loop",
];

/** The catalog message that says what each kind is called in a sentence. An `experiment` is addressed by its improvement request (said as "request"). */
export const KIND_KEYS: Readonly<Record<ResourceKind, MessageKey>> = {
  case: "links.kind.case",
  model: "links.kind.model",
  candidate: "links.kind.candidate",
  release: "links.kind.release",
  workflow: "links.kind.workflow",
  experiment: "links.kind.experiment",
  permit: "links.kind.permit",
  job: "links.kind.job",
  quick: "links.kind.quick",
  tracking_experiment: "links.kind.tracking_experiment",
  tracking_run: "links.kind.tracking_run",
  evaluation: "links.kind.evaluation",
  loop: "links.kind.loop",
};

/** What a kind is called in a sentence, in the language of `t`. */
export function kindWord(kind: ResourceKind, t: Translate): string {
  return t(KIND_KEYS[kind]);
}

const CASES = RECORD_CASE_NAMES.join("|");

/** The shape of the id of each kind that has one (a case and a model are checked against the closed vocabulary). */
const SHAPES: Readonly<Record<Exclude<ResourceKind, "case" | "model">, RegExp>> = {
  candidate: /^sha256:[0-9a-f]{64}$/,
  release: /^rel-[0-9a-f]{64}$/,
  permit: /^permit-[0-9a-f]{16}$/,
  workflow: new RegExp(`^pipeline-(?:${CASES})-[0-9]{10}-[0-9]{10}-[0-9]{9}$`),
  experiment: new RegExp(`^${NAME_PATTERN}$`),
  // a ledger job, an asynchronous inference job, a batch job (the reference the console shows for its key)
  job: /^(?:job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16})$/,
  // a quick modeling run: `{YYYYMMDD}-{uuid4}` (Y31)
  quick: /^[0-9]{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/,
  // an MLflow experiment (its numeric id) and an MLflow run (32 hex); never guessed from an id alone (Y32)
  tracking_experiment: /^[0-9]{1,19}$/,
  tracking_run: /^[0-9a-f]{32}$/,
  // an evaluation report, named by the digest of its content (Y33); never guessed (a candidate has the same shape)
  evaluation: /^sha256:[0-9a-f]{64}$/,
  // an experiment loop (`exploop-<request>-<generation>`, Y34); a development loop has no screen
  loop: new RegExp(`^exploop-${NAME_PATTERN}-[0-9]{1,4}$`),
};
const MARKER = /^text-sha256:[0-9a-f]{16}$/;
const MAX_REQUEST = 64;
const MAX_LOOP_ID = 96;

export function isResourceId(kind: ResourceKind, id: string): boolean {
  if (kind === "case") return isProject(id);
  if (kind === "model") return new RegExp(`^${NAME_PATTERN}$`).test(id);
  if (kind === "experiment") return id.length <= MAX_REQUEST && SHAPES.experiment.test(id);
  if (kind === "loop") return id.length <= MAX_LOOP_ID && SHAPES.loop.test(id);
  return SHAPES[kind].test(id);
}

/** The kind an id's own shape names, or null (an id of the other shapes, a marker, a plain word). A model and a case are never guessed. */
export function kindOfId(id: string): Exclude<ResourceKind, "case" | "model" | "experiment" | "tracking_experiment" | "tracking_run" | "evaluation" | "loop"> | null {
  for (const kind of ["candidate", "release", "permit", "workflow", "job", "quick"] as const) if (SHAPES[kind].test(id)) return kind;
  return null;
}

/** The improvement request an experiment loop id belongs to (`exploop-<request>-<generation>`), or null (a development loop has none). */
export function requestOfLoop(loopId: string): string | null {
  const m = new RegExp(`^exploop-(${NAME_PATTERN})-[0-9]{1,4}$`).exec(loopId);
  return m?.[1] ?? null;
}

/** The detail screens' addresses, in the form the router reads (also used to say a page is addressed by its id). */
export const DETAIL_PATTERNS: readonly string[] = [
  // @generated screens:detail-patterns begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/cases/:case",
  "/models/:digest",
  "/releases/:release",
  "/permits/:permit",
  "/pipelines/:workflow",
  "/experiments/:request",
  "/development/:loop",
  "/jobs/:job",
  "/quick/:run",
  "/tracking/:experiment",
  "/tracking/runs/:run",
  "/evaluations/:report",
  // @generated screens:detail-patterns end
];

export interface ResourceRef {
  readonly kind: ResourceKind;
  readonly id: string;
  /** A model is a model OF a case: the case it belongs to. */
  readonly case?: string | null | undefined;
}

export type ResourceTarget =
  | { readonly ok: true; readonly pathname: string; readonly search: string }
  | { readonly ok: false; readonly reason: string };

/**
 * The path of a detail screen. The id is NOT encoded and not checked here: `resourceTarget` checks its shape first, and
 * every shape is made of lower-case letters, digits, `-` and `:` only (a digest has a colon, as the screen's address has).
 */
export function detailPath(kind: Exclude<ResourceKind, "model">, id: string): string {
  switch (kind) {
    case "case":
      return `/cases/${id}`;
    case "candidate":
      return `/models/${id}`;
    case "release":
      return `/releases/${id}`;
    case "permit":
      return `/permits/${id}`;
    case "workflow":
      return `/pipelines/${id}`;
    case "experiment":
      return `/experiments/${id}`;
    case "job":
      return `/jobs/${id}`;
    case "quick":
      return `/quick/${id}`;
    case "tracking_experiment":
      return `/tracking/${id}`;
    case "tracking_run":
      return `/tracking/runs/${id}`;
    case "evaluation":
      return `/evaluations/${id}`;
    case "loop":
      return `/development/${id}`;
  }
}

/**
 * The read that answers for a resource's detail screen (the backend's route, one per kind that has one). A model has
 * none of its own: it is a part of a case, and its link opens the candidate list filtered to it.
 */
export function detailApiPath(kind: Exclude<ResourceKind, "model">, id: string): string {
  switch (kind) {
    case "case":
      return `/api/cases/${id}`;
    case "candidate":
      return `/api/candidates/${id}`;
    case "release":
      return `/api/releases/${id}`;
    case "permit":
      return `/api/permits/${id}`;
    case "workflow":
      return `/api/pipelines/${id}`;
    case "experiment":
      return `/api/experiments/${id}`;
    case "job":
      return `/api/jobs/${id}`;
    case "quick":
      return `/api/quick/${id}`;
    case "tracking_experiment":
      return `/api/tracking/experiments/${id}`;
    case "tracking_run":
      return `/api/tracking/runs/${id}`;
    case "evaluation":
      return `/api/evaluations/${id}`;
    case "loop":
      return `/api/development/${id}`;
  }
}

/** Why a value that is not an id of its kind is not opened (said in words next to it). */
export function whyNotALink(t: Translate, kind: ResourceKind, id: string, owner?: string | null): string {
  const word = kindWord(kind, t);
  if (id.trim() === "") return t("links.why.no_id", { kind: word });
  if (MARKER.test(id)) return t("links.why.marker", { kind: word });
  if (kind === "model") {
    if (owner === undefined || owner === null || !isProject(owner)) return t("links.why.no_case");
    return t("links.why.not_of_case", { id, case: owner });
  }
  return t("links.why.not_shaped", { kind: word });
}

/**
 * Where a resource is, or why it is not a link. `currentSearch` is the query of the address the link is on: a link to
 * a detail screen carries its Project and Model (the screen is not filtered by them, but the selection stays), and a
 * link to a model sets them to that model's case and itself.
 */
export function resourceTarget(ref: ResourceRef, currentSearch: string, t: Translate): ResourceTarget {
  const { kind, id } = ref;
  if (kind === "model") {
    const owner = ref.case;
    if (owner === undefined || owner === null || !isProject(owner) || !isModelOf(owner, id)) {
      return { ok: false, reason: whyNotALink(t, kind, id, owner) };
    }
    return { ok: true, pathname: "/models", search: selectionSearch({ project: owner, model: id }, parseLang(currentSearch)) };
  }
  if (!isResourceId(kind, id)) return { ok: false, reason: whyNotALink(t, kind, id) };
  return { ok: true, pathname: detailPath(kind, id), search: carriedSearch(currentSearch) };
}

export type { CaseName };
