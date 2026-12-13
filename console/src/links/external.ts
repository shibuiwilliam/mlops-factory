import { NAME_PATTERN, RECORD_CASE_NAMES } from "../components/CaseList";

/**
 * The addresses outside the console that it may link to, and the one rule for them (Y41, ADR-0085 decision 3):
 * only this machine's loopback, a base the BACKEND read from the tool's own server record, and a path made from ids
 * the console itself read and checked. Nothing here makes an anchor (that is `components/ExternalLink.tsx`, the only
 * file that may) and no address of any tool is written in the sources: a base is data, never a literal.
 *
 * What is accepted is written out, not parsed leniently: a browser's URL parser reads `2130706433`, `0x7f.1` and
 * `127.1` as the loopback and `127.0.0.1@evil.example` as a user name on another host, so the text is matched against
 * the exact forms first and only then parsed to check what the parser makes of it.
 */

/** `scheme://host[:port]` with a loopback host written in one of its three plain forms, a port without leading zeros, and no path, query, user or fragment. */
const LOOPBACK_BASE = /^(http|https):\/\/(127\.0\.0\.1|localhost|\[::1\])(?::([1-9][0-9]{0,4}))?\/?$/;
const SCHEME_END = ":" + "//";
const HOSTNAMES = new Set(["127.0.0.1", "localhost", "[::1]"]);

/**
 * The origin of a loopback base (`scheme://host[:port]`), or null for anything else: another host (including a user
 * name that looks like the loopback, a name that merely starts with it, and the decimal, hexadecimal, shortened and
 * IPv6-mapped spellings of it), another scheme, a port out of range, a path, a query, a fragment or credentials.
 */
export function loopbackOrigin(base: unknown): string | null {
  if (typeof base !== "string" || base.length > 40) return null;
  const m = LOOPBACK_BASE.exec(base);
  if (m === null) return null;
  const [, scheme, host, port] = m;
  if (scheme === undefined || host === undefined) return null;
  if (port !== undefined && Number(port) > 65535) return null;
  const origin = `${scheme}${SCHEME_END}${host}${port === undefined ? "" : `:${port}`}`;
  let parsed: URL;
  try {
    parsed = new URL(origin);
  } catch {
    return null;
  }
  // the parser's own rewrite of the address must be the address itself: with no credentials, path, query or fragment, and
  // no port that the scheme would drop (a default port is written without one, so it is not accepted spelled out)
  const same = parsed.protocol === `${scheme}:` && HOSTNAMES.has(parsed.hostname) && parsed.hostname === host && parsed.toString() === `${origin}/`;
  return same ? origin : null;
}

/** What may follow `#` in the address of a tool's screen: path segments of the characters its ids are made of. */
const HASH_PATH = /^\/(?:[A-Za-z0-9._~-]+(?:\/[A-Za-z0-9._~-]+){0,7})?$/;

/** The address of a screen of a tool whose router keeps its place after `#`: `origin/#/path`, or null when either part is refused. */
export function hashAddress(base: unknown, path: string): string | null {
  const origin = loopbackOrigin(base);
  if (origin === null || !HASH_PATH.test(path) || path.includes("..")) return null;
  return `${origin}/#${path}`;
}

// ----------------------------------------------------------------------------- MLflow

/**
 * The screens of the MLflow UI that the console links to. The forms were checked in the bundled UI of the locked MLflow
 * (3.18.0, `mlflow/server/js/build/static/js/main.*.js`): the UI is a hash router (`createHashRouter`) and its route
 * table has `/experiments/:experimentId`, `/experiments/:experimentId/runs/:runUuid`, the direct `/runs/:runUuid` (which
 * finds the experiment by itself) and `/models/:modelName/versions/:version`. Whether a real browser shows them is
 * NOT checked: the console-e2e of Y43 stubs the server answers and follows no link (design 17 §9.7).
 */
export type MlflowTarget =
  | { readonly kind: "home" }
  | { readonly kind: "experiment"; readonly experiment: string }
  | { readonly kind: "run"; readonly run: string; readonly experiment?: string | null | undefined }
  | { readonly kind: "model_version"; readonly model: string; readonly version: number };

const EXPERIMENT_ID = /^[0-9]{1,19}$/;
const RUN_ID = /^[0-9a-f]{32}$/;
const MODEL_NAME = new RegExp(`^${NAME_PATTERN}$`);
const MAX_VERSION = 1_000_000_000;

const joined = (...segments: readonly string[]): string => `/${segments.join("/")}`;

/** The path (after `#`) of an MLflow screen, or null when an id is not of the shape of its kind: a link is never made from a marker or an id of another shape. */
export function mlflowPath(target: MlflowTarget): string | null {
  switch (target.kind) {
    case "home":
      return "/experiments";
    case "experiment":
      return EXPERIMENT_ID.test(target.experiment) ? joined("experiments", target.experiment) : null;
    case "run": {
      if (!RUN_ID.test(target.run)) return null;
      const experiment = target.experiment;
      if (experiment === undefined || experiment === null) return joined("runs", target.run);
      return EXPERIMENT_ID.test(experiment) ? joined("experiments", experiment, "runs", target.run) : null;
    }
    case "model_version":
      return MODEL_NAME.test(target.model) && Number.isInteger(target.version) && target.version >= 1 && target.version <= MAX_VERSION
        ? joined("models", target.model, "versions", String(target.version))
        : null;
  }
}

/** The address of an MLflow screen on the server at `base`, or null (a base that is not the loopback, or an id of the wrong shape). */
export function mlflowAddress(base: unknown, target: MlflowTarget): string | null {
  const path = mlflowPath(target);
  return path === null ? null : hashAddress(base, path);
}

// ----------------------------------------------------------------------------- Temporal

/** What may follow the origin of a tool whose router uses the path itself (no `#`): one or more plain segments (none empty, none made only of dots: `.` and `..` are path steps, not names). */
const PLAIN_PATH = /^(?:\/(?!\.+(?:\/|$))[A-Za-z0-9._~-]+){1,8}$/;

/** The address of a screen of a tool whose router uses the path (`origin/path`), or null when either part is refused. */
export function pathAddress(base: unknown, path: string): string | null {
  const origin = loopbackOrigin(base);
  if (origin === null || !PLAIN_PATH.test(path) || path.includes("..")) return null;
  return `${origin}${path}`;
}

/**
 * The page of one workflow in the Temporal UI. What was verified and what was not: the route table of the bundled UI of the
 * locked Temporal CLI (1.6.1, UI 2.45.3) was read from the running dev server's own client bundle (`_app/immutable/entry/app.*.js`,
 * a path router, not a hash router) and has `/namespaces/[namespace]/workflows/[workflow]` and `.../workflows/[workflow]/[run]`;
 * the dev server answers both addresses with the UI (HTTP 200). NOT verified here: that a real browser shows the workflow's page
 * (the console-e2e of Y43 does not follow a link either; design 17 §9.7), and that the page without a run id leads to the latest run (the console's own pipeline address
 * has always been of this form; with a run id the page is that run's). The factory runs everything in the `default` namespace.
 */
export type TemporalTarget = { readonly workflow: string; readonly run?: string | null | undefined };

/** The workflow ids the factory makes: a pipeline's (`pipeline-<case>-<10>-<10>-<9>`, also a tuning trial's) and an asynchronous inference job's (`inference-ij-<10>-<10>-<9>`). */
const WORKFLOW_ID = new RegExp(`^(?:pipeline-(?:${RECORD_CASE_NAMES.join("|")})|inference-ij)-[0-9]{10}-[0-9]{10}-[0-9]{9}$`);
/** A Temporal run id: a lower-case UUID. */
const TEMPORAL_RUN_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/** Whether `id` is a workflow id the factory makes (a marker, a path, an encoded or another shape is not). */
export function isWorkflowId(id: unknown): id is string {
  return typeof id === "string" && WORKFLOW_ID.test(id);
}

/** The path of a workflow's page, or null when the id (or the run id, if one is given) is not of its shape: no link is made from any other text. */
export function temporalPath(target: TemporalTarget): string | null {
  if (!isWorkflowId(target.workflow)) return null;
  const run = target.run;
  if (run === undefined || run === null) return joined("namespaces", "default", "workflows", target.workflow);
  return TEMPORAL_RUN_ID.test(run) ? joined("namespaces", "default", "workflows", target.workflow, run) : null;
}

/** The address of a workflow's page on the Temporal UI at `base`, or null (a base that is not the loopback, or an id of the wrong shape). */
export function temporalAddress(base: unknown, target: TemporalTarget): string | null {
  const path = temporalPath(target);
  return path === null ? null : pathAddress(base, path);
}
