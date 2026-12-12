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
 * checked by the console-e2e of Y43, not here.
 */
export type MlflowTarget =
  | { readonly kind: "home" }
  | { readonly kind: "experiment"; readonly experiment: string }
  | { readonly kind: "run"; readonly run: string; readonly experiment?: string | null | undefined }
  | { readonly kind: "model_version"; readonly model: string; readonly version: number };

const EXPERIMENT_ID = /^[0-9]{1,19}$/;
const RUN_ID = /^[0-9a-f]{32}$/;
const MODEL_NAME = /^[a-z0-9]+(?:-[a-z0-9]+){0,7}$/;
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
