/**
 * What the Getting Started page says (Y19, ADR-0073 decision 8). It is static text and it claims nothing the console
 * does not do:
 *  - the operations are NOT written here by hand: `OPERATION_GUIDE` is a `Record<OperationName, ...>` over the
 *    registry of `api/operations.ts`, so an operation added there without a line here (or a line here for a name
 *    the registry does not have) is a type error, and a test compares the rendered list with the registry and with
 *    the backend's routes;
 *  - the screens of the map are the entries of `nav.ts`; every walkthrough step and every link points at a path that
 *    `routes.tsx` serves (a test follows each of them);
 *  - there is no login and no permit operation, and the page says where a permit is issued instead.
 * The prose is in the catalog (`i18n/messages/{en,ja}/gettingStarted.ts`, Y27): the fields `summary`, `purpose` and `text`
 * hold the KEY of a message, so the page says it in the language of the address. The names of screens, operations and
 * commands stay as the console and the CLI spell them.
 */
import type { OperationName } from "../api/operations";
import type { TermId } from "../glossary";
import type { MessageKey } from "../i18n";

/** The route every operation is on: one screen, `/operations` (a test checks that a panel of it exists for each). */
export const OPERATIONS_PATH = "/operations";

export interface OperationGuide {
  /** the chip of the operation (the same entry the confirmation step of its panel shows) */
  readonly term: TermId;
  /** the message key of one sentence: what it does, no more than the glossary says */
  readonly summary: MessageKey;
  /**
   * The roles a person's actor can have for the operation to succeed (`contracts/policy/operations.yaml`, minus the
   * agent and service roles, which can never be the console's operating subject). Any other role is answered 403.
   * An integration test compares this with the policy file.
   */
  readonly roles: readonly string[];
}

const OPERATOR_ROLES = ["model_operator", "factory_admin"] as const;

export const OPERATION_GUIDE: Readonly<Record<OperationName, OperationGuide>> = {
  stop: {
    term: "operation.stop",
    summary: "gettingStarted.op.stop",
    roles: OPERATOR_ROLES,
  },
  resume: {
    term: "operation.resume",
    summary: "gettingStarted.op.resume",
    roles: OPERATOR_ROLES,
  },
  cancel_job: {
    term: "operation.cancel_job",
    summary: "gettingStarted.op.cancel_job",
    roles: OPERATOR_ROLES,
  },
  cancel_workflow: {
    term: "operation.cancel_workflow",
    summary: "gettingStarted.op.cancel_workflow",
    roles: OPERATOR_ROLES,
  },
  review_decide: {
    term: "operation.review_decide",
    summary: "gettingStarted.op.review_decide",
    roles: ["reviewer"],
  },
};

/** The group word and the short purpose of every screen of the navigation (a test: exactly the screens of `nav.ts`). */
export interface ScreenNote {
  readonly group: "guide" | "status" | "read" | "operate" | "develop";
  /**
   * the message key of the purpose: at most 16 characters in Japanese and 28 in English (a Japanese character is as wide
   * as two Latin letters), because it is drawn in a box (the table and the title hold the same words)
   */
  readonly purpose: MessageKey;
}

/** Generated from the declaration `screens.json` (I08), as are the purposes in the catalogs. */
export const SCREEN_NOTES: Readonly<Record<string, ScreenNote>> = {
  // @generated screens:screen-notes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/getting-started": { group: "guide", purpose: "gettingStarted.screen.guide" },
  "/": { group: "status", purpose: "gettingStarted.screen.overview" },
  "/cases": { group: "read", purpose: "gettingStarted.screen.cases" },
  "/models": { group: "read", purpose: "gettingStarted.screen.models" },
  "/release": { group: "read", purpose: "gettingStarted.screen.release" },
  "/inference": { group: "read", purpose: "gettingStarted.screen.inference" },
  "/monitoring": { group: "read", purpose: "gettingStarted.screen.monitoring" },
  "/ledger": { group: "read", purpose: "gettingStarted.screen.ledger" },
  "/operations": { group: "operate", purpose: "gettingStarted.screen.operations" },
  "/pipelines": { group: "develop", purpose: "gettingStarted.screen.pipelines" },
  "/search": { group: "develop", purpose: "gettingStarted.screen.search" },
  "/development": { group: "develop", purpose: "gettingStarted.screen.development" },
  "/async-jobs": { group: "develop", purpose: "gettingStarted.screen.async_jobs" },
  "/quick": { group: "develop", purpose: "gettingStarted.screen.quick" },
  "/tracking": { group: "develop", purpose: "gettingStarted.screen.tracking" },
  "/evaluations": { group: "develop", purpose: "gettingStarted.screen.evaluations" },
  "/data": { group: "develop", purpose: "gettingStarted.screen.data" },
  "/activity": { group: "develop", purpose: "gettingStarted.screen.activity" },
  // @generated screens:screen-notes end
};

export interface Step {
  /** a screen of the navigation (the link goes there, keeping the Project and Model of the address) */
  readonly path: string;
  /** the message key of the sentence; it names the screen the link goes to */
  readonly text: MessageKey;
}

/** The walkthrough: about three minutes, in the order a first visit reads the screens. Every `path` is in `nav.ts`. */
export const WALKTHROUGH: readonly Step[] = [
  { path: "/", text: "gettingStarted.walk.overview" },
  { path: "/cases", text: "gettingStarted.walk.cases" },
  { path: "/models", text: "gettingStarted.walk.models" },
  { path: "/pipelines", text: "gettingStarted.walk.pipelines" },
  { path: "/operations", text: "gettingStarted.walk.operations" },
];

/** The examples the page formats with the console's own formatters (never by hand): a raw value and what the screen shows. */
export const NUMBER_EXAMPLES: readonly string[] = ["0.16569", "1.0005", "0.0004"];
/** An instant, written as the API writes it; the page shows it in the browser's zone as `yyyy-mm-dd hh:mm:ss (zone)`. */
export const TIME_EXAMPLE = "2026-11-26T09:30:00Z";

/** How many glossary entries the lookup lists at most (the count of all matches is always said). */
export const GLOSSARY_LIMIT = 20;

/**
 * The commands the page names. Each is checked against the real CLI by tests/integration/test_y19_getting_started.py
 * (`factory permit` alone only prints its help: the page names the sub-commands that act).
 */
export const COMMANDS = {
  serveAs: "factory console serve --as <actor-id>",
  actorAdd: "factory permit actor-add",
  actorAddArgs: "--actor-id <id> --role <role>",
  permitIssue: "factory permit issue",
  permitRevoke: "factory permit revoke",
  permitServe: "factory permit serve",
} as const;
/** The default port of the review screen (`factory permit serve --port`, `factory demo --review-port`); it is up only while one of them runs. */
export const REVIEW_PORT = ":8200";
