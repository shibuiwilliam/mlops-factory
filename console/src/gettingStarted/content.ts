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
 * The prose is Japanese (the console's explanations are, ADR-0073 decision 1); the names of screens, operations and
 * commands stay as the console and the CLI spell them.
 */
import type { OperationName } from "../api/operations";
import type { TermId } from "../glossary";

/** The route every operation is on: one screen, `/operations` (a test checks that a panel of it exists for each). */
export const OPERATIONS_PATH = "/operations";

export interface OperationGuide {
  /** the chip of the operation (the same entry the confirmation step of its panel shows) */
  readonly term: TermId;
  /** one sentence: what it does, no more than the glossary says */
  readonly summary: string;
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
    summary: "kill switchを立て、台帳が自分のものと示す実行中のjobを止める。factory全体に効く。",
    roles: OPERATOR_ROLES,
  },
  resume: {
    term: "operation.resume",
    summary: "kill switchを解除する。止めたjobは、解除しても再開されない。",
    roles: OPERATOR_ROLES,
  },
  cancel_job: {
    term: "operation.cancel_job",
    summary: "台帳のjobを、idを指定して1件取り消す。",
    roles: OPERATOR_ROLES,
  },
  cancel_workflow: {
    term: "operation.cancel_workflow",
    summary: "pipelineのworkflowの取消を、idを指定して1件、Temporalへ依頼する。",
    roles: OPERATOR_ROLES,
  },
  review_decide: {
    term: "operation.review_decide",
    summary: "人手レビューのitemに、保留（hold）か却下（reject）を、理由コードつきで記録する。ラベルの訂正・付与は、ここでは行えない。",
    roles: ["reviewer"],
  },
};

/** The group word and the short purpose of every screen of the navigation (a test: exactly the screens of `nav.ts`). */
export interface ScreenNote {
  readonly group: "guide" | "status" | "read" | "operate" | "develop";
  /** at most 16 characters: it is drawn in a box (the table and the title hold the same words) */
  readonly purpose: string;
}

export const SCREEN_NOTES: Readonly<Record<string, ScreenNote>> = {
  "/getting-started": { group: "guide", purpose: "使い方の案内" },
  "/": { group: "status", purpose: "全体の状態と予算" },
  "/cases": { group: "read", purpose: "6ケースと現在の候補" },
  "/models": { group: "read", purpose: "固定した候補の一覧" },
  "/release": { group: "read", purpose: "配備・permitの閲覧" },
  "/inference": { group: "read", purpose: "推論の件数と遅延" },
  "/monitoring": { group: "read", purpose: "driftとreviewの状態" },
  "/ledger": { group: "read", purpose: "jobと予算予約の記録" },
  "/operations": { group: "operate", purpose: "停止・取消・review" },
  "/pipelines": { group: "develop", purpose: "workflowのstage" },
  "/search": { group: "develop", purpose: "Optunaの探索" },
  "/development": { group: "develop", purpose: "実験・開発のloop" },
  "/async-jobs": { group: "develop", purpose: "非同期・batch推論job" },
};

export interface Step {
  /** a screen of the navigation (the link goes there, keeping the Project and Model of the address) */
  readonly path: string;
  readonly text: string;
}

/** The walkthrough: about three minutes, in the order a first visit reads the screens. Every `path` is in `nav.ts`. */
export const WALKTHROUGH: readonly Step[] = [
  { path: "/", text: "Overviewで、今の状態（予算の使用、kill switch、動いているprocess）を見る。" },
  { path: "/cases", text: "Casesで、ケースの契約と基準モデル、現在の候補を見る。画面の上のProjectで、見るケースを選べる（All projectsなら全体）。" },
  { path: "/models", text: "Modelsで、固定した候補のdigestと状態を見る。digestから候補の詳細へ移れる。" },
  { path: "/pipelines", text: "Pipelinesで、実行の進み方（stage）を見る。SearchとDevelopmentでは、探索とloopを見る。" },
  { path: "/operations", text: "Operationsは、止める必要があるときだけ開く。実行の前に確認の段がある。" },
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
