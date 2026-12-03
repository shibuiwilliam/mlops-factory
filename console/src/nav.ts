import type { MessageKey } from "./i18n/translate";

/**
 * The navigation of the console. `label` is the ENGLISH name of the view (what the tests, the documents and the
 * checks call it); the text shown comes from the catalog by `NAV_KEYS`, in the language of the address (a test keeps the
 * two equal in English). `task` names the task that implements a view not built yet.
 * The entries are generated from the declaration `screens.json` (I08): add a screen there, not here.
 */
export interface NavItem {
  readonly path: string;
  readonly label: string;
  readonly task: string | null;
}

export const NAV: readonly NavItem[] = [
  // @generated screens:nav begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  { path: "/getting-started", label: "Getting Started", task: null },
  { path: "/", label: "Overview", task: null },
  { path: "/cases", label: "Cases", task: null },
  { path: "/models", label: "Models", task: null },
  { path: "/release", label: "Release", task: null },
  { path: "/inference", label: "Inference", task: null },
  { path: "/monitoring", label: "Monitoring and review", task: null },
  { path: "/ledger", label: "Ledger", task: null },
  { path: "/operations", label: "Operations", task: null },
  { path: "/pipelines", label: "Pipelines", task: null },
  { path: "/search", label: "Search", task: null },
  { path: "/development", label: "Development", task: null },
  { path: "/async-jobs", label: "Inference jobs", task: null },
  { path: "/quick", label: "Quick", task: null },
  { path: "/tracking", label: "Tracking", task: null },
  { path: "/evaluations", label: "Evaluations", task: null },
  { path: "/data", label: "Data & Reports", task: null },
  { path: "/activity", label: "Activity", task: null },
  // @generated screens:nav end
];

/** The catalog key of the label of each view (`shell.nav.*`), by path. */
export const NAV_KEYS: Readonly<Record<string, MessageKey>> = {
  // @generated screens:nav-keys begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/getting-started": "shell.nav.getting_started",
  "/": "shell.nav.overview",
  "/cases": "shell.nav.cases",
  "/models": "shell.nav.models",
  "/release": "shell.nav.release",
  "/inference": "shell.nav.inference",
  "/monitoring": "shell.nav.monitoring",
  "/ledger": "shell.nav.ledger",
  "/operations": "shell.nav.operations",
  "/pipelines": "shell.nav.pipelines",
  "/search": "shell.nav.search",
  "/development": "shell.nav.development",
  "/async-jobs": "shell.nav.async_jobs",
  "/quick": "shell.nav.quick",
  "/tracking": "shell.nav.tracking",
  "/evaluations": "shell.nav.evaluations",
  "/data": "shell.nav.data",
  "/activity": "shell.nav.activity",
  // @generated screens:nav-keys end
};

/** The key of a navigation item's label; an item with no key is a bug (the test of the navigation lists every path). */
export function navKey(item: NavItem): MessageKey {
  const key = NAV_KEYS[item.path];
  if (key === undefined) throw new Error(`no label key for the view ${item.path}`);
  return key;
}
