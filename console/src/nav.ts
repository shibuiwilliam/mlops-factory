/** The navigation of the console. `task` names the task that implements a view not built yet. */
export interface NavItem {
  readonly path: string;
  readonly label: string;
  readonly task: string | null;
}

export const NAV: readonly NavItem[] = [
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
];
