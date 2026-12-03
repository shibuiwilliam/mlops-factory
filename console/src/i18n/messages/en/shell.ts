/** The frame of the console (Y24): the header, the navigation, the notices of the application frame. English is the type of record. */
export const shell = {
  "shell.title": "MLOps Factory console",
  "shell.brand": "MLOps Factory console",
  "shell.who.unknown": "operating actor unknown",
  "shell.who.operating": "operations run as {actor} · {role}",
  "shell.who.read_only": "read-only · no operating actor",
  "shell.nav.aria": "Views",
  "shell.main.aria": "View",
  "shell.not_found": "Not found",
  "shell.view_failed.title": "This screen failed to render.",
  "shell.view_failed.body":
    "The rest of the console is unaffected: the bar above still says who operations run as, and the other screens work. Choose another view, or reload this page to try this one again.",
  // @generated screens:nav-labels begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "shell.nav.getting_started": "Getting Started",
  "shell.nav.overview": "Overview",
  "shell.nav.cases": "Cases",
  "shell.nav.models": "Models",
  "shell.nav.release": "Release",
  "shell.nav.inference": "Inference",
  "shell.nav.monitoring": "Monitoring and review",
  "shell.nav.ledger": "Ledger",
  "shell.nav.operations": "Operations",
  "shell.nav.pipelines": "Pipelines",
  "shell.nav.search": "Search",
  "shell.nav.development": "Development",
  "shell.nav.async_jobs": "Inference jobs",
  "shell.nav.quick": "Quick",
  "shell.nav.tracking": "Tracking",
  "shell.nav.evaluations": "Evaluations",
  "shell.nav.data": "Data & Reports",
  "shell.nav.activity": "Activity",
  // @generated screens:nav-labels end
} as const;
