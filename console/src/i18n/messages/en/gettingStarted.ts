/**
 * The `gettingStarted` area of the catalog (Y27): the Getting Started page, its screen map, its glossary lookup and the
 * banner of the first visit. Keys are `gettingStarted.<name>`. A `{slot}` is filled with a value or, for an element
 * (a link, a code, a chip), by `rich` (`gettingStarted/rich.tsx`), so a sentence stays one message and the word order is
 * free. The names of screens are the navigation's (`shell.nav.*`); commands, paths, ports and operation names are
 * identifiers and are not translated.
 */
export const gettingStarted = {
  "gettingStarted.intro":
    "With this console you can see the state of MLOps Factory and perform a few operations. This page is a static guide and does not read ledger values. Choosing a Project does not change this page.",
  "gettingStarted.list_sep": ", ",
  "gettingStarted.roles_sep": ", ",

  "gettingStarted.scope.title": "What you can and cannot do",
  "gettingStarted.scope.can": "What you can do",
  "gettingStarted.scope.can_view":
    "See the state: the screens {screens} show a copy of what the ledger and the dashboard read. A value carries a status (measured, not measured, refused) and its source, and a value that was not measured is shown with its reason, not as 0.",
  "gettingStarted.scope.can_operate":
    "Operate: on the {operations} screen you can perform {count} operations (listed under \"How to operate\" below). Which operation succeeds is decided by the role of the operating actor. The backend refuses with 403 an operation the role does not allow.",
  "gettingStarted.scope.cannot": "What you cannot do",
  "gettingStarted.scope.cannot_raw":
    "Raw message text, images, customer history and evaluation labels are not shown. This console does not hold them.",
  "gettingStarted.scope.cannot_acceptance":
    "Acceptance evaluation cannot be run. This console has no such operation.",
  "gettingStarted.scope.cannot_promote":
    "Models cannot be promoted or deployed (Blue/Green switching). The {release} screen is view-only.",
  "gettingStarted.scope.cannot_permit":
    "Issuing and revoking a deployment permit (permit) cannot be done in this console. Do it with {issue} and {revoke} (both need the operator token), or on the review screen at {port}. The permit display in this console is view-only.",
  "gettingStarted.scope.cannot_criteria":
    "The evaluation criteria, the approval policy and the budget limits cannot be changed from this console.",
  "gettingStarted.scope.cannot_labels":
    "Labels cannot be corrected or assigned in this console. Do it on the review screen at {port}.",

  "gettingStarted.walk.title": "A 3-minute walkthrough",
  "gettingStarted.walk.item": "{screen}: {text}",
  "gettingStarted.walk.overview": "On Overview, see the current state (budget use, the kill switch, running processes).",
  "gettingStarted.walk.cases":
    "On Cases, see each case's contract, baseline model and current candidate. The Project at the top of the screen selects the case to see (All projects shows everything).",
  "gettingStarted.walk.models":
    "On Models, see the digest and state of each fixed candidate. From a digest you can go to the candidate's details.",
  "gettingStarted.walk.pipelines":
    "On Pipelines, see how a run progresses (stage). On Search and Development, see the search and the loop.",
  "gettingStarted.walk.operations":
    "Operations is opened only when something has to be stopped. There is a confirmation step before anything runs.",

  "gettingStarted.project.title": "How to choose the Project and Model",
  "gettingStarted.project.cases":
    "The Project at the top of the screen is a case (anomaly, fraud, forecast, recommendation, vision, nlp). All projects does not narrow the view.",
  "gettingStarted.project.model": "When you choose a Project, the Model selector appears. A Model is a model of that case{chip}",
  "gettingStarted.project.address":
    "What you chose is kept in the address as {query}. Reloading, going back and sharing the address give the same selection.",
  "gettingStarted.project.global":
    "Information that does not belong to a case (the kill switch, the overall budget and so on) is not narrowed. The screen then says \"Global: not filtered by Project\".",

  "gettingStarted.chips.title": "How to read the explanation chip (ⓘ)",
  "gettingStarted.chips.open":
    "Press the ⓘ beside a heading, an item name, a state, a metric or an operation to open its meaning, how to read it, caution and source. Enter or Space opens it, Esc closes it.",
  "gettingStarted.chips.operation":
    "The chip of an operation also tells what happens, who can run it, whether it can be undone, and what is recorded in the audit.",
  "gettingStarted.chips.description":
    "An explanation describes how to read the screen. It does not indicate an evaluation pass or fail, whether deployment is allowed, or a cause.",

  "gettingStarted.formats.title": "How to read numbers and times",
  "gettingStarted.formats.rounding":
    "A number with four or more decimal places is shown rounded to the third decimal place (trailing zeros are dropped). A non-zero value that is extremely small is shown as {small}. Hover over a rounded number to see its original value.",
  "gettingStarted.formats.examples":
    "Example: values with four or more decimal places are shown like {numbers}. Hover over each to see its original value.",
  "gettingStarted.formats.time":
    "Times are shown as {format} in this browser's time zone. Example: {example}. Hover over a time to see its original notation.",
  "gettingStarted.formats.optimistic":
    "The dev value that the search ({screen}) chose is an optimistic value picked from many trials. Do not read it as an acceptance result.",

  "gettingStarted.operating.title": "How to operate",
  "gettingStarted.operating.entry": "Nothing asks you to identify yourself: there is no entry screen and no field for entering a token.",
  "gettingStarted.operating.subject":
    "Operations are run as the human operating actor that the console decided on when it started: the actor given with {serveAs}, or the registered human actor if there is exactly one (a human actor is registered with {actorAdd}){chip}. When none is decided, the console is view-only, the operation controls are disabled, and the reason is shown.",
  "gettingStarted.operating.bar":
    "The bar at the top of the screen shows, on every page, whether operations are open, who they run as, and the reason if they cannot run. This bar cannot be closed{chip}.",
  "gettingStarted.operating.no_caller_check":
    "There is no identity check of the caller. Any process on this Mac that reaches this console's port can request an operation as the resolved operating actor, and a human and an agent are not told apart. However, an operation is put to the approval policy by that actor's role, and the backend refuses with 403 an operation the role does not allow. Operations are recorded in the audit.",
  "gettingStarted.operating.subject_changed":
    "If the registration of that actor changes after the start (for example, a token is renewed), writes are refused with {code}. Restart the console.",
  "gettingStarted.operating.where":
    "Operations are on the {screen} screen, and before anything runs there is a confirmation step (impact, the actor that runs it, reason). The result stays in the last operation{chip}.",
  "gettingStarted.operating.list": "Operations",
  "gettingStarted.operating.roles": "(roles that succeed: {roles})",
  "gettingStarted.operating.permit":
    "A deployment permit (permit) can be neither issued nor revoked in this console. Use {issue} and {revoke} (an operator token is needed), or the review screen ({port}). Open the review screen with {serve} (its default port is {port}, and it is open only while it runs). The permit display in the console is view-only{chip}.",

  "gettingStarted.op.stop":
    "Sets the kill switch and stops the running jobs that the ledger shows as its own. It affects the whole factory.",
  "gettingStarted.op.resume": "Clears the kill switch. Jobs that were stopped are not resumed by clearing it.",
  "gettingStarted.op.cancel_job": "Cancels one job of the ledger, given by its id.",
  "gettingStarted.op.cancel_workflow": "Asks Temporal to cancel one pipeline workflow, given by its id.",
  "gettingStarted.op.review_decide":
    "Records hold or reject, with a reason code, on an item of the human review. Labels cannot be corrected or assigned here.",

  // @generated screens:purposes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "gettingStarted.screen.guide": "How to use the console",
  "gettingStarted.screen.overview": "Overall state, budget",
  "gettingStarted.screen.cases": "6 cases, candidates",
  "gettingStarted.screen.models": "List of fixed candidates",
  "gettingStarted.screen.release": "Releases, permits (view)",
  "gettingStarted.screen.inference": "Inference counts, latency",
  "gettingStarted.screen.monitoring": "Drift and review state",
  "gettingStarted.screen.ledger": "Jobs, budget records",
  "gettingStarted.screen.operations": "Stop, cancel, review",
  "gettingStarted.screen.pipelines": "Workflow stages",
  "gettingStarted.screen.search": "Optuna searches",
  "gettingStarted.screen.development": "Experiments, dev loops",
  "gettingStarted.screen.async_jobs": "Async and batch jobs",
  "gettingStarted.screen.quick": "Quick modeling runs",
  "gettingStarted.screen.tracking": "MLflow runs and models",
  "gettingStarted.screen.evaluations": "Reports and acceptance rows",
  "gettingStarted.screen.data": "Manifests, cards and runs",
  "gettingStarted.screen.activity": "All runs in time order",
  // @generated screens:purposes end

  "gettingStarted.map.title": "Screen map",
  "gettingStarted.map.caption": "Screen map: the screens",
  "gettingStarted.map.col_screen": "Screen",
  "gettingStarted.map.col_group": "Group",
  "gettingStarted.map.col_shows": "What it shows",
  "gettingStarted.map.desc":
    "Map of {count} screens, two per row, in the order of the navigation: {screens}.",
  "gettingStarted.map.desc_item": "{label} ({group}: {purpose})",
  "gettingStarted.map.desc_sep": "; ",
  "gettingStarted.map.tip": "{label} ({group}): {purpose}",
  "gettingStarted.map.link_label": "{label} ({group})",
  "gettingStarted.map.key":
    "A box is a screen. There are no arrows, and the order is the same as in the navigation. Group words: guide (introduction), status (overall state), read (viewing), operate (operations), develop (how a run progresses).",
  "gettingStarted.map.links": "Open a screen",

  "gettingStarted.glossary.title": "Glossary",
  "gettingStarted.glossary.gap": " ",
  "gettingStarted.glossary.hint": "Every explanation in a chip is in the glossary. You can search it from here.",
  "gettingStarted.glossary.region": "Glossary",
  "gettingStarted.glossary.label": "Search the glossary",
  "gettingStarted.glossary.count_empty":
    "The glossary has {total} entries. Enter part of a name, an id or a meaning.",
  "gettingStarted.glossary.count_none": "No entry matches \"{query}\".",
  "gettingStarted.glossary.matched_one": "{count} entry matched.",
  "gettingStarted.glossary.matched_other": "{count} entries matched.",
  "gettingStarted.glossary.limited": "Showing the first {count}. Add words to narrow it down.",
  "gettingStarted.glossary.said_total": "The glossary has {total} entries.",
  "gettingStarted.glossary.said_none": "No entry matches.",
  "gettingStarted.glossary.said_matched_one": "{count} entry matched.",
  "gettingStarted.glossary.said_matched_other": "{count} entries matched.",
  "gettingStarted.glossary.said_limited": "Showing the first {count}.",
  "gettingStarted.glossary.more": "How to read and caution",
  "gettingStarted.glossary.reading": "How to read: {text}",
  "gettingStarted.glossary.caution": "Caution: {text}",

  "gettingStarted.banner.aria": "First visit",
  "gettingStarted.banner.text":
    "When you use the console for the first time, read {link} (what you can and cannot do, a 3-minute walkthrough, how to operate).",
  "gettingStarted.banner.close": "Close",
} as const;
