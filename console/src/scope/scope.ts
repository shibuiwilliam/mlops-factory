/**
 * The Project and Model of the console (ADR-0073 decision 2, Y15).
 *
 * A Project is a case (`anomaly`, `fraud` ...); a Model is one of that case's models. The selection lives in the URL
 * query (`#/models?project=anomaly&model=iforest`) and nowhere else: nothing is stored on the server, and the browser's
 * storage is not used (a guard in tests/unit/test_y22_console_open_ui.py forbids it). Everything here is a pure
 * function of a query string, so a reload, a back or forward step and a copied address give the same selection.
 *
 * The closed vocabulary is `vocabulary.json` (the ids of `mlops_factory.console.readmodels.vocab.CASE_MODELS`; a
 * Python test compares the two). A value outside it is never sent to the backend: `parseSelection` drops it AND says
 * what it dropped and why, so the screen can show the reason instead of silently changing the selection.
 */
import type { CaseName, ModelId, ScopeQuery } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { parseLang, withLang, type Locale } from "../i18n/locale";
import type { Translate } from "../i18n/translate";
import vocabulary from "./vocabulary.json";

/** The models of each case, in the order the backend lists them. */
export const CASE_MODELS: Readonly<Record<CaseName, readonly ModelId[]>> = vocabulary as Record<CaseName, readonly ModelId[]>;

export function isProject(text: string | null | undefined): text is CaseName {
  return CASE_NAMES.some((c) => c === text);
}

export function modelsOf(project: CaseName): readonly ModelId[] {
  return CASE_MODELS[project];
}

export function isModelOf(project: CaseName, text: string | null | undefined): text is ModelId {
  return modelsOf(project).some((m) => m === text);
}

export type { ScopeQuery };

export type ProblemCode = "repeated" | "unknown" | "needs_project" | "not_of_project" | "case_ignored";

/**
 * One value of the address that was ignored, and why. It holds the values the sentence is made of (what the address
 * said, which is never translated) and not the sentence: `problemText` says it in the language of the screen.
 */
export interface ScopeProblem {
  readonly param: "project" | "model" | "case";
  readonly code: ProblemCode;
  /** What the address gave: the repeated values, or the one value that was ignored. */
  readonly values: readonly string[];
  /** The Project the problem is about (for a model that is not of it, and for a `case` that it overrides). */
  readonly project?: CaseName;
}

export interface Selection extends ScopeQuery {
  /** What the address asked for that could not be used (empty when the address is fine). */
  readonly problems: readonly ScopeProblem[];
}

const SHOWN = 40;
/** How many values of a repeated parameter are listed: the rest is counted (10,000 repeats must not make a page). */
const LISTED = 5;

/**
 * Control characters, the bidirectional controls and the invisible joiners: shown as escapes, never as themselves
 * (a right-to-left override in an address could reorder the words of the notice that explains it).
 */
const INVISIBLE_RANGES: readonly (readonly [number, number])[] = [
  [0x0000, 0x001f], // C0 controls
  [0x007f, 0x009f], // DEL and C1 controls
  [0x061c, 0x061c], // Arabic letter mark
  [0x200b, 0x200f], // zero-width characters and the left and right marks
  [0x2028, 0x202e], // line and paragraph separators, the embeddings and overrides
  [0x2060, 0x206f], // word joiner, the isolates and the deprecated format characters
  [0xfeff, 0xfeff], // byte order mark
];

function escaped(char: string): string {
  if (char === '"') return '\\"';
  if (char === "\\") return "\\\\";
  const code = char.codePointAt(0) ?? 0;
  if (!INVISIBLE_RANGES.some(([low, high]) => code >= low && code <= high)) return char;
  return `\\u{${code.toString(16).toUpperCase().padStart(4, "0")}}`;
}

/** A value from the address, as text for a person: bounded, quoted, control and bidi characters as escapes. (React escapes markup; it is never HTML.) */
export function shown(text: string): string {
  const chars = Array.from(text);
  const clipped = chars.slice(0, SHOWN).map(escaped).join("");
  return `"${clipped}${chars.length > SHOWN ? "…" : ""}"`;
}

/** The values of a repeated parameter: the first few, then how many more. */
function listed(values: readonly string[], t: Translate): string {
  const head = values.slice(0, LISTED).map(shown).join(", ");
  return values.length > LISTED ? t("scope.problem.more", { head, count: String(values.length - LISTED) }) : head;
}

/** What went wrong with a value of the address, as a sentence in the language of `t`. */
export function problemText(problem: ScopeProblem, t: Translate): string {
  const first = problem.values[0] ?? "";
  const project = problem.project ?? "";
  switch (problem.code) {
    case "repeated":
      return t(problem.param === "model" ? "scope.problem.model_repeated" : "scope.problem.project_repeated", {
        count: String(problem.values.length),
        values: listed(problem.values, t),
      });
    case "unknown":
      return t("scope.problem.project_unknown", { value: shown(first), choices: CASE_NAMES.join(", ") });
    case "needs_project":
      return t("scope.problem.model_needs_project", { value: shown(first) });
    case "not_of_project":
      return t("scope.problem.model_not_of_project", {
        value: shown(first),
        project,
        choices: isProject(project) ? modelsOf(project).join(", ") : "",
      });
    case "case_ignored":
      return t("scope.problem.case_ignored", { values: listed(problem.values, t), project });
  }
}

/**
 * The selection an address asks for. Unknown values, a repeated parameter (`project` twice: which one is meant?), a
 * model with no valid project and a model of another project are ignored and listed in `problems`.
 */
export function parseSelection(search: string): Selection {
  const params = new URLSearchParams(search);
  const projects = params.getAll("project");
  const models = params.getAll("model");
  const problems: ScopeProblem[] = [];
  let project: CaseName | undefined;
  if (projects.length > 1) {
    problems.push({
      param: "project",
      code: "repeated",
      values: projects,
    });
  } else if (projects.length === 1) {
    const raw = projects[0] ?? "";
    if (isProject(raw)) project = raw;
    else {
      problems.push({
        param: "project",
        code: "unknown",
        values: [raw],
      });
    }
  }
  let model: ModelId | undefined;
  if (models.length > 1) {
    problems.push({
      param: "model",
      code: "repeated",
      values: models,
    });
  } else if (models.length === 1) {
    const raw = models[0] ?? "";
    if (project === undefined) {
      problems.push({
        param: "model",
        code: "needs_project",
        values: [raw],
      });
    } else if (isModelOf(project, raw)) model = raw;
    else {
      problems.push({
        param: "model",
        code: "not_of_project",
        values: [raw],
        project,
      });
    }
  }
  // the older `?case=` filter of some screens is the same thing as a Project: it follows the Project, so a different one is ignored
  if (project !== undefined) {
    const cases = params.getAll("case").filter((c) => c !== project);
    if (cases.length > 0) {
      problems.push({
        param: "case",
        code: "case_ignored",
        values: cases,
        project,
      });
    }
  }
  return { project, model, problems };
}

/**
 * The scope part of the CURRENT address for a link to another screen: the project and model as written (also an
 * unusable value, so the notice that explains it stays until the address itself is corrected), and a `case` that the
 * Project overrides. Reads never use these raw values: only `parseSelection`'s valid ones.
 */
export function carriedSearch(search: string): string {
  const params = new URLSearchParams(search);
  const next = new URLSearchParams();
  for (const name of ["project", "model"]) for (const value of params.getAll(name)) next.append(name, value);
  if (parseSelection(search).problems.some((p) => p.param === "case")) {
    for (const value of params.getAll("case")) next.append("case", value);
  }
  // the language goes along (only a usable one: the notice for a bad `lang` is not needed, the default is used)
  const lang = parseLang(search);
  if (lang !== undefined) next.set("lang", lang);
  const text = next.toString();
  return text === "" ? "" : `?${text}`;
}

/** The scope part of an address for links: `` (no selection) or `?project=..` with the model when there is one, and the language when it is given. */
export function selectionSearch(selection: ScopeQuery, lang?: Locale): string {
  if (selection.project === undefined) return withLang("", lang);
  const params = new URLSearchParams({ project: selection.project });
  if (selection.model !== undefined) params.set("model", selection.model);
  return withLang(`?${params.toString()}`, lang);
}

/**
 * The address query after a new selection: the old `project` and `model` (also invalid or repeated ones) are removed,
 * the new ones set, and the other parameters kept. A page offset is dropped: the other project's rows have other
 * counts, so page 3 of one is not page 3 of the other. A model that does not belong to the new project is not set.
 */
export function withSelection(search: string, next: ScopeQuery): string {
  const params = new URLSearchParams(search);
  // a `case` that the old or the new Project overrides is dropped now, so it cannot come back silently with All projects
  const before = parseSelection(search).project;
  const overridden = (c: string) => (next.project === undefined ? before !== undefined && c !== before : c !== next.project);
  const keep = params.getAll("case").filter((c) => !overridden(c));
  params.delete("case");
  for (const c of keep) params.append("case", c);
  params.delete("project");
  params.delete("model");
  for (const key of [...params.keys()]) if (key.endsWith("offset")) params.delete(key);
  if (next.project !== undefined) {
    params.set("project", next.project);
    if (next.model !== undefined && isModelOf(next.project, next.model)) params.set("model", next.model);
  }
  const text = params.toString();
  return text === "" ? "" : `?${text}`;
}
