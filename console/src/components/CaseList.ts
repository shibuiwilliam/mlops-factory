import type { CaseName } from "../api/client";

/** The factory's six cases (the API's `CaseName`); used for the filter controls. */
export const CASE_NAMES: readonly CaseName[] = ["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"];

/**
 * Every name a record of a case may carry: a record written before the rename holds the old name (`anomaly`), a later
 * one the new (`anomaly_demo`). The console shows both under the one case; only an id that names a workflow or an MLflow
 * object may hold the old name (the Project of a screen is always the new one).
 */
export const RECORD_CASE_NAMES: readonly string[] = [...CASE_NAMES.map((name) => name.replace(/_demo$/, "")), ...CASE_NAMES];

/**
 * The pattern of a strict name (a model, an experiment request, a registry or trial name): words joined by `-`, at
 * most 8 of them. A word is `[a-z0-9]+` or the id of a case (`anomaly_demo`): that is the only place an underscore is
 * accepted, as in the backend (`vocab.NAME_PATTERN`).
 */
const NAME_WORD = `(?:${CASE_NAMES.join("|")}|[a-z0-9]+)`;
export const NAME_PATTERN: string = `${NAME_WORD}(?:-${NAME_WORD}){0,7}`;
