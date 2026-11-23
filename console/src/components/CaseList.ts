import type { CaseName } from "../api/client";

/** The factory's six cases (the API's `CaseName`); used for the filter controls. */
export const CASE_NAMES: readonly CaseName[] = ["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"];
