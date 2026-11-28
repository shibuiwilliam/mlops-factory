/**
 * The words the charts share, as functions of `t` (Y30): the state of a measure, the reason of a gap, a message a
 * helper carries (`Msg`, so that a datum can hold a sentence that is translated where it is shown, not where it is made).
 * A value from the API (a reason code, a state name, a unit) is put in as it is, with its underscores read as spaces.
 */
import type { MessageKey, Translate } from "../i18n";

/** A message of the catalog with its values: what a helper hands to a component when the text depends on the language. */
export interface Msg {
  readonly key: MessageKey;
  readonly params?: Readonly<Record<string, string | number>> | undefined;
  /** The params that hold an identifier of the ledger (a status, a unit): they are put in as words or raw, as `identifierWords` says. */
  readonly identifiers?: readonly string[] | undefined;
}

/** `t` for a message that carries its own values. */
export function say(t: Translate, msg: Msg): string {
  const call = t as (key: MessageKey, params?: Record<string, string | number>) => string;
  if (msg.params === undefined) return call(msg.key);
  const params: Record<string, string | number> = { ...msg.params };
  for (const name of msg.identifiers ?? []) {
    const value = params[name];
    if (typeof value === "string") params[name] = identifierWords(t, value);
  }
  return call(msg.key, params);
}

/** A value of the API as words: its underscores read as spaces (the identifier itself is not changed). */
export function spaced(value: string): string {
  return value.replaceAll("_", " ");
}

/**
 * An identifier or key of the ledger (`llm_usd_estimated`, `integrity_mismatch`) as the screen shows it. English reads it as
 * words (`llm usd estimated`, as the console always did); Japanese shows it as it is (`llm_usd_estimated`), one token that
 * is an identifier and not a sentence. The language decides through the message `charts.identifier.style` ("words" or "raw").
 */
export function identifierWords(t: Translate, raw: string): string {
  return t("charts.identifier.style") === "raw" ? raw : spaced(raw);
}

/** The dimensions of a ledger row that name a row in a chart title, with the console's word for each (the value stays as the ledger gave it). */
const DIMENSION_KEY: Readonly<Record<string, MessageKey>> = {
  case: "charts.dimension.case",
  target: "charts.dimension.target",
  config_status: "charts.dimension.config_status",
  release_id: "charts.dimension.release_id",
  candidate: "charts.dimension.candidate",
  layer: "charts.dimension.layer",
  operation: "charts.dimension.operation",
  scope: "charts.dimension.scope",
  dimension: "charts.dimension.dimension",
  kind: "charts.dimension.kind",
  role: "charts.dimension.role",
  state: "charts.dimension.state",
  status: "charts.dimension.status",
  arm: "charts.dimension.arm",
  provenance: "charts.dimension.provenance",
  evidence: "charts.dimension.evidence",
  family: "charts.dimension.family",
};

/** The word for the name of a dimension (`release_id` is `release id` in English); a name the console has no word for is an identifier. */
export function dimensionName(t: Translate, name: string): string {
  const key = Object.hasOwn(DIMENSION_KEY, name) ? DIMENSION_KEY[name] : undefined;
  return key === undefined ? identifierWords(t, name) : t(key);
}

const STATE_KEY = {
  measured: "charts.word.measured",
  not_measured: "charts.word.not_measured",
  refused: "charts.word.refused",
} as const;

/** The word for the state of a measure. */
export function stateWord(t: Translate, state: keyof typeof STATE_KEY): string {
  return t(STATE_KEY[state]);
}

/** The reason of a gap, as a person reads it: the API's own reason code with spaces; the console's own `not_recorded`; or that none was given. */
export function reasonOf(t: Translate, reason: string | Msg | null | undefined): string {
  if (reason === null || reason === undefined || reason === "") return t("charts.reason.none");
  if (typeof reason === "object") return say(t, reason);
  if (reason === "not_recorded") return t("charts.reason.not_recorded");
  return identifierWords(t, reason);
}
