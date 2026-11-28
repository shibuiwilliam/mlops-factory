import { isApiError, sayMsg, type ApiError, type ErrorKind } from "../api/errors";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey, Translate } from "../i18n/translate";

/** The title of each kind of failure (the words are the console's, in the language of the screen). */
export const TITLE_KEYS: Readonly<Record<ErrorKind, MessageKey>> = {
  forbidden: "components.error.title.forbidden",
  timeout: "components.error.title.timeout",
  rate_limited: "components.error.title.rate_limited",
  too_large: "components.error.title.too_large",
  invalid: "components.error.title.invalid",
  not_found: "components.error.title.not_found",
  conflict: "components.error.title.conflict",
  unavailable: "components.error.title.unavailable",
  server: "components.error.title.server",
  network: "components.error.title.network",
  unexpected: "components.error.title.unexpected",
};

const HINT_KEYS: Readonly<Record<ErrorKind, MessageKey>> = {
  forbidden: "components.error.hint.forbidden",
  timeout: "components.error.hint.timeout",
  invalid: "components.error.hint.invalid",
  unavailable: "components.error.hint.unavailable",
  network: "components.error.hint.network",
  not_found: "components.error.hint.not_found",
  conflict: "components.error.hint.conflict",
  rate_limited: "components.error.hint.rate_limited",
  too_large: "components.error.hint.too_large",
  server: "components.error.hint.server",
  unexpected: "components.error.hint.unexpected",
};

/** What a 409 of the console means for the person, by its machine code (a code it does not know has none). */
const CONFLICT_KEYS: Readonly<Record<string, MessageKey>> = {
  policy_inconclusive: "components.error.conflict.policy_inconclusive",
  stale_revision: "components.error.conflict.stale_revision",
  idempotency_conflict: "components.error.conflict.idempotency_conflict",
  not_presented: "components.error.conflict.not_presented",
};

/** The explanation of a 409 for its code, or null for a code with none. */
export function conflictHintText(code: string, t: Translate): string | null {
  const key = Object.hasOwn(CONFLICT_KEYS, code) ? CONFLICT_KEYS[code] : undefined;
  return key === undefined ? null : t(key);
}

/** `HTTP 409` for an answer, `no answer` when there was none. The status and the code are values, shown as they are. */
export function statusText(status: number | null, t: Translate): string {
  return status === null ? t("components.error.no_answer") : t("components.error.http", { status: String(status) });
}

/**
 * What the failure says: the sentences the console wrote itself (a call it refused to send, no answer) are catalog
 * messages in the language of the screen, and ONLY the reasons the backend answered with are shown as they are
 * (`data-i18n-skip`: the backend's own words, not console text).
 */
export function Reasons({ error }: { error: ApiError }) {
  const t = useT();
  if (error.messages.length > 0) {
    return (
      <ul>
        {error.messages.map((message, index) => (
          <li key={index}>{sayMsg(message, t)}</li>
        ))}
      </ul>
    );
  }
  if (error.reasons.length === 0) return null;
  return (
    <ul>
      {error.reasons.map((reason, index) => (
        <li key={index} data-i18n-skip="true">
          {reason}
        </li>
      ))}
    </ul>
  );
}

/**
 * An explicit failure of a read: the kind (401, 403, 408, 422, 503, network ...), the status, the machine
 * code and the console's reasons as text. It is never replaced by an
 * empty view or by the last success without a stale marker (see `FreshnessBar`).
 */
export function ErrorPanel({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const t = useT();
  if (!isApiError(error)) {
    return (
      <div role="alert" className="notice notice-error" data-kind="unexpected">
        <strong>{t("components.error.unexpected_title")}</strong>
        <p>{t("components.error.unexpected_panel")}</p>
        {onRetry ? (
          <button type="button" onClick={onRetry}>
            {t("components.error.retry")}
          </button>
        ) : null}
      </div>
    );
  }
  const conflict = error.kind === "conflict" ? conflictHintText(error.code, t) : null;
  return (
    <div role="alert" className="notice notice-error" data-kind={error.kind}>
      <strong>{t(TITLE_KEYS[error.kind])}</strong>
      <p className="notice-code">
        {statusText(error.status, t)} · {error.code}
      </p>
      <p>{t(HINT_KEYS[error.kind])}</p>
      {conflict === null ? null : <p>{conflict}</p>}
      <Reasons error={error} />
      {onRetry ? (
        <button type="button" onClick={onRetry}>
          {t("components.error.retry")}
        </button>
      ) : null}
    </div>
  );
}
