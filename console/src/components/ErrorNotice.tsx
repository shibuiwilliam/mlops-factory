import { isApiError } from "../api/errors";
import { useT } from "../i18n/I18nProvider";
import { Reasons, TITLE_KEYS, conflictHintText, statusText } from "./ErrorPanel";

/** An explicit failure: what happened, the machine code and the console's reasons, as plain text. */
export function ErrorNotice({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const t = useT();
  if (!isApiError(error)) {
    return (
      <div role="alert" className="notice notice-error" data-kind="unexpected">
        <strong>{t("components.error.unexpected_title")}</strong>
        <p>{t("components.error.unexpected_notice")}</p>
        {onRetry ? <button onClick={onRetry}>{t("components.error.retry")}</button> : null}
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
      {conflict === null ? null : <p>{conflict}</p>}
      <Reasons error={error} />
      {onRetry ? <button onClick={onRetry}>{t("components.error.retry")}</button> : null}
    </div>
  );
}
