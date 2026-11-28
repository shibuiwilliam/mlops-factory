import { isApiError } from "../api/errors";
import { useT } from "../i18n/I18nProvider";
import { ErrorNotice } from "./ErrorNotice";
import { Heading } from "./Heading";
import { ResultSummary, maybeApplied, type OperationOutcome } from "./ActionPanel";

/**
 * The outcome of the last operation, kept on the Operations screen after the panel that sent it is gone. When the
 * kill switch changes, the screen offers Resume where it offered Stop, which unmounts the Stop panel and its own
 * summary; this panel holds the answer (done, already done, replayed; the counts; the audit note) until the person
 * dismisses it or runs another operation. A failure is held too, and when the call had no answer (a timeout, a
 * dropped connection, a server error) it says the operation may nevertheless have been applied: read the current
 * state before trying again.
 */
export function LastOperation({ outcome, onDismiss }: { outcome: OperationOutcome; onDismiss: () => void }) {
  const t = useT();
  const failed = "error" in outcome;
  return (
    <section
      aria-labelledby="last-operation-title"
      className="panel last-operation"
      data-last-operation={failed ? "failed" : "done"}
    >
      <Heading level={3} id="last-operation-title" term="concept.last_operation">
        {t("components.last.title", { title: outcome.title })}
      </Heading>
      {"error" in outcome ? (
        <>
          <ErrorNotice error={outcome.error} />
          {maybeApplied(outcome.error) ? (
            <p className="notice notice-warn" role="note" data-may-have-applied="true">
              {t("components.last.state_changed", {
                first:
                  isApiError(outcome.error) && outcome.error.status !== null
                    ? t("components.last.answered_failure")
                    : t("components.last.no_answer"),
              })}
            </p>
          ) : null}
        </>
      ) : (
        <ResultSummary result={outcome.result} />
      )}
      <button type="button" onClick={onDismiss}>
        {t("components.last.dismiss")}
      </button>
    </section>
  );
}
