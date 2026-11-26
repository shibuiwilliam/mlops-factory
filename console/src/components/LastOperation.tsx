import { isApiError } from "../api/errors";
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
  const failed = "error" in outcome;
  return (
    <section
      aria-labelledby="last-operation-title"
      className="panel last-operation"
      data-last-operation={failed ? "failed" : "done"}
    >
      <Heading level={3} id="last-operation-title" term="concept.last_operation">
        Last operation: {outcome.title}
      </Heading>
      {"error" in outcome ? (
        <>
          <ErrorNotice error={outcome.error} />
          {maybeApplied(outcome.error) ? (
            <p className="notice notice-warn" role="note" data-may-have-applied="true">
              {isApiError(outcome.error) && outcome.error.status !== null
                ? "The console answered with a failure, but the operation may nevertheless have been carried out."
                : "No answer was received, so the operation may nevertheless have been carried out."}{" "}
              The state may have changed: read the kill switch and the ledger before trying again.
            </p>
          ) : null}
        </>
      ) : (
        <ResultSummary result={outcome.result} />
      )}
      <button type="button" onClick={onDismiss}>
        Dismiss
      </button>
    </section>
  );
}
