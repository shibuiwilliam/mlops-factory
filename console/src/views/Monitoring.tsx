import { useDrift, useFeedback, useReviewQueue } from "../api/queries";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { usePageState } from "../components/usePage";

/** Drift, feedback and the review queue: counts and status only (no input, label or comment). */
export function Monitoring() {
  const driftPage = usePageState("dr_");
  const feedbackPage = usePageState("fb_");
  const reviewPage = usePageState("rq_");
  const drift = useDrift({ limit: driftPage.limit, offset: driftPage.offset });
  const feedback = useFeedback({ limit: feedbackPage.limit, offset: feedbackPage.offset });
  const review = useReviewQueue({ limit: reviewPage.limit, offset: reviewPage.offset });
  return (
    <section aria-labelledby="monitoring-title">
      <h2 id="monitoring-title">Monitoring and review</h2>
      <p className="hint">Drift is a starting point for diagnosis; it does not retrain or promote anything.</p>
      <PagedRowsPanel id="monitoring-drift" title="Drift" query={drift} page={driftPage} />
      <PagedRowsPanel id="monitoring-feedback" title="Feedback and label quality" query={feedback} page={feedbackPage} />
      <PagedRowsPanel id="monitoring-review" title="Review queue" query={review} page={reviewPage} />
    </section>
  );
}
