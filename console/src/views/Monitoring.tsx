import { useDrift, useFeedback, useReviewQueue } from "../api/queries";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { DriftEvidence } from "../charts/placed/Drift";
import { totalOf } from "../charts/adapters";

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
      <Heading level={2} id="monitoring-title" term="screen.monitoring">
        Monitoring and review
      </Heading>
      <p className="hint">Drift is a starting point for diagnosis; it does not retrain or promote anything.</p>
      <PagedRowsPanel
        id="monitoring-drift"
        term="concept.drift"
        title="Drift"
        query={drift}
        page={driftPage}
        chart={(data) => <DriftEvidence rows={data.items} total={totalOf(data.total)} level={4} />}
      />
      <PagedRowsPanel id="monitoring-feedback" term="concept.feedback" title="Feedback and label quality" query={feedback} page={feedbackPage} />
      <PagedRowsPanel id="monitoring-review" term="concept.review_queue" title="Review queue" query={review} page={reviewPage} />
    </section>
  );
}
