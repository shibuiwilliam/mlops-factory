import { useDrift, useFeedback, useReviewQueue } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { DriftEvidence } from "../charts/placed/Drift";
import { totalOf } from "../charts/adapters";

/** Drift, feedback and the review queue: counts and status only (no input, label or comment). */
export function Monitoring() {
  const t = useT();
  const driftPage = usePageState("dr_");
  const feedbackPage = usePageState("fb_");
  const reviewPage = usePageState("rq_");
  const drift = useDrift({ limit: driftPage.limit, offset: driftPage.offset });
  const feedback = useFeedback({ limit: feedbackPage.limit, offset: feedbackPage.offset });
  const review = useReviewQueue({ limit: reviewPage.limit, offset: reviewPage.offset });
  return (
    <section aria-labelledby="monitoring-title">
      <Heading level={2} id="monitoring-title" term="screen.monitoring">
        {t("views.monitoring.title")}
      </Heading>
      <p className="hint">{t("views.monitoring.hint")}</p>
      <PagedRowsPanel
        id="monitoring-drift"
        term="concept.drift"
        title={t("views.monitoring.drift")}
        query={drift}
        page={driftPage}
        chart={(data) => <DriftEvidence rows={data.items} total={totalOf(data.total)} level={4} />}
      />
      <PagedRowsPanel
        id="monitoring-feedback"
        term="concept.feedback"
        title={t("views.monitoring.feedback")}
        query={feedback}
        page={feedbackPage}
      />
      <PagedRowsPanel
        id="monitoring-review"
        term="concept.review_queue"
        title={t("views.monitoring.review")}
        query={review}
        page={reviewPage}
      />
    </section>
  );
}
