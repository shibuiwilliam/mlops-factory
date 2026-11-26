import { useInference } from "../api/queries";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { InferenceLatency } from "../charts/placed/Inference";
import { totalOf } from "../charts/adapters";

/** Request, error and latency aggregates of the inference service, as recorded in the ledger. */
export function Inference() {
  const page = usePageState();
  const query = useInference({ limit: page.limit, offset: page.offset });
  return (
    <section aria-labelledby="inference-title">
      <Heading level={2} id="inference-title" term="screen.inference">
        Inference
      </Heading>
            <PagedRowsPanel
        id="inference-rows"
        term="concept.inference_aggregates"
        title="Counts, latency and errors"
        query={query}
        page={page}
        note="Aggregates only: no request input and no prediction is shown."
        chart={(data) => <InferenceLatency rows={data.items} total={totalOf(data.total)} level={4} />}
      />
    </section>
  );
}
