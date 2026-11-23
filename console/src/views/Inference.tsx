import { useInference } from "../api/queries";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { usePageState } from "../components/usePage";

/** Request, error and latency aggregates of the inference service, as recorded in the ledger. */
export function Inference() {
  const page = usePageState();
  const query = useInference({ limit: page.limit, offset: page.offset });
  return (
    <section aria-labelledby="inference-title">
      <h2 id="inference-title">Inference</h2>
      <PagedRowsPanel
        id="inference-rows"
        title="Counts, latency and errors"
        query={query}
        page={page}
        note="Aggregates only: no request input and no prediction is shown."
      />
    </section>
  );
}
