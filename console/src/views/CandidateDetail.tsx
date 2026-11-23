import { useNavigate, useParams } from "react-router";
import { DIGEST } from "../api/client";
import { useCandidate } from "../api/queries";
import { CandidateFacts } from "../components/CandidateFacts";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { SourcesPanel } from "../components/SourcesPanel";

function Detail({ digest }: { digest: string }) {
  const query = useCandidate(digest);
  const data = query.data;
  return (
    <>
      {query.isPending ? <p role="status">Loading the candidate…</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <CandidateFacts item={data.item} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </>
  );
}

/** One candidate by digest. The identifier in the address is checked before any request is made. */
export function CandidateDetail() {
  const { digest } = useParams();
  const navigate = useNavigate();
  return (
    <section aria-labelledby="candidate-title">
      <h2 id="candidate-title">Candidate</h2>
      <button
        type="button"
        onClick={() => {
          void navigate("/models");
        }}
      >
        Back to the candidates
      </button>
      {digest !== undefined && DIGEST.test(digest) ? (
        <Detail digest={digest} />
      ) : (
        <p className="notice notice-error" role="alert" data-kind="invalid">
          The identifier in the address is not a sha256 digest, so nothing was requested.
        </p>
      )}
    </section>
  );
}
