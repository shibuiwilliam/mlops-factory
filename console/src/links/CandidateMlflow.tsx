import { measuredNumber, measuredWord } from "../components/measure";
import { useCandidateDevMetrics } from "../api/detailQueries";
import { useCandidate } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { isResourceId } from "./resources";
import type { MlflowTarget } from "./external";
import { MlflowLinks } from "./MlflowLink";

/**
 * The MLflow screens of a candidate's own run and registry version (Y41, ADR-0085 decision 4), from what the candidate
 * document records and the console already reads: the tracking run the document names (read in the tracking store, so a
 * run that is not there is not linked) and the registry model name and version. A candidate that records neither says so.
 */
export function CandidateMlflow({ digest }: { digest: string }) {
  return isResourceId("candidate", digest) ? <Read digest={digest} /> : null;
}

function Read({ digest }: { digest: string }) {
  const t = useT();
  const dev = useCandidateDevMetrics(digest);
  const candidate = useCandidate(digest);
  if (dev.data === undefined && candidate.data === undefined) {
    return (
      <p className="hint" role="status" data-mlflow-candidate={dev.isError && candidate.isError ? "failed" : "loading"}>
        {t(dev.isError && candidate.isError ? "components.mlflow.candidate_failed" : "components.mlflow.loading")}
      </p>
    );
  }
  const found: MlflowTarget[] = [];
  const run = dev.data;
  if (run !== undefined && run.run_id !== null && run.run_id !== undefined && (run.dev_state === "recorded" || run.dev_state === "none_recorded")) {
    found.push({ kind: "run", run: run.run_id });
  }
  const item = candidate.data?.item;
  if (item !== undefined && item.integrity === "verified") {
    const model = measuredWord(item.registry_model);
    const version = measuredNumber(item.registry_version);
    if (model !== null && version !== null) found.push({ kind: "model_version", model, version });
  }
  if (found.length === 0) {
    return (
      <p className="hint" data-mlflow-candidate="none">
        {t("components.mlflow.candidate_none")}
      </p>
    );
  }
  return <MlflowLinks links={found} />;
}
