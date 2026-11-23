import type { CandidateItem } from "../api/client";
import { DigestText } from "./DigestText";
import { Fact } from "./Fact";
import { MeasureValue } from "./MeasureValue";
import { measuredWord, providedText } from "./measure";

/** `legacy` is what the API reports for candidates frozen before inference backends were recorded. */
export function BackendValue({ item }: { item: CandidateItem }) {
  const legacy = measuredWord(item.inference_backend) === "legacy";
  return (
    <>
      <MeasureValue measure={item.inference_backend} />
      {legacy ? <span className="hint"> (legacy: frozen before backends were recorded; see schema version)</span> : null}
    </>
  );
}

export function IntegrityText({ item }: { item: CandidateItem }) {
  return item.integrity === "verified" ? (
    <span data-integrity="verified">verified: the stored bytes match the digest</span>
  ) : (
    <strong data-integrity={item.integrity} className="flag-refused">
      {item.integrity === "digest_mismatch"
        ? "refused: the stored bytes do not match the digest"
        : "refused: the document cannot be read"}
    </strong>
  );
}

/** Every field of a candidate with its state: digest, case, registry version, Model Card, explanation, backend. */
export function CandidateFacts({ item }: { item: CandidateItem }) {
  return (
    <dl className="facts">
      <Fact label="Digest">
        <DigestText digest={item.candidate} />
      </Fact>
      <Fact label="Integrity">
        <IntegrityText item={item} />
      </Fact>
      <Fact label="Case">{providedText(item.case)}</Fact>
      <Fact label="Model id">{providedText(item.model_id)}</Fact>
      <Fact label="Schema version">{providedText(item.schema_version)}</Fact>
      <Fact label="Created at">{providedText(item.created_at)}</Fact>
      <Fact label="Registry model">
        <MeasureValue measure={item.registry_model} />
      </Fact>
      <Fact label="Registry version">
        <MeasureValue measure={item.registry_version} />
      </Fact>
      <Fact label="Inference backend">
        <BackendValue item={item} />
      </Fact>
      <Fact label="Backend format">
        <MeasureValue measure={item.backend_format} />
      </Fact>
      <Fact label="Model Card (digest of the file)">
        <MeasureValue measure={item.model_card} />
      </Fact>
      <Fact label="Explanation status">
        <MeasureValue measure={item.explanation} />
      </Fact>
      <Fact label="Explanation reports">
        <MeasureValue measure={item.explanation_reports} />
      </Fact>
    </dl>
  );
}
