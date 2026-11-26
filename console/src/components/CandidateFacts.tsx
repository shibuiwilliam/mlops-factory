import type { CandidateItem } from "../api/client";
import { DigestText } from "./DigestText";
import { Fact } from "./Fact";
import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";
import { Time } from "../format";
import { isBlank } from "../api/validate";
import { measuredWord, providedText } from "./measure";
import { ResourceLink } from "../links/ResourceLink";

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
  const inLegend = useInLegend();
  const mark = legendMark(inLegend, termId("word", item.integrity));
  return item.integrity === "verified" ? (
    <>
      <span data-integrity="verified" {...mark}>verified: the stored bytes match the digest</span>
      <NameChip kind="word" name="verified" />
    </>
  ) : (
    <>
      <strong data-integrity={item.integrity} className="flag-refused" {...mark}>
        {item.integrity === "digest_mismatch"
          ? "refused: the stored bytes do not match the digest"
          : "refused: the document cannot be read"}
      </strong>
      <NameChip kind="word" name={item.integrity} />
    </>
  );
}

/** The case or the model of a candidate: a link to it when the candidate names it, else "not provided". */
export function CaseAndModel({ item, part }: { item: CandidateItem; part: "case" | "model" }) {
  const name = part === "case" ? item.case : item.model_id;
  if (name === null || name === undefined || isBlank(name)) return <>{providedText(name)}</>;
  return part === "case" ? <ResourceLink kind="case" id={name} /> : <ResourceLink kind="model" id={name} owner={item.case} />;
}

/** Every field of a candidate with its state: digest, case, registry version, Model Card, explanation, backend. */
export function CandidateFacts({ item }: { item: CandidateItem }) {
  return (
    <dl className="facts">
      <Fact label="Digest" term="field.digest">
        <DigestText digest={item.candidate} />
      </Fact>
      <Fact label="Integrity" term="field.integrity">
        <IntegrityText item={item} />
      </Fact>
      <Fact label="Case" term="field.case">
        <CaseAndModel item={item} part="case" />
      </Fact>
      <Fact label="Model id" term="field.model_id">
        <CaseAndModel item={item} part="model" />
      </Fact>
      <Fact label="Schema version" term="field.schema_version">{providedText(item.schema_version)}</Fact>
      <Fact label="Created at" term="dimension.created_at">
        <Time value={item.created_at} />
      </Fact>
      <Fact label="Registry model" term="metric.registry_model">
        <MeasureValue measure={item.registry_model} />
      </Fact>
      <Fact label="Registry version" term="metric.registry_version">
        <MeasureValue measure={item.registry_version} />
      </Fact>
      <Fact label="Inference backend" term="metric.inference_backend">
        <BackendValue item={item} />
      </Fact>
      <Fact label="Backend format" term="metric.backend_format">
        <MeasureValue measure={item.backend_format} />
      </Fact>
      <Fact label="Model Card (digest of the file)" term="metric.model_card">
        <MeasureValue measure={item.model_card} />
      </Fact>
      <Fact label="Explanation status" term="metric.explanation_status">
        <MeasureValue measure={item.explanation} />
      </Fact>
      <Fact label="Explanation reports" term="metric.explanation_reports">
        <MeasureValue measure={item.explanation_reports} />
      </Fact>
    </dl>
  );
}
