import type { ReactNode } from "react";
import type { TermId } from "../glossary";
import { InfoChip } from "./InfoChip";

/** A labelled fact in a description list (use inside `<dl className="facts">`), with the chip of what the label names. */
export function Fact({ label, term, children }: { label: string; term: TermId; children: ReactNode }) {
  return (
    <>
      <dt>
        {label}
        <InfoChip term={term} />
      </dt>
      <dd>{children}</dd>
    </>
  );
}
