import type { ReactNode } from "react";
import type { TermId } from "../glossary";
import { InfoChip } from "./InfoChip";

/** A column header with the chip of what the column holds (`scope="col"`; the title stays the header's own text). */
export function Col({ term, children }: { term: TermId; children: ReactNode }) {
  return (
    <th scope="col">
      {children}
      <InfoChip term={term} />
    </th>
  );
}
