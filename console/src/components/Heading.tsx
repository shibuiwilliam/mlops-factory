import type { ReactNode } from "react";
import type { TermId } from "../glossary";
import { InfoChip } from "./InfoChip";

/**
 * A heading with the chip of the concept it names. The chip sits NEXT to the heading, not inside it, so the
 * heading's accessible name (and the `aria-labelledby` of its section) stays the title alone.
 */
export function Heading({
  level,
  id,
  term,
  children,
}: {
  level: 2 | 3 | 4;
  id?: string;
  term: TermId;
  children: ReactNode;
}) {
  const props = id === undefined ? {} : { id };
  return (
    <div className="heading-row">
      {level === 2 ? (
        <h2 {...props}>{children}</h2>
      ) : level === 3 ? (
        <h3 {...props}>{children}</h3>
      ) : (
        <h4 {...props}>{children}</h4>
      )}
      <InfoChip term={term} />
    </div>
  );
}
