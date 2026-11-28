/**
 * The `chip` area of the catalog (Y27): the explanation chip and its note (`components/InfoChip.tsx`). The text of an
 * explanation itself is the glossary's (`glossary/entries/{,en/}*.json`), not a message. Keys are `chip.<name>`.
 */
export const chip = {
  "chip.explain": "Explain: {name}",
  "chip.announcer": "Explanation",
  "chip.key.meaning": "Meaning",
  "chip.key.reading": "How to read",
  "chip.key.caution": "Caution",
  "chip.key.source": "Source",
  "chip.key.current": "Current",
  "chip.fact.happens": "What happens",
  "chip.fact.who": "Who can run it",
  "chip.fact.undo": "Whether it can be undone",
  "chip.fact.audit": "What is audited",
  "chip.quote_open": "“",
  "chip.quote_close": "”",
  "chip.source_note": "(heading of a Japanese document)",
  "chip.footer":
    "This explanation describes how to read the screen. It is not a basis for a pass or fail verdict, a deployment decision, or a cause.",
  "chip.missing": "The glossary has no explanation for this term yet.",
  "chip.said.head": "{term}. Meaning: {meaning}",
  "chip.said.reading": "How to read: {text}",
  "chip.said.caution": "Caution: {text}",
  "chip.said.fact": "{label}: {text}",
  "chip.said.missing": "{id}. The glossary has no explanation for this term yet.",
  "chip.said.legend": "Terms in this table, {count}: {terms}",
  "chip.list_sep": ", ",
  "chip.legend.name": "the terms in this table",
  "chip.legend.hint": "Terms in this table",
  "chip.legend.title": "Terms in this table ({count})",
  "chip.legend.none": "No term in this table has an explanation.",
} as const;
