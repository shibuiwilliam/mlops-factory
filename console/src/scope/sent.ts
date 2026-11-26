import type { ScopeQuery } from "../api/client";

/**
 * The selection each answer was ASKED for. The query that read it (`api/queries.ts`) records it on the answer object, so
 * a note can compare what the answer says it did with what was sent, not with what the address says now: the address can
 * change while an answer is on its way, and a comparison with the address would then warn for a good answer (or stay
 * quiet for a wrong one). The record is by object identity and holds nothing else; a refetch that returns the same
 * content keeps the object of the same selection (the selection is part of the query key).
 */
const SENT = new WeakMap<WeakKey, ScopeQuery>();

/** Record what `answer` was asked for (the Project and Model of the request) and return it. */
export function stamp<T extends object>(answer: T, sent: ScopeQuery): T {
  SENT.set(answer, { project: sent.project, model: sent.model });
  return answer;
}

/** What the request that returned `answer` carried, or undefined when it did not come from a scoped read. */
export function sentOf(answer: object): ScopeQuery | undefined {
  return SENT.get(answer);
}
