import { useMemo } from "react";
import { useLocation, useNavigate } from "react-router";
import type { CaseName, ScopeQuery } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { useFilter } from "../components/usePage";
import { carriedSearch, parseSelection, withSelection, type Selection } from "./scope";

/**
 * The selection of the address. It is read from the query of the current location on every render, so there is no
 * second copy that could differ from the address (a reload, a back step and a pasted link all give the same value).
 */
export function useSelection(): Selection {
  const { search } = useLocation();
  return useMemo(() => parseSelection(search), [search]);
}

/** What a read request carries: the valid Project and Model of the address, a stable object while they stay the same. */
export function useScopeQuery(): ScopeQuery {
  const { project, model } = useSelection();
  return useMemo(() => ({ project, model }), [project, model]);
}

/** Change the selection: a new history entry (the back button returns to the previous selection), other parameters kept. */
export function useSetSelection(): (next: ScopeQuery) => void {
  const location = useLocation();
  const navigate = useNavigate();
  return (next) => {
    void navigate({ pathname: location.pathname, search: withSelection(location.search, next) });
  };
}

/**
 * A link target that keeps the selection: `scoped("/models")` is `{ pathname: "/models", search: "?project=.." }`.
 * Only the Project and Model go along (and a `case` that the Project overrides); the other parameters of a screen (its
 * page, its filters) belong to it. A value that cannot be used goes along as written, so the notice that explains it
 * stays until the address itself is corrected.
 */
export function useScoped(): (pathname: string) => { pathname: string; search: string } {
  const { search: current } = useLocation();
  const search = carriedSearch(current);
  return (pathname) => ({ pathname, search });
}

/**
 * The Case filter that some screens had before the Project existed (`?case=`). A Project is the same thing, so while
 * one is selected the screen's own Case control shows it and is locked (a different `case` could only be refused: the
 * backend answers 422 for a `case` that is not the project): `forQuery` is what the request carries (the filter's own
 * value only when no Project is selected), `value` what the control shows.
 */
export function useCaseFilter(): {
  readonly value: CaseName | undefined;
  readonly set: (next: CaseName | undefined) => void;
  readonly locked: boolean;
  readonly forQuery: CaseName | undefined;
} {
  const { project } = useSelection();
  const [local, setLocal] = useFilter("case", CASE_NAMES);
  return { value: project ?? local, set: setLocal, locked: project !== undefined, forQuery: project === undefined ? local : undefined };
}
