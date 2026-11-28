import { useLocation, useNavigate } from "react-router";
import { MAX_PAGE_SIZE } from "../api/client";
import { useT } from "../i18n/I18nProvider";

export const DEFAULT_LIMIT = 50;
export const MAX_OFFSET = 1_000_000;
export const PAGE_SIZES: readonly number[] = [10, 25, 50, 100];

export interface PageState {
  readonly limit: number;
  readonly offset: number;
  /** Why the address asked for a page the console would refuse (null: it is fine). */
  readonly invalid: string | null;
  readonly set: (next: { limit: number; offset: number }) => void;
}

/**
 * The query part of the address and a way to change it. (`useSearchParams` of React Router is not used:
 * it brings a polyfill whose source names an external URL, which the bundle check refuses.)
 */
function useSearch(): [URLSearchParams, (update: (previous: URLSearchParams) => URLSearchParams) => void] {
  const location = useLocation();
  const navigate = useNavigate();
  const params = new URLSearchParams(location.search);
  return [
    params,
    (update) => {
      const next = update(new URLSearchParams(location.search)).toString();
      void navigate({ pathname: location.pathname, search: next === "" ? "" : `?${next}` }, { replace: true });
    },
  ];
}

function wholeNumber(text: string): number | null {
  return /^\d{1,9}$/.test(text) ? Number(text) : null;
}

/**
 * The page of a list, kept in the address (`#/ledger?limit=25&offset=50`, with a prefix when a screen has
 * several lists). A value the console would refuse (a `limit` above 100, a negative or huge `offset`, text)
 * is not sent: the default page is used and `invalid` says why. The controls never offer more than 100.
 */
export function usePageState(prefix = ""): PageState {
  const t = useT();
  const [params, setParams] = useSearch();
  const rawLimit = params.get(`${prefix}limit`);
  const rawOffset = params.get(`${prefix}offset`);
  const problems: string[] = [];
  let limit = DEFAULT_LIMIT;
  let offset = 0;
  if (rawLimit !== null) {
    const n = wholeNumber(rawLimit);
    if (n !== null && n >= 1 && n <= MAX_PAGE_SIZE) limit = n;
    else problems.push(t("components.page.limit_invalid", { max: String(MAX_PAGE_SIZE) }));
  }
  if (rawOffset !== null) {
    const n = wholeNumber(rawOffset);
    if (n !== null && n <= MAX_OFFSET) offset = n;
    else problems.push(t("components.page.offset_invalid", { max: String(MAX_OFFSET) }));
  }
  return {
    limit,
    offset,
    invalid: problems.length === 0 ? null : t("components.page.invalid", { problems: problems.join("; ") }),
    set(next) {
      setParams((previous) => {
        previous.set(`${prefix}limit`, String(next.limit));
        previous.set(`${prefix}offset`, String(next.offset));
        return previous;
      });
    },
  };
}

/** One filter of a screen kept in the address next to the page; a value outside `allowed` is ignored. */
export function useFilter<T extends string>(name: string, allowed: readonly T[]): [T | undefined, (v: T | undefined) => void] {
  const [params, setParams] = useSearch();
  const raw = params.get(name);
  const value = allowed.find((a) => a === raw);
  return [
    value,
    (next) => {
      setParams((previous) => {
        if (next === undefined) previous.delete(name);
        else previous.set(name, next);
        for (const key of [...previous.keys()]) if (key.endsWith("offset")) previous.set(key, "0");
        return previous;
      });
    },
  ];
}
