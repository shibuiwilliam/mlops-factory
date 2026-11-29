import type { UseQueryResult } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { isApiError } from "../api/errors";
import type { SourceItem } from "../api/client";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar, type Stamped } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { SourcesPanel } from "../components/SourcesPanel";
import type { TermId } from "../glossary";
import { useT } from "../i18n/I18nProvider";
import { Breadcrumbs, type Crumb } from "./Breadcrumbs";
import { isResourceId, kindWord, type ResourceKind } from "./resources";

const SHOWN_ID = 24;

/** An id for a breadcrumb: the long ones (a digest, a release id) are cut, the whole id is in the title and on the page. */
export function shortId(id: string): string {
  return id.length > SHOWN_ID ? `${id.slice(0, SHOWN_ID - 4)}…` : id;
}

/** A resource the console has no record of: said in words, with the way back (the breadcrumb above) and nothing guessed. */
export function NotFoundPanel({ kind, reasons = [] }: { kind: ResourceKind; reasons?: readonly string[] }) {
  const t = useT();
  return (
    <div className="notice not-found" role="alert" data-kind="not_found">
      <strong>{t("links.detail.not_found_title")}</strong>
      <p>{t("links.detail.not_found_body", { kind: kindWord(kind, t) })}</p>
      {reasons.length === 0 ? null : (
        <ul>
          {reasons.map((reason, index) => (
            <li key={index} data-i18n-skip="true">
              {reason}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

interface Answer extends Stamped {
  readonly sources: readonly SourceItem[];
}

interface Props<T extends Answer> {
  readonly kind: ResourceKind;
  /** The id in the address (`undefined` when the route has none). It is checked for its shape before anything is requested. */
  readonly id: string | undefined;
  readonly titleId: string;
  readonly title: string;
  readonly term: TermId;
  /** The path of the screen: the lists above the resource (`Cases`), then the resource itself. */
  readonly trail: (id: string) => readonly Crumb[];
  readonly useRead: (id: string) => UseQueryResult<T>;
  readonly children: (data: T) => ReactNode;
  /** What is said for an id of the wrong shape (the default names the kind). */
  readonly invalid?: string;
  /** A statement about everything the screen shows: it is there in every state of the read (loading, failed, loaded). */
  readonly notice?: ReactNode;
}

function Loaded<T extends Answer>({ id, kind, useRead, children }: Pick<Props<T>, "kind" | "useRead" | "children"> & { id: string }) {
  const t = useT();
  const query = useRead(id);
  const data = query.data;
  if (query.isPending) return <p role="status">{t("links.detail.loading", { kind: kindWord(kind, t) })}</p>;
  if (data === undefined) {
    return isApiError(query.error) && query.error.kind === "not_found" ? (
      <NotFoundPanel kind={kind} reasons={query.error.reasons} />
    ) : (
      <ErrorPanel
        error={query.error}
        onRetry={() => {
          void query.refetch();
        }}
      />
    );
  }
  return (
    <>
      <FreshnessBar query={query} data={data} />
      {children(data)}
      <SourcesPanel sources={data.sources} />
    </>
  );
}

/**
 * The frame of a detail screen (Y18): the path back (breadcrumbs), the heading with its chip, and the states of one
 * read by id: an id of the wrong shape is refused before any request (and is not echoed: it could be anything),
 * loading, a failure (named, with retry), a resource that does not exist (a clear panel, never a blank page), and the
 * answer with when it is from and where it comes from.
 */
export function DetailScreen<T extends Answer>({ kind, id, titleId, title, term, trail, useRead, children, invalid, notice }: Props<T>) {
  const t = useT();
  const valid = id !== undefined && isResourceId(kind, id);
  return (
    <section aria-labelledby={titleId}>
      <Breadcrumbs trail={trail(valid ? id : "")} />
      <Heading level={2} id={titleId} term={term}>
        {title}
      </Heading>
      {notice}
      {valid ? (
        <Loaded id={id} kind={kind} useRead={useRead}>
          {children}
        </Loaded>
      ) : (
        <p className="notice notice-error" role="alert" data-kind="invalid">
          {invalid ?? t("links.detail.invalid_id", { kind: kindWord(kind, t) })}
        </p>
      )}
    </section>
  );
}
