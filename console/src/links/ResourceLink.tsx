import type { ReactNode } from "react";
import { Link, useLocation } from "react-router";
import { DigestText, isDigestLike } from "../components/DigestText";
import { useT } from "../i18n/I18nProvider";
import { kindOfId, kindWord, resourceTarget, type ResourceKind } from "./resources";

/**
 * An id, digest, case, model, request, workflow, permit or job as a typed link to its detail screen (Y18, ADR-0073
 * decision 7). It is a link only when the value is shaped like an id of its kind (`resourceTarget`); otherwise it is
 * plain text WITH the reason in words, never a link to an address that names nothing. `unreadable` is a reason the
 * caller knows (the target was read and could not be): it makes a well-shaped id plain text too.
 *
 * A link is one tab stop and holds no chip and no control (a digest's copy button sits beside the link). The
 * address is built by the router (`Link`), never by assigning a location, and only from the checked id.
 */
export function ResourceLink({
  kind,
  id,
  owner,
  unreadable,
  children,
}: {
  kind: ResourceKind;
  id: string;
  /** The case a model belongs to (a model id alone does not say which case's it is). */
  owner?: string | null | undefined;
  /** The reason the target cannot be opened, when the caller knows it: the id is then shown as text with the reason. */
  unreadable?: string | undefined;
  /** What the link shows instead of the id (for example a heading's words). */
  children?: ReactNode;
}) {
  const t = useT();
  const { search } = useLocation();
  const target = unreadable === undefined ? resourceTarget({ kind, id, case: owner }, search, t) : { ok: false as const, reason: unreadable };
  if (!target.ok) {
    return (
      <span className="resource-plain" data-resource-kind={kind} data-resource-link="no">
        {children ?? (isDigestLike(id) ? <DigestText digest={id} /> : id)}
        <span className="hint resource-reason" data-resource-reason="true">
          {" "}
          {t("links.resource.plain", { reason: target.reason })}
        </span>
      </span>
    );
  }
  const to = { pathname: target.pathname, search: target.search };
  if (children === undefined && (kind === "candidate" || kind === "evaluation") && isDigestLike(id)) return <DigestText digest={id} to={to} kind={kind} />;
  return (
    <Link
      to={to}
      className="resource-link"
      title={t("links.resource.open", { kind: kindWord(kind, t), id })}
      data-resource-kind={kind}
      data-resource-id={id}
    >
      {children ?? id}
    </Link>
  );
}

/** A value whose own shape says what it is (a permit id, a release id, a job id): a link, or the plain value when no kind fits. */
export function AutoResourceLink({ id }: { id: string }) {
  const kind = kindOfId(id);
  return kind === null ? <>{id}</> : <ResourceLink kind={kind} id={id} />;
}
