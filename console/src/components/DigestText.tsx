import { useState } from "react";
import { Link, type To } from "react-router";
import { DIGEST } from "../api/client";
import { useT } from "../i18n/I18nProvider";

const MARKER = /^text-sha256:[0-9a-f]{16}$/;
const SHOWN_HEX = 12;

export function isDigestLike(text: string): boolean {
  return DIGEST.test(text) || MARKER.test(text);
}

/** The short form of a digest (the algorithm and the first hex digits, then an ellipsis), or null when the text is not a digest. */
export function shortDigest(digest: string): string | null {
  if (!isDigestLike(digest)) return null;
  const colon = digest.indexOf(":");
  return `${digest.slice(0, colon + 1)}${digest.slice(colon + 1, colon + 1 + SHOWN_HEX)}…`;
}

/**
 * A digest is shown as a digest: the algorithm and the first hex digits, with the full value in the
 * title and in a copy control (`navigator.clipboard`, a safe API; if it is missing the control says so).
 * A string that is not a digest is shown as plain text, never as a link.
 *
 * `to` makes the digest a link to the detail screen of what it names (a candidate: `ResourceLink` decides when it
 * is one). The link wraps the digest only: the copy control stays a button of its own, outside the link, so a
 * control is never inside a link and the link is one tab stop.
 */
export function DigestText({ digest, to, kind }: { digest: string; to?: To | undefined; kind?: string | undefined }) {
  const t = useT();
  const [copy, setCopy] = useState<"idle" | "copied" | "unavailable">("idle");
  if (!isDigestLike(digest)) return <span>{digest}</span>;
  const shown = shortDigest(digest) ?? digest;
  const onCopy = () => {
    const clipboard = typeof navigator === "undefined" ? undefined : navigator.clipboard;
    if (typeof clipboard?.writeText !== "function") {
      setCopy("unavailable");
      return;
    }
    clipboard.writeText(digest).then(
      () => {
        setCopy("copied");
      },
      () => {
        setCopy("unavailable");
      },
    );
  };
  const code = (
    <code title={digest} data-digest={digest}>
      {shown}
    </code>
  );
  return (
    <span className="digest">
      {to === undefined ? (
        code
      ) : (
        <Link to={to} className="resource-link" data-resource-kind={kind ?? "candidate"} data-resource-id={digest}>
          {code}
        </Link>
      )}
      <button type="button" className="copy" onClick={onCopy} aria-label={t("components.digest.copy_aria")}>
        {t("components.digest.copy")}
      </button>
      {copy === "idle" ? null : (
        <span role="status" className="copy-state">
          {copy === "copied" ? t("components.digest.copied") : t("components.digest.copy_unavailable")}
        </span>
      )}
    </span>
  );
}
