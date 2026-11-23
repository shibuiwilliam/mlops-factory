import { useState } from "react";
import { DIGEST } from "../api/client";

const MARKER = /^text-sha256:[0-9a-f]{16}$/;
const SHOWN_HEX = 12;

export function isDigestLike(text: string): boolean {
  return DIGEST.test(text) || MARKER.test(text);
}

/**
 * A digest is shown as a digest: the algorithm and the first hex digits, with the full value in the
 * title and in a copy control (`navigator.clipboard`, a safe API; if it is missing the control says so).
 * A string that is not a digest is shown as plain text, never as a link.
 */
export function DigestText({ digest }: { digest: string }) {
  const [copy, setCopy] = useState<"idle" | "copied" | "unavailable">("idle");
  if (!isDigestLike(digest)) return <span>{digest}</span>;
  const colon = digest.indexOf(":");
  const shown = `${digest.slice(0, colon + 1)}${digest.slice(colon + 1, colon + 1 + SHOWN_HEX)}…`;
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
  return (
    <span className="digest">
      <code title={digest} data-digest={digest}>
        {shown}
      </code>
      <button type="button" className="copy" onClick={onCopy} aria-label="Copy the full digest">
        copy
      </button>
      {copy === "idle" ? null : (
        <span role="status" className="copy-state">
          {copy === "copied" ? "copied" : "copy is not available in this browser"}
        </span>
      )}
    </span>
  );
}
