import { useState } from "react";
import { useLocation } from "react-router";
import { InfoChip } from "../components/InfoChip";
import { useT } from "../i18n";
import { readDismissed, rememberDismissed } from "./firstVisit";
import { useRich } from "./rich";
import { ScreenLink } from "./ScreenLink";

/** The address of the Getting Started screen (a test checks that `routes.tsx` serves it). */
export const GETTING_STARTED_PATH = "/getting-started";

/**
 * The banner of the first visit: one line that points at the Getting Started screen, with a button that closes it.
 * It is shown until it is closed; the closing is remembered in the browser when the browser lets it (`firstVisit.ts`)
 * and, when it does not, for as long as the page stays open (the banner then shows again after a reload). It is not
 * shown on the Getting Started screen itself, and it is NOT the bar of the operations, which cannot be closed.
 */
export function FirstVisitBanner({ onClosed }: { onClosed: () => void }) {
  const [closed, setClosed] = useState(() => readDismissed());
  const location = useLocation();
  const t = useT();
  const rich = useRich();
  if (closed || location.pathname === GETTING_STARTED_PATH) return null;
  return (
    <section className="notice notice-info first-visit" aria-label={t("gettingStarted.banner.aria")} data-testid="first-visit">
      <span>
        {rich("gettingStarted.banner.text", {
          link: (
            <ScreenLink path={GETTING_STARTED_PATH} label={t("shell.nav.getting_started")}>
              {t("shell.nav.getting_started")}
            </ScreenLink>
          ),
        })}
      </span>
      <InfoChip term="concept.start_banner" />{" "}
      <button
        type="button"
        onClick={() => {
          setClosed(true);
          rememberDismissed();
          // the button that had the focus is gone: the focus goes to the view, as after a navigation
          onClosed();
        }}
      >
        {t("gettingStarted.banner.close")}
      </button>
    </section>
  );
}
