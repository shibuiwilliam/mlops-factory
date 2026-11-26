import type { ReactNode } from "react";
import { MaybeLink } from "../charts/ui";
import { useScoped } from "../scope/useScope";

/**
 * A link to a screen of the console from the Getting Started page or its banner. It is made by the one link maker
 * the charts already use (`MaybeLink`: an internal path only, never an address with a scheme or a host), and it keeps
 * the Project and Model of the address. This file does not import the router's `Link`: the files that do are a closed
 * list (tests/unit/test_y15_project_selector.py), and a link of this page needs nothing a chart's node link lacks.
 */
export function ScreenLink({ path, label, children }: { path: string; label: string; children: ReactNode }) {
  const scoped = useScoped();
  const target = scoped(path);
  // the path comes from the navigation table and the search is the Project and Model of the address (`MaybeLink` refuses anything else)
  const to = target.pathname + target.search;
  return (
    <MaybeLink to={to} label={label}>
      {children}
    </MaybeLink>
  );
}
