import { Link } from "react-router";
import { useT } from "../i18n/I18nProvider";
import { useScoped } from "../scope/useScope";

/** One step of the way to a detail screen: the list screens above it are links, the resource itself is the current page. */
export interface Crumb {
  readonly label: string;
  /** The list screen's path (`/cases`); absent for the current page. */
  readonly path?: string;
}

/**
 * Where a detail screen is: `Cases > anomaly`. Each list above it is a link back (keeping the Project and Model of the
 * address); the last step is the resource, named in words, and is not a link (it is the page you are on).
 */
export function Breadcrumbs({ trail }: { trail: readonly Crumb[] }) {
  const t = useT();
  const scoped = useScoped();
  return (
    <nav className="breadcrumbs" aria-label={t("links.breadcrumb.aria")}>
      <ol>
        {trail.map((crumb, index) => {
          const last = index === trail.length - 1;
          return (
            <li key={`${crumb.label}-${String(index)}`} {...(last ? { "aria-current": "page" as const } : {})}>
              {crumb.path === undefined || last ? crumb.label : <Link to={scoped(crumb.path)}>{crumb.label}</Link>}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
