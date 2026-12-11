import { useEffect, useRef } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";
import { useMe } from "./api/me";
import { ActivityPane } from "./components/ActivityPane";
import { ChipAnnouncer, InfoChip } from "./components/InfoChip";
import { KillSwitchBanner } from "./components/KillSwitchBanner";
import { OperationsBar } from "./components/OperationsBar";
import { ViewBoundary } from "./components/ViewBoundary";
import { FirstVisitBanner } from "./gettingStarted/FirstVisitBanner";
import { ScopeBar } from "./scope/ScopeBar";
import { useScoped } from "./scope/useScope";
import { LanguageSelect } from "./i18n/LanguageSelect";
import { useT } from "./i18n/I18nProvider";
import { NAV, navKey } from "./nav";
import { VIEW_ROUTES } from "./routes";
import { Placeholder } from "./views/Placeholder";

/**
 * The console has no login and no session (ADR-0073 decision 9): it shows every screen at once, and the bar under
 * the header says, on every page and without a way to close it, whether the operations are open and who they run as.
 * A failure to read who that is never hides a screen: the reads do not depend on it, only the controls do.
 */
export function App() {
  const me = useMe();
  const t = useT();
  const location = useLocation();
  const main = useRef<HTMLElement>(null);
  // after a navigation the keyboard focus moves to the new view (a hash route does not reload the page)
  useEffect(() => {
    main.current?.focus();
  }, [location.pathname]);
  const scoped = useScoped();
  const who = me.data;
  return (
    <div className="shell">
      <ChipAnnouncer />
      <header className="topbar">
        <span className="brand">{t("shell.brand")}</span>
        <span className="who">
          <span data-testid="who">
            {who === undefined
              ? t("shell.who.unknown")
              : who.can_operate
                ? t("shell.who.operating", { actor: who.actor_id ?? "", role: who.role ?? "" })
                : t("shell.who.read_only")}
          </span>
          <InfoChip term="concept.operating_actor" />
        </span>
        <LanguageSelect />
      </header>
      <ScopeBar />
      <div className="sticky-status">
        <OperationsBar me={me} />
        <KillSwitchBanner />
      </div>
      <ActivityPane />
      <FirstVisitBanner
        onClosed={() => {
          main.current?.focus();
        }}
      />
      <div className="body">
        <nav aria-label={t("shell.nav.aria")}>
          <ul>
            {NAV.map((item) => (
              <li key={item.path}>
                <NavLink to={scoped(item.path)} end={item.path === "/"}>
                  {t(navKey(item))}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <main ref={main} tabIndex={-1} aria-label={t("shell.main.aria")}>
          <ViewBoundary key={location.pathname}>
            <Routes>
              {VIEW_ROUTES.map(({ path, View }) => (
                <Route key={path} path={path} element={<View />} />
              ))}
              {NAV.filter((item) => item.task !== null).map((item) => (
                <Route
                  key={item.path}
                  path={item.path}
                  element={<Placeholder title={t(navKey(item))} task={item.task ?? ""} />}
                />
              ))}
              <Route path="*" element={<Placeholder title={t("shell.not_found")} task="(none)" />} />
            </Routes>
          </ViewBoundary>
        </main>
      </div>
    </div>
  );
}
