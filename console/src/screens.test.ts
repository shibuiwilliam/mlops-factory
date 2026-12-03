import { describe, expect, it } from "vitest";
import declaration from "./screens.json";
import { NAV, NAV_KEYS } from "./nav";
import { VIEW_ROUTES } from "./routes";
import { SCREEN_NOTES } from "./gettingStarted/content";
import { DETAIL_PATTERNS } from "./links/resources";
import { en } from "./i18n/messages/en";
import { ja } from "./i18n/messages/ja";

/**
 * The screen declaration (I08, ADR-0078 decision 5): `screens.json` is the one place a screen is declared, and the
 * blocks generated from it (`uv run python -m mlops_factory.console.screens --write`) are what the console runs. These
 * tests compare what the application really imports with the declaration, so an edit of a generated block by hand
 * (or a declaration changed without writing the blocks) fails here, in `console-check`, as well as in pytest.
 */
const SCREENS = declaration.screens;
const routesOf = () => SCREENS.flatMap((s) => [{ path: s.path, view: s.view }, ...s.details]);

describe("the screens of the console are the declaration's", () => {
  it("the navigation is the declared screens, in order, with the English label and the catalog key", () => {
    expect(NAV.map((n) => [n.path, n.label, n.task])).toEqual(SCREENS.map((s) => [s.path, s.label.en, null]));
    expect(Object.entries(NAV_KEYS)).toEqual(SCREENS.map((s) => [s.path, `shell.nav.${s.navKey}`]));
  });

  it("the router serves every declared screen and detail screen with the declared view, and nothing else", () => {
    expect(VIEW_ROUTES.map((r) => [r.path, r.View.name])).toEqual(routesOf().map((r) => [r.path, r.view]));
    expect([...DETAIL_PATTERNS]).toEqual(SCREENS.flatMap((s) => s.details.map((d) => d.path)));
  });

  it("the Getting Started map has the declared group and purpose of every screen", () => {
    expect(Object.entries(SCREEN_NOTES)).toEqual(
      SCREENS.map((s) => [s.path, { group: s.group, purpose: `gettingStarted.screen.${s.purposeKey}` }]),
    );
  });

  it("the catalogs say the declared words in both languages", () => {
    const catalogs = { en: en as Readonly<Record<string, string>>, ja: ja as Readonly<Record<string, string>> };
    for (const lang of ["en", "ja"] as const) {
      for (const s of SCREENS) {
        expect(catalogs[lang][`shell.nav.${s.navKey}`], `${lang} ${s.path}`).toBe(s.label[lang]);
        expect(catalogs[lang][`gettingStarted.screen.${s.purposeKey}`], `${lang} ${s.path}`).toBe(s.purpose[lang]);
      }
    }
  });
});
