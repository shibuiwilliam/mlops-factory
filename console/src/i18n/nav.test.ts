import { describe, expect, it } from "vitest";
import { en } from "./messages/en";
import { ja } from "./messages/ja";
import { NAV, NAV_KEYS, navKey } from "../nav";

describe("the navigation labels come from the catalog", () => {
  it("every view has a key, and the English text is the English name the tests and documents use", () => {
    expect(Object.keys(NAV_KEYS).sort()).toEqual(NAV.map((n) => n.path).sort());
    for (const item of NAV) expect(en[navKey(item)], item.path).toBe(item.label);
  });

  it("every view has its own Japanese name, and no two views share one", () => {
    const names = NAV.map((n) => ja[navKey(n)]);
    expect(new Set(names).size).toBe(NAV.length);
    for (const item of NAV) expect(ja[navKey(item)], item.path).not.toBe(item.label);
  });

  it("a view with no key is an error, not a blank link", () => {
    expect(() => navKey({ path: "/nowhere", label: "Nowhere", task: null })).toThrow(/no label key/);
  });
});
