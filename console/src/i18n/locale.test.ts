import { describe, expect, it } from "vitest";
import { defaultLocale, isLocale, LOCALES, parseLang, withLang } from "./locale";

describe("parseLang", () => {
  it.each([
    ["?lang=en", "en"],
    ["?lang=ja", "ja"],
    ["lang=ja", "ja"],
    ["?project=fraud_demo&lang=ja&model=xgboost", "ja"],
  ])("reads %s as %s", (search, expected) => {
    expect(parseLang(search)).toBe(expected);
  });

  it.each([
    "",
    "?",
    "?lang=",
    "?lang=fr",
    "?lang=EN",
    "?lang=JA",
    "?lang=ja%20",
    "?lang=ja,en",
    "?lang=<script>alert(1)</script>",
    "?lang=" + "x".repeat(10_000),
    "?lang",
    "?lang=ja&lang=ja",
    "?lang=ja&lang=en",
    "?lang=ja&lang=",
    "?project=fraud_demo",
  ])("ignores %s (no usable language)", (search) => {
    expect(parseLang(search)).toBeUndefined();
  });

  it("is a property of the parameter: any single value outside the closed list is ignored", () => {
    for (const value of ["en ", " ja", "ja-JP", "english", "日本語", "null", "undefined", "0", "%00"]) {
      expect(parseLang(`?lang=${encodeURIComponent(value)}`), value).toBeUndefined();
    }
  });
});

describe("defaultLocale", () => {
  it.each([
    [["ja"], "ja"],
    [["ja-JP"], "ja"],
    [["JA-jp"], "ja"],
    [["ja_JP"], "ja"],
    [["en-US"], "en"],
    [["en"], "en"],
    [["fr-FR"], "en"],
    [["jv"], "en"], // Javanese starts with the letter j, not with the language ja
    [["jam"], "en"],
    [["zh-CN", "ja"], "en"], // the first (preferred) language decides
    [["ja", "en-US"], "ja"],
    [[], "en"],
    [[""], "en"],
  ])("%j gives %s", (languages, expected) => {
    expect(defaultLocale(languages)).toBe(expected);
  });

  it("reads navigator.language when no list is given (jsdom is en-US)", () => {
    expect(defaultLocale()).toBe("en");
    const original = Object.getOwnPropertyDescriptor(window.navigator, "language");
    Object.defineProperty(window.navigator, "language", { value: "ja-JP", configurable: true });
    try {
      expect(defaultLocale()).toBe("ja");
    } finally {
      if (original === undefined) Reflect.deleteProperty(window.navigator, "language");
      else Object.defineProperty(window.navigator, "language", original);
    }
    expect(defaultLocale()).toBe("en");
  });
});

describe("withLang", () => {
  it("sets the language on an empty query", () => {
    expect(withLang("", "ja")).toBe("?lang=ja");
    expect(withLang("?", "en")).toBe("?lang=en");
  });

  it("keeps project, model and the other parameters", () => {
    const next = new URLSearchParams(withLang("?project=fraud_demo&model=xgboost&limit=25", "ja"));
    expect(Object.fromEntries(next)).toEqual({ project: "fraud_demo", model: "xgboost", limit: "25", lang: "ja" });
  });

  it("replaces an old language, and every repeat of it, by the one new value", () => {
    expect(new URLSearchParams(withLang("?lang=en&project=fraud_demo&lang=ja", "ja")).getAll("lang")).toEqual(["ja"]);
    expect(new URLSearchParams(withLang("?lang=garbage", "en")).getAll("lang")).toEqual(["en"]);
  });

  it("removes the language with undefined and gives an empty query when nothing is left", () => {
    expect(withLang("?lang=ja", undefined)).toBe("");
    expect(withLang("?lang=ja&project=fraud_demo", undefined)).toBe("?project=fraud_demo");
  });

  it("round-trips with parseLang for every language", () => {
    for (const locale of LOCALES) {
      expect(parseLang(withLang("?project=anomaly_demo", locale))).toBe(locale);
      expect(parseLang(withLang(withLang("?x=1", "en"), locale))).toBe(locale);
    }
  });

  it("is idempotent", () => {
    for (const search of ["", "?project=fraud_demo&model=xgboost", "?lang=en&limit=10"]) {
      expect(withLang(withLang(search, "ja"), "ja")).toBe(withLang(search, "ja"));
    }
  });
});

describe("isLocale", () => {
  it("accepts exactly the supported languages", () => {
    expect(LOCALES).toEqual(["en", "ja"]);
    expect(isLocale("ja")).toBe(true);
    expect(isLocale("fr")).toBe(false);
    expect(isLocale(null)).toBe(false);
    expect(isLocale(undefined)).toBe(false);
  });
});
