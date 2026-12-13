import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Breadcrumbs } from "../links/Breadcrumbs";
import { ListLink } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { carriedSearch, selectionSearch, withSelection } from "../scope/scope";
import { renderUi } from "../testing";

const SHA = `sha256:${"a".repeat(64)}`;
const IDS = {
  case: "anomaly_demo",
  candidate: SHA,
  release: `rel-${"b".repeat(64)}`,
  permit: `permit-${"c".repeat(16)}`,
  workflow: "pipeline-anomaly_demo-0000000007-0000000007-000000007",
  experiment: "req-y07-forecast",
  job: `job-${"d".repeat(16)}`,
} as const;

const params = (href: string | null) => new URLSearchParams((href ?? "").split("?")[1] ?? "");

describe("the links of the console carry the language", () => {
  it.each(Object.entries(IDS))("a link to a %s keeps lang (and the Project and Model of the address)", (kind, id) => {
    renderUi(<ResourceLink kind={kind as keyof typeof IDS} id={id} />, { path: "/ledger?project=fraud_demo&model=xgboost&lang=ja" });
    const link = document.querySelector("a[href]");
    expect(link, kind).not.toBeNull();
    expect(Object.fromEntries(params(link?.getAttribute("href") ?? null))).toEqual({ project: "fraud_demo", model: "xgboost", lang: "ja" });
  });

  it("a link to a model sets the Project and Model of that model and keeps lang", () => {
    renderUi(<ResourceLink kind="model" id="iforest" owner="anomaly_demo" />, { path: "/ledger?lang=ja" });
    const href = document.querySelector("a[href]")?.getAttribute("href") ?? "";
    expect(href.startsWith("/models?")).toBe(true);
    expect(Object.fromEntries(params(href))).toEqual({ project: "anomaly_demo", model: "iforest", lang: "ja" });
  });

  it("a list link sets the Project and keeps lang; with no language in the address it adds none", () => {
    renderUi(<ListLink path="/models" project="fraud_demo">more</ListLink>, { path: "/cases/anomaly_demo?project=anomaly_demo&lang=ja" });
    expect(Object.fromEntries(params(screen.getByRole("link", { name: "more" }).getAttribute("href")))).toEqual({
      project: "fraud_demo",
      lang: "ja",
    });
  });

  it("a list link with no language in the address has none", () => {
    renderUi(<ListLink path="/models" project="fraud_demo">more</ListLink>, { path: "/cases/anomaly_demo" });
    expect(screen.getByRole("link", { name: "more" }).getAttribute("href")).toBe("/models?project=fraud_demo");
  });

  it("the breadcrumbs keep lang", () => {
    renderUi(<Breadcrumbs trail={[{ label: "Cases", path: "/cases" }, { label: "anomaly_demo" }]} />, { path: "/cases/anomaly_demo?lang=ja&project=anomaly_demo" });
    expect(Object.fromEntries(params(screen.getByRole("link", { name: "Cases" }).getAttribute("href")))).toEqual({
      project: "anomaly_demo",
      lang: "ja",
    });
  });

  it("an unusable lang is not carried (the default is used, the notice is not needed)", () => {
    renderUi(<ResourceLink kind="release" id={IDS.release} />, { path: "/ledger?lang=fr" });
    expect(document.querySelector("a[href]")?.getAttribute("href")).toBe(`/releases/${IDS.release}`);
    renderUi(<ResourceLink kind="permit" id={IDS.permit} />, { path: "/ledger?lang=ja&lang=en" });
    expect(document.querySelectorAll("a[href]")[1]?.getAttribute("href")).toBe(`/permits/${IDS.permit}`);
  });
});

describe("the scope helpers keep lang as one more parameter", () => {
  it("carriedSearch adds it after the selection, and nothing when there is none to carry", () => {
    expect(carriedSearch("?lang=ja&project=fraud_demo&limit=10")).toBe("?project=fraud_demo&lang=ja");
    expect(carriedSearch("?lang=ja")).toBe("?lang=ja");
    expect(carriedSearch("?project=fraud_demo")).toBe("?project=fraud_demo");
    expect(carriedSearch("")).toBe("");
    expect(carriedSearch("?lang=zz")).toBe("");
  });

  it("selectionSearch takes the language as an option and is unchanged without it", () => {
    expect(selectionSearch({ project: "fraud_demo", model: "xgboost" })).toBe("?project=fraud_demo&model=xgboost");
    expect(selectionSearch({ project: "fraud_demo", model: "xgboost" }, "en")).toBe("?project=fraud_demo&model=xgboost&lang=en");
    expect(selectionSearch({}, "ja")).toBe("?lang=ja");
    expect(selectionSearch({})).toBe("");
  });

  it("changing the selection keeps lang", () => {
    expect(new URLSearchParams(withSelection("?lang=ja&project=fraud_demo", { project: "anomaly_demo" })).get("lang")).toBe("ja");
    expect(withSelection("?lang=ja&project=fraud_demo", {})).toBe("?lang=ja");
  });
});
