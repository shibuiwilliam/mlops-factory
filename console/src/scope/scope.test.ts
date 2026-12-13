/// <reference types="node" />
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CASE_NAMES } from "../components/CaseList";
import { translate, type Translate } from "../i18n/translate";
import {
  CASE_MODELS,
  carriedSearch,
  isModelOf,
  isProject,
  parseSelection,
  problemText,
  selectionSearch,
  shown,
  withSelection,
  type ScopeProblem,
} from "./scope";
import { SCOPE_SECTIONS } from "./ScopeNote";

/** The English words: the reasons are checked in the default language (the other language is in `parts.i18n.test.tsx`). */
const t = ((key, params) => translate("en", key, params)) as Translate;
const messageOf = (problem: ScopeProblem | undefined): string => (problem === undefined ? "" : problemText(problem, t));

describe("the Project and Model vocabulary", () => {
  const openapi = JSON.parse(readFileSync("openapi.json", "utf-8")) as {
    components: { schemas: { Scope: { properties: Record<string, { anyOf?: { enum?: string[] }[]; items?: { enum: string[] } }> } } };
  };
  const scope = openapi.components.schemas.Scope.properties;

  it("lists the six cases, in the order of the backend, each with at least one model", () => {
    expect(Object.keys(CASE_MODELS)).toEqual(["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"]);
    expect([...CASE_NAMES]).toEqual(Object.keys(CASE_MODELS));
    for (const models of Object.values(CASE_MODELS)) expect(models.length).toBeGreaterThan(0);
  });

  it("is exactly what the OpenAPI document of the console allows (a model id appears under every case that has it)", () => {
    const allowedModels = scope.model?.anyOf?.[0]?.enum ?? [];
    const allowedProjects = scope.project?.anyOf?.[0]?.enum ?? [];
    expect(allowedProjects).toEqual(Object.keys(CASE_MODELS));
    expect([...new Set(Object.values(CASE_MODELS).flat())]).toEqual(allowedModels);
  });

  it("has a glossary word for every section the backend may leave unfiltered", () => {
    expect([...SCOPE_SECTIONS].sort()).toEqual([...(scope.unfiltered_sections?.items?.enum ?? [])].sort());
  });

  it("knows a project and a model of a project", () => {
    expect(isProject("fraud_demo")).toBe(true);
    expect(isProject("Fraud")).toBe(false);
    expect(isProject(null)).toBe(false);
    expect(isModelOf("fraud_demo", "xgboost")).toBe(true);
    expect(isModelOf("anomaly_demo", "xgboost")).toBe(false);
    expect(isModelOf("forecast_demo", "xgboost")).toBe(true);
  });
});

describe("parseSelection", () => {
  it("reads a project, and a model of that project", () => {
    expect(parseSelection("?project=fraud_demo&model=xgboost")).toEqual({ project: "fraud_demo", model: "xgboost", problems: [] });
    expect(parseSelection("?project=anomaly_demo")).toEqual({ project: "anomaly_demo", model: undefined, problems: [] });
    expect(parseSelection("")).toEqual({ project: undefined, model: undefined, problems: [] });
    expect(parseSelection("?limit=25&offset=50&case=fraud_demo").problems).toEqual([]);
  });

  it.each([
    ["?project=nowhere", "unknown", "project"],
    ["?project=", "unknown", "project"],
    ["?project=Fraud", "unknown", "project"],
    ["?project=fraud_demo&project=anomaly_demo", "repeated", "project"],
    ["?model=iforest", "needs_project", "model"],
    ["?project=nowhere&model=iforest", "needs_project", "model"],
    ["?project=fraud_demo&model=iforest", "not_of_project", "model"],
    ["?project=fraud_demo&model=xgboost&model=lightgbm", "repeated", "model"],
  ])("ignores %s and says why (%s)", (search, code, param) => {
    const parsed = parseSelection(search);
    expect(parsed.problems.map((p) => [p.param, p.code])).toContainEqual([param, code]);
    for (const p of parsed.problems) expect(messageOf(p).length).toBeGreaterThan(20);
    // what is left is valid: a model only with its own project
    if (parsed.model !== undefined) expect(isModelOf(parsed.project ?? "anomaly_demo", parsed.model)).toBe(parsed.project !== undefined);
    if (code === "repeated" && param === "project") expect(parsed.project).toBeUndefined();
    if (code === "repeated" && param === "model") expect(parsed.model).toBeUndefined();
  });

  it("keeps a valid project when only its model is wrong, and names both values in the reason", () => {
    const parsed = parseSelection("?project=fraud_demo&model=iforest");
    expect(parsed.project).toBe("fraud_demo");
    expect(parsed.model).toBeUndefined();
    expect(parsed.problems).toHaveLength(1);
    expect(messageOf(parsed.problems[0])).toContain('"iforest"');
    expect(messageOf(parsed.problems[0])).toContain("fraud_demo");
  });

  it("shows a hostile or long value as bounded text, never as markup that is acted on", () => {
    const hostile = `<img src=x onerror=alert(1)>${"x".repeat(200)}`;
    const parsed = parseSelection(`?project=${encodeURIComponent(hostile)}`);
    const message = messageOf(parsed.problems[0]);
    expect(message.length).toBeLessThan(200);
    expect(message).toContain("…");
  });
});

describe("addresses", () => {
  it("builds the scope part of a link, only from a valid selection", () => {
    expect(selectionSearch({})).toBe("");
    expect(selectionSearch({ project: "fraud_demo" })).toBe("?project=fraud_demo");
    expect(selectionSearch({ project: "fraud_demo", model: "hgb-weighted" })).toBe("?project=fraud_demo&model=hgb-weighted");
    expect(selectionSearch({ model: "hgb-weighted" })).toBe("");
  });

  it("sets and removes the selection, keeps the other parameters and drops a page offset", () => {
    expect(withSelection("?limit=25&offset=50&case=fraud_demo", { project: "fraud_demo" })).toBe("?limit=25&case=fraud_demo&project=fraud_demo");
    expect(withSelection("?limit=25&offset=50&case=fraud_demo", { project: "vision_demo" })).toBe("?limit=25&project=vision_demo");
    expect(withSelection("?project=fraud_demo&model=xgboost&limit=10", {})).toBe("?limit=10");
    expect(withSelection("?project=fraud_demo&model=xgboost", {})).toBe("");
    expect(withSelection("?rel_offset=20&project=fraud_demo", { project: "fraud_demo", model: "xgboost" })).toBe("?project=fraud_demo&model=xgboost");
  });

  it("removes unusable values of the old address when a new selection is made", () => {
    expect(withSelection("?project=nowhere&project=fraud_demo&model=zzz", { project: "nlp_demo" })).toBe("?project=nlp_demo");
  });

  it("never writes a model of another project", () => {
    expect(withSelection("", { project: "anomaly_demo", model: "xgboost" })).toBe("?project=anomaly_demo");
  });
});

describe("what is shown of an unusable value", () => {
  it("clips a long value and quotes it", () => {
    expect(shown("abc")).toBe('"abc"');
    expect(shown("x".repeat(100))).toBe(`"${"x".repeat(40)}…"`);
  });

  it("writes control, bidirectional and invisible characters as escapes, and a quote and a backslash escaped", () => {
    expect(shown("a\u202Eb")).toBe('"a\\u{202E}b"');
    expect(shown("\u0000\u001f\u007f\u0085")).toBe('"\\u{0000}\\u{001F}\\u{007F}\\u{0085}"');
    expect(shown("\u200B\u200F\u2066\u2069\uFEFF\u061C\u2028")).toBe(
      '"\\u{200B}\\u{200F}\\u{2066}\\u{2069}\\u{FEFF}\\u{061C}\\u{2028}"',
    );
    expect(shown('say "hi" \\ there')).toBe('"say \\"hi\\" \\\\ there"');
    expect(shown("プロジェクト")).toBe('"プロジェクト"');
  });

  it("lists five values of a repeated parameter and counts the rest, for project and for model", () => {
    const projects = Array.from({ length: 12 }, (_, i) => `project=p${String(i)}`).join("&");
    const message = messageOf(parseSelection(`?${projects}`).problems[0]);
    expect(message).toContain("project was given 12 times");
    expect(message).toContain("and 7 more");
    expect(message).toContain('"p4"');
    expect(message).not.toContain('"p5"');
    const models = Array.from({ length: 9 }, (_, i) => `model=m${String(i)}`).join("&");
    const modelMessage = messageOf(parseSelection(`?project=fraud_demo&${models}`).problems[0]);
    expect(modelMessage).toContain("and 4 more");
    expect(messageOf(parseSelection(`?project=fraud_demo&project=anomaly_demo`).problems[0])).toContain('("fraud_demo", "anomaly_demo")');
  });
});

describe("a Case filter next to a Project", () => {
  it("is ignored, named, when it names another case; not when it agrees; not when no Project is valid", () => {
    expect(parseSelection("?project=fraud_demo&case=anomaly_demo").problems.map((p) => [p.param, p.code])).toEqual([["case", "case_ignored"]]);
    expect(messageOf(parseSelection("?project=fraud_demo&case=anomaly_demo").problems[0])).toContain('"anomaly_demo"');
    expect(parseSelection("?project=fraud_demo&case=fraud_demo").problems).toEqual([]);
    expect(parseSelection("?case=anomaly_demo").problems).toEqual([]);
    expect(parseSelection("?project=nowhere&case=anomaly_demo").problems.map((p) => p.param)).toEqual(["project"]);
  });

  it("is dropped when a selection is made that overrides it, so All projects cannot bring it back; kept when it was not overridden", () => {
    expect(withSelection("?project=fraud_demo&case=anomaly_demo", {})).toBe("");
    expect(withSelection("?project=fraud_demo&case=anomaly_demo", { project: "vision_demo" })).toBe("?project=vision_demo");
    expect(withSelection("?project=fraud_demo&case=fraud_demo", {})).toBe("?case=fraud_demo");
    expect(withSelection("?case=anomaly_demo", { project: "anomaly_demo" })).toBe("?case=anomaly_demo&project=anomaly_demo");
    expect(withSelection("?case=anomaly_demo", {})).toBe("?case=anomaly_demo");
  });
});

describe("the scope part of a link", () => {
  it("carries the project and model as written (also unusable ones) and an overridden case, nothing else", () => {
    expect(carriedSearch("?project=fraud_demo&model=xgboost&limit=5&offset=10")).toBe("?project=fraud_demo&model=xgboost");
    expect(carriedSearch("?project=nowhere&model=iforest")).toBe("?project=nowhere&model=iforest");
    expect(carriedSearch("?project=fraud_demo&project=anomaly_demo")).toBe("?project=fraud_demo&project=anomaly_demo");
    expect(carriedSearch("?project=fraud_demo&case=anomaly_demo&state=running")).toBe("?project=fraud_demo&case=anomaly_demo");
    expect(carriedSearch("?case=anomaly_demo&limit=5")).toBe("");
    expect(carriedSearch("")).toBe("");
  });
});
