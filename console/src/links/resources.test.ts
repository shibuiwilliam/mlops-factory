import { describe, expect, it } from "vitest";
import { translate, type Translate } from "../i18n/translate";
import { VIEW_ROUTES } from "../routes";
import {
  DETAIL_PATTERNS,
  KIND_KEYS,
  kindWord,
  RESOURCE_KINDS,
  detailApiPath,
  detailPath,
  isResourceId,
  kindOfId,
  requestOfLoop,
  resourceTarget,
  whyNotALink,
  type ResourceKind,
} from "./resources";

/** The English words: these tests are about the shape of ids and the reasons, in the default language. */
const t = ((key, params) => translate("en", key, params)) as Translate;

const DIGEST = `sha256:${"a1".repeat(32)}`;
const REL = `rel-${"b".repeat(64)}`;
const PERMIT = "permit-0123456789abcdef";
const WORKFLOW = "pipeline-fraud_demo-0000000007-0000000007-000000007";
const JOB = "job-0123456789abcdef";
const ASYNC = "ij-0000000001-0000000001-000000001";
const BATCH = `bj-${"c".repeat(16)}`;
const QUICK = "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10";
const MLFLOW_RUN = "3f2b1c0d9e8a47b6a5c4d3e2f1a0b9c8";
const LOOP = "exploop-req-forecast-1";

/** One real id of each kind (a model is a model of a case). */
const GOOD: readonly (readonly [ResourceKind, string])[] = [
  ["case", "anomaly_demo"],
  ["candidate", DIGEST],
  ["release", REL],
  ["permit", PERMIT],
  ["workflow", WORKFLOW],
  ["experiment", "req-forecast"],
  ["job", JOB],
  ["job", ASYNC],
  ["job", BATCH],
  ["quick", QUICK],
  ["tracking_experiment", "7"],
  ["tracking_run", MLFLOW_RUN],
  ["evaluation", DIGEST],
  ["loop", LOOP],
];

describe("the route of each kind of resource", () => {
  it.each([
    ["case", "anomaly_demo", "/cases/anomaly_demo"],
    ["candidate", DIGEST, `/models/${DIGEST}`],
    ["release", REL, `/releases/${REL}`],
    ["permit", PERMIT, `/permits/${PERMIT}`],
    ["workflow", WORKFLOW, `/pipelines/${WORKFLOW}`],
    ["experiment", "req-forecast", "/experiments/req-forecast"],
    ["job", JOB, `/jobs/${JOB}`],
    ["job", ASYNC, `/jobs/${ASYNC}`],
    ["job", BATCH, `/jobs/${BATCH}`],
    ["quick", QUICK, `/quick/${QUICK}`],
    ["tracking_experiment", "7", "/tracking/7"],
    ["tracking_run", MLFLOW_RUN, `/tracking/runs/${MLFLOW_RUN}`],
    ["evaluation", DIGEST, `/evaluations/${DIGEST}`],
    ["loop", LOOP, `/development/${LOOP}`],
  ] as const)("%s %s opens %s", (kind, id, path) => {
    const target = resourceTarget({ kind, id }, "", t);
    expect(target).toEqual({ ok: true, pathname: path, search: "" });
    expect(detailPath(kind, id)).toBe(path);
  });

  it("a model opens the candidate list filtered to it (it is a part of a case)", () => {
    expect(resourceTarget({ kind: "model", id: "iforest", case: "anomaly_demo" }, "", t)).toEqual({
      ok: true,
      pathname: "/models",
      search: "?project=anomaly_demo&model=iforest",
    });
  });

  it("every path a link can open is a route of the router, and the router has no detail route the list lacks", () => {
    const routed = new Set(VIEW_ROUTES.map((r) => r.path));
    for (const [kind, id] of GOOD) {
      const pattern = DETAIL_PATTERNS.find((p) => p.split("/")[1] === detailPath(kind as Exclude<ResourceKind, "model">, id).split("/")[1]);
      expect(pattern, kind).toBeDefined();
      expect(routed.has(pattern ?? ""), `${kind}: ${pattern ?? ""}`).toBe(true);
    }
    expect([...DETAIL_PATTERNS].sort()).toEqual(VIEW_ROUTES.map((r) => r.path).filter((p) => p.includes(":")).sort());
    expect(RESOURCE_KINDS.length).toBe(13);
    expect(Object.keys(KIND_KEYS).sort()).toEqual([...RESOURCE_KINDS].sort());
  });

  it("the read behind each detail screen is the backend's route", () => {
    expect(detailApiPath("case", "anomaly_demo")).toBe("/api/cases/anomaly_demo");
    expect(detailApiPath("candidate", DIGEST)).toBe(`/api/candidates/${DIGEST}`);
    expect(detailApiPath("release", REL)).toBe(`/api/releases/${REL}`);
    expect(detailApiPath("permit", PERMIT)).toBe(`/api/permits/${PERMIT}`);
    expect(detailApiPath("workflow", WORKFLOW)).toBe(`/api/pipelines/${WORKFLOW}`);
    expect(detailApiPath("experiment", "req-forecast")).toBe("/api/experiments/req-forecast");
    expect(detailApiPath("job", JOB)).toBe(`/api/jobs/${JOB}`);
    expect(detailApiPath("quick", QUICK)).toBe(`/api/quick/${QUICK}`);
    expect(detailApiPath("tracking_experiment", "7")).toBe("/api/tracking/experiments/7");
    expect(detailApiPath("tracking_run", MLFLOW_RUN)).toBe(`/api/tracking/runs/${MLFLOW_RUN}`);
    expect(detailApiPath("evaluation", DIGEST)).toBe(`/api/evaluations/${DIGEST}`);
    expect(detailApiPath("loop", LOOP)).toBe(`/api/development/${LOOP}`);
  });
});

describe("the selection of the address", () => {
  it("a link to a detail keeps the Project and the Model (the detail itself is not filtered by them)", () => {
    for (const [kind, id] of GOOD) {
      const target = resourceTarget({ kind, id }, "?project=fraud_demo&model=xgboost&limit=10&offset=20", t);
      expect(target.ok).toBe(true);
      if (target.ok) expect(target.search, `${kind} ${id}`).toBe("?project=fraud_demo&model=xgboost");
    }
  });

  it("keeps nothing when nothing is selected, and does not carry a page offset or another screen's filter", () => {
    const target = resourceTarget({ kind: "release", id: REL }, "?offset=50&state=failed", t);
    expect(target).toEqual({ ok: true, pathname: `/releases/${REL}`, search: "" });
  });

  it("a link to a model SETS the selection to that model's case and itself", () => {
    const target = resourceTarget({ kind: "model", id: "xgboost", case: "fraud_demo" }, "?project=anomaly_demo", t);
    expect(target).toEqual({ ok: true, pathname: "/models", search: "?project=fraud_demo&model=xgboost" });
  });
});

describe("what is not a link, and why", () => {
  it.each([
    ["case", "nowhere"],
    ["case", "ANOMALY"],
    ["candidate", "sha256:abc"],
    ["candidate", DIGEST.toUpperCase()],
    ["release", "rel-1"],
    ["permit", "permit-xyz"],
    ["workflow", "pipeline-nowhere-0000000007-0000000007-000000007"],
    ["workflow", "pipeline-fraud_demo-7"],
    ["experiment", "Has Spaces"],
    ["experiment", "a".repeat(70)],
    ["job", "job-xyz"],
    ["job", "javascript:alert(1)"],
    ["job", "<img src=x onerror=alert(1)>"],
    ["job", "../../etc/passwd"],
    ["quick", "20261120-xyz"],
    ["quick", "20261120-3B9F0E2A-6C1D-4F4E-9A57-0D8C2B1E7A10"],
    ["quick", `${QUICK}/../x`],
    ["tracking_experiment", "anomaly_demo"],
    ["tracking_experiment", "1".repeat(20)],
    ["tracking_experiment", "-1"],
    ["tracking_run", MLFLOW_RUN.toUpperCase()],
    ["tracking_run", MLFLOW_RUN.slice(1)],
    ["evaluation", DIGEST.slice(0, -1)],
    ["evaluation", DIGEST.replace("sha256:", "text-sha256:")],
    ["evaluation", "intakes"],
    ["loop", "devloop-Y05-1"],
    ["loop", "exploop-req-forecast"],
    ["loop", `exploop-${"a".repeat(90)}-1`],
    ["loop", `${LOOP}/../x`],
    ["tracking_run", `${MLFLOW_RUN}/../x`],
  ] as const)("%s %j has no shape: text with a reason", (kind, id) => {
    const target = resourceTarget({ kind, id }, "", t);
    expect(target.ok).toBe(false);
    if (!target.ok) expect(target.reason).toContain(kindWord(kind, t));
    expect(isResourceId(kind, id)).toBe(false);
  });

  it("a marker (what the console shows for a value it could not show) is text, and the reason says so", () => {
    for (const kind of RESOURCE_KINDS.filter((k) => k !== "model")) {
      const target = resourceTarget({ kind, id: "text-sha256:0123456789abcdef" }, "", t);
      expect(target.ok).toBe(false);
      if (!target.ok) expect(target.reason).toContain("marker");
    }
  });

  it("a blank is text, and the reason says no id was recorded", () => {
    for (const id of ["", "   "]) {
      const target = resourceTarget({ kind: "release", id }, "", t);
      expect(target).toEqual({ ok: false, reason: "no release id was recorded" });
    }
  });

  it("a model needs the case it belongs to, and must be a model of it", () => {
    expect(resourceTarget({ kind: "model", id: "iforest" }, "", t)).toEqual({
      ok: false,
      reason: "no case names this model, so there is nothing to open",
    });
    expect(resourceTarget({ kind: "model", id: "iforest", case: "fraud_demo" }, "", t)).toEqual({
      ok: false,
      reason: "iforest is not a model of fraud_demo",
    });
    expect(resourceTarget({ kind: "model", id: "iforest", case: "nowhere" }, "", t).ok).toBe(false);
    expect(whyNotALink(t, "model", "iforest", "fraud_demo")).toBe("iforest is not a model of fraud_demo");
  });

  it("an id with a path or a scheme in it never reaches an address", () => {
    for (const id of ["a/../b", "x?y=1", "x#y", "x y", "/etc", "//evil.example", "http://evil.example"]) {
      for (const kind of RESOURCE_KINDS.filter((k) => k !== "model")) expect(resourceTarget({ kind, id }, "", t).ok, `${kind} ${id}`).toBe(false);
    }
  });
});

describe("what an id's own shape says", () => {
  it("names the kind of an id that has one, and nothing for the rest", () => {
    expect(kindOfId(DIGEST)).toBe("candidate");
    expect(kindOfId(REL)).toBe("release");
    expect(kindOfId(PERMIT)).toBe("permit");
    expect(kindOfId(WORKFLOW)).toBe("workflow");
    expect(kindOfId(JOB)).toBe("job");
    expect(kindOfId(QUICK)).toBe("quick");
    expect(kindOfId(ASYNC)).toBe("job");
    expect(kindOfId(BATCH)).toBe("job");
    // a bare number or 32 hex digits could be anything: an MLflow experiment or run is never guessed from its shape
    for (const text of ["stop", "kill-switch", "text-sha256:0123456789abcdef", "", "anomaly_demo", "7", MLFLOW_RUN]) expect(kindOfId(text), text).toBeNull();
  });

  it("the request of an experiment loop is the name inside its id; a development loop has none", () => {
    expect(requestOfLoop("exploop-req-forecast-1")).toBe("req-forecast");
    expect(requestOfLoop("exploop-a-1-2")).toBe("a-1");
    expect(requestOfLoop("devloop-K01-1")).toBeNull();
    expect(requestOfLoop("exploop--1")).toBeNull();
    expect(requestOfLoop("text-sha256:0123456789abcdef")).toBeNull();
  });
});
