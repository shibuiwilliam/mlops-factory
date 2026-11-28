import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { en, type MessageKey } from "./messages/en";
import { ja } from "./messages/ja";
import { placeholdersOf, translate, type ParamsFor, type Translate } from "./translate";

const AREAS = ["shell", "components", "charts", "links", "scope", "format", "chip", "gettingStarted", "views"] as const;

/** Messages that are a deliberate blank or a bare separator (no word to translate): the join between two parts of a line. */
/**
 * Messages that are the same in both languages ON PURPOSE (docs/dev/plan/m10.md terminology): a ledger state name
 * the screens never translate (`succeeded`), a loanword the glossary keeps in English (permit, release, stage,
 * workflow, Digest, Model Card, kill switch), a protocol name or an id pattern. Adding a key here needs one of these reasons.
 */
const KEPT_IN_ENGLISH = new Set<string>([
  "charts.stage.word.succeeded", "charts.stage.word.failed", "charts.stage.word.running", "charts.stage.word.pending",
  "charts.stage.word.cancelled", "charts.stage.col.stage", "charts.lineage.kind.permit", "charts.lineage.kind.release",
  "charts.lineage.node.permit", "charts.lineage.node.release", "charts.bg.col.digest", "views.candidates.col_model_card",
  "views.asyncJobs.table.http", "views.asyncJobs.table.release", "views.operations.kill.heading",
  "views.operations.cancel_workflow.id_hint", "views.pipelines.stages.col_stage", "views.pipelines.card.temporal_ui",
  "views.pipelines.last.col_workflow", "links.kind.permit",
]);

const SEPARATORS = new Set<string>(["gettingStarted.glossary.gap"]);

describe("the catalogs", () => {
  it("English and Japanese have exactly the same keys (the types enforce it; this is the runtime check)", () => {
    expect(Object.keys(ja).sort()).toEqual(Object.keys(en).sort());
  });

  it("every message is a non-empty string in both languages", () => {
    for (const key of Object.keys(en) as MessageKey[]) {
      if (SEPARATORS.has(key)) continue;
      expect(en[key].trim(), `en ${key}`).not.toBe("");
      expect(ja[key].trim(), `ja ${key}`).not.toBe("");
    }
  });

  it("the placeholders of a key are the same in both languages", () => {
    for (const key of Object.keys(en) as MessageKey[]) {
      expect(placeholdersOf(ja[key]).sort(), key).toEqual(placeholdersOf(en[key]).sort());
    }
  });

  it("Japanese is not English left as it is: a message with words differs between the languages", () => {
    for (const key of Object.keys(en) as MessageKey[]) {
      // placeholders are not words: `{label}: {problem}` is the same in every language
      if (!KEPT_IN_ENGLISH.has(key) && /[A-Za-z]{4,}/.test(en[key].replace(/\{[^}]*\}/g, ""))) {
        expect(ja[key], `${key} is English in the Japanese catalog`).not.toBe(en[key]);
      }
    }
  });

  it("each key is `<area>.<name>` and lives in the file of its area, with no key defined twice", () => {
    let total = 0;
    for (const area of AREAS) {
      const dir = `src/i18n/messages/en`;
      const files = area === "views" ? readdirSync(`${dir}/views`).filter((f) => f.endsWith(".ts") && f !== "index.ts") : [`${area}.ts`];
      const keys = files.flatMap((file) => {
        const text = readFileSync(area === "views" ? `${dir}/views/${file}` : `${dir}/${file}`, "utf8");
        return [...text.matchAll(/^\s*"([a-zA-Z][\w.]*)":/gm)].map((m) => m[1] ?? "");
      });
      for (const key of keys) expect(key.startsWith(`${area}.`), `${key} is not under ${area}.`).toBe(true);
      total += keys.length;
    }
    expect(total).toBe(Object.keys(en).length);
  });

  it("the shell area is filled and has the navigation, in Japanese as asked", () => {
    expect(ja["shell.nav.overview"]).toBe("概要");
    expect(ja["shell.nav.cases"]).toBe("ケース");
    expect(ja["shell.nav.models"]).toBe("モデル");
    expect(ja["shell.nav.release"]).toBe("リリース");
    expect(ja["shell.nav.inference"]).toBe("推論");
    expect(ja["shell.nav.monitoring"]).toBe("監視とレビュー");
    expect(ja["shell.nav.ledger"]).toBe("台帳");
    expect(ja["shell.nav.operations"]).toBe("操作");
    expect(ja["shell.nav.pipelines"]).toBe("パイプライン");
    expect(ja["shell.nav.search"]).toBe("検索");
    expect(ja["shell.nav.development"]).toBe("開発");
    expect(ja["shell.nav.async_jobs"]).toBe("推論ジョブ");
    expect(ja["shell.nav.getting_started"]).toBe("はじめに");
  });
});

describe("translate", () => {
  it("returns the text of the language", () => {
    expect(translate("en", "shell.nav.cases")).toBe("Cases");
    expect(translate("ja", "shell.nav.cases")).toBe("ケース");
  });

  it("fills {name} from the parameters, numbers too, in any language", () => {
    expect(translate("en", "shell.who.operating", { actor: "alice", role: "reviewer" })).toBe("operations run as alice · reviewer");
    expect(translate("ja", "shell.who.operating", { actor: "alice", role: "reviewer" })).toBe("操作は alice · reviewer として実行されます");
    expect(translate("en", "shell.who.operating", { actor: 7, role: "r" })).toContain("as 7 ·");
  });

  it("fills in one pass: a value that looks like a placeholder is text", () => {
    expect(translate("en", "shell.who.operating", { actor: "{role}", role: "x" })).toBe("operations run as {role} · x");
  });

  it("throws for a parameter the message does not use, also for a key only known as a union", () => {
    expect(() => translate("en", "shell.title", { extra: 1 })).toThrow(/no parameter \{extra\}/);
    expect(() => translate("ja", "shell.who.operating", { actor: "a", role: "b", extra: 1 })).toThrow(/\{extra\}/);
    const keys: MessageKey[] = ["shell.title", "shell.who.operating"];
    const t = ((key: MessageKey, params?: Record<string, string | number>) => translate("en", key, params)) as Translate;
    for (const key of keys) expect(() => t(key, { actor: "a", role: "b", extra: 1 } as never), key).toThrow(/\{extra\}|no parameter/);
  });

  it("throws for an unknown key: it never falls back to English or to the key", () => {
    expect(() => translate("en", "shell.nope" as MessageKey)).toThrow(/unknown message key: shell\.nope/);
    expect(() => translate("ja", "shell.nope" as MessageKey)).toThrow(/unknown message key/);
    expect(() => translate("ja", "constructor" as MessageKey)).toThrow(/unknown message key/);
    expect(() => translate("ja", "toString" as MessageKey)).toThrow(/unknown message key/);
    expect(() => translate("en", "" as MessageKey)).toThrow(/unknown message key/);
  });

  it("throws when a {param} has no value", () => {
    expect(() => translate("en", "shell.who.operating")).toThrow(/needs the parameter \{actor\}/);
    expect(() => translate("ja", "shell.who.operating", { actor: "a" })).toThrow(/needs the parameter \{role\}/);
    expect(() => translate("en", "shell.who.operating", { actor: "a", role: undefined as unknown as string })).toThrow(/\{role\}/);
  });
});

describe("the types of t (checked by `tsc`, which runs on this file)", () => {
  it("a message with placeholders needs them; one without takes none", () => {
    const t = ((key: MessageKey, params?: Record<string, string | number>) => translate("en", key, params)) as Translate;
    expect(t("shell.who.operating", { actor: "a", role: "b" })).toContain("a");
    expect(t("shell.title")).toBe("MLOps Factory console");
    // @ts-expect-error the parameters of the message are missing
    expect(() => t("shell.who.operating")).toThrow();
    // @ts-expect-error a parameter is missing
    expect(() => t("shell.who.operating", { actor: "a" })).toThrow();
    // @ts-expect-error a message without placeholders takes no parameters
    expect(() => t("shell.title", { actor: "a" })).toThrow();
    // @ts-expect-error a key that is not in the catalog does not compile
    expect(() => t("shell.nope")).toThrow();
    const arguments_: ParamsFor<"shell.who.operating"> = [{ actor: "a", role: "b" }];
    expect(arguments_).toHaveLength(1);
  });
});
