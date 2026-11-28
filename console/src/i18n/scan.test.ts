import { describe, expect, it } from "vitest";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { allowedBecause, describeFindings, directiveUses, scanFiles, scanSource } from "./scan";

const kinds = (code: string) => scanSource(code, "fixture.tsx").map((f) => [f.kind, f.attribute, f.text] as const);

describe("the scanner finds text written into the source (deliberately broken fixtures)", () => {
  it("finds an English JSX text", () => {
    expect(kinds(`export const A = () => <p>Not found</p>;`)).toEqual([["jsx-text", undefined, "Not found"]]);
  });

  it("finds a Japanese JSX text", () => {
    expect(kinds(`export const A = () => <h2>見つかりません</h2>;`)).toEqual([["jsx-text", undefined, "見つかりません"]]);
  });

  it("finds a single English word (it is text, not an identifier)", () => {
    expect(kinds(`export const A = () => <b>Cases</b>;`)).toEqual([["jsx-text", undefined, "Cases"]]);
  });

  it("finds a label attribute with a plain string", () => {
    expect(kinds(`export const A = () => <Field label="Foo bar" />;`)).toEqual([["jsx-attribute", "label", "Foo bar"]]);
  });

  it("finds an aria-label, a title and a placeholder", () => {
    expect(kinds(`export const A = () => <button aria-label="Close the panel" title="Close" />;`)).toEqual([
      ["jsx-attribute", "aria-label", "Close the panel"],
      ["jsx-attribute", "title", "Close"],
    ]);
    expect(kinds(`export const A = () => <input placeholder="Type here" alt="Chart" />;`).map((k) => k[1])).toEqual([
      "placeholder",
      "alt",
    ]);
  });

  it("finds Japanese in an attribute", () => {
    expect(kinds(`export const A = () => <Row hint="台帳に記録されています" />;`)).toEqual([
      ["jsx-attribute", "hint", "台帳に記録されています"],
    ]);
  });

  it("finds a string in an attribute expression, a template and the branches of a conditional", () => {
    expect(
      kinds("export const A = ({ x }: { x: boolean }) => <Row what={x ? `Counted ${'${1}'} runs` : \"Nothing yet\"} reason={x && \"Because\"} />;"),
    ).toEqual([
      ["jsx-attribute", "what", "Counted runs"],
      ["jsx-attribute", "what", "Nothing yet"],
      ["jsx-attribute", "reason", "Because"],
    ]);
  });

  it("finds a string written as a JSX child, in a template and in a branch", () => {
    expect(
      kinds("export const A = ({ x }: { x: boolean }) => <p>{\"Not found\"}{x ? \"yes\" : \"no\"}{`ran as ${'${x}'}`}</p>;").map((k) => [k[0], k[2]]),
    ).toEqual([
      ["jsx-string", "Not found"],
      ["jsx-string", "yes"],
      ["jsx-string", "no"],
      ["jsx-string", "ran as"],
    ]);
  });

  it("reports where the text is (line and column)", () => {
    const found = scanSource(`const a = 1;\nexport const A = () => (\n  <p>\n    Hello there\n  </p>\n);\n`, "f.tsx");
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({ file: "f.tsx", line: 4, column: 5, text: "Hello there" });
    expect(describeFindings(found)).toContain("f.tsx:4:5");
  });

  it("finds text of an unknown aria attribute but not of one that names a state", () => {
    expect(kinds(`export const A = () => <div aria-roledescription="Slide deck" aria-live="polite" aria-expanded="false" />;`)).toEqual([
      ["jsx-attribute", "aria-roledescription", "Slide deck"],
    ]);
  });
});

describe("the scanner passes translated code and the allowed literals", () => {
  it("passes a component that takes every text from the catalog", () => {
    const code = `
      export function A() {
        const t = useT();
        return (
          <section aria-label={t("shell.nav.aria")}>
            <h2 title={t("shell.title")}>{t("shell.brand")}</h2>
            <Field label={t("shell.nav.cases")} hint={hint} />
            <p className="notice notice-info" data-testid="placeholder" role="note" key="x">
              {count} · {" "}
              {t("shell.who.operating", { actor: who, role: "reviewer" })}
            </p>
            <input type="text" value="" aria-live="polite" />
          </section>
        );
      }`;
    expect(scanSource(code, "ok.tsx")).toEqual([]);
  });

  it("passes text with no letter: numbers, punctuation, a separator, an entity", () => {
    expect(scanSource(`export const A = () => <p>12 · 3.5% — &nbsp; &quot;</p>;`, "n.tsx")).toEqual([]);
    expect(scanSource(`export const A = () => <p title="…">{"/"}{"(0)"}</p>;`, "n.tsx")).toEqual([]);
  });

  it("passes the identifiers, with the reason of each", () => {
    const reasons: Record<string, string> = {
      "sha256:0123456789abcdef": "an identifier-shaped token (id, key, digest, path)",
      "shell.nav.cases": "a message key of the catalog",
      "en-US": "an identifier-shaped token (id, key, digest, path)",
      "/api/models/anomaly": "an identifier-shaped token (id, key, digest, path)",
      "iforest_v2": "an identifier-shaped token (id, key, digest, path)",
      "factory permit issue": "a command, never translated",
      "make verify TASK=Y24": "a command, never translated",
      "MLOps Factory": "the product name",
      "SHA-256": "a hash name, the same in every language",
    };
    for (const [text, reason] of Object.entries(reasons)) {
      expect(allowedBecause(text), text).toBe(reason);
      expect(scanSource(`export const A = () => <Row label="${text}" />;`, "id.tsx"), text).toEqual([]);
    }
  });

  it("does not pass a word or a sentence that only looks technical", () => {
    for (const text of [
      "candidate",
      "read-only",
      "Not found",
      "see factory docs for details",
      "Yes/No",
      "Cancel/Retry",
      "Error.Retry",
      "views.not.a.key",
      "make sure it works",
      "make it so",
      "uv is fast and small",
      "git gud",
      "factory docs for details",
      "factory can be slow",
      "factory stop everything",
      "curl up and read",
      "python is a language",
    ]) {
      expect(allowedBecause(text), text).toBeNull();
    }
  });

  it("passes the commands in a real shape (and the examples the console shows)", () => {
    for (const text of [
      "factory permit issue",
      "factory permit actor-add",
      "factory console serve --as <actor-id>",
      "factory pipeline run anomaly --seed 7",
      "make verify TASK=Y24",
      "make check",
      "uv run --frozen factory task claim Y24",
      "uv run pytest -q tests/unit/test_x.py",
      "git status --short",
      "npm ci --ignore-scripts",
      "curl -s http://127.0.0.1:8100/api/health",
    ]) {
      expect(allowedBecause(text), text).toBe("a command, never translated");
    }
  });

  it("passes a line with an i18n-allow directive that has a reason, on the line or the line above", () => {
    const same = `export const A = () => <Row label="Foo bar" /> // i18n-allow: a fixture name`;
    expect(scanSource(same, "d.tsx")).toEqual([]);
    const above = `export const A = () => (\n  <Row\n    // i18n-allow: the name of a sample\n    label="Foo bar"\n  />\n);`;
    expect(scanSource(above, "d.tsx")).toEqual([]);
    const jsx = `export const A = () => (\n  <p>\n    {/* i18n-allow: a quoted log line */}\n    Not found\n  </p>\n);`;
    expect(scanSource(jsx, "d.tsx")).toEqual([]);
  });

  it("does not pass a directive with no reason, or one that is not on or above the line", () => {
    expect(scanSource(`export const A = () => <Row label="Foo bar" /> // i18n-allow:`, "d.tsx")).toHaveLength(1);
    expect(scanSource(`// i18n-allow: a sample\nconst a = 1;\nexport const A = () => <Row label="Foo bar" />;`, "d.tsx")).toHaveLength(1);
  });

  it("does not read a call argument, a comparison or a class name as text", () => {
    const code = `export const A = () => <p className={cx("a b")} onClick={() => go("Some words")}>{state === "not found" ? null : x}</p>;`;
    expect(scanSource(code, "c.tsx")).toEqual([]);
  });
});

describe("scanFiles", () => {
  it("reads files from disk and reports each finding with its file", () => {
    const findings = scanFiles(["src/i18n/scan.fixture.tsx"]);
    expect(findings.map((f) => [f.file, f.line, f.text])).toEqual([["src/i18n/scan.fixture.tsx", 4, "Broken on purpose"]]);
  });

  it("finds nothing in the files of the shell (this task's area)", () => {
    const findings = scanFiles([
      "src/App.tsx",
      "src/Root.tsx",
      "src/main.tsx",
      "src/i18n/I18nProvider.tsx",
      "src/i18n/LanguageSelect.tsx",
      "src/components/ViewBoundary.tsx",
    ]);
    expect(describeFindings(findings)).toBe("");
  });
});

describe("the scanner reads every text prop, not a list of names (the reviewer's inputs)", () => {
  it.each([
    ["emptyText", `<A emptyText="Nothing yet" />`, "Nothing yet"],
    ["axisName", `<A axisName="Latency (ms)" />`, "Latency (ms)"],
    ["intro", `<A intro="Clears the kill switch. Work is not restarted." />`, "Clears the kill switch. Work is not restarted."],
    ["actionLabel", `<A actionLabel="Stop it" />`, "Stop it"],
    ["of", `<A of="page" />`, "page"],
    ["unit", `<A unit="rows" />`, "rows"],
    ["question", `<A question="Why is it slow?" />`, "Why is it slow?"],
    ["noun", `<A noun="candidates" />`, "candidates"],
    ["children", `<A children="Stop it" />`, "Stop it"],
    ["aria-label", `<A aria-label="Close the panel" />`, "Close the panel"],
  ])("finds a plain string in the prop %s", (name, jsx, text) => {
    expect(kinds(`export const X = () => ${jsx};`)).toEqual([["jsx-attribute", name, text]]);
  });

  it("finds a text prop whose value is a branch, an array or a template", () => {
    expect(kinds(`export const X = ({ a }: { a: boolean }) => <A summary={a ? "Few" : "Many"} headers={["Case", "Model"]} />;`).map((k) => k[2])).toEqual([
      "Few",
      "Many",
      "Case",
      "Model",
    ]);
  });

  it("does not read the props that never hold words", () => {
    const code = `export const X = () => (
      <svg viewBox="0 0 10 10" textAnchor="middle" fill="none">
        <A className="notice notice-info" id="jobs-title" role="status" kind="bar-compare" type="button" term="concept.case"
           data-testid="who" data-scope="filtered" field="trials" direction="lower_is_better" part="case" where="overview"
           which="low" cellKey="job:used" xKind="trial" titleId="case-title" htmlFor="x" aria-live="polite" aria-labelledby="t"
           onClick={() => go("Some words")} onChange={() => say("More words")} path="/models" to="/cases" value="x y" />
      </svg>
    );`;
    expect(scanSource(code, "n.tsx")).toEqual([]);
  });
});

describe("the scanner reaches the strings that become text (the reviewer's false negatives)", () => {
  it.each([
    ["a concatenation", `export const X = () => <p>{"Not " + "found"}</p>;`, ["Not", "found"]],
    ["Yes/No", `export const X = () => <A label="Yes/No" />;`, ["Yes/No"]],
    ["Cancel/Retry", `export const X = () => <p>{"Cancel/Retry"}</p>;`, ["Cancel/Retry"]],
    ["Error.Retry", `export const X = () => <A hint="Error.Retry" />;`, ["Error.Retry"]],
    ["a call argument", `export const X = () => <p>{fmt("Not found today")}</p>;`, ["Not found today"]],
    ["a call argument in a text prop", `export const X = () => <A label={fmt("Not found today", 3)} />;`, ["Not found today"]],
    [
      "an arrow function that returns text",
      `export const X = ({ r }: { r: { ok: boolean }[] }) => <ul>{r.map((x) => (x.ok ? "Yes" : "No"))}</ul>;`,
      ["Yes", "No"],
    ],
    [
      "an arrow function with a block that returns text",
      `export const X = ({ r }: { r: string[] }) => <ul>{r.map((x) => { if (x === "a") return "First one"; return "Other one"; })}</ul>;`,
      ["First one", "Other one"],
    ],
    ["an object field passed as a prop", `export const X = () => <Chart series={[{ label: "Throughput", id: "a" }]} />;`, ["Throughput"]],
    ["a field named like a label", `export const X = () => <Chart axis={{ xLabel: "Latency", key: "latency" }} />;`, ["Latency"]],
  ])("finds %s", (_name, code, texts) => {
    expect(kinds(code).map((k) => k[2])).toEqual(texts);
  });

  it("reports the field of an object as part of the prop name", () => {
    expect(kinds(`export const X = () => <Chart series={[{ label: "Throughput" }]} />;`)).toEqual([["jsx-attribute", "series.label", "Throughput"]]);
  });

  it("does not read a call to t, a key, a class name or a comparison", () => {
    const code = `export const X = ({ s, t }: { s: string; t: (k: string) => string }) => (
      <p title={t("shell.title")} className={cx("a b")}>{t("shell.nav.cases")}{String("x y")}{s === "not found" ? null : s}{params.get("lang")}</p>
    );`;
    expect(scanSource(code, "k.tsx")).toEqual([]);
  });

  it("does not pass a sentence that starts like a command", () => {
    expect(kinds(`export const X = () => <A hint="make sure it works" /><B title="factory docs for details" /><C label="git gud" />`)).toHaveLength(3);
  });
});

describe("the i18n-allow directive is a comment, on its line or the next line of code", () => {
  const line = (n: number, text: string) => scanSource(text, "d.tsx").map((f) => f.line).filter((l) => l === n);

  it("a standalone comment allows the next line of code only", () => {
    const code = `export const X = () => (\n  <p>\n    {/* i18n-allow: a quoted log line */}\n    Not found\n    <b>More text</b>\n  </p>\n);`;
    expect(scanSource(code, "d.tsx").map((f) => [f.line, f.text])).toEqual([[5, "More text"]]);
  });

  it("a line comment above an attribute allows that line only", () => {
    const code = `export const X = () => (\n  <A\n    // i18n-allow: the name of a sample\n    label="Foo bar"\n    hint="Other words"\n  />\n);`;
    expect(scanSource(code, "d.tsx").map((f) => f.text)).toEqual(["Other words"]);
  });

  it("blank lines and comment lines between the directive and the code are skipped", () => {
    const code = `export const X = () => (\n  <A\n    // i18n-allow: the name of a sample\n\n    // another note\n    label="Foo bar"\n  />\n);`;
    expect(scanSource(code, "d.tsx")).toEqual([]);
  });

  it("a trailing comment allows its own line and does not reach the next one", () => {
    const code = `export const X = () => (\n  <A\n    id="a" // i18n-allow: a fixture name\n    label="Foo bar"\n  />\n);`;
    expect(scanSource(code, "d.tsx").map((f) => [f.line, f.text])).toEqual([[4, "Foo bar"]]);
    const same = `export const X = () => <A label="Foo bar" /> // i18n-allow: a fixture name`;
    expect(scanSource(same, "d.tsx")).toEqual([]);
    expect(line(1, same)).toEqual([]);
  });

  it("a trailing comment on unrelated code does not silence the next line", () => {
    const code = `const a = 1; // i18n-allow: nothing to do with the text below\nexport const X = () => <p>Not found</p>;`;
    expect(scanSource(code, "d.tsx").map((f) => f.text)).toEqual(["Not found"]);
  });

  it("a directive with no reason allows nothing", () => {
    expect(scanSource(`export const A = () => <Row label="Foo bar" /> // i18n-allow:`, "d.tsx")).toHaveLength(1);
    expect(scanSource(`// i18n-allow:   \nexport const A = () => <Row label="Foo bar" />;`, "d.tsx")).toHaveLength(1);
  });

  it("the words inside a text or a string are not a directive, so a text cannot silence itself", () => {
    expect(scanSource(`export const A = () => <p>// i18n-allow: because Not found</p>;`, "d.tsx")).toHaveLength(1);
    expect(scanSource(`export const A = () => <p>{"/* i18n-allow: x */ Not found"}</p>;`, "d.tsx")).toHaveLength(1);
    expect(scanSource(`export const A = () => <Row label="// i18n-allow: reason Foo bar" />;`, "d.tsx")).toHaveLength(1);
    expect(scanSource(`export const A = () => <p>\n  Not found // i18n-allow: reason\n</p>;`, "d.tsx")).toHaveLength(1);
  });

  it("a comment that merely mentions the directive later in its text is not one", () => {
    expect(scanSource(`// see the rule i18n-allow: reason\nexport const A = () => <Row label="Foo bar" />;`, "d.tsx")).toHaveLength(1);
  });

  it("counts the uses", () => {
    const code = `// i18n-allow: one\nconst a = <p>x</p>;\n/* i18n-allow: two */\nconst b = <p>y</p>;\nconst c = "// i18n-allow: not a comment";`;
    expect(directiveUses(code, "d.tsx").map((d) => [d.line, d.reason])).toEqual([[1, "one"], [3, "two"]]);
  });
});

describe("the directives of the application are few, and each says why", () => {
  const CAP = 25;
  function files(dir: string): string[] {
    return readdirSync(dir).flatMap((name) => {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) return name === "generated" ? [] : files(path);
      return /\.tsx?$/.test(name) && !name.includes(".test.") && !name.endsWith(".fixture.tsx") ? [path] : [];
    });
  }

  it("the application uses at most the capped number of i18n-allow directives, each with a reason of several words", () => {
    const uses = files("src").flatMap((file) => directiveUses(readFileSync(file, "utf8"), file));
    expect(uses.length, `the directives: ${JSON.stringify(uses)}`).toBeLessThanOrEqual(CAP);
    for (const use of uses) expect(use.reason.split(/\s+/).length, `${use.file}:${String(use.line)}`).toBeGreaterThanOrEqual(3);
  });
});
