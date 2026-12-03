/**
 * The scanner for text written into the source (ADR-0074 decision 2, Y24): it reports the human text that should be a
 * message of the catalog, in English or in Japanese. It reads the TypeScript syntax tree (the compiler API), not text.
 *
 * WHAT IT READS
 *  - a JSX text node that contains a letter (`<p>Not found</p>`, or the same in Japanese);
 *  - what a JSX child expression BECOMES (`{"Not found"}`, `{ok ? "yes" : "no"}`, `{"Not " + "found"}`, a template,
 *    `{fmt("Not found today")}`, `{rows.map((r) => (r.ok ? "Yes" : "No"))}`: literals in the result position, the
 *    arguments of a call, the value an arrow function returns);
 *  - EVERY string-valued JSX prop except an explicit list of props that never hold words (`NON_TEXT_PROPS`: class names,
 *    ids, keys, roles, enumerations, routes ... each one found in this repository's own code), the `data-*` attributes,
 *    the `on*` handlers and the `aria-*` attributes that name a state (`NON_TEXT_ARIA`). The same positions are read in
 *    the prop's value as in a child: `title="..."`, `children="..."`, `emptyText={x ? "..." : "..."}`, an array of
 *    strings, and the text-named fields of an object literal passed as a prop (`series={[{ label: "Throughput" }]}`).
 * A call to `t(...)`, `translate(...)`, `cx(...)`, `String(...)` and the like is not text (`NON_TEXT_CALLS`).
 *
 * WHAT PASSES
 *  - text with no letter (numbers, punctuation, a separator);
 *  - an entry of `ALLOWLIST` (a product or format name; a reason each);
 *  - a message key that exists in the English catalog;
 *  - ONE token (no space) that is shaped like an identifier: it has a digit or one of `_ : # @`, or is camelCase, or is a
 *    path (`/models/x`), a language tag (`en-US`). Letters joined by `/`, `.` or `-` alone are NOT an identifier
 *    (`Yes/No`, `Cancel/Retry`, `Error.Retry` are text);
 *  - a command, only in a real shape: `make <target> [VAR=value]`, `uv run ...`, `factory <known verb> ...`, `git`,
 *    `npm`, `npx`, `python`, `pytest`, `ruff`, `curl` followed by flags, placeholders, `KEY=value` or identifier-shaped
 *    tokens (a sentence that starts with one of these words does not pass);
 *  - a line allowed by `i18n-allow: <reason>` (below).
 *
 * THE ESCAPE: a COMMENT whose text starts with `i18n-allow: <reason>` (a line comment or a block comment, also a block
 * comment inside braces in JSX; the reason must not be empty). On a line of its own it allows the next line of code; after code on the same line
 * it allows that line only. Text that merely contains the words (a string, a JSX text) is not a directive. The number of
 * uses is capped by a test (`scan.test.ts`): a directive is for an exception, not for a way around the scan.
 *
 * LIMITS (the scan is static; the rendered-text sweep of Y28, which looks at every screen in both languages, is the
 * backstop): a string reached through a variable (`const text = "..."` then `{text}`), a string in a helper that is
 * called from the JSX but defined elsewhere, a string built by `join` or `replace`, a text-named field of an object
 * that is not written in the JSX (a table of columns in another module), and a text prop that is itself named like a
 * non-text one are not seen. An object field is read by its NAME (`label`, `title`, `caption`, ... or ending in
 * `Label`, `Text`, `Title`, `Caption`, `Hint`, `Note`, `Message`, `Description`), not by what the component does with it.
 */
import { readFileSync } from "node:fs";
import ts from "typescript";
import { en } from "./messages/en";

export interface Finding {
  readonly file: string;
  /** 1-based. */
  readonly line: number;
  readonly column: number;
  readonly kind: "jsx-text" | "jsx-string" | "jsx-attribute";
  /** The prop name for `jsx-attribute` (`label`, or `series.label` for a field of an object), else undefined. */
  readonly attribute: string | undefined;
  readonly text: string;
}

/** A directive found in the source: where, and the reason it gives. */
export interface Directive {
  readonly file: string;
  readonly line: number;
  readonly reason: string;
}

/**
 * Props that never hold words for a reader. Each is used in this repository (the list was made from a scan of every
 * string-valued prop of `console/src`): class names, ids and keys, roles, enumerations and kinds, routes and links, the
 * names of fields and of lookups (`field`, `direction`, `part`, `tag`, `where`, `which`, `cellKey`, `term`), form and
 * SVG attributes whose value is a token or a number. A prop that is not in this list is read.
 */
export const NON_TEXT_PROPS: readonly string[] = [
  "className",
  "id",
  "key",
  "ref",
  "role",
  "type",
  "kind",
  "term",
  "scope",
  "path",
  "to",
  "href",
  "src",
  "srcSet",
  "htmlFor",
  "value",
  "defaultValue",
  "field",
  "direction",
  "part",
  "tag",
  "task",
  "where",
  "which",
  "missing",
  "focusable",
  "textAnchor",
  "autoComplete",
  "inputMode",
  "tabIndex",
  "target",
  "rel",
  "method",
  "action",
  "form",
  "pattern",
  "variant",
  "size",
  "tone",
  "align",
  "orientation",
  "placement",
  "lang",
  "dir",
  "locale",
  "viewBox",
  "xmlns",
  "preserveAspectRatio",
  "fill",
  "stroke",
  "strokeWidth",
  "strokeDasharray",
  "strokeLinecap",
  "strokeLinejoin",
  "transform",
  "dominantBaseline",
  "markerEnd",
  "markerStart",
  "points",
  "d",
  "x",
  "y",
  "x1",
  "x2",
  "y1",
  "y2",
  "cx",
  "cy",
  "r",
  "rx",
  "ry",
  "width",
  "height",
  "opacity",
  "min",
  "max",
  "step",
  "maxLength",
  "colSpan",
  "rowSpan",
  "open",
];
/** A prop whose name ends so is an identifier or a lookup (`titleId`, `cellKey`, `xKind`, `dataId`). */
const NON_TEXT_SUFFIX = /(?:Id|Key|Kind)$/;

/**
 * `aria-*` attributes that name a state, an enumeration or an element id, never words for a reader: not read.
 * (Listed without the `aria-` prefix and joined here: a check elsewhere looks for the live-region attribute as a
 * word in the sources, and this list is not a live region.)
 */
const NON_TEXT_ARIA_NAMES: readonly string[] = [
  "hidden",
  "live",
  "atomic",
  "busy",
  "current",
  "expanded",
  "haspopup",
  "pressed",
  "selected",
  "checked",
  "disabled",
  "invalid",
  "required",
  "modal",
  "orientation",
  "sort",
  "relevant",
  "controls",
  "labelledby",
  "describedby",
  "owns",
  "activedescendant",
  "details",
  "errormessage",
  "flowto",
  "level",
  "posinset",
  "setsize",
  "colcount",
  "rowcount",
  "colindex",
  "rowindex",
  "colspan",
  "rowspan",
  "valuemax",
  "valuemin",
  "valuenow",
  "autocomplete",
  "multiline",
  "multiselectable",
  "readonly",
];
export const NON_TEXT_ARIA: readonly string[] = NON_TEXT_ARIA_NAMES.map((name) => `aria-${name}`);

/** Calls whose arguments are keys, class names or plain conversions, never words for a reader. */
const NON_TEXT_CALLS = /^(?:t|translate|cx|String|Number|Boolean|encodeURIComponent|decodeURIComponent|JSON\.stringify|Object\.\w+|Array\.\w+|Math\.\w+|(?:\S*\.)?(?:get|getAll|has|set|includes|startsWith|endsWith|indexOf|test|match|getAttribute|querySelector|querySelectorAll|hasOwn))$/;

/** The names of the fields of an object literal that hold words (by name; see LIMITS). */
const TEXT_FIELDS = new Set([
  "label",
  "title",
  "caption",
  "text",
  "description",
  "hint",
  "summary",
  "heading",
  "message",
  "legend",
  "tooltip",
  "help",
  "note",
  "subtitle",
  "body",
  "lead",
  "empty",
  "emptyText",
  "what",
  "reason",
  "unit",
  "intro",
  "question",
  "noun",
]);
const TEXT_FIELD_SUFFIX = /(?:Label|Text|Title|Caption|Hint|Note|Message|Description)$/;

/** Literals that are words but not text of the console: each has a reason. */
export const ALLOWLIST: Readonly<Record<string, string>> = {
  "MLOps Factory": "the product name",
  Temporal: "a product name (the orchestrator)",
  MLflow: "a product name (the experiment tracker)",
  Optuna: "a product name (the tuner)",
  FastAPI: "a product name (the backend)",
  SQLite: "a product name (the ledger store)",
  JSON: "a format name, the same in every language",
  CSV: "a format name, the same in every language",
  URL: "a protocol term, the same in every language",
  SHA: "a hash name, the same in every language",
  "SHA-256": "a hash name, the same in every language",
  ID: "an abbreviation used as an identifier label",
  "A/B": "the name of the A/B test mode, an identifier",
};

const MAKE_TARGETS = "setup|doctor|check|fetch|smoke|demo|verify|loop|stop|acceptance|test|console-setup|console-check";
const MAKE = new RegExp(`^make (?:${MAKE_TARGETS})(?: [A-Z][A-Z_]*=\\S+)*$`);
const FACTORY_VERBS =
  "reconcile|serve|doctor|setup|fetch|smoke|demo|stop|resume|acceptance|bench|report|data|pipeline|candidate|lineage|permit|batch|release|drift|eval|mlflow|db|events|abtest|experiment|tune|feedback|review|ops|dashboard|temporal|console|explain|trace|check|task|verify|loop|console-check|console-e2e";
const SUB_VERBS = new Set(["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp", "serve", "issue", "revoke", "actor-add", "run", "status", "done", "claim", "plan", "list", "show", "write", "ci", "install", "build", "add", "commit", "diff", "log", "test"]);
/** After the program (and the verb): a flag, a placeholder, `KEY=value`, a token with a digit or one of `_ = : / . < >`, or a sub-command. */
function commandTail(tokens: readonly string[]): boolean {
  return tokens.every(
    (token) =>
      /^--?[\w-]+(?:=\S*)?$/.test(token) || /^<[^>\s]+>$/.test(token) || /^[A-Z][A-Z_]*=\S+$/.test(token) || /[\d_=:/.<>]/.test(token) || SUB_VERBS.has(token),
  );
}
function isCommand(text: string): boolean {
  if (MAKE.test(text)) return true;
  const tokens = text.split(/\s+/);
  const [program = "", second = "", ...rest] = tokens;
  if (program === "factory") return new RegExp(`^(?:${FACTORY_VERBS})$`).test(second) && commandTail(rest);
  if (program === "uv") {
    // `uv run [--flag ...] <command>`: what follows the flags is a command of its own shape
    if (!/^(?:run|sync|lock)$/.test(second)) return false;
    if (second !== "run") return commandTail(rest);
    let i = 0;
    while (i < rest.length && /^--?[\w-]+(?:=\S*)?$/.test(rest[i] ?? "")) i++;
    return i < rest.length && isCommand(rest.slice(i).join(" "));
  }
  if (/^(?:git|npm|npx|python3?|pytest|ruff|curl)$/.test(program)) return second !== "" && commandTail(tokens.slice(1));
  return false;
}

const LETTER = /\p{L}/u;
const ENTITY = /&(?:#\d+|#x[0-9a-fA-F]+|\w+);/g;
/** One token whose spelling is an identifier's: a digit or `_ : # @`, or camelCase; or a path; or a language tag. */
function isIdentifierShaped(text: string): boolean {
  if (/\s/.test(text)) return false;
  if (/^[a-z]{2,3}-[A-Z]{2}$/.test(text)) return true; // a language tag: en-US
  if (/^(?:\.{0,2}\/)[\w./:@#~-]*$/.test(text) && text.length > 1) return true; // a path
  if (!/^[\w.:/#@-]+$/.test(text)) return false;
  return /[0-9_:#@]/.test(text) || /[a-z][A-Z]/.test(text);
}

/** Why this text may stay in the source (a reason), or null when it is human text for the catalog. */
export function allowedBecause(text: string): string | null {
  const own = Object.hasOwn(ALLOWLIST, text) ? ALLOWLIST[text] : undefined;
  if (own !== undefined) return own;
  if (Object.hasOwn(en, text)) return "a message key of the catalog";
  if (isCommand(text)) return "a command, never translated";
  if (isIdentifierShaped(text)) return "an identifier-shaped token (id, key, digest, path)";
  return null;
}

function hasLetter(text: string): boolean {
  return LETTER.test(text.replace(ENTITY, ""));
}

function textOfTemplate(node: ts.TemplateExpression | ts.NoSubstitutionTemplateLiteral): string {
  if (ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  return [node.head.text, ...node.templateSpans.map((span) => span.literal.text)].join(" ");
}

function stringValue(node: ts.Node): string {
  if (ts.isStringLiteral(node)) return node.text;
  if (ts.isNoSubstitutionTemplateLiteral(node) || ts.isTemplateExpression(node)) return textOfTemplate(node);
  return "";
}

/** What a function returns: its expression body, or the expressions of its own `return` statements. */
function returnsOf(fn: ts.ArrowFunction | ts.FunctionExpression, out: { node: ts.Node; field: string | undefined }[]): void {
  if (!ts.isBlock(fn.body)) {
    resultStrings(fn.body, out);
    return;
  }
  const visit = (node: ts.Node): void => {
    if (ts.isReturnStatement(node)) {
      if (node.expression !== undefined) resultStrings(node.expression, out);
      return;
    }
    if (ts.isFunctionLike(node)) return;
    ts.forEachChild(node, visit);
  };
  ts.forEachChild(fn.body, visit);
}

function isTextField(name: string): boolean {
  return TEXT_FIELDS.has(name) || TEXT_FIELD_SUFFIX.test(name);
}

/**
 * The strings that BECOME the value of an expression: a literal, a branch of `?:`, an operand of `||` `??` `&&` `+`,
 * an argument of a call, a returned value of an arrow function, an element of an array, a text-named field of an
 * object literal. `field` is the name of the object field it came from.
 */
function resultStrings(node: ts.Expression, out: { node: ts.Node; field: string | undefined }[], field?: string): void {
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node) || ts.isTemplateExpression(node)) {
    out.push({ node, field });
  } else if (ts.isParenthesizedExpression(node) || ts.isAsExpression(node) || ts.isNonNullExpression(node) || ts.isSatisfiesExpression(node)) {
    resultStrings(node.expression, out, field);
  } else if (ts.isConditionalExpression(node)) {
    resultStrings(node.whenTrue, out, field);
    resultStrings(node.whenFalse, out, field);
  } else if (ts.isBinaryExpression(node)) {
    const op = node.operatorToken.kind;
    if (op === ts.SyntaxKind.AmpersandAmpersandToken) resultStrings(node.right, out, field);
    else if (op === ts.SyntaxKind.BarBarToken || op === ts.SyntaxKind.QuestionQuestionToken || op === ts.SyntaxKind.PlusToken) {
      resultStrings(node.left, out, field);
      resultStrings(node.right, out, field);
    }
  } else if (ts.isCallExpression(node)) {
    if (NON_TEXT_CALLS.test(node.expression.getText())) return;
    for (const arg of node.arguments) resultStrings(arg, out, field);
  } else if (ts.isArrowFunction(node) || ts.isFunctionExpression(node)) {
    returnsOf(node, out);
  } else if (ts.isArrayLiteralExpression(node)) {
    for (const element of node.elements) resultStrings(element, out, field);
  } else if (ts.isObjectLiteralExpression(node)) {
    for (const property of node.properties) {
      if (!ts.isPropertyAssignment(property)) continue;
      const name = ts.isIdentifier(property.name) || ts.isStringLiteral(property.name) ? property.name.text : "";
      if (isTextField(name)) resultStrings(property.initializer, out, name);
    }
  }
}

function isTextAttribute(name: string): boolean {
  if (name.startsWith("aria-")) return !NON_TEXT_ARIA.includes(name);
  if (name.startsWith("data-")) return false;
  if (/^on[A-Z]/.test(name)) return false;
  return !NON_TEXT_PROPS.includes(name) && !NON_TEXT_SUFFIX.test(name);
}

interface Comment {
  readonly line: number;
  readonly endLine: number;
  readonly standalone: boolean;
  readonly reason: string;
}

/**
 * The directives of a file: the comments (TypeScript trivia, found through the syntax tree: the words inside a string
 * or a JSX text are not comments) whose text starts with `i18n-allow:` and a reason.
 */
function directivesOf(source: ts.SourceFile, text: string): Comment[] {
  // the text of a JSX element is not code: a comment-looking run inside it is words, never a comment
  const jsxText: (readonly [number, number])[] = [];
  const collect = (node: ts.Node): void => {
    if (ts.isJsxText(node)) jsxText.push([node.pos, node.end]);
    ts.forEachChild(node, collect);
  };
  collect(source);
  const inJsxText = (pos: number) => jsxText.some(([from, to]) => pos >= from && pos < to);

  const seen = new Set<number>();
  const found: Comment[] = [];
  const take = (range: ts.CommentRange): void => {
    if (seen.has(range.pos) || inJsxText(range.pos)) return;
    seen.add(range.pos);
    const inner = range.kind === ts.SyntaxKind.SingleLineCommentTrivia ? text.slice(range.pos + 2, range.end) : text.slice(range.pos + 2, range.end - 2);
    const match = /^\s*i18n-allow:[ \t]*(\S[^\n]*)?/.exec(inner);
    const reason = (match?.[1] ?? "").trim();
    if (match === null || reason === "") return;
    const start = source.getLineAndCharacterOfPosition(range.pos);
    const end = source.getLineAndCharacterOfPosition(range.end);
    const before = text.slice(text.lastIndexOf("\n", range.pos - 1) + 1, range.pos).trim();
    found.push({ line: start.line + 1, endLine: end.line + 1, standalone: before === "" || before === "{", reason });
  };
  const visit = (node: ts.Node): void => {
    for (const child of node.getChildren(source)) {
      if (ts.isJsxText(child)) continue;
      for (const range of ts.getLeadingCommentRanges(text, child.pos) ?? []) take(range);
      for (const range of ts.getTrailingCommentRanges(text, child.end) ?? []) take(range);
      visit(child);
    }
  };
  visit(source);
  return found;
}

/** The first line after `after` (1-based) that holds code: not blank and not only a comment. */
function nextCodeLine(lines: readonly string[], after: number): number {
  for (let i = after; i < lines.length; i++) {
    const trimmed = (lines[i] ?? "").trim();
    if (trimmed === "" || /^(?:\/\/|\/\*|\*|\{\s*\/\*)/.test(trimmed)) continue;
    return i + 1;
  }
  return -1;
}

/** Every `i18n-allow` directive of a source text (the test of the cap counts them across the application). */
export function directiveUses(text: string, file = "source.tsx"): Directive[] {
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.ES2022, true, file.endsWith(".ts") ? ts.ScriptKind.TS : ts.ScriptKind.TSX);
  return directivesOf(source, text).map((d) => ({ file, line: d.line, reason: d.reason }));
}

/** Scan the text of one `.tsx` (or `.ts`) file; `file` is only its name for the report. */
export function scanSource(text: string, file = "source.tsx"): Finding[] {
  const kind = file.endsWith(".ts") ? ts.ScriptKind.TS : ts.ScriptKind.TSX;
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.ES2022, true, kind);
  const lines = text.split("\n");
  const allowedLines = new Set<number>();
  for (const d of directivesOf(source, text)) {
    if (d.standalone) allowedLines.add(nextCodeLine(lines, d.endLine));
    else allowedLines.add(d.line);
  }
  const found: Finding[] = [];

  function report(node: ts.Node, what: Finding["kind"], attribute: string | undefined, value: string): void {
    const trimmed = value.replace(/\s+/g, " ").trim();
    if (!hasLetter(trimmed) || allowedBecause(trimmed) !== null) return;
    const { line, character } = source.getLineAndCharacterOfPosition(node.getStart(source));
    if (allowedLines.has(line + 1)) return;
    found.push({ file, line: line + 1, column: character + 1, kind: what, attribute, text: trimmed });
  }

  function visit(node: ts.Node): void {
    if (ts.isJsxText(node)) {
      report(node, "jsx-text", undefined, node.text);
    } else if (ts.isJsxExpression(node) && !ts.isJsxAttribute(node.parent) && node.expression !== undefined) {
      const strings: { node: ts.Node; field: string | undefined }[] = [];
      resultStrings(node.expression, strings);
      for (const s of strings) report(s.node, "jsx-string", undefined, stringValue(s.node));
    } else if (ts.isJsxAttribute(node) && node.initializer !== undefined) {
      const name = ts.isIdentifier(node.name) ? node.name.text : node.name.getText(source);
      if (isTextAttribute(name)) {
        const init = node.initializer;
        if (ts.isStringLiteral(init)) report(init, "jsx-attribute", name, init.text);
        else if (ts.isJsxExpression(init) && init.expression !== undefined) {
          const strings: { node: ts.Node; field: string | undefined }[] = [];
          resultStrings(init.expression, strings);
          for (const s of strings) report(s.node, "jsx-attribute", s.field === undefined ? name : `${name}.${s.field}`, stringValue(s.node));
        }
      }
    }
    ts.forEachChild(node, visit);
  }
  visit(source);
  return found;
}

/** Scan files by path (relative to the working directory or absolute); the findings of all of them, in order. */
export function scanFiles(paths: readonly string[]): Finding[] {
  return paths.flatMap((path) => scanSource(readFileSync(path, "utf8"), path));
}

/** One line per finding, for a test's failure message. */
export function describeFindings(findings: readonly Finding[]): string {
  return findings
    .map((f) => `${f.file}:${String(f.line)}:${String(f.column)} ${f.kind}${f.attribute === undefined ? "" : ` ${f.attribute}`}: ${JSON.stringify(f.text)}`)
    .join("\n");
}
