import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

// The rules that matter for the console's security posture (CSP `default-src 'self'`, escaped output,
// no stored token) are errors, not warnings: no inline `style`, no raw HTML, no eval, no browser storage.
const noInlineHtml = [
  {
    selector: "JSXAttribute[name.name='style']",
    message: "inline style attributes are blocked by the CSP (use a class in styles.css)",
  },
  {
    selector: "JSXAttribute[name.name='dangerouslySetInnerHTML']",
    message: "raw HTML is never rendered: every string is escaped by React",
  },
  {
    selector: "MemberExpression[property.name='innerHTML']",
    message: "raw HTML is never rendered: every string is escaped by React",
  },
];

const STORAGE = "/^(localStorage|sessionStorage|indexedDB)$/";
const noBrowserState = [
  {
    selector: `Identifier[name=${STORAGE}]`,
    message: "the token and session are never stored in the browser (HttpOnly cookie only)",
  },
  {
    // window.localStorage, globalThis.sessionStorage, self.indexedDB ...
    selector: `MemberExpression[property.name=${STORAGE}]`,
    message: "the token and session are never stored in the browser (HttpOnly cookie only)",
  },
  {
    // window['localStorage'] and window[`localStorage`]
    selector: `MemberExpression[computed=true][property.value=${STORAGE}]`,
    message: "the token and session are never stored in the browser (no computed access to storage)",
  },
  {
    selector: `MemberExpression[computed=true] > TemplateLiteral.property[quasis.0.value.raw=${STORAGE}]`,
    message: "the token and session are never stored in the browser (no computed access to storage)",
  },
  {
    selector: "MemberExpression[object.name='document'][property.name='cookie']",
    message: "no cookie is written or read by the script: the session cookie is HttpOnly (document.cookie)",
  },
  {
    selector: "MemberExpression[computed=true][object.name='document'][property.value='cookie']",
    message: "no cookie is written or read by the script: the session cookie is HttpOnly (document.cookie)",
  },
  {
    selector: "MemberExpression[object.name=/^(window|self|globalThis|top|parent)$/][property.name='name']",
    message: "window.name survives navigation and is a storage channel: not used",
  },
  {
    selector:
      "MemberExpression[computed=true][object.name=/^(window|self|globalThis|top|parent)$/][property.value='name']",
    message: "window.name survives navigation and is a storage channel: not used",
  },
];

export default tseslint.config(
  { ignores: ["dist/**", "node_modules/**", "src/api/generated/**", "test-results/**", "playwright-report/**"] },
  js.configs.recommended,
  ...tseslint.configs.strictTypeChecked,
  {
    files: ["src/**/*.{ts,tsx}", "vite.config.ts", "e2e/**/*.ts"],
    languageOptions: {
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
      globals: globals.browser,
    },
    plugins: { "react-hooks": reactHooks },
    rules: {
      ...reactHooks.configs.recommended.rules,
      "no-eval": "error",
      "no-implied-eval": "error",
      "no-new-func": "error",
      "no-restricted-syntax": ["error", ...noInlineHtml, ...noBrowserState],
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
    },
  },
  {
    // the test files may name `localStorage` to assert that nothing was written to it
    files: ["src/**/*.test.{ts,tsx}", "src/setup.ts", "e2e/**/*.ts"],
    rules: { "no-restricted-syntax": ["error", ...noInlineHtml] },
  },
  {
    // the real-browser specs (Y07) run in Node and hand functions to the page: both globals exist
    files: ["e2e/**/*.ts"],
    languageOptions: { globals: { ...globals.browser, ...globals.node } },
  },
  { files: ["scripts/**/*.mjs", "eslint.config.js"], ...tseslint.configs.disableTypeChecked },
  { files: ["scripts/**/*.mjs", "eslint.config.js"], languageOptions: { globals: globals.node } },
);
