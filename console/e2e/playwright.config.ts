import { defineConfig } from "@playwright/test";
import path from "node:path";

/**
 * Real-browser checks of the console (Y07, ADR-0071), run by `factory console-e2e` (src/mlops_factory/console/e2echeck.py).
 *
 * The console is NOT started here: the Python check starts the real backend (`factory console serve`) over a fixture
 * project and gives its address and the actor tokens in the environment. The browser is chromium from Playwright's own
 * browser cache; nothing is downloaded by a run. Tracing, video and screenshots are off: a typed actor token must never
 * be recorded.
 */
const baseURL = process.env.E2E_BASE_URL;
if (baseURL === undefined || baseURL === "") {
  throw new Error("E2E_BASE_URL is not set: run `factory console-e2e` (it starts the console and sets it)");
}
const outDir = process.env.E2E_OUT_DIR ?? path.join(import.meta.dirname, "..", "test-results");

export default defineConfig({
  testDir: import.meta.dirname,
  testMatch: "*.spec.ts",
  outputDir: path.join(outDir, "artifacts"),
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: true,
  timeout: 90_000,
  expect: { timeout: 15_000 },
  reporter: [["list"], ["json", { outputFile: path.join(outDir, "report.json") }]],
  use: {
    baseURL,
    browserName: "chromium",
    trace: "off",
    screenshot: "off",
    video: "off",
    serviceWorkers: "block",
    locale: "en-US",
    acceptDownloads: false,
  },
  projects: [{ name: "chromium" }],
});
