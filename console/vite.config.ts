/// <reference types="vitest/config" />
/// <reference types="node" />
import { lstatSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// I01 (ADR-0078): Vitest's module cache (`node_modules/.vitest-cache`) is keyed by the project root and the module
// id and is never evicted. The tests copy `console/` into temporary directories and symlink `node_modules` to the
// real one, so every copy used to add new keys to the real cache (125 GB once, 13 GB again). A copy with a linked
// `node_modules` therefore gets no cache; the real console (a real `node_modules` directory) keeps it.
const here = dirname(fileURLToPath(import.meta.url));
const modulesAreLinked =
  lstatSync(join(here, "node_modules"), { throwIfNoEntry: false })?.isSymbolicLink() ?? false;

// Vitest's results cache (`<cacheDir>/vitest/<hash>/results.json`) defaults to `node_modules/.vite`, which a
// symlinked `node_modules` also shares with the real console. A linked copy keeps it inside the copy instead.
const copyCacheDir = join(here, ".vite-cache");

// Upper bound of Vitest's worker count (default: CPUs - 1, 17 on the 18-core Mac). The regression runs several
// Vitest processes at once (pytest -n 4 and the console-check), so an unbounded count multiplies into dozens of
// jsdom workers. 4 keeps one process within pytest's own `-n 4` budget.
const MAX_WORKERS = 4;

// The console is served by the FastAPI app under `default-src 'self'`: the build must emit no inline
// script or style, no data: URI and no preload polyfill (which would be inline), and nothing is
// fetched from another origin. `src/static` checks of the built files live in
// `mlops_factory.console.static` (Python) and run in the integration test.
export default defineConfig({
  plugins: [react()],
  ...(modulesAreLinked ? { cacheDir: copyCacheDir } : {}),
  build: {
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: false,
    assetsInlineLimit: 0,
    cssCodeSplit: false,
    modulePreload: { polyfill: false },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
    // the real-browser specs (console/e2e, Y07) are run by Playwright, never by Vitest
    exclude: ["e2e/**", "node_modules/**", "dist/**"],
    restoreMocks: true,
    setupFiles: ["src/setup.ts"],
    // The default (5 s) is too short for the tests that read every source file or render a whole screen when the
    // full regression runs many Vitest processes at once (T10 failed on a 5 s timeout of such a test). The limit
    // only bounds a hang; it does not loosen any assertion.
    testTimeout: 60_000,
    fsModuleCache: !modulesAreLinked,
    maxWorkers: MAX_WORKERS,
  },
});
