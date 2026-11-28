/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The console is served by the FastAPI app under `default-src 'self'`: the build must emit no inline
// script or style, no data: URI and no preload polyfill (which would be inline), and nothing is
// fetched from another origin. `src/static` checks of the built files live in
// `mlops_factory.console.static` (Python) and run in the integration test.
export default defineConfig({
  plugins: [react()],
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
  },
});
