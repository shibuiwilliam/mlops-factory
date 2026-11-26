import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// Times are shown in the BROWSER's zone (ADR-0073): the tests pin it so they do not depend on the machine's.
// A test of the zone itself sets `process.env.TZ` for its own run and puts it back.
process.env["TZ"] = "UTC";

// Vitest has no globals here, so Testing Library cannot register its own cleanup.
afterEach(() => {
  cleanup();
  window.localStorage.clear();
  window.sessionStorage.clear();
});
