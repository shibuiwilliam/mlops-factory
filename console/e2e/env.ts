/** What the Python check gives each spec (environment of this one process; never an argument). */
function need(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") throw new Error(`${name} is not set: run \`factory console-e2e\``);
  return value;
}

export const OUT_DIR = need("E2E_OUT_DIR");
/** The console started with `--as operator`: it resolved an operating actor, so its operations are open. */
export const BASE_URL = need("E2E_BASE_URL");

/**
 * The address of a second console process over the same project, started with no `--as` (the fixture has several human
 * actors, so it resolves nobody and is read-only). It is empty when the run has none; a spec that needs it then fails on
 * its own, in the test, with the reason.
 */
export const BASE_URL_READ_ONLY = process.env.E2E_BASE_URL_READ_ONLY ?? "";

export function readOnlyUrl(): string {
  if (BASE_URL_READ_ONLY === "") throw new Error("E2E_BASE_URL_READ_ONLY is not set: run `factory console-e2e`");
  return BASE_URL_READ_ONLY;
}
