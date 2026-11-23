/** What the Python check gives each spec (environment of this one process; never an argument). */
function need(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") throw new Error(`${name} is not set: run \`factory console-e2e\``);
  return value;
}

export const TOKEN_HUMAN = need("E2E_TOKEN_HUMAN");
export const TOKEN_AGENT = need("E2E_TOKEN_AGENT");
export const OUT_DIR = need("E2E_OUT_DIR");
export const BASE_URL = need("E2E_BASE_URL");

/**
 * The address of a second console process started with `--require-login` (reads answer 401). Only the
 * `require-login` spec needs it: it is empty when the run has none, and that spec then fails on its own.
 */
export const BASE_URL_REQUIRE_LOGIN = process.env.E2E_BASE_URL_REQUIRE_LOGIN ?? "";
