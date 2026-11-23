// `npm audit` with a recorded result (Y03, ADR-0071). NETWORK: asks the registry's advisory endpoint.
//
//   node scripts/audit.mjs            run `npm audit --json`, write AUDIT.md, exit nonzero on any vulnerability
//
// AUDIT.md holds only facts of this run: the command, the date, the node and npm versions, the counts
// npm reported, its exit status, and the installed versions of the packages the console depends on
// directly. A failed audit (no network, registry error) is recorded as `not_measured`, never as zero.
import { spawnSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const consoleDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const COMMAND = "npm audit --json --audit=true";
const date = new Date().toISOString().slice(0, 10);

const pkg = JSON.parse(readFileSync(resolve(consoleDir, "package.json"), "utf8"));
const lock = JSON.parse(readFileSync(resolve(consoleDir, "package-lock.json"), "utf8"));
const npmVersion = spawnSync("npm", ["--version"], { encoding: "utf8" }).stdout.trim();

// The audit must ask the registry now: an inherited `offline` or `prefer-offline` setting (as
// `factory console-check` uses) could otherwise answer from npm's cache and report a stale zero.
const env = { ...process.env, npm_config_offline: "false", npm_config_prefer_offline: "false" };
const run = spawnSync("npm", ["audit", "--json", "--audit=true", "--offline=false", "--prefer-offline=false"], {
  cwd: consoleDir,
  encoding: "utf8",
  env,
  maxBuffer: 32 * 1024 * 1024,
});

let report;
try {
  report = JSON.parse(run.stdout);
} catch {
  report = null;
}
const counts = report?.metadata?.vulnerabilities;
const measured = counts !== undefined && typeof counts.total === "number" && report.error === undefined;

const direct = { ...pkg.dependencies, ...pkg.devDependencies };
const rows = Object.keys(direct)
  .sort()
  .map((name) => `| ${name} | ${direct[name]} | ${lock.packages[`node_modules/${name}`]?.version ?? "not installed"} |`);

const lines = [
  "# npm audit record (console)",
  "",
  "Written by `make console-audit` (`node scripts/audit.mjs`). Facts of one run; it does not say the",
  "dependencies are safe, only what the registry's advisory database reported on that date.",
  "",
  "| field | value |",
  "|---|---|",
  `| command | \`${COMMAND}\` (in console/) |`,
  `| date (UTC) | ${date} |`,
  `| node | ${process.version} |`,
  `| npm | ${npmVersion} |`,
  `| lockfile | package-lock.json, lockfileVersion ${String(lock.lockfileVersion)}, ${String(Object.keys(lock.packages).length - 1)} packages |`,
  `| npm exit status | ${String(run.status)} |`,
  `| result | ${measured ? "measured" : "not_measured"} |`,
];
if (measured) {
  for (const level of ["info", "low", "moderate", "high", "critical", "total"]) {
    lines.push(`| vulnerabilities ${level} | ${String(counts[level])} |`);
  }
  const dependencies = report.metadata.dependencies;
  if (dependencies !== undefined) {
    lines.push(`| dependencies audited | ${String(dependencies.total)} (prod ${String(dependencies.prod)}, dev ${String(dependencies.dev)}) |`);
  }
} else {
  lines.push("| vulnerabilities | not_measured (the audit did not return a report; network or registry error) |");
}
lines.push("", "## Direct dependencies (declared exactly in package.json; installed per package-lock.json)", "");
lines.push("| package | declared | installed |", "|---|---|---|", ...rows, "");
writeFileSync(resolve(consoleDir, "AUDIT.md"), lines.join("\n"));
process.stdout.write(`audit: wrote AUDIT.md (${measured ? `${String(counts.total)} vulnerabilities` : "not measured"})\n`);
process.exit(measured && counts.total === 0 ? 0 : 1);
