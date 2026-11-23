# npm audit record (console)

Written by `make console-audit` (`node scripts/audit.mjs`). Facts of one run; it does not say the
dependencies are safe, only what the registry's advisory database reported on that date.

| field | value |
|---|---|
| command | `npm audit --json --audit=true` (in console/) |
| date (UTC) | 2026-11-20 |
| node | v22.14.0 |
| npm | 11.4.2 |
| lockfile | package-lock.json, lockfileVersion 3, 289 packages (286 when the audit ran; see below) |
| npm exit status | 0 |
| result | measured |
| vulnerabilities info | 0 |
| vulnerabilities low | 0 |
| vulnerabilities moderate | 0 |
| vulnerabilities high | 0 |
| vulnerabilities critical | 0 |
| vulnerabilities total | 0 |
| dependencies audited | 286 (prod 11, dev 276) |

## Direct dependencies (declared exactly in package.json; installed per package-lock.json)

| package | declared | installed |
|---|---|---|
| @eslint/js | 10.0.1 | 10.0.1 |
| @playwright/test | 1.65.0 | 1.65.0 |
| @tanstack/react-query | 5.108.1 | 5.108.1 |
| @testing-library/dom | 10.4.2 | 10.4.2 |
| @testing-library/react | 16.3.3 | 16.3.3 |
| @types/node | 22.20.5 | 22.20.5 |
| @types/react | 19.3.0 | 19.3.0 |
| @types/react-dom | 19.3.0 | 19.3.0 |
| @vitejs/plugin-react | 6.3.0 | 6.3.0 |
| eslint | 10.15.0 | 10.15.0 |
| eslint-plugin-react-hooks | 7.1.1 | 7.1.1 |
| globals | 17.14.0 | 17.14.0 |
| jsdom | 29.1.1 | 29.1.1 |
| openapi-typescript | 7.13.0 | 7.13.0 |
| react | 19.3.1 | 19.3.1 |
| react-dom | 19.3.1 | 19.3.1 |
| react-router | 7.18.6 | 7.18.6 |
| typescript | 5.9.3 | 5.9.3 |
| typescript-eslint | 8.73.0 | 8.73.0 |
| vite | 8.3.8 | 8.3.8 |
| vitest | 5.1.1 | 5.1.1 |

## Not covered by the audit above

The audit (2026-11-20; 286 packages, 11 prod and 276 dev) was run before Y07 added the real-browser specs.
Y07 added three packages to `package-lock.json` while offline (one devDependency in `package.json`, used by
`console/e2e`, and its two dependencies):

- `@playwright/test` 1.65.0 (declared), `playwright` 1.65.0 and `playwright-core` 1.65.0 (its dependencies).

These three **have not been checked by `npm audit`**: the numbers above say nothing about them, and the
lockfile row counts 289 packages while the audit saw 286. A human re-runs `make console-audit` with network
access, which rewrites this file from a new run (until then, treat "0 vulnerabilities" as true of the 286
only).
