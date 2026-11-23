"""Human release permits, their revocation and the deploy-time check (G03, ADR-0027).

- `permits`: `PermitDesk` (review, standing settings, issue, revoke) and `check_permit`, the check
  the release controller (S05) runs before it switches a route.
- `review`: the evidence a reviewer is shown and the digest that binds it.
- `audit`: the append-only, hash-chained approval audit trail.
- `tokens`: actor registry that stores only token hashes (agent, service and human tokens apart).
- `app`: the loopback review page and permit API.
"""
