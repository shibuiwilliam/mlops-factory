"""Local runtime (S04, docs/dev/adr/0029-local-runtime.md).

- `supervisor`: `make demo` / `make stop`. Starts MLflow -> control/review -> worker -> router in
  dependency order (each after the previous one is ready), prints URLs only when all are ready,
  stops only processes it can prove are its own, refuses a second start and busy ports.
- `manifest`: `.factory/runtime/manifest.json` (pid, process start time, port, role, run token).
- `router`: a loopback reverse proxy for one route per case (versioned route document; S05 adds
  Blue/Green generations).
- `releases`: the release records (the source of `current_release` for G03's `check_permit`).
- `exclusive`: training and load tests are mutually exclusive (a lease in the control ledger).
- `review`: the control/review process (G03's review page with the release records).
"""
