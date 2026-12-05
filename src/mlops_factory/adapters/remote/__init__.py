"""A remote ComputeRunner over a generic HTTP JSON service (M17 V12, design 19 §2, §3, §5, §6).

- `compute.RemoteComputeRunner` (ComputeRunner) sends a ledger job to a remote executor and brings the end
  back into the local ledger; the job state, the budget, the kill switch and the permits stay local, and the
  outputs fetched from the remote are re-hashed here before they count.
- `transport.HttpTransport` is its HTTP client (the Python standard library; no SDK, no new dependency).

It has run only against an in-memory remote service and that service behind a loopback HTTP server; no real
cloud has been used (a person runs the `network`-marked test for that).

Nothing is re-exported here, and this package imports nothing: only the composition root imports `compute`,
and only when the operator's settings choose `kind: remote`. It is an in-process adapter, not a plugin in its
own environment: it needs no SDK, and its bearer token must not be handed to a child process.
"""
