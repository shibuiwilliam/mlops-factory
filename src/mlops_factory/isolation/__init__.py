"""The `isolated` evaluation profile and the security checks of Q02 (ADR-0062).

- `image`: the pinned container image the candidate runs in (built once on Docker Desktop's Linux
  VM from a digest-pinned public python image and the uv.lock versions; name, size and removal in
  docs/user/runbooks/isolated-profile.md).
- `sandbox`: stages a verified candidate (bundle copy + code copy) and a features-only input file,
  runs `predict` in a container without network, with a read-only root, a small tmpfs, no
  capabilities, no new privileges, PID/CPU/RAM limits and a non-root user, and reads its outputs
  from a size-bounded pipe.
- `evaluate`: the trusted evaluator outside the container: admission through the intake ledger,
  inputs only to the container, outputs checked against the frozen schema, labels joined only
  afterwards.
- `native`: what the `native` profile (same OS user) refuses and what it does not guarantee.
- `inputs`: checks for user-supplied paths, model URIs and service URLs.

Nothing here claims isolation for the `native` profile (docs/design/10-security.md).
"""
