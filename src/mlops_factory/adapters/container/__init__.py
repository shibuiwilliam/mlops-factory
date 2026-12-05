"""The container adapters (V09): a ComputeRunner that runs ledger jobs in labelled Linux containers from an
image built from uv.lock with hash checking. Only the composition root imports this package.

The modules are imported by name (`container.compute`, `container.image`, `container.docker`,
`container.supervise`): this file imports nothing, so the supervising process of a job starts with the
standard library only.
"""
