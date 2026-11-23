"""Candidate freeze, lineage documents and events, provenance queries and Model Cards (R02).

- `docs`: immutable, self-verifying document store under `.factory/lineage/docs/` and
  re-hashing of the files that data manifests list.
- `freeze`: turn one succeeded run into an immutable candidate bundle in the object store.
- `openlineage`: OpenLineage RunEvents with factory facets, appended to `.factory/lineage/`.
- `graph`: provenance queries (candidate -> raw data, feedback -> next run).
- `model_card`: Model Cards whose numbers are copied from recorded evidence.

See docs/dev/adr/0016-candidates-lineage-model-cards.md.
"""
