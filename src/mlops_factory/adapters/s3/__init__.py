"""S3-compatible adapters (M16 V07, design 19 §2: a vendor adapter lives at `adapters.<vendor>`).

- `object_store.S3ObjectStore` (ObjectStore) keeps immutable copies of the factory's objects in one bucket
  and key prefix of an S3-compatible store, over the Python standard library (no SDK; requests are signed
  with AWS Signature Version 4 in the module). It has run only against an in-memory store in the tests.

Nothing is re-exported here, and this package imports nothing: only the composition root imports
`object_store`, and only when the operator's settings choose `kind: s3`.
"""
