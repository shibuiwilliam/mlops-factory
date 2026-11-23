"""Retention and deletion (Q02, scenario X20, ADR-0062, docs/user/runbooks/retention.md).

- `policy`: the initial TTLs (inference and feedback events 30 days, regenerable input payloads 7 days).
- `tombstones`: the durable record of what was deleted, in the control ledger and in a hash-chained log
  outside it (a restored backup of the ledger cannot restore the record that its data expired).
- `copies`: derived copies found by content (DVC cache, MLflow artifacts).
- `purge`: the TTL run, the restore of a control-ledger backup that replays the tombstones, and the
  audit that no deleted subject is still reachable.
"""
