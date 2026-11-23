"""Benchmarks and reproducibility on the local Mac (Q03, docs/dev/adr/0063-benchmarks-and-reproducibility.md).

- `load`: an open-loop load runner (fixed request rate, bounded concurrency, warm-up excluded,
  latency from the *scheduled* send time, timeouts are failures) against a worker or the router.
- `inputs`: request bodies from the candidate's dev split through the trusted-side builders
  (`explain.specs`), never the acceptance holdout; only sizes and counts leave this module.
- `phases`: cold load (worker start to `/readyz`), warm predict (closed loop, one request at a time),
  batch throughput (the S03 batch job), rollback time (the release controller's own record), the
  RSS of the Factory processes and the `.factory` storage, each measured separately.
- `slo`: verdicts from the case's deployment contract (`slo`), naming the contract digest; a report
  is never re-judged under another contract version.
- `repro`: retraining in project copies, compared in three separate parts (provenance, execution,
  metrics and conclusions) with a tolerance calibrated beforehand from repeated runs and seeds.
- `report`: content-addressed JSON reports and a short Markdown rendering.
- `cli`: `bench_app` (the main session mounts it as `factory bench`).

Fixture runs in tests check the mechanism only: their numbers are never performance evidence.
"""
