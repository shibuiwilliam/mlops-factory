"""Human review queue (F02, docs/dev/adr/0054-human-review-queue.md).

- `store`: the queue (migration 0012): review requests and their frames, one item per prediction,
  one selection per (item, queue kind) with its probability and reason, decisions as revisions;
  `open_queue(paths)` implements `interfaces.labeling.ReviewQueue` for the operations loop (L02).
- `inputs`: which inputs a reviewer may see (a bound train/dev row rebuilt and matched to the keyed
  input digest, within retention); anything else is "not retained", never reconstructed.
- `signals`: per-case uncertainty and risk rules on recorded outputs, the model's label, item metrics.
- `desk`: authenticated reviewer operations (present, decide, export); labels go to F01 as feedback
  with source `review`, the reviewer and the role.
- `estimates`: population estimates from the random-audit sample only (inverse-probability
  weighted); selected samples are described as not representative.
- `export`: the content-addressed label dataset (positions and digests, never inputs).
- `pages`: the review pages of the operations app (`approval/app.py`); `cli`: `factory review ...`.
- `testkit`: seeded predictions with bound inputs and a simulated operator (real forms and tokens).

Nothing here prints or logs an input or a label.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlops_factory.paths import FactoryPaths

    from .store import ReviewStore


def open_queue(paths: FactoryPaths, **kwargs: Any) -> ReviewStore:
    """The project's review queue (`interfaces.labeling.open_review_queue` resolves this name)."""
    from .store import open_queue as _open

    return _open(paths, **kwargs)


__all__ = ["open_queue"]
