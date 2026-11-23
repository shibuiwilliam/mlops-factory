"""Properties of the stable A/B assignment and the planned sample (S06-S1, ADR-0049).

Subject ids are synthetic (`cust-<n>`); assertion messages carry counts and shares only.
"""

from __future__ import annotations

import hashlib
import math
import random

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mlops_factory.abtest import stats
from mlops_factory.abtest.assignment import arm_index, assign, bucket, buckets
from mlops_factory.abtest.report import estimate_of
from mlops_factory.abtest.responder import simulated_plan

SUBJECTS = [f"cust-{i:05d}" for i in range(3000)]
identifiers = st.from_regex(r"[a-z0-9][a-z0-9_.:\-]{0,30}", fullmatch=True)


@settings(max_examples=25, deadline=None)
@given(
    experiment_id=identifiers,
    salt=identifiers,
    other_salt=identifiers,
    share=st.floats(min_value=0.1, max_value=0.9),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_assignment_is_stable_and_follows_the_planned_split(
    experiment_id: str, salt: str, other_salt: str, share: float, seed: int
) -> None:
    assume(salt != other_salt)
    plan = simulated_plan(experiment_id=experiment_id, salt=salt, treatment_share=share)
    names = [a.name for a in plan.arms]

    # one request at a time, in a shuffled order
    order = SUBJECTS[:]
    random.Random(seed).shuffle(order)
    by_subject = {s: assign(plan, s).arm for s in order}
    arms = [by_subject[s] for s in SUBJECTS]
    # all at once (vectorized), in the original order: the same arms
    vectorized = arm_index(plan.probabilities, buckets(experiment_id, salt, SUBJECTS))
    assert arms == [names[i] for i in vectorized]
    # a separately built plan with the same content assigns the same arms (no hidden state)
    again = simulated_plan(experiment_id=experiment_id, salt=salt, treatment_share=share)
    assert [assign(again, s).arm for s in SUBJECTS[:300]] == arms[:300]
    # surrounding whitespace is not part of the subject id
    assert assign(plan, f"  {SUBJECTS[7]} ").arm == arms[7]

    # the split follows the planned probability (within 5 binomial standard deviations)
    n = len(SUBJECTS)
    treated = sum(1 for a in arms if a == plan.treatment.name)
    assert abs(treated - n * share) <= 5 * math.sqrt(n * share * (1 - share))
    decision = assign(plan, SUBJECTS[0])
    assert (
        decision.probability
        == (plan.treatment if decision.arm == plan.treatment.name else plan.control).probability
    )
    assert decision.in_experiment and decision.bucket is not None and 0 <= decision.bucket < 1

    # a new salt is a fresh, independent assignment: a subject changes arm with probability 2 w (1 - w)
    other = simulated_plan(experiment_id=experiment_id, salt=other_salt, treatment_share=share)
    changed = sum(1 for s, a in zip(SUBJECTS, arms, strict=True) if assign(other, s).arm != a) / n
    expected = 2 * share * (1 - share)
    assert changed > 0
    assert abs(changed - expected) <= 5 * math.sqrt(expected * (1 - expected) / n)


def test_assignment_hash_is_the_documented_layout() -> None:
    """The bucket is the documented SHA-256 layout (a changed layout would reshuffle running experiments)."""
    raw = hashlib.sha256(b"mlops-factory/abtest/assignment/v1\nexp-1\x1fsalt-1\x1fcust-00001").digest()
    assert bucket("exp-1", "salt-1", "cust-00001") == (int.from_bytes(raw[:8], "big") >> 11) / 2.0**53
    # the arm is the first arm whose cumulative probability exceeds the bucket
    assert arm_index([0.3, 0.7], 0.0) == 0
    assert arm_index([0.3, 0.7], 0.2999999) == 0
    assert arm_index([0.3, 0.7], 0.3) == 1
    assert arm_index([0.3, 0.7], 0.9999999) == 1


@settings(max_examples=50, deadline=None)
@given(
    baseline=st.floats(min_value=0.02, max_value=0.6),
    mde=st.floats(min_value=0.005, max_value=0.2),
    share=st.floats(min_value=0.2, max_value=0.8),
)
def test_required_sample_grows_as_the_effect_shrinks(baseline: float, mde: float, share: float) -> None:
    assume(baseline + 2 * mde < 0.98)
    shares = (1 - share, share)
    size = stats.required_sample("conversion", baseline, mde, "increase", shares, alpha=0.05, power=0.8)
    smaller = stats.required_sample(
        "conversion", baseline, mde / 2, "increase", shares, alpha=0.05, power=0.8
    )
    stronger = stats.required_sample("conversion", baseline, mde, "increase", shares, alpha=0.05, power=0.9)
    # the test's own sample grows; the total never shrinks (a validity floor can dominate both)
    assert smaller.test_total > 2.0 * size.test_total and stronger.test_total > size.test_total
    assert smaller.total >= size.total and stronger.total >= size.total
    # each arm's minimum covers its share of the test's sample and the validity floors
    for n_arm, w in zip(size.per_arm, shares, strict=True):
        assert n_arm >= w * size.test_total - 1e-6 and n_arm >= stats.MIN_SUBJECTS_PER_ARM
        assert n_arm * min(baseline, 1 - baseline) >= stats.MIN_PLANNED_EVENTS_PER_ARM - 1e-9
        # the total gives every arm its minimum with high probability (3 binomial sd below the mean)
        assert w * size.total - 3 * math.sqrt(size.total * w * (1 - w)) >= n_arm - 1


@settings(max_examples=200, deadline=None)
@given(
    n_c=st.integers(min_value=1, max_value=5000),
    n_t=st.integers(min_value=1, max_value=5000),
    data=st.data(),
)
def test_score_test_p_value_and_interval_agree(n_c: int, n_t: int, data: st.DataObject) -> None:
    """The pooled score p-value and the inverted score interval tell the same story (finding: an unpooled
    Wald test gave an arm without events no variance)."""
    x_c = data.draw(st.integers(min_value=0, max_value=n_c))
    x_t = data.draw(st.integers(min_value=0, max_value=n_t))
    d = stats.conversion_test(x_c, n_c, x_t, n_t, alpha=0.05)
    assert d.ci_low <= d.diff <= d.ci_high and d.ci_low >= -1 and d.ci_high <= 1
    p_bar = (x_c + x_t) / (n_c + n_t)
    var = p_bar * (1 - p_bar) * (1 / n_c + 1 / n_t)
    pooled = 0.0 if var == 0 else (x_t / n_t - x_c / n_c) / math.sqrt(var)
    assert math.isclose(d.p_value, math.erfc(abs(pooled) / math.sqrt(2)), rel_tol=1e-9, abs_tol=1e-12)
    assert d.significant == (d.p_value < 0.05)
    if abs(d.p_value - 0.05) > 1e-6:  # away from the boundary (bisection precision)
        assert d.excludes_zero == d.significant


def test_boundary_rounding_never_breaks_an_estimate() -> None:
    """Differences placed on the alpha boundary (|d|/se = z, up to 1e-15): the decision is p < alpha, and an
    estimate whose interval and p disagree only by rounding is still a valid estimate (the analysis must
    not fail there)."""
    rng = np.random.default_rng(0)
    zc = stats.z_quantile(0.975)
    disagreements = 0
    for _ in range(20000):
        sd_c, sd_t = rng.uniform(0.1, 1, 2).tolist()
        n = int(rng.integers(30, 5000))
        se = math.sqrt(sd_c**2 / n + sd_t**2 / n)
        boundary = zc * se * (1 + rng.uniform(-1e-15, 1e-15))
        d = stats.mean_difference(0.0, sd_c, n, boundary, sd_t, n, alpha=0.05)
        assert d.significant == (d.p_value < 0.05)
        if d.excludes_zero != d.significant:
            disagreements += 1
            e = estimate_of("itt_per_subject", "m", d, (n, n), events=None, sds=(sd_c, sd_t), alpha=0.05)
            assert e.significant == d.significant
    assert disagreements > 0  # the boundary cases do occur, and none of them raised
