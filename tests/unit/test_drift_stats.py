"""Drift statistics (O02): hand-computed values on tiny arrays, and agreement with scipy where it applies."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as st
from scipy.spatial.distance import jensenshannon

from mlops_factory.monitoring.drift.stats import (
    SKETCH_LEVELS,
    DriftStatsError,
    QuantileSketch,
    adjust_pvalues,
    bin_counts,
    chi2_contingency,
    fixed_bin_edges,
    js_distance,
    ks_against_cdf,
    ks_pvalue,
    ks_statistic,
    mixture_cdf,
    psi,
)


def test_psi_hand_computed() -> None:
    # (0.25-0.5)*ln(0.25/0.5) + (0.75-0.5)*ln(0.75/0.5) = 0.25*ln2 + 0.25*ln1.5
    assert psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(
        0.25 * math.log(2) + 0.25 * math.log(1.5), abs=1e-12
    )
    assert psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(0.274653, abs=1e-6)
    assert psi([50, 50], [25, 75]) == pytest.approx(0.274653, abs=1e-6)  # counts are normalized
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0.0
    # an empty expected bin is clipped at EPS=1e-4: (0.5-1)ln(0.5) + (0.5-1e-4)ln(0.5/1e-4)
    assert psi([1.0, 0.0], [0.5, 0.5]) == pytest.approx(
        -0.5 * math.log(0.5) + (0.5 - 1e-4) * math.log(0.5 / 1e-4), abs=1e-9
    )
    with pytest.raises(DriftStatsError):
        psi([0.5, 0.5], [1.0])
    with pytest.raises(DriftStatsError):
        psi([0.0, 0.0], [0.5, 0.5])


def test_fixed_bins_are_cut_on_the_reference_and_reused() -> None:
    edges = fixed_bin_edges(np.arange(1, 11), bins=2)
    assert edges == (5.0,)  # the inverted-CDF median of 1..10
    # bins are (-inf, 5], (5, inf): a value on the edge falls in the lower bin
    assert bin_counts([1, 5, 5.5, 100, -100], edges).tolist() == [3, 2]
    # duplicate quantiles of a discrete reference collapse to fewer bins
    assert fixed_bin_edges([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], bins=10) == (0.0, 1.0)
    assert bin_counts([0, 1, 2, np.nan], (0.0, 1.0)).tolist() == [1, 1, 1]  # NaN is not counted
    with pytest.raises(DriftStatsError):
        fixed_bin_edges([np.nan, np.inf])


def test_ks_hand_computed() -> None:
    # a=[1,2,3], b=[2,3,4,5]: |Fa-Fb| at 1,2,3,4,5 = 1/3, 2/3-1/4, 1-1/2, 1-3/4, 0 -> D = 0.5
    assert ks_statistic([1, 2, 3], [2, 3, 4, 5]) == pytest.approx(0.5)
    assert ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
    assert ks_statistic([0, 0], [1, 1]) == 1.0
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=400), rng.normal(0.15, size=300)
    ref = st.ks_2samp(a, b, method="asymp")
    assert ks_statistic(a, b) == pytest.approx(ref.statistic, abs=1e-12)
    assert ks_pvalue(ks_statistic(a, b), 400, 300) == pytest.approx(ref.pvalue, abs=0.002)
    assert ks_pvalue(0.0, 10, 10) == 1.0
    assert ks_pvalue(0.5, 1000, 1000) < 1e-12
    with pytest.raises(DriftStatsError):
        ks_statistic([], [1.0])


def test_quantile_sketch_keeps_atoms_and_tracks_the_exact_ks() -> None:
    # [0,0,0,1]: F(0-)=0, F(0)=0.75, flat to F(1-)~0.75, F(1)=1
    left, right = QuantileSketch.of([0, 0, 0, 1]).cdf(np.array([-1.0, 0.0, 0.5, 1.0, 2.0]))
    assert left.tolist()[0] == 0.0 and right.tolist()[0] == 0.0
    assert left[1] == 0.0 and right[1] == pytest.approx(0.75)
    assert left[2] == pytest.approx(0.75, abs=2 / SKETCH_LEVELS) and right[3] == 1.0
    assert left[3] == pytest.approx(0.75, abs=2 / SKETCH_LEVELS) and right[4] == 1.0
    # a sample with the reference's atoms has (almost) no KS distance to it
    sketch = QuantileSketch.of(np.r_[np.zeros(700), np.ones(300)])
    assert ks_against_cdf(sketch.cdf, np.r_[np.zeros(70), np.ones(30)]) <= 2 / SKETCH_LEVELS
    # continuous data: the sketch statistic is within ~1/levels of the exact two-sample one
    rng = np.random.default_rng(7)
    ref, cur = rng.normal(size=5000), rng.normal(0.3, 1.2, size=500)
    exact = ks_statistic(ref, cur)
    assert ks_against_cdf(QuantileSketch.of(ref).cdf, cur) == pytest.approx(exact, abs=2 / SKETCH_LEVELS)
    # a 50/50 mixture of two references is the CDF of the pooled reference
    r1, r2 = rng.normal(-1, 1, 3000), rng.normal(1, 1, 3000)
    mix = mixture_cdf([(1.0, QuantileSketch.of(r1).cdf), (1.0, QuantileSketch.of(r2).cdf)])
    pooled = QuantileSketch.of(np.r_[r1, r2]).cdf
    grid = np.linspace(-3, 3, 13)
    assert np.allclose(mix(grid)[1], pooled(grid)[1], atol=2 / SKETCH_LEVELS)


def test_js_distance_hand_computed() -> None:
    assert js_distance([1, 0], [0, 1]) == pytest.approx(1.0)
    assert js_distance([0.3, 0.7], [0.3, 0.7]) == 0.0
    # m=[0.75,0.25]; KL(p|m)=0.5log2(2/3)+0.5log2(2); KL(q|m)=log2(4/3); JSD=(KLp+KLq)/2
    jsd = 0.5 * (0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(2.0)) + 0.5 * math.log2(1 / 0.75)
    assert js_distance([0.5, 0.5], [1, 0]) == pytest.approx(math.sqrt(jsd), abs=1e-12)
    assert js_distance([0.5, 0.5], [1, 0]) == pytest.approx(0.557923, abs=1e-6)
    p, q = [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]
    assert js_distance(p, q) == pytest.approx(jensenshannon(p, q, base=2), abs=1e-12)


def test_chi2_contingency_hand_computed() -> None:
    # [[50,50],[30,70]]: expected [[40,60],[40,60]] -> 2*(100/40 + 100/60) = 8.3333, df 1
    res = chi2_contingency([50, 50], [30, 70])
    assert res.statistic == pytest.approx(2 * (100 / 40 + 100 / 60))
    assert res.df == 1
    assert res.p_value == pytest.approx(0.003892417, abs=1e-8)
    ref = st.chi2_contingency([[60, 30, 10], [40, 30, 30]], correction=False)
    got = chi2_contingency([60, 30, 10], [40, 30, 30])
    assert (got.statistic, got.df) == (pytest.approx(ref[0]), ref[2])
    assert got.p_value == pytest.approx(ref[1])
    # a category empty on both sides is dropped; an unseen category (0 in the reference) counts
    assert chi2_contingency([50, 50, 0], [50, 50, 0]).df == 1
    assert chi2_contingency([50, 50, 0], [45, 45, 10]).p_value < 0.01
    assert chi2_contingency([10, 0], [5, 0]).p_value == 1.0  # one category: nothing to test


def test_multiplicity_hand_computed() -> None:
    p = [0.01, 0.04, 0.03]
    # Holm: sorted 0.01,0.03,0.04 -> 3*0.01, max(.03, 2*.03), max(.06, 1*.04) = .03,.06,.06
    assert adjust_pvalues(p, "holm") == pytest.approx([0.03, 0.06, 0.06])
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.03, 0.12, 0.09])
    # BH: 3/1*.01=.03, 3/2*.03=.045, 3/3*.04=.04 -> cumulative min from the top: .03,.04,.04
    assert adjust_pvalues(p, "benjamini_hochberg") == pytest.approx([0.03, 0.04, 0.04])
    assert adjust_pvalues([0.9, 0.9], "holm") == pytest.approx([1.0, 1.0])
    assert adjust_pvalues([], "holm") == []
    with pytest.raises(DriftStatsError):
        adjust_pvalues([1.5], "holm")
