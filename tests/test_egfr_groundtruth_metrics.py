"""Tests for egfr_groundtruth/metrics.py. No network, no GPU: everything
here is synthetic scores/labels with a known correct answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))

import metrics as m  # noqa: E402


def test_auroc_perfect_separation_is_one():
    scores = [10, 9, 8, 2, 1, 0]
    labels = [True, True, True, False, False, False]
    assert m.auroc(scores, labels) == pytest.approx(1.0)


def test_auroc_inverted_separation_is_zero():
    scores = [0, 1, 2, 8, 9, 10]
    labels = [True, True, True, False, False, False]
    assert m.auroc(scores, labels) == pytest.approx(0.0)


def test_auroc_ties_use_average_rank():
    # One positive and one negative tied at the same score contribute 0.5,
    # not 0 or 1, to the rank-sum.
    scores = [5, 5]
    labels = [True, False]
    assert m.auroc(scores, labels) == pytest.approx(0.5)


def test_auroc_requires_both_classes():
    with pytest.raises(m.MetricsError, match="positive"):
        m.auroc([1, 2, 3], [True, True, True])


def test_auroc_rejects_non_finite_scores():
    with pytest.raises(m.MetricsError, match="finite"):
        m.auroc([1.0, float("nan")], [True, False])


def test_auroc_mismatched_lengths_raise():
    with pytest.raises(m.MetricsError, match="same length"):
        m.auroc([1, 2, 3], [True, False])


def test_bootstrap_auroc_ci_contains_point_estimate_and_is_ordered():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=200)
    labels = rng.random(200) < 0.2
    point, lo, hi = m.bootstrap_auroc_ci(scores, labels, n_boot=200, seed=1)
    assert lo <= point <= hi


def test_bootstrap_auroc_ci_is_deterministic_given_a_seed():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=100)
    labels = rng.random(100) < 0.3
    a = m.bootstrap_auroc_ci(scores, labels, n_boot=100, seed=7)
    b = m.bootstrap_auroc_ci(scores, labels, n_boot=100, seed=7)
    assert a == b


def test_enrichment_at_k_perfect_pick():
    ranked = [True, True, False, False, False]
    result = m.enrichment_at_k(ranked, k=2)
    assert result.observed_hits == 2
    assert result.n_pos == 2
    assert result.expected_hits == pytest.approx(0.8)
    assert result.enrichment_ratio == pytest.approx(2.5)
    # Observing both positives in a random draw of 2 from {2 pos, 3 neg} is
    # C(2,2)*C(3,0)/C(5,2) = 1/10.
    assert result.p_value_at_least == pytest.approx(0.1)


def test_enrichment_at_k_worst_pick():
    ranked = [False, False, False, True, True]
    result = m.enrichment_at_k(ranked, k=2)
    assert result.observed_hits == 0
    assert result.p_value_at_least == pytest.approx(1.0)


def test_enrichment_at_k_rejects_bad_k():
    with pytest.raises(m.MetricsError, match=r"\[1, 4\]"):
        m.enrichment_at_k([True, False, True, False], k=0)
    with pytest.raises(m.MetricsError):
        m.enrichment_at_k([True, False, True, False], k=5)


def test_enrichment_at_k_zero_positives_gives_no_ratio():
    result = m.enrichment_at_k([False, False, False], k=2)
    assert result.expected_hits == 0.0
    assert result.enrichment_ratio is None


def test_rank_by_score_sorts_best_first_and_breaks_ties_by_id():
    ids = ["b", "a", "c"]
    scores = [1.0, 1.0, 2.0]
    labels = [False, True, True]
    # c (score 2) first; then a/b tie at 1.0, broken by id ("a" < "b").
    ranked = m.rank_by_score(ids, scores, labels)
    assert ranked == [True, True, False]


def test_rank_by_score_rejects_non_finite_scores():
    with pytest.raises(m.MetricsError, match="finite"):
        m.rank_by_score(["a", "b"], [1.0, float("nan")], [True, False])


def test_binary_filter_lift_separates_pass_from_fail():
    passes = [True, True, False, False, False]
    labels = [True, True, False, False, True]
    lift = m.binary_filter_lift(passes, labels)
    assert lift.n_total == 5
    assert lift.n_pos == 3
    assert lift.n_pass == 2
    assert lift.n_pass_pos == 2
    assert lift.bind_rate_pass == pytest.approx(1.0)
    assert lift.bind_rate_fail == pytest.approx(1 / 3)
    assert lift.bind_rate_overall == pytest.approx(3 / 5)
    assert lift.enrichment.k == 2
    assert lift.enrichment.observed_hits == 2


def test_binary_filter_lift_rejects_mismatched_lengths():
    with pytest.raises(m.MetricsError, match="same length"):
        m.binary_filter_lift([True, False], [True])


def test_binary_filter_lift_rejects_empty_pass_set():
    with pytest.raises(m.MetricsError, match="no record passes"):
        m.binary_filter_lift([False, False], [True, False])
