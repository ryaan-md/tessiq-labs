"""Tests for egfr_groundtruth/tune.py. No network, no GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))

import tune as t  # noqa: E402


def _synthetic_separable(n: int = 200, pos_rate: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < pos_rate
    scores = rng.normal(loc=0.0, scale=1.0, size=n) + labels * 2.0
    ids = [f"d{i}" for i in range(n)]
    return ids, list(scores), list(labels)


def test_stratified_split_preserves_label_fraction_in_both_halves():
    ids, scores, labels = _synthetic_separable(n=300, pos_rate=0.2)
    split = t.stratified_split(ids, scores, labels, train_frac=0.5, seed=0)
    assert len(split.train_ids) + len(split.holdout_ids) == len(ids)
    assert set(split.train_ids).isdisjoint(split.holdout_ids)
    assert set(split.train_ids) | set(split.holdout_ids) == set(ids)
    train_rate = sum(split.train_labels) / len(split.train_labels)
    holdout_rate = sum(split.holdout_labels) / len(split.holdout_labels)
    assert abs(train_rate - holdout_rate) < 0.05


def test_stratified_split_rejects_bad_train_frac():
    with pytest.raises(t.TuneError, match="train_frac"):
        t.stratified_split(["a"], [1.0], [True], train_frac=1.5)


def test_stratified_split_rejects_mismatched_lengths():
    with pytest.raises(t.TuneError, match="same length"):
        t.stratified_split(["a", "b"], [1.0], [True, False])


def test_youden_j_threshold_separates_a_clearly_bimodal_distribution():
    scores = [0.0, 0.1, 0.2, 0.9, 1.0, 1.1]
    labels = [False, False, False, True, True, True]
    threshold = t._youden_j_threshold(scores, labels)
    assert 0.2 < threshold < 0.9


def test_performance_at_computes_precision_and_recall():
    scores = [0.9, 0.8, 0.3, 0.2, 0.1]
    labels = [True, False, True, False, False]
    perf = t._performance_at(scores, labels, threshold=0.5)
    assert perf.n_pass == 2  # 0.9 and 0.8
    assert perf.n_pass_pos == 1  # only 0.9 is a true positive
    assert perf.precision == pytest.approx(0.5)
    assert perf.recall == pytest.approx(0.5)  # 1 of 2 positives passes


def test_performance_at_handles_nothing_passing():
    perf = t._performance_at([0.1, 0.2], [True, False], threshold=0.9)
    assert perf.n_pass == 0
    assert perf.precision is None


def test_tune_refuses_when_ci_includes_chance():
    ids, scores, labels = _synthetic_separable(n=50, pos_rate=0.5, seed=1)
    result = t.tune_ipsae_threshold(
        ids, scores, labels, default_threshold=0.61, auroc_ci=(0.45, 0.80)
    )
    assert result.attempted is False
    assert "0.5" in result.reason or "chance" in result.reason.lower()
    assert result.tuned_threshold is None


def test_tune_proceeds_when_ci_clears_chance_and_reports_holdout_only():
    ids, scores, labels = _synthetic_separable(n=300, pos_rate=0.2, seed=2)
    result = t.tune_ipsae_threshold(
        ids, scores, labels, default_threshold=0.0, auroc_ci=(0.7, 0.9)
    )
    assert result.attempted is True
    assert result.tuned_threshold is not None
    assert result.split is not None
    # The reported performance must be computed over the held-out half only.
    assert result.tuned_on_holdout.n == len(result.split.holdout_ids)
    assert result.default_on_holdout.n == len(result.split.holdout_ids)


def test_tune_is_deterministic_given_a_seed():
    ids, scores, labels = _synthetic_separable(n=200, pos_rate=0.2, seed=3)
    a = t.tune_ipsae_threshold(ids, scores, labels, default_threshold=0.0, auroc_ci=(0.7, 0.9), seed=5)
    b = t.tune_ipsae_threshold(ids, scores, labels, default_threshold=0.0, auroc_ci=(0.7, 0.9), seed=5)
    assert a.tuned_threshold == b.tuned_threshold
    assert a.split.train_ids == b.split.train_ids
