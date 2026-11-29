"""Separation and enrichment statistics for the EGFR ground-truth benchmark.

Two different questions, both needed because they answer different things
(see egfr_groundtruth/README.md):

* `auroc` -- the standard separation measure. How well does the score rank
  binders above non-binders across the *whole* set. This is what the
  378-binder benchmark referenced in the project handoff measured (0.512,
  chance) for raw ipSAE.

* `enrichment_at_k` -- the number this project actually lives or dies by.
  The competition caps an entrant at 20 designs per target, so what matters
  is how many real binders land in the top K of the ranking, against the
  random-draw baseline, not how the score ranks the full set.

No network, no GPU, no scipy (not a project dependency): everything here is
plain numpy plus `math.comb` for the exact hypergeometric tail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


class MetricsError(ValueError):
    pass


def _as_bool_array(labels: Sequence[bool]) -> np.ndarray:
    arr = np.asarray(labels, dtype=bool)
    if arr.ndim != 1:
        raise MetricsError(f"labels must be 1-D, got shape {arr.shape}")
    return arr


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks, ties receiving the average rank of their group."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """AUROC via the rank-sum form of the Mann-Whitney U statistic.

    Equivalent to sklearn's roc_auc_score (ties handled by average rank),
    without adding scipy/sklearn as a dependency for one statistic.
    """
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = _as_bool_array(labels)
    if len(scores_arr) != len(labels_arr):
        raise MetricsError(
            f"scores ({len(scores_arr)}) and labels ({len(labels_arr)}) must be the same length"
        )
    if not np.all(np.isfinite(scores_arr)):
        raise MetricsError("scores must all be finite; drop missing scores before calling auroc")
    n_pos = int(labels_arr.sum())
    n_neg = len(labels_arr) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise MetricsError(
            f"auroc needs at least one positive and one negative label, got {n_pos} positive(s) "
            f"of {len(labels_arr)}"
        )
    ranks = _average_ranks(scores_arr)
    rank_sum_pos = ranks[labels_arr].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def bootstrap_auroc_ci(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper) via a stratified percentile bootstrap.

    Resamples positives and negatives separately (with replacement) each
    draw, so every bootstrap sample keeps the same class balance as the
    original -- the right thing to do with only 53 positives, where a plain
    bootstrap would sometimes draw zero of them.
    """
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = _as_bool_array(labels)
    point = auroc(scores_arr, labels_arr)

    pos_idx = np.flatnonzero(labels_arr)
    neg_idx = np.flatnonzero(~labels_arr)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        p = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        q = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p, q])
        boot[b] = auroc(scores_arr[idx], labels_arr[idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


@dataclass(frozen=True)
class EnrichmentResult:
    k: int
    n_total: int
    n_pos: int
    observed_hits: int
    expected_hits: float
    enrichment_ratio: float | None  # None when expected_hits == 0
    p_value_at_least: float  # P(X >= observed_hits) under random K-draw, exact hypergeometric


def _hypergeometric_upper_tail(observed: int, k: int, n_pos: int, n_total: int) -> float:
    """Exact P(X >= observed) for X ~ Hypergeometric(n_total, n_pos, k)."""
    lo = max(0, k - (n_total - n_pos))
    hi = min(k, n_pos)
    denom = math.comb(n_total, k)
    total = 0
    for x in range(max(observed, lo), hi + 1):
        total += math.comb(n_pos, x) * math.comb(n_total - n_pos, k - x)
    return total / denom


def enrichment_at_k(ranked_labels: Sequence[bool], k: int) -> EnrichmentResult:
    """How many of the top `k` (best-first) are positives, vs. a random K-draw.

    `ranked_labels` must already be sorted best-first by whatever score is
    being evaluated (ties broken however the caller's ranking broke them --
    this function only ever looks at label values, not scores).
    """
    labels_arr = _as_bool_array(ranked_labels)
    n_total = len(labels_arr)
    n_pos = int(labels_arr.sum())
    if not (1 <= k <= n_total):
        raise MetricsError(f"k must be in [1, {n_total}], got {k}")

    observed = int(labels_arr[:k].sum())
    expected = k * n_pos / n_total
    ratio = (observed / expected) if expected > 0 else None
    p_value = _hypergeometric_upper_tail(observed, k, n_pos, n_total)
    return EnrichmentResult(
        k=k,
        n_total=n_total,
        n_pos=n_pos,
        observed_hits=observed,
        expected_hits=expected,
        enrichment_ratio=ratio,
        p_value_at_least=p_value,
    )


def rank_by_score(
    ids: Sequence[str], scores: Sequence[float], labels: Sequence[bool]
) -> list[bool]:
    """Labels sorted best-first by score; `ids` only breaks ties deterministically."""
    scores_arr = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores_arr)):
        raise MetricsError("rank_by_score requires finite scores for every record")
    order = sorted(range(len(ids)), key=lambda i: (-scores_arr[i], ids[i]))
    labels_arr = _as_bool_array(labels)
    return [bool(labels_arr[i]) for i in order]


@dataclass(frozen=True)
class BinaryFilterLift:
    n_total: int
    n_pos: int
    n_pass: int
    n_pass_pos: int
    bind_rate_overall: float
    bind_rate_pass: float
    bind_rate_fail: float
    enrichment: EnrichmentResult  # treats "pass" as a top-n_pass draw


def binary_filter_lift(passes: Sequence[bool], labels: Sequence[bool]) -> BinaryFilterLift:
    """Separation statistic for a pass/fail gate (e.g. sequence QC) with no
    further internal ranking.

    A boolean filter can't produce a "top 20" on its own, so this reports
    the thing a pass/fail gate actually can: the binding rate among the
    sequences it lets through vs. the sequences it rejects, plus the exact
    hypergeometric p-value for the pass set being enriched for binders
    relative to a random draw of the same size (`n_pass`).
    """
    passes_arr = _as_bool_array(passes)
    labels_arr = _as_bool_array(labels)
    if len(passes_arr) != len(labels_arr):
        raise MetricsError("passes and labels must be the same length")
    n_total = len(labels_arr)
    n_pos = int(labels_arr.sum())
    n_pass = int(passes_arr.sum())
    n_pass_pos = int((passes_arr & labels_arr).sum())
    n_fail = n_total - n_pass
    n_fail_pos = n_pos - n_pass_pos

    if n_pass == 0:
        raise MetricsError("no record passes the filter; cannot compute pass-side bind rate")
    # enrichment_at_k expects a ranked (best-first) sequence; here "best" is
    # simply "any pass before any fail" since the filter has no internal
    # order, so put every pass-side label first, in its original order.
    ranked = [bool(x) for x in labels_arr[passes_arr]] + [bool(x) for x in labels_arr[~passes_arr]]
    enrichment = enrichment_at_k(ranked, k=n_pass)

    return BinaryFilterLift(
        n_total=n_total,
        n_pos=n_pos,
        n_pass=n_pass,
        n_pass_pos=n_pass_pos,
        bind_rate_overall=n_pos / n_total,
        bind_rate_pass=n_pass_pos / n_pass,
        bind_rate_fail=(n_fail_pos / n_fail) if n_fail else float("nan"),
        enrichment=enrichment,
    )
