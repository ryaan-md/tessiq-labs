"""Hold-out threshold tuning -- and the gate that skips it when there is
nothing to tune on.

Tuning `filters.ipsae_min` on the same 53 binders a result is then quoted
from produces a number that means nothing: with this few positives, a
threshold search will always find *something* that looks good on the data
it was searched over. So:

1. First check whether the headline score shows any real separation at all
   (the bootstrap AUROC CI from cascade_eval, not re-derived here).
2. Only if it does, split the labeled population in half (stratified, so
   both halves keep the ~14% base rate), search a new `ipsae_min` cutoff on
   the train half by Youden's J (maximizes TPR - FPR, the standard
   prevalence-independent choice for picking a point on an ROC curve), and
   report its precision/recall on the *held-out* half only -- alongside the
   default 0.61's precision/recall on that same held-out half, so the two
   are directly comparable.

No network, no GPU: operates entirely on already-computed scores and labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class TuneError(ValueError):
    pass


@dataclass(frozen=True)
class Split:
    train_ids: list[str]
    train_scores: list[float]
    train_labels: list[bool]
    holdout_ids: list[str]
    holdout_scores: list[float]
    holdout_labels: list[bool]


def stratified_split(
    ids: Sequence[str],
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    train_frac: float = 0.5,
    seed: int = 0,
) -> Split:
    """Split positives and negatives separately so both halves keep the
    same base rate -- with 53 positives total, a plain random split can by
    chance put very few of them in one half.
    """
    ids = list(ids)
    scores = list(scores)
    labels = [bool(x) for x in labels]
    n = len(ids)
    if not (n == len(scores) == len(labels)):
        raise TuneError("ids, scores, labels must be the same length")
    if not (0.0 < train_frac < 1.0):
        raise TuneError(f"train_frac must be in (0, 1), got {train_frac}")

    rng = np.random.default_rng(seed)
    pos_idx = [i for i in range(n) if labels[i]]
    neg_idx = [i for i in range(n) if not labels[i]]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    n_train_pos = round(len(pos_idx) * train_frac)
    n_train_neg = round(len(neg_idx) * train_frac)
    train_idx = set(pos_idx[:n_train_pos]) | set(neg_idx[:n_train_neg])

    def _pick(indices: list[int]) -> tuple[list[str], list[float], list[bool]]:
        return (
            [ids[i] for i in indices],
            [scores[i] for i in indices],
            [labels[i] for i in indices],
        )

    train_indices = sorted(train_idx)
    holdout_indices = [i for i in range(n) if i not in train_idx]
    tr_ids, tr_scores, tr_labels = _pick(train_indices)
    ho_ids, ho_scores, ho_labels = _pick(holdout_indices)
    return Split(tr_ids, tr_scores, tr_labels, ho_ids, ho_scores, ho_labels)


def _youden_j_threshold(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """The score cutoff maximizing TPR - FPR (Youden's J), among the
    midpoints between consecutive distinct observed scores -- the standard
    way to pick an operating point without assuming a parametric form for
    the score distribution.
    """
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=bool)
    n_pos = int(labels_arr.sum())
    n_neg = len(labels_arr) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise TuneError("need at least one positive and one negative to tune a threshold")

    uniq = np.unique(scores_arr)
    candidates = (uniq[:-1] + uniq[1:]) / 2.0 if len(uniq) > 1 else uniq
    best_j, best_t = -1.0, float(uniq[0])
    for t in candidates:
        tpr = float((scores_arr[labels_arr] > t).sum()) / n_pos
        fpr = float((scores_arr[~labels_arr] > t).sum()) / n_neg
        j = tpr - fpr
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


@dataclass(frozen=True)
class ThresholdPerformance:
    threshold: float
    n: int
    n_pass: int
    n_pass_pos: int
    precision: float | None  # P(bind | pass); None if n_pass == 0
    recall: float  # P(pass | bind)


def _performance_at(scores: Sequence[float], labels: Sequence[bool], threshold: float) -> ThresholdPerformance:
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=bool)
    passes = scores_arr > threshold
    n_pass = int(passes.sum())
    n_pass_pos = int((passes & labels_arr).sum())
    n_pos = int(labels_arr.sum())
    return ThresholdPerformance(
        threshold=threshold,
        n=len(labels_arr),
        n_pass=n_pass,
        n_pass_pos=n_pass_pos,
        precision=(n_pass_pos / n_pass) if n_pass else None,
        recall=(n_pass_pos / n_pos) if n_pos else 0.0,
    )


@dataclass(frozen=True)
class TuningResult:
    attempted: bool
    reason: str
    split: Split | None = None
    tuned_threshold: float | None = None
    default_threshold: float | None = None
    tuned_on_holdout: ThresholdPerformance | None = None
    default_on_holdout: ThresholdPerformance | None = None


def tune_ipsae_threshold(
    ids: Sequence[str],
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    default_threshold: float,
    auroc_ci: tuple[float, float],
    seed: int = 0,
    signal_ci_floor: float = 0.5,
) -> TuningResult:
    """Tune `filters.ipsae_min` on a train half, report only on the held-out
    half. Refuses to tune at all if `auroc_ci`'s lower bound does not clear
    `signal_ci_floor` -- i.e. if 0.5 (chance) cannot be ruled out.
    """
    lo, _hi = auroc_ci
    if lo <= signal_ci_floor:
        return TuningResult(
            attempted=False,
            reason=(
                f"bootstrap AUROC 95% CI lower bound ({lo:.3f}) does not "
                f"clear {signal_ci_floor} -- chance cannot be ruled out, so "
                f"tuning a threshold on this score would fit noise, not "
                f"signal. Not attempted."
            ),
        )

    split = stratified_split(ids, scores, labels, seed=seed)
    tuned_threshold = _youden_j_threshold(split.train_scores, split.train_labels)

    return TuningResult(
        attempted=True,
        reason=(
            f"AUROC 95% CI lower bound {lo:.3f} clears {signal_ci_floor}; "
            f"tuned on {len(split.train_ids)} train / "
            f"{len(split.holdout_ids)} held-out designs, by Youden's J"
        ),
        split=split,
        tuned_threshold=tuned_threshold,
        default_threshold=default_threshold,
        tuned_on_holdout=_performance_at(split.holdout_scores, split.holdout_labels, tuned_threshold),
        default_on_holdout=_performance_at(split.holdout_scores, split.holdout_labels, default_threshold),
    )
