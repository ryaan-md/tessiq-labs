#!/usr/bin/env python3
"""Does agreement between the two generation paths predict a better design?

The pipeline runs two generation paths, BoltzGen and Mosaic, and they share a
proposer: Mosaic's generation path *is* BoltzGen's diffusion (docs/
JUSTIFICATION.md section 4). So when the two paths land on a similar design,
that is cross-method consistency under two different selection pressures, not
two models agreeing from scratch. Nothing measured here changes that; it is
the reason every number below is an upper bound on how much the agreement can
be worth.

What is open, and what this module measures, is narrower and empirical: a
widely used practical heuristic says that a design two methods both arrive at
is a safer bet than one only a single method proposed. Over the pilot's 219
scored candidates, is that true of our own output?

Definitions, and why these
--------------------------

**Convergence is per design, not per set.** The heuristic is applied to
individual candidates ("both paths found this one, promote it"), so the
measured quantity has to be a per-design covariate that can be tested against
that same design's score. For design *i*, convergence is its **cross-path
nearest-neighbour similarity**: the highest similarity between *i* and any
design produced by the *other* path.

**Two similarity measures, both already in the pipeline.** Rather than
inventing a similarity for this question, both come from
`pipeline/diversity.py`, which is what the selection stage already acts on:

* `identity()` -- global BLOSUM62 alignment identity, normalized by the
  shorter sequence, free end gaps.
* `structural_identity()` -- TM-score between the two binder chains of the
  refolded complexes (chain A only, so the shared target is not compared
  against itself).

They can disagree -- two sequences far apart can fold alike -- and whether
they do is itself a result, so both are reported side by side rather than one
being chosen as canonical.

**Binary thresholds are the pipeline's own, not tuned here.** 0.60 identity is
the clustering threshold `DiversitySpec.cluster_identity` already uses to
decide two designs are the same family; 0.5 TM-score is the conventional
same-fold line and the structural threshold the diversity pass uses. Because
any threshold is a knob that can be turned until a result appears, the
continuous correlation is the primary statistic and the thresholded group
comparison is secondary.

**Cross-path matching is over the whole other path, not the same nominal
format.** The two paths' format labels do not denote the same object: the
BoltzGen path's `pdl1_demo_nanobody` designs are 26-39 aa, while the Mosaic
path's `nanobody` designs are a fixed 116 aa, and the Mosaic path's 40
miniproteins have no BoltzGen counterpart at all. Restricting matches to a
shared label would compare unlike things and silently drop a fifth of the
pool. The same-label-only variant is computed anyway, as a sensitivity check.

**Everything is stratified by (path, format).** Score and cross-path
similarity both vary strongly by path and format, which is enough on its own
to manufacture a pooled correlation that no stratum contains. Both the pooled
and the stratified statistic are reported, and the gap between them is part of
the result.

**The control is within-path nearest-neighbour similarity.** If a design that
has a near twin *anywhere* scores better, the signal is about crowding, not
about cross-path agreement, so the same statistics are computed against the
nearest neighbour inside the design's own path.

No scipy (not a project dependency) and no network: plain numpy, plus `auroc`
and `bootstrap_auroc_ci` reused from `egfr_groundtruth/metrics.py` so this
project has one implementation of the Mann-Whitney statistic rather than two.
The structural half needs the campaign's predicted structures on disk and the
optional `tmtools` package; without either it is reported as not computed
rather than guessed, exactly as `pipeline/diversity.py` degrades.

Usage:
    convergence.py --records <scored/records.jsonl>
                   [--structures-root <dir holding out/<campaign>/structures>]
                   [--out-dir cross_generator] [--no-structural]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))

import diversity  # noqa: E402
from metrics import auroc, bootstrap_auroc_ci  # noqa: E402

# pipeline/config.py DiversitySpec defaults: the identity threshold selection
# already treats as "same family", and the conventional same-fold TM-score.
IDENTITY_THRESHOLD = 0.60
TM_THRESHOLD = 0.50

N_PERM = 20_000
N_BOOT = 2_000
SEED = 0

# Stated next to every p-value, because the null is what makes the pooled
# p-value meaningful: scores are shuffled *within* (path, format) cells, so
# the null keeps the differences between cells and destroys only the
# within-cell association. A pooled correlation that survives that shuffle is
# a correlation the cell composition produced on its own.
PERMUTATION_NULL = "scores shuffled within (generation path, format) cells"

SCORE_COL = "ipsae_min"
SENSITIVITY_SCORE_COLS = ("iptm", "pdockq")


class ConvergenceError(ValueError):
    """Raised for malformed input records or impossible comparisons."""


# --- data ------------------------------------------------------------------


def load_records(path: Path) -> list[dict]:
    """Scored records, as the scoring stage writes them, one JSON per line."""
    records = []
    with Path(path).open() as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ConvergenceError(f"{path}:{n}: not valid JSON: {exc}") from exc
    if not records:
        raise ConvergenceError(f"{path}: no records")
    for n, rec in enumerate(records):
        for key in ("design_id", "sequence", "generator", "binder_format"):
            if not rec.get(key):
                raise ConvergenceError(f"{path}: record {n} has no {key!r}")
    return records


def path_of(record: dict) -> str:
    """Which generation path produced a record: 'boltzgen' or 'mosaic'.

    The Mosaic path reports itself as `mosaic` when run in plain generation
    mode and `mosaic_refined` when the gradient-refinement step ran; both are
    the Mosaic path, and the distinction is about which search ran inside it.
    """
    generator = record["generator"]
    if generator.startswith("mosaic"):
        return "mosaic"
    if generator.startswith("boltzgen"):
        return "boltzgen"
    raise ConvergenceError(
        f"{record['design_id']}: generator {generator!r} belongs to neither "
        f"generation path; expected a 'boltzgen' or 'mosaic' prefix"
    )


def normalised_format(record: dict) -> str:
    """`binder_format` with the campaign prefix the BoltzGen path adds removed.

    The BoltzGen path names its formats after the campaign's own spec
    (`pdl1_demo_peptide`); the Mosaic path names the format alone
    (`peptide`). Stripping the prefix only makes the labels comparable as
    labels -- it does not make the designs comparable, which is why
    cross-path matching does not use it (see the module docstring).
    """
    fmt = record["binder_format"]
    for marker in ("_peptide", "_nanobody", "_miniprotein", "_scfv"):
        if fmt.endswith(marker) and fmt != marker.lstrip("_"):
            return marker.lstrip("_")
    return fmt


def stratum_of(record: dict) -> str:
    """The (path, format) cell a design is compared inside."""
    return f"{path_of(record)}/{normalised_format(record)}"


# --- similarity ------------------------------------------------------------


def sequence_similarity_matrix(records: Sequence[dict]) -> np.ndarray:
    """Symmetric pairwise sequence identity, via the pipeline's own measure."""
    return diversity.identity_matrix([r["sequence"] for r in records])


def structure_paths(records: Sequence[dict], root: Path) -> list[str]:
    """Absolute paths to each record's predicted structure.

    `structure_path` is written relative to the repository root the campaign
    ran in (`out/<campaign>/structures/<id>.cif`). A preserved copy of a
    campaign is usually the campaign directory itself, without the `out/`
    level above it, so the number of leading components to drop is worked out
    once from the first record and then applied to all of them -- rather than
    silently per record, which could mix two directories.
    """
    rels = []
    for rec in records:
        rel = rec.get("structure_path") or ""
        if not rel:
            raise ConvergenceError(
                f"{rec['design_id']}: no structure_path; structural "
                f"convergence cannot be computed for this campaign"
            )
        rels.append(Path(rel))

    root = Path(root)
    for strip in range(len(rels[0].parts)):
        if (root / Path(*rels[0].parts[strip:])).exists():
            break
    else:
        raise ConvergenceError(
            f"{records[0]['design_id']}: {rels[0]} does not resolve under "
            f"{root} at any depth; is --structures-root the directory holding "
            f"the campaign's structures?"
        )

    resolved = []
    for rec, rel in zip(records, rels):
        p = (root / Path(*rel.parts[strip:])).resolve()
        if not p.exists():
            raise ConvergenceError(f"{rec['design_id']}: {p} does not exist")
        resolved.append(str(p))
    return resolved


def structural_similarity_matrix(paths: Sequence[str]) -> np.ndarray:
    """Symmetric pairwise TM-score, via the pipeline's own measure.

    `diversity.structural_identity` re-reads both structures on every call,
    which is right for the handful of cluster representatives selection
    compares and wrong for the ~24k pairs of a whole pilot pool, so the
    loader is memoised for the duration of this call. The similarity measure
    itself is untouched.
    """
    loader = diversity._load_binder_backbone
    diversity._load_binder_backbone = lru_cache(maxsize=None)(loader)
    try:
        n = len(paths)
        matrix = np.eye(n, dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                value = diversity.structural_identity(paths[i], paths[j])
                matrix[i, j] = matrix[j, i] = value
        return matrix
    finally:
        diversity._load_binder_backbone = loader


def nearest_neighbour(
    matrix: np.ndarray,
    groups: Sequence[str],
    *,
    cross: bool,
    formats: Sequence[str] | None = None,
) -> np.ndarray:
    """Per design, the highest similarity to another design in (or out of) its group.

    `cross=True` searches the other path, `cross=False` the design's own path
    excluding itself. With `formats` given, only designs carrying the same
    format label are eligible -- the sensitivity variant. A design with no
    eligible partner gets NaN rather than a number that would quietly mean
    "no counterpart" and "a distant counterpart" at once.
    """
    groups_arr = np.asarray(groups)
    n = len(groups_arr)
    if matrix.shape != (n, n):
        raise ConvergenceError(
            f"matrix is {matrix.shape}, expected ({n}, {n}) to match the records"
        )
    formats_arr = None if formats is None else np.asarray(formats)
    out = np.full(n, np.nan)
    for i in range(n):
        eligible = (groups_arr != groups_arr[i]) if cross else (groups_arr == groups_arr[i])
        eligible = eligible.copy()
        eligible[i] = False
        if formats_arr is not None:
            eligible &= formats_arr == formats_arr[i]
        if eligible.any():
            out[i] = matrix[i][eligible].max()
    return out


# --- statistics ------------------------------------------------------------


def average_ranks(values: Sequence[float]) -> np.ndarray:
    """1-based ranks with ties sharing the average rank of their group."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation, ties averaged. NaN if either side is constant."""
    rx, ry = average_ranks(x), average_ranks(y)
    if len(rx) < 3 or np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def within_stratum_percentile(values: Sequence[float], strata: Sequence[str]) -> np.ndarray:
    """Each value replaced by its rank among the values in its own stratum.

    Scaled to (0, 1) as `(rank - 0.5) / n`, so a design is described by where
    it sits among the designs it is actually comparable with and the
    differences *between* strata -- which here are large, and are not what the
    question is about -- drop out.
    """
    arr = np.asarray(values, dtype=float)
    strata_arr = np.asarray(strata)
    out = np.full(len(arr), np.nan)
    for stratum in np.unique(strata_arr):
        mask = strata_arr == stratum
        if mask.sum() == 1:
            out[mask] = 0.5
            continue
        out[mask] = (average_ranks(arr[mask]) - 0.5) / mask.sum()
    return out


def stratified_spearman(
    x: Sequence[float], y: Sequence[float], strata: Sequence[str]
) -> float:
    """Spearman over both variables' within-stratum percentiles.

    The within-stratum association, with the between-stratum differences
    removed. Equal to plain Spearman when there is one stratum.
    """
    return spearman(
        within_stratum_percentile(x, strata), within_stratum_percentile(y, strata)
    )


def _finite(x: np.ndarray, y: np.ndarray, strata: np.ndarray) -> tuple[np.ndarray, ...]:
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask], strata[mask]


def permutation_p(
    x: Sequence[float],
    y: Sequence[float],
    strata: Sequence[str],
    *,
    statistic: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> float:
    """Two-sided p-value, shuffling `y` within each stratum.

    The null is independence of the two variables inside every stratum, which
    is the null the stratified statistic is about; shuffling across strata
    would instead test a null the between-stratum differences already reject.
    Reported as `(1 + #{|stat| >= |observed|}) / (1 + n_perm)`, so it is never
    zero -- with 20k shuffles the smallest value it can take is 5e-5.
    """
    x_arr, y_arr, strata_arr = _finite(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(strata)
    )
    observed = abs(statistic(x_arr, y_arr, strata_arr))
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(strata_arr == s) for s in np.unique(strata_arr)]
    at_least = 0
    shuffled = y_arr.copy()
    for _ in range(n_perm):
        for block in blocks:
            shuffled[block] = y_arr[rng.permutation(block)]
        if abs(statistic(x_arr, shuffled, strata_arr)) >= observed:
            at_least += 1
    return (1 + at_least) / (1 + n_perm)


def bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    strata: Sequence[str],
    *,
    statistic: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = SEED,
) -> tuple[float, float]:
    """Percentile CI, resampling designs within each stratum.

    Stratified so every resample keeps the same number of designs per
    (path, format) cell as the run did; a plain bootstrap would vary the cell
    sizes and widen the interval with variation the design of the run does not
    have.
    """
    x_arr, y_arr, strata_arr = _finite(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(strata)
    )
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(strata_arr == s) for s in np.unique(strata_arr)]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(block, size=len(block), replace=True) for block in blocks]
        )
        value = statistic(x_arr[idx], y_arr[idx], strata_arr[idx])
        if np.isfinite(value):
            draws.append(value)
    if not draws:
        return float("nan"), float("nan")
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _stratified_spearman_stat(x: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
    return stratified_spearman(x, y, strata)


def _pooled_spearman_stat(x: np.ndarray, y: np.ndarray, _strata: np.ndarray) -> float:
    return spearman(x, y)


def correlation_result(
    similarity: Sequence[float],
    score: Sequence[float],
    strata: Sequence[str],
    *,
    n_perm: int = N_PERM,
    n_boot: int = N_BOOT,
) -> dict:
    """Pooled and stratified rank correlation of a similarity against a score."""
    sim = np.asarray(similarity, dtype=float)
    sco = np.asarray(score, dtype=float)
    str_arr = np.asarray(strata)
    sim_f, sco_f, str_f = _finite(sim, sco, str_arr)
    out: dict = {"n": int(len(sim_f)), "n_without_counterpart": int(len(sim) - len(sim_f))}
    for name, stat in (
        ("pooled", _pooled_spearman_stat),
        ("stratified", _stratified_spearman_stat),
    ):
        rho = stat(sim_f, sco_f, str_f)
        lo, hi = bootstrap_ci(sim_f, sco_f, str_f, statistic=stat, n_boot=n_boot)
        out[name] = {
            "spearman": round(float(rho), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "p_permutation": round(
                permutation_p(sim_f, sco_f, str_f, statistic=stat, n_perm=n_perm), 5
            ),
            "permutation_null": PERMUTATION_NULL,
        }
    out["per_stratum"] = {}
    for stratum in sorted(set(str_f.tolist())):
        mask = str_f == stratum
        rho = spearman(sim_f[mask], sco_f[mask])
        lo, hi = bootstrap_ci(
            sim_f[mask],
            sco_f[mask],
            str_f[mask],
            statistic=_pooled_spearman_stat,
            n_boot=n_boot,
        )
        out["per_stratum"][stratum] = {
            "n": int(mask.sum()),
            "spearman": round(float(rho), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
    return out


def threshold_result(
    similarity: Sequence[float],
    score: Sequence[float],
    strata: Sequence[str],
    threshold: float,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict:
    """Convergent-vs-not comparison at a fixed similarity threshold.

    The effect size is the Mann-Whitney AUC: the probability that a randomly
    drawn convergent design outscores a randomly drawn non-convergent one
    (0.5 = no separation), reported both pooled and over within-stratum
    percentile scores. Cliff's delta (2*AUC - 1) is the same number on the
    -1..+1 scale, for readers who want it that way.
    """
    sim = np.asarray(similarity, dtype=float)
    sco = np.asarray(score, dtype=float)
    str_arr = np.asarray(strata)
    sim_f, sco_f, str_f = _finite(sim, sco, str_arr)
    convergent = sim_f >= threshold
    out: dict = {
        "threshold": threshold,
        "n_convergent": int(convergent.sum()),
        "n_non_convergent": int((~convergent).sum()),
        "median_score_convergent": (
            round(float(np.median(sco_f[convergent])), 4) if convergent.any() else None
        ),
        "median_score_non_convergent": (
            round(float(np.median(sco_f[~convergent])), 4) if (~convergent).any() else None
        ),
        "per_stratum": {},
    }
    for stratum in sorted(set(str_f.tolist())):
        mask = str_f == stratum
        n_pos = int(convergent[mask].sum())
        out["per_stratum"][stratum] = {
            "n": int(mask.sum()),
            "n_convergent": n_pos,
            "auc": (
                round(auroc(sco_f[mask], convergent[mask]), 4)
                if 0 < n_pos < int(mask.sum())
                else None
            ),
        }
    if not convergent.any() or convergent.all():
        out["pooled"] = out["stratified"] = None
        return out

    point, lo, hi = bootstrap_auroc_ci(sco_f, convergent, n_boot=n_boot, seed=SEED)
    out["pooled"] = {
        "auc": round(point, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "cliffs_delta": round(2 * point - 1, 4),
    }

    # Stratified: score replaced by its within-stratum percentile, and only
    # cells holding both groups contribute -- a cell that is all-convergent
    # carries no comparison and would only add noise.
    usable = np.array(
        [
            0 < int(convergent[str_f == s].sum()) < int((str_f == s).sum())
            for s in str_f
        ]
    )
    if usable.sum() < 2 or len(set(convergent[usable].tolist())) < 2:
        out["stratified"] = None
        return out
    pct = within_stratum_percentile(sco_f[usable], str_f[usable])
    point, lo, hi = bootstrap_auroc_ci(
        pct, convergent[usable], n_boot=n_boot, seed=SEED
    )

    def _auc_stat(x: np.ndarray, y: np.ndarray, strata_in: np.ndarray) -> float:
        labels = x >= threshold
        if len(set(labels.tolist())) < 2:
            return 0.5
        return auroc(within_stratum_percentile(y, strata_in), labels)

    out["stratified"] = {
        "auc": round(point, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "cliffs_delta": round(2 * point - 1, 4),
        "n_strata_used": int(len(set(str_f[usable].tolist()))),
        "n_designs_used": int(usable.sum()),
        "p_permutation": round(
            permutation_p(
                sim_f[usable],
                sco_f[usable],
                str_f[usable],
                statistic=_auc_stat,
                n_perm=n_perm,
            ),
            5,
        ),
        "permutation_null": PERMUTATION_NULL,
    }
    return out


# --- the analysis ----------------------------------------------------------


def analyse(
    records: Sequence[dict],
    sequence_matrix: np.ndarray,
    structural_matrix: np.ndarray | None,
    *,
    n_perm: int = N_PERM,
    n_boot: int = N_BOOT,
) -> dict:
    """Every number the write-up reports, from the records and the matrices."""
    paths = [path_of(r) for r in records]
    formats = [normalised_format(r) for r in records]
    strata = [stratum_of(r) for r in records]
    score = np.array([r.get(SCORE_COL) for r in records], dtype=float)
    if not np.all(np.isfinite(score)):
        raise ConvergenceError(f"every record needs a finite {SCORE_COL}")

    measures: dict[str, dict] = {}
    columns: dict[str, np.ndarray] = {}
    sources = [("sequence_identity", sequence_matrix, IDENTITY_THRESHOLD)]
    if structural_matrix is not None:
        sources.append(("structural_tm_score", structural_matrix, TM_THRESHOLD))

    for name, matrix, threshold in sources:
        cross = nearest_neighbour(matrix, paths, cross=True)
        within = nearest_neighbour(matrix, paths, cross=False)
        same_format = nearest_neighbour(matrix, paths, cross=True, formats=formats)
        columns[f"cross_path_max_{name}"] = cross
        columns[f"within_path_max_{name}"] = within
        columns[f"cross_path_same_format_max_{name}"] = same_format
        measures[name] = {
            "distribution": {
                "min": round(float(np.nanmin(cross)), 4),
                "p25": round(float(np.nanquantile(cross, 0.25)), 4),
                "median": round(float(np.nanmedian(cross)), 4),
                "p75": round(float(np.nanquantile(cross, 0.75)), 4),
                "max": round(float(np.nanmax(cross)), 4),
            },
            "correlation": correlation_result(
                cross, score, strata, n_perm=n_perm, n_boot=n_boot
            ),
            "threshold": threshold_result(
                cross, score, strata, threshold, n_perm=n_perm, n_boot=n_boot
            ),
            "control_within_path": correlation_result(
                within, score, strata, n_perm=n_perm, n_boot=n_boot
            ),
            "sensitivity_same_format_only": correlation_result(
                same_format, score, strata, n_perm=n_perm, n_boot=n_boot
            ),
            "sensitivity_other_scores": {
                col: correlation_result(
                    cross,
                    np.array([r.get(col) for r in records], dtype=float),
                    strata,
                    n_perm=n_perm,
                    n_boot=n_boot,
                )
                for col in SENSITIVITY_SCORE_COLS
                if all(r.get(col) is not None for r in records)
            },
        }

    agreement = None
    if structural_matrix is not None:
        seq_cross = columns["cross_path_max_sequence_identity"]
        str_cross = columns["cross_path_max_structural_tm_score"]
        seq_conv = seq_cross >= IDENTITY_THRESHOLD
        str_conv = str_cross >= TM_THRESHOLD
        agreement = {
            "spearman_between_measures": round(float(spearman(seq_cross, str_cross)), 4),
            "stratified_spearman_between_measures": round(
                float(stratified_spearman(seq_cross, str_cross, strata)), 4
            ),
            "n_convergent_by_sequence_only": int((seq_conv & ~str_conv).sum()),
            "n_convergent_by_structure_only": int((~seq_conv & str_conv).sum()),
            "n_convergent_by_both": int((seq_conv & str_conv).sum()),
            "n_convergent_by_neither": int((~seq_conv & ~str_conv).sum()),
        }

    return {
        "population": {
            "n_designs": len(records),
            "score_column": SCORE_COL,
            "by_path": {p: paths.count(p) for p in sorted(set(paths))},
            "by_stratum": {
                s: {
                    "n": strata.count(s),
                    "median_score": round(
                        float(np.median(score[np.asarray(strata) == s])), 4
                    ),
                    "length_min": min(
                        len(r["sequence"]) for r in records if stratum_of(r) == s
                    ),
                    "length_max": max(
                        len(r["sequence"]) for r in records if stratum_of(r) == s
                    ),
                }
                for s in sorted(set(strata))
            },
        },
        "thresholds": {
            "sequence_identity": IDENTITY_THRESHOLD,
            "structural_tm_score": TM_THRESHOLD,
        },
        "resampling": {"n_permutations": n_perm, "n_bootstrap": n_boot, "seed": SEED},
        "measures": measures,
        "measure_agreement": agreement,
        "_columns": columns,
    }


# --- output ----------------------------------------------------------------

_AXIS_WIDTH = 41  # odd, so -1, 0 and +1 all land on a character
_LABEL_WIDTH = 28
_GUTTER = 2  # indent, so the figure sits inside a Markdown fenced block


def _bar(rho: float, lo: float, hi: float) -> str:
    """One forest-plot row: a CI drawn as `[--#--]` on a -1..+1 axis."""
    cells = [" "] * _AXIS_WIDTH

    def at(value: float) -> int:
        value = max(-1.0, min(1.0, value))
        return int(round((value + 1) / 2 * (_AXIS_WIDTH - 1)))

    cells[(_AXIS_WIDTH - 1) // 2] = "|"
    if np.isfinite(lo) and np.isfinite(hi):
        left, right = at(lo), at(hi)
        for i in range(left, right + 1):
            cells[i] = "-"
        cells[left], cells[right] = "[", "]"
    if np.isfinite(rho):
        cells[at(rho)] = "#"
    return "".join(cells)


def render_figure(results: dict) -> str:
    """The figure the write-up carries: one forest panel per similarity measure.

    A forest plot, because the finding is the difference between the pooled
    correlation and the per-stratum ones: drawn this way, the pooled row sits
    off zero while every row under it straddles it, which is the result.
    """
    bar_start = _GUTTER + _LABEL_WIDTH + 1
    ruler = " " * bar_start + "|" + "-" * 19 + "|" + "-" * 19 + "|"
    axis = [" "] * (bar_start + _AXIS_WIDTH)
    for offset, tick in ((0, "-1.0"), (20, "0.0"), (40, "+1.0")):
        start = bar_start + offset - len(tick) // 2
        axis[start : start + len(tick)] = tick
    n = results["population"]["n_designs"]
    lines = [
        f"Cross-path convergence vs. {results['population']['score_column']}:",
        f"Spearman rho, 95% CI, {n} scored pilot designs (one proposer, two searches)",
    ]
    for name, measure in results["measures"].items():
        corr = measure["correlation"]
        lines += ["", f"  by {name.replace('_', ' ')}", "".join(axis), ruler]
        rows = [
            (f"pooled, all {n}", corr["pooled"]),
            *(
                (f"  {stratum} (n={cell['n']})", cell)
                for stratum, cell in corr["per_stratum"].items()
            ),
            ("stratified, within cell", corr["stratified"]),
        ]
        for label, cell in rows:
            lo, hi = cell["ci95"]
            rho = cell["spearman"]
            lines.append(
                f"{' ' * _GUTTER}{label:<{_LABEL_WIDTH}.{_LABEL_WIDTH}} "
                f"{_bar(rho, lo, hi)} {rho:+.3f}"
            )
        lines.append(ruler)
    return "\n".join(lines) + "\n"


def write_table(results: dict, records: Sequence[dict], path: Path) -> None:
    """Per-design similarity table: the numbers behind every statistic.

    Committed, because the TM-score half of the analysis otherwise needs 24 MB
    of predicted structures to recompute.
    """
    columns = results["_columns"]
    fieldnames = [
        "design_id",
        "generation_path",
        "binder_format",
        "stratum",
        "length",
        SCORE_COL,
        *columns,
    ]
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for i, rec in enumerate(records):
            row = {
                "design_id": rec["design_id"],
                "generation_path": path_of(rec),
                "binder_format": normalised_format(rec),
                "stratum": stratum_of(rec),
                "length": len(rec["sequence"]),
                SCORE_COL: rec[SCORE_COL],
            }
            for name, values in columns.items():
                row[name] = "" if not np.isfinite(values[i]) else round(float(values[i]), 4)
            writer.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--records",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "pilot_records.jsonl",
        help="scored records.jsonl (default: the committed pilot snapshot)",
    )
    parser.add_argument(
        "--structures-root",
        type=Path,
        default=None,
        help=(
            "directory holding the campaign's out/<name>/structures/ tree; "
            "without it the structural half is reported as not computed"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--no-structural", action="store_true", help="sequence convergence only"
    )
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args(argv)

    records = load_records(args.records)
    print(f"{len(records)} scored records from {args.records}", file=sys.stderr)

    sequence_matrix = sequence_similarity_matrix(records)
    structural_matrix = None
    structural_note = "not computed: --no-structural"
    if not args.no_structural:
        if not diversity.structural_backend_available():
            structural_note = "not computed: tmtools is not installed"
        elif args.structures_root is None:
            structural_note = "not computed: no --structures-root given"
        else:
            paths = structure_paths(records, args.structures_root)
            print(f"TM-aligning {len(paths)} binder chains pairwise", file=sys.stderr)
            structural_matrix = structural_similarity_matrix(paths)
            structural_note = f"computed from {args.structures_root}"
    print(f"structural convergence: {structural_note}", file=sys.stderr)

    results = analyse(
        records, sequence_matrix, structural_matrix, n_perm=args.n_perm, n_boot=args.n_boot
    )
    results["inputs"] = {
        "records": str(args.records),
        "structural": structural_note,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(results, records, args.out_dir / "convergence_table.csv")
    figure = render_figure(results)
    (args.out_dir / "figure.txt").write_text(figure)
    results.pop("_columns")
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
