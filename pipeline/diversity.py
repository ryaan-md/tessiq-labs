#!/usr/bin/env python3
"""Sequence diversity analysis and diversity-aware final selection.

Ranking strictly by score collapses the submitted set onto one sequence family:
BoltzGen dedupes only on exact `designed_sequence`, so fifty designs can be
fifty single-point mutants of the same hit and every one of them scores well.
If that family is wrong, the whole campaign is wrong. Clustering first and
capping how much any one cluster can contribute buys independent shots on goal.

Everything here is deterministic -- BoltzGen diffusion has no `--seed` flag
(TOOL_FACTS 2), so the generation stage is not replayable and selection is the
one part of the pipeline that must be.

Sequence identity alone understates redundancy: two designs can differ enough
in sequence to land in different clusters while folding into essentially the
same shape, so a set that looks diverse by sequence can still be one fold
wearing several sequences. The structural pass below exists to catch exactly
that, composing with sequence clustering rather than replacing it.

Structural similarity is TM-score, computed pairwise with the optional
`tmtools` package (a thin wrapper around the TM-align algorithm). TM-score is
what this project's own notes name as the standard choice, and -- unlike
Foldseek, the usual alternative for clustering at scale -- it needs no
reference database: TM-align superposes two structures directly, which fits a
pipeline that is told never to download one. Foldseek would be the right
choice if this module ever needs to cluster tens of thousands of structures
against each other; at pilot/production scale (tens to low thousands of
surviving designs) a pairwise TM-align over cluster representatives is cheap
enough and keeps the dependency simple.

`tmtools` is optional and the structural pass degrades honestly: if it is not
installed, or no design in the batch has a predicted structure on disk (true
of every campaign so far -- no real structures have been produced yet, and
the demo dataset is synthetic rows with none at all), structural diversity is
reported as not computed rather than guessed, and selection proceeds on
sequence identity alone exactly as before.

Usage (manual run over a BoltzGen metrics CSV):
    diversity.py <metrics.csv> [--seq-col designed_sequence]
                 [--score-col design_ipsae_min] [--format-col binder_format]
                 [--structure-col structure_path]
                 [--n 50] [--threshold 0.60] [--json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import STANDARD_AA, DiversitySpec  # noqa: E402

try:
    import tmtools
    import tmtools.io
except ImportError as _tmtools_import_error:  # pragma: no cover - exercised via monkeypatch
    tmtools = None  # type: ignore[assignment]
    _TMTOOLS_IMPORT_ERROR = _tmtools_import_error
else:
    _TMTOOLS_IMPORT_ERROR = None

# The structures the scoring stage stages for ipSAE are the binder+target
# complex with the binder always chain A (modal/app_score.py, TOOL_FACTS 1).
# Comparing the whole complex would mostly be comparing the shared target
# against itself, so structural similarity is computed on chain A alone.
_BINDER_CHAIN_ID = "A"

# BLAST's BLOSUM62 defaults. Stated explicitly because PairwiseAligner's own
# defaults (match=1/mismatch=0, gap=0) silently produce nonsense identities
# once a substitution matrix is attached.
_OPEN_GAP = -11.0
_EXTEND_GAP = -1.0

_N_DECILES = 10

SELECTION_REASONS = ("top_of_cluster", "format_quota", "backfill")


class DiversityError(ValueError):
    """Raised for malformed sequences, records or diversity parameters."""


@lru_cache(maxsize=1)
def _aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = _OPEN_GAP
    aligner.extend_gap_score = _EXTEND_GAP
    # End gaps are free so that a 20 aa peptide can align inside a 120 aa
    # nanobody instead of being smeared across it. Without this, cross-format
    # identities are dominated by the length difference rather than by shared
    # sequence, which is exactly the comparison this module exists to make.
    # Assigned after the gap scores above, which would otherwise overwrite it.
    aligner.end_gap_score = 0.0
    return aligner


def _check_seq(seq: object, where: str) -> str:
    if not isinstance(seq, str):
        raise DiversityError(
            f"{where}: expected a sequence string, got "
            f"{type(seq).__name__} ({seq!r}). A float nan here almost always "
            f"means the metrics table was read with bare pd.read_csv: 'NA' is a "
            f"real amino-acid sequence (Asn-Ala) and pandas turns it into NaN. "
            f"Use boltzgen.data.parse.table.read_metrics_table, or at minimum "
            f"pd.read_csv(..., keep_default_na=False, na_values=[])."
        )
    if not seq:
        raise DiversityError(f"{where}: sequence is empty")
    if ":" in seq:
        raise DiversityError(
            f"{where}: sequence contains ':' ({seq!r}). That is BoltzGen's "
            f"'designed_chain_sequence' column, which joins chains with ':'. "
            f"Pass the single binder chain ('designed_sequence') instead."
        )
    bad = sorted(set(seq) - set(STANDARD_AA))
    if bad:
        raise DiversityError(
            f"{where}: sequence contains non-standard residue(s) {bad} "
            f"({seq!r}). Only the 20 standard amino acids are comparable; an "
            f"'X' means the design should already have been rejected upstream, "
            f"and a lowercase letter means the column was not normalized."
        )
    return seq


def _check_threshold(threshold: float, where: str = "threshold") -> float:
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise DiversityError(f"{where}: not a number: {threshold!r}") from exc
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise DiversityError(
            f"{where}: must be a fractional identity in (0, 1], got {threshold!r}. "
            f"Percentages such as 60 are not accepted; write 0.60."
        )
    return value


@lru_cache(maxsize=1 << 20)
def _identity_ordered(a: str, b: str) -> float:
    """Fractional identity for an already-validated, already-ordered pair."""
    alignment = next(iter(_aligner().align(a, b)))
    matches = 0
    for (a_start, a_end), (b_start, b_end) in zip(*alignment.aligned):
        matches += sum(
            1 for x, y in zip(a[a_start:a_end], b[b_start:b_end]) if x == y
        )
    return matches / min(len(a), len(b))


def identity(a: str, b: str) -> float:
    """Global-alignment fractional identity in [0, 1].

    Normalized by the length of the SHORTER sequence, so a peptide that is a
    sub-sequence of a miniprotein reads as identical rather than as 25% similar.

    The pair is canonicalized before the cache lookup. Co-optimal alignments
    exist and only the first is scored, so identity(a, b) and identity(b, a)
    are not guaranteed to pick the same one; ordering the arguments makes the
    function symmetric by construction and halves the cache.
    """
    _check_seq(a, "identity(a)")
    _check_seq(b, "identity(b)")
    if a == b:
        return 1.0
    return _identity_ordered(a, b) if a <= b else _identity_ordered(b, a)


def identity_matrix(seqs: Sequence[str]) -> np.ndarray:
    """Symmetric pairwise identity matrix with a 1.0 diagonal."""
    for i, s in enumerate(seqs):
        _check_seq(s, f"seqs[{i}]")
    n = len(seqs)
    matrix = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = identity(seqs[i], seqs[j])
            matrix[i, j] = matrix[j, i] = value
    return matrix


def cluster(seqs: Sequence[str], threshold: float) -> list[int]:
    """Greedy single-linkage-style clustering at `threshold` identity.

    Each sequence, in input order, joins the first existing cluster holding any
    member at >= threshold identity, and otherwise seeds a new cluster. Cluster
    ids are therefore handed out in input order: cluster 0 contains seqs[0].

    Membership is single-linkage (similar to ANY member, not to a centroid)
    because a drifting family should stay one family. But clusters are never
    merged by a late bridging sequence, which full transitive closure would do:
    identity is normalized by the shorter sequence, so one short peptide sits
    at high identity to many unrelated designs and would collapse several real
    families into one -- measured at 7 clusters -> 4 on a 32-design set.
    """
    threshold = _check_threshold(threshold, "cluster(threshold)")
    for i, s in enumerate(seqs):
        _check_seq(s, f"seqs[{i}]")

    members: list[list[int]] = []
    ids = [-1] * len(seqs)
    for i, seq in enumerate(seqs):
        for cid, group in enumerate(members):
            if any(identity(seq, seqs[j]) >= threshold for j in group):
                group.append(i)
                ids[i] = cid
                break
        else:
            ids[i] = len(members)
            members.append([i])
    return ids


# --- structural ("fold-level") diversity ------------------------------------
#
# Everything below here is optional: it requires `tmtools` and a predicted
# structure on disk for at least two designs. Both conditions are checked at
# the point of use, never assumed, so a campaign with no structures yet (every
# campaign so far) runs exactly as it did before this module gained a
# structural pass.


def structural_backend_available() -> bool:
    """Whether `tmtools` (the optional TM-score backend) is importable."""
    return tmtools is not None


def _structure_unavailable_message() -> str:
    return (
        f"tmtools is not installed ({_TMTOOLS_IMPORT_ERROR}); install it "
        f"(`pip install tmtools`) to enable structural diversity, or ignore "
        f"this -- selection and reporting fall back to sequence identity alone."
    )


@lru_cache(maxsize=1 << 12)
def _load_binder_backbone(path: str) -> tuple[np.ndarray, str]:
    """CA coordinates and sequence of the binder chain of a staged structure.

    Structures staged by the scoring stage are the binder+target complex with
    the binder always chain A (modal/app_score.py, TOOL_FACTS 1); only that
    chain is loaded, so structural identity measures the binder's fold, not
    the shared target.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        fmt = "mmcif"
    elif suffix in (".pdb", ".ent"):
        fmt = "pdb"
    else:
        raise DiversityError(
            f"{path}: unrecognized structure format {suffix!r}; expected "
            f".cif/.mmcif or .pdb"
        )
    try:
        structure = tmtools.io.get_structure(p, format=fmt)
        model = next(iter(structure))
        chain = model[_BINDER_CHAIN_ID]
        coords, seq = tmtools.io.get_residue_data(chain)
    except DiversityError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parse/shape failure is "unusable"
        raise DiversityError(
            f"{path}: could not read binder chain {_BINDER_CHAIN_ID!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if len(seq) < 3:
        raise DiversityError(
            f"{path}: binder chain {_BINDER_CHAIN_ID!r} has only {len(seq)} "
            f"residue(s); too short to align"
        )
    return coords, seq


@lru_cache(maxsize=1 << 16)
def _structural_identity_ordered(a: str, b: str) -> float:
    """TM-score for an already-ordered pair of structure paths."""
    a_coords, a_seq = _load_binder_backbone(a)
    b_coords, b_seq = _load_binder_backbone(b)
    result = tmtools.tm_align(a_coords, b_coords, a_seq, b_seq)
    # Normalized by the shorter chain, mirroring identity()'s convention: a
    # structure that is a sub-fold of a longer one reads as structurally
    # identical rather than diluted by the length difference.
    shorter_is_first = len(a_seq) <= len(b_seq)
    return float(result.tm_norm_chain1 if shorter_is_first else result.tm_norm_chain2)


def structural_identity(path_a: str | Path, path_b: str | Path) -> float:
    """TM-score in [0, 1] between the binder chains of two structures.

    Requires `tmtools`; raises DiversityError if it is not installed or
    either structure cannot be read. Symmetric by construction (the pair is
    canonicalized before the cache lookup), like `identity()`.
    """
    if tmtools is None:
        raise DiversityError(_structure_unavailable_message())
    a, b = str(path_a), str(path_b)
    if a == b:
        return 1.0
    return (
        _structural_identity_ordered(a, b)
        if a <= b
        else _structural_identity_ordered(b, a)
    )


@dataclass(frozen=True)
class StructuralClusterResult:
    """Outcome of merging sequence clusters by structural similarity."""

    fold_ids: list[int]
    computed: bool
    n_structures: int
    n_total: int
    n_failed: int
    reason: str


def fold_cluster(
    seq_cluster_ids: Sequence[int],
    structure_paths: Sequence[str | None],
    threshold: float,
) -> StructuralClusterResult:
    """Merge sequence clusters whose representative structures fold alike.

    This composes with sequence clustering rather than replacing it: a design
    already represented by its sequence cluster is not re-examined on its own,
    only one representative per sequence cluster (the first member, in input
    order, with a usable structure) is compared against the representatives
    of OTHER sequence clusters. Two sequence clusters merge into one fold
    group when that pair's TM-score is >= `threshold`.

    Degrades honestly: if `tmtools` is not installed, or fewer than two
    sequence clusters have a usable structure, nothing can be measured, so
    `computed` is False and `fold_ids` is returned identical to
    `seq_cluster_ids` -- composing with a no-op rather than guessing.
    """
    threshold = _check_threshold(threshold, "fold_cluster(threshold)")
    n = len(seq_cluster_ids)
    if len(structure_paths) != n:
        raise DiversityError(
            f"fold_cluster: {n} seq_cluster_ids but {len(structure_paths)} "
            f"structure_paths; they must be parallel"
        )
    fold_ids = list(seq_cluster_ids)

    if tmtools is None:
        return StructuralClusterResult(fold_ids, False, 0, n, 0, _structure_unavailable_message())

    # One representative per sequence cluster: first member in input order
    # that has a structure file which actually exists on disk.
    reps: dict[int, str] = {}
    n_structures = 0
    for cid, path in zip(seq_cluster_ids, structure_paths):
        if not path or not Path(path).exists():
            continue
        n_structures += 1
        reps.setdefault(cid, str(path))

    if len(reps) < 2:
        reason = (
            "no predicted structures available for any design"
            if n_structures == 0
            else "fewer than two sequence clusters have a predicted structure"
        )
        return StructuralClusterResult(fold_ids, False, n_structures, n, 0, reason)

    rep_cids = sorted(reps)
    parent: dict[int, int] = {cid: cid for cid in rep_cids}

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Deterministic: the lower sequence-cluster id is always the root,
            # so fold group ids do not depend on comparison order.
            parent[max(ra, rb)] = min(ra, rb)

    n_failed = 0
    for i, cid_a in enumerate(rep_cids):
        for cid_b in rep_cids[i + 1 :]:
            if find(cid_a) == find(cid_b):
                continue
            try:
                similarity = structural_identity(reps[cid_a], reps[cid_b])
            except DiversityError:
                n_failed += 1
                continue
            if similarity >= threshold:
                union(cid_a, cid_b)

    fold_ids = [find(cid) if cid in parent else cid for cid in seq_cluster_ids]
    return StructuralClusterResult(fold_ids, True, n_structures, n, n_failed, "")


@dataclass(frozen=True)
class DiversityReport:
    n_sequences: int
    n_clusters: int
    largest_cluster: int
    mean_pairwise_identity: float
    median_pairwise_identity: float
    max_pairwise_identity: float
    identity_histogram: dict[str, int]
    per_format_counts: dict[str, int]
    length_range: tuple[int, int]

    # --- structural (fold-level) diversity, alongside the sequence numbers
    # above. `structural_computed` is False whenever the number was not
    # measured (no tmtools, or fewer than two designs with a structure) --
    # the n_fold_clusters/largest_fold_cluster fields are then None rather
    # than a fabricated number, and `structural_reason` says why.
    structural_computed: bool = False
    structural_reason: str = ""
    n_structures: int = 0
    n_fold_clusters: int | None = None
    largest_fold_cluster: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["length_range"] = list(self.length_range)
        return data


def _decile_buckets() -> list[str]:
    return [
        f"{i / _N_DECILES:.1f}-{(i + 1) / _N_DECILES:.1f}"
        for i in range(_N_DECILES)
    ]


def _histogram(values: Iterable[float]) -> dict[str, int]:
    buckets = {label: 0 for label in _decile_buckets()}
    labels = list(buckets)
    for v in values:
        # 1.0 belongs in the top bucket, not in an eleventh one.
        index = min(int(v * _N_DECILES), _N_DECILES - 1)
        buckets[labels[index]] += 1
    return buckets


def report(
    seqs: Sequence[str],
    formats: Sequence[str],
    threshold: float,
    *,
    structure_paths: Sequence[str | None] | None = None,
    structural_threshold: float | None = None,
) -> DiversityReport:
    """Summarize how diverse a set of designs actually is.

    `structure_paths`, when given, must be parallel to `seqs` (use None/""
    for a design with no predicted structure); `structural_threshold` is then
    required too. Omitting `structure_paths` reports structural diversity as
    not computed, honestly, rather than guessing at it.
    """
    threshold = _check_threshold(threshold, "report(threshold)")
    if len(seqs) != len(formats):
        raise DiversityError(
            f"report: got {len(seqs)} sequences but {len(formats)} formats; "
            f"they must be parallel sequences"
        )
    if not seqs:
        raise DiversityError(
            "report: no sequences. An empty candidate set means the filter "
            "cascade rejected everything -- report that upstream rather than "
            "summarizing nothing."
        )
    for i, s in enumerate(seqs):
        _check_seq(s, f"seqs[{i}]")
    for i, f in enumerate(formats):
        if not isinstance(f, str) or not f:
            raise DiversityError(f"formats[{i}]: expected a non-empty str, got {f!r}")
    if structure_paths is not None and len(structure_paths) != len(seqs):
        raise DiversityError(
            f"report: got {len(seqs)} sequences but {len(structure_paths)} "
            f"structure_paths; they must be parallel"
        )
    if structure_paths is not None and structural_threshold is None:
        raise DiversityError(
            "report: structure_paths was given but structural_threshold "
            "was not"
        )

    ids = cluster(seqs, threshold)
    sizes: dict[int, int] = {}
    for cid in ids:
        sizes[cid] = sizes.get(cid, 0) + 1

    matrix = identity_matrix(seqs)
    upper = matrix[np.triu_indices(len(seqs), k=1)]
    # A single design has no pairs; 0.0 is reported rather than nan so the
    # report stays JSON-serializable and comparable.
    mean = float(upper.mean()) if upper.size else 0.0
    median = float(np.median(upper)) if upper.size else 0.0
    maximum = float(upper.max()) if upper.size else 0.0

    per_format: dict[str, int] = {}
    for f in formats:
        per_format[f] = per_format.get(f, 0) + 1

    lengths = [len(s) for s in seqs]

    structural_computed = False
    structural_reason = "no predicted structures were supplied to the report"
    n_structures = 0
    n_fold_clusters: int | None = None
    largest_fold_cluster: int | None = None
    if structure_paths is not None:
        fold_result = fold_cluster(ids, structure_paths, structural_threshold)
        structural_computed = fold_result.computed
        structural_reason = fold_result.reason
        n_structures = fold_result.n_structures
        if fold_result.computed:
            fold_sizes: dict[int, int] = {}
            for fid in fold_result.fold_ids:
                fold_sizes[fid] = fold_sizes.get(fid, 0) + 1
            n_fold_clusters = len(fold_sizes)
            largest_fold_cluster = max(fold_sizes.values())

    return DiversityReport(
        n_sequences=len(seqs),
        n_clusters=len(sizes),
        largest_cluster=max(sizes.values()),
        mean_pairwise_identity=mean,
        median_pairwise_identity=median,
        max_pairwise_identity=maximum,
        identity_histogram=_histogram(upper.tolist()),
        per_format_counts=per_format,
        length_range=(min(lengths), max(lengths)),
        structural_computed=structural_computed,
        structural_reason=structural_reason,
        n_structures=n_structures,
        n_fold_clusters=n_fold_clusters,
        largest_fold_cluster=largest_fold_cluster,
    )


def _record_field(rec: object, key: str, index: int) -> Any:
    if not isinstance(rec, dict):
        raise DiversityError(
            f"records[{index}]: expected a dict, got {type(rec).__name__}"
        )
    if key not in rec:
        raise DiversityError(
            f"records[{index}]: missing key {key!r}; present keys: "
            f"{sorted(rec)}"
        )
    return rec[key]


def _score_of(rec: dict, key: str, index: int) -> float:
    raw = _record_field(rec, key, index)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise DiversityError(
            f"records[{index}][{key!r}]: not numeric: {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise DiversityError(
            f"records[{index}][{key!r}]: not finite: {raw!r}. A nan score "
            f"usually means the metric was never computed for this design; "
            f"drop it in the filter stage instead of ranking it."
        )
    return value


def _validate_spec(spec: DiversitySpec) -> None:
    if not isinstance(spec, DiversitySpec):
        raise DiversityError(
            f"spec: expected a DiversitySpec from pipeline.config, got "
            f"{type(spec).__name__}"
        )
    _check_threshold(spec.cluster_identity, "spec.cluster_identity")
    if spec.max_per_cluster < 1:
        raise DiversityError(
            f"spec.max_per_cluster must be >= 1, got {spec.max_per_cluster}; "
            f"0 would select nothing"
        )
    if spec.min_formats < 0:
        raise DiversityError(
            f"spec.min_formats must be >= 0, got {spec.min_formats}"
        )
    _check_threshold(spec.structural_identity, "spec.structural_identity")
    if spec.max_per_fold_cluster < 1:
        raise DiversityError(
            f"spec.max_per_fold_cluster must be >= 1, got "
            f"{spec.max_per_fold_cluster}; 0 would select nothing"
        )


def select_diverse(
    records: Sequence[dict],
    n: int,
    *,
    score_key: str,
    seq_key: str,
    format_key: str,
    spec: DiversitySpec,
    higher_is_better: bool = True,
    structure_key: str | None = None,
) -> list[dict]:
    """Pick at most `n` records maximizing score subject to diversity.

    Phases, in order, each annotated on the returned records as
    `selection_reason`:

      top_of_cluster  best member of each cluster, strongest cluster first
      backfill        next best by score, honouring spec.max_per_cluster and
                      (when structures are available) spec.max_per_fold_cluster,
                      then a second pass with both caps relaxed
      format_quota    repairs the format guarantee, evicting the weakest
                      replaceable pick when every slot is already taken

    The format quota runs last because it is the only hard guarantee that can
    require giving up score; everything before it is a pure score maximization
    under the cluster (and fold) caps.

    `structure_key`, when given, names the field holding each record's
    predicted-structure path (None/"" for a design with none). Sequence
    clustering is unchanged either way -- `cluster_id` keeps its existing
    meaning and `top_of_cluster` still guarantees one pick per sequence
    cluster regardless of fold. The fold cap only bites during backfill, so
    it can only prevent PILING ON a fold already represented by a different
    sequence cluster, never remove the one guaranteed pick per family. When
    `structure_key` is omitted, or no fold could be measured (see
    `fold_cluster`), this degrades to exactly the prior sequence-only
    behaviour and every record's `fold_cluster_id` is None.

    Returns copies, ranked best-first. Input records are not mutated.
    """
    _validate_spec(spec)
    if not isinstance(n, int) or isinstance(n, bool):
        raise DiversityError(f"n: must be an int, got {n!r}")
    if n < 1:
        raise DiversityError(f"n: must be >= 1, got {n}")
    if not records:
        return []

    seqs: list[str] = []
    scores: list[float] = []
    formats: list[str] = []
    for i, rec in enumerate(records):
        raw_seq = _record_field(rec, seq_key, i)
        seqs.append(_check_seq(raw_seq, f"records[{i}][{seq_key!r}]"))
        scores.append(_score_of(rec, score_key, i))
        fmt = _record_field(rec, format_key, i)
        if not isinstance(fmt, str) or not fmt:
            raise DiversityError(
                f"records[{i}][{format_key!r}]: expected a non-empty format "
                f"string, got {fmt!r}"
            )
        formats.append(fmt)

    ids = cluster(seqs, spec.cluster_identity)

    if structure_key is not None:
        structure_paths = [
            rec.get(structure_key) if isinstance(rec, dict) else None
            for rec in records
        ]
        fold_result = fold_cluster(ids, structure_paths, spec.structural_identity)
    else:
        fold_result = StructuralClusterResult(list(ids), False, 0, len(records), 0, "")
    fold_ids = fold_result.fold_ids

    sign = -1.0 if higher_is_better else 1.0
    # Input position is the final tie-break, so equal scores never reorder.
    order = sorted(range(len(records)), key=lambda i: (sign * scores[i], i))

    selected: dict[int, str] = {}  # record index -> selection_reason
    per_cluster: dict[int, int] = {}
    per_fold: dict[int, int] = {}

    def take(index: int, reason: str) -> None:
        selected[index] = reason
        per_cluster[ids[index]] = per_cluster.get(ids[index], 0) + 1
        per_fold[fold_ids[index]] = per_fold.get(fold_ids[index], 0) + 1

    def drop(index: int) -> None:
        per_cluster[ids[index]] -= 1
        per_fold[fold_ids[index]] -= 1
        del selected[index]

    for i in order:
        if len(selected) >= n:
            break
        if per_cluster.get(ids[i], 0) == 0:
            take(i, "top_of_cluster")

    for respect_cap in (True, False):
        for i in order:
            if len(selected) >= n:
                break
            if i in selected:
                continue
            if respect_cap and per_cluster.get(ids[i], 0) >= spec.max_per_cluster:
                continue
            if (
                respect_cap
                and fold_result.computed
                and per_fold.get(fold_ids[i], 0) >= spec.max_per_fold_cluster
            ):
                continue
            take(i, "backfill")

    distinct_available = len(set(formats))
    required_formats = min(spec.min_formats, distinct_available, n)
    while True:
        present = {formats[i] for i in selected}
        if len(present) >= required_formats:
            break
        candidate = next(
            (i for i in order if i not in selected and formats[i] not in present),
            None,
        )
        if candidate is None:
            raise DiversityError(
                f"internal invariant: {len(present)} of {required_formats} "
                f"required formats represented but no record of a missing "
                f"format remains"
            )
        if len(selected) >= n:
            # Give up the weakest pick whose format is already covered twice;
            # it exists whenever the quota is still unmet (otherwise every
            # selected record would be a unique format and the quota, which is
            # capped at n, would already be satisfied).
            counts: dict[str, int] = {}
            for i in selected:
                counts[formats[i]] = counts.get(formats[i], 0) + 1
            evictable = next(
                (i for i in reversed(order) if i in selected and counts[formats[i]] > 1),
                None,
            )
            if evictable is None:
                raise DiversityError(
                    "internal invariant: no evictable record while the format "
                    "quota is unmet"
                )
            drop(evictable)
        take(candidate, "format_quota")

    out: list[dict] = []
    for i in order:
        if i not in selected:
            continue
        rec = dict(records[i])
        rec["cluster_id"] = ids[i]
        rec["fold_cluster_id"] = fold_ids[i] if fold_result.computed else None
        rec["selection_reason"] = selected[i]
        out.append(rec)

    if len(out) > n:
        raise DiversityError(
            f"internal invariant: selected {len(out)} records for n={n}"
        )
    return out


def render(rep: DiversityReport) -> str:
    L: list[str] = []
    L.append(f"diversity: {rep.n_sequences} sequences, {rep.n_clusters} clusters")
    L.append("")
    L.append(f"  largest cluster      {rep.largest_cluster}")
    L.append(f"  length range         {rep.length_range[0]}-{rep.length_range[1]} aa")
    L.append(
        f"  pairwise identity    mean {rep.mean_pairwise_identity:.3f}  "
        f"median {rep.median_pairwise_identity:.3f}  "
        f"max {rep.max_pairwise_identity:.3f}"
    )
    L.append("")
    L.append("  formats")
    for fmt, count in sorted(rep.per_format_counts.items()):
        L.append(f"    {fmt:<14} {count}")
    L.append("")
    L.append("  pairwise identity histogram")
    widest = max(rep.identity_histogram.values()) or 1
    for label, count in rep.identity_histogram.items():
        bar = "#" * int(round(40 * count / widest))
        L.append(f"    {label:>9}  {count:>6}  {bar}")
    L.append("")
    if rep.structural_computed:
        L.append(
            f"  fold clusters (TM-score)  {rep.n_fold_clusters}  "
            f"(largest {rep.largest_fold_cluster}, {rep.n_structures}/"
            f"{rep.n_sequences} designs had a predicted structure)"
        )
    else:
        L.append(f"  structural diversity     not computed ({rep.structural_reason})")
    return "\n".join(L)


def _read_rows(path: Path, columns: Sequence[str]) -> list[dict]:
    """Read a metrics CSV without pandas' NA coercion.

    'NA' is a valid two-residue sequence (Asn-Ala) and pd.read_csv turns it
    into NaN, which silently drops a design (TOOL_FACTS 2). csv.DictReader
    never coerces, so this stays faithful to the file.
    """
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise DiversityError(f"{path}: empty or headerless CSV")
        missing = [c for c in columns if c not in reader.fieldnames]
        if missing:
            raise DiversityError(
                f"{path}: missing column(s) {missing}; present: "
                f"{sorted(reader.fieldnames)}"
            )
        return [dict(row) for row in reader]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics_csv", type=Path)
    ap.add_argument("--seq-col", default="designed_sequence")
    # BoltzGen's own ipSAE column, which exists in the pinned release. The
    # previous default, `esmfold2_ipsae_min`, exists in no released BoltzGen
    # (docs/TOOL_FACTS.md section 2), so it was a default that named an
    # absent column on every real metrics table.
    ap.add_argument(
        "--score-col",
        default="design_ipsae_min",
        help=(
            "column to rank on; BoltzGen 0.3.2 writes design_ipsae_min "
            "(and design_iptm). Missing columns are named in the error "
            "rather than guessed at."
        ),
    )
    ap.add_argument(
        "--format-col",
        default="binder_format",
        help="column naming the binder format; defaults to a constant if absent",
    )
    defaults = DiversitySpec()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--threshold", type=float, default=defaults.cluster_identity)
    ap.add_argument("--max-per-cluster", type=int, default=defaults.max_per_cluster)
    ap.add_argument("--min-formats", type=int, default=defaults.min_formats)
    ap.add_argument(
        "--structure-col",
        default=None,
        help=(
            "column naming each design's predicted-structure path; omit to "
            "skip structural diversity (requires the optional tmtools package)"
        ),
    )
    ap.add_argument(
        "--structural-threshold", type=float, default=defaults.structural_identity
    )
    ap.add_argument(
        "--max-per-fold-cluster", type=int, default=defaults.max_per_fold_cluster
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    try:
        needed = [args.seq_col, args.score_col]
        rows = _read_rows(args.metrics_csv, needed)
        if not rows:
            raise DiversityError(f"{args.metrics_csv}: no data rows")
        for row in rows:
            row.setdefault(args.format_col, "unknown")
        spec = DiversitySpec(
            cluster_identity=args.threshold,
            max_per_cluster=args.max_per_cluster,
            min_formats=args.min_formats,
            structural_identity=args.structural_threshold,
            max_per_fold_cluster=args.max_per_fold_cluster,
        )
        picked = select_diverse(
            rows,
            args.n,
            score_key=args.score_col,
            seq_key=args.seq_col,
            format_key=args.format_col,
            spec=spec,
            structure_key=args.structure_col,
        )
        rep = report(
            [r[args.seq_col] for r in picked],
            [r[args.format_col] for r in picked],
            args.threshold,
            structure_paths=(
                [r.get(args.structure_col) for r in picked]
                if args.structure_col
                else None
            ),
            structural_threshold=(
                args.structural_threshold if args.structure_col else None
            ),
        )
    except DiversityError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {
                    "report": rep.to_dict(),
                    "selected": [
                        {
                            "sequence": r[args.seq_col],
                            "score": float(r[args.score_col]),
                            "format": r[args.format_col],
                            "cluster_id": r["cluster_id"],
                            "fold_cluster_id": r.get("fold_cluster_id"),
                            "selection_reason": r["selection_reason"],
                        }
                        for r in picked
                    ],
                },
                indent=2,
            )
        )
    else:
        print(render(rep))
        print("")
        print(f"  selected {len(picked)} of {len(rows)} (n={args.n})")
        print(
            f"    {'rank':>4}  {'score':>8}  {'cluster':>7}  {'fold':>5}  "
            f"{'format':<14} reason"
        )
        for rank, r in enumerate(picked, start=1):
            fold = r.get("fold_cluster_id")
            print(
                f"    {rank:>4}  {float(r[args.score_col]):>8.4f}  "
                f"{r['cluster_id']:>7}  {('-' if fold is None else fold):>5}  "
                f"{r[args.format_col]:<14} "
                f"{r['selection_reason']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
