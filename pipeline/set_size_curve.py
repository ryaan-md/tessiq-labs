#!/usr/bin/env python3
"""How much collection mean does a larger submitted set cost?

The organisers rank entrants by the **average score across every design in
the submitted collection**, and the best collections by that average advance
to laboratory testing. The per-target submission limit is **up to** 20
designs. Those two facts together mean 20 is a ceiling, not a quota: because
the objective is a mean, every design submitted below the collection's own
average actively lowers the rank. Padding the set to the cap is a
self-inflicted wound.

Pulling the other way, diversity of the submitted set is one of the four
marked criteria -- and a diverse set necessarily includes cluster
representatives that score worse than the top of the list. The two
objectives are in direct tension, and until this module existed the trade
was being made by accident: `pipeline/selection.py` picked a diverse set at
`n_final` and `submission/build_bundle.py` re-ran that same selection at the
competition cap, but nothing measured what the cap itself cost.

This module measures it. For each candidate set size it re-runs the
campaign's own diversity-aware selection (`pipeline/diversity.py`'s
`select_diverse`, the same function both stages use -- not a reimplementation)
and records four numbers:

    collection mean      the objective the organisers rank on
    lowest included      the design that is dragging that mean down
    sequence clusters    distinct sequence families represented
    fold clusters        distinct folds represented (needs `tmtools`)

and then states the trade as a single figure: **how much collection mean is
given up per additional distinct cluster included**. That number is what the
choice of set size actually rests on.

What this module does NOT do is pick the number. It produces the curve, the
cost figure, and a recommendation; the operating point is a decision above
this code, and the chosen value is passed to
`submission/build_bundle.py --competition-cap` with its reason recorded
alongside it (`--set-size-reason`). There is deliberately no new set-size
constant here to drift out of step with that one.

Usage:
    python3 pipeline/set_size_curve.py <scored/records.jsonl | designs.csv> \
        --out-dir out/pdl1_demo/set_size_curve

    # real campaign: reuse the campaign's own recorded diversity parameters,
    # and resolve structure paths against the directory they really live in
    python3 pipeline/set_size_curve.py out/pdl1_demo/scored/records.jsonl \
        --diversity-spec out/pdl1_demo/funnel.json \
        --structure-root out/pdl1_demo/structures \
        --out-dir out/pdl1_demo/set_size_curve

Inputs it accepts, so it runs unchanged on whatever a campaign has produced:

  * a scoring-stage `records.jsonl` (one JSON object per line), which is what
    exists before selection has run, and
  * a selection-stage deliverable CSV (`<campaign>_top50.csv` / `designs.csv`),
    which is what exists after.

Both are read for the same four fields (sequence, binder format, score,
structure path) under either file's column names. The candidate pool is
whatever the input file holds: this module does not re-apply the filter
cascade, because the question it answers ("of the designs we would submit,
how many should we submit?") is downstream of filtering. Pass `--min-score`
to apply a confidence floor to the pool explicitly.

Each row of the curve re-runs the whole selection at that size rather than
adding one design to the row above, because that is what the pipeline
itself would do at that size. One consequence is worth knowing before
reading the table: the collection mean is NOT guaranteed to fall
monotonically. A cluster or format quota that forces a weak pick into a
small set can be satisfied by a stronger design in a larger one, so a
larger set occasionally scores better on both objectives at once. The
renderer calls that out wherever it happens rather than smoothing it away.

Cost: the first set size pays for the pairwise sequence (and structural)
comparisons; every later size reuses them, because `diversity.identity` and
`diversity.structural_identity` are both memoised on the pair. Sweeping 5..20
therefore costs roughly one clustering pass, not sixteen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DiversitySpec, FilterSpec  # noqa: E402
from diversity import (  # noqa: E402
    DiversityError,
    cluster as cluster_sequences,
    fold_cluster,
    select_diverse,
)

# The right-hand end of the curve: the largest set the submission might
# actually carry, so the sweep covers the whole range the decision is made
# over. This is the *size being studied*, not a chosen set size -- the chosen
# size is `submission/build_bundle.py --competition-cap`, which this module
# deliberately does not duplicate.
#
# It was 20 while that was the organisers' per-target limit. The current
# round states no per-team cap and the submitted set defaults to 50
# (`submission/validate_submission.DEFAULT_SUBMITTED_SET_SIZE`), so a sweep
# that stopped at 20 would stop short of the sizes now on the table.
# `tests/test_set_size_curve.py` holds the two numbers together.
DEFAULT_MAX_SIZE = 50
DEFAULT_MIN_SIZE = 5

# The confidence floor the recommendation rule is written against: the same
# ipSAE gate `pipeline/selection.py`'s cascade applies. Taken from the one
# place it is already defined rather than restated as a literal here.
#
# The attribution tracks the value instead of being hard-coded: 0.61 is the
# published Overath 2025 / Adaptyv protein-qc cutoff, and the shipped default
# is no longer that number -- it is refit on the EGFR ground-truth
# benchmark's train half. Citing Overath next to a value Overath never
# published would be a false citation in generated output.
DEFAULT_CONFIDENCE_FLOOR = FilterSpec().ipsae_min
DEFAULT_FLOOR_SOURCE = "pipeline/config.py FilterSpec.ipsae_min (" + (
    "Overath 2025 / Adaptyv protein-qc"
    if DEFAULT_CONFIDENCE_FLOOR == 0.61
    else "refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md"
) + ")"

# Candidate score columns, best first. `ipsae_consensus` is the conservative
# two-predictor agreement figure and is what `pipeline/selection.py` ranks on;
# `ipsae_min` is the headline held-out score and the fallback when consensus
# was never computed (see selection.DesignRecord.ipsae_consensus).
SCORE_COLUMNS = ("ipsae_consensus", "ipsae_min")
SEQUENCE_COLUMNS = ("sequence",)
FORMAT_COLUMNS = ("binder_format",)
# records.jsonl calls it `structure_path`; the deliverable CSV calls the same
# thing `structure_file`.
STRUCTURE_COLUMNS = ("structure_path", "structure_file")

# Validated two-hue categorical palette (blue, orange), light and dark steps.
# Checked with the data-viz validator: all-pairs CVD and normal-vision
# separation pass in both modes, both hues clear 3:1 against their surface.
_PALETTE = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e4e3df",
        "series": ("#2a78d6", "#eb6834"),
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "muted": "#c3c2b7",
        "grid": "#333330",
        "series": ("#3987e5", "#d95926"),
    },
}


class CurveError(ValueError):
    """A problem that makes the curve meaningless rather than merely smaller."""


@dataclass(frozen=True)
class PoolInfo:
    """Where the candidate pool came from and what was dropped on the way in."""

    source: str
    n_rows_read: int
    n_pool: int
    score_column: str
    dropped_no_score: int
    dropped_below_min_score: int
    min_score_floor: float | None
    n_structures_resolved: int
    n_structures_unresolved: int
    structure_root: str | None


@dataclass(frozen=True)
class CurvePoint:
    """One set size, and what a collection of that size looks like."""

    set_size: int
    n_selected: int
    collection_mean: float
    lowest_included: float
    highest_included: float
    n_seq_clusters: int
    n_fold_clusters: int | None
    n_formats: int


@dataclass(frozen=True)
class TradeStep:
    """The marginal cost of growing the set by one design."""

    from_size: int
    to_size: int
    delta_mean: float
    delta_seq_clusters: int
    delta_fold_clusters: int | None
    # None when this step added no cluster: the mean was paid for nothing in
    # diversity terms, which is a different statement from "paid a little".
    mean_per_seq_cluster: float | None
    mean_per_fold_cluster: float | None


@dataclass(frozen=True)
class Trade:
    """The headline answer: collection mean given up per distinct cluster."""

    steps: list[TradeStep]
    # End to end over the swept range.
    first_size: int
    last_size: int
    mean_given_up: float
    seq_clusters_gained: int
    fold_clusters_gained: int | None
    mean_per_seq_cluster: float | None
    mean_per_fold_cluster: float | None
    # Least-squares slope of collection mean on cluster count, as a
    # robustness check on the endpoint figure above.
    ols_mean_per_seq_cluster: float | None
    # Sizes whose extra design bought no additional sequence cluster.
    sizes_buying_no_cluster: list[int]
    mean_lost_on_those_sizes: float
    # Smallest swept size at which no larger swept size adds a cluster, i.e.
    # the diversity-optimal end of the range: past it, a bigger set is pure
    # mean loss on both objectives.
    saturation_size: int | None
    fold_saturation_size: int | None


@dataclass(frozen=True)
class CurveResult:
    pool: PoolInfo
    spec: dict[str, Any]
    spec_source: str
    fold_computed: bool
    fold_reason: str
    n_pool_seq_clusters: int
    n_pool_fold_clusters: int | None
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR
    floor_source: str = DEFAULT_FLOOR_SOURCE
    points: list[CurvePoint] = field(default_factory=list)
    trade: Trade | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool": asdict(self.pool),
            "diversity_spec": dict(self.spec),
            "diversity_spec_source": self.spec_source,
            "confidence_floor": self.confidence_floor,
            "confidence_floor_source": self.floor_source,
            "fold_clusters_computed": self.fold_computed,
            "fold_clusters_reason": self.fold_reason,
            "pool_seq_clusters": self.n_pool_seq_clusters,
            "pool_fold_clusters": self.n_pool_fold_clusters,
            "points": [asdict(p) for p in self.points],
            "trade": None if self.trade is None else asdict(self.trade),
            "recommendation": recommendation(self),
        }


# --- reading the pool --------------------------------------------------------


def _first_present(row: dict[str, Any], names: Iterable[str]) -> str | None:
    for name in names:
        if name in row:
            return name
    return None


def _as_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a scoring-stage JSONL or a selection-stage CSV into plain dicts."""
    if not path.is_file():
        raise CurveError(f"not a file: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows: list[dict[str, Any]] = []
        for i, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CurveError(f"{path}:{i}: not valid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise CurveError(f"{path}:{i}: expected a JSON object per line")
            rows.append(obj)
        return rows
    if suffix == ".csv":
        # keep_default_na has no equivalent here on purpose: csv.DictReader
        # returns strings, so the sequence 'NA' (Asn-Ala) survives as itself
        # rather than becoming a float nan the way pd.read_csv would make it.
        with path.open(newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    raise CurveError(
        f"{path}: unrecognized extension {suffix!r}; expected .jsonl (a "
        f"scoring-stage records file) or .csv (a selection-stage deliverable)"
    )


def _resolve_structure(raw: Any, structure_root: Path | None) -> str | None:
    """Locate a recorded structure path, allowing for a moved campaign tree.

    Records carry the path the scoring stage wrote (`out/<campaign>/structures/
    <id>.cif`), which is relative to the repo the campaign ran in. When the
    campaign directory has since been copied elsewhere, that relative path no
    longer resolves, so `--structure-root` re-points the lookup at the
    directory the structures actually live in now. Returns None when no file
    exists either way -- a missing structure degrades to "fold not measured
    for this design", never to a guess.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    as_given = Path(raw)
    if as_given.is_file():
        return str(as_given)
    if structure_root is not None:
        candidate = structure_root / as_given.name
        if candidate.is_file():
            return str(candidate)
    return None


def load_pool(
    path: Path,
    *,
    score_column: str | None = None,
    structure_root: Path | None = None,
    min_score: float | None = None,
) -> tuple[list[dict[str, Any]], PoolInfo]:
    """Normalize an input file into the records `select_diverse` wants.

    The returned rows carry exactly four keys -- `sequence`, `format`,
    `score`, `structure` -- plus `design_id` for labelling. Rows without a
    usable score are dropped and counted: a design whose score was never
    computed cannot be ranked, and ranking it as zero would invent a figure.
    """
    rows = read_rows(path)
    if not rows:
        raise CurveError(f"{path}: no records")

    first = rows[0]
    seq_col = _first_present(first, SEQUENCE_COLUMNS)
    fmt_col = _first_present(first, FORMAT_COLUMNS)
    if seq_col is None or fmt_col is None:
        raise CurveError(
            f"{path}: records need a {SEQUENCE_COLUMNS[0]!r} and a "
            f"{FORMAT_COLUMNS[0]!r} column; found {sorted(first)}"
        )
    struct_col = _first_present(first, STRUCTURE_COLUMNS)

    if score_column is not None:
        if score_column not in first:
            raise CurveError(
                f"{path}: no column {score_column!r}; found {sorted(first)}"
            )
        chosen_score = score_column
    else:
        usable = [
            col
            for col in SCORE_COLUMNS
            if col in first and all(_as_float(r.get(col)) is not None for r in rows)
        ]
        chosen_score = usable[0] if usable else None
        if chosen_score is None:
            # No column is complete; fall back to the best-ranked one that is
            # present at all and let the per-row drop below report the holes.
            present = [col for col in SCORE_COLUMNS if col in first]
            if not present:
                raise CurveError(
                    f"{path}: no score column (looked for "
                    f"{', '.join(SCORE_COLUMNS)}); found {sorted(first)}"
                )
            chosen_score = present[0]

    pool: list[dict[str, Any]] = []
    dropped_no_score = 0
    dropped_below_floor = 0
    resolved = 0
    unresolved = 0
    for row in rows:
        sequence = row.get(seq_col)
        fmt = row.get(fmt_col)
        score = _as_float(row.get(chosen_score))
        if not isinstance(sequence, str) or not sequence.strip():
            dropped_no_score += 1
            continue
        if not isinstance(fmt, str) or not fmt.strip():
            dropped_no_score += 1
            continue
        if score is None:
            dropped_no_score += 1
            continue
        if min_score is not None and score < min_score:
            dropped_below_floor += 1
            continue
        structure = (
            _resolve_structure(row.get(struct_col), structure_root)
            if struct_col
            else None
        )
        if structure is None:
            unresolved += 1
        else:
            resolved += 1
        pool.append(
            {
                "design_id": str(row.get("design_id", "")),
                "sequence": sequence.strip(),
                "format": fmt.strip(),
                "score": score,
                "structure": structure,
            }
        )

    if not pool:
        raise CurveError(
            f"{path}: every record was dropped ({dropped_no_score} without a "
            f"usable score or sequence, {dropped_below_floor} below "
            f"--min-score); there is no pool to draw a curve over"
        )

    info = PoolInfo(
        source=str(path),
        n_rows_read=len(rows),
        n_pool=len(pool),
        score_column=chosen_score,
        dropped_no_score=dropped_no_score,
        dropped_below_min_score=dropped_below_floor,
        min_score_floor=min_score,
        n_structures_resolved=resolved,
        n_structures_unresolved=unresolved,
        structure_root=None if structure_root is None else str(structure_root),
    )
    return pool, info


def load_spec(path: Path | None) -> tuple[DiversitySpec, dict[str, Any], str]:
    """Reuse the campaign's own recorded diversity parameters when available.

    `pipeline/selection.py::write_json` records the spec a campaign actually
    ran with under `funnel.json`'s `diversity_spec`, so a curve drawn for that
    campaign clusters exactly the way the campaign did. With no file, the
    documented defaults are used and said to be defaults -- the two can differ,
    and a curve drawn under different clustering parameters than the run it is
    advising would be answering a slightly different question.
    """
    if path is None:
        spec = DiversitySpec()
        return spec, dict(vars(spec)), "pipeline/config.py DiversitySpec defaults"
    if not path.is_file():
        raise CurveError(f"--diversity-spec: not a file: {path}")
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CurveError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise CurveError(f"{path}: expected a JSON object")
    # Accept either a funnel.json (spec nested under `diversity_spec`) or a
    # bare spec object, so this works against both what the pipeline writes
    # and a hand-written override.
    nested = raw.get("diversity_spec")
    if not isinstance(nested, dict) and "funnel" in raw:
        # A funnel.json written before pipeline/selection.py recorded the
        # spec. Guessing the parameters that run used would silently draw the
        # curve under different clustering than the campaign it is advising.
        raise CurveError(
            f"{path} is a funnel.json with no recorded `diversity_spec` (an "
            f"older run). Omit --diversity-spec to sweep under "
            f"pipeline/config.py's documented defaults, or point it at the "
            f"funnel.json of a run that recorded its own parameters -- this "
            f"module will not guess what clustering that campaign used."
        )
    payload = nested if isinstance(nested, dict) else raw
    try:
        spec = DiversitySpec(**payload)
    except TypeError as exc:
        raise CurveError(f"{path}: malformed diversity spec: {exc}") from exc
    return spec, dict(vars(spec)), f"{path} (recorded by the campaign)"


# --- the curve ---------------------------------------------------------------


def sweep_sizes(n_pool: int, min_size: int, max_size: int) -> list[int]:
    """Set sizes to evaluate, clamped to what the pool can actually fill."""
    if min_size < 1:
        raise CurveError(f"--min-size must be >= 1, got {min_size}")
    if max_size < min_size:
        raise CurveError(
            f"--max-size ({max_size}) is below --min-size ({min_size})"
        )
    if n_pool < min_size:
        raise CurveError(
            f"the candidate pool has {n_pool} design(s), fewer than "
            f"--min-size ({min_size}); a set-size curve over sizes the pool "
            f"cannot fill would be flat by construction rather than "
            f"informative. Lower --min-size, or run this against a larger "
            f"scored pool."
        )
    return list(range(min_size, min(max_size, n_pool) + 1))


def build_curve(
    pool: Sequence[dict[str, Any]],
    spec: DiversitySpec,
    sizes: Sequence[int],
) -> tuple[list[CurvePoint], bool, str, int, int | None]:
    """Evaluate the real selection at each set size.

    Returns the points plus the pool-level fold-clustering outcome, which is
    computed once over the whole pool so that fold ids -- and therefore the
    fold-cluster counts along the curve -- are comparable between sizes.
    """
    structures = [r.get("structure") for r in pool]
    sequences = [r["sequence"] for r in pool]
    pool_seq_ids = cluster_sequences(sequences, spec.cluster_identity)
    fold_result = fold_cluster(pool_seq_ids, structures, spec.structural_identity)
    n_pool_seq_clusters = len(set(pool_seq_ids))
    n_pool_fold_clusters = (
        len(set(fold_result.fold_ids)) if fold_result.computed else None
    )

    points: list[CurvePoint] = []
    for n in sizes:
        picked = select_diverse(
            list(pool),
            n,
            score_key="score",
            seq_key="sequence",
            format_key="format",
            spec=spec,
            higher_is_better=True,
            structure_key="structure",
        )
        if not picked:
            raise CurveError(f"selection returned nothing at set size {n}")
        scores = [float(r["score"]) for r in picked]
        fold_ids = [r.get("fold_cluster_id") for r in picked]
        points.append(
            CurvePoint(
                set_size=n,
                n_selected=len(picked),
                collection_mean=sum(scores) / len(scores),
                lowest_included=min(scores),
                highest_included=max(scores),
                n_seq_clusters=len({r["cluster_id"] for r in picked}),
                n_fold_clusters=(
                    len(set(fold_ids)) if fold_result.computed else None
                ),
                n_formats=len({r["format"] for r in picked}),
            )
        )
    return (
        points,
        fold_result.computed,
        fold_result.reason,
        n_pool_seq_clusters,
        n_pool_fold_clusters,
    )


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Least-squares slope of y on x, or None when x does not vary."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def _saturation_size(pairs: Sequence[tuple[int, int]]) -> int | None:
    """Smallest size whose cluster count already equals the range's maximum."""
    if not pairs:
        return None
    best = max(count for _, count in pairs)
    for size, count in pairs:
        if count >= best:
            return size
    return None


def quantify_trade(points: Sequence[CurvePoint]) -> Trade | None:
    """State the trade as collection mean given up per additional cluster.

    Sign convention, everywhere in this module: a POSITIVE cost means mean
    score was given up to gain clusters. `delta_mean` keeps its natural sign
    (negative when the mean fell), so the two are never confused.
    """
    if len(points) < 2:
        return None

    steps: list[TradeStep] = []
    no_cluster_sizes: list[int] = []
    mean_lost_for_nothing = 0.0
    for a, b in zip(points, points[1:]):
        d_mean = b.collection_mean - a.collection_mean
        d_seq = b.n_seq_clusters - a.n_seq_clusters
        d_fold = (
            None
            if a.n_fold_clusters is None or b.n_fold_clusters is None
            else b.n_fold_clusters - a.n_fold_clusters
        )
        if d_seq <= 0:
            no_cluster_sizes.append(b.set_size)
            mean_lost_for_nothing += max(0.0, -d_mean)
        steps.append(
            TradeStep(
                from_size=a.set_size,
                to_size=b.set_size,
                delta_mean=d_mean,
                delta_seq_clusters=d_seq,
                delta_fold_clusters=d_fold,
                mean_per_seq_cluster=(-d_mean / d_seq) if d_seq > 0 else None,
                mean_per_fold_cluster=(
                    (-d_mean / d_fold) if d_fold is not None and d_fold > 0 else None
                ),
            )
        )

    first, last = points[0], points[-1]
    seq_gained = last.n_seq_clusters - first.n_seq_clusters
    fold_gained = (
        None
        if first.n_fold_clusters is None or last.n_fold_clusters is None
        else last.n_fold_clusters - first.n_fold_clusters
    )
    mean_given_up = first.collection_mean - last.collection_mean

    varying = [
        (float(p.n_seq_clusters), p.collection_mean)
        for p in points
    ]
    slope = _ols_slope([x for x, _ in varying], [y for _, y in varying])

    saturation = _saturation_size([(p.set_size, p.n_seq_clusters) for p in points])
    fold_saturation = _saturation_size(
        [
            (p.set_size, p.n_fold_clusters)
            for p in points
            if p.n_fold_clusters is not None
        ]
    )

    return Trade(
        steps=steps,
        first_size=first.set_size,
        last_size=last.set_size,
        mean_given_up=mean_given_up,
        seq_clusters_gained=seq_gained,
        fold_clusters_gained=fold_gained,
        mean_per_seq_cluster=(mean_given_up / seq_gained) if seq_gained > 0 else None,
        mean_per_fold_cluster=(
            (mean_given_up / fold_gained)
            if fold_gained is not None and fold_gained > 0
            else None
        ),
        ols_mean_per_seq_cluster=None if slope is None else -slope,
        sizes_buying_no_cluster=no_cluster_sizes,
        mean_lost_on_those_sizes=mean_lost_for_nothing,
        saturation_size=saturation,
        fold_saturation_size=fold_saturation,
    )


RECOMMENDATION_RULE = (
    "the largest swept set size that clears BOTH upper bounds. The first is "
    "the confidence floor: every design in the set must score above it, "
    "because a design below the floor is not merely below the collection's "
    "own average -- it is below the project's own evidence gate for "
    "'probably a real interface', so submitting it lowers the mean the "
    "organisers rank on while adding a cluster representative nobody should "
    "believe in. The second is diversity saturation: past the size at which "
    "cluster coverage stops rising, an extra design adds no diversity credit "
    "at all and only costs mean. Whichever bound bites first is the "
    "recommendation."
)


def recommendation(result: CurveResult) -> dict[str, Any]:
    """A recommendation and its reason -- not a decision.

    Deliberately mechanical, and stated, so it can be argued with. Both
    bounds it applies are places where the two objectives AGREE that a
    bigger set is worse -- below the confidence floor a design costs mean
    and contributes a representative the project's own evidence does not
    support; past saturation it costs mean and adds no cluster at all.
    Everything inside those bounds is the genuine trade, which is reported
    as a price rather than resolved here: how much diversity credit is worth
    against mean rank is a decision above this module.
    """
    trade = result.trade
    base: dict[str, Any] = {
        "rule": RECOMMENDATION_RULE,
        "confidence_floor": result.confidence_floor,
        "confidence_floor_source": result.floor_source,
        "decision_owner": (
            "the operating point is a held decision above this module; pass "
            "the chosen value to submission/build_bundle.py --competition-cap "
            "with --set-size-reason"
        ),
    }
    if trade is None or not result.points:
        return base | {
            "recommended_set_size": None,
            "reason": "too few swept sizes to recommend one",
        }

    floor = result.confidence_floor
    clearing = [p for p in result.points if p.lowest_included >= floor]
    smallest, largest = result.points[0], result.points[-1]

    if clearing:
        floor_bound = clearing[-1].set_size
        saturation = trade.saturation_size
        chosen = (
            min(floor_bound, saturation) if saturation is not None else floor_bound
        )
        point = next(p for p in result.points if p.set_size == chosen)
        if saturation is not None and saturation < floor_bound:
            # Diversity saturation bites first: every size above it costs
            # mean for no cluster, floor or no floor.
            reason = (
                f"cluster coverage stops rising at {saturation} "
                f"({point.n_seq_clusters} sequence clusters, collection mean "
                f"{point.collection_mean:.4f}), so the {floor_bound} designs "
                f"that clear the {floor:g} confidence floor are more than the "
                f"set needs: sizes {saturation + 1}-{floor_bound} add no "
                f"cluster and only cost mean"
            )
        else:
            reason = (
                f"every design in a set of {point.set_size} clears the "
                f"{floor:g} confidence floor (lowest included "
                f"{point.lowest_included:.4f}), collection mean "
                f"{point.collection_mean:.4f}"
            )
            first_breach = next(
                (p.set_size for p in result.points if p.lowest_included < floor),
                None,
            )
            if first_breach is not None:
                breach = next(
                    p for p in result.points if p.set_size == first_breach
                )
                reason += (
                    f"; at {first_breach} the set first admits a design below "
                    f"the floor ({breach.lowest_included:.4f}) and the mean "
                    f"falls to {breach.collection_mean:.4f}"
                )
            else:
                reason += (
                    "; the floor is never breached, and cluster coverage is "
                    "still rising at the largest size swept"
                )
    elif trade.saturation_size is not None:
        point = next(
            p for p in result.points if p.set_size == trade.saturation_size
        )
        reason = (
            f"no swept set size keeps every member above the {floor:g} "
            f"confidence floor (even a set of {smallest.set_size} includes "
            f"{smallest.lowest_included:.4f}), so the floor rule cannot pick "
            f"a size; falling back to diversity saturation at "
            f"{point.set_size}"
        )
    else:
        point = smallest
        reason = (
            f"no swept set size clears the {floor:g} confidence floor and no "
            f"size saturates cluster coverage; the smallest swept size is "
            f"reported as the mean-optimal end of the range"
        )

    cost = _cost_between(point, largest)
    return base | {
        "recommended_set_size": point.set_size,
        "reason": reason,
        "collection_mean_at_recommendation": point.collection_mean,
        "lowest_included_at_recommendation": point.lowest_included,
        "seq_clusters_at_recommendation": point.n_seq_clusters,
        "fold_clusters_at_recommendation": point.n_fold_clusters,
        "mean_optimal_size": smallest.set_size,
        "mean_at_mean_optimal_size": smallest.collection_mean,
        "diversity_saturation_seq_clusters": trade.saturation_size,
        "diversity_saturation_fold_clusters": trade.fold_saturation_size,
        "mean_per_seq_cluster_over_swept_range": trade.mean_per_seq_cluster,
        "cost_of_filling_the_cap": cost,
    }


def _cost_between(a: CurvePoint, b: CurvePoint) -> dict[str, Any]:
    """What growing the set from `a` to `b` costs, and what it buys."""
    mean_given_up = a.collection_mean - b.collection_mean
    seq_gained = b.n_seq_clusters - a.n_seq_clusters
    fold_gained = (
        None
        if a.n_fold_clusters is None or b.n_fold_clusters is None
        else b.n_fold_clusters - a.n_fold_clusters
    )
    return {
        "from_size": a.set_size,
        "to_size": b.set_size,
        "mean_given_up": mean_given_up,
        "seq_clusters_gained": seq_gained,
        "fold_clusters_gained": fold_gained,
        "mean_per_seq_cluster": (
            (mean_given_up / seq_gained) if seq_gained > 0 else None
        ),
        "mean_per_fold_cluster": (
            (mean_given_up / fold_gained)
            if fold_gained is not None and fold_gained > 0
            else None
        ),
    }


# --- rendering ---------------------------------------------------------------


def _fmt(value: float | None, places: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def render_table(result: CurveResult) -> str:
    """The curve as a markdown table."""
    fold_header = "fold clusters" if result.fold_computed else "fold clusters*"
    floor = result.confidence_floor
    lines = [
        f"| set size | designs | collection mean | lowest included | "
        f"all above {floor:g} | sequence clusters | {fold_header} | formats |",
        "|---:|---:|---:|---:|:--:|---:|---:|---:|",
    ]
    for p in result.points:
        lines.append(
            f"| {p.set_size} | {p.n_selected} | {p.collection_mean:.4f} | "
            f"{p.lowest_included:.4f} | "
            f"{'yes' if p.lowest_included >= floor else 'no'} | "
            f"{p.n_seq_clusters} | "
            f"{'n/a' if p.n_fold_clusters is None else p.n_fold_clusters} | "
            f"{p.n_formats} |"
        )
    if not result.fold_computed:
        lines.append("")
        lines.append(f"\\* fold clusters not computed: {result.fold_reason}")
    return "\n".join(lines)


def render_trade_table(trade: Trade | None) -> str:
    if trade is None:
        return "Not enough swept sizes to state a marginal cost."
    folds = any(s.delta_fold_clusters is not None for s in trade.steps)
    header = (
        "| step | delta collection mean | delta seq clusters | "
        "mean per added seq cluster |"
    )
    rule = "|---|---:|---:|---:|"
    if folds:
        header += " delta fold clusters | mean per added fold cluster |"
        rule += "---:|---:|"
    lines = [header, rule]
    for s in trade.steps:
        seq_cost = (
            "-- (none gained)"
            if s.mean_per_seq_cluster is None
            else f"{s.mean_per_seq_cluster:.4f}"
        )
        row = (
            f"| {s.from_size} -> {s.to_size} | {s.delta_mean:+.4f} | "
            f"{s.delta_seq_clusters:+d} | {seq_cost} |"
        )
        if folds:
            d_fold = s.delta_fold_clusters
            fold_cost = (
                "-- (none gained)"
                if s.mean_per_fold_cluster is None
                else f"{s.mean_per_fold_cluster:.4f}"
            )
            row += (
                f" {'n/a' if d_fold is None else f'{d_fold:+d}'} | "
                f"{fold_cost} |"
            )
        lines.append(row)
    return "\n".join(lines)


def render_markdown(result: CurveResult) -> str:
    """The whole analysis as one readable document."""
    pool = result.pool
    trade = result.trade
    rec = recommendation(result)
    L: list[str] = []
    L.append("# Submitted-set size curve")
    L.append("")
    L.append(
        "The organisers rank entrants by the mean score across every design "
        "in the submitted collection, and the per-target limit is **up to** "
        "20 designs. Because the objective is a mean, every design below the "
        "collection's own average lowers the rank -- while set diversity is "
        "separately one of the four marked criteria, and a diverse set "
        "necessarily includes weaker cluster representatives. This table is "
        "that trade, measured."
    )
    L.append("")
    L.append("## Candidate pool")
    L.append("")
    L.append(f"- source: `{pool.source}`")
    L.append(
        f"- {pool.n_pool} of {pool.n_rows_read} records usable "
        f"(score column `{pool.score_column}`)"
    )
    if pool.dropped_no_score:
        L.append(
            f"- {pool.dropped_no_score} dropped with no usable score or "
            f"sequence (a design whose score was never computed cannot be "
            f"ranked, and scoring it as zero would invent a figure)"
        )
    if pool.min_score_floor is not None:
        L.append(
            f"- {pool.dropped_below_min_score} dropped below the "
            f"`--min-score` floor of {pool.min_score_floor}"
        )
    L.append(
        f"- {pool.n_structures_resolved} of {pool.n_pool} designs have a "
        f"predicted structure on disk"
        + (
            f" (resolved against `{pool.structure_root}`)"
            if pool.structure_root
            else ""
        )
    )
    L.append(f"- clustering parameters: {result.spec_source}")
    L.append(
        f"- confidence floor: {result.confidence_floor:g} "
        f"({result.floor_source})"
    )
    L.append(
        f"- pool-wide: {result.n_pool_seq_clusters} sequence clusters, "
        + (
            f"{result.n_pool_fold_clusters} fold clusters"
            if result.n_pool_fold_clusters is not None
            else "fold clusters not computed"
        )
    )
    L.append("")
    if result.n_pool_seq_clusters >= 0.9 * pool.n_pool:
        L.append(
            f"**Read the two cluster columns carefully for this pool.** "
            f"Sequence clustering at "
            f"{float(result.spec.get('cluster_identity', 0)):.0%} identity "
            f"merges almost nothing here -- {result.n_pool_seq_clusters} "
            f"clusters over {pool.n_pool} designs -- so the sequence-cluster "
            f"column tracks set size roughly 1:1 and carries little "
            f"information about redundancy. "
            + (
                f"The fold-cluster column ({result.n_pool_fold_clusters} fold "
                f"groups over the same {pool.n_pool} designs) is the "
                f"informative diversity measure for this pool: designs that "
                f"differ in sequence can still be one fold wearing several "
                f"sequences."
                if result.n_pool_fold_clusters is not None
                else "Fold clusters were not computed, so no fold-level "
                "redundancy measure is available to correct that picture."
            )
        )
        L.append("")
    L.append("## The curve")
    L.append("")
    L.append(render_table(result))
    L.append("")
    if trade is not None and any(s.delta_mean > 0 for s in trade.steps):
        risers = [
            f"{s.from_size}->{s.to_size}" for s in trade.steps if s.delta_mean > 0
        ]
        L.append(
            f"The mean is not monotonic here ({', '.join(risers)} rises). "
            f"That is a property of the measurement, not an error: each row "
            f"re-runs the whole diversity-aware selection at that size "
            f"rather than adding one design to the row above, so membership "
            f"can change -- a cluster or format quota that forced a weak "
            f"pick into a smaller set can be satisfied by a stronger one in "
            f"a larger set. Where that happens, the larger set is better on "
            f"both objectives at once."
        )
        L.append("")
    L.append("## The trade")
    L.append("")
    if trade is not None:
        headline = (
            "no additional sequence cluster was gained anywhere across the "
            "swept range, so the whole mean difference bought no diversity"
            if trade.mean_per_seq_cluster is None
            else (
                f"**{trade.mean_per_seq_cluster:.4f} collection mean per "
                f"additional distinct sequence cluster**"
            )
        )
        L.append(
            f"Going from a set of {trade.first_size} to a set of "
            f"{trade.last_size} gives up {trade.mean_given_up:.4f} of "
            f"collection mean and gains {trade.seq_clusters_gained:+d} "
            f"sequence clusters: {headline}."
        )
        L.append("")
        if trade.fold_clusters_gained is not None:
            L.append(
                f"On folds rather than sequence families, the same range "
                f"gains {trade.fold_clusters_gained:+d} fold clusters, "
                f"i.e. {_fmt(trade.mean_per_fold_cluster)} collection mean "
                f"per additional distinct fold."
            )
            L.append("")
        if trade.ols_mean_per_seq_cluster is not None:
            L.append(
                f"Least squares over every point on the curve, rather than "
                f"its two endpoints, puts the same figure at "
                f"{trade.ols_mean_per_seq_cluster:.4f} per cluster."
            )
            L.append("")
        if trade.sizes_buying_no_cluster:
            L.append(
                f"Set sizes {', '.join(str(s) for s in trade.sizes_buying_no_cluster)} "
                f"bought no additional sequence cluster at all; the "
                f"{trade.mean_lost_on_those_sizes:.4f} of collection mean "
                f"those steps cost is spent for nothing on either objective."
            )
            L.append("")
        L.append(render_trade_table(trade))
        L.append("")
    else:
        L.append(render_trade_table(trade))
        L.append("")
    L.append("## Recommendation (not a decision)")
    L.append("")
    L.append(
        f"Recommended set size: **{rec['recommended_set_size']}** -- "
        f"{rec['reason']}."
    )
    L.append("")
    L.append(f"The rule, stated so it can be argued with: {RECOMMENDATION_RULE}")
    L.append("")
    L.append("The two ends of the range this sits between:")
    L.append("")
    L.append(
        f"- **mean-optimal end**: a set of {rec['mean_optimal_size']}, "
        f"collection mean {_fmt(rec['mean_at_mean_optimal_size'])} -- the "
        f"smallest size swept. (The mean is maximised by submitting one "
        f"design; the sweep starts at {rec['mean_optimal_size']} because a "
        f"collection that small forfeits the diversity criterion outright.)"
    )
    sat = rec.get("diversity_saturation_seq_clusters")
    fold_sat = rec.get("diversity_saturation_fold_clusters")
    L.append(
        f"- **diversity-optimal end**: sequence-cluster coverage saturates at "
        f"a set of {sat}"
        + (
            f", fold-cluster coverage at a set of {fold_sat}"
            if fold_sat is not None
            else ", with fold coverage not computed"
        )
        + " -- past that, an extra design adds no cluster at all."
    )
    L.append("")
    cost = rec.get("cost_of_filling_the_cap") or {}
    if cost.get("from_size") != cost.get("to_size"):
        L.append(
            f"Going from the recommended {cost.get('from_size')} to the full "
            f"{cost.get('to_size')} costs "
            f"{_fmt(cost.get('mean_given_up'))} of collection mean and buys "
            f"{cost.get('seq_clusters_gained'):+d} sequence clusters"
            + (
                f" / {cost.get('fold_clusters_gained'):+d} fold clusters"
                if cost.get("fold_clusters_gained") is not None
                else ""
            )
            + f", i.e. {_fmt(cost.get('mean_per_seq_cluster'))} per sequence "
            f"cluster"
            + (
                f" and {_fmt(cost.get('mean_per_fold_cluster'))} per fold "
                f"cluster"
                if cost.get("mean_per_fold_cluster") is not None
                else ""
            )
            + ". That is the decision in one line."
        )
        L.append("")
    owner = str(rec["decision_owner"])
    L.append(owner[:1].upper() + owner[1:] + ".")
    return "\n".join(L) + "\n"


# --- the chart ---------------------------------------------------------------


def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


@dataclass
class _Panel:
    """One plot box: its own y scale, its own series, a shared x scale."""

    title: str
    subtitle: str
    y_min: float
    y_max: float
    y_ticks: list[float]
    y_label_places: int
    series: list[tuple[str, list[float | None]]]
    # Optional horizontal reference line: (value, label).
    reference: tuple[float, str] | None = None


def _nice_count_ticks(top: int) -> tuple[int, list[float]]:
    """Integer ticks for a count axis that always starts at zero."""
    top = max(1, top)
    step = 1
    for candidate in (1, 2, 5, 10, 20, 50):
        if top / candidate <= 5:
            step = candidate
            break
    else:
        step = 100
    upper = step * math.ceil(top / step)
    ticks = [float(v) for v in range(0, upper + 1, step)]
    return upper, ticks


def render_svg(result: CurveResult) -> str:
    """The curve as a standalone, theme-aware SVG.

    Two stacked panels sharing one x axis rather than one panel with two y
    axes: scores and cluster counts are different units, and a twin-axis
    chart lets the reader "discover" whichever crossing point the axis
    scaling happened to produce.
    """
    points = result.points
    if not points:
        raise CurveError("no curve points to plot")
    sizes = [p.set_size for p in points]

    score_panel = _Panel(
        title="Collection score vs. set size",
        subtitle="ipSAE, 0-1. The mean is what the organisers rank on.",
        y_min=0.0,
        y_max=1.0,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        y_label_places=1,
        series=[
            ("collection mean", [p.collection_mean for p in points]),
            ("lowest included", [p.lowest_included for p in points]),
        ],
        reference=(
            result.confidence_floor,
            f"confidence floor {result.confidence_floor:g}",
        ),
    )

    counts: list[tuple[str, list[float | None]]] = [
        ("sequence clusters", [float(p.n_seq_clusters) for p in points])
    ]
    if result.fold_computed:
        counts.append(
            (
                "fold clusters",
                [
                    None if p.n_fold_clusters is None else float(p.n_fold_clusters)
                    for p in points
                ],
            )
        )
    top = max(
        int(v)
        for _, values in counts
        for v in values
        if v is not None
    )
    upper, count_ticks = _nice_count_ticks(top)
    count_panel = _Panel(
        title="Distinct clusters represented vs. set size",
        subtitle=(
            "Diversity credit. Flat stretches cost mean, buy nothing."
            if result.fold_computed
            else "Diversity credit. Fold clusters were not computed."
        ),
        y_min=0.0,
        y_max=float(upper),
        y_ticks=count_ticks,
        y_label_places=0,
        series=counts,
    )

    W = 880
    PAD_L, PAD_R = 62, 234
    PANEL_H = 168
    HEAD_H = 92
    PANEL_GAP = 78
    PANEL_A_TOP = HEAD_H + 26
    PANEL_B_TOP = PANEL_A_TOP + PANEL_H + PANEL_GAP
    LAST_BOTTOM = PANEL_B_TOP + PANEL_H
    # Below the last plot: x tick labels, the axis title, the provenance line.
    H = LAST_BOTTOM + 76

    plot_w = W - PAD_L - PAD_R

    def x_of(size: int) -> float:
        if len(sizes) == 1:
            return PAD_L + plot_w / 2
        span = sizes[-1] - sizes[0]
        return PAD_L + plot_w * (size - sizes[0]) / span

    out: list[str] = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" role="img" '
        f'aria-label="Submitted-set size curve: collection mean score and '
        f'distinct cluster counts against set size.">'
    )
    light, dark = _PALETTE["light"], _PALETTE["dark"]
    out.append("<style>")
    out.append(
        "svg{--surface:%s;--ink:%s;--muted:%s;--grid:%s;--s1:%s;--s2:%s;"
        "font-family:ui-sans-serif,-apple-system,'Helvetica Neue',Arial,sans-serif}"
        % (
            light["surface"],
            light["ink"],
            light["muted"],
            light["grid"],
            light["series"][0],
            light["series"][1],
        )
    )
    out.append(
        "@media (prefers-color-scheme:dark){svg{--surface:%s;--ink:%s;"
        "--muted:%s;--grid:%s;--s1:%s;--s2:%s}}"
        % (
            dark["surface"],
            dark["ink"],
            dark["muted"],
            dark["grid"],
            dark["series"][0],
            dark["series"][1],
        )
    )
    out.append(".bg{fill:var(--surface)}")
    out.append(".ink{fill:var(--ink)}")
    out.append(".muted{fill:var(--muted)}")
    out.append(".grid{stroke:var(--grid);stroke-width:1}")
    out.append(".axis{stroke:var(--muted);stroke-width:1}")
    out.append(
        ".line{fill:none;stroke-width:2;stroke-linejoin:round;"
        "stroke-linecap:round}"
    )
    out.append(".dot{stroke:var(--surface);stroke-width:2}")
    out.append(".s1{stroke:var(--s1)}.s1f{fill:var(--s1)}")
    out.append(".s2{stroke:var(--s2)}.s2f{fill:var(--s2)}")
    out.append("</style>")
    out.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    out.append(
        f'<text class="ink" x="{PAD_L}" y="30" font-size="18" '
        f'font-weight="600">Submitted-set size curve</text>'
    )
    out.append(
        f'<text class="muted" x="{PAD_L}" y="52" font-size="12">'
        f"{_svg_escape(f'{result.pool.n_pool} scored candidates, score column ')}"
        f"{_svg_escape(result.pool.score_column)}"
        f"{_svg_escape(f'. Ranking is on the collection mean; the submission cap is up to 20.')}"
        f"</text>"
    )
    trade = result.trade
    if trade is not None and trade.mean_per_seq_cluster is not None:
        out.append(
            f'<text class="muted" x="{PAD_L}" y="70" font-size="12">'
            f"{_svg_escape(f'Measured trade: {trade.mean_per_seq_cluster:.4f} collection mean given up per additional distinct sequence cluster.')}"
            f"</text>"
        )

    def draw_panel(panel: _Panel, top_y: float, show_x_labels: bool) -> None:
        bottom = top_y + PANEL_H
        out.append(
            f'<text class="ink" x="{PAD_L}" y="{top_y - 26:.0f}" '
            f'font-size="13" font-weight="600">{_svg_escape(panel.title)}</text>'
        )
        out.append(
            f'<text class="muted" x="{PAD_L}" y="{top_y - 10:.0f}" '
            f'font-size="11">{_svg_escape(panel.subtitle)}</text>'
        )

        def y_of(value: float) -> float:
            span = panel.y_max - panel.y_min or 1.0
            return bottom - PANEL_H * (value - panel.y_min) / span

        for tick in panel.y_ticks:
            y = y_of(tick)
            out.append(
                f'<line class="grid" x1="{PAD_L}" y1="{y:.1f}" '
                f'x2="{PAD_L + plot_w}" y2="{y:.1f}"/>'
            )
            out.append(
                f'<text class="muted" x="{PAD_L - 10}" y="{y + 4:.1f}" '
                f'font-size="11" text-anchor="end">'
                f"{tick:.{panel.y_label_places}f}</text>"
            )
        out.append(
            f'<line class="axis" x1="{PAD_L}" y1="{bottom:.1f}" '
            f'x2="{PAD_L + plot_w}" y2="{bottom:.1f}"/>'
        )

        if panel.reference is not None:
            value, label = panel.reference
            if panel.y_min <= value <= panel.y_max:
                ry = y_of(value)
                out.append(
                    f'<line class="axis" x1="{PAD_L}" y1="{ry:.1f}" '
                    f'x2="{PAD_L + plot_w}" y2="{ry:.1f}" '
                    f'stroke-dasharray="5 4"/>'
                )
                out.append(
                    f'<text class="muted" x="{PAD_L + plot_w - 4}" '
                    f'y="{ry - 6:.1f}" font-size="10" text-anchor="end">'
                    f"{_svg_escape(label)}</text>"
                )

        for size in sizes:
            x = x_of(size)
            out.append(
                f'<line class="axis" x1="{x:.1f}" y1="{bottom:.1f}" '
                f'x2="{x:.1f}" y2="{bottom + 4:.1f}"/>'
            )
            if show_x_labels:
                out.append(
                    f'<text class="muted" x="{x:.1f}" y="{bottom + 19:.1f}" '
                    f'font-size="11" text-anchor="middle">{size}</text>'
                )

        for slot, (name, values) in enumerate(panel.series):
            stroke = "s1" if slot == 0 else "s2"
            fill = "s1f" if slot == 0 else "s2f"
            pts = [
                (x_of(size), y_of(v))
                for size, v in zip(sizes, values)
                if v is not None
            ]
            if not pts:
                continue
            path = " ".join(
                f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}"
                for i, (x, y) in enumerate(pts)
            )
            out.append(f'<path class="line {stroke}" d="{path}"/>')
            for (x, y), (size, v) in zip(
                pts, [(s, v) for s, v in zip(sizes, values) if v is not None]
            ):
                out.append(
                    f'<circle class="dot {fill}" cx="{x:.1f}" cy="{y:.1f}" r="4">'
                    f"<title>{_svg_escape(name)}: "
                    f"{v:.{max(panel.y_label_places, 3) if panel.y_label_places else 0}f}"
                    f" at set size {size}</title></circle>"
                )
            # Direct label at the right end. Text keeps the ink token; the
            # colored dot beside it carries the series identity, so the chart
            # never depends on color alone.
            lx, ly = pts[-1]
            out.append(
                f'<circle class="{fill}" cx="{lx + 14:.1f}" cy="{ly:.1f}" r="4"/>'
            )
            out.append(
                f'<text class="ink" x="{lx + 24:.1f}" y="{ly + 4:.1f}" '
                f'font-size="11">{_svg_escape(name)}</text>'
            )

        if len(panel.series) >= 2:
            legend_x = PAD_L + plot_w - 2
            out.append(
                f'<g transform="translate({legend_x:.0f},{top_y - 14:.0f})">'
            )
            offset = 0.0
            for slot, (name, _values) in enumerate(reversed(panel.series)):
                real_slot = len(panel.series) - 1 - slot
                fill = "s1f" if real_slot == 0 else "s2f"
                out.append(
                    f'<text class="muted" x="{-offset:.0f}" y="0" '
                    f'font-size="11" text-anchor="end">{_svg_escape(name)}</text>'
                )
                offset += 7.0 * len(name) + 8
                out.append(
                    f'<circle class="{fill}" cx="{-offset:.0f}" cy="-4" r="4"/>'
                )
                offset += 14
            out.append("</g>")

    draw_panel(score_panel, PANEL_A_TOP, show_x_labels=False)
    draw_panel(count_panel, PANEL_B_TOP, show_x_labels=True)

    out.append(
        f'<text class="muted" x="{PAD_L + plot_w / 2:.0f}" '
        f'y="{LAST_BOTTOM + 40}" font-size="11" text-anchor="middle">'
        f"{_svg_escape('Set size (designs in the submitted collection)')}"
        f"</text>"
    )
    out.append(
        f'<text class="muted" x="{PAD_L}" y="{LAST_BOTTOM + 64}" font-size="10">'
        f"{_svg_escape(f'Selection re-run at each size by pipeline/diversity.py::select_diverse, clustering per {result.spec_source}.')}"
        f"</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- outputs -----------------------------------------------------------------

CSV_COLUMNS = [
    "set_size",
    "n_selected",
    "collection_mean",
    "lowest_included",
    "highest_included",
    "n_seq_clusters",
    "n_fold_clusters",
    "n_formats",
]

TABLE_CSV_NAME = "set_size_curve.csv"
JSON_NAME = "set_size_curve.json"
SVG_NAME = "set_size_curve.svg"
MARKDOWN_NAME = "set_size_curve.md"


def write_outputs(result: CurveResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / TABLE_CSV_NAME
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for p in result.points:
            w.writerow({k: getattr(p, k) for k in CSV_COLUMNS})
    json_path = out_dir / JSON_NAME
    json_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    svg_path = out_dir / SVG_NAME
    svg_path.write_text(render_svg(result))
    md_path = out_dir / MARKDOWN_NAME
    md_path.write_text(render_markdown(result))
    return {"csv": csv_path, "json": json_path, "svg": svg_path, "markdown": md_path}


def analyse(
    source: Path,
    *,
    min_size: int = DEFAULT_MIN_SIZE,
    max_size: int = DEFAULT_MAX_SIZE,
    score_column: str | None = None,
    structure_root: Path | None = None,
    min_score: float | None = None,
    diversity_spec: Path | None = None,
    confidence_floor: float | None = None,
) -> CurveResult:
    """Read a pool, sweep the set sizes, and quantify the trade."""
    pool, info = load_pool(
        source,
        score_column=score_column,
        structure_root=structure_root,
        min_score=min_score,
    )
    spec, spec_dict, spec_source = load_spec(diversity_spec)
    sizes = sweep_sizes(info.n_pool, min_size, max_size)
    try:
        points, fold_computed, fold_reason, n_seq, n_fold = build_curve(
            pool, spec, sizes
        )
    except DiversityError as exc:
        raise CurveError(f"selection failed while sweeping set sizes: {exc}") from exc
    return CurveResult(
        pool=info,
        spec=spec_dict,
        spec_source=spec_source,
        fold_computed=fold_computed,
        fold_reason=fold_reason,
        n_pool_seq_clusters=n_seq,
        n_pool_fold_clusters=n_fold,
        confidence_floor=(
            DEFAULT_CONFIDENCE_FLOOR if confidence_floor is None else confidence_floor
        ),
        floor_source=(
            DEFAULT_FLOOR_SOURCE
            if confidence_floor is None
            else "--confidence-floor"
        ),
        points=points,
        trade=quantify_trade(points),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "source",
        type=Path,
        help="scored records.jsonl, or a selection-stage deliverable CSV",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write the table, chart and JSON here (default: print only)",
    )
    ap.add_argument(
        "--min-size", type=int, default=DEFAULT_MIN_SIZE, help="smallest set size"
    )
    ap.add_argument(
        "--max-size",
        type=int,
        default=DEFAULT_MAX_SIZE,
        help=(
            f"largest set size (default: {DEFAULT_MAX_SIZE}, the organisers' "
            f"per-target submission limit); clamped to the pool size"
        ),
    )
    ap.add_argument(
        "--score-col",
        default=None,
        help=(
            "score column to rank on (default: the first complete one of "
            f"{', '.join(SCORE_COLUMNS)})"
        ),
    )
    ap.add_argument(
        "--structure-root",
        type=Path,
        default=None,
        help=(
            "directory holding the predicted structures, for a campaign "
            "whose recorded relative paths no longer resolve"
        ),
    )
    ap.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="drop candidates below this score before sweeping",
    )
    ap.add_argument(
        "--diversity-spec",
        type=Path,
        default=None,
        help=(
            "a campaign funnel.json (or bare spec object) whose recorded "
            "diversity parameters to cluster with, so the curve matches the "
            "run it is advising"
        ),
    )
    ap.add_argument(
        "--confidence-floor",
        type=float,
        default=None,
        help=(
            "score below which a design is considered unsupported by this "
            f"project's own evidence gate (default: {DEFAULT_CONFIDENCE_FLOOR}, "
            f"from {DEFAULT_FLOOR_SOURCE}). The recommendation rule is "
            "anchored on this value"
        ),
    )
    ap.add_argument(
        "--json", action="store_true", help="print the full result as JSON"
    )
    args = ap.parse_args(argv)

    try:
        result = analyse(
            args.source,
            min_size=args.min_size,
            max_size=args.max_size,
            score_column=args.score_col,
            structure_root=args.structure_root,
            min_score=args.min_score,
            diversity_spec=args.diversity_spec,
            confidence_floor=args.confidence_floor,
        )
    except (CurveError, DiversityError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(render_markdown(result))

    if args.out_dir is not None:
        written = write_outputs(result, args.out_dir)
        print(f"[OK] wrote {len(written)} files to {args.out_dir}", file=sys.stderr)
        for label, path in written.items():
            print(f"     {label:8} {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
