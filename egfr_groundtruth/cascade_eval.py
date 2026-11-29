"""Measure the filter cascade in pieces against the EGFR ground truth.

Four pieces, so it is clear where any signal comes from (or doesn't):

  headline        ipsae_min alone -- our own Boltz-2 refold + ipsae.py,
                   the pipeline's headline score.
  consensus        pipeline.selection.DesignRecord.ipsae_consensus =
                   min(ipsae_min, esmfold2_ipsae_min). Confirmed on real
                   hardware (see egfr_groundtruth/REPORT.md) that the
                   installed boltzgen 0.3.2 has no ESMFold2 step at all, so
                   esmfold2_ipsae_min is never available and this collapses
                   to exactly the headline piece. It is reported anyway, for
                   completeness, but never as independent evidence of two
                   predictors agreeing -- there is currently only one.
  sequence_qc      pipeline.qc.assess(...).passes alone, a boolean gate with
                   no further internal ranking.
  full_cascade     pipeline.selection.run_cascade(...) end to end, unmodified
                   -- the realistic "how many of the real binders would
                   actually reach the submitted set" number.

Every piece restricts to the designs with a *known* binding outcome
(tested_for_binding) -- an un-expressed design has no label, and including
it as an implicit negative would bias every statistic here. See
PROVENANCE.md.

No network, no GPU: this module only reads the already-fetched dataset and
the already-scored records (egfr_groundtruth/data/scored/records.jsonl,
produced once by score_candidates.py).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import BinderSpec, DiversitySpec, FilterSpec, TargetConfig  # noqa: E402
from qc import assess  # noqa: E402
from selection import DesignRecord, FunnelStage, SelectionResult, run_cascade  # noqa: E402

import metrics as bm  # noqa: E402

DATASET = REPO / "egfr_groundtruth" / "data" / "egfr_round2_designs.jsonl"
SCORED = REPO / "egfr_groundtruth" / "data" / "scored" / "records.jsonl"

ENRICHMENT_KS = (10, 20, 50, 100, 200)
CASCADE_N_FINALS = (20, 50, 100)


class CascadeEvalError(ValueError):
    pass


def load_designs(path: Path = DATASET) -> list[dict]:
    designs = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if not designs:
        raise CascadeEvalError(f"{path}: no designs")
    return designs


def load_scored(path: Path = SCORED) -> dict[str, dict]:
    if not path.exists():
        raise CascadeEvalError(
            f"{path} not found -- run `modal run "
            f"egfr_groundtruth/score_candidates.py::score_egfr_groundtruth` first"
        )
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    by_id = {r["design_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise CascadeEvalError(f"{path}: duplicate design_id(s) in scored records")
    return by_id


def dummy_target_config(
    filters: FilterSpec | None = None,
    n_final: int = 20,
    submission_score_floor: float | None = None,
) -> TargetConfig:
    """A TargetConfig carrying only what run_cascade actually reads
    (filters, diversity, n_final, submission_score_floor) -- the
    structure/hotspots/binders fields it also requires are never touched by
    run_cascade, so placeholders are fine here; this is not a real campaign.

    `submission_score_floor` defaults to None, i.e. no floor, rather than to
    `TargetConfig`'s own default. That is deliberate: every existing caller
    measures the cascade as it ships, and a floor appearing here would move
    their numbers. `selection_power.py` is the one caller that sets it, and it
    sweeps it explicitly.
    """
    return TargetConfig(
        name="egfr_groundtruth_eval",
        structure=Path("unused"),
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[BinderSpec(format="miniprotein", length_min=1, length_max=250, n_designs=1)],
        filters=filters if filters is not None else FilterSpec(),
        diversity=DiversitySpec(),
        n_final=n_final,
        submission_score_floor=submission_score_floor,
    )


@dataclass(frozen=True)
class LabeledPopulation:
    """The subset of ground-truth designs with both a known binding outcome
    and a usable ipsae_min.
    """

    records: list[DesignRecord]
    labels: list[bool]
    n_total: int
    n_pos: int
    n_excluded_untested: int
    n_excluded_score_error: int


def build_population(
    designs: list[dict], scored_by_id: dict[str, dict]
) -> LabeledPopulation:
    """Build the labeled population, excluding (and counting) two distinct
    kinds of gap rather than crashing on either:

    - never tested for binding (no label to score against -- see
      PROVENANCE.md on expression vs. binding)
    - tested, scored, but the refold itself failed for this one design
      (`score_error`) -- an ordinary partial-failure outcome for a ~400-
      design GPU batch, not a reason to discard the other ~399 results.

    A tested design entirely *absent* from `scored_by_id` is different: it
    means score_candidates.py was not run over the full dataset (e.g. a
    stale `--limit` run), which is a setup error worth raising loudly
    rather than silently shrinking the population.
    """
    records: list[DesignRecord] = []
    labels: list[bool] = []
    n_excluded_untested = 0
    n_excluded_score_error = 0
    for d in designs:
        if not d["tested_for_binding"]:
            n_excluded_untested += 1
            continue
        s = scored_by_id.get(d["design_id"])
        if s is None:
            raise CascadeEvalError(
                f"{d['design_id']}: tested but missing from scored records -- "
                f"re-run score_candidates.py over the full dataset"
            )
        ipsae_min = s.get("ipsae_min") if not s.get("score_error") else None
        if ipsae_min is None:
            n_excluded_score_error += 1
            continue
        rec = DesignRecord(
            design_id=d["design_id"],
            sequence=d["sequence"],
            binder_format="egfr_groundtruth",
            generator="adaptyv_egfr_round2",
            ipsae_min=ipsae_min,
            esmfold2_ipsae_min=None,  # see module docstring: never available
            iptm=d["af2_iptm"],
            pae_interaction=d["af2_pae_interaction"],
        )
        records.append(rec)
        labels.append(bool(d["binding"]))

    return LabeledPopulation(
        records=records,
        labels=labels,
        n_total=len(records),
        n_pos=sum(labels),
        n_excluded_untested=n_excluded_untested,
        n_excluded_score_error=n_excluded_score_error,
    )


@dataclass(frozen=True)
class PieceResult:
    name: str
    n_total: int
    n_pos: int
    auroc: float | None
    auroc_ci: tuple[float, float] | None
    enrichment: dict[int, bm.EnrichmentResult]
    note: str = ""


def eval_score_piece(name: str, ids: list[str], scores: list[float], labels: list[bool], note: str = "") -> PieceResult:
    ranked = bm.rank_by_score(ids, scores, labels)
    n_total = len(labels)
    enrichment = {
        k: bm.enrichment_at_k(ranked, k) for k in ENRICHMENT_KS if k <= n_total
    }
    point, lo, hi = bm.bootstrap_auroc_ci(scores, labels)
    return PieceResult(
        name=name,
        n_total=n_total,
        n_pos=sum(labels),
        auroc=point,
        auroc_ci=(lo, hi),
        enrichment=enrichment,
        note=note,
    )


def eval_qc_piece(pop: LabeledPopulation, filters: FilterSpec) -> tuple[PieceResult, bm.BinaryFilterLift]:
    passes = [assess(r.sequence, filters).passes for r in pop.records]
    lift = bm.binary_filter_lift(passes, pop.labels)
    piece = PieceResult(
        name="sequence_qc",
        n_total=pop.n_total,
        n_pos=pop.n_pos,
        auroc=None,
        auroc_ci=None,
        enrichment={lift.n_pass: lift.enrichment},
        note=(
            "boolean gate, no internal ranking -- AUROC not defined; "
            "'enrichment' here is the QC-passing set treated as one "
            "unordered draw of its own size, not a top-K by score"
        ),
    )
    return piece, lift


@dataclass(frozen=True)
class CascadePieceResult:
    n_final: int
    n_selected: int
    n_selected_pos: int
    enrichment: bm.EnrichmentResult
    funnel: list[FunnelStage]


def eval_full_cascade(
    pop: LabeledPopulation, filters: FilterSpec, n_finals: tuple[int, ...] = CASCADE_N_FINALS
) -> list[CascadePieceResult]:
    labels_by_id = dict(zip((r.design_id for r in pop.records), pop.labels))
    out: list[CascadePieceResult] = []
    for n_final in n_finals:
        cfg = dummy_target_config(filters=filters, n_final=n_final)
        # run_cascade mutates record.qc/.cluster_id in place; give it copies
        # so re-running at a different n_final starts from a clean slate.
        import copy

        records_copy = [copy.deepcopy(r) for r in pop.records]
        result: SelectionResult = run_cascade(records_copy, cfg, max_binder_length=250)
        selected_ids = [r.design_id for r in result.selected]
        selected_set = set(selected_ids)
        ranked = [labels_by_id[rid] for rid in selected_ids] + [
            lbl for rid, lbl in labels_by_id.items() if rid not in selected_set
        ]
        enrichment = bm.enrichment_at_k(ranked, k=len(selected_ids)) if selected_ids else None
        out.append(
            CascadePieceResult(
                n_final=n_final,
                n_selected=len(selected_ids),
                n_selected_pos=sum(labels_by_id[rid] for rid in selected_ids),
                enrichment=enrichment,
                funnel=result.funnel,
            )
        )
    return out


@dataclass(frozen=True)
class CysteineLift:
    n_pos: int
    n_pos_with_cysteine: int

    @property
    def fraction(self) -> float:
        return self.n_pos_with_cysteine / self.n_pos if self.n_pos else 0.0


def eval_cysteine_lift(pop: LabeledPopulation) -> CysteineLift:
    """How many of the known binders contain >=1 cysteine at all -- i.e. how
    many are rejected by `forbid_cysteine=True` (the FilterSpec default)
    regardless of score. This is a format effect, not a score effect:
    disulfide-stabilized formats (nanobody, scFv) carry conserved
    cysteines; a de novo miniprotein usually doesn't.
    """
    labels_by_id = dict(zip((r.design_id for r in pop.records), pop.labels))
    positives = [r for r in pop.records if labels_by_id[r.design_id]]
    n_with_cys = sum(1 for r in positives if "C" in r.sequence)
    return CysteineLift(n_pos=len(positives), n_pos_with_cysteine=n_with_cys)


# What shipped as the FilterSpec defaults BEFORE this benchmark was run
# against them -- Adaptyv's protein-qc skill and Overath 2025, taken as
# published. Kept as an explicit spec, not as "the defaults", because the
# defaults have since moved: two of these rules were removing real binders
# faster than they removed non-binders, and `ipsae_min` was calibrated for a
# different score population. See egfr_groundtruth/CASCADE_AUDIT.md for the
# per-stage measurements and egfr_groundtruth/stage_audit.py for the code.
#
# This is the baseline every "what did the change buy" comparison runs
# against, so it must stay pinned to these literal values rather than
# tracking FilterSpec.
PREVIOUS_DEFAULTS = FilterSpec(
    ipsae_min=0.61,
    iptm=0.50,
    plddt_binder=0.80,
    pae_interaction=10.0,
    scrmsd=2.0,
    require_even_cysteines=True,
    forbid_cysteine=True,
    max_cysteines=None,
    max_hydrophobic_run=5,
    instability_index=40.0,
    gravy=0.4,
)

# Diagnostic-only FilterSpec variants, never a recommended production
# setting -- each isolates one specific confound so it's visible on its own,
# per the module docstring's "measure the cascade in pieces" goal.
#
# These are derived from PREVIOUS_DEFAULTS, not from FilterSpec(), and that is
# load-bearing: each one answers "what did relaxing exactly this one rule do
# to the cascade that selected zero". Built from FilterSpec() instead they
# would silently re-base onto the current defaults the moment those changed,
# and the report's "relaxing cysteine alone still selected nothing" would
# quietly become a statement about a different cascade.
CYSTEINE_RELAXED = replace(
    PREVIOUS_DEFAULTS, forbid_cysteine=False, require_even_cysteines=False
)
CYSTEINE_RELAXED_AND_INTERFACE_NEUTRALIZED = replace(
    PREVIOUS_DEFAULTS,
    forbid_cysteine=False,
    require_even_cysteines=False,
    # iptm > 0 and pae_interaction < 999 are true for every real design, so
    # this stage becomes a no-op -- isolating the effect of mixing a
    # threshold calibrated for this pipeline's own Boltz-2 pae_interaction
    # with Adaptyv's AF2-computed pae_interaction instead (see PROVENANCE.md
    # on why AF2's numbers, not a second refold, feed this stage here).
    iptm=0.0,
    pae_interaction=999.0,
)


def run_all(filters: FilterSpec | None = None) -> dict[str, Any]:
    filters = filters if filters is not None else FilterSpec()
    designs = load_designs()
    scored = load_scored()
    pop = build_population(designs, scored)

    ids = [r.design_id for r in pop.records]
    headline_scores = [r.ipsae_min for r in pop.records]
    headline = eval_score_piece("headline_ipsae_min", ids, headline_scores, pop.labels)

    consensus_scores = [
        r.ipsae_consensus if r.ipsae_consensus is not None else r.ipsae_min
        for r in pop.records
    ]
    consensus = eval_score_piece(
        "two_predictor_consensus",
        ids,
        consensus_scores,
        pop.labels,
        note=(
            "IDENTICAL to headline_ipsae_min in this benchmark: "
            "esmfold2_ipsae_min is unavailable for every record (the "
            "installed boltzgen has no ESMFold2 step), so ipsae_consensus "
            "= min(ipsae_min, None-treated-as-absent) = ipsae_min. This is "
            "not two predictors agreeing; it is one predictor measured "
            "twice. See the module docstring."
        ),
    )

    qc_piece, qc_lift = eval_qc_piece(pop, filters)
    qc_piece_previous, qc_lift_previous = eval_qc_piece(pop, PREVIOUS_DEFAULTS)
    cysteine_lift = eval_cysteine_lift(pop)
    cascade = eval_full_cascade(pop, filters)
    cascade_previous = eval_full_cascade(pop, PREVIOUS_DEFAULTS)
    cascade_cysteine_relaxed = eval_full_cascade(pop, CYSTEINE_RELAXED)
    cascade_diagnostic = eval_full_cascade(pop, CYSTEINE_RELAXED_AND_INTERFACE_NEUTRALIZED)

    return {
        "n_total_designs": len(designs),
        "n_excluded_untested": pop.n_excluded_untested,
        "n_excluded_score_error": pop.n_excluded_score_error,
        "n_labeled": pop.n_total,
        "n_pos": pop.n_pos,
        "headline": headline,
        "consensus": consensus,
        "sequence_qc": qc_piece,
        "sequence_qc_lift": qc_lift,
        "sequence_qc_lift_previous": qc_lift_previous,
        "cysteine_lift": cysteine_lift,
        "full_cascade": cascade,
        "full_cascade_previous_defaults": cascade_previous,
        "full_cascade_cysteine_relaxed": cascade_cysteine_relaxed,
        "full_cascade_diagnostic": cascade_diagnostic,
        "filters_used": filters,
        "filters_previous": PREVIOUS_DEFAULTS,
    }
