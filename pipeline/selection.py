"""Filter cascade, diversity-aware selection, and the deliverable CSV.

The evaluation rubric asks for four things: the predicted complexes, the
scores of the set and why those scores, how the set was filtered, and how
diverse it is. This module is where the last three are produced, so every
stage records its surviving count and every output row carries the evidence
for why it is there.

Two deliberate choices worth stating up front:

1. The headline score is `ipsae_min`, the minimum of the two asymmetric ipSAE
   directions. The Dunbrack script prints `max`; the published 0.61 threshold
   is defined on `min`. See docs/TOOL_FACTS.md section 1.

2. Selection is NOT top-50-by-score. Ranking purely by a confidence metric
   collapses onto one sequence family, which scores badly on diversity and
   concentrates risk. We cluster, then take the best of each cluster.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FilterSpec, TargetConfig  # noqa: E402
from diversity import DiversityReport, report as diversity_report, select_diverse  # noqa: E402
from qc import SequenceQC, assess  # noqa: E402


@dataclass
class DesignRecord:
    """One candidate binder, accumulated across pipeline stages."""

    design_id: str
    sequence: str
    binder_format: str
    # 'boltzgen' | 'mosaic' | 'mosaic_refined'
    generator: str

    # --- ipSAE from a Boltz-2 refold: a predictor that did not write the
    # sequence, though both generators were already selected against
    # Boltz-2-derived numbers (docs/JUSTIFICATION.md section 4). This is the
    # headline, and the only score the ranking rests on. ---
    ipsae_min: float | None = None
    ipsae_binder_to_target: float | None = None
    ipsae_target_to_binder: float | None = None
    ipsae_max: float | None = None
    ipsae_source: str = ""

    # --- intended second opinion, from a differently-trained predictor.
    # Empty on every real row: no released BoltzGen computes it (see
    # docs/TOOL_FACTS.md section 2). Kept so the absence is visible in the
    # data rather than only in prose. ---
    esmfold2_ipsae_min: float | None = None

    # --- supporting interface metrics ---
    iptm: float | None = None
    ptm: float | None = None
    plddt_binder: float | None = None
    pae_interaction: float | None = None
    pdockq: float | None = None
    pdockq2: float | None = None
    lis: float | None = None

    # --- self-consistency ---
    scrmsd: float | None = None
    scrmsd_binder_alone: float | None = None

    # --- design-model's own score, kept so the self-scoring gap is visible ---
    design_model_score: float | None = None

    structure_path: str = ""
    qc: SequenceQC | None = None
    cluster_id: int | None = None
    # Fold group from the structural pass, composing with cluster_id (see
    # pipeline/diversity.py::fold_cluster). None when structural diversity
    # was not computed for this campaign (no tmtools, or no structures).
    fold_cluster_id: int | None = None
    selection_reason: str = ""
    notes: str = ""

    # --- scoring provenance, written by modal/app_score.py ---
    # Carried so a score's cutoff, alignment and prediction are recoverable
    # from the record (ipSAE is not comparable across cutoffs, and the MSA
    # changes the prediction). These are NOT deliverable CSV columns --
    # write_csv uses an explicit column list -- but they must be declared here
    # so run.py::load_records accepts a real scored row instead of rejecting
    # it as an unknown field after the paid GPU run.
    ipsae_pae_cutoff: float | None = None
    ipsae_dist_cutoff: float | None = None
    target_msa: str | None = None
    target_msa_sha256: str | None = None
    target_msa_n_seqs: int = 0
    prediction_path: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def ipsae_consensus(self) -> float | None:
        """The minimum of whichever ipSAE scores this record actually has.

        Designed as `min(ipsae_min, esmfold2_ipsae_min)`: a design that only
        scores well on one of two differently-trained predictors is more
        likely exploiting that predictor than binding, so the conservative
        figure is the minimum rather than the mean.

        **In practice this has one input and equals `ipsae_min`.** No
        released BoltzGen computes `esmfold2_ipsae_min` (docs/TOOL_FACTS.md
        section 2: all 28 release artifacts of all 14 published versions
        scanned for `esm`, zero hits), so the second value is always None on
        a real run. The property is kept, rather than deleted, because the
        column it would fill is still reported empty -- the absence is part
        of what this pipeline discloses. Nothing may describe this as the
        agreement of two predictors; the ranking rests on one.
        """
        vals = [v for v in (self.ipsae_min, self.esmfold2_ipsae_min) if v is not None]
        return min(vals) if vals else None

    @property
    def ipsae_disagreement(self) -> float | None:
        """Gap between the two ipSAE scores, when there are two.

        Always None on a real run, for the reason given on
        `ipsae_consensus`: the second score does not exist in any released
        BoltzGen.
        """
        if self.ipsae_min is None or self.esmfold2_ipsae_min is None:
            return None
        return round(abs(self.ipsae_min - self.esmfold2_ipsae_min), 4)


def ranking_score(rec: DesignRecord) -> float | None:
    """The one number the final set is ordered and gated on.

    `ipsae_consensus` where it exists, `ipsae_min` otherwise -- which on every
    real run is the same value, because no released BoltzGen computes the
    second predictor (see `DesignRecord.ipsae_consensus`).

    It is a named function rather than an inline expression repeated at each
    use because two of those uses have to agree exactly: the diversity step
    ranks on it, and `submission_score_floor` gates on it. A floor applied to a
    different quantity than the ranking sorts by would remove designs the
    ranking still believed in, and the disagreement would be invisible on this
    benchmark, where the two expressions happen to coincide.
    """
    return rec.ipsae_consensus if rec.ipsae_consensus is not None else rec.ipsae_min


@dataclass
class FunnelStage:
    name: str
    rationale: str
    n_in: int
    n_out: int

    @property
    def n_dropped(self) -> int:
        return self.n_in - self.n_out


@dataclass
class SelectionResult:
    selected: list[DesignRecord]
    funnel: list[FunnelStage] = field(default_factory=list)
    diversity: DiversityReport | None = None
    diversity_before: DiversityReport | None = None

    def funnel_table(self) -> str:
        w = max((len(s.name) for s in self.funnel), default=10)
        lines = [
            f"{'stage'.ljust(w)}  {'in':>7}  {'out':>7}  {'dropped':>8}   rationale",
            f"{'-' * w}  {'-' * 7}  {'-' * 7}  {'-' * 8}   {'-' * 40}",
        ]
        for s in self.funnel:
            lines.append(
                f"{s.name.ljust(w)}  {s.n_in:>7}  {s.n_out:>7}  "
                f"{s.n_dropped:>8}   {s.rationale}"
            )
        return "\n".join(lines)


# Column order of the deliverable. Grouped so a reader moves from identity, to
# the headline score, to corroborating evidence, to QC, to provenance.
CSV_COLUMNS: list[str] = [
    "rank",
    "design_id",
    "sequence",
    "length",
    "binder_format",
    "generator",
    # headline
    "ipsae_min",
    "ipsae_consensus",
    "ipsae_source",
    # directional + second opinion
    "ipsae_binder_to_target",
    "ipsae_target_to_binder",
    "ipsae_max",
    "esmfold2_ipsae_min",
    "ipsae_disagreement",
    # supporting
    "iptm",
    "ptm",
    "plddt_binder",
    "pae_interaction",
    "pdockq",
    "pdockq2",
    "lis",
    # self-consistency
    "scrmsd",
    "scrmsd_binder_alone",
    # design-model self-score, for the self-scoring gap
    "design_model_score",
    # diversity
    "cluster_id",
    "fold_cluster_id",
    "selection_reason",
    # QC
    "cysteine_count",
    "gravy",
    "instability_index",
    "isoelectric_point",
    "molecular_weight",
    "max_hydrophobic_run",
    "liability_count",
    "liabilities",
    # provenance
    "structure_file",
    "notes",
]


def _row(rec: DesignRecord, rank: int) -> dict[str, Any]:
    q = rec.qc
    liab = ""
    if q is not None and q.liabilities:
        liab = ";".join(f"{k}x{len(v)}" for k, v in sorted(q.liabilities.items()) if v)
    return {
        "rank": rank,
        "design_id": rec.design_id,
        "sequence": rec.sequence,
        "length": rec.length,
        "binder_format": rec.binder_format,
        "generator": rec.generator,
        "ipsae_min": rec.ipsae_min,
        "ipsae_consensus": rec.ipsae_consensus,
        "ipsae_source": rec.ipsae_source,
        "ipsae_binder_to_target": rec.ipsae_binder_to_target,
        "ipsae_target_to_binder": rec.ipsae_target_to_binder,
        "ipsae_max": rec.ipsae_max,
        "esmfold2_ipsae_min": rec.esmfold2_ipsae_min,
        "ipsae_disagreement": rec.ipsae_disagreement,
        "iptm": rec.iptm,
        "ptm": rec.ptm,
        "plddt_binder": rec.plddt_binder,
        "pae_interaction": rec.pae_interaction,
        "pdockq": rec.pdockq,
        "pdockq2": rec.pdockq2,
        "lis": rec.lis,
        "scrmsd": rec.scrmsd,
        "scrmsd_binder_alone": rec.scrmsd_binder_alone,
        "design_model_score": rec.design_model_score,
        "cluster_id": rec.cluster_id,
        "fold_cluster_id": rec.fold_cluster_id,
        "selection_reason": rec.selection_reason,
        "cysteine_count": None if q is None else q.cysteine_count,
        "gravy": None if q is None else round(q.gravy, 4),
        "instability_index": None if q is None else round(q.instability_index, 2),
        "isoelectric_point": None if q is None else round(q.isoelectric_point, 2),
        "molecular_weight": None if q is None else round(q.molecular_weight, 1),
        "max_hydrophobic_run": None if q is None else q.max_hydrophobic_run,
        "liability_count": None if q is None else q.liability_count,
        "liabilities": liab,
        "structure_file": rec.structure_path,
        "notes": rec.notes,
    }


def run_cascade(
    records: Sequence[DesignRecord],
    cfg: TargetConfig,
    *,
    max_binder_length: int = 250,
) -> SelectionResult:
    """Apply the filter cascade, then diversity-aware selection.

    Every stage is recorded so the funnel can be reported. Stages are ordered
    cheap-to-expensive in information terms: hard spec compliance first, then
    sequence QC, then structural confidence, then the ipSAE threshold, then --
    only when the campaign sets `submission_score_floor` -- the submitted-set
    floor, then diversity.
    """
    f: FilterSpec = cfg.filters
    funnel: list[FunnelStage] = []
    cur = list(records)

    def stage(name: str, rationale: str, keep) -> None:
        nonlocal cur
        n_in = len(cur)
        cur = [r for r in cur if keep(r)]
        funnel.append(FunnelStage(name, rationale, n_in, len(cur)))

    funnel.append(FunnelStage("generated", "designs produced by both generators", len(cur), len(cur)))

    stage(
        "spec_compliance",
        f"single chain, <={max_binder_length} aa, 20 standard residues",
        lambda r: (
            0 < r.length <= max_binder_length
            and set(r.sequence) <= set("ACDEFGHIKLMNPQRSTVWY")
        ),
    )

    # Deduplicate exact sequences; both generators can rediscover the same one.
    seen: set[str] = set()
    n_in = len(cur)
    deduped: list[DesignRecord] = []
    for r in cur:
        if r.sequence in seen:
            continue
        seen.add(r.sequence)
        deduped.append(r)
    cur = deduped
    funnel.append(FunnelStage("dedupe", "exact duplicate sequences removed", n_in, len(cur)))

    for r in cur:
        if r.qc is None:
            r.qc = assess(r.sequence, f, max_length=max_binder_length)

    # Derived from the gates that are actually on, for the same reason the
    # interface stage's rationale is derived below: the filter audit against
    # 378 real laboratory outcomes turned two of these off (`forbid_cysteine`
    # ships False, `instability_index` is None), and a fixed string naming
    # them would have the deliverable's own funnel claim checks the cascade
    # no longer performs. See egfr_groundtruth/CASCADE_AUDIT.md section 7.
    _qc_rules = []
    if f.forbid_cysteine:
        _qc_rules.append("no cysteine")
    elif f.require_even_cysteines:
        _qc_rules.append("even cysteine count")
    if f.max_cysteines is not None:
        _qc_rules.append(f"<= {f.max_cysteines} cysteines")
    if f.max_hydrophobic_run is not None:
        _qc_rules.append(f"hydrophobic run <= {f.max_hydrophobic_run}")
    if f.instability_index is not None:
        _qc_rules.append(f"instability index < {f.instability_index}")
    if f.gravy is not None:
        _qc_rules.append(f"GRAVY < {f.gravy}")
    _qc_rules.append("liability motifs")
    stage(
        "sequence_qc",
        ", ".join(_qc_rules),
        lambda r: r.qc is not None and r.qc.passes,
    )

    stage(
        "self_consistency",
        f"refold backbone RMSD < {f.scrmsd} A",
        lambda r: r.scrmsd is None or r.scrmsd < f.scrmsd,
    )

    # This stage's rationale is derived from what the records actually carry,
    # not written as a fixed string, because a None passes straight through
    # and a threshold with no input is not a check -- printing "interface PAE
    # < 10.0 A" next to a column no scorer filled would be a false claim
    # about the method in the deliverable's own funnel table.
    #
    # Worth knowing when reading a real campaign's funnel: nothing in this
    # repository's scoring path writes `pae_interaction`. The only producer is
    # run.py's SYNTHETIC demo generator, so on a real run this half is inert
    # and the rationale will say so. See egfr_groundtruth/CASCADE_AUDIT.md.
    _applied = []
    _inert = []
    (_applied if any(r.iptm is not None for r in cur) else _inert).append(
        f"ipTM > {f.iptm}"
    )
    (
        _applied if any(r.pae_interaction is not None for r in cur) else _inert
    ).append(f"interface PAE < {f.pae_interaction} A")
    _rationale = ", ".join(_applied) if _applied else "nothing to check"
    if _inert:
        _rationale += f" (not applied, no value recorded: {', '.join(_inert)})"
    stage(
        "interface_confidence",
        _rationale,
        lambda r: (r.iptm is None or r.iptm > f.iptm)
        and (r.pae_interaction is None or r.pae_interaction < f.pae_interaction),
    )

    # The attribution is conditional on purpose. 0.61 is the published
    # Overath 2025 / Adaptyv protein-qc cutoff; the shipped default is no
    # longer that number, it is refit on the EGFR ground-truth benchmark's
    # train half (egfr_groundtruth/CASCADE_AUDIT.md). Printing "Overath 2025"
    # next to a value Overath never published would be a false citation in
    # the deliverable's own methods table.
    _ipsae_source = (
        "Overath 2025 / Adaptyv protein-qc"
        if f.ipsae_min == 0.61
        else "refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md"
    )
    stage(
        "ipsae_threshold",
        f"refold ipSAE_min > {f.ipsae_min} ({_ipsae_source})",
        lambda r: r.ipsae_min is not None and r.ipsae_min > f.ipsae_min,
    )

    # The submitted-set floor: a SECOND, later gate than `filters.ipsae_min`.
    # The cascade above decides what is plausible enough to survive at all;
    # this decides what is good enough to occupy one of the ~20 submission
    # slots, which is a different and much pickier question when there are
    # far more survivors than slots.
    #
    # It is applied here, after every cascade stage and before the diversity
    # report, because what it protects against is the diversity step itself:
    # with a thin survivor pool the cluster cap promotes a weak cluster
    # representative into the shortlist, and on held-out benchmark data that
    # cost 2 real binders out of 20. See egfr_groundtruth/SELECTION_POWER.md.
    #
    # Compared against the same quantity the ranking below sorts on, not
    # against `ipsae_min` directly, so the floor and the ranking can never
    # disagree about which number they mean.
    if cfg.submission_score_floor is not None:
        floor = cfg.submission_score_floor
        stage(
            "submission_floor",
            f"score required of a SUBMITTED design > {floor} "
            f"(separate from the cascade gate; chosen on the EGFR "
            f"ground-truth train half, see egfr_groundtruth/SELECTION_POWER.md)",
            lambda r: (s := ranking_score(r)) is not None and s > floor,
        )

    before = (
        diversity_report(
            [r.sequence for r in cur],
            [r.binder_format for r in cur],
            cfg.diversity.cluster_identity,
            structure_paths=[r.structure_path or None for r in cur],
            structural_threshold=cfg.diversity.structural_identity,
        )
        if cur
        else None
    )

    n_in = len(cur)
    as_dicts = [
        {"_rec": r, "score": ranking_score(r),
         "sequence": r.sequence, "format": r.binder_format, "structure": r.structure_path or None}
        for r in cur
    ]
    picked = select_diverse(
        as_dicts,
        cfg.n_final,
        score_key="score",
        seq_key="sequence",
        format_key="format",
        spec=cfg.diversity,
        higher_is_better=True,
        structure_key="structure",
    )
    selected: list[DesignRecord] = []
    for d in picked:
        rec: DesignRecord = d["_rec"]
        rec.cluster_id = d.get("cluster_id")
        rec.fold_cluster_id = d.get("fold_cluster_id")
        rec.selection_reason = d.get("selection_reason", "")
        selected.append(rec)

    funnel.append(
        FunnelStage(
            "diversity_select",
            f"cluster at {cfg.diversity.cluster_identity:.0%} identity, "
            f"<={cfg.diversity.max_per_cluster} per cluster, top {cfg.n_final}",
            n_in,
            len(selected),
        )
    )

    # -1.0 for a record with no score at all, so it sorts last rather than
    # raising on the comparison. Deliberately NOT `ranking_score`'s None: this
    # is the final presentation order, and an unscored row still has to appear
    # somewhere in the deliverable.
    def _sort_key(rec: DesignRecord) -> float:
        score = ranking_score(rec)
        return score if score is not None else -1.0

    selected.sort(key=_sort_key, reverse=True)

    after = (
        diversity_report(
            [r.sequence for r in selected],
            [r.binder_format for r in selected],
            cfg.diversity.cluster_identity,
            structure_paths=[r.structure_path or None for r in selected],
            structural_threshold=cfg.diversity.structural_identity,
        )
        if selected
        else None
    )

    return SelectionResult(
        selected=selected, funnel=funnel, diversity=after, diversity_before=before
    )


def write_csv(result: SelectionResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="raise")
        w.writeheader()
        for i, rec in enumerate(result.selected, start=1):
            w.writerow(_row(rec, i))
    return path


def write_report(result: SelectionResult, cfg: TargetConfig, path: Path) -> Path:
    """Human-readable methods report: the 'how we filtered' deliverable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    L: list[str] = []
    L.append(f"# Design campaign report: {cfg.name}")
    L.append("")
    L.append(cfg.description.strip())
    L.append("")
    L.append("## Filter cascade")
    L.append("")
    L.append("```")
    L.append(result.funnel_table())
    L.append("```")
    L.append("")
    L.append("## Scoring")
    L.append("")
    L.append(
        "Headline metric is `ipsae_min`, the minimum of the two asymmetric "
        "ipSAE directions (binder->target, target->binder), computed on a "
        "Boltz-2 refold -- a prediction by a model that did not write the "
        "sequence. "
        "The Dunbrack reference implementation prints the `max` of those two "
        "directions; the published 0.61 threshold is defined on the `min`, so "
        "the min is derived from the two `asym` rows rather than read off the "
        "`max` row."
    )
    L.append("")
    L.append(
        "The ranking rests on that one predictor. `ipsae_consensus` was "
        "designed as the minimum of `ipsae_min` and a second ipSAE from "
        "ESMFold2 (`esmfold2_ipsae_min`), so that a design scoring well on "
        "only one predictor could not be carried by it -- but no released "
        "BoltzGen computes that column (all 28 release artifacts of all 14 "
        "published versions scanned for `esm`: zero hits; see "
        "docs/TOOL_FACTS.md). On every real row `esmfold2_ipsae_min` and "
        "`ipsae_disagreement` are empty and `ipsae_consensus` equals "
        "`ipsae_min`; the columns are kept so the absence shows in the data. "
        "Ranking on `ipsae_min` alone was checked rather than assumed: on "
        "the 28 real scored designs it reproduced the organisers' own "
        "published pipeline's ordering exactly (Spearman 1.0000, top-20 "
        "overlap 20/20; docs/JUSTIFICATION.md section 1)."
    )
    L.append("")
    L.append(
        "What the refold does and does not establish: Boltz-2 did not write "
        "any of these sequences, but both generators were already selected "
        "against Boltz-2-derived numbers before they arrived here, so the "
        "scorer is held out from *designing* and not from *selecting*. That "
        "is the main caveat on every ipSAE number above."
    )
    L.append("")
    if result.diversity_before and result.diversity:
        b, a = result.diversity_before, result.diversity
        L.append("## Diversity")
        L.append("")
        L.append("|  | before selection | final set |")
        L.append("|---|---|---|")
        L.append(f"| sequences | {b.n_sequences} | {a.n_sequences} |")
        L.append(f"| clusters | {b.n_clusters} | {a.n_clusters} |")
        L.append(f"| largest cluster | {b.largest_cluster} | {a.largest_cluster} |")
        L.append(
            f"| mean pairwise identity | {b.mean_pairwise_identity:.3f} | "
            f"{a.mean_pairwise_identity:.3f} |"
        )
        L.append(
            f"| max pairwise identity | {b.max_pairwise_identity:.3f} | "
            f"{a.max_pairwise_identity:.3f} |"
        )
        L.append(f"| formats | {b.per_format_counts} | {a.per_format_counts} |")
        L.append(f"| length range | {b.length_range} | {a.length_range} |")
        L.append("")
        L.append("### Structural diversity")
        L.append("")
        if a.structural_computed or b.structural_computed:
            L.append(
                "Fold groups merge sequence clusters whose predicted "
                "structures score at or above the configured TM-score "
                "threshold -- two designs can land in different sequence "
                "clusters and still fold the same way."
            )
            L.append("")
            L.append("|  | before selection | final set |")
            L.append("|---|---|---|")
            L.append(
                f"| designs with a structure | {b.n_structures}/{b.n_sequences} | "
                f"{a.n_structures}/{a.n_sequences} |"
            )
            L.append(
                f"| fold clusters | "
                f"{b.n_fold_clusters if b.structural_computed else 'not computed'} | "
                f"{a.n_fold_clusters if a.structural_computed else 'not computed'} |"
            )
            L.append(
                f"| largest fold cluster | "
                f"{b.largest_fold_cluster if b.structural_computed else 'not computed'} | "
                f"{a.largest_fold_cluster if a.structural_computed else 'not computed'} |"
            )
        else:
            reason = a.structural_reason or b.structural_reason
            L.append(
                f"Not computed: {reason}. Selection and the sequence "
                f"diversity above are unaffected -- this is a plain "
                f"statement that fold-level diversity was not measured for "
                f"this campaign, not a reported zero."
            )
        L.append("")
    path.write_text("\n".join(L) + "\n")
    return path


def write_json(result: SelectionResult, cfg: TargetConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "funnel": [asdict(s) | {"n_dropped": s.n_dropped} for s in result.funnel],
        "diversity_final": asdict(result.diversity) if result.diversity else None,
        "diversity_before": asdict(result.diversity_before) if result.diversity_before else None,
        "n_selected": len(result.selected),
        # Recorded so a downstream consumer -- the submission bundle builder,
        # re-running this same diversity-aware selection at a smaller
        # (competition) cap -- can reproduce this campaign's cluster/fold
        # caps exactly, instead of guessing them or hard-coding a second
        # copy of them. See submission/build_bundle.py::select_competition_rows.
        "diversity_spec": vars(cfg.diversity),
    }
    path.write_text(json.dumps(payload, indent=2))
    return path
