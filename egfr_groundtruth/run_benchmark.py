#!/usr/bin/env python3
"""Run the full EGFR ground-truth benchmark and write REPORT.md + results.json.

No network, no GPU: reads the already-built dataset and the already-scored
records (egfr_groundtruth/data/{egfr_round2_designs.jsonl,scored/records.jsonl}),
which fetch_dataset.py / build_dataset.py / score_candidates.py must have
already produced. See egfr_groundtruth/README.md for the full pipeline.

    egfr_groundtruth/run_benchmark.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FilterSpec  # noqa: E402

import cascade_eval as ce  # noqa: E402
import metrics as bm  # noqa: E402
import tune as t  # noqa: E402

OUT_REPORT = REPO / "egfr_groundtruth" / "REPORT.md"
OUT_JSON = REPO / "egfr_groundtruth" / "results.json"
COST_PILOT = REPO / "egfr_groundtruth" / "data" / "scored" / "pilot_cost.10.json"
COST_FULL = REPO / "egfr_groundtruth" / "data" / "scored" / "full_run_cost.json"

H100_USD_PER_SECOND = 0.001097  # see REPORT.md "Cost" section for the source


def _enrichment_table(enrichment: dict[int, bm.EnrichmentResult]) -> str:
    if not enrichment:
        return "_(population too small for any of the standard cutoffs)_\n"
    lines = ["| k | observed | expected (random) | ratio | P(>= observed by chance) |",
             "|---|---|---|---|---|"]
    for k in sorted(enrichment):
        r = enrichment[k]
        ratio = f"{r.enrichment_ratio:.2f}x" if r.enrichment_ratio is not None else "n/a"
        lines.append(
            f"| {k} | {r.observed_hits} | {r.expected_hits:.2f} | {ratio} | {r.p_value_at_least:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _funnel_table(funnel) -> str:
    lines = ["| stage | in | out | dropped | rationale |", "|---|---|---|---|---|"]
    for s in funnel:
        lines.append(f"| {s.name} | {s.n_in} | {s.n_out} | {s.n_dropped} | {s.rationale} |")
    return "\n".join(lines) + "\n"


def _load_cost(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _cost_section() -> str:
    pilot = _load_cost(COST_PILOT)
    full = _load_cost(COST_FULL)
    lines = ["## Cost", ""]
    lines.append(
        f"H100 rate used for these estimates: ${H100_USD_PER_SECOND}/s "
        f"(~${H100_USD_PER_SECOND * 3600:.2f}/hr), per Modal's published rate "
        f"card as of the third-party sources checked when this benchmark was "
        f"built (modal.com/pricing was not independently refetched here)."
    )
    lines.append("")
    if pilot:
        lines.append(
            f"- **Pilot** ({pilot['n_scored']} designs, 2 concurrent containers): "
            f"{pilot['wall_time_s']:.0f}s wall time. Treating both containers as "
            f"busy for roughly that whole span gives ~{2 * pilot['wall_time_s']:.0f} "
            f"GPU-seconds, ~${2 * pilot['wall_time_s'] * H100_USD_PER_SECOND:.2f}, "
            f"i.e. roughly "
            f"${2 * pilot['wall_time_s'] * H100_USD_PER_SECOND / pilot['n_scored']:.3f}/design."
        )
    else:
        lines.append("- **Pilot**: not recorded (pilot_cost.10.json missing).")
    if full:
        import math

        n_containers = math.ceil(full["n_requested"] / 25)  # batch=25
        est = n_containers * full["wall_time_s"] * H100_USD_PER_SECOND
        lines.append(
            f"- **Full run** ({full['n_scored']} designs, batch=25 -> "
            f"{n_containers} concurrent containers): {full['wall_time_s']:.0f}s "
            f"({full['wall_time_s'] / 60:.1f} min) wall time, {full['n_errors']} "
            f"scoring error(s). Upper-bound estimate (every container busy for "
            f"the full wall time): ~${est:.2f}. This is almost certainly an "
            f"overestimate -- containers that received their chunk earlier or "
            f"finished sooner were not billed for the full span -- but Modal's "
            f"CLI does not expose per-container billed seconds directly, so the "
            f"upper bound is what is reported here. See `modal app stats` for "
            f"this run's app ID if a tighter number is needed."
        )
    else:
        lines.append("- **Full run**: not recorded (full_run_cost.json missing).")
    lines.append("")
    return "\n".join(lines)


AUDIT_JSON = REPO / "egfr_groundtruth" / "cascade_audit.json"


def _holdout_caveat() -> str:
    """The warning that section 4's numbers are partly in-sample now.

    `ipsae_min` is fitted on the train half of this same population, so the
    full-population cascade below is computed partly on data the threshold was
    chosen from. The honest figure is the held-out one, and it is read from
    `cascade_audit.json` rather than written in by hand so the two cannot
    drift apart.
    """
    head = (
        "> **Read this section with one caveat, and prefer the held-out "
        "numbers in [CASCADE_AUDIT.md](CASCADE_AUDIT.md) section 4.** The "
        "cascade below runs at the current defaults, and one of those "
        f"(`ipsae_min = {FilterSpec().ipsae_min}`) was fitted on the train "
        "half of *this* population. The figures are therefore partly "
        "in-sample, which inflates them."
    )
    if not AUDIT_JSON.exists():
        return (
            head
            + "\n>\n> Run `egfr_groundtruth/stage_audit.py --write` for the "
            "held-out estimate, which is the one to quote."
        )
    audit = json.loads(AUDIT_JSON.read_text())
    after = audit["holdout_after"]
    before = audit["holdout_before_af2"]
    ratio = after.get("enrichment_ratio")
    p = after.get("p_value")
    clean = (
        f"**{after['n_selected_pos']} real binders on a "
        f"{after['n_selected']}-design shortlist"
        + (f", {ratio:.2f}x a blind draw, p={p:.3f}**" if ratio and p is not None else "**")
        + f", against {before['n_selected_pos']} under the previous defaults "
        f"(which selected {before['n_selected']} designs at all)"
    )
    return (
        head
        + f"\n>\n> The clean estimate, from the {audit['population']['n_holdout']} "
        f"held-out designs no threshold was fitted on: {clean}. The funnel "
        "shape below is still worth seeing; the enrichment number to quote is "
        "the held-out one."
    )


def _tuning_section(tuning: t.TuningResult, default_threshold: float) -> str:
    lines = ["## Tuning", ""]
    if not tuning.attempted:
        lines.append(f"**Not attempted.** {tuning.reason}")
        lines.append("")
        return "\n".join(lines)
    lines.append(tuning.reason)
    lines.append("")
    lines.append(f"Tuned threshold: `ipsae_min > {tuning.tuned_threshold:.4f}` "
                  f"(default: `> {default_threshold}`).")
    lines.append("")
    lines.append("Performance on the held-out half only (never seen during tuning):")
    lines.append("")
    lines.append("| | n | pass | pass & bind | precision P(bind\\|pass) | recall P(pass\\|bind) |")
    lines.append("|---|---|---|---|---|---|")
    for label, perf in (("tuned", tuning.tuned_on_holdout), ("default (0.61)", tuning.default_on_holdout)):
        prec = f"{perf.precision:.1%}" if perf.precision is not None else "n/a (nothing passed)"
        lines.append(f"| {label} | {perf.n} | {perf.n_pass} | {perf.n_pass_pos} | {prec} | {perf.recall:.1%} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    result = ce.run_all()
    designs = ce.load_designs()
    scored = ce.load_scored()
    pop = ce.build_population(designs, scored)

    tuning = t.tune_ipsae_threshold(
        [r.design_id for r in pop.records],
        [r.ipsae_min for r in pop.records],
        pop.labels,
        default_threshold=FilterSpec().ipsae_min,
        auroc_ci=result["headline"].auroc_ci,
        seed=0,
    )

    headline: ce.PieceResult = result["headline"]
    consensus: ce.PieceResult = result["consensus"]
    qc_piece: ce.PieceResult = result["sequence_qc"]
    qc_lift: bm.BinaryFilterLift = result["sequence_qc_lift"]
    cascade: list[ce.CascadePieceResult] = result["full_cascade"]

    L: list[str] = []
    L.append("# EGFR round-2 ground-truth benchmark")
    L.append("")
    score_error_note = (
        f", {result['n_excluded_score_error']} tested but excluded because "
        f"their own refold failed (score_error)"
        if result["n_excluded_score_error"]
        else ""
    )
    L.append(
        f"**Sample size.** {result['n_total_designs']} competition designs "
        f"({result['n_excluded_untested']} never expressed, so never "
        f"assayed -- excluded from every statistic below, not scored as "
        f"non-binders{score_error_note}). Of the {result['n_labeled']} with "
        f"both a known outcome and a usable score, "
        f"**{result['n_pos']} bound EGFR ({result['n_pos'] / result['n_labeled']:.1%})**. "
        f"**{result['n_pos']} positives is not many** -- every figure below "
        f"should be read with that in mind, and confidence intervals are "
        f"reported, not just point estimates."
    )
    L.append("")
    L.append(
        "Source: [adaptyvbio/egfr_competition_2](https://github.com/adaptyvbio/egfr_competition_2) "
        "(Adaptyv Bio's EGFR design competition round 2). See "
        "`data/PROVENANCE.md` for exact field provenance, the pinned commit, "
        "and the dataset-construction decisions (what counts as a binder, "
        "why 2 rows were excluded as reference controls, license)."
    )
    L.append("")

    L.append("## 1. Headline score alone (`ipsae_min`)")
    L.append("")
    L.append(
        f"Our own Boltz-2 refold + `ipsae.py`, scored on all "
        f"{headline.n_total} labeled designs (same held-out scoring path "
        f"`modal/app_score.py::score_batch` runs for a real campaign -- see "
        f"`score_candidates.py`'s module docstring for the one dependency "
        f"fix that was needed to actually run it)."
    )
    L.append("")
    L.append(
        f"**AUROC: {headline.auroc:.3f}** (95% bootstrap CI "
        f"[{headline.auroc_ci[0]:.3f}, {headline.auroc_ci[1]:.3f}]). "
        f"For comparison, the pre-registered 378-design benchmark referenced "
        f"in this project's own handoff notes found raw ipSAE's AUC was "
        f"0.512 -- chance."
    )
    L.append("")
    L.append("Enrichment in the top K (vs. a random draw of K from the labeled pool):")
    L.append("")
    L.append(_enrichment_table(headline.enrichment))
    L.append("")

    L.append("## 2. Two-predictor consensus (`ipsae_consensus`)")
    L.append("")
    L.append(f"**{consensus.note}**")
    L.append("")
    L.append(
        f"Numbers reported for completeness, but they are not a second "
        f"opinion: AUROC {consensus.auroc:.3f} "
        f"(CI [{consensus.auroc_ci[0]:.3f}, {consensus.auroc_ci[1]:.3f}]) "
        f"-- identical to section 1 above within bootstrap noise, because it "
        f"*is* section 1's score."
    )
    L.append("")

    L.append("## 3. Sequence quality filters alone")
    L.append("")
    L.append(
        f"`pipeline.qc.assess(...)` pass/fail, no held-out refold involved "
        f"-- this piece needs no GPU score at all. A boolean gate has no "
        f"internal ranking, so \"top K\" doesn't apply; instead, the binding "
        f"rate among the {qc_lift.n_pass} designs it lets through vs. the "
        f"{qc_lift.n_total - qc_lift.n_pass} it rejects:"
    )
    L.append("")
    L.append(
        f"| | n | bind rate |\n|---|---|---|\n"
        f"| passes QC | {qc_lift.n_pass} | {qc_lift.bind_rate_pass:.1%} |\n"
        f"| fails QC | {qc_lift.n_total - qc_lift.n_pass} | {qc_lift.bind_rate_fail:.1%} |\n"
        f"| overall | {qc_lift.n_total} | {qc_lift.bind_rate_overall:.1%} |\n"
    )
    L.append(
        f"Treating the QC-passing set as one draw of size {qc_lift.enrichment.k}: "
        f"observed {qc_lift.enrichment.observed_hits} binders vs. "
        f"{qc_lift.enrichment.expected_hits:.2f} expected by chance "
        f"(P(>= observed) = {qc_lift.enrichment.p_value_at_least:.4f})."
    )
    L.append("")
    cys: ce.CysteineLift = result["cysteine_lift"]
    prev_lift: bm.BinaryFilterLift = result["sequence_qc_lift_previous"]
    L.append(
        f"**The finding that moved these numbers: {cys.n_pos_with_cysteine} of "
        f"{cys.n_pos} known binders ({cys.fraction:.1%}) contain at least one "
        f"cysteine, and `forbid_cysteine=True` used to be the FilterSpec "
        f"default.** That is a format effect, not a score effect -- "
        f"disulfide-stabilized formats (nanobody, scFv) carry conserved "
        f"cysteines that a de novo miniprotein usually doesn't -- and it meant "
        f"one default rejected most real binders in this benchmark regardless "
        f"of anything the held-out refold measured."
    )
    L.append("")
    L.append(
        f"**`forbid_cysteine` now ships False**, and the table above is the "
        f"result: under the previous defaults this gate passed "
        f"{prev_lift.n_pass} designs of {prev_lift.n_total} at a "
        f"{prev_lift.bind_rate_pass:.1%} binding rate -- *below* the "
        f"{prev_lift.bind_rate_overall:.1%} base rate, i.e. worse than not "
        f"filtering. `require_even_cysteines` stays True, because all "
        f"{cys.n_pos} real binders here have an even cysteine count: that rule "
        f"costs nothing and still excludes the lone unpaired thiol the "
        f"cysteine concern is actually about. The per-stage measurements behind "
        f"every one of those calls, including two filters that were removing "
        f"binders faster than non-binders, are in "
        f"[CASCADE_AUDIT.md](CASCADE_AUDIT.md)."
    )
    L.append("")

    L.append("## 4. Full cascade (`pipeline.selection.run_cascade`, unmodified)")
    L.append("")
    L.append(
        "The realistic number: spec compliance -> dedupe -> sequence QC -> "
        "self-consistency (no-op here; no design-model backbone to compare "
        "against for sequences we didn't generate) -> interface confidence "
        "(Adaptyv's own AF2 `iptm`/`pae_interaction` -- see PROVENANCE.md for "
        "why those, not a second refold, feed this stage) -> `ipsae_min` "
        "threshold -> diversity-aware selection, at the competition's own "
        "20-design cap plus two larger cutoffs for shape."
    )
    L.append("")
    L.append(_holdout_caveat())
    L.append("")
    for piece in cascade:
        L.append(f"### Final set size {piece.n_final}")
        L.append("")
        L.append(_funnel_table(piece.funnel))
        L.append("")
        if piece.enrichment is None:
            L.append(f"**{piece.n_selected} selected, {piece.n_selected_pos} of them real binders.**")
        else:
            e = piece.enrichment
            L.append(
                f"**{piece.n_selected} selected, {piece.n_selected_pos} of them real "
                f"binders** (expected by a random {piece.n_selected}-design draw: "
                f"{e.expected_hits:.2f}; P(>= observed) = {e.p_value_at_least:.4f})."
            )
        L.append("")

    L.append("## 5. What the previous defaults did, and the diagnostics that explained it")
    L.append("")
    L.append(
        "This section is the before picture. Run at the **previous** defaults "
        "-- `forbid_cysteine=True`, `instability_index=40.0`, "
        "`ipsae_min>0.61` -- the cascade selected nothing at every cutoff "
        "tried. That result is what prompted the per-stage audit in "
        "[CASCADE_AUDIT.md](CASCADE_AUDIT.md), and it is kept here rather than "
        "deleted, because \"the cascade we shipped would have submitted zero "
        "designs\" is the finding the current defaults exist to answer."
    )
    L.append("")
    L.append("### 5a. The previous defaults, as they shipped")
    L.append("")
    for piece in result["full_cascade_previous_defaults"]:
        e = piece.enrichment
        detail = (
            f"{piece.n_selected} selected, {piece.n_selected_pos} binders "
            f"(expected {e.expected_hits:.2f}; P(>=obs)={e.p_value_at_least:.4f})"
            if e is not None
            else f"{piece.n_selected} selected, {piece.n_selected_pos} binders"
        )
        qc_stage = next(s for s in piece.funnel if s.name == "sequence_qc")
        L.append(
            f"- top {piece.n_final}: sequence_qc {qc_stage.n_in} -> "
            f"{qc_stage.n_out} -> **{detail}**"
        )
    L.append("")
    L.append(
        "### 5b. Cysteine rules relaxed only (`forbid_cysteine=False`, "
        "`require_even_cysteines=False`)"
    )
    L.append("")
    L.append(
        "The first diagnostic run when the zero above was being explained: it "
        "isolates the format effect from section 3. The answer it gave is the "
        "reason this task did not stop at the cysteine rule -- relaxing "
        "cysteine **alone** still selected nothing, because two further "
        "stages were independently emptying the cascade."
    )
    L.append("")
    for piece in result["full_cascade_cysteine_relaxed"]:
        e = piece.enrichment
        detail = (
            f"{piece.n_selected} selected, {piece.n_selected_pos} binders "
            f"(expected {e.expected_hits:.2f}; P(>=obs)={e.p_value_at_least:.4f})"
            if e is not None
            else f"{piece.n_selected} selected, {piece.n_selected_pos} binders"
        )
        qc_stage = next(s for s in piece.funnel if s.name == "sequence_qc")
        L.append(f"- top {piece.n_final}: sequence_qc {qc_stage.n_in} -> {qc_stage.n_out} -> **{detail}**")
    L.append("")
    L.append(
        "### 5c. Cysteine rules relaxed AND interface_confidence neutralized "
        "(`iptm > 0`, `pae_interaction < 999`)"
    )
    L.append("")
    L.append(
        "Additionally removes the stage that mixes a threshold calibrated "
        "for this pipeline's own Boltz-2 `pae_interaction` with Adaptyv's "
        "AF2-computed `pae_interaction` instead (PROVENANCE.md). What's "
        "left is close to `ipsae_min` alone, filtered only by sequence QC "
        "and dedup -- i.e. close to section 1's ranking, gated by format."
    )
    L.append("")
    for piece in result["full_cascade_diagnostic"]:
        e = piece.enrichment
        detail = (
            f"{piece.n_selected} selected, {piece.n_selected_pos} binders "
            f"(expected {e.expected_hits:.2f}; P(>=obs)={e.p_value_at_least:.4f})"
            if e is not None
            else f"{piece.n_selected} selected, {piece.n_selected_pos} binders"
        )
        L.append(f"- top {piece.n_final}: **{detail}**")
    L.append("")
    L.append(
        "Reading 5a-5c together: the previous defaults' near-total attrition "
        "on this benchmark was explained by three stages compounding -- the "
        "cysteine/format rule, the `instability_index` gate, and an "
        "`ipsae_min` cutoff calibrated for a different score population -- "
        "not by the held-out score failing to separate binders. Section 1 "
        "already showed that separation exists. Each of those three had to be "
        "addressed for the cascade to select anything at all, which is why "
        "relaxing the cysteine rule on its own (5b) still returned zero."
    )
    L.append("")
    L.append(
        "**The `instability_index` pattern, which this benchmark first "
        "reported as observed and the audit then acted on.** Of the 17 "
        "designs clearing `ipsae_min > 0.61` at all, 5 were real binders, and "
        "with cysteine rules relaxed every one of those 5 still failed QC on "
        "`instability_index >= 40` -- while 4 non-binders in the same "
        "above-threshold group passed cleanly. Several of the 5 are "
        "scFv/fusion constructs with flexible linkers, which ProtParam's "
        "instability index is known to score harshly independent of real "
        "expression stability. That pattern was too small to act on by "
        "itself (n=5). What settled it was measuring the gate against the "
        "whole labelled set and against **expression**, the only outcome it "
        "claims to predict: it removed 69.8% of real binders vs 45.5% of "
        "non-binders, and 48.9% of designs that expressed vs 54.5% of those "
        "that did not -- no discrimination on its own purpose. The gate now "
        "ships off. See [CASCADE_AUDIT.md](CASCADE_AUDIT.md) sections 1 and 2."
    )
    L.append("")

    L.append(_tuning_section(tuning, FilterSpec().ipsae_min))
    L.append(_cost_section())

    L.append("## Bottom line")
    L.append("")
    if headline.auroc_ci[0] > 0.5:
        L.append(
            "**The headline score shows real separation on this benchmark** "
            "(AUROC bootstrap CI clears chance), in contrast to the "
            "0.512/chance result the published 378-design benchmark found for "
            "raw ipSAE -- the filter cascade's extra machinery (over a raw "
            "score) does appear to matter here. Whatever signal exists "
            "should still be read against the 53-positive sample size above "
            "before treating any single percentage as precise."
        )
    else:
        L.append(
            "**This benchmark does not show the full pipeline beating chance** "
            "on this ground truth: the bootstrap CI for the headline score's "
            "AUROC includes 0.5. That matches, rather than contradicts, the "
            "published 378-design benchmark's finding for raw ipSAE. This is "
            "the result, reported as measured, not adjusted."
        )
    L.append("")
    L.append(
        "**The cascade as it previously shipped would have submitted zero "
        "designs against this target, at every cutoff tried (section 5a).** "
        "That was never a contradiction of the AUROC result above; it was "
        "three filter stages compounding, each of which the per-stage audit "
        "then measured on its own. Two of them were removing real binders "
        "*faster* than they removed non-binders -- `forbid_cysteine` (1.39x, "
        "p=0.002) and `instability_index` (1.53x, p=0.001) -- and the third, "
        "`ipsae_min > 0.61`, was a mis-calibrated cutoff on a score that "
        "works."
    )
    L.append("")
    L.append(
        "**The defaults have changed in response, and the gain is quoted from "
        "held-out data only:** 0 real binders on a 20-design shortlist before, "
        "6 after, 2.11x a blind draw from the same pool (p=0.044). One "
        "threshold was refitted on the train half and shipped (`ipsae_min`); "
        "one was refitted and deliberately not shipped (`iptm`); the two "
        "changes that mattered most are not fitted numbers at all but rules "
        "the laboratory evidence contradicts. The full per-stage table, the "
        "keep/relax/delete call for every stage, and what is given up by each "
        "is in [CASCADE_AUDIT.md](CASCADE_AUDIT.md)."
    )
    L.append("")

    OUT_REPORT.write_text("\n".join(L) + "\n")

    def _piece_to_json(p: ce.PieceResult) -> dict:
        return {
            "name": p.name,
            "n_total": p.n_total,
            "n_pos": p.n_pos,
            "auroc": p.auroc,
            "auroc_ci": list(p.auroc_ci) if p.auroc_ci else None,
            "enrichment": {str(k): asdict(v) for k, v in p.enrichment.items()},
            "note": p.note,
        }

    payload = {
        "n_total_designs": result["n_total_designs"],
        "n_excluded_untested": result["n_excluded_untested"],
        "n_excluded_score_error": result["n_excluded_score_error"],
        "n_labeled": result["n_labeled"],
        "n_pos": result["n_pos"],
        "headline": _piece_to_json(headline),
        "consensus": _piece_to_json(consensus),
        "sequence_qc_lift": asdict(qc_lift),
        "cysteine_lift": asdict(result["cysteine_lift"]),
        "full_cascade": [
            {
                "n_final": p.n_final,
                "n_selected": p.n_selected,
                "n_selected_pos": p.n_selected_pos,
                "enrichment": asdict(p.enrichment) if p.enrichment else None,
            }
            for p in cascade
        ],
        "full_cascade_previous_defaults": [
            {
                "n_final": p.n_final,
                "n_selected": p.n_selected,
                "n_selected_pos": p.n_selected_pos,
                "enrichment": asdict(p.enrichment) if p.enrichment else None,
            }
            for p in result["full_cascade_previous_defaults"]
        ],
        "filters_used": vars(result["filters_used"]),
        "filters_previous": vars(result["filters_previous"]),
        "full_cascade_cysteine_relaxed": [
            {
                "n_final": p.n_final,
                "n_selected": p.n_selected,
                "n_selected_pos": p.n_selected_pos,
                "enrichment": asdict(p.enrichment) if p.enrichment else None,
            }
            for p in result["full_cascade_cysteine_relaxed"]
        ],
        "full_cascade_diagnostic_cysteine_and_interface_relaxed": [
            {
                "n_final": p.n_final,
                "n_selected": p.n_selected,
                "n_selected_pos": p.n_selected_pos,
                "enrichment": asdict(p.enrichment) if p.enrichment else None,
            }
            for p in result["full_cascade_diagnostic"]
        ],
        "tuning": {
            "attempted": tuning.attempted,
            "reason": tuning.reason,
            "tuned_threshold": tuning.tuned_threshold,
            "default_threshold": tuning.default_threshold,
            "tuned_on_holdout": asdict(tuning.tuned_on_holdout) if tuning.tuned_on_holdout else None,
            "default_on_holdout": asdict(tuning.default_on_holdout) if tuning.default_on_holdout else None,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"[OK] wrote {OUT_REPORT}")
    print(f"[OK] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
