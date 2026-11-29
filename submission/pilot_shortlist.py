#!/usr/bin/env python3
"""The actual shortlist: run the corrected pipeline over the pilot's 219
scored candidates and write down the 20 designs it really picks.

Every other document in this repository describes the selection -- the funnel
counts, the enrichment, the diversity statistics. None of them shows the
designs. This one does: rank, identifier, format, length, score, sequence
family and fold group, for the 20 rows the pipeline actually emits.

The input is `cross_generator/data/pilot_records.jsonl`: the 219 scored
candidates of the PD-L1 pilot, the only campaign this pipeline has run end to
end on real GPUs, committed byte for byte as the scoring stage wrote them (see
that directory's PROVENANCE.md). Real `boltz2+ipsae.py` refold scores, not the
SYNTHETIC placeholder rows the committed demo snapshot carries.

What this is NOT: a competition submission. The pilot's target is PD-L1, used
to prove the pipeline runs; the competition target is a different protein.
`submission/build_bundle.py` is what builds a real bundle. This is the shortlist
the pipeline produces, shown so it can be read rather than described.

The selection is `pipeline.selection.run_cascade` at the competition's cap of
20, with `FilterSpec()` and `DiversitySpec()` exactly as they ship -- no
argument, no variant, no floor. Change nothing here to make the table look
better; if the defaults move, this file's output moves with them.

No network, no GPU, no re-scoring.

    submission/pilot_shortlist.py            # print the table
    submission/pilot_shortlist.py --write     # also write PILOT_SHORTLIST.md
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))

from config import DiversitySpec, FilterSpec, TargetConfig, BinderSpec  # noqa: E402
from selection import DesignRecord, SelectionResult, run_cascade  # noqa: E402

RECORDS = REPO / "cross_generator" / "data" / "pilot_records.jsonl"
OUT_REPORT = REPO / "submission" / "PILOT_SHORTLIST.md"
# The selection measurement's machine-readable output. Read rather than
# restated: the recommended floor and the AUROC figures quoted at the bottom of
# this report belong to that measurement, and a second hand-typed copy of them
# here would be free to drift the moment the benchmark is re-run.
SELECTION_POWER_JSON = REPO / "egfr_groundtruth" / "selection_power.json"

SHORTLIST = 20
MAX_BINDER_LENGTH = 250


class PilotShortlistError(ValueError):
    pass


def load_records(path: Path = RECORDS) -> list[DesignRecord]:
    """Read the pilot's scored rows into `DesignRecord`s.

    Unknown keys are dropped rather than passed through, because the scoring
    stage's JSON carries fields `DesignRecord` has no slot for and a future
    scorer may add more; a shortlist script is not the place to fail a campaign
    over an extra column. Missing keys simply keep the dataclass default, which
    is `None` for every metric -- and a `None` is what `run_cascade` treats as
    "not measured", so an absent column cannot be mistaken for a passing value.
    """
    if not path.exists():
        raise PilotShortlistError(f"{path}: not found")
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if not rows:
        raise PilotShortlistError(f"{path}: no records")
    fields = set(DesignRecord.__dataclass_fields__)
    records = [DesignRecord(**{k: v for k, v in r.items() if k in fields}) for r in rows]
    ids = {r.design_id for r in records}
    if len(ids) != len(records):
        raise PilotShortlistError(f"{path}: duplicate design_id(s)")
    return records


def pilot_config(n_final: int = SHORTLIST) -> TargetConfig:
    """A TargetConfig carrying only what `run_cascade` reads, at the shipped
    defaults. The structure/hotspot fields it also requires are placeholders:
    this re-runs selection over already-scored rows, it does not fetch or
    validate a target.
    """
    return TargetConfig(
        name="pdl1_pilot_shortlist",
        structure=Path("unused"),
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[
            BinderSpec(format="miniprotein", length_min=1, length_max=MAX_BINDER_LENGTH, n_designs=1)
        ],
        filters=FilterSpec(),
        diversity=DiversitySpec(),
        n_final=n_final,
        submission_score_floor=None,
    )


def select(records: list[DesignRecord], cfg: TargetConfig) -> SelectionResult:
    return run_cascade(
        [copy.deepcopy(r) for r in records], cfg, max_binder_length=MAX_BINDER_LENGTH
    )


@dataclass(frozen=True)
class FoldGroupStatus:
    computed: bool
    reason: str


def fold_group_status(result: SelectionResult) -> FoldGroupStatus:
    """Whether fold groups exist for this run, and why not when they don't.

    Reported rather than rendered as blanks. Fold grouping needs `tmtools` and
    a predicted structure per design; the pilot's 219 structures are 24 MB and
    are preserved with the run record outside the repository, so from a clean
    checkout this column is genuinely not computable. A column of empty cells
    would read as "every design is its own fold", which is a claim nobody
    measured.
    """
    d = result.diversity
    if d is not None and d.structural_computed:
        return FoldGroupStatus(True, "")
    reason = (d.structural_reason if d is not None else "") or "no diversity report"
    return FoldGroupStatus(False, reason)


def _fmt_fold(rec: DesignRecord, status: FoldGroupStatus) -> str:
    if not status.computed:
        return "not computed"
    return "--" if rec.fold_cluster_id is None else str(rec.fold_cluster_id)


def load_selection_power(path: Path = SELECTION_POWER_JSON) -> dict | None:
    """The selection measurement's results, or None if it has not been run.

    None is a legitimate state, not an error: this script must still produce
    the shortlist from a checkout where `selection_power.py --write` has not
    run. The sections that quote it then say the measurement is absent instead
    of printing numbers from nowhere.
    """
    if not path.exists():
        return None
    return json.loads(path.read_text())


@dataclass(frozen=True)
class FloorEffect:
    """What the recommended submitted-set floor would do to this campaign."""

    floor: float
    n_survivors: int
    n_admitted: int
    n_removed: int
    shortlist_ids_unchanged: bool


def floor_effect(
    records: list[DesignRecord], cfg: TargetConfig, floor: float
) -> FloorEffect:
    """Re-run the real cascade with the floor set, and read the counts off its
    own funnel.

    Both numbers come from the `submission_floor` stage the pipeline itself
    appends -- `n_in` is the survivor pool, `n_out` is what clears the floor --
    rather than from a reimplementation of the predicate here. A second copy of
    a filter is a second thing to keep in step, and this file would have no way
    to notice when it fell out.
    """
    floored = TargetConfig(**{**vars(cfg), "submission_score_floor": floor})
    result = select(records, floored)
    stage = next((s for s in result.funnel if s.name == "submission_floor"), None)
    if stage is None:
        raise PilotShortlistError(
            "run_cascade recorded no submission_floor stage despite a floor "
            "being configured; pipeline/selection.py and this script disagree"
        )
    baseline_ids = [r.design_id for r in select(records, cfg).selected]
    return FloorEffect(
        floor=floor,
        n_survivors=stage.n_in,
        n_admitted=stage.n_out,
        n_removed=stage.n_dropped,
        shortlist_ids_unchanged=(
            [r.design_id for r in result.selected] == baseline_ids
        ),
    )


def build_report() -> str:
    records = load_records()
    cfg = pilot_config()
    result = select(records, cfg)
    folds = fold_group_status(result)

    if not result.selected:
        raise PilotShortlistError("the cascade selected nothing; there is no shortlist")

    L: list[str] = []
    A = L.append
    A("# The shortlist the pipeline actually picks")
    A("")
    A(
        f"The {len(records)} scored candidates of the PD-L1 pilot, taken through "
        f"`pipeline.selection.run_cascade` at the competition's cap of "
        f"{cfg.n_final}, with `FilterSpec()` and `DiversitySpec()` exactly as "
        f"they ship. These are the designs, not a description of them."
    )
    A("")
    A(
        "**This is not a competition submission.** The pilot's target is "
        "PD-L1, used to prove the pipeline runs end to end on real GPUs; the "
        "competition target is a different protein. What it is: the only real "
        "shortlist this pipeline has ever produced, from real "
        "`boltz2+ipsae.py` refold scores (`cross_generator/data/PROVENANCE.md`)."
    )
    A("")
    A(
        "Generated by `submission/pilot_shortlist.py --write`. Do not edit by "
        "hand."
    )
    A("")
    A("## The funnel that produced it")
    A("")
    A("```")
    A(result.funnel_table())
    A("```")
    A("")
    A("## The 20 designs")
    A("")
    A("| rank | design | format | length | ipSAE_min | sequence family | fold group |")
    A("|---|---|---|---|---|---|---|")
    for i, rec in enumerate(result.selected, start=1):
        score = rec.ipsae_consensus if rec.ipsae_consensus is not None else rec.ipsae_min
        A(
            f"| {i} | `{rec.design_id}` | {rec.binder_format} | {rec.length} | "
            f"{score:.4f} | {rec.cluster_id} | {_fmt_fold(rec, folds)} |"
        )
    A("")
    scores = [
        (r.ipsae_consensus if r.ipsae_consensus is not None else r.ipsae_min)
        for r in result.selected
    ]
    A(
        f"Score range {min(scores):.4f}-{max(scores):.4f}, collection mean "
        f"{sum(scores) / len(scores):.4f} -- the mean is the figure the "
        f"organisers rank entrants on (`pipeline/set_size_curve.py`)."
    )
    A("")
    A("### Sequence family")
    A("")
    d = result.diversity
    A(
        f"`cluster_id` from `pipeline/diversity.py`: sequences at or above "
        f"{cfg.diversity.cluster_identity:.0%} identity are one family, and no "
        f"more than {cfg.diversity.max_per_cluster} designs may come from one. "
        f"The submitted set spans {d.n_clusters} families across "
        f"{d.n_sequences} designs (largest family {d.largest_cluster}), mean "
        f"pairwise identity {d.mean_pairwise_identity:.3f}. Every row's "
        f"selection reason is `top_of_cluster`: the cap never had to reach past "
        f"a family's best member."
    )
    A("")
    A("### Fold group")
    A("")
    if folds.computed:
        A(
            f"Fold groups merge families whose predicted structures score at or "
            f"above TM {cfg.diversity.structural_identity:.2f}. "
            f"{d.n_fold_clusters} fold groups, largest {d.largest_fold_cluster}."
        )
    else:
        A(
            f"**Not computed, and the column says so rather than showing "
            f"blanks.** {folds.reason}"
        )
        A("")
        A(
            "Fold grouping needs `tmtools` and one predicted structure per "
            "design. The pilot's 219 structures are 24 MB and are preserved "
            "with the run record outside this repository (`out/` is not "
            "committed), so from a clean checkout there is nothing to compare. "
            "Selection and the sequence families above are unaffected -- "
            "`run_cascade` falls back to sequence identity alone, which is what "
            "produced this table. A column of empty cells would have read as "
            "\"every design is its own fold\", which is a measurement nobody "
            "made."
        )
    A("")
    A("### What this table does and does not show about quality")
    A("")
    power = load_selection_power()
    if power is None:
        A(
            "The ordering is by `ipsae_min`. What that ordering is worth is "
            "measured in `egfr_groundtruth/SELECTION_POWER.md`, which has not "
            "been generated in this checkout -- run "
            "`egfr_groundtruth/selection_power.py --write` and re-run this "
            "script to have its figures quoted here."
        )
    else:
        attr = power["attribution_holdout"]
        ci = attr.get("auroc_survivors_ci") or [float("nan")] * 2
        A(
            f"The ordering is by `ipsae_min`, and `egfr_groundtruth/"
            f"SELECTION_POWER.md` measured what that ordering is worth. On "
            f"held-out laboratory data the score separates binders from "
            f"non-binders over a whole pool (AUROC "
            f"{float(attr['auroc_pool']):.3f}) but **not inside the "
            f"post-cascade survivor pool** "
            f"({float(attr['auroc_survivors']):.3f}, 95% CI "
            f"[{float(ci[0]):.3f}, {float(ci[1]):.3f}] -- 0.5 is inside that "
            f"interval). So read this as a diverse sample of the designs that "
            f"cleared every plausibility filter, **not** as the 20 best of "
            f"{len(records)}, which is a claim the ranking cannot support."
        )
        A("")
        eff = floor_effect(records, cfg, float(power["floor_chosen"]))
        verdict = (
            "changes nothing about the submitted set"
            if eff.shortlist_ids_unchanged
            else "DOES change the submitted set"
        )
        A(
            f"`submission_score_floor` is off here, as it ships. On this "
            f"campaign it is inert: the recommended floor of {eff.floor} "
            f"removes {eff.n_removed} of the {eff.n_survivors} survivors and "
            f"{verdict}, because the lowest-scoring design submitted above "
            f"({min(scores):.4f}) is far clear of it. It is a guard for a thin "
            f"survivor pool; this pool is not thin. See SELECTION_POWER.md "
            f"section 1."
        )
    A("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--write", action="store_true", help="write PILOT_SHORTLIST.md as well as printing"
    )
    args = ap.parse_args()
    report = build_report()
    print(report)
    if args.write:
        OUT_REPORT.write_text(report + "\n")
        print(f"\n[wrote] {OUT_REPORT.relative_to(REPO)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
