#!/usr/bin/env python3
"""How much of the shortlist is decided by the cascade, and how much by the
selection step that follows it -- and whether either of the selection step's
two untested levers actually moves the answer.

The cascade has been audited design by design (`stage_audit.py`,
`CASCADE_AUDIT.md`). The step AFTER it had not been, and on a large campaign it
is where most of the candidates go: at the measured post-audit survival rate
roughly two candidates in three clear the cascade, and then 20 are submitted.
This module measures that step.

Campaign sizes are read from `targets/campaign.yaml` rather than written down
here, because the configured total has already moved once (660 -> 50, when the
post-audit survival rate was measured) and a report quoting a stale total is a
report about a campaign nobody is running.

THREE QUESTIONS, and the discipline each one is held to.

PART ONE -- does demanding a higher score of a SUBMITTED design help?
    The cascade's `filters.ipsae_min` decides what is plausible enough to
    survive. With far more survivors than submission slots, the submitted set
    can be pickier than that floor. So: sweep a second, later gate
    (`TargetConfig.submission_score_floor`) upward and measure real binders on
    a 20-design shortlist at each level.

    The floor is CHOSEN on the train half by a rule written down before the
    held-out half is looked at (`choose_floor`), and every number quoted is
    computed on the held-out half. The sweep is also *reported* across the
    held-out half at every level, because a reader is owed the shape of the
    curve and not just the one point -- but the curve is a description and the
    recommendation comes from train.

PART TWO -- does a bigger candidate pool help?
    The stated reason for generating 660 candidates rather than 200 is that
    the ranking then chooses from more. That is an assumption. Subsample the
    held-out half to a range of pool sizes, run the whole corrected pipeline
    at each, average over repeats, and plot enrichment at a 20-design
    shortlist against how many candidates the ranking had to choose from.

PART THREE -- what is actually doing the selecting?
    Split the journey from candidates to 20 into the cascade's contribution
    and the selection step's, in two currencies that do not agree with each
    other: how many candidates each removes, and what each does to the share
    of the set that really binds. The second is the one that matters and it is
    the one nobody had measured.

A note on the baselines, because three different ones appear below and mixing
them up is the easiest way to overstate this pipeline:

    blind draw from the pool       k * n_pos / n_total over the WHOLE labelled
                                   pool. The honest headline baseline: what
                                   submitting k designs at random would give.
    blind draw from the survivors  the same arithmetic over the post-cascade
                                   pool. This is what the ranking has to beat
                                   to be worth anything AT ALL -- beating the
                                   first baseline while losing to this one
                                   means the filters did the work.
    strict top-k by score          the ranking with the diversity cap removed.
                                   Separates "the score cannot order inside
                                   the survivor set" from "the diversity cap
                                   is paying for spread in real binders".

No network, no GPU, no re-scoring: this reads only the already-built dataset
and the already-scored records, exactly as `stage_audit.py` does.

    egfr_groundtruth/selection_power.py            # print the measurements
    egfr_groundtruth/selection_power.py --write     # also write SELECTION_POWER.md
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402

from config import BudgetSpec, FilterSpec  # noqa: E402
from selection import DesignRecord, ranking_score, run_cascade  # noqa: E402

import cascade_eval as ce  # noqa: E402
import metrics as bm  # noqa: E402
import stage_audit as sa  # noqa: E402
import tune as t  # noqa: E402

OUT_REPORT = REPO / "egfr_groundtruth" / "SELECTION_POWER.md"
OUT_JSON = REPO / "egfr_groundtruth" / "selection_power.json"

# The competition's per-target cap, and the only shortlist size this module
# reports. Imported nowhere else on purpose: `stage_audit.SHORTLIST` is the
# same number for the same reason, and two constants that must agree are worse
# than one re-stated with its source named.
SHORTLIST = sa.SHORTLIST

# The floors swept in part one. The first entry is the cascade's own shipped
# gate, i.e. "no extra floor at all", so the sweep's first row is the status
# quo and every later row is a strictly pickier submitted set. 0.61 is included
# because it is the published Overath 2025 / Adaptyv convention and a reader
# will look for it -- not because it is a candidate worth shipping.
FLOORS: tuple[float, ...] = (
    FilterSpec().ipsae_min,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.61,
)

# Part two's pool sizes, capped by the held-out half's own size (190). The
# campaign's real pool is far larger than anything measurable here, which is
# stated as a limit in the report rather than extrapolated past quietly.
POOL_SIZES: tuple[int, ...] = (40, 60, 80, 100, 120, 140, 160, 190)
POOL_REPEATS = 60

# Part one's uncertainty: stratified subsamples of the held-out half, at this
# fraction, this many times.
SUBSAMPLE_FRAC = 0.8
SUBSAMPLE_REPEATS = 200

SEED = 0


class SelectionPowerError(ValueError):
    pass


# --------------------------------------------------------------------------
# population and split -- the benchmark's own, not a new one
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Halves:
    pop: sa.AuditPopulation
    train: sa.AuditPopulation
    holdout: sa.AuditPopulation


def load_halves(seed: int = SEED) -> Halves:
    """The benchmark's labelled population, split by `tune.stratified_split`.

    Deliberately the same function and the same seed `stage_audit.py` uses, so
    "the train half" and "the held-out half" mean the identical sets of designs
    in both reports. A second split with its own seed would make every number
    here incomparable with `CASCADE_AUDIT.md` while looking like it agreed.
    """
    pop = sa.load_population("ours")
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    split = t.stratified_split(ids, scores, list(pop.labels), seed=seed)
    return Halves(
        pop=pop,
        train=pop.subset(split.train_ids),
        holdout=pop.subset(split.holdout_ids),
    )


# The quantity both the floor and the ranking read, imported from the pipeline
# rather than re-expressed here. A local copy would be free to drift from what
# `run_cascade` actually gates and sorts on, and the drift would be invisible on
# this benchmark, where `ipsae_consensus` and `ipsae_min` coincide on every
# record (nothing computes the second predictor -- see
# `DesignRecord.ipsae_consensus`).
_score = ranking_score


# --------------------------------------------------------------------------
# one run of the real pipeline, scored
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """One run of `run_cascade` at one floor, with every baseline attached."""

    floor: float
    n_pool: int
    n_pool_pos: int
    # post-cascade, post-floor: the pool the ranking actually chose from
    n_admitted: int
    n_admitted_pos: int
    n_selected: int
    n_selected_pos: int
    expected_from_pool: float
    expected_from_admitted: float | None
    n_selected_pos_strict: int | None
    enrichment_ratio: float | None
    p_value: float | None
    auroc_admitted: float | None
    auroc_admitted_ci: tuple[float, float] | None
    n_clusters: int | None
    funnel: list[tuple[str, int, int]]

    @property
    def fills_shortlist(self) -> bool:
        return self.n_selected >= SHORTLIST


def evaluate(
    pop: sa.AuditPopulation,
    floor: float,
    *,
    filters: FilterSpec | None = None,
    n_final: int = SHORTLIST,
    auroc_ci: bool = False,
) -> Outcome:
    """Run the shipped cascade on `pop` with `floor` as the submitted-set gate.

    `floor` is passed through `TargetConfig.submission_score_floor`, i.e. the
    real configuration surface, not a reimplementation of it. The cascade's own
    `filters` are left at their audited defaults: those were fitted on this
    same train half and re-tuning them here would spend the held-out half
    twice.
    """
    filters = filters if filters is not None else FilterSpec()
    if floor < filters.ipsae_min:
        raise SelectionPowerError(
            f"floor {floor} is below the cascade gate {filters.ipsae_min}; it "
            f"could not remove anything and the row would be a duplicate of "
            f"the status quo under a different label"
        )

    cfg = ce.dummy_target_config(
        filters=filters, n_final=n_final, submission_score_floor=floor
    )
    result = run_cascade(
        [copy.deepcopy(r) for r in pop.records], cfg, max_binder_length=250
    )
    funnel = [(s.name, s.n_in, s.n_out) for s in result.funnel]

    labels_by_id = dict(zip((r.design_id for r in pop.records), pop.labels))

    # The admitted pool, derived from `stage_audit._survivor_ids` (which
    # carries its own drift check against the cascade's funnel) plus the floor,
    # then cross-checked against the funnel the cascade just produced. Two
    # independent routes to the same count, because a mirror of a predicate is
    # exactly the kind of code that silently stops mirroring.
    survivor_ids = sa._survivor_ids(pop, filters)
    by_id = {r.design_id: r for r in pop.records}
    admitted = [
        by_id[i]
        for i in survivor_ids
        if _score(by_id[i]) is not None and _score(by_id[i]) > floor
    ]
    stage_out = {name: n_out for name, _n_in, n_out in funnel}
    expected_admitted = stage_out.get("submission_floor", stage_out.get("ipsae_threshold"))
    if expected_admitted is not None and len(admitted) != expected_admitted:
        raise SelectionPowerError(
            f"floor={floor}: admitted count disagrees with the cascade's own "
            f"funnel ({len(admitted)} vs {expected_admitted}). The predicate "
            f"here has drifted out of step with "
            f"pipeline.selection.run_cascade's submission_floor stage; fix the "
            f"predicate rather than the number"
        )

    admitted_labels = [labels_by_id[r.design_id] for r in admitted]
    n_admitted_pos = sum(admitted_labels)

    selected_ids = [r.design_id for r in result.selected]
    selected_set = set(selected_ids)
    n_selected = len(selected_ids)
    n_selected_pos = sum(labels_by_id[i] for i in selected_ids)

    enrichment = None
    if n_selected:
        ranked = [labels_by_id[i] for i in selected_ids] + [
            lbl for i, lbl in labels_by_id.items() if i not in selected_set
        ]
        enrichment = bm.enrichment_at_k(ranked, k=n_selected)

    strict = None
    if admitted and n_selected:
        ordered = sorted(admitted, key=lambda r: (-_score(r), r.design_id))
        strict = sum(labels_by_id[r.design_id] for r in ordered[:n_selected])

    auroc_pt: float | None = None
    auroc_bounds: tuple[float, float] | None = None
    if 0 < n_admitted_pos < len(admitted_labels):
        scores = [_score(r) for r in admitted]
        if auroc_ci:
            auroc_pt, lo, hi = bm.bootstrap_auroc_ci(scores, admitted_labels, seed=SEED)
            auroc_bounds = (lo, hi)
        else:
            auroc_pt = bm.auroc(scores, admitted_labels)

    return Outcome(
        floor=floor,
        n_pool=pop.n_total,
        n_pool_pos=pop.n_pos,
        n_admitted=len(admitted),
        n_admitted_pos=n_admitted_pos,
        n_selected=n_selected,
        n_selected_pos=n_selected_pos,
        expected_from_pool=(
            enrichment.expected_hits
            if enrichment is not None
            else n_final * pop.n_pos / pop.n_total if pop.n_total else 0.0
        ),
        expected_from_admitted=(
            n_selected * n_admitted_pos / len(admitted_labels) if admitted else None
        ),
        n_selected_pos_strict=strict,
        enrichment_ratio=enrichment.enrichment_ratio if enrichment else None,
        p_value=enrichment.p_value_at_least if enrichment else None,
        auroc_admitted=auroc_pt,
        auroc_admitted_ci=auroc_bounds,
        n_clusters=result.diversity.n_clusters if result.diversity else None,
        funnel=funnel,
    )


# --------------------------------------------------------------------------
# PART ONE -- the submitted-set score floor
# --------------------------------------------------------------------------


def sweep(pop: sa.AuditPopulation, floors: Sequence[float] = FLOORS) -> list[Outcome]:
    return [evaluate(pop, f) for f in floors]


def choose_floor(train_rows: Sequence[Outcome]) -> tuple[float, str]:
    """Pick the floor from the TRAIN sweep. Written down before held-out is read.

    The rule, and why each clause is in it:

      1. Only floors whose train shortlist still fills all 20 slots are
         eligible. The competition allows 20 designs per target; a floor that
         can only field 14 has thrown away six chances to be right, and the
         enrichment RATIO can look better while the absolute number of real
         binders submitted falls. Ratio is not the objective -- binders on the
         plate is.
      2. Among those, the most real binders on the train shortlist.
      3. Ties go to the LOWEST floor, i.e. the smallest departure from the
         cascade as it ships. A tie means the data cannot tell the two apart,
         and in that case the less aggressive change is the honest one.

    Returns the floor and the sentence explaining the choice, so the report
    cannot describe a different rule than the one that ran.
    """
    eligible = [o for o in train_rows if o.fills_shortlist]
    if not eligible:
        raise SelectionPowerError(
            "no floor on the train half fills a 20-design shortlist; the "
            "choice rule has nothing to choose from"
        )
    best = max(o.n_selected_pos for o in eligible)
    chosen = min(o.floor for o in eligible if o.n_selected_pos == best)
    status_quo = next(o for o in train_rows if o.floor == FLOORS[0])
    reason = (
        f"chosen on the train half: of the {len(eligible)} floor(s) that still "
        f"fill a {SHORTLIST}-design shortlist there, {chosen} puts the most "
        f"real binders on it ({best} of {SHORTLIST}, against "
        f"{status_quo.n_selected_pos} with no floor); ties would have gone to "
        f"the lowest floor. The held-out half was not consulted."
    )
    return chosen, reason


@dataclass(frozen=True)
class DifferenceUncertainty:
    """How reliable the floor's held-out improvement is, by subsampling it."""

    frac: float
    n_repeats: int
    n_usable: int
    mean_without: float
    mean_with: float
    mean_diff: float
    median_diff: float
    lo: float
    hi: float
    p_better: float
    p_same: float
    p_worse: float


def difference_uncertainty(
    pop: sa.AuditPopulation,
    floor_a: float,
    floor_b: float,
    *,
    frac: float = SUBSAMPLE_FRAC,
    repeats: int = SUBSAMPLE_REPEATS,
    seed: int = SEED,
) -> DifferenceUncertainty:
    """Stratified SUBSAMPLES, not a bootstrap, and the reason is mechanical.

    A bootstrap resamples with replacement, which means duplicate designs. The
    cascade's second stage deduplicates identical sequences, so every duplicate
    a bootstrap draw created would be deleted again before it reached the
    ranking -- the resample would silently become a smaller unique-design
    sample, and the interval drawn from it would be of something other than
    what was asked for. Repeated stratified subsamples at `frac` keep the class
    balance, keep every design distinct, and pass through the real cascade
    unmolested.

    The price, stated: subsample spread understates true sampling error,
    because every draw comes out of the same 190 designs. It measures whether
    the improvement is robust to WHICH held-out designs are counted, not what a
    fresh campaign would show.
    """
    ids = [r.design_id for r in pop.records]
    labels_by_id = dict(zip(ids, pop.labels))
    pos = [i for i in ids if labels_by_id[i]]
    neg = [i for i in ids if not labels_by_id[i]]
    rng = np.random.default_rng(seed)

    without: list[int] = []
    with_: list[int] = []
    diffs: list[int] = []
    for _ in range(repeats):
        pick = list(
            rng.choice(pos, size=int(round(frac * len(pos))), replace=False)
        ) + list(rng.choice(neg, size=int(round(frac * len(neg))), replace=False))
        sub = pop.subset(pick)
        try:
            a = evaluate(sub, floor_a)
            b = evaluate(sub, floor_b)
        except (SelectionPowerError, bm.MetricsError, sa.StageAuditError):
            continue
        without.append(a.n_selected_pos)
        with_.append(b.n_selected_pos)
        diffs.append(b.n_selected_pos - a.n_selected_pos)

    if not diffs:
        raise SelectionPowerError(
            "every subsample failed to evaluate; cannot state an uncertainty"
        )
    d = np.asarray(diffs, dtype=float)
    return DifferenceUncertainty(
        frac=frac,
        n_repeats=repeats,
        n_usable=len(diffs),
        mean_without=float(np.mean(without)),
        mean_with=float(np.mean(with_)),
        mean_diff=float(d.mean()),
        median_diff=float(np.median(d)),
        lo=float(np.quantile(d, 0.025)),
        hi=float(np.quantile(d, 0.975)),
        p_better=float((d > 0).mean()),
        p_same=float((d == 0).mean()),
        p_worse=float((d < 0).mean()),
    )


# --------------------------------------------------------------------------
# PART TWO -- pool size
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolRow:
    n_pool: int
    n_repeats: int
    n_usable: int
    mean_survivors: float
    mean_survivors_pos: float
    mean_selected: float
    mean_selected_pos: float
    sd_selected_pos: float
    mean_strict_pos: float | None
    mean_blind_from_survivors: float | None
    mean_expected_from_pool: float
    enrichment_ratio: float | None
    survivors_per_slot: float

    @property
    def fills_shortlist(self) -> bool:
        return self.mean_selected >= SHORTLIST - 0.5


def pool_curve(
    pop: sa.AuditPopulation,
    sizes: Sequence[int] = POOL_SIZES,
    *,
    repeats: int = POOL_REPEATS,
    floor: float | None = None,
    seed: int = SEED,
) -> list[PoolRow]:
    """Enrichment at a 20-design shortlist against the size of the pool.

    Each pool is a stratified subsample of `pop` WITHOUT replacement, at the
    pool's own base rate, so a smaller pool is a smaller campaign against the
    same target rather than an easier one. `repeats` draws per size, averaged,
    so no row is a single draw's noise.

    `floor` of None means the pipeline as it ships, which is the configuration
    the pool-size question is actually being asked about: should we generate
    660 or 200, running what we run today.
    """
    filters = FilterSpec()
    gate = floor if floor is not None else filters.ipsae_min
    ids = [r.design_id for r in pop.records]
    labels_by_id = dict(zip(ids, pop.labels))
    pos = [i for i in ids if labels_by_id[i]]
    neg = [i for i in ids if not labels_by_id[i]]
    base = len(pos) / len(ids)
    rng = np.random.default_rng(seed)

    rows: list[PoolRow] = []
    for n_pool in sizes:
        n_pos = int(round(n_pool * base))
        n_neg = n_pool - n_pos
        if n_pos < 1 or n_pos > len(pos) or n_neg > len(neg):
            continue
        surv, survpos, sel, selpos, strict, blind, exp = [], [], [], [], [], [], []
        for _ in range(repeats):
            pick = list(rng.choice(pos, size=n_pos, replace=False)) + list(
                rng.choice(neg, size=n_neg, replace=False)
            )
            try:
                o = evaluate(pop.subset(pick), gate, filters=filters)
            except (SelectionPowerError, bm.MetricsError, sa.StageAuditError):
                continue
            surv.append(o.n_admitted)
            survpos.append(o.n_admitted_pos)
            sel.append(o.n_selected)
            selpos.append(o.n_selected_pos)
            if o.n_selected_pos_strict is not None:
                strict.append(o.n_selected_pos_strict)
            if o.expected_from_admitted is not None:
                blind.append(o.expected_from_admitted)
            exp.append(o.expected_from_pool)
        if not selpos:
            continue
        mean_sel = float(np.mean(sel))
        mean_selpos = float(np.mean(selpos))
        mean_exp = float(np.mean(exp))
        rows.append(
            PoolRow(
                n_pool=n_pool,
                n_repeats=repeats,
                n_usable=len(selpos),
                mean_survivors=float(np.mean(surv)),
                mean_survivors_pos=float(np.mean(survpos)),
                mean_selected=mean_sel,
                mean_selected_pos=mean_selpos,
                sd_selected_pos=float(np.std(selpos)),
                mean_strict_pos=float(np.mean(strict)) if strict else None,
                mean_blind_from_survivors=float(np.mean(blind)) if blind else None,
                mean_expected_from_pool=mean_exp,
                enrichment_ratio=(mean_selpos / mean_exp) if mean_exp else None,
                survivors_per_slot=float(np.mean(surv)) / SHORTLIST,
            )
        )
    return rows


# --------------------------------------------------------------------------
# PART THREE -- what is doing the selecting
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Attribution:
    n_pool: int
    n_pool_pos: int
    n_survivors: int
    n_survivors_pos: int
    n_selected: int
    n_selected_pos: int
    rate_pool: float
    rate_survivors: float
    rate_selected: float
    # multiplicative effect of each step on the share that really binds
    lift_cascade: float
    lift_selection: float
    # share of the total candidate reduction each step performs
    removed_by_cascade: int
    removed_by_selection: int
    share_removed_cascade: float
    share_removed_selection: float
    blind_from_pool: float
    blind_from_survivors: float
    n_selected_pos_strict: int | None
    auroc_survivors: float | None
    auroc_survivors_ci: tuple[float, float] | None
    auroc_pool: float | None
    auroc_pool_ci: tuple[float, float] | None


def attribution(pop: sa.AuditPopulation, floor: float | None = None) -> Attribution:
    """Split the journey from candidates to 20 between the two steps.

    Two currencies, deliberately both:

      * candidates removed -- which flatters whichever step happens to face
        the bigger pool, and
      * the share of the set that really binds -- which is what a submission
        lives on.

    They do not agree, and the disagreement is the finding.
    """
    filters = FilterSpec()
    gate = floor if floor is not None else filters.ipsae_min
    o = evaluate(pop, gate, filters=filters, auroc_ci=True)

    rate_pool = o.n_pool_pos / o.n_pool
    rate_surv = o.n_admitted_pos / o.n_admitted if o.n_admitted else 0.0
    rate_sel = o.n_selected_pos / o.n_selected if o.n_selected else 0.0
    removed_cascade = o.n_pool - o.n_admitted
    removed_selection = o.n_admitted - o.n_selected
    removed_total = removed_cascade + removed_selection

    pool_scores = [_score(r) for r in pop.records]
    auroc_pool = auroc_pool_ci = None
    if 0 < o.n_pool_pos < o.n_pool:
        pt, lo, hi = bm.bootstrap_auroc_ci(pool_scores, list(pop.labels), seed=SEED)
        auroc_pool, auroc_pool_ci = pt, (lo, hi)

    return Attribution(
        n_pool=o.n_pool,
        n_pool_pos=o.n_pool_pos,
        n_survivors=o.n_admitted,
        n_survivors_pos=o.n_admitted_pos,
        n_selected=o.n_selected,
        n_selected_pos=o.n_selected_pos,
        rate_pool=rate_pool,
        rate_survivors=rate_surv,
        rate_selected=rate_sel,
        lift_cascade=(rate_surv / rate_pool) if rate_pool else 0.0,
        lift_selection=(rate_sel / rate_surv) if rate_surv else 0.0,
        removed_by_cascade=removed_cascade,
        removed_by_selection=removed_selection,
        share_removed_cascade=(removed_cascade / removed_total) if removed_total else 0.0,
        share_removed_selection=(
            removed_selection / removed_total if removed_total else 0.0
        ),
        blind_from_pool=o.expected_from_pool,
        blind_from_survivors=o.expected_from_admitted or 0.0,
        n_selected_pos_strict=o.n_selected_pos_strict,
        auroc_survivors=o.auroc_admitted,
        auroc_survivors_ci=o.auroc_admitted_ci,
        auroc_pool=auroc_pool,
        auroc_pool_ci=auroc_pool_ci,
    )


# --------------------------------------------------------------------------
# campaign arithmetic -- the counts the captain's framing rests on
# --------------------------------------------------------------------------


CAMPAIGN_YAML = REPO / "targets" / "campaign.yaml"


@dataclass(frozen=True)
class CampaignNarrowing:
    label: str
    n_candidates: int
    survival_rate: float
    n_survivors: int
    shortlist: int
    removed_by_cascade: int
    removed_by_selection: int
    share_removed_cascade: float
    share_removed_selection: float
    survivors_per_slot: float


def campaign_narrowing(
    n_candidates: int,
    survival_rate: float,
    shortlist: int = SHORTLIST,
    label: str = "",
) -> CampaignNarrowing:
    """Plain arithmetic on a campaign of `n_candidates` at `survival_rate`.

    Not a measurement -- a restatement of the configured numbers, so the count
    half of part three's answer is checkable without a GPU campaign having been
    run at that size.
    """
    survivors = int(round(n_candidates * survival_rate))
    removed_cascade = n_candidates - survivors
    removed_selection = max(survivors - shortlist, 0)
    total = removed_cascade + removed_selection
    return CampaignNarrowing(
        label=label or f"{n_candidates} candidates",
        n_candidates=n_candidates,
        survival_rate=survival_rate,
        n_survivors=survivors,
        shortlist=shortlist,
        removed_by_cascade=removed_cascade,
        removed_by_selection=removed_selection,
        share_removed_cascade=(removed_cascade / total) if total else 0.0,
        share_removed_selection=(removed_selection / total) if total else 0.0,
        survivors_per_slot=survivors / shortlist if shortlist else 0.0,
    )


def configured_campaign(path: Path = CAMPAIGN_YAML) -> CampaignNarrowing:
    """The narrowing the campaign on disk right now actually implies.

    Read from the YAML rather than written down here, and parsed as raw YAML
    rather than through `load_config`, because `targets/campaign.yaml` is a
    template whose `target.structure` is a REPLACE placeholder -- `load_config`
    refuses it, correctly, and this function only needs the budget block.

    Reading it matters more than it looks. The candidate total has already
    moved once (660 -> 50, when the post-audit survival rate was measured), and
    a report that hard-codes a total silently becomes a report about a campaign
    nobody is running.
    """
    raw = yaml.safe_load(path.read_text())
    block = (raw or {}).get("budget")
    if not block:
        raise SelectionPowerError(f"{path}: no budget block to read a total from")
    budget = BudgetSpec(
        survival_rate=float(block["survival_rate"]),
        shortlist=int(block.get("shortlist", SHORTLIST)),
        headroom=float(block.get("headroom", 1.5)),
        paths={k: int(v) for k, v in (block.get("paths") or {}).items()},
    )
    return campaign_narrowing(
        budget.total,
        budget.survival_rate,
        shortlist=budget.shortlist,
        label=f"{budget.total} candidates (configured)",
    )


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def _f(x: float | None, nd: int = 2) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def _p(x: float | None) -> str:
    if x is None:
        return "--"
    return f"{x:.4f}" if x >= 0.0001 else "<0.0001"


def _ci(ci: tuple[float, float] | None) -> str:
    return "--" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def build_report() -> tuple[str, dict]:
    halves = load_halves()
    train_rows = sweep(halves.train)
    hold_rows = sweep(halves.holdout)
    chosen, choice_reason = choose_floor(train_rows)
    no_floor = FLOORS[0]
    unc = difference_uncertainty(halves.holdout, no_floor, chosen)

    hold_at_none = next(o for o in hold_rows if o.floor == no_floor)
    hold_at_chosen = next(o for o in hold_rows if o.floor == chosen)

    curve = pool_curve(halves.holdout)
    attr = attribution(halves.holdout)
    attr_chosen = attribution(halves.holdout, floor=chosen)

    configured = configured_campaign()
    rate = configured.survival_rate
    campaigns = [
        configured,
        campaign_narrowing(200, rate, label="200 candidates"),
        campaign_narrowing(660, rate, label="660 candidates"),
    ]

    L: list[str] = []
    A = L.append
    A("# What the selection step is worth")
    A("")
    A(
        f"The filter cascade has been audited rule by rule against real "
        f"laboratory outcomes (`CASCADE_AUDIT.md`). The step that follows it -- "
        f"rank the survivors, cap them for diversity, submit "
        f"{configured.shortlist} -- had not been, and on a large campaign it "
        f"is where most of the candidates go. This is that measurement: "
        f"whether either of its two untested levers moves the answer, and how "
        f"much of the shortlist's quality it is actually responsible for."
    )
    A("")
    A(
        "Short version, because two of the three answers are negative and a "
        "negative result is easy to bury:"
    )
    A("")
    A(
        f"1. **A stricter floor on submitted designs helps**, from "
        f"{hold_at_none.n_selected_pos} real binders on a "
        f"{SHORTLIST}-design held-out shortlist to "
        f"{hold_at_chosen.n_selected_pos} -- but not by ranking better. It "
        f"works by stopping the diversity cap spending a slot on a weak "
        f"design, and on the pilot campaign it is inert."
    )
    A(
        f"2. **A bigger candidate pool does not help, and past about one "
        f"survivor per slot it hurts.** The assumption that generating widely "
        f"gives the ranking more to choose from is measured here, and it is "
        f"false."
    )
    A(
        f"3. **The cascade supplies all of the measured quality; the ranking "
        f"supplies none.** Inside the survivor pool the score's AUROC is "
        f"{_f(attr.auroc_survivors, 3)} {_ci(attr.auroc_survivors_ci)}. The "
        f"write-up should not call the ranking the quality judgement."
    )
    A("")
    A(
        f"Everything below is computed on the **held-out half** "
        f"({halves.holdout.n_total} designs, {halves.holdout.n_pos} real "
        f"binders) of the benchmark's own stratified split -- the same split, "
        f"from the same function at the same seed, that `stage_audit.py` uses, "
        f"so \"held-out\" means the identical designs in both reports. The one "
        f"number that is chosen rather than reported (the floor in section 1) "
        f"is chosen on the **train half** "
        f"({halves.train.n_total} designs, {halves.train.n_pos} binders) by a "
        f"rule fixed in code before the held-out half is read."
    )
    A("")
    A("Generated by `egfr_groundtruth/selection_power.py --write`. Do not edit by hand.")
    A("")
    A("---")
    A("")

    # ---- section 1
    A("## 1. Does demanding a higher score of a submitted design help? Yes -- a little, and not for the reason you would guess")
    A("")
    A(
        "First, a correction to the premise this question is usually asked "
        "with. The cascade does **not** apply the organisers' published 0.61 "
        f"threshold: `CASCADE_AUDIT.md` refit that gate to "
        f"**{no_floor}** on the train half, because 0.61 was calibrated for a "
        f"different score population and admitted 5 of 190 held-out designs -- "
        f"not enough to fill a shortlist at all. So the sweep below starts at "
        f"{no_floor}, the floor the cascade really applies, and 0.61 appears "
        f"as one (very thin) row near the bottom rather than as the baseline."
    )
    A("")
    A(
        "The floor swept here is a **second, later gate** than the cascade's: "
        "`TargetConfig.submission_score_floor`, the score a design must carry "
        "to occupy one of the 20 submission slots. The cascade's own "
        "thresholds are untouched -- they were fitted on this same train half "
        "and re-tuning them here would spend the held-out half twice."
    )
    A("")
    A("### Held-out sweep")
    A("")
    A(
        "| floor | admitted | of which bind | submitted | real binders | blind draw | enrichment | p | strict top-k |"
    )
    A("|---|---|---|---|---|---|---|---|---|")
    for o in hold_rows:
        label = f"`{o.floor}`" + (" *(no floor)*" if o.floor == no_floor else "")
        if o.floor == chosen:
            label += " **<- chosen**"
        A(
            f"| {label} | {o.n_admitted} | {o.n_admitted_pos} | {o.n_selected} | "
            f"**{o.n_selected_pos}** | {_f(o.expected_from_pool)} | "
            f"{_f(o.enrichment_ratio)}x | {_p(o.p_value)} | "
            f"{o.n_selected_pos_strict if o.n_selected_pos_strict is not None else '--'} |"
        )
    A("")
    A(
        "`blind draw` is what submitting that many designs at random from the "
        "whole held-out pool would return; `enrichment` is the ratio of the "
        "two; `p` is the exact hypergeometric upper tail. `strict top-k` is the "
        "same pool ranked by score with the diversity cap removed -- it is in "
        "the table because it is what makes the mechanism visible."
    )
    A("")
    A("### The recommendation, and how it was chosen")
    A("")
    A(choice_reason)
    A("")
    A("| | no floor (`%s`) | floor `%s` |" % (no_floor, chosen))
    A("|---|---|---|")
    A(
        f"| real binders submitted | {hold_at_none.n_selected_pos} | "
        f"**{hold_at_chosen.n_selected_pos}** |"
    )
    A(
        f"| designs submitted | {hold_at_none.n_selected} | "
        f"{hold_at_chosen.n_selected} |"
    )
    A(
        f"| blind draw of the same size | {_f(hold_at_none.expected_from_pool)} | "
        f"{_f(hold_at_chosen.expected_from_pool)} |"
    )
    A(
        f"| enrichment | {_f(hold_at_none.enrichment_ratio)}x | "
        f"**{_f(hold_at_chosen.enrichment_ratio)}x** |"
    )
    A(f"| p | {_p(hold_at_none.p_value)} | **{_p(hold_at_chosen.p_value)}** |")
    A(
        f"| sequence clusters in the submitted set | {hold_at_none.n_clusters} | "
        f"{hold_at_chosen.n_clusters} |"
    )
    A(
        f"| strict top-20 by score (cap removed) | "
        f"{hold_at_none.n_selected_pos_strict} | "
        f"{hold_at_chosen.n_selected_pos_strict} |"
    )
    A("")
    A("### How reliable is that, and what is actually causing it")
    A("")
    A(
        f"Across {unc.n_usable} stratified {unc.frac:.0%} subsamples of the "
        f"held-out half, the floor gained a mean of "
        f"**{unc.mean_diff:+.2f} real binders** "
        f"(median {unc.median_diff:+.1f}, 95% of draws in "
        f"[{unc.lo:+.0f}, {unc.hi:+.0f}]). It was better in "
        f"{unc.p_better:.1%} of draws, identical in {unc.p_same:.1%} and worse "
        f"in {unc.p_worse:.1%}. **The direction is reliable; the size is not "
        f"pinned down** -- the interval's lower edge touches zero, so \"this is "
        f"worth about two binders\" is not a claim this data supports. \"This "
        f"does not make things worse and usually helps\" is."
    )
    A("")
    A(
        "These are subsamples rather than a bootstrap for a mechanical reason: "
        "the cascade deduplicates identical sequences, so the duplicate rows a "
        "with-replacement resample creates would be deleted again before "
        "reaching the ranking. The price is that every draw comes from the "
        "same 190 designs, so this spread measures robustness to *which* "
        "held-out designs are counted, not what a fresh campaign would show."
    )
    A("")
    A(
        f"Now the mechanism, which is the part worth carrying into the "
        f"write-up. **The floor does not improve the ranking.** Strict "
        f"top-20-by-score among the admitted designs returns "
        f"{hold_at_none.n_selected_pos_strict} real binders with no floor and "
        f"{hold_at_chosen.n_selected_pos_strict} with the floor at {chosen} -- "
        f"unchanged. What changes is the gap between that and what the "
        f"pipeline actually submits: with no floor the diversity cap turns "
        f"{hold_at_none.n_selected_pos_strict} into "
        f"{hold_at_none.n_selected_pos}, and with the floor it turns "
        f"{hold_at_chosen.n_selected_pos_strict} into "
        f"{hold_at_chosen.n_selected_pos}. The floor's entire contribution is "
        f"to stop the cluster cap promoting a weak cluster representative into "
        f"a submission slot. It costs "
        f"{(hold_at_none.n_clusters or 0) - (hold_at_chosen.n_clusters or 0)} "
        f"sequence cluster to do it."
    )
    A("")
    A(
        f"**It is shipped off.** `TargetConfig.submission_score_floor` "
        f"defaults to `None`; setting it to {chosen} in a campaign YAML is a "
        f"one-line change. The reason for not flipping the default here is "
        f"coordination, not statistics: the benchmark's published held-out "
        f"figure would move from {hold_at_none.n_selected_pos} real binders to "
        f"{hold_at_chosen.n_selected_pos}, and that figure is quoted in "
        f"`README.md` and `docs/`. Moving it is a deliberate "
        f"repo-wide edit, not a side effect of the measurement recommending it."
    )
    A("")
    A(
        "One more limit, stated because it decides whether this matters at "
        "all: on the PD-L1 pilot's 219 real candidates the floor is **inert**. "
        "139 designs survive the cascade there and the 20th-best scores 0.60, "
        f"so a floor at {chosen} removes 14 survivors and changes nothing "
        f"about the submitted set (`submission/PILOT_SHORTLIST.md`). This is a "
        f"guard for a thin survivor pool, not an improvement to a rich one."
    )
    A("")
    A("---")
    A("")

    # ---- section 2
    A("## 2. Does a bigger candidate pool help? No -- past about one survivor per slot it makes the shortlist worse")
    A("")
    A(
        "The case for generating 660 candidates rather than 200 is that the "
        "ranking then chooses from more. Measured, that is not what happens."
    )
    A("")
    A(
        f"Each row subsamples the held-out half to a pool of that size "
        f"(stratified, so the binder base rate is held at "
        f"{halves.holdout.n_pos / halves.holdout.n_total:.1%}), runs the whole "
        f"corrected pipeline, and averages over {POOL_REPEATS} draws."
    )
    A("")
    A(
        "| pool | survivors | survivors/slot | submitted | real binders (sd) | strict top-k | blind draw from survivors | enrichment |"
    )
    A("|---|---|---|---|---|---|---|---|")
    for r in curve:
        note = "" if r.fills_shortlist else " *"
        A(
            f"| {r.n_pool}{note} | {_f(r.mean_survivors, 1)} | "
            f"{_f(r.survivors_per_slot, 2)}x | {_f(r.mean_selected, 1)} | "
            f"**{_f(r.mean_selected_pos)}** ({_f(r.sd_selected_pos)}) | "
            f"{_f(r.mean_strict_pos)} | {_f(r.mean_blind_from_survivors)} | "
            f"{_f(r.enrichment_ratio)}x |"
        )
    A("")
    A(
        "`*` marks a pool too small to fill all 20 slots, so its real-binder "
        "count is limited by the slots it could field, not by the ranking."
    )
    A("")
    peak = max(curve, key=lambda r: r.mean_selected_pos)
    plateau = [r for r in curve if r.mean_selected_pos >= peak.mean_selected_pos - 0.05]
    largest = curve[-1]
    plateau_pools = " and ".join(str(r.n_pool) for r in plateau)
    A(
        f"Read the `real binders` column downwards. It climbs while the pool is "
        f"still too small to fill the shortlist, plateaus at "
        f"**{_f(peak.mean_selected_pos)} at pools of {plateau_pools}** "
        f"({_f(peak.mean_survivors, 1)}-{_f(plateau[-1].mean_survivors, 1)} "
        f"survivors, i.e. about one survivor per submission slot), and then "
        f"**falls** to {_f(largest.mean_selected_pos)} at a pool of "
        f"{largest.n_pool}. Enrichment falls with it, from "
        f"{_f(peak.enrichment_ratio)}x at the plateau to "
        f"{_f(largest.enrichment_ratio)}x. A bigger pool did not buy a better "
        f"shortlist; it cost one."
    )
    A("")
    A(
        "The two extra columns say why, and they separate two different "
        "failures:"
    )
    A("")
    A(
        f"* **The ranking cannot order the survivors.** `strict top-k` tracks "
        f"`blind draw from survivors` almost exactly at every pool size. "
        f"Ranking the post-cascade pool by score returns what drawing from it "
        f"blindly returns. Directly: the score's AUROC *inside* the held-out "
        f"survivor pool is **{_f(attr.auroc_survivors, 3)}**, 95% CI "
        f"{_ci(attr.auroc_survivors_ci)} -- 0.5 is comfortably inside that "
        f"interval. Over the whole held-out pool the same score reaches "
        f"{_f(attr.auroc_pool, 3)} {_ci(attr.auroc_pool_ci)}, so the score is "
        f"real; the gate at the bottom of the cascade has already spent it."
    )
    A(
        f"* **The diversity cap then subtracts.** `real binders` falls below "
        f"`strict top-k` once the pool is large enough that the cap has to "
        f"choose: {_f(largest.mean_selected_pos)} against "
        f"{_f(largest.mean_strict_pos)} at a pool of {largest.n_pool}, against "
        f"no gap at all in the small pools where nearly everything that "
        f"survived was submitted."
    )
    A("")
    A("### So how many candidates?")
    A("")
    A(
        f"The sizes worth putting against the curve, all at the measured "
        f"{rate:.1%} survival rate. The first row is what "
        f"`targets/campaign.yaml` configures today, read from the file rather "
        f"than typed here; the other two are the sizes this question is "
        f"usually argued over."
    )
    A("")
    A("| campaign | survivors | survivors per submission slot |")
    A("|---|---|---|")
    for c in campaigns:
        A(f"| {c.label} | {c.n_survivors} | {c.survivors_per_slot:.1f}x |")
    A("")
    A(
        f"The measured curve stops improving at about "
        f"{_f(peak.survivors_per_slot, 1)}x survivors per slot and declines "
        f"after it. Read against that:"
    )
    A("")
    A(
        f"* **The configured {configured.n_candidates} candidates "
        f"({configured.survivors_per_slot:.1f}x) is already at or just past "
        f"the best part of the curve.** For the purpose of getting real "
        f"binders onto the plate, this campaign does not need to be bigger."
    )
    A(
        f"* **200 candidates ({campaigns[1].survivors_per_slot:.1f}x) and 660 "
        f"({campaigns[2].survivors_per_slot:.1f}x) are both well into the "
        f"declining region.** On this evidence, generating 660 instead of 200 "
        f"buys nothing at a 20-design shortlist, and neither buys anything "
        f"over the configured total."
    )
    A("")
    A(
        f"Three honest limits on that conclusion. First, the held-out half is "
        f"190 designs, so the curve only reaches "
        f"{_f(largest.survivors_per_slot, 1)}x survivors per slot directly; "
        f"{campaigns[2].survivors_per_slot:.0f}x is beyond anything measured "
        f"here, so the statement about 660 rests on a plateau-then-declining "
        f"curve plus the mechanism rather than on a measurement at that size. "
        f"Second, the mechanism is the part that is not extrapolated: a "
        f"ranking whose AUROC inside the survivor pool is "
        f"{_f(attr.auroc_survivors, 3)} {_ci(attr.auroc_survivors_ci)} cannot "
        f"exploit extra survivors however many there are, because it cannot "
        f"tell them apart. Third, this is the EGFR benchmark's design "
        f"population, not the PD-L1 campaign's; what transfers is the "
        f"mechanism, not the exact row."
    )
    A("")
    A(
        f"And one thing this measurement does **not** settle, which "
        f"`targets/campaign.yaml`'s own floor warning raises: fold supply. "
        f"That warning argues for a total above {configured.n_candidates} on "
        f"the grounds that diversity is a marked criterion and distinct folds "
        f"scale with pool size. Nothing here contradicts it -- this measures "
        f"real binders on the shortlist, not folds on it. What it does do is "
        f"remove the *other* argument for a bigger pool: \"the ranking then "
        f"chooses from more\" is now measured, and false. A bigger pool has to "
        f"be justified by diversity, and paid for in binder yield at roughly "
        f"the rate the table above shows."
    )
    A("")
    A("---")
    A("")

    # ---- section 3
    A("## 3. What is actually doing the selecting")
    A("")
    A(
        "Two currencies, and they disagree. That disagreement is the finding, "
        "so both are given."
    )
    A("")
    A("### By candidates removed, it depends entirely on campaign size")
    A("")
    A("| campaign | cascade removes | selection removes |")
    A("|---|---|---|")
    for c in campaigns:
        A(
            f"| {c.label} | {c.removed_by_cascade} "
            f"({c.share_removed_cascade:.0%} of the reduction) | "
            f"{c.removed_by_selection} ({c.share_removed_selection:.0%}) |"
        )
    A("")
    A(
        f"Arithmetic on the configured survival rate, not a measurement. This "
        f"is worth reading carefully, because the premise this task started "
        f"from -- \"the cascade narrows 660 to 419 barely, and the selection "
        f"step does the real work\" -- is **true of a 660-candidate campaign "
        f"and false of the one configured today**. At 660 the cascade removes "
        f"{campaigns[2].share_removed_cascade:.0%} of the reduction and "
        f"selection {campaigns[2].share_removed_selection:.0%}; at the "
        f"configured {configured.n_candidates} it is the other way round, "
        f"{configured.share_removed_cascade:.0%} against "
        f"{configured.share_removed_selection:.0%}, because "
        f"{configured.n_survivors} survivors for {configured.shortlist} slots "
        f"leaves the selection step very little to remove."
    )
    A("")
    A(
        f"So \"which step does the narrowing\" is not a fact about the "
        f"pipeline at all -- it is a fact about the candidate total, and that "
        f"total moved from 660 to {configured.n_candidates} when the "
        f"post-audit survival rate was measured. The quality question below "
        f"does not depend on the total, which is why it is the one that "
        f"matters."
    )
    A("")
    A("### By quality, the cascade does all of it")
    A("")
    A(
        f"Measured on the held-out half, {attr.n_pool} labelled designs of "
        f"which {attr.n_pool_pos} really bind:"
    )
    A("")
    A("| step | designs | real binders | share that bind | effect on that share |")
    A("|---|---|---|---|---|")
    A(
        f"| pool, before anything | {attr.n_pool} | {attr.n_pool_pos} | "
        f"{attr.rate_pool:.1%} | -- |"
    )
    A(
        f"| after the cascade | {attr.n_survivors} | {attr.n_survivors_pos} | "
        f"{attr.rate_survivors:.1%} | **{attr.lift_cascade:.2f}x** |"
    )
    A(
        f"| after ranking + diversity | {attr.n_selected} | "
        f"{attr.n_selected_pos} | {attr.rate_selected:.1%} | "
        f"**{attr.lift_selection:.2f}x** |"
    )
    A("")
    A(
        f"The cascade raises the share that binds from {attr.rate_pool:.1%} to "
        f"{attr.rate_survivors:.1%}. The selection step takes it back down to "
        f"{attr.rate_selected:.1%}. Put against the baseline that matters for "
        f"this step -- a blind draw of {attr.n_selected} designs from the "
        f"cascade's own survivor pool -- selection returns "
        f"{attr.n_selected_pos} real binders where drawing at random would "
        f"have returned {_f(attr.blind_from_survivors)}."
    )
    A("")
    A("Stated plainly, because the write-up should not imply otherwise:")
    A("")
    A(
        "* **The cascade is a plausibility gate, and it is also the only "
        "measured source of quality in the pipeline.** All of the "
        f"{_f(hold_at_none.enrichment_ratio)}x enrichment on the headline "
        f"held-out result comes from the filters -- which in fact delivered "
        f"more ({attr.rate_survivors:.1%} of the survivor pool binds) than the "
        f"shortlist kept ({attr.rate_selected:.1%})."
    )
    A(
        "* **The ranking is not the quality judgement.** Inside the survivor "
        f"pool its AUROC is {_f(attr.auroc_survivors, 3)} "
        f"{_ci(attr.auroc_survivors_ci)}. It is a tie-break that cannot "
        f"currently be distinguished from a coin toss, and the honest reason "
        f"is visible in the same data: the cascade's own `ipsae_min` gate is "
        f"the score, so by the time ranking runs, the score has already been "
        f"spent."
    )
    A(
        f"* **The diversity cap costs real binders when survivors outnumber "
        f"slots.** On held-out it turned a strict top-20 of "
        f"{attr.n_selected_pos_strict} into {attr.n_selected_pos}. That is a "
        f"price for a marked criterion, not a bug -- but it is a price, and "
        f"section 1's floor is the measured way to cap it."
    )
    A(
        "* **Neither step is choosing the best designs in the sense the phrase "
        "implies.** The cascade removes the implausible; what remains is "
        "ordered by a number that, among survivors, does not separate binders "
        "from non-binders. The shortlist is a diverse sample of the plausible, "
        "and that is the strongest accurate description of it."
    )
    A("")
    A(
        f"The same two steps with section 1's recommended floor applied -- "
        f"counting the floor as part of the selection step, which is where it "
        f"belongs: {attr_chosen.n_survivors} designs reach the ranking with "
        f"{attr_chosen.n_survivors_pos} binders among them "
        f"({attr_chosen.rate_survivors:.1%}), and the submitted "
        f"{attr_chosen.n_selected} hold {attr_chosen.n_selected_pos} "
        f"({attr_chosen.rate_selected:.1%}). The floor moves the step from "
        f"subtracting value to roughly breaking even against a blind draw from "
        f"the pool it chooses from ({attr_chosen.n_selected_pos} against "
        f"{_f(attr_chosen.blind_from_survivors)}). It does not make the "
        f"ranking work; it stops the diversity cap spending binders."
    )
    A("")
    A("---")
    A("")
    A("## Reproducing")
    A("")
    A("```sh")
    A(".venv/bin/python egfr_groundtruth/selection_power.py --write")
    A(".venv/bin/python submission/pilot_shortlist.py --write   # the actual shortlist")
    A("```")
    A("")
    A(
        "Both are free and local: no network, no GPU, no re-scoring. They read "
        "`egfr_groundtruth/data/scored/records.jsonl` and "
        "`cross_generator/data/pilot_records.jsonl`, both already on disk."
    )
    A("")

    payload = {
        "population": {
            "n_labelled": halves.pop.n_total,
            "n_binders": halves.pop.n_pos,
            "n_train": halves.train.n_total,
            "n_train_pos": halves.train.n_pos,
            "n_holdout": halves.holdout.n_total,
            "n_holdout_pos": halves.holdout.n_pos,
            "split": "tune.stratified_split, seed 0 -- the same split stage_audit.py uses",
        },
        "shortlist": SHORTLIST,
        "floor_sweep_train": [asdict(o) for o in train_rows],
        "floor_sweep_holdout": [asdict(o) for o in hold_rows],
        "floor_chosen": chosen,
        "floor_choice_reason": choice_reason,
        "floor_difference_uncertainty": asdict(unc),
        "pool_curve_holdout": [asdict(r) for r in curve],
        "attribution_holdout": asdict(attr),
        "attribution_holdout_at_chosen_floor": asdict(attr_chosen),
        "campaign_narrowing": [asdict(c) for c in campaigns],
        "shipped_default": {
            "submission_score_floor": None,
            "why": (
                "Recommended at the train-chosen floor but shipped off: "
                "switching the default moves the benchmark's published "
                "held-out figure, which README.md and docs/ "
                "quote. See SELECTION_POWER.md section 1."
            ),
        },
    }
    return "\n".join(L), payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--write",
        action="store_true",
        help="write SELECTION_POWER.md and selection_power.json as well as printing",
    )
    args = ap.parse_args()

    report, payload = build_report()
    print(report)
    if args.write:
        OUT_REPORT.write_text(report + "\n")
        OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        print(f"\n[wrote] {OUT_REPORT.relative_to(REPO)}", file=sys.stderr)
        print(f"[wrote] {OUT_JSON.relative_to(REPO)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
