"""Tests for egfr_groundtruth/stage_audit.py and the filter defaults it set.

Three things are worth locking down here, and they are different in kind:

1. The audit's arithmetic -- removal rates, the ratio, the exact Fisher tail,
   and the verdict wording -- on hand-built inputs where the right answer is
   countable by eye.

2. That the audit's rule predicates have not drifted away from the cascade
   they claim to describe. An audit row saying `instability_index` removes 37
   binders is worthless if `run_cascade` is applying a different rule, so
   `evaluate` cross-checks its own survivor set against the real cascade's
   funnel and raises on a mismatch. That guard is tested directly.

3. That the shipped `FilterSpec` defaults are exactly what the documented
   procedure produces -- a threshold fitted on the train half, for the one
   feature that separates there, with the reasoned changes applied. If someone
   later nudges a default by hand without re-running the audit, this fails.

The dataset-dependent tests are skipped when the scored records are absent,
the same way the other egfr_groundtruth tests handle it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "egfr_groundtruth"))

from pipeline.config import ConfigError, FilterSpec
from pipeline.qc import assess

import stage_audit as sa  # noqa: E402
import tune as t  # noqa: E402

HAVE_DATA = (REPO / "egfr_groundtruth" / "data" / "scored" / "records.jsonl").exists() and (
    REPO / "egfr_groundtruth" / "data" / "egfr_round2_designs.jsonl"
).exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="egfr ground-truth dataset not built")


# --------------------------------------------------------------------------
# 1. arithmetic
# --------------------------------------------------------------------------


def _record(design_id: str, sequence: str, **kw):
    from selection import DesignRecord

    return DesignRecord(
        design_id=design_id,
        sequence=sequence,
        binder_format="test",
        generator="test",
        **kw,
    )


def _rule(keep, claims="binding"):
    return sa.Rule(
        stage="sequence_qc", rule="test rule", keep=keep, purpose="test", claims=claims
    )


def test_ratio_above_one_is_harmful_and_the_rates_are_per_class():
    # 40 binders, 60 non-binders. Rule removes 30 of 40 binders (75%) and 20
    # of 60 non-binders (33.3%) -> ratio 2.25, and at this sample size the
    # concentration among binders is not explainable by chance.
    records = [_record(f"d{i}", "AAAA") for i in range(100)]
    labels = [i < 40 for i in range(100)]
    removed = {f"d{i}" for i in range(30)} | {f"d{i}" for i in range(40, 60)}
    row = sa.audit_rule(
        _rule(lambda r, q: r.design_id not in removed),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert row.removed_pos == 30
    assert row.removed_neg == 20
    assert row.rate_pos == pytest.approx(0.75)
    assert row.rate_neg == pytest.approx(20 / 60)
    assert row.ratio == pytest.approx(2.25)
    assert row.p_enriched_in_pos < 0.05
    assert row.verdict == "HARMFUL"


def test_the_same_inversion_on_a_tiny_sample_is_only_a_trend():
    """Identical rates, 10 designs instead of 100. The audit must not call
    this harmful: with 53 positives in the real benchmark, the difference
    between a finding and a coincidence is the whole point of the p column.
    """
    records = [_record(f"d{i}", "AAAA") for i in range(10)]
    labels = [i < 4 for i in range(10)]
    removed = {"d0", "d1", "d2", "d4", "d5"}
    row = sa.audit_rule(
        _rule(lambda r, q: r.design_id not in removed),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert row.ratio == pytest.approx(2.25)
    assert row.p_enriched_in_pos > 0.05
    assert row.verdict == "harmful trend (not significant)"


def test_rule_removing_only_non_positives_reads_helpful():
    records = [_record(f"d{i}", "AAAA") for i in range(20)]
    labels = [i < 4 for i in range(20)]
    # removes 8 of the 16 negatives, none of the 4 positives
    removed = {f"d{i}" for i in range(4, 12)}
    row = sa.audit_rule(
        _rule(lambda r, q: r.design_id not in removed),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert row.removed_pos == 0
    assert row.ratio == 0.0
    assert row.verdict == "HELPFUL (removes only non-binders)"


def test_rule_removing_nothing_is_dead_not_helpful():
    records = [_record(f"d{i}", "AAAA") for i in range(10)]
    labels = [i < 3 for i in range(10)]
    row = sa.audit_rule(
        _rule(lambda r, q: True),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert row.verdict == "DEAD (removes nothing)"


def test_integrity_guard_is_never_scored_as_a_filter():
    """`spec_compliance` and `dedupe` predict nothing by design. Calling them
    dead would invite deleting a deliverable contract.
    """
    records = [_record(f"d{i}", "AAAA") for i in range(10)]
    labels = [i < 3 for i in range(10)]
    row = sa.audit_rule(
        _rule(lambda r, q: True, claims="integrity"),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert row.verdict.startswith("INTEGRITY GUARD")


def test_unmeasurable_rule_is_reported_as_such_not_as_zero():
    """A rule reading a field no record carries must not report "removes 0",
    which would read as a measurement that it is harmless.
    """
    records = [_record(f"d{i}", "AAAA") for i in range(10)]
    labels = [i < 3 for i in range(10)]
    row = sa.audit_rule(
        _rule(lambda r, q: None),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert "NOT MEASURABLE" in row.verdict
    assert row.rate_pos is None
    assert row.ratio is None


def test_near_inert_rule_is_not_claimed_as_working():
    # Removes 1 of 50 positives and 1 of 50 negatives: ratio 1.0, but far too
    # little of either class to call it anything.
    records = [_record(f"d{i}", "AAAA") for i in range(100)]
    labels = [i < 50 for i in range(100)]
    removed = {"d0", "d50"}
    row = sa.audit_rule(
        _rule(lambda r, q: r.design_id not in removed),
        records,
        labels,
        {r.design_id: assess(r.sequence, sa.PERMISSIVE_QC) for r in records},
        "binding",
    )
    assert "NEAR-INERT" in row.verdict


def test_fisher_upper_tail_matches_a_hand_computed_table():
    # [[3, 1], [1, 3]] -- the classic 2x2. P(X >= 3) = (C(4,3)C(4,1) + C(4,4)C(4,0)) / C(8,4)
    #                   = (4*4 + 1*1) / 70 = 17/70
    assert sa._fisher_upper_tail(3, 1, 1, 3) == pytest.approx(17 / 70)
    # A table with nothing removed from either class is not evidence of anything.
    assert sa._fisher_upper_tail(0, 5, 0, 5) == pytest.approx(1.0)


def test_youden_threshold_respects_the_direction():
    # Positives carry LOW values here, so a lower-is-better gate must cut
    # above them and a higher-is-better gate must not.
    values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    labels = [True, True, True, False, False, False]
    lower = sa.youden_threshold(values, labels, higher_is_better=False)
    assert 3.0 < lower < 10.0
    higher = sa.youden_threshold(values, labels, higher_is_better=True)
    # A higher-is-better gate can do nothing useful on inverted data, so the
    # tie-break must land on the most permissive cutoff rather than letting a
    # floating-point last bit pick one that throws designs away for free.
    assert higher < 3.0


def test_youden_tie_breaks_towards_the_permissive_cutoff():
    """Equally-discriminating cutoffs must resolve to the one that keeps more
    designs, deterministically, not to whichever the float arithmetic favours.
    """
    # Perfectly separable: every cutoff strictly between 3 and 10 gives J = 1.
    values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    labels = [False, False, False, True, True, True]
    # higher-is-better: the lowest J-optimal bar keeps the most designs.
    assert sa.youden_threshold(values, labels, higher_is_better=True) == pytest.approx(6.5)
    # lower-is-better, labels flipped: the highest J-optimal bar does.
    flipped = [True, True, True, False, False, False]
    assert sa.youden_threshold(values, flipped, higher_is_better=False) == pytest.approx(6.5)


def test_youden_threshold_refuses_a_single_class():
    with pytest.raises(sa.StageAuditError):
        sa.youden_threshold([1.0, 2.0], [True, True], higher_is_better=True)


# --------------------------------------------------------------------------
# 2. the audit cannot silently drift from the cascade it describes
# --------------------------------------------------------------------------


@needs_data
def test_evaluate_raises_when_survivor_logic_drifts_from_run_cascade(monkeypatch):
    pop = sa.load_population("ours")
    monkeypatch.setattr(sa, "_survivor_ids", lambda p, f: [])
    with pytest.raises(sa.StageAuditError, match="disagrees with the cascade's own funnel"):
        sa.evaluate(pop, FilterSpec(), "drifted")


@needs_data
def test_survivor_ids_agrees_with_run_cascade_on_several_specs():
    """The guard above only helps if it is actually exercised across the
    settings the report quotes, including the two 'deleted gate' ones.
    """
    pop = sa.load_population("ours")
    for spec in (
        FilterSpec(),
        FilterSpec(forbid_cysteine=True, instability_index=40.0, ipsae_min=0.61),
        FilterSpec(max_cysteines=6),
        FilterSpec(max_hydrophobic_run=None, gravy=None),
    ):
        sa.evaluate(pop, spec, "agreement check")  # raises on mismatch


# --------------------------------------------------------------------------
# 3. the shipped defaults are what the documented procedure produces
# --------------------------------------------------------------------------


@needs_data
def test_shipped_defaults_are_exactly_the_audit_recommendation():
    """The defaults in FilterSpec must be reproducible from the benchmark, not
    hand-nudged. Re-run `egfr_groundtruth/stage_audit.py --write` after any
    deliberate change here.
    """
    pop = sa.load_population("ours")
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    split = t.stratified_split(ids, scores, pop.labels, seed=0)
    rec = sa.recommended_filters(sa.decide_thresholds(pop.subset(split.train_ids)))
    assert vars(rec) == vars(FilterSpec())


@needs_data
def test_only_ipsae_min_was_refit_and_iptm_was_fitted_but_not_shipped():
    pop = sa.load_population("ours")
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    split = t.stratified_split(ids, scores, pop.labels, seed=0)
    decisions = sa.decide_thresholds(pop.subset(split.train_ids))
    by_name = {d.name: d for d in decisions}

    # Both features separate on train, so both get a fitted value...
    assert by_name["ipsae_min"].separates
    assert by_name["iptm"].separates
    # ...but only ipsae_min's fitted value is what ships.
    assert FilterSpec().ipsae_min == pytest.approx(
        round(by_name["ipsae_min"].fitted_threshold, 4)
    )
    assert "iptm" in sa.NOT_SHIPPED
    assert FilterSpec().iptm == pytest.approx(by_name["iptm"].default)
    assert by_name["iptm"].fitted_threshold != pytest.approx(FilterSpec().iptm)

    # And the features that do not separate on train are never fitted at all.
    for name in ("instability_index", "gravy", "max_hydrophobic_run"):
        assert not by_name[name].separates
        assert by_name[name].fitted_threshold is None


@needs_data
def test_the_two_harmful_filters_are_the_ones_that_were_changed():
    """The headline claim: exactly two rules remove binders faster than
    non-binders, significantly, and both are the ones the defaults changed.
    """
    pop = sa.load_population("ours")
    rows = sa.audit_binding(pop)
    harmful = {
        r.rule
        for r in rows
        if r.ratio is not None
        and r.ratio > 1.0
        and r.p_enriched_in_pos is not None
        and r.p_enriched_in_pos < 0.05
        and not r.rule.startswith("max_cysteines")  # hypothetical, never shipped
    }
    assert harmful == {
        "forbid_cysteine (reject any cysteine)",
        "instability_index < 40",
    }
    assert FilterSpec().forbid_cysteine is False
    assert FilterSpec().instability_index is None


@needs_data
def test_every_real_binder_has_an_even_cysteine_count():
    """The reason `require_even_cysteines` survived while the blanket ban did
    not. If this ever stops holding, the recommendation needs revisiting.
    """
    pop = sa.load_population("ours")
    binders = [r for r, lab in zip(pop.records, pop.labels) if lab]
    assert binders
    assert all(r.sequence.count("C") % 2 == 0 for r in binders)
    assert FilterSpec().require_even_cysteines is True


@needs_data
def test_held_out_shortlist_improves_from_zero():
    """The number the whole exercise was trying to move, and the guarantee
    that it is quoted from the held-out half.
    """
    pop = sa.load_population("ours")
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    split = t.stratified_split(ids, scores, pop.labels, seed=0)
    train = pop.subset(split.train_ids)
    holdout = pop.subset(split.holdout_ids)
    assert not (set(split.train_ids) & set(split.holdout_ids))

    previous = FilterSpec(
        ipsae_min=0.61,
        iptm=0.50,
        forbid_cysteine=True,
        require_even_cysteines=True,
        instability_index=40.0,
        gravy=0.4,
        max_hydrophobic_run=5,
    )
    before = sa.evaluate(holdout, previous, "before")
    after = sa.evaluate(holdout, sa.recommended_filters(sa.decide_thresholds(train)), "after")

    assert before.n_selected == 0
    assert before.n_selected_pos == 0
    assert after.n_selected == sa.SHORTLIST
    assert after.n_selected_pos > before.n_selected_pos
    # The survivor pool is genuinely enriched over the base rate it came from.
    assert after.n_survivors_pos / after.n_survivors > 2 * (holdout.n_pos / holdout.n_total)


# --------------------------------------------------------------------------
# FilterSpec's new "gate off" support
# --------------------------------------------------------------------------


def test_none_thresholds_switch_a_gate_off_without_dropping_the_measurement():
    """A deleted gate must still MEASURE and report its metric -- the
    deliverable CSV carries instability_index either way. Switching the gate
    off must not quietly blank the column.
    """
    sticky = "MKMKMKPQPQTTTTSSSSNNNNDDDDEEEEGGGGHHHHRRRRKKKK"
    gated = assess(sticky, FilterSpec(instability_index=40.0))
    ungated = assess(sticky, FilterSpec(instability_index=None))
    assert gated.instability_index == pytest.approx(ungated.instability_index)
    assert any("instability index" in f for f in gated.failures)
    assert not any("instability index" in f for f in ungated.failures)


def test_max_cysteines_cap_is_off_by_default_and_works_when_set():
    seq = "MLSDEDFKACFGMCAAACCKLMC"  # 5 cysteines -> odd, so parity is waived below
    assert seq.count("C") == 5
    assert FilterSpec().max_cysteines is None
    assert not any("max_cysteines" in f for f in assess(seq, FilterSpec()).failures)

    capped = assess(seq, FilterSpec(max_cysteines=4, require_even_cysteines=False))
    assert any("max_cysteines=4" in f for f in capped.failures)
    allowed = assess(seq, FilterSpec(max_cysteines=6, require_even_cysteines=False))
    assert not any("max_cysteines" in f for f in allowed.failures)


def test_max_hydrophobic_run_none_switches_the_gate_off():
    runny = "MKDEQNSTGPAILMFWVYAILMFWVYKDEQ"
    assert assess(runny, FilterSpec(max_hydrophobic_run=5)).max_hydrophobic_run > 5
    assert any(
        "hydrophobic run" in f
        for f in assess(runny, FilterSpec(max_hydrophobic_run=5)).failures
    )
    assert not any(
        "hydrophobic run" in f
        for f in assess(runny, FilterSpec(max_hydrophobic_run=None)).failures
    )


def test_the_audit_never_cites_the_synthetic_demo_as_evidence():
    """`out/` holds `make demo` output: rows explicitly marked
    "SYNTHETIC placeholder row - not a real design", with fabricated
    ipsae/iptm/pae/scrmsd values, and the whole directory is gitignored.

    An earlier draft of this audit cited that directory as proof that
    `pae_interaction` and `scrmsd` fire on a real campaign. They were
    fabricated numbers, and the directory is not even in the repository. This
    test exists so that mistake cannot come back: the audit's conclusions must
    rest on the lab-labelled dataset alone.
    """
    source = (REPO / "egfr_groundtruth" / "stage_audit.py").read_text()
    for forbidden in ("out/pdl1_demo", "committed pilot", "the pilot"):
        assert forbidden not in source, (
            f"stage_audit.py cites {forbidden!r}; `out/` is gitignored synthetic "
            f"demo output, not evidence"
        )


@needs_data
def test_the_not_shipped_reason_is_decided_on_train_alone():
    """The `iptm` call must be reproducible from the train half only.

    If it ever needs the held-out half to justify itself, the held-out
    shortlist number stops being out-of-sample and the whole report's
    discipline claim goes with it.
    """
    pop = sa.load_population("ours")
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    split = t.stratified_split(ids, scores, pop.labels, seed=0)
    train = pop.subset(split.train_ids)
    decisions = sa.decide_thresholds(train)
    by_name = {d.name: d for d in decisions}

    reason = sa.iptm_not_shipped_reason(
        train, by_name["iptm"].fitted_threshold, by_name["iptm"].default
    )
    # The argument is redundancy with ipsae_min, quantified on train.
    assert "Spearman" in reason
    assert "not shipped" in reason
    # Computing it twice on the same train half gives the same text: no
    # dependence on anything outside it.
    assert reason == sa.iptm_not_shipped_reason(
        train, by_name["iptm"].fitted_threshold, by_name["iptm"].default
    )
    # And the redundancy it claims is real.
    import numpy as np

    rho = np.corrcoef(
        np.argsort(np.argsort([r.ipsae_min for r in train.records])),
        np.argsort(np.argsort([r.iptm for r in train.records])),
    )[0, 1]
    assert rho > sa.IPTM_REDUNDANCY_FLOOR


def test_the_cascade_never_claims_a_check_it_cannot_make():
    """`run_cascade` lets a `None` metric through, so a threshold whose input
    nothing records is not a check -- and the funnel must not print it as one.

    Nothing in this repository writes `pae_interaction` (the only producer is
    `run.py`'s SYNTHETIC demo generator), so on real data this half of
    `interface_confidence` is inert. The funnel's rationale is built from the
    values the records actually carry; this pins that behaviour.
    """
    from pipeline.selection import DesignRecord, run_cascade

    from egfr_groundtruth.cascade_eval import dummy_target_config  # type: ignore

    recs = [
        DesignRecord(
            design_id=f"d{i}",
            sequence="MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF" + "G" * i,
            binder_format="miniprotein",
            generator="test",
            ipsae_min=0.5,
            iptm=0.9,
            pae_interaction=None,  # what a real scored record looks like
        )
        for i in range(3)
    ]
    result = run_cascade(recs, dummy_target_config(filters=FilterSpec(), n_final=3))
    stage = next(s for s in result.funnel if s.name == "interface_confidence")
    assert "ipTM" in stage.rationale
    assert "not applied, no value recorded" in stage.rationale
    assert "interface PAE" in stage.rationale.split("not applied")[1]

    # And when the value IS present, it is claimed as applied.
    for r in recs:
        r.pae_interaction = 5.0
        r.qc = None
    applied = run_cascade(recs, dummy_target_config(filters=FilterSpec(), n_final=3))
    stage2 = next(s for s in applied.funnel if s.name == "interface_confidence")
    assert "not applied" not in stage2.rationale
    assert "interface PAE" in stage2.rationale


def test_plddt_binder_is_a_declared_threshold_no_stage_applies():
    """Recorded as a finding, not as working behaviour.

    `FilterSpec.plddt_binder` exists and nothing in `run_cascade` reads it. If
    someone wires it up, this test should fail and be deleted along with the
    "dead knob" comment in config.py -- which is the point of pinning it.
    """
    source = (REPO / "pipeline" / "selection.py").read_text()
    body = source.split("def run_cascade(")[1].split("\ndef ")[0]
    assert "plddt_binder" not in body, (
        "run_cascade now reads plddt_binder -- update FilterSpec's 'dead knob' "
        "comment and egfr_groundtruth/stage_audit.py's RECOMMENDATION row"
    )


def test_load_population_rejects_an_unknown_interface_source():
    with pytest.raises(sa.StageAuditError, match="interface_source"):
        sa.load_population("alphafold3")


def test_filterspec_rejects_nonsense_gate_values():
    with pytest.raises(ConfigError):
        FilterSpec(max_cysteines=-1)
    with pytest.raises(ConfigError):
        FilterSpec(max_hydrophobic_run=0)
