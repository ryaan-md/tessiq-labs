"""Tests for the selection step's measurement and the one knob it recommends.

Three pieces, and they are deliberately tested apart:

  * `TargetConfig.submission_score_floor` -- the configuration surface: does a
    campaign file accept it, refuse a nonsensical value, and round-trip it.
  * `pipeline.selection.run_cascade`'s `submission_floor` stage -- does the
    gate exist only when configured, remove exactly what it claims to, and
    leave every existing funnel byte-identical when it is off. That last one
    matters more than it looks: the whole reason the floor ships off is that
    turning it on moves published figures.
  * `egfr_groundtruth/selection_power.py`'s statistics -- the choice rule and
    the arithmetic, on hand-built inputs where the right answer is known by
    construction.

Nothing here runs the real benchmark. `selection_power.build_report()` reads
400 scored records and re-runs the cascade a few thousand times; that is a
minute of CPU, which belongs in `--write` and not in `make test`. The shipped
report is the artifact that proves the real data path works.

No network, no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "submission"))

import selection_power as sp  # noqa: E402
from config import (  # noqa: E402
    BinderSpec,
    ConfigError,
    DiversitySpec,
    FilterSpec,
    TargetConfig,
    load_config,
)
from selection import DesignRecord, run_cascade  # noqa: E402

# QC-clean, spec-compliant, mutually distinct sequences, same construction as
# tests/test_egfr_groundtruth_cascade.py uses.
_SEQS = [
    "KALEEAKKLDEKALEEAKKLDEKALEEAKKLDEKAL",
    "LAKEEAKKLDEKALEEAKKLDEKALEEAKKLDEKAL",
    "EAKKLDEKALEEAKKLDEKALEEAKKLDEKALEEAK",
    "DEKALEEAKKLDEKALEEAKKLDEKALEEAKKLDEK",
    "AKKLDEKALEEAKKLDEKALEEAKKLDEKALEEAKK",
    "KKLDEKALEEAKKLDEKALEEAKKLDEKALEEAKKA",
]


def _cfg(n_final: int = 3, floor: float | None = None) -> TargetConfig:
    return TargetConfig(
        name="floor_test",
        structure=Path("unused"),
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[BinderSpec(format="miniprotein", length_min=1, length_max=250, n_designs=1)],
        filters=FilterSpec(),
        # max_per_cluster high enough that the cluster cap cannot be what
        # removes a design here: these tests are about the floor, and a cap
        # firing instead would make them pass for the wrong reason.
        diversity=DiversitySpec(max_per_cluster=99, min_formats=1),
        n_final=n_final,
        submission_score_floor=floor,
    )


def _records(scores: list[float]) -> list[DesignRecord]:
    return [
        DesignRecord(
            design_id=f"d{i}",
            sequence=_SEQS[i],
            binder_format="miniprotein",
            generator="test",
            ipsae_min=s,
        )
        for i, s in enumerate(scores)
    ]


# --------------------------------------------------------------------------
# the configuration surface
# --------------------------------------------------------------------------


def _campaign_yaml(tmp_path: Path, **extra) -> Path:
    raw = {
        "name": "floor_campaign",
        "target": {"structure": "targets/structures/pdl1.pdb", "chain": "A", "numbering": "author"},
        "hotspots": [56],
        "binders": [
            {"format": "miniprotein", "length_min": 40, "length_max": 80, "n_designs": 4}
        ],
        **extra,
    }
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_submission_score_floor_defaults_to_off(tmp_path):
    cfg = load_config(_campaign_yaml(tmp_path))
    assert cfg.submission_score_floor is None


def test_submission_score_floor_loads_from_yaml(tmp_path):
    cfg = load_config(_campaign_yaml(tmp_path, submission_score_floor=0.15))
    assert cfg.submission_score_floor == pytest.approx(0.15)


def test_submission_score_floor_below_the_cascade_gate_is_refused(tmp_path):
    """A floor under `filters.ipsae_min` can never remove anything the cascade
    has not already removed, so it is a typo rather than a configuration."""
    path = _campaign_yaml(tmp_path, submission_score_floor=0.01)
    with pytest.raises(ConfigError, match="below filters.ipsae_min"):
        load_config(path)


def test_submission_score_floor_outside_zero_to_one_is_refused(tmp_path):
    path = _campaign_yaml(tmp_path, submission_score_floor=15)
    with pytest.raises(ConfigError, match=r"must be in \[0, 1\]"):
        load_config(path)


def test_submission_score_floor_rejects_non_numeric(tmp_path):
    path = _campaign_yaml(tmp_path, submission_score_floor="tight")
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(path)


def test_submission_score_floor_round_trips_through_yaml(tmp_path):
    cfg = load_config(_campaign_yaml(tmp_path, submission_score_floor=0.2))
    reloaded = yaml.safe_load(cfg.to_yaml())
    assert reloaded["submission_score_floor"] == pytest.approx(0.2)
    # Emitted even when off, so a reader can see the gate exists and is unset.
    off = load_config(_campaign_yaml(tmp_path))
    assert yaml.safe_load(off.to_yaml())["submission_score_floor"] is None


# --------------------------------------------------------------------------
# the cascade stage
# --------------------------------------------------------------------------


def test_no_floor_adds_no_stage():
    """The funnel with the floor off must be exactly what it was before this
    change existed. Every published figure in the repository was computed from
    that funnel."""
    result = run_cascade(_records([0.9, 0.5, 0.2]), _cfg(), max_binder_length=250)
    assert [s.name for s in result.funnel] == [
        "generated",
        "spec_compliance",
        "dedupe",
        "sequence_qc",
        "self_consistency",
        "interface_confidence",
        "ipsae_threshold",
        "diversity_select",
    ]
    assert len(result.selected) == 3


def test_floor_removes_exactly_the_designs_below_it():
    result = run_cascade(
        _records([0.9, 0.5, 0.2, 0.1]), _cfg(n_final=4, floor=0.3), max_binder_length=250
    )
    stage = next(s for s in result.funnel if s.name == "submission_floor")
    assert (stage.n_in, stage.n_out) == (4, 2)
    assert [r.design_id for r in result.selected] == ["d0", "d1"]


def test_floor_is_strictly_greater_than():
    """Same comparison as the cascade's own ipsae gate: a design sitting
    exactly on the floor does not clear it."""
    result = run_cascade(
        _records([0.5, 0.3]), _cfg(n_final=2, floor=0.3), max_binder_length=250
    )
    assert [r.design_id for r in result.selected] == ["d0"]


def test_floor_sits_after_the_cascade_and_before_diversity():
    result = run_cascade(
        _records([0.9, 0.5, 0.2]), _cfg(floor=0.3), max_binder_length=250
    )
    names = [s.name for s in result.funnel]
    assert names.index("ipsae_threshold") < names.index("submission_floor")
    assert names.index("submission_floor") < names.index("diversity_select")


def test_floor_can_leave_fewer_than_n_final_designs():
    """A floor that starves the shortlist is allowed to: forcing it to backfill
    with designs it just rejected would make the gate decorative."""
    result = run_cascade(
        _records([0.9, 0.2, 0.15]), _cfg(n_final=3, floor=0.5), max_binder_length=250
    )
    assert len(result.selected) == 1


def test_floor_rationale_names_the_number_and_does_not_claim_the_cascade():
    result = run_cascade(_records([0.9, 0.2]), _cfg(floor=0.3), max_binder_length=250)
    stage = next(s for s in result.funnel if s.name == "submission_floor")
    assert "0.3" in stage.rationale
    assert "SUBMITTED" in stage.rationale
    assert "separate from the cascade gate" in stage.rationale


# --------------------------------------------------------------------------
# the measurement's statistics
# --------------------------------------------------------------------------


def _outcome(floor: float, n_selected: int, n_selected_pos: int) -> sp.Outcome:
    """A hand-built Outcome carrying only the fields `choose_floor` reads."""
    return sp.Outcome(
        floor=floor,
        n_pool=100,
        n_pool_pos=14,
        n_admitted=n_selected,
        n_admitted_pos=n_selected_pos,
        n_selected=n_selected,
        n_selected_pos=n_selected_pos,
        expected_from_pool=2.8,
        expected_from_admitted=None,
        n_selected_pos_strict=None,
        enrichment_ratio=None,
        p_value=None,
        auroc_admitted=None,
        auroc_admitted_ci=None,
        n_clusters=None,
        funnel=[],
    )


def test_choose_floor_takes_the_most_binders_among_floors_that_fill_the_shortlist():
    rows = [
        _outcome(sp.FLOORS[0], sp.SHORTLIST, 6),
        _outcome(0.15, sp.SHORTLIST, 9),
        _outcome(0.20, sp.SHORTLIST, 7),
    ]
    chosen, reason = sp.choose_floor(rows)
    assert chosen == 0.15
    assert "train" in reason.lower()


def test_choose_floor_ignores_floors_that_cannot_fill_the_shortlist():
    """A floor fielding 12 designs with 10 binders has a better RATIO and a
    worse submission: eight slots the competition allowed were thrown away."""
    rows = [
        _outcome(sp.FLOORS[0], sp.SHORTLIST, 6),
        _outcome(0.50, 12, 10),
    ]
    chosen, _ = sp.choose_floor(rows)
    assert chosen == sp.FLOORS[0]


def test_choose_floor_breaks_ties_towards_the_lowest_floor():
    rows = [
        _outcome(sp.FLOORS[0], sp.SHORTLIST, 6),
        _outcome(0.15, sp.SHORTLIST, 8),
        _outcome(0.30, sp.SHORTLIST, 8),
    ]
    chosen, _ = sp.choose_floor(rows)
    assert chosen == 0.15


def test_choose_floor_raises_when_nothing_fills_the_shortlist():
    with pytest.raises(sp.SelectionPowerError, match="nothing to choose from"):
        sp.choose_floor([_outcome(0.9, 3, 2)])


def test_evaluate_refuses_a_floor_below_the_cascade_gate():
    """Same refusal `load_config` makes, so a sweep cannot silently include a
    duplicate of the status-quo row under a pickier-looking label."""

    class _Pop:
        records: list = []
        labels: list = []
        n_total = 0
        n_pos = 0

    with pytest.raises(sp.SelectionPowerError, match="below the cascade gate"):
        sp.evaluate(_Pop(), 0.001)


def test_campaign_narrowing_splits_the_reduction_between_the_two_steps():
    c = sp.campaign_narrowing(660, 0.635, shortlist=20)
    assert c.n_survivors == 419
    assert c.removed_by_cascade == 241
    assert c.removed_by_selection == 399
    assert c.removed_by_cascade + c.removed_by_selection == 660 - 20
    assert c.share_removed_cascade + c.share_removed_selection == pytest.approx(1.0)
    # The point of the table this feeds: by count, selection removes more.
    assert c.share_removed_selection > c.share_removed_cascade


def test_configured_campaign_reads_the_total_off_the_campaign_yaml(tmp_path):
    """The report must not hard-code a candidate total. This total has already
    moved once (660 -> 50), and a stale one makes the whole section a statement
    about a campaign nobody is running."""
    path = tmp_path / "campaign.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "budget": {
                    "survival_rate": 0.5,
                    "shortlist": 20,
                    "headroom": 1.5,
                    "paths": {"boltzgen": 9, "mosaic": 1},
                }
            }
        )
    )
    c = sp.configured_campaign(path)
    # ceil(20 * 1.5 / 0.5) = 60, rounded up to a multiple of 9+1 => 60
    assert c.n_candidates == 60
    assert c.n_survivors == 30
    assert c.survivors_per_slot == pytest.approx(1.5)
    assert "configured" in c.label


def test_configured_campaign_reads_the_real_campaign_file():
    """And it must work on the file actually in the repository -- which is a
    template whose target.structure is a REPLACE placeholder, so `load_config`
    cannot be the way this is read."""
    c = sp.configured_campaign()
    assert c.n_candidates > 0
    assert 0.0 < c.survival_rate <= 1.0
    assert c.removed_by_cascade + c.removed_by_selection == (
        c.n_candidates - min(c.shortlist, c.n_survivors)
    )


def test_configured_campaign_raises_without_a_budget_block(tmp_path):
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump({"name": "no_budget"}))
    with pytest.raises(sp.SelectionPowerError, match="no budget block"):
        sp.configured_campaign(path)


def test_campaign_narrowing_handles_a_pool_smaller_than_the_shortlist():
    """Fewer survivors than slots means the selection step removes nothing --
    not a negative count."""
    c = sp.campaign_narrowing(20, 0.5, shortlist=20)
    assert c.n_survivors == 10
    assert c.removed_by_selection == 0
    assert c.share_removed_cascade == pytest.approx(1.0)


def test_score_reads_the_same_quantity_the_ranking_sorts_on():
    """`selection_power._score` must mirror `run_cascade`'s ranking key. On the
    benchmark both equal `ipsae_min`, which is exactly why a record carrying a
    second predictor is the case worth asserting."""
    rec = _records([0.6])[0]
    assert sp._score(rec) == pytest.approx(0.6)
    rec.esmfold2_ipsae_min = 0.2
    assert sp._score(rec) == pytest.approx(0.2)


# --------------------------------------------------------------------------
# the shortlist script
# --------------------------------------------------------------------------


def test_pilot_shortlist_selects_twenty_from_the_committed_pilot_records():
    """The real data path, on the one input small enough to run in a test: 219
    committed records, no network, no GPU."""
    import pilot_shortlist as ps

    records = ps.load_records()
    assert len(records) == 219
    result = ps.select(records, ps.pilot_config())
    assert len(result.selected) == ps.SHORTLIST
    scores = [r.ipsae_min for r in result.selected]
    assert scores == sorted(scores, reverse=True)
    # Every selected design must have cleared the cascade's own ipsae gate.
    assert min(scores) > FilterSpec().ipsae_min


def test_pilot_shortlist_reports_fold_groups_as_not_computed_without_tmtools():
    """A missing structural pass must read as "not computed", never as a
    fold-group id of its own. The committed structures live outside the repo,
    so this is the normal state from a clean checkout."""
    import pilot_shortlist as ps

    result = ps.select(ps.load_records(), ps.pilot_config())
    status = ps.fold_group_status(result)
    if status.computed:
        pytest.skip("tmtools and structures are present; the fallback is not exercised")
    assert status.reason
    rec = result.selected[0]
    assert ps._fmt_fold(rec, status) == "not computed"


def test_pilot_shortlist_floor_effect_is_read_off_the_cascades_own_funnel():
    import pilot_shortlist as ps

    records = ps.load_records()
    cfg = ps.pilot_config()
    eff = ps.floor_effect(records, cfg, 0.15)
    assert eff.n_survivors == eff.n_admitted + eff.n_removed
    assert eff.n_removed > 0
    # The finding this file states in prose: on this campaign the recommended
    # floor removes survivors but does not change what is submitted.
    assert eff.shortlist_ids_unchanged
