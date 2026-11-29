"""Tests for egfr_groundtruth/cascade_eval.py: wiring to pipeline/selection.py
and pipeline/qc.py (both imported unmodified) against small synthetic
designs. No network, no GPU -- ipsae_min here is a hand-picked number, not
anything Boltz computed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import cascade_eval as ce  # noqa: E402
from config import FilterSpec  # noqa: E402


def _design(
    design_id: str,
    sequence: str,
    *,
    tested: bool = True,
    binding: bool | None = False,
    iptm: float = 0.8,
    pae: float = 5.0,
) -> dict:
    return {
        "design_id": design_id,
        "sequence": sequence,
        "tested_for_binding": tested,
        "binding": binding,
        "af2_iptm": iptm,
        "af2_pae_interaction": pae,
    }


def _scored(design_id: str, ipsae_min: float | None, error: bool = False) -> dict:
    row = {"design_id": design_id}
    if error:
        row["score_error"] = "RuntimeError: boltz predict failed"
    else:
        row["ipsae_min"] = ipsae_min
    return row


# Short, QC-clean, spec-compliant sequences: no cysteine (FilterSpec defaults
# to forbid_cysteine=True), low instability index, distinct from each other.
# Verified with pipeline.qc.assess(..., FilterSpec()).passes before use.
_SEQ_A = "KALEEAKKLDEKALEEAKKLDEKALEEAKKLDEKAL"
_SEQ_B = "LAKEEAKKLDEKALEEAKKLDEKALEEAKKLDEKAL"
_SEQ_C = "EAKKLDEKALEEAKKLDEKALEEAKKLDEKALEEAK"
_SEQ_D = "DEKALEEAKKLDEKALEEAKKLDEKALEEAKKLDEK"
_SEQ_E = "AKKLDEKALEEAKKLDEKALEEAKKLDEKALEEAKK"


def test_build_population_excludes_untested_designs():
    designs = [
        _design("tested", _SEQ_A, tested=True, binding=True),
        _design("untested", _SEQ_B, tested=False, binding=None),
    ]
    scored = {"tested": _scored("tested", 0.7)}
    pop = ce.build_population(designs, scored)
    assert pop.n_total == 1
    assert pop.n_excluded_untested == 1
    assert [r.design_id for r in pop.records] == ["tested"]


def test_build_population_raises_on_missing_score_for_tested_design():
    designs = [_design("tested", _SEQ_A, tested=True, binding=True)]
    with pytest.raises(ce.CascadeEvalError, match="missing from scored records"):
        ce.build_population(designs, {})


def test_build_population_excludes_score_errors_rather_than_raising():
    designs = [
        _design("ok", _SEQ_A, tested=True, binding=True),
        _design("failed_fold", _SEQ_B, tested=True, binding=False),
    ]
    scored = {
        "ok": _scored("ok", 0.7),
        "failed_fold": _scored("failed_fold", None, error=True),
    }
    pop = ce.build_population(designs, scored)
    assert pop.n_total == 1
    assert pop.n_excluded_score_error == 1
    assert [r.design_id for r in pop.records] == ["ok"]


def _small_population() -> ce.LabeledPopulation:
    designs = [
        _design("binder1", _SEQ_A, binding=True, iptm=0.9, pae=3.0),
        _design("binder2", _SEQ_B, binding=True, iptm=0.85, pae=4.0),
        _design("nonbinder1", _SEQ_C, binding=False, iptm=0.2, pae=20.0),
        _design("nonbinder2", _SEQ_D, binding=False, iptm=0.3, pae=25.0),
        _design("nonbinder3", _SEQ_E, binding=False, iptm=0.1, pae=30.0),
    ]
    scored = {
        "binder1": _scored("binder1", 0.9),
        "binder2": _scored("binder2", 0.8),
        "nonbinder1": _scored("nonbinder1", 0.1),
        "nonbinder2": _scored("nonbinder2", 0.05),
        "nonbinder3": _scored("nonbinder3", 0.02),
    }
    return ce.build_population(designs, scored)


def test_eval_score_piece_on_a_clearly_separated_population():
    pop = _small_population()
    ids = [r.design_id for r in pop.records]
    scores = [r.ipsae_min for r in pop.records]
    piece = ce.eval_score_piece("headline", ids, scores, pop.labels)
    assert piece.auroc == pytest.approx(1.0)
    # The module's fixed ENRICHMENT_KS (10/20/50/100/200) are all bigger than
    # this 5-record population, so eval_score_piece reports none of them --
    # ranking order is checked directly instead.
    assert piece.enrichment == {}
    ids_m, scores_m, labels_m = ids, scores, pop.labels
    import metrics as bm  # noqa: PLC0415

    ranked = bm.rank_by_score(ids_m, scores_m, labels_m)
    assert ranked[:2] == [True, True]  # the two binders rank highest


def test_eval_qc_piece_runs_without_error_and_reports_a_lift():
    pop = _small_population()
    piece, lift = ce.eval_qc_piece(pop, FilterSpec())
    assert piece.auroc is None  # boolean gate, not a ranking
    assert lift.n_total == 5


def test_eval_full_cascade_recovers_the_strongest_designs():
    pop = _small_population()
    results = ce.eval_full_cascade(pop, FilterSpec(ipsae_min=0.3), n_finals=(2,))
    (result,) = results
    assert result.n_final == 2
    assert result.n_selected <= 2
    # Both known binders score well above the 0.3 threshold and the two
    # non-binders at 0.1/0.05/0.02 do not, so the cascade should recover at
    # least one real binder in a 2-slot final set.
    assert result.n_selected_pos >= 1
    assert any(s.name == "ipsae_threshold" for s in result.funnel)


def test_eval_full_cascade_is_honest_when_everything_is_filtered_out():
    pop = _small_population()
    # A threshold above every score in the population: nothing survives,
    # and that must come back as zero selected, not an exception or a
    # fabricated enrichment number.
    results = ce.eval_full_cascade(pop, FilterSpec(ipsae_min=0.99), n_finals=(2,))
    (result,) = results
    assert result.n_selected == 0
    assert result.enrichment is None
