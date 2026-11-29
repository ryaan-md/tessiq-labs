"""Tests for egfr_groundtruth/build_dataset.py's validation logic, using
small synthetic rows -- never the real fetched data, and no network. The
real fetch lives only in egfr_groundtruth/fetch_dataset.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "egfr_groundtruth"))

import build_dataset as bd  # noqa: E402


def _row(**overrides) -> dict:
    base = {
        "username": "someone",
        "name": "design_1",
        "kd": "1.2e-9",
        "binding_strength": "strong",
        "binding": "true",
        "expression": "high",
        "sequence": "ACDEFGHIKLMNPQRSTVWY",
        "dna": "ATG...",
        "pae_interaction": "8.5",
        "esm_pll": "-120.0",
        "iptm": "0.8",
        "plddt": "85.0",
        "similarity_check": "",
        "design_models": '["x"]',
    }
    base.update(overrides)
    return base


def test_build_designs_parses_a_well_formed_row():
    (design,) = bd.build_designs([_row()])
    assert design.design_id == "design_1"
    assert design.sequence == "ACDEFGHIKLMNPQRSTVWY"
    assert design.length == 20
    assert design.expressed is True
    assert design.tested_for_binding is True
    assert design.binding is True
    assert design.kd == pytest.approx(1.2e-9)
    assert design.af2_iptm == pytest.approx(0.8)


def test_build_designs_untested_design_has_none_binding_not_false():
    # AF2/ESM metrics are computed from the sequence alone, before any wet-lab
    # step, so a never-expressed design still carries them in the real data
    # (verified against egfr_groundtruth/data/raw/result_summary.csv: all 22
    # expression="none" rows have iptm/pae_interaction/etc. populated) --
    # only kd and the binding call are genuinely absent.
    row = _row(
        name="never_expressed",
        binding="unknown",
        binding_strength="unknown",
        expression="none",
        kd="",
    )
    (design,) = bd.build_designs([row])
    assert design.expressed is False
    assert design.tested_for_binding is False
    assert design.binding is None


def test_build_designs_rejects_duplicate_design_id():
    with pytest.raises(bd.DatasetError, match="duplicate"):
        bd.build_designs([_row(), _row()])


def test_build_designs_rejects_non_standard_residue():
    with pytest.raises(bd.DatasetError, match="non-standard"):
        bd.build_designs([_row(sequence="ACDEFGHIKLMNPQRSTVWX")])


def test_build_designs_rejects_empty_sequence():
    with pytest.raises(bd.DatasetError, match="empty sequence"):
        bd.build_designs([_row(sequence="")])


def test_build_designs_rejects_unexpected_expression_value():
    with pytest.raises(bd.DatasetError, match="expression"):
        bd.build_designs([_row(expression="extremely_high")])


def test_build_designs_rejects_inconsistent_tested_vs_expressed():
    # expression says it was made, but binding says it was never assayed --
    # that combination should never occur and must raise, not silently pass.
    with pytest.raises(bd.DatasetError, match="untested"):
        bd.build_designs([_row(expression="high", binding="unknown")])


def test_build_designs_requires_af2_metrics_when_tested():
    with pytest.raises(bd.DatasetError, match="AF2/ESM metrics"):
        bd.build_designs([_row(iptm="")])


def test_split_reference_controls_separates_by_empty_username():
    rows = [
        _row(name="Cetuximab_scFv", username=""),
        _row(name="Human_EGF", username=""),
        _row(name="real_design", username="alice"),
    ]
    designs, controls = bd.split_reference_controls(rows)
    assert {r["name"] for r in designs} == {"real_design"}
    assert {r["name"] for r in controls} == {"Cetuximab_scFv", "Human_EGF"}


def test_split_reference_controls_rejects_unexpected_control_set():
    rows = [_row(name="someone_elses_control", username="")]
    with pytest.raises(bd.DatasetError, match="expected exactly the reference controls"):
        bd.split_reference_controls(rows)


def test_recover_target_sequence_finds_the_common_suffix():
    designs_by_id = {
        "d1": {"sequence": "AAAA"},
        "d2": {"sequence": "CCCCCC"},
    }
    destress_rows = [
        {"design_name": "d1", "full_sequence": "AAAA" + "EGFRTARGET"},
        {"design_name": "d2", "full_sequence": "CCCCCC" + "EGFRTARGET"},
    ]
    target = bd.recover_target_sequence(destress_rows, designs_by_id)
    assert target == "EGFRTARGET"


def test_recover_target_sequence_matches_chain_suffixed_names():
    designs_by_id = {"d1": {"sequence": "AAAA"}}
    destress_rows = [{"design_name": "d1_chainA", "full_sequence": "AAAA" + "TARGETSEQ"}]
    assert bd.recover_target_sequence(destress_rows, designs_by_id) == "TARGETSEQ"


def test_recover_target_sequence_rejects_disagreeing_suffixes():
    designs_by_id = {"d1": {"sequence": "AAAA"}, "d2": {"sequence": "CCCC"}}
    destress_rows = [
        {"design_name": "d1", "full_sequence": "AAAA" + "TARGETONE"},
        {"design_name": "d2", "full_sequence": "CCCC" + "TARGETTWO"},
    ]
    with pytest.raises(bd.DatasetError, match="distinct suffixes"):
        bd.recover_target_sequence(destress_rows, designs_by_id)


def test_recover_target_sequence_rejects_unmatched_design_name():
    with pytest.raises(bd.DatasetError, match="no matching row"):
        bd.recover_target_sequence(
            [{"design_name": "nobody_home", "full_sequence": "WHATEVER"}], {}
        )


def test_recover_target_sequence_rejects_prefix_mismatch():
    designs_by_id = {"d1": {"sequence": "AAAA"}}
    destress_rows = [{"design_name": "d1", "full_sequence": "ZZZZTARGET"}]
    with pytest.raises(bd.DatasetError, match="does not start with"):
        bd.recover_target_sequence(destress_rows, designs_by_id)
