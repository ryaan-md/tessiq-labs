"""Tests for pipeline/qc.py.

Sequences are real open-source ones where possible so the ProtParam numbers
are meaningful: villin headpiece HP36 (PDB 1VII) as the clean miniprotein and
protein G B1 domain (PDB 1PGA) as a sequence that clears every hard gate while
still carrying motif liabilities.
"""

from __future__ import annotations

import math

import pytest

from pipeline.config import FilterSpec
from pipeline.qc import LIABILITIES, assess, assess_many

VILLIN_HP36 = "MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"
GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"

DEFAULTS = FilterSpec()
# Cysteine chemistry is exercised separately from the blanket ban.
CYS_ALLOWED = FilterSpec(forbid_cysteine=False)
# The blanket ban is no longer the default -- 75.5% of the designs that
# genuinely bound in the laboratory carry a cysteine, so `forbid_cysteine`
# ships False (egfr_groundtruth/CASCADE_AUDIT.md). The gate still exists and
# still has to work when a campaign asks for it, so it is exercised through an
# explicit spec rather than through the defaults.
CYS_FORBIDDEN = FilterSpec(forbid_cysteine=True)
# Likewise the instability-index gate: deleted by default (it removed real
# binders faster than non-binders and showed no signal on expression), kept
# available for a campaign that wants it.
INSTABILITY_GATED = FilterSpec(instability_index=40.0)


def test_clean_miniprotein_passes():
    r = assess(VILLIN_HP36, DEFAULTS)
    assert r.passes, r.failures
    assert r.failures == []
    assert r.valid_alphabet
    assert r.length == 36
    assert r.cysteine_count == 0
    assert not r.odd_cysteines
    assert r.liability_count == 0
    assert r.max_hydrophobic_run == 3
    assert not r.low_complexity
    # Measured against the published gate values, which is what makes this a
    # clean sequence -- not against the shipped defaults, where the
    # instability gate is deliberately off.
    assert r.instability_index < INSTABILITY_GATED.instability_index
    assert r.gravy < DEFAULTS.gravy
    # ProtParam actually ran rather than silently degrading.
    assert 3000.0 < r.molecular_weight < 5000.0
    assert 0.0 < r.aromaticity < 1.0
    assert 0.0 < r.isoelectric_point < 14.0


def test_liabilities_are_reported_but_are_not_hard_gates():
    r = assess(GB1, DEFAULTS)
    assert r.passes, r.failures
    assert r.liability_count > 0


def test_odd_cysteine_count_fails_even_when_cysteine_is_allowed():
    odd = VILLIN_HP36 + "C"
    r = assess(odd, CYS_ALLOWED)
    assert r.cysteine_count == 1
    assert r.odd_cysteines
    assert not r.passes
    assert any("odd cysteine" in f for f in r.failures)

    even = VILLIN_HP36 + "CGEC"
    r2 = assess(even, CYS_ALLOWED)
    assert r2.cysteine_count == 2
    assert not r2.odd_cysteines
    assert not any("cysteine" in f for f in r2.failures), r2.failures


def test_forbid_cysteine_gate_names_the_positions():
    r = assess("MLSDEDFKACFGM", CYS_FORBIDDEN)
    assert not r.passes
    forbid = [f for f in r.failures if "forbid_cysteine" in f]
    assert len(forbid) == 1
    assert "[9]" in forbid[0]


def test_single_cysteine_is_rejected_by_parity_not_by_a_blanket_ban():
    """The shipped defaults permit cysteine but not an UNPAIRED one.

    This is the whole shape of the cysteine finding: all 53 designs that bound
    the target in the laboratory have an even cysteine count, so the parity
    rule costs nothing while the blanket ban removed three quarters of them.
    """
    one = assess("MLSDEDFKACFGM", DEFAULTS)
    assert not one.passes
    assert not any("forbid_cysteine" in f for f in one.failures)
    assert any("odd cysteine" in f for f in one.failures)

    two = assess("MLSDEDFKACFGMC", DEFAULTS)
    assert two.cysteine_count == 2
    assert two.passes, two.failures


def test_deamidation_motif_start_is_zero_based():
    # GB1 "ILNGK": the N of the NG motif is at 0-based index 7.
    r = assess(GB1, DEFAULTS)
    assert 7 in r.liabilities["deamidation"]
    assert GB1[7:9] == "NG"
    # And an isolated motif is found in an otherwise clean background.
    r2 = assess("MLSDEFKAVNGMTRSAFAQLPLWKQQELKKEKGLF", DEFAULTS)
    assert r2.liabilities["deamidation"] == [9]


def test_adjacent_deamidation_sites_are_counted_with_overlap():
    # Plain non-overlapping scanning reports one site for "NNN"; the middle
    # asparagine is a real second liability.
    r = assess("MLSDEFKAVNNNTRSAFAQLPLWKQQELKKEKGLF", DEFAULTS)
    assert r.liabilities["deamidation"] == [9, 10, 11]


def test_hydrophobic_run_of_seven_fails_and_is_measured_exactly():
    seq = "MLSDEFKAQ" + "AILMFWV" + "TRSKQQELKKEKGLQ"
    r = assess(seq, DEFAULTS)
    assert r.max_hydrophobic_run == 7
    assert not r.passes
    assert any("hydrophobic run of 7" in f for f in r.failures)
    # The {6,} regex sees it too, at the start of the run.
    assert r.liabilities["hydrophobic_run"] == [9]


def test_hydrophobic_run_below_the_regex_floor_is_still_measured():
    # Five hydrophobics: under the {6,} regex, at the FilterSpec default limit.
    seq = "MLSDEFKAQ" + "AILMF" + "TRSKQQELKKEKGLQ"
    r = assess(seq, DEFAULTS)
    assert r.max_hydrophobic_run == 5
    assert r.liabilities["hydrophobic_run"] == []
    assert not any("hydrophobic" in f for f in r.failures)


def test_non_standard_residue_degrades_instead_of_raising():
    # ProteinAnalysis raises KeyError (gravy/instability) and ValueError
    # (molecular_weight) on 'X'; assess() must swallow neither the fact nor
    # the sequence.
    seq = VILLIN_HP36[:10] + "X" + VILLIN_HP36[11:]
    r = assess(seq, DEFAULTS)
    assert not r.valid_alphabet
    assert not r.passes
    assert any("non-standard residue" in f and "'X'" in f for f in r.failures)
    assert any("[10]" in f for f in r.failures), r.failures
    for value in (
        r.gravy,
        r.instability_index,
        r.isoelectric_point,
        r.molecular_weight,
        r.aromaticity,
    ):
        assert math.isnan(value)
    # Cheap string-level facts are still reported.
    assert r.length == len(seq)
    assert r.cysteine_count == 0


def test_lowercase_is_rejected_not_coerced():
    r = assess(VILLIN_HP36.lower(), DEFAULTS)
    assert not r.valid_alphabet
    assert not r.passes


def test_length_cap_at_250():
    long_seq = (VILLIN_HP36 * 8)[:251]
    r = assess(long_seq, DEFAULTS)
    assert r.length == 251
    assert not r.passes
    assert any("251" in f and "250" in f for f in r.failures)

    assert assess(long_seq[:250], DEFAULTS).length == 250
    assert not any("exceeds" in f for f in assess(long_seq[:250], DEFAULTS).failures)

    # Explicit override, for the peptide formats with tighter caps.
    r2 = assess(VILLIN_HP36, DEFAULTS, max_length=30)
    assert any("exceeds the 30 aa" in f for f in r2.failures)


def test_instability_and_gravy_gates_are_inclusive():
    base = assess(VILLIN_HP36, DEFAULTS)
    at_instability = FilterSpec(instability_index=base.instability_index)
    assert any("instability index" in f for f in assess(VILLIN_HP36, at_instability).failures)
    at_gravy = FilterSpec(gravy=base.gravy)
    assert any("GRAVY" in f for f in assess(VILLIN_HP36, at_gravy).failures)


def test_low_complexity_flags():
    assert assess("MLSDEFKAQAAAATRSKQQELKKEKGLQ", DEFAULTS).low_complexity
    assert assess("MAGSAGSAGSAGSAGSAGSAGSEKLQ", DEFAULTS).low_complexity
    assert not assess(VILLIN_HP36, DEFAULTS).low_complexity


def test_homopolymer_and_polybasic():
    r = assess("MLSDEFKAQKKKKTRSQQELEEQLQ", DEFAULTS)
    assert r.max_homopolymer_run == 4
    assert r.liabilities["polybasic"] == [9]


def test_assess_many_preserves_order_and_reports_the_index():
    seqs = [VILLIN_HP36, GB1, VILLIN_HP36 + "C"]
    out = assess_many(seqs, DEFAULTS)
    assert [r.sequence for r in out] == seqs
    assert [r.passes for r in out] == [True, True, False]

    with pytest.raises(TypeError, match="sequence 1:"):
        assess_many([VILLIN_HP36, None], DEFAULTS)


def test_bad_input_fails_loudly():
    with pytest.raises(ValueError, match="empty"):
        assess("", DEFAULTS)
    with pytest.raises(ValueError, match="whitespace"):
        assess(VILLIN_HP36 + "\n", DEFAULTS)
    with pytest.raises(TypeError):
        assess(float("nan"), DEFAULTS)


def test_liability_patterns_match_tool_facts_verbatim():
    assert LIABILITIES == {
        "deamidation": (r"N[GSNTH]", "NG/NS high, NN/NT moderate"),
        "isomerization": (r"D[GSTDH]", "Asp isomerization"),
        "N-glycosylation": (r"N[^P][ST]", "NxS/T sequon"),
        "polybasic": (r"[KR]{3,}", "proteolysis / charge patch"),
        "hydrophobic_run": (r"[AILMFWVY]{6,}", "aggregation"),
    }


def test_glycosylation_sequon_respects_the_proline_exclusion():
    assert assess("MLSDEFKAQNPSTRSQQELEEQLQ", DEFAULTS).liabilities["N-glycosylation"] == []
    assert assess("MLSDEFKAQNASTRSQQELEEQLQ", DEFAULTS).liabilities["N-glycosylation"] == [9]
