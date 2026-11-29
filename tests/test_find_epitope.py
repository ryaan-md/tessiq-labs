"""Tests for pipeline/find_epitope.py.

`compute_contacts`/`suggest_hotspots` are checked against the demo target's
own worked example (targets/pdl1.yaml's header comment):
Y123/K124/D122/Y56/Q66/R113
are the top-6 contact residues on PD-L1 against PD-1 in 4ZQK, and Q66 is the
one deliberately dropped for spreading the patch past the single-interface
limit. `suggest_patch`'s coherence-pruning logic is also checked in
isolation against synthetic coordinates, independent of any real structure.

No network access: everything here reads the real, committed
`targets/structures/4zqk_reference_complex.cif` fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import find_epitope as fe  # noqa: E402
from validate_target import MAX_HOTSPOT_SPREAD_A  # noqa: E402

REFERENCE_COMPLEX = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"

# From targets/pdl1.yaml's header and the project handoff doc: author
# numbering, ranked by heavy-atom contact count at a 5.0 A cutoff.
EXPECTED_TOP6_CONTACTS = {123: 99, 124: 48, 122: 44, 56: 35, 66: 32, 113: 29}
EXPECTED_KEPT = {56, 113, 122, 123, 124}
EXPECTED_DROPPED = {66}


@pytest.fixture(scope="module")
def contacts():
    return fe.compute_contacts(REFERENCE_COMPLEX, "A", "B", cutoff=5.0)


def test_contacts_are_author_numbered_and_ranked_by_count(contacts):
    # Ranked descending by contact count.
    counts = [c.n_contacts for c in contacts]
    assert counts == sorted(counts, reverse=True)
    by_resnum = {c.resnum: c.n_contacts for c in contacts}
    for resnum, expected_n in EXPECTED_TOP6_CONTACTS.items():
        assert by_resnum[resnum] == expected_n


def test_compute_contacts_only_returns_residues_with_contact(contacts):
    assert all(c.n_contacts > 0 for c in contacts)


def test_unknown_chain_raises_epitope_error():
    with pytest.raises(fe.EpitopeError, match="Z"):
        fe.compute_contacts(REFERENCE_COMPLEX, "Z", "B")


def test_suggest_hotspots_reproduces_the_demo_worked_example():
    suggestion = fe.suggest_hotspots(REFERENCE_COMPLEX, "A", "B", cutoff=5.0)
    assert set(suggestion.hotspots) == EXPECTED_KEPT
    assert {r.resnum for r, _ in suggestion.dropped} == EXPECTED_DROPPED
    assert suggestion.numbering == "author"
    assert suggestion.max_pairwise_ca <= MAX_HOTSPOT_SPREAD_A
    # Matches targets/pdl1.yaml's documented 10.9 A within float/CB-fallback
    # rounding; the important thing is it is well under the 15 A limit.
    assert 10.0 < suggestion.max_pairwise_ca < 12.0


def test_dropped_reason_names_the_threshold(contacts):
    _, _, dropped, _ = fe.suggest_patch(contacts)
    (residue, reason) = next(d for d in dropped if d[0].resnum == 66)
    assert "15" in reason  # the A-unit single-interface limit
    assert residue.aa == "Q"


def test_suggest_hotspots_carries_the_full_contact_list(contacts):
    """EpitopeSuggestion.contacts is suggest_hotspots()'s own input contact
    list (compute_contacts()'s full return value, not just the top-N pool),
    so a caller can see which weaker-contact residues were never even
    considered -- pipeline/rationale.py uses this for its "what was
    rejected" evidence.
    """
    suggestion = fe.suggest_hotspots(REFERENCE_COMPLEX, "A", "B", cutoff=5.0)
    assert [c.resnum for c in suggestion.contacts] == [c.resnum for c in contacts]
    assert len(suggestion.contacts) > len(suggestion.candidates)
    assert all(c in suggestion.contacts for c in suggestion.candidates)


def test_epitope_suggestion_contacts_defaults_to_empty_when_built_by_hand():
    """run.py's `init` builds an EpitopeSuggestion directly from suggest_patch
    rather than suggest_hotspots, and never sets `contacts` -- the field must
    default to empty rather than require every existing caller to change.
    """
    suggestion = fe.EpitopeSuggestion(
        source="x", target_chain="A", partner_chain="B", cutoff=5.0,
        numbering="author", candidates=[], kept=[], dropped=[],
        max_pairwise_ca=0.0, max_spread_threshold=15.0,
    )
    assert suggestion.contacts == []


def test_render_suggestion_includes_evidence_and_disclaimer():
    suggestion = fe.suggest_hotspots(REFERENCE_COMPLEX, "A", "B", cutoff=5.0)
    text = fe.render_suggestion(suggestion)
    assert "Y123" in text and "Q66" in text
    assert "SUGGESTION, not a decision" in text
    assert all(str(h) in text for h in suggestion.hotspots)


# --------------------------------------------------------------------------
# suggest_patch in isolation: synthetic coordinates, no real structure
# --------------------------------------------------------------------------


def _residue(resnum, n_contacts, min_dist, xyz) -> fe.ContactResidue:
    return fe.ContactResidue(
        resnum=resnum, icode="", aa="A", n_contacts=n_contacts, min_dist=min_dist,
        ca=np.array(xyz, dtype=float),
    )


def test_suggest_patch_keeps_a_fully_coherent_pool():
    pool = [
        _residue(1, 50, 2.0, (0.0, 0.0, 0.0)),
        _residue(2, 40, 2.0, (5.0, 0.0, 0.0)),
        _residue(3, 30, 2.0, (5.0, 5.0, 0.0)),
    ]
    candidates, kept, dropped, spread = fe.suggest_patch(pool, max_candidates=3, max_spread=15.0)
    assert dropped == []
    assert {r.resnum for r in kept} == {1, 2, 3}
    assert spread == pytest.approx(7.0710678, rel=1e-4)


def test_suggest_patch_drops_the_weaker_contact_of_the_outlier_pair():
    # Residue 1 and 2 are close; residue 3 is far from both but has fewer
    # contacts than residue 1 and more than residue 2 is irrelevant -- the
    # pair that SETS the max spread is (1, 3), and 3 has fewer contacts, so
    # 3 must be the one dropped.
    pool = [
        _residue(1, 50, 2.0, (0.0, 0.0, 0.0)),
        _residue(2, 40, 2.0, (1.0, 0.0, 0.0)),
        _residue(3, 10, 2.0, (100.0, 0.0, 0.0)),
    ]
    candidates, kept, dropped, spread = fe.suggest_patch(pool, max_candidates=3, max_spread=15.0)
    assert {r.resnum for r in kept} == {1, 2}
    assert [r.resnum for r, _ in dropped] == [3]
    assert spread == pytest.approx(1.0)


def test_suggest_patch_respects_max_candidates():
    pool = [_residue(i, 100 - i, 2.0, (float(i), 0.0, 0.0)) for i in range(10)]
    candidates, kept, dropped, spread = fe.suggest_patch(pool, max_candidates=4, max_spread=1000.0)
    assert len(candidates) == 4
    assert {r.resnum for r in candidates} == {0, 1, 2, 3}  # the top 4 by contact count
    assert dropped == []  # spread limit is huge, nothing pruned


def test_suggest_patch_min_contacts_filters_the_pool():
    pool = [
        _residue(1, 50, 2.0, (0.0, 0.0, 0.0)),
        _residue(2, 1, 2.0, (1.0, 0.0, 0.0)),
    ]
    candidates, kept, dropped, spread = fe.suggest_patch(pool, max_candidates=5, min_contacts=10)
    assert {r.resnum for r in candidates} == {1}


def test_suggest_patch_empty_input_returns_empty():
    candidates, kept, dropped, spread = fe.suggest_patch([])
    assert candidates == kept == dropped == []
    assert spread == 0.0


def test_max_pairwise_spread_single_residue_is_zero():
    spread, pair = fe.max_pairwise_spread([_residue(1, 10, 2.0, (0.0, 0.0, 0.0))])
    assert spread == 0.0
    assert pair is None
