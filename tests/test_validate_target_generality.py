"""Does validate_target.py get the right answer on a target it was not
written against?

Every test so far in this repo runs against PD-L1 (author 18-132, ATOM-only,
contiguous, single chain, first chain in its file) -- chosen partly because
the upstream tools were already known to parse it cleanly. This module runs
the same validation path against real structures that differ from that demo
along the axes most likely to break the numbering conversion: a much larger
chain, a much smaller one, a chain with a real gap in the observed density,
author numbering far from 1, a target that is not the first chain in its
file, heteroatoms (a glycan, an ion, a cryoprotectant, water), the same
protein in both mmCIF and legacy PDB, and a modified residue resolved in the
polymer backbone.

No network access: every fixture here is either already committed
(`targets/structures/4zqk_reference_complex.cif`) or a small, real structure
fetched once from the PDBe mirror and trimmed, committed under
`tests/fixtures/`. None are synthetic.

Fixture provenance (fetched 2026-11-28 from
https://www.ebi.ac.uk/pdbe/entry-files/download/<id>.cif, PDBe mirror):

  tests/fixtures/crambin.cif / .pdb
      PDB 1CRN (crambin), chain A, 46 residues, author 1-46, no heteroatoms.
      Committed as downloaded in both native formats -- not interconverted --
      to test mmCIF vs. PDB parsing of the *same* deposited coordinates.

  tests/fixtures/spike_window.cif
      PDB 6VXX (SARS-CoV-2 spike glycoprotein, closed state, cryo-EM), chain
      A, trimmed to the author 27-350 window (972 residues observed in the
      full chain; this window alone already has real internal gaps and
      glycans, so the rest was dropped to keep the file small). 6 of the
      directly protein-bonded NAG (glycan) units in that window were kept;
      the rest of entity 2/3 (other glycan trees, other chains) were
      dropped.

  tests/fixtures/semet_mod.cif
      PDB 3oms (PhnB-like domain-containing protein), chain A, author 6-134.
      Selenomethionine-substituted (SeMet phasing): 5 MSE residues resolved
      in the backbone. Trimmed to keep the protein chain, both EDO
      (ethylene glycol, cryoprotectant) molecules, and 3 of ~103 waters (sugar-
      /ligand-free; EDO is the "bound small molecule" case here).

  tests/fixtures/trpcage_nmr.pdb
      PDB 1L2Y (Trp-cage miniprotein construct TC5b), solution NMR, 20
      residues, author 1-20. Trimmed from 38 deposited models to the first
      3 (plain MODEL/ENDMDL text slicing of the original file -- no
      Bio.PDB round-trip, which turned out to corrupt multi-model mmCIF on
      rewrite; see the docstring note in this file's history / the PR).

  targets/structures/4zqk_reference_complex.cif
      Already committed (PDB 4ZQK). Chain B (PD-1) is reused here: it is
      the *second* chain in the file, author 33-146, and has a real
      8-residue gap (85-92 missing, disordered loop). No new fetch needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import BinderSpec, TargetConfig  # noqa: E402
import validate_target as vt  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
FOUR_ZQK = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"


def _cfg(structure: Path, chain: str, hotspots: list[int], **kw) -> TargetConfig:
    return TargetConfig(
        name=kw.pop("name", "generality_test"),
        structure=structure,
        chain=chain,
        numbering="author",
        hotspots=hotspots,
        binders=[BinderSpec(format="miniprotein", length_min=50, length_max=90, n_designs=10)],
        **kw,
    )


# ---------------------------------------------------------------------------
# small protein, and the same protein in both mmCIF and legacy PDB
# ---------------------------------------------------------------------------


def test_small_protein_crambin_resolves_correct_identities():
    cfg = _cfg(FIXTURES / "crambin.cif", "A", [1, 20, 46])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    assert report.n_residues == 46
    assert report.author_range == (1, 46)
    by_given = {h["given"]: h for h in report.hotspots}
    # Crambin's real sequence (Hendrickson & Teeter 1981): starts TTCC...,
    # has a Gly at 20, ends ...DYAN (Asn46).
    assert by_given[1]["label"] == "T1"
    assert by_given[20]["label"] == "G20"
    assert by_given[46]["label"] == "N46"
    # No gap, no offset: sequential numbering equals author numbering here.
    assert by_given[1]["boltzgen_index"] == 1 and by_given[1]["mosaic_index"] == 0
    assert by_given[46]["boltzgen_index"] == 46 and by_given[46]["mosaic_index"] == 45


def test_mmcif_and_pdb_formats_of_the_same_structure_agree():
    """Same deposited coordinates, two different file formats: every field
    validate() produces must match exactly, not just "both pass".
    """
    cfg_cif = _cfg(FIXTURES / "crambin.cif", "A", [1, 20, 46])
    cfg_pdb = _cfg(FIXTURES / "crambin.pdb", "A", [1, 20, 46])
    report_cif = vt.validate(cfg_cif)
    report_pdb = vt.validate(cfg_pdb)

    assert report_cif.ok and report_pdb.ok
    assert report_cif.sequence == report_pdb.sequence
    assert report_cif.author_range == report_pdb.author_range
    assert report_cif.boltzgen_binding == report_pdb.boltzgen_binding
    assert report_cif.mosaic_epitope_idx == report_pdb.mosaic_epitope_idx
    assert [h["label"] for h in report_cif.hotspots] == [h["label"] for h in report_pdb.hotspots]
    assert [h["rsa"] for h in report_cif.hotspots] == [h["rsa"] for h in report_pdb.hotspots]
    assert report_cif.warnings == report_pdb.warnings


# ---------------------------------------------------------------------------
# large protein, with real internal gaps and real N-glycosylation
# ---------------------------------------------------------------------------


def test_large_gapped_glycosylated_protein_gets_correct_indices():
    """SARS-CoV-2 spike, chain A, author window 27-350. 972 residues in the
    full chain -- almost 10x PD-L1's 115 -- and this window alone carries
    four real missing-density gaps (confirmed against PDBe's
    residue_listing API before trimming) plus six real N-glycosylation
    sites. N61/N122/N165/N282/N331/N343 are documented spike glycosylation
    sites (Watanabe et al. 2020); the fixture's own N-X-S/T sequon
    detection finds exactly those residues as Asn with a bonded NAG,
    independent confirmation that the structure parses correctly.

    Expected indices are hand-computed from the author numbering and the
    known gap sizes, not copied from a prior run of this code:
      N61  -> no gap before it:                 61-27+1       = 35
      N165 -> gaps 70-79 (10) + 144-164 (21):    165-27+1-31   = 108
      N282 -> + gaps 173-185 (13) + 246-262(17): 282-27+1-61   = 195
    """
    cfg = _cfg(FIXTURES / "spike_window.cif", "A", [61, 165, 282])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    assert report.n_residues > 2 * 115  # "substantially larger" than the demo
    assert report.author_range == (27, 350)

    by_given = {h["given"]: h for h in report.hotspots}
    assert by_given[61]["label"] == "N61"
    assert by_given[61]["boltzgen_index"] == 35
    assert by_given[61]["mosaic_index"] == 34

    assert by_given[165]["label"] == "N165"
    assert by_given[165]["boltzgen_index"] == 108
    assert by_given[165]["mosaic_index"] == 107

    assert by_given[282]["label"] == "N282"
    assert by_given[282]["boltzgen_index"] == 195
    assert by_given[282]["mosaic_index"] == 194

    assert any("not contiguous" in w for w in report.warnings)
    assert any("N-X-S/T N-glycosylation sequon" in w and "N61" in w for w in report.warnings)
    assert any("N-acetylglucosamine (glycan)" in w for w in report.warnings)


def test_gap_does_not_shift_index_for_residue_right_after_it():
    """The residue immediately after a gap must get the very next compact
    index, not one that skips ahead by the gap size -- that is the whole
    point of counting observed residues rather than author numbers.
    N165 immediately follows the 144-164 gap (21 missing residues).
    """
    cfg = _cfg(FIXTURES / "spike_window.cif", "A", [164, 165])
    report = vt.validate(cfg)
    # 164 is inside the gap (missing density) and must not resolve.
    resolved_given = {h["given"] for h in report.hotspots}
    assert 164 not in resolved_given
    assert any("hotspot 164 is not an observed residue" in e for e in report.errors)
    by_given = {h["given"]: h for h in report.hotspots}
    assert by_given[165]["boltzgen_index"] == 108


# ---------------------------------------------------------------------------
# multi-chain structure, target chain is not the first chain, with a gap
# ---------------------------------------------------------------------------


def test_nonfirst_chain_with_gap_and_offset_numbering():
    """4ZQK's chain B (PD-1) is the second chain in the file, author
    numbering starts at 33 (nowhere near 1), and has a real 8-residue gap
    (85-92 disordered). Expected indices, hand-computed:
      F82 -> no gap before it:          82-33+1     = 50
      E84 -> still before the gap:      84-33+1     = 52
      S93 -> right after the 8-gap:     93-33+1-8   = 53
      F95 ->                            95-33+1-8   = 55
    """
    cfg = _cfg(FOUR_ZQK, "B", [82, 84, 93, 95])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    assert report.chain == "B"
    assert report.author_range == (33, 146)

    by_given = {h["given"]: h for h in report.hotspots}
    assert by_given[82]["label"] == "F82" and by_given[82]["boltzgen_index"] == 50
    assert by_given[84]["label"] == "E84" and by_given[84]["boltzgen_index"] == 52
    assert by_given[93]["label"] == "S93" and by_given[93]["boltzgen_index"] == 53
    assert by_given[95]["label"] == "F95" and by_given[95]["boltzgen_index"] == 55
    # Mosaic indices are the same minus one.
    assert by_given[93]["mosaic_index"] == 52

    assert any("not contiguous" in w and "84->93" in w for w in report.warnings)


def test_hotspot_inside_the_gap_itself_is_refused_not_guessed():
    cfg = _cfg(FOUR_ZQK, "B", [88])  # 85-92 is missing density
    report = vt.validate(cfg)
    assert not report.ok
    assert any("hotspot 88 is not an observed residue" in e for e in report.errors)


# ---------------------------------------------------------------------------
# heteroatoms: ion, water (already-committed file); bound small molecule
# (new fixture, shared with the modified-residue case below)
# ---------------------------------------------------------------------------


def test_ion_and_water_are_reported_not_silently_dropped():
    """4ZQK chain A carries a bound sodium ion and crystallographic waters.
    Neither should silently vanish, and a plain exposed hotspot elsewhere
    on the chain must still resolve normally. 31/32/33 sit away from the
    real PD-1 interface (TOOL_FACTS' own hotspot picks are 56/113/122-124),
    which matters here specifically because chain B -- PD-1 itself -- is
    still in this file; validate_target computes SASA on the *whole*
    structure on purpose, so the true interface residues read as buried by
    their real binding partner, not as a defect in this test.
    """
    cfg = _cfg(FOUR_ZQK, "A", [31, 32, 33])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    summary = next(w for w in report.warnings if "non-amino-acid residue(s)" in w)
    assert "sodium ion (NA)" in summary
    assert "water (HOH)" in summary


# ---------------------------------------------------------------------------
# modified / non-standard residue resolved in the polymer backbone
# ---------------------------------------------------------------------------


def test_modified_residue_in_backbone_is_refused_globally():
    """3oms (SeMet-phased) has 5 selenomethionines resolved in the chain.
    Each one is a real, observed backbone residue that AA3_TO_1 does not
    recognize; left unhandled, every hotspot after the first one would
    silently get the wrong sequential index. This must refuse -- for the
    whole chain, not just for a hotspot that happens to land on one of
    them -- because the danger is systemic, not local.

    Residue 42 (Glu, relative SASA 0.70) is a perfectly ordinary, exposed,
    far-from-any-MSE hotspot. It must still be refused: the defect is that
    *every* index past position 13 is unreliable, not that this specific
    hotspot is unresolvable.
    """
    cfg = _cfg(FIXTURES / "semet_mod.cif", "A", [42])
    report = vt.validate(cfg)
    assert not report.ok
    messages = " ".join(report.errors)
    assert "selenomethionine (modified residue) (MSE)" in messages
    assert "full N/CA/C backbone" in messages
    # All five MSE positions are named, not just the first.
    for author in (13, 22, 64, 80, 107):
        assert f"residue {author} " in messages
    # This is a modified residue, not a missing-density gap: the generic
    # contiguity warning must not fire and muddy the real diagnosis.
    assert not any("not contiguous" in w for w in report.warnings)
    # The bound small molecule (EDO) is still reported as an ordinary
    # heteroatom warning alongside the hard error.
    assert any("ethylene glycol (cryoprotectant) (EDO)" in w for w in report.warnings)


def test_hotspot_exactly_on_a_modified_residue_is_unresolved_not_misidentified():
    cfg = _cfg(FIXTURES / "semet_mod.cif", "A", [13])
    report = vt.validate(cfg)
    assert not report.ok
    # It must show up as a plain "not observed" resolution failure, never
    # as if it silently matched some other residue.
    assert any("hotspot 13 is not an observed residue" in e for e in report.errors)
    assert report.hotspots == []


# ---------------------------------------------------------------------------
# NMR / multi-model structure
# ---------------------------------------------------------------------------


def test_nmr_multimodel_structure_uses_first_model_consistently():
    """Trp-cage TC5b, 3 of its 38 deposited NMR models kept. All models
    share the same sequence/numbering by construction (one NMR ensemble,
    one chain) -- the real question is whether validate() picks a single
    model and reports it consistently rather than mixing coordinates
    across models or crashing on the MODEL/ENDMDL structure.

    Ground truth for the sequence (Neidigh et al. 2002, construct TC5b):
    NLYIQWLKDGGPSSGRPPPS -- independent of this fixture/pipeline.
    """
    cfg = _cfg(FIXTURES / "trpcage_nmr.pdb", "A", [1, 10, 20])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    assert report.sequence == "NLYIQWLKDGGPSSGRPPPS"
    by_given = {h["given"]: h for h in report.hotspots}
    assert by_given[1]["label"] == "N1"
    assert by_given[10]["label"] == "G10"
    assert by_given[20]["label"] == "S20"
    # No gap, no offset, no heteroatoms in this tiny construct.
    assert not any("not contiguous" in w for w in report.warnings)
    assert not any("non-amino-acid" in w for w in report.warnings)


def test_nmr_structure_is_deterministic_across_repeated_validation():
    """Calling validate() twice on the same multi-model file must give
    the same answer -- guards against any model-iteration-order surprise
    (e.g. iterating `structure` instead of fixing on the first model).
    """
    cfg = _cfg(FIXTURES / "trpcage_nmr.pdb", "A", [10])
    r1 = vt.validate(cfg)
    r2 = vt.validate(cfg)
    assert r1.sequence == r2.sequence
    assert r1.hotspots == r2.hotspots
