"""Tests for the discarded-heteroatom warnings in pipeline/validate_target.py.

`load_target_chain` only keeps the 20 standard amino acids with a CA atom;
everything else (a glycan, a bound ligand, a metal, water) used to be
dropped with no record at all. A glycosylated hotspot would still resolve
to the right residue identity and pass validation, while every downstream
stage designs/scores/folds a bare side chain that does not match the
modeled surface. This module checks that discarding is now reported, with
proximity to the actual hotspots, and never turns into a new hard gate
unless explicitly opted into.

No network access: structures here are built in-memory and written to
`tmp_path`, never fetched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import Atom, Chain, Model, PDBIO, Residue, Structure

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import BinderSpec, TargetConfig, load_config  # noqa: E402
import validate_target as vt  # noqa: E402

PDL1 = REPO_ROOT / "targets" / "pdl1.yaml"


def _atom(name: str, coord: np.ndarray, element: str, serial: int) -> Atom.Atom:
    return Atom.Atom(name, np.asarray(coord, dtype=float), 20.0, 1.0, " ", name, serial, element=element)


def _aa_residue(resname: str, resnum: int, ca: np.ndarray, serial: list[int]) -> Residue.Residue:
    res = Residue.Residue((" ", resnum, " "), resname, "")
    for name, offset, element in (
        ("N", (-1.0, 0.3, 0.0), "N"),
        ("CA", (0.0, 0.0, 0.0), "C"),
        ("C", (1.0, -0.3, 0.0), "C"),
        ("O", (1.4, -1.3, 0.0), "O"),
        ("CB", (0.0, 1.5, 0.3), "C"),
    ):
        serial[0] += 1
        res.add(_atom(name, ca + np.array(offset), element, serial[0]))
    return res


def build_fixture(tmp_path: Path) -> Path:
    """A 10-residue synthetic chain A:

    - residue 5 is an Asn that both starts an N-X-S/T sequon (N5-A6-S7) AND
      has a glycan (NAG) heteroatom bonded 1.5 A from its CB.
    - a lone water sits 80+ A from the chain, to exercise the "discarded but
      not bonded to anything" branch and the general count/kind summary.
    """
    structure = Structure.Structure("synthetic")
    model = Model.Model(0)
    chain = Chain.Chain("A")
    structure.add(model)
    model.add(chain)

    serial = [0]
    names = {
        1: "ALA", 2: "ALA", 3: "ALA", 4: "ALA", 5: "ASN",
        6: "ALA", 7: "SER", 8: "ALA", 9: "ALA", 10: "ALA",
    }
    for i in range(1, 11):
        ca = np.array([3.8 * (i - 1), 0.0, 0.0])
        chain.add(_aa_residue(names[i], i, ca, serial))

    cb5 = np.array([3.8 * 4, 1.5, 0.3])
    glycan = Residue.Residue(("H_NAG", 201, " "), "NAG", "")
    serial[0] += 1
    glycan.add(_atom("C1", cb5 + np.array([0.0, 0.0, 1.5]), "C", serial[0]))
    chain.add(glycan)

    water = Residue.Residue(("W", 301, " "), "HOH", "")
    serial[0] += 1
    water.add(_atom("O", np.array([99.0, 99.0, 99.0]), "O", serial[0]))
    chain.add(water)

    out = tmp_path / "heteroatom_target.pdb"
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out))
    return out


def _cfg(structure: Path, hotspots: list[int]) -> TargetConfig:
    return TargetConfig(
        name="het_test",
        structure=structure,
        chain="A",
        numbering="author",
        hotspots=hotspots,
        binders=[BinderSpec(format="miniprotein", length_min=50, length_max=90, n_designs=10)],
    )


@pytest.fixture(scope="module")
def fixture_path(tmp_path_factory) -> Path:
    return build_fixture(tmp_path_factory.mktemp("het"))


def test_load_target_chain_reports_discarded_heteroatoms(fixture_path):
    residues, discarded = vt.load_target_chain(fixture_path, "A")
    assert len(residues) == 10
    assert {d.resname for d in discarded} == {"NAG", "HOH"}


def test_demo_target_stays_silent(fixture_path):
    """The ATOM-only demo must not grow any new warnings from this change."""
    cfg = load_config(PDL1)
    residues, discarded = vt.load_target_chain(cfg.structure, cfg.chain)
    assert discarded == []
    report = vt.validate(cfg)
    assert not any("heteroatom" in w or "non-amino-acid" in w for w in report.warnings)


def test_general_summary_reports_kind_count_and_proximity(fixture_path):
    report = vt.validate(_cfg(fixture_path, [2]))
    summary = next(w for w in report.warnings if "non-amino-acid residue(s)" in w)
    assert "2 non-amino-acid residue(s)" in summary
    assert "N-acetylglucosamine (glycan) (NAG) x1 (bonded near: N5)" in summary
    assert "water (HOH) x1 (not within bonding distance of chain A)" in summary


def test_hotspot_bonded_to_heteroatom_is_warned_by_default(fixture_path):
    report = vt.validate(_cfg(fixture_path, [5]))
    assert report.ok
    assert any(
        "hotspot N5 is bonded to a discarded heteroatom" in w and "NAG" in w
        for w in report.warnings
    )
    assert not any("bonded to a discarded heteroatom" in e for e in report.errors)


def test_hotspot_bonded_to_heteroatom_refused_when_strict(fixture_path):
    report = vt.validate(_cfg(fixture_path, [5]), strict_heteroatom_hotspots=True)
    assert not report.ok
    assert any(
        "bonded to a discarded heteroatom" in e and "strict_heteroatom_hotspots" in e
        for e in report.errors
    )


def test_strict_mode_does_not_affect_unrelated_hotspots(fixture_path):
    """Opting in must not change the outcome for a hotspot with no heteroatom nearby."""
    report = vt.validate(_cfg(fixture_path, [2]), strict_heteroatom_hotspots=True)
    assert report.ok


def test_glycosylation_sequon_is_flagged(fixture_path):
    report = vt.validate(_cfg(fixture_path, [5]))
    assert any(
        "N-X-S/T N-glycosylation sequon" in w and "N5-A6-S7" in w for w in report.warnings
    )


def test_non_sequon_non_bonded_hotspot_is_unaffected(fixture_path):
    report = vt.validate(_cfg(fixture_path, [2]))
    assert not any("A2" in w and ("heteroatom" in w or "sequon" in w) for w in report.warnings)


def test_pdb_with_bonded_heteroatom_recommends_mmcif(fixture_path):
    report = vt.validate(_cfg(fixture_path, [2]))
    assert any(
        "SEQRES" in w and "mmCIF" in w and "PDB file" in w for w in report.warnings
    )


def test_unbonded_heteroatom_alone_does_not_trigger_mmcif_warning(fixture_path):
    """Only a chain-bonded heteroatom (a modified-residue case) implicates
    SEQRES; a free ligand/water in its own non-polymer subchain does not
    (per BoltzGen's README), so a structure with only that should stay
    silent on the mmCIF recommendation.
    """
    structure = Structure.Structure("water_only")
    model = Model.Model(0)
    chain = Chain.Chain("A")
    structure.add(model)
    model.add(chain)
    serial = [0]
    for i in range(1, 4):
        ca = np.array([3.8 * (i - 1), 0.0, 0.0])
        chain.add(_aa_residue("ALA", i, ca, serial))
    water = Residue.Residue(("W", 301, " "), "HOH", "")
    serial[0] += 1
    water.add(_atom("O", np.array([99.0, 99.0, 99.0]), "O", serial[0]))
    chain.add(water)

    out = Path(fixture_path).parent / "water_only.pdb"
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out))

    cfg = _cfg(out, [2])
    report = vt.validate(cfg)
    assert any("non-amino-acid residue(s)" in w for w in report.warnings)
    assert not any("SEQRES" in w for w in report.warnings)
