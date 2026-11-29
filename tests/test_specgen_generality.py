"""End-to-end (validate -> specgen) checks on the same real, unfamiliar
targets as tests/test_validate_target_generality.py.

validate_target.py converting author numbers correctly is necessary but not
sufficient: specgen.py is the thing that actually writes the number BoltzGen
will read. These tests run the full local, free path -- validate() then
write_specs() -- and check the *selector string actually written to the
spec YAML*, not just the report object, for targets that differ from the
PD-L1 demo on size, gaps, chain position, and modified residues. See that
file's module docstring for fixture provenance; no network access, no new
fixtures (reuses the same ones).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import BinderSpec, TargetConfig  # noqa: E402
from specgen import SpecError, write_specs  # noqa: E402
import validate_target as vt  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
FOUR_ZQK = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"


def _cfg(structure: Path, chain: str, hotspots: list[int]) -> TargetConfig:
    return TargetConfig(
        name="specgen_generality",
        structure=structure,
        chain=chain,
        numbering="author",
        hotspots=hotspots,
        binders=[BinderSpec(format="miniprotein", length_min=50, length_max=90, n_designs=5)],
    )


def _written_selector(cfg: TargetConfig, report: vt.ValidationReport, tmp_path: Path) -> str:
    (spec,) = write_specs(cfg, report, tmp_path)
    body = yaml.safe_load(spec.path.read_text())
    target_entity = next(e["file"] for e in body["entities"] if "file" in e)
    (binding,) = target_entity["binding_types"]
    assert binding["chain"]["id"] == cfg.chain
    return binding["chain"]["binding"]


def test_specgen_on_nonfirst_chain_with_a_gap(tmp_path):
    """PD-1 is chain B, not chain A, in 4ZQK, and has a real 8-residue gap.
    The written BoltzGen selector must be the compact index, hand-computed
    in test_validate_target_generality.py as 50,52..53,55 for these four
    author numbers -- the gap must collapse the selector into a *range*
    (52..53), not list every author number through it.
    """
    cfg = _cfg(FOUR_ZQK, "B", [82, 84, 93, 95])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    selector = _written_selector(cfg, report, tmp_path)
    assert selector == "50,52..53,55"


def test_specgen_on_large_gapped_target(tmp_path):
    """Spike window, author 113/123/124 -> hand-computed compact indices
    77/87/88 (see test_validate_target_generality for the arithmetic).
    123 and 124 are adjacent observed residues, so the selector must
    collapse them into one range.
    """
    cfg = _cfg(FIXTURES / "spike_window.cif", "A", [113, 123, 124])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    selector = _written_selector(cfg, report, tmp_path)
    assert selector == "77,87..88"


def test_specgen_small_protein_cif_and_pdb_emit_the_same_selector(tmp_path):
    cfg_cif = _cfg(FIXTURES / "crambin.cif", "A", [1, 20, 46])
    cfg_pdb = _cfg(FIXTURES / "crambin.pdb", "A", [1, 20, 46])
    report_cif = vt.validate(cfg_cif)
    report_pdb = vt.validate(cfg_pdb)
    assert report_cif.ok and report_pdb.ok

    sel_cif = _written_selector(cfg_cif, report_cif, tmp_path / "cif")
    sel_pdb = _written_selector(cfg_pdb, report_pdb, tmp_path / "pdb")
    assert sel_cif == sel_pdb == "1,20,46"


def test_specgen_nmr_structure(tmp_path):
    cfg = _cfg(FIXTURES / "trpcage_nmr.pdb", "A", [1, 10, 20])
    report = vt.validate(cfg)
    assert report.ok, report.errors
    selector = _written_selector(cfg, report, tmp_path)
    assert selector == "1,10,20"


def test_specgen_refuses_before_writing_anything_for_a_modified_residue_target(tmp_path):
    """The validation gate must stop specgen before it ever writes a spec
    pointing at indices this pipeline cannot verify -- a refusal has to
    propagate all the way through the free local path, not just live in
    the validator's return value.
    """
    cfg = _cfg(FIXTURES / "semet_mod.cif", "A", [42])
    report = vt.validate(cfg)
    assert not report.ok

    with pytest.raises(SpecError, match="target validation failed"):
        write_specs(cfg, report, tmp_path)
    assert list(tmp_path.iterdir()) == []
