"""Solvent accessibility: what occludes the target surface, and what must not.

`validate_target.py` computes relative SASA on every atom in the file and
turns a low value into a HARD ERROR ("a binder cannot contact it"). That is
the right gate, but it is only as good as the surface it measures.

Crystallographic water is in a deposited file because of how the crystal was
grown, not because it is part of the biology. Left in the SASA computation it
shadows the protein and drags relative-SASA down, so genuinely exposed
residues read as buried. The effect scales with the number of resolved
waters, which scales with structure size and resolution -- which is exactly
why PD-L1, the only target this repo had ever been configured against, never
showed it: `targets/structures/pdl1.pdb` contains zero waters.

Measured on real structures before the fix (see the PR):

    1AKI chain A (129 aa,  78 waters):  15 of 129 residues read as buried
    1PPI chain A (496 aa, 393 waters):  81 of 496 residues read as buried

and in both cases stripping water alone accounted for every false burial --
the bound Ca(2+) and Cl(-) in 1PPI contributed none.

So: crystallographic solvent is held out of the SASA computation, and
everything else -- metals, glycans, cofactors, bound ligands -- is left in,
because those can genuinely occlude a surface in vivo and a binder really
would have to deal with them. These tests pin both halves of that, plus the
case where SASA cannot be computed at all, which silently disables the gate.

Fixtures are the ones already committed under tests/fixtures/ (provenance in
tests/test_validate_target_generality.py). No network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from Bio.PDB import MMCIFParser, ShrakeRupley

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import BinderSpec, TargetConfig  # noqa: E402
import validate_target as vt  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"

# semet_mod.cif carries 3 HOH and 2 EDO (ethylene glycol, a cryoprotectant)
# alongside its 124 polymer residues -- both are crystallographic solvent.
SEMET = FIXTURES / "semet_mod.cif"
# spike_window.cif carries 6 NAG units covalently bonded to the chain. A
# glycan is real biology, not an artefact of crystallization.
SPIKE = FIXTURES / "spike_window.cif"
CRAMBIN = FIXTURES / "crambin.cif"


def _cfg(structure: Path, chain: str, hotspots: list[int]) -> TargetConfig:
    return TargetConfig(
        name="sasa_test",
        structure=structure,
        chain=chain,
        numbering="author",
        hotspots=hotspots,
        binders=[
            BinderSpec(format="miniprotein", length_min=50, length_max=90, n_designs=10)
        ],
    )


def _rsa_with_everything(path: Path, chain: str) -> dict[int, float]:
    """Relative SASA with crystallographic solvent LEFT IN -- i.e. what the
    code did before the fix. Computed here directly from Biopython rather
    than kept as a golden file, so the comparison is against the old
    behaviour itself and not against a number someone once wrote down.
    """
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", str(path))))
    ShrakeRupley().compute(model, level="R")
    out = {}
    for res in model[chain]:
        if res.id[0] != " ":
            continue
        name = res.get_resname()
        if name not in vt.AA3_TO_1 or "CA" not in res:
            continue
        aa = vt.AA3_TO_1[name]
        # Rounded exactly as load_target_chain_detailed rounds, so a
        # comparison between the two measures the solvent exclusion and not
        # the loader's 3-decimal rounding.
        out[res.id[1]] = round(res.sasa / vt.MAX_ASA[aa], 3)
    return out


# ---------------------------------------------------------------------------
# what is held out of the SASA computation
# ---------------------------------------------------------------------------


def test_water_and_cryoprotectant_are_held_out_of_sasa():
    load = vt.load_target_chain_detailed(SEMET, "A")
    assert load.solvent_excluded == {"HOH": 3, "EDO": 2}
    assert load.n_solvent_excluded == 5


def test_solvent_held_out_of_sasa_is_still_reported_as_discarded():
    """Held out of the SASA calculation is not the same as hidden. A water
    the user might care about must still appear in the discarded record --
    otherwise this fix would trade one silent omission for another.
    """
    load = vt.load_target_chain_detailed(SEMET, "A")
    names = [h.resname for h in load.discarded]
    assert names.count("HOH") == 3
    assert names.count("EDO") == 2

    report = vt.validate(_cfg(SEMET, "A", [10]))
    assert any("water" in w and "ethylene glycol" in w for w in report.warnings), (
        report.warnings
    )


def test_holding_solvent_out_raises_exposure_rather_than_lowering_it():
    """The direction of the fix, on a real structure: removing shadowing
    solvent can only make residues look MORE exposed, never less, and must
    actually move at least one of them.
    """
    before = _rsa_with_everything(SEMET, "A")
    after = {r.author: r.rsa for r in vt.load_target_chain_detailed(SEMET, "A").residues}

    shared = sorted(set(before) & set(after))
    assert shared
    # Never less exposed than before (small float tolerance).
    assert all(after[a] >= before[a] - 1e-6 for a in shared)
    # And the change is real, not a no-op dressed up as a fix.
    assert any(after[a] > before[a] + 0.01 for a in shared)


def test_glycan_is_not_treated_as_solvent_and_still_occludes():
    """A covalently bonded NAG is real surface the binder has to contend
    with. It must not be swept into the solvent exclusion, and it must still
    reduce the exposure of the Asn it sits on.
    """
    load = vt.load_target_chain_detailed(SPIKE, "A")
    assert load.solvent_excluded == {}
    assert "NAG" not in vt.CRYSTALLOGRAPHIC_SOLVENT
    assert any(h.resname == "NAG" for h in load.discarded)

    # N61 is a documented spike glycosylation site carrying a NAG in this
    # fixture. With the glycan left in (it is), its exposure stays at or
    # below what it would be with every heteroatom stripped out.
    by_author = {r.author: r for r in load.residues}
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", str(SPIKE))))
    for chain in model:
        for res in list(chain):
            if res.id[0] != " ":
                chain.detach_child(res.id)
    ShrakeRupley().compute(model, level="R")
    bare = model["A"][61].sasa / vt.MAX_ASA["N"]
    assert by_author[61].rsa <= bare + 1e-6
    assert by_author[61].rsa < bare  # the glycan genuinely shadows it


def test_structure_with_no_heteroatoms_is_unaffected():
    """Crambin has no heteroatoms at all, so the exclusion must be a strict
    no-op -- the guard against a fix that quietly changes every target.
    """
    load = vt.load_target_chain_detailed(CRAMBIN, "A")
    assert load.solvent_excluded == {}
    assert load.discarded == []
    before = _rsa_with_everything(CRAMBIN, "A")
    after = {r.author: r.rsa for r in load.residues}
    assert after == before


def test_pdl1_placeholder_is_water_free_so_its_numbers_do_not_move():
    """Why this bug survived: the one target the repo was ever configured
    against has no water in it, so the fix cannot change the demo campaign's
    reported exposure. Pinned so a future structure swap cannot quietly
    invalidate that claim.
    """
    pdl1 = REPO_ROOT / "targets" / "structures" / "pdl1.pdb"
    load = vt.load_target_chain_detailed(pdl1, "A")
    assert load.solvent_excluded == {}


# ---------------------------------------------------------------------------
# when SASA cannot be computed at all
# ---------------------------------------------------------------------------


def test_sasa_failure_is_reported_not_silently_swallowed(monkeypatch):
    """SASA must never block validation -- but if it could not be computed,
    every rsa is None and the buried-hotspot check does nothing. Before, the
    report printed "n/a" next to a PASS and said nothing. A reader cannot
    tell a passed gate from a gate that never ran, so it says so now.
    """

    def boom(self, entity, level="R"):
        raise RuntimeError("synthetic SASA failure")

    monkeypatch.setattr(vt.ShrakeRupley, "compute", boom)

    load = vt.load_target_chain_detailed(CRAMBIN, "A")
    assert load.sasa_ok is False
    assert "synthetic SASA failure" in load.sasa_error
    assert all(r.rsa is None for r in load.residues)

    report = vt.validate(_cfg(CRAMBIN, "A", [1, 20, 46]))
    assert report.sasa_available is False
    assert any("DID NOT RUN" in w for w in report.warnings), report.warnings
    # Still advisory: a SASA failure does not fail an otherwise-valid config.
    assert report.ok, report.errors


def test_sasa_available_is_true_on_a_normal_run():
    report = vt.validate(_cfg(CRAMBIN, "A", [1, 20, 46]))
    assert report.sasa_available is True
    assert report.to_dict()["sasa_available"] is True
    assert not any("DID NOT RUN" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# the wrapper existing callers use
# ---------------------------------------------------------------------------


def test_load_target_chain_tuple_wrapper_matches_detailed():
    residues, discarded = vt.load_target_chain(SEMET, "A")
    load = vt.load_target_chain_detailed(SEMET, "A")
    assert [r.author for r in residues] == [r.author for r in load.residues]
    assert [h.resname for h in discarded] == [h.resname for h in load.discarded]


@pytest.mark.parametrize("name", sorted(vt.CRYSTALLOGRAPHIC_SOLVENT))
def test_every_excluded_name_is_documented_as_an_artefact(name):
    """The exclusion list must stay traceable: water, or something already
    named a cryoprotectant in HETERO_NAMES. It is not a place to put
    anything inconvenient.
    """
    if name in ("HOH", "DOD"):
        return
    assert "cryoprotectant" in vt.HETERO_NAMES[name]
