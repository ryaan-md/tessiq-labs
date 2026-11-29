"""Cropping a target to one domain, without losing the full-length numbering.

The organisers' suggested workflow says that if GPU memory runs out on a
large target, crop it to the domain being targeted and say so in the pitch.
`pipeline/crop.py` is that capability. It is off unless a campaign declares
`target.crop`.

The whole thing rests on one invariant: **author numbering is preserved.** A
cropped residue keeps the number it had in the deposited file, so a hotspot,
an `avoid` residue, and anything shown to a judge all stay expressible in the
original protein's numbering, while the BoltzGen/Mosaic indices become
positions within the crop. Every test here is ultimately about that
invariant, or about the crop being recorded rather than assumed.

Fixtures are the ones already committed under tests/fixtures/ (provenance in
tests/test_validate_target_generality.py). No network.

  spike_window.cif  PDB 6VXX chain A, author window 27-350, 263 observed
                    residues with four real missing-density gaps and six
                    covalently bonded NAG glycans. The gaps matter here: they
                    are what makes "author number" and "position in the
                    chain" different things, so a crop that got the mapping
                    wrong could not accidentally look right.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import crop as cropmod  # noqa: E402
import specgen  # noqa: E402
import validate_target as vt  # noqa: E402
from config import BinderSpec, ConfigError, CropSpec, TargetConfig, load_config  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
SPIKE = FIXTURES / "spike_window.cif"
CRAMBIN = FIXTURES / "crambin.cif"

# A window inside spike_window.cif that spans two of its real gaps, so the
# author->index mapping inside the crop is genuinely non-trivial.
WINDOW = (200, 320)


def _cfg(
    structure: Path,
    hotspots: list[int],
    crop: CropSpec | None = None,
    chain: str = "A",
    numbering: str = "author",
) -> TargetConfig:
    return TargetConfig(
        name="crop_test",
        structure=structure,
        chain=chain,
        numbering=numbering,
        hotspots=hotspots,
        binders=[
            BinderSpec(format="miniprotein", length_min=50, length_max=90, n_designs=10)
        ],
        crop=crop,
    )


# ---------------------------------------------------------------------------
# the invariant: author numbering survives
# ---------------------------------------------------------------------------


def test_crop_preserves_author_numbering(tmp_path):
    out = tmp_path / "cropped.cif"
    result = cropmod.apply_crop(SPIKE, "A", CropSpec(*WINDOW), out)

    assert result.applied
    assert out.exists()
    lo, hi = result.author_range_cropped
    assert WINDOW[0] <= lo <= hi <= WINDOW[1]

    # Every author number in the crop was an author number in the source, and
    # the crop is exactly the source's residues inside the window.
    full = [r.author for r in vt.load_target_chain_detailed(SPIKE, "A").residues]
    cropped = [r.author for r in vt.load_target_chain_detailed(out, "A").residues]
    assert cropped == [a for a in full if WINDOW[0] <= a <= WINDOW[1]]
    assert result.n_residues_cropped == len(cropped)
    assert result.n_residues_full == len(full)
    assert result.n_residues_cropped < result.n_residues_full


def test_crop_index_mapping_round_trips_to_full_length(tmp_path):
    """The recorded mapping must agree, position by position, with what the
    written file actually contains -- that is the mapping a submitted hotspot
    is translated back through.
    """
    out = tmp_path / "cropped.cif"
    result = cropmod.apply_crop(SPIKE, "A", CropSpec(*WINDOW), out)

    cropped = vt.load_target_chain_detailed(out, "A").residues
    assert len(result.index_to_author) == len(cropped)
    for res in cropped:
        assert result.index_to_author[res.rank1] == res.author
        assert result.author_for_index(res.rank1) == res.author

    with pytest.raises(cropmod.CropError):
        result.author_for_index(len(cropped) + 1)


def test_crop_does_not_change_which_residue_a_hotspot_names(tmp_path):
    """Same hotspots, cropped and uncropped: the residue IDENTITIES must be
    identical (author numbering is absolute) while the generator indices
    shift (they are positions within whatever file was handed over). This is
    the property that lets a crop be invisible to anyone reading residue
    labels and still correct for the tools.
    """
    hotspots = [309, 310, 311, 312]
    full = vt.validate(_cfg(SPIKE, hotspots))
    cropped = vt.validate(
        _cfg(SPIKE, hotspots, crop=CropSpec(*WINDOW)),
        crop_out_path=tmp_path / "cropped.cif",
    )
    assert full.ok and cropped.ok, (full.errors, cropped.errors)

    labels_full = {h["given"]: h["label"] for h in full.hotspots}
    labels_crop = {h["given"]: h["label"] for h in cropped.hotspots}
    assert labels_full == labels_crop

    idx_full = {h["given"]: h["boltzgen_index"] for h in full.hotspots}
    idx_crop = {h["given"]: h["boltzgen_index"] for h in cropped.hotspots}
    assert idx_crop != idx_full
    # Every in-crop index is a valid position in the cropped chain.
    assert all(1 <= i <= cropped.n_residues for i in idx_crop.values())
    # And the shift is one constant offset, because the window is contiguous
    # in the observed chain.
    shifts = {idx_full[g] - idx_crop[g] for g in hotspots}
    assert len(shifts) == 1


# ---------------------------------------------------------------------------
# the crop is recorded, not assumed
# ---------------------------------------------------------------------------


def test_crop_appears_in_the_recorded_validation_output(tmp_path):
    """The pitch has to be able to state factually that a crop happened and
    which residues it covers, so it must be in the run's own output.
    """
    report = vt.validate(
        _cfg(SPIKE, [309, 310, 311, 312], crop=CropSpec(*WINDOW)),
        crop_out_path=tmp_path / "cropped.cif",
    )
    record = json.loads(json.dumps(report.to_dict()))  # must be JSON-clean

    assert record["crop"] is not None
    assert record["crop"]["applied"] is True
    assert record["crop"]["requested_author_range"] == list(WINDOW)
    assert record["crop"]["author_range_full"] == [27, 350]
    assert record["crop"]["n_residues_full"] == 263
    assert record["crop"]["n_residues_cropped"] == report.n_residues
    assert 0 < record["crop"]["fraction_kept"] < 1
    assert record["structure_used"] == str(tmp_path / "cropped.cif")

    # And loudly, in the human-readable report and the warnings.
    assert any("CROPPED" in w for w in report.warnings)
    rendered = vt.render(report, _cfg(SPIKE, [309], crop=CropSpec(*WINDOW)))
    assert "crop           ON" in rendered


def test_no_crop_is_recorded_as_no_crop():
    report = vt.validate(_cfg(SPIKE, [309, 310, 311, 312]))
    assert report.crop is None
    assert report.to_dict()["crop"] is None
    assert report.structure_used == str(SPIKE)
    assert not any("CROPPED" in w for w in report.warnings)
    assert "crop           off (full chain)" in vt.render(report, _cfg(SPIKE, [309]))


def test_crop_warns_that_removed_structure_is_no_longer_seen(tmp_path):
    report = vt.validate(
        _cfg(SPIKE, [309, 310, 311, 312], crop=CropSpec(*WINDOW)),
        crop_out_path=tmp_path / "cropped.cif",
    )
    assert any("residue(s) before and" in w for w in report.warnings), report.warnings


# ---------------------------------------------------------------------------
# the crop carries through to the generators
# ---------------------------------------------------------------------------


def test_specgen_ships_the_cropped_structure_not_the_full_one(tmp_path):
    """A crop that validation applies but specgen ignores would be the worst
    of both worlds: indices computed against 121 residues, a 263-residue
    structure handed to BoltzGen.
    """
    cfg = _cfg(SPIKE, [309, 310, 311, 312], crop=CropSpec(*WINDOW))
    report = vt.validate(cfg, crop_out_path=tmp_path / "cropped.cif")
    assert report.ok, report.errors

    specs = specgen.write_specs(cfg, report, tmp_path / "specs")
    assert specs
    for spec in specs:
        body = yaml.safe_load(spec.path.read_text())
        file_entity = next(e["file"] for e in body["entities"] if "file" in e)
        shipped = spec.path.parent / file_entity["path"]
        assert shipped.exists()
        n = len(vt.load_target_chain_detailed(shipped, "A").residues)
        assert n == report.n_residues
        assert n < 263  # not the full chain
        # The binding selector is in-crop indices, and all of them resolve.
        for term in file_entity["binding_types"][0]["chain"]["binding"].split(","):
            for value in term.replace("..", " ").split():
                assert 1 <= int(value) <= n


def test_specgen_without_a_crop_still_ships_the_configured_structure(tmp_path):
    cfg = _cfg(SPIKE, [309, 310, 311, 312])
    report = vt.validate(cfg)
    specs = specgen.write_specs(cfg, report, tmp_path / "specs")
    for spec in specs:
        body = yaml.safe_load(spec.path.read_text())
        file_entity = next(e["file"] for e in body["entities"] if "file" in e)
        assert file_entity["path"] == SPIKE.name


# ---------------------------------------------------------------------------
# refusals: a crop that would silently change meaning
# ---------------------------------------------------------------------------


def test_crop_with_sequential_numbering_is_refused(tmp_path):
    """Under 'sequential' numbering a hotspot counts observed residues from
    the start of the chain, so cropping off the front renumbers every
    hotspot. Refuse at load time rather than aim at the wrong surface.
    """
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "bad",
                "target": {
                    "structure": str(SPIKE),
                    "chain": "A",
                    "numbering": "sequential",
                    "crop": {"start": WINDOW[0], "end": WINDOW[1]},
                },
                "hotspots": [10, 20, 30],
                "binders": [{"format": "miniprotein", "n_designs": 10}],
            }
        )
    )
    with pytest.raises(ConfigError, match="requires target.numbering: author"):
        load_config(cfg_path)


def test_crop_selecting_no_residue_is_refused(tmp_path):
    with pytest.raises(cropmod.CropError, match="selects no observed residue"):
        cropmod.apply_crop(SPIKE, "A", CropSpec(9000, 9100), tmp_path / "x.cif")


def test_inverted_crop_range_is_refused():
    with pytest.raises(ConfigError, match="inverted range"):
        CropSpec(start=300, end=200)


def test_crop_on_a_missing_chain_is_refused(tmp_path):
    with pytest.raises(cropmod.CropError, match="not found"):
        cropmod.apply_crop(SPIKE, "Z", CropSpec(*WINDOW), tmp_path / "x.cif")


def test_hotspot_outside_the_crop_says_the_crop_excluded_it(tmp_path):
    """The likeliest reason a hotspot that plainly exists in the deposited
    structure does not resolve is that the crop cut it off. Say so, instead
    of leaving the user to compare ranges and suspect their numbering.
    """
    report = vt.validate(
        _cfg(SPIKE, [60, 309, 310, 311], crop=CropSpec(*WINDOW)),
        crop_out_path=tmp_path / "cropped.cif",
    )
    assert not report.ok
    assert any(
        "hotspot 60" in e and "crop excluded it" in e for e in report.errors
    ), report.errors


def test_crop_config_keys_are_validated(tmp_path):
    def write(crop_body):
        p = tmp_path / f"c{abs(hash(str(crop_body)))}.yaml"
        p.write_text(
            yaml.safe_dump(
                {
                    "name": "bad",
                    "target": {
                        "structure": str(SPIKE),
                        "chain": "A",
                        "numbering": "author",
                        "crop": crop_body,
                    },
                    "hotspots": [309],
                    "binders": [{"format": "miniprotein", "n_designs": 10}],
                }
            )
        )
        return p

    with pytest.raises(ConfigError, match="missing"):
        load_config(write({"start": 200}))
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(write({"start": 200, "end": 300, "domain": "C"}))
    with pytest.raises(ConfigError, match="plain integers"):
        load_config(write({"start": "200", "end": "300"}))
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(write("200-300"))


# ---------------------------------------------------------------------------
# heteroatoms follow the domain they belong to
# ---------------------------------------------------------------------------


def test_bonded_glycan_inside_the_window_follows_the_crop(tmp_path):
    """A NAG covalently bonded to an Asn inside the window is part of that
    domain's surface. Matching heteroatoms by distance rather than by number
    is what keeps it -- water numbering is independent of the polymer's, so
    an author-number window would keep an arbitrary handful of unrelated
    solvent instead.
    """
    # The full window 27-350 contains all six NAGs; crop to a sub-window and
    # only the NAGs attached inside it should survive.
    full = cropmod.apply_crop(SPIKE, "A", CropSpec(27, 350), tmp_path / "all.cif")
    assert full.n_hetero_kept == 6, full.n_hetero_kept
    assert full.n_hetero_dropped == 0

    narrow = cropmod.apply_crop(SPIKE, "A", CropSpec(27, 100), tmp_path / "narrow.cif")
    assert narrow.n_hetero_kept < full.n_hetero_kept
    assert narrow.n_hetero_kept + narrow.n_hetero_dropped == 6


def test_crop_result_summary_states_the_range_and_the_fraction(tmp_path):
    result = cropmod.apply_crop(SPIKE, "A", CropSpec(*WINDOW), tmp_path / "c.cif")
    summary = result.summary()
    assert str(result.author_range_cropped[0]) in summary
    assert str(result.author_range_cropped[1]) in summary
    assert str(result.n_residues_full) in summary
    assert 0 < result.fraction_kept < 1


def test_crop_covering_the_whole_chain_is_allowed_and_is_a_no_op(tmp_path):
    """A crop that happens to cover everything must still be honest about
    it: applied, but nothing removed.
    """
    result = cropmod.apply_crop(CRAMBIN, "A", CropSpec(1, 46), tmp_path / "c.cif")
    assert result.n_residues_cropped == result.n_residues_full == 46
    assert result.fraction_kept == 1.0
    assert not any("residue(s) before and" in n for n in result.notes)
