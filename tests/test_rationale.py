"""Tests for pipeline/rationale.py.

Three layers, matching the module's own structure:

1. Pure geometry helpers (`_crowding_counts`, `_pca_eigs`, `_percentile_rank`,
   `_abs_sasa`, `_exposure_class`) against hand-built `validate_target.Residue`
   objects with controlled coordinates -- no structure file needed.
2. `classify_site_geometry`'s flat/concave/grooved/indeterminate decision,
   against synthetic geometries engineered (and checked numerically while
   writing these tests) to land clearly on each side of every threshold.
3. `build_site_rationale`/`build_format_rationale`/`build_rationale` end to
   end against the real, committed demo target (`targets/pdl1.yaml`) and the
   real reference complex (`targets/structures/4zqk_reference_complex.cif`,
   also used by tests/test_find_epitope.py) -- no network access.
4. One integration check against the real
   `submission/build_bundle.py::render_rationale_section` (read-only: this
   module does not write or modify that file) proving `to_dict()`'s shape
   is the one that module's own "Rationale module contract" actually reads,
   not just something that looks plausible from this side.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "submission"))

import find_epitope as fe  # noqa: E402
import rationale as rat  # noqa: E402
import specgen  # noqa: E402
from config import BinderSpec, load_config  # noqa: E402
from validate_target import Residue, validate  # noqa: E402

import build_bundle as bb  # noqa: E402

PDL1 = REPO_ROOT / "targets" / "pdl1.yaml"
REFERENCE_COMPLEX = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"

# From tests/test_find_epitope.py / targets/pdl1.yaml's own header.
EXPECTED_KEPT = {56, 113, 122, 123, 124}
EXPECTED_DROPPED = {66}


def _residue(author: int, ca, rsa: float | None = 0.5, aa: str = "A") -> Residue:
    ca = np.asarray(ca, dtype=float)
    return Residue(
        rank1=author, rank0=author - 1, author=author, icode="", aa=aa,
        ca=ca, heavy_atoms=ca.reshape(1, 3), rsa=rsa,
    )


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------


def test_exposure_class_thresholds():
    assert rat._exposure_class(None) == "unknown"
    assert rat._exposure_class(0.05) == "buried"
    assert rat._exposure_class(0.20) == "marginal"
    assert rat._exposure_class(0.50) == "exposed"


def test_abs_sasa_inverts_relative_sasa():
    from validate_target import MAX_ASA
    assert rat._abs_sasa("Y", None) is None
    assert rat._abs_sasa("Y", 0.5) == pytest.approx(0.5 * MAX_ASA["Y"], rel=1e-6)


def test_percentile_rank_basic():
    pop = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert rat._percentile_rank(2.0, pop) == pytest.approx(60.0)
    assert rat._percentile_rank(-1.0, []) == 50.0  # no population: can't say


def test_crowding_counts_excludes_sequence_neighbors():
    # A straight chain, evenly spaced: nothing is within range once the
    # +/-3 sequence window is excluded, because neighbor 4 is already past
    # the crowd radius.
    residues = [_residue(i, (3.8 * i, 0, 0)) for i in range(1, 11)]
    counts = rat._crowding_counts(residues, radius=12.0, exclude=3)
    assert counts == [0] * 10


def test_crowding_counts_detects_a_fold_back():
    # Residues 1-4 sit near the origin; residues 50-51 (far away in
    # sequence) are placed right next to them in space -- a chain folding
    # back on itself. Residues 1-4 should see both 50 and 51; 50/51 should
    # see all of 1-4 but not each other (adjacent in sequence).
    near = [_residue(i, (i * 0.5, 0, 0)) for i in range(1, 5)]
    fold = [_residue(50, (2, 2, 1)), _residue(51, (2, 2, -1))]
    far = [_residue(i, (3.8 * i + 1000, 0, 0)) for i in range(5, 50)]
    residues = sorted(near + fold + far, key=lambda r: r.author)
    counts = {r.author: c for r, c in zip(residues, rat._crowding_counts(residues))}
    for a in (1, 2, 3, 4):
        assert counts[a] == 2
    assert counts[50] == 4
    assert counts[51] == 4
    assert counts[20] == 0  # deep in the untouched "far" stretch


def test_pca_eigs_line_is_maximally_elongated():
    pts = np.array([(0, 0, 0), (5, 0, 0), (10, 0, 0), (15, 0, 0), (20, 0, 0)], dtype=float)
    l1, l2, l3 = rat._pca_eigs(pts)
    assert l2 == pytest.approx(0.0, abs=1e-9)
    assert l3 == pytest.approx(0.0, abs=1e-9)
    assert l1 > 0


def test_pca_eigs_square_is_planar_and_round():
    pts = np.array([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], dtype=float)
    l1, l2, l3 = rat._pca_eigs(pts)
    assert l1 == pytest.approx(l2, rel=1e-9)  # symmetric footprint: not elongated
    assert l3 == pytest.approx(0.0, abs=1e-9)  # exactly coplanar


def test_pca_eigs_tetrahedron_is_genuinely_three_dimensional():
    pts = np.array([(0, 0, 0), (4, 0, 0), (2, 4, 0), (2, 1.5, 4)], dtype=float)
    l1, l2, l3 = rat._pca_eigs(pts)
    assert l3 > 0.1  # not coplanar
    assert l1 / l2 < rat.ELONGATION_GROOVE_RATIO  # not elongated either


# --------------------------------------------------------------------------
# classify_site_geometry: one synthetic construction per shape label
# --------------------------------------------------------------------------


def _square_hotspots() -> list[Residue]:
    return [
        _residue(1, (0, 0, 0)),
        _residue(2, (4, 0, 0)),
        _residue(3, (4, 4, 0)),
        _residue(4, (0, 4, 0)),
    ]


def test_classify_grooved_from_elongation_alone():
    # Collinear hotspots: elongation dominates regardless of crowding, so an
    # empty/irrelevant background is enough.
    hotspots = [_residue(i, (5.0 * i, 0, 0)) for i in range(1, 6)]
    all_residues = hotspots
    geom = rat.classify_site_geometry(hotspots, all_residues, max_pairwise_ca=20.0)
    assert geom.shape == "grooved"
    assert geom.elongation_ratio >= rat.ELONGATION_GROOVE_RATIO
    assert any("grooved" in b for b in geom.shape_basis)


def test_classify_concave_from_crowding():
    hotspots = _square_hotspots()
    # Two residues, far away in sequence, folded back right next to the
    # hotspot square -- real crowding, not sequence-adjacency.
    fold = [_residue(51, (2, 2, 1)), _residue(52, (2, 2, -1))]
    far = [_residue(i, (3.8 * i + 500, 0, 0)) for i in list(range(5, 51)) + list(range(53, 99))]
    all_residues = sorted(hotspots + fold + far, key=lambda r: r.author)
    geom = rat.classify_site_geometry(hotspots, all_residues, max_pairwise_ca=4.0)
    assert geom.shape == "concave"
    assert geom.crowding_percentile >= rat.CONCAVE_PERCENTILE
    assert geom.elongation_ratio < rat.ELONGATION_GROOVE_RATIO


def test_classify_flat_from_crowding():
    hotspots = _square_hotspots()
    # A dense, unrelated cluster elsewhere in the chain makes the hotspot
    # square look comparatively open by contrast.
    rng = np.random.default_rng(0)
    dense_pts = rng.uniform(-10, 10, size=(40, 3)) + np.array([500.0, 0.0, 0.0])
    dense = [_residue(5 + i, tuple(pt)) for i, pt in enumerate(dense_pts)]
    all_residues = sorted(hotspots + dense, key=lambda r: r.author)
    geom = rat.classify_site_geometry(hotspots, all_residues, max_pairwise_ca=4.0)
    assert geom.shape == "flat"
    assert geom.crowding_percentile <= rat.FLAT_PERCENTILE


def test_classify_indeterminate_too_few_hotspots(monkeypatch):
    # With only 2 hotspots, elongation/planarity can't be estimated at all;
    # force the crowding signal inconclusive too, so nothing is left to
    # decide a shape from.
    monkeypatch.setattr(rat, "_percentile_rank", lambda value, population: 50.0)
    hotspots = [_residue(1, (0, 0, 0)), _residue(2, (5, 0, 0))]
    geom = rat.classify_site_geometry(hotspots, hotspots, max_pairwise_ca=5.0)
    assert geom.elongation_ratio is None
    assert geom.shape == "indeterminate"
    assert any("need >=" in c for c in geom.caveats)


def test_classify_planarity_tiebreak_flat(monkeypatch):
    monkeypatch.setattr(rat, "_percentile_rank", lambda value, population: 50.0)
    hotspots = _square_hotspots()  # coplanar, high lambda2/lambda3
    geom = rat.classify_site_geometry(hotspots, hotspots, max_pairwise_ca=4.0)
    assert geom.elongation_ratio < rat.ELONGATION_GROOVE_RATIO
    assert geom.planarity_ratio >= rat.PLANARITY_FLAT_RATIO
    assert geom.shape == "flat"
    assert any("tie-break" in b for b in geom.shape_basis)


def test_classify_planarity_tiebreak_concave(monkeypatch):
    monkeypatch.setattr(rat, "_percentile_rank", lambda value, population: 50.0)
    hotspots = [
        _residue(1, (0, 0, 0)),
        _residue(2, (4, 0, 0)),
        _residue(3, (2, 4, 0)),
        _residue(4, (2, 1.5, 4)),
    ]
    geom = rat.classify_site_geometry(hotspots, hotspots, max_pairwise_ca=4.0)
    assert geom.elongation_ratio < rat.ELONGATION_GROOVE_RATIO
    assert geom.planarity_ratio < rat.PLANARITY_FLAT_RATIO
    assert geom.shape == "concave"
    assert any("tie-break" in b for b in geom.shape_basis)


def test_classify_reports_total_exposed_area():
    hotspots = [_residue(1, (0, 0, 0), rsa=0.5, aa="Y"), _residue(2, (4, 0, 0), rsa=0.25, aa="A")]
    from validate_target import MAX_ASA
    geom = rat.classify_site_geometry(hotspots, hotspots, max_pairwise_ca=4.0)
    expected = 0.5 * MAX_ASA["Y"] + 0.25 * MAX_ASA["A"]
    assert geom.total_exposed_area_A2 == pytest.approx(expected, rel=1e-3)


def test_classify_handles_missing_rsa():
    hotspots = [_residue(1, (0, 0, 0), rsa=None), _residue(2, (4, 0, 0), rsa=0.5)]
    geom = rat.classify_site_geometry(hotspots, hotspots, max_pairwise_ca=4.0)
    assert geom.mean_rsa == pytest.approx(0.5)
    assert any("no computed relative" in c for c in geom.caveats)


# --------------------------------------------------------------------------
# End to end against the real demo target
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg():
    return load_config(PDL1)


@pytest.fixture(scope="module")
def report(cfg):
    rep = validate(cfg)
    assert rep.ok, rep.errors
    return rep


@pytest.fixture(scope="module")
def epitope(cfg):
    return fe.suggest_hotspots(REFERENCE_COMPLEX, cfg.chain, "B", cutoff=5.0)


def test_build_site_rationale_with_epitope_reports_contacts_and_rejections(cfg, report, epitope):
    site = rat.build_site_rationale(cfg, report, epitope=epitope)
    assert site.basis == "reference_complex_contacts"
    assert site.candidates_evaluated
    by_label = {h.label: h for h in site.hotspots}
    assert set(by_label) == {f"{h['aa']}{h['author']}" for h in report.hotspots}
    assert all(h.n_contacts is not None and h.n_contacts > 0 for h in site.hotspots)
    assert {r.label for r in site.rejected_candidates} == {"Q66"}
    (q66,) = site.rejected_candidates
    assert "15" in q66.reason  # the single-interface spread limit, in angstroms
    assert site.bindable


def test_build_site_rationale_without_epitope_is_honest_about_missing_evidence(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    assert site.basis == "not_measured"
    assert not site.candidates_evaluated
    assert site.rejected_candidates == []
    assert all(h.n_contacts is None for h in site.hotspots)
    # Geometry does not depend on contact evidence, so it should be identical.


def test_build_site_rationale_geometry_matches_with_and_without_epitope(cfg, report, epitope):
    with_ep = rat.build_site_rationale(cfg, report, epitope=epitope)
    without_ep = rat.build_site_rationale(cfg, report, epitope=None)
    assert with_ep.geometry == without_ep.geometry


def test_build_site_rationale_rejects_mismatched_chain(cfg, report, epitope):
    bad_epitope = replace(epitope, target_chain="Z")
    with pytest.raises(rat.RationaleError, match="chain"):
        rat.build_site_rationale(cfg, report, epitope=bad_epitope)


def test_build_site_rationale_rejects_empty_validation(cfg, report):
    empty = replace(report, hotspots=[])
    with pytest.raises(rat.RationaleError, match="no resolved hotspots"):
        rat.build_site_rationale(cfg, empty, epitope=None)


def test_bindability_notes_on_a_wide_config(cfg):
    # Two hotspots far enough apart to blow the spread limit, confirmed
    # against the real structure's own residue identities.
    wide_cfg = replace(cfg, hotspots=[19, 113])  # F19 and R113: 16.5 A apart
    wide_report = validate(wide_cfg)
    assert wide_report.max_pairwise_ca > 15.0
    site = rat.build_site_rationale(wide_cfg, wide_report, epitope=None)
    assert not site.bindable
    assert any("over the" in n and "A CA-CA" in n for n in site.bindability_notes)


def test_rationale_report_round_trips_through_json(cfg, report, epitope):
    full = rat.build_rationale(cfg, report, epitope=epitope)
    text = json.dumps(full.to_dict())
    back = json.loads(text)
    assert back["campaign"] == "pdl1_demo"
    # submission/build_bundle.py's rationale contract: `site`/`format` are
    # plain strings, dropped straight into the submission's prose.
    assert isinstance(back["site"], str) and "Q66" in back["site"]
    assert isinstance(back["format"], str) and back["format"]
    # The full structured record survives alongside the prose.
    assert back["site_evidence"]["basis"] == "reference_complex_contacts"
    assert back["format_evidence"]["configured"] == sorted({"miniprotein", "peptide", "nanobody"})


def test_render_site_prose_states_missing_evidence_honestly(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    prose = rat.render_site_prose(site)
    assert "not evaluated" in prose
    assert "no reference complex was supplied" in prose


def test_render_format_prose_names_the_recommended_format(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    fmt = rat.build_format_rationale(cfg, site)
    prose = rat.render_format_prose(fmt)
    assert fmt.recommended
    assert fmt.recommended[0] in prose


def test_to_dict_satisfies_build_bundles_own_rationale_contract(cfg, report, epitope):
    """submission/build_bundle.py (merged separately) reads rationale.json
    through `render_rationale_section`, pulling `site`/`format` out as
    plain strings. Feed `to_dict()`'s output straight into that real
    function (not a re-implementation of its logic) and check the result
    actually reads as a filled-in argument, not the "not generated"/"not
    provided" fallback text that function prints when the shape doesn't
    match.
    """
    full = rat.build_rationale(cfg, report, epitope=epitope)
    section = bb.render_rationale_section(full.to_dict())
    assert "Not generated" not in section
    assert "Not provided by the rationale module" not in section
    assert "Q66" in section
    recommended = full.format.recommended[0]
    assert recommended in section


# --------------------------------------------------------------------------
# Format rationale
# --------------------------------------------------------------------------


def test_format_rationale_covers_every_format_once(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    fmt = rat.build_format_rationale(cfg, site)
    assert {a.format for a in fmt.assessments} == {"miniprotein", "peptide", "nanobody", "scfv"}
    assert sum(a.recommended for a in fmt.assessments) <= 1


def test_format_rationale_scfv_always_unsupported_by_tooling(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    fmt = rat.build_format_rationale(cfg, site)
    (scfv,) = [a for a in fmt.assessments if a.format == "scfv"]
    assert not scfv.tooling_supported
    assert not scfv.recommended
    assert scfv.tooling_note  # specgen's own message, not invented here
    with pytest.raises(specgen.SpecError):
        specgen.boltzgen_protocol("scfv")


def test_format_rationale_configured_reflects_cfg_binders(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    only_peptide = replace(
        cfg,
        binders=[BinderSpec(format="peptide", length_min=14, length_max=28, n_designs=10)],
    )
    fmt = rat.build_format_rationale(only_peptide, site)
    assert fmt.configured == ["peptide"]
    by_format = {a.format: a for a in fmt.assessments}
    assert by_format["peptide"].configured
    assert by_format["peptide"].n_designs_configured == 10
    assert not by_format["miniprotein"].configured
    assert by_format["miniprotein"].n_designs_configured == 0


def test_format_rationale_zero_designs_is_not_configured(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    zeroed = replace(
        cfg,
        binders=[BinderSpec(format="miniprotein", length_min=55, length_max=85, n_designs=0)],
    )
    fmt = rat.build_format_rationale(zeroed, site)
    assert fmt.configured == []


def test_format_rationale_flags_mismatch_with_config(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    recommended = next(a.format for a in rat.build_format_rationale(cfg, site).assessments if a.recommended)
    other_formats = [f for f in ("miniprotein", "peptide", "nanobody") if f != recommended]
    mismatched_cfg = replace(
        cfg,
        binders=[BinderSpec(format=other_formats[0], length_min=12, length_max=90, n_designs=10)],
    )
    fmt = rat.build_format_rationale(mismatched_cfg, site)
    assert not fmt.agrees_with_config
    assert any("recommendation, not a decision" in n for n in fmt.notes)


def test_format_rationale_never_mutates_cfg_binders(cfg, report):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    before = list(cfg.binders)
    rat.build_format_rationale(cfg, site)
    assert cfg.binders == before


@pytest.mark.parametrize("shape", ["grooved", "concave", "flat", "indeterminate"])
def test_format_reasoning_matches_each_shape(cfg, report, shape):
    site = rat.build_site_rationale(cfg, report, epitope=None)
    forced = replace(site, geometry=replace(site.geometry, shape=shape))
    fmt = rat.build_format_rationale(cfg, forced)
    by_format = {a.format: a for a in fmt.assessments}
    expected_pick = {"grooved": "peptide", "concave": "nanobody", "flat": "miniprotein"}
    if shape in expected_pick:
        assert fmt.recommended == [expected_pick[shape]]
        assert by_format[expected_pick[shape]].recommended
        for other in ("miniprotein", "peptide", "nanobody"):
            if other != expected_pick[shape]:
                assert not by_format[other].recommended
    else:
        assert fmt.recommended == []
    assert not by_format["scfv"].recommended


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_cli_writes_rationale_json(tmp_path):
    out = tmp_path / "rationale.json"
    rc = rat.main([str(PDL1), "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["campaign"] == "pdl1_demo"
    assert data["site_evidence"]["basis"] == "not_measured"
    assert isinstance(data["site"], str)
    assert isinstance(data["format"], str)


def test_cli_with_reference_complex_computes_contacts(tmp_path):
    out = tmp_path / "rationale.json"
    rc = rat.main([
        str(PDL1),
        "--reference-complex", str(REFERENCE_COMPLEX),
        "--partner-chain", "B",
        "--out", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["site_evidence"]["basis"] == "reference_complex_contacts"
    assert {r["label"] for r in data["site_evidence"]["rejected_candidates"]} == {"Q66"}
    assert "Q66" in data["site"]


def test_cli_requires_both_reference_flags_together(tmp_path):
    out = tmp_path / "rationale.json"
    rc = rat.main([str(PDL1), "--reference-complex", str(REFERENCE_COMPLEX), "--out", str(out)])
    assert rc == 2
    assert not out.exists()


def test_cli_aborts_on_failing_validation(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(load_config(PDL1).to_yaml().replace("- 124", "- 9999"))
    out = tmp_path / "rationale.json"
    rc = rat.main([str(bad_yaml), "--out", str(out)])
    assert rc == 1
    assert not out.exists()


def test_cli_json_flag_prints_valid_json(tmp_path, capsys):
    out = tmp_path / "rationale.json"
    rc = rat.main([str(PDL1), "--out", str(out), "--json"])
    assert rc == 0
    printed = capsys.readouterr().out
    # The JSON blob is printed before the trailing "written:" line.
    blob = printed.rsplit("\n\n", 1)[0]
    parsed = json.loads(blob)
    assert parsed["campaign"] == "pdl1_demo"
