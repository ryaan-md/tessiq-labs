"""Tests for submission/build_bundle.py.

Every fixture here is built from scratch, inside a `tmp_path`, by feeding
hand-built `DesignRecord`s straight into the real pipeline cascade
(`pipeline.selection.run_cascade` + its own `write_csv`/`write_json`). None
of these tests reads `out/pdl1_demo`: that directory is gitignored (the
whole `out/` tree is) and only exists on a machine where someone has
already run `make demo`, so a test that depends on it as a fixture cannot
run on a clean checkout or in CI before the dry-run stage runs. Building the
fixture through the pipeline's own writers also means these tests fail
loudly if the builder and the pipeline's output schema ever drift apart,
rather than passing against a stale hand-written CSV.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "submission"))

from config import BinderSpec, DiversitySpec, FilterSpec, TargetConfig  # noqa: E402
from selection import DesignRecord, run_cascade, write_csv, write_json  # noqa: E402

import build_bundle as bb  # noqa: E402

_PEPTIDE_A = "ADEFGHIKLMNPQRST"
_PEPTIDE_B = "WYVTSRQPNMLKIHGFED"
_NANOBODY_A = "ADEFGHIKLMNPQRSTVWYADEFGHIKLM"


def _mutate(seq: str, positions: dict[int, str]) -> str:
    chars = list(seq)
    for i, aa in positions.items():
        chars[i] = aa
    return "".join(chars)


def _lenient_filters(**overrides) -> FilterSpec:
    """Thresholds loose enough that only spec_compliance/dedupe can reject.

    These tests care about the builder, not the filter cascade's own
    behaviour (that's tests/test_diversity.py and pipeline/selection.py's
    job) -- so every record below is constructed to clear every gate.
    """
    base = dict(
        ipsae_min=0.0,
        iptm=-1.0,
        pae_interaction=1e9,
        scrmsd=1e9,
        require_even_cysteines=False,
        forbid_cysteine=False,
        max_hydrophobic_run=999,
        instability_index=999.0,
        gravy=999.0,
    )
    base.update(overrides)
    return FilterSpec(**base)


def _default_records(synthetic: bool = False) -> list[DesignRecord]:
    source = "SYNTHETIC" if synthetic else "boltz2+ipsae.py"
    notes = "SYNTHETIC placeholder row - not a real design" if synthetic else ""
    # No `esmfold2_ipsae_min`: no released BoltzGen computes it
    # (docs/TOOL_FACTS.md section 2), so a record carrying one models a run
    # that cannot happen -- and would hide that `ipsae_consensus` equals
    # `ipsae_min` on every real row.
    specs = [
        ("cand_pep_a0", _PEPTIDE_A, "peptide", "boltzgen", 0.90),
        ("cand_pep_a1", _mutate(_PEPTIDE_A, {0: "G"}), "peptide", "mosaic", 0.85),
        ("cand_pep_b0", _PEPTIDE_B, "peptide", "boltzgen", 0.75),
        ("cand_pep_b1", _mutate(_PEPTIDE_B, {0: "A"}), "peptide", "mosaic_refined", 0.70),
        ("cand_nano_a0", _NANOBODY_A, "nanobody", "boltzgen", 0.95),
        ("cand_nano_a1", _mutate(_NANOBODY_A, {0: "G"}), "nanobody", "mosaic", 0.92),
    ]
    records = []
    for design_id, seq, fmt, gen, ipsae_min in specs:
        records.append(
            DesignRecord(
                design_id=design_id,
                sequence=seq,
                binder_format=fmt,
                generator=gen,
                ipsae_min=ipsae_min,
                ipsae_binder_to_target=round(ipsae_min + 0.02, 4),
                ipsae_target_to_binder=ipsae_min,
                ipsae_max=round(ipsae_min + 0.03, 4),
                ipsae_source=source,
                esmfold2_ipsae_min=None,
                iptm=0.7,
                pae_interaction=5.0,
                scrmsd=1.0,
                notes=notes,
            )
        )
    return records


def _build_campaign(
    tmp_path: Path,
    *,
    name: str = "fixture_campaign",
    records: list[DesignRecord] | None = None,
    n_final: int = 6,
    min_formats: int = 1,
    write_funnel: bool = True,
    write_validation: bool = True,
    validation_extra: dict | None = None,
    write_rationale: dict | None = None,
) -> Path:
    """Build a campaign directory the way a finished `./run.py select` would.

    Every file is written by the real pipeline writer functions, so the
    fixture's shape tracks the pipeline's actual output schema.
    """
    cfg = TargetConfig(
        name=name,
        structure=tmp_path / "unused.pdb",
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[BinderSpec(format="peptide", length_min=10, length_max=40, n_designs=10)],
        filters=_lenient_filters(),
        diversity=DiversitySpec(
            cluster_identity=0.6, max_per_cluster=2, min_formats=min_formats
        ),
        n_final=n_final,
        description="fixture campaign for submission-builder tests",
    )
    result = run_cascade(records if records is not None else _default_records(), cfg)

    campaign_dir = tmp_path / "campaigns" / name
    campaign_dir.mkdir(parents=True)
    write_csv(result, campaign_dir / f"{name}_top{n_final}.csv")
    if write_funnel:
        write_json(result, cfg, campaign_dir / "funnel.json")
    if write_validation:
        validation = {
            "chain": cfg.chain,
            "n_residues": 115,
            "hotspots": [{"label": "Y56"}, {"label": "R113"}],
            "warnings": [],
        }
        if validation_extra:
            validation.update(validation_extra)
        (campaign_dir / "validation.json").write_text(json.dumps(validation))
    if write_rationale is not None:
        (campaign_dir / bb.RATIONALE_FILENAME).write_text(json.dumps(write_rationale))
    return campaign_dir


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(r) for r in reader]
        return reader.fieldnames, rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _many_cluster_records(n: int) -> list[DesignRecord]:
    """`n` designs that all survive the cascade, in `n // 2` clusters.

    Generalizes `_three_cluster_records` for the tests that need a ranked set
    bigger than the previous round's cap of 20, which is the only way to show
    that nothing caps the submitted set at 20 any more.

    Two designs per family (`DiversitySpec.max_per_cluster` is 2 in these
    fixtures, so both are kept) built as a homopolymer with its first residue
    mutated: 95% identical within a family, ~5% across families, so the
    clustering is unambiguous. Family letters exclude `G` and `E`, which are
    the two mutated first residues -- a family of those would make a variant
    collide with its own base.
    """
    if n % 2:
        raise ValueError(f"n must be even, got {n}")
    letters = "ACDFHIKLMNPQRSTVWY"  # the 20 standard residues less G and E
    families = n // 2
    if families > len(letters):
        raise ValueError(f"at most {2 * len(letters)} records, asked for {n}")

    records = []
    # Descending scores, distinct, so the ranked order is fully determined.
    score = 0.95
    for letter in letters[:families]:
        base = letter * 20
        for mutated_residue in ("G", "E"):
            seq = mutated_residue + base[1:]
            records.append(
                DesignRecord(
                    design_id=f"cand_{letter}_{mutated_residue}",
                    sequence=seq,
                    binder_format="peptide",
                    generator="boltzgen",
                    ipsae_min=round(score, 4),
                    ipsae_binder_to_target=round(score + 0.02, 4),
                    ipsae_target_to_binder=round(score, 4),
                    ipsae_max=round(score + 0.03, 4),
                    ipsae_source="boltz2+ipsae.py",
                    esmfold2_ipsae_min=None,
                    iptm=0.7,
                    pae_interaction=5.0,
                    scrmsd=1.0,
                )
            )
            score -= 0.01
    return records


def _fake_repo(tmp_path: Path, repo_name: str = "fake_repo") -> Path:
    """A minimal repo root `find_repo_root` will recognize (pipeline/ + run.py)."""
    fake_repo = tmp_path / repo_name
    (fake_repo / "pipeline").mkdir(parents=True)
    (fake_repo / "run.py").write_text("# marker\n")
    return fake_repo


# --- basic build ------------------------------------------------------------


def test_build_against_fixture_campaign(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    result = bb.build_bundle(campaign, out_dir)

    assert result == out_dir
    assert (out_dir / "designs.csv").is_file()
    assert (out_dir / "competition_submission.csv").is_file()
    assert (out_dir / "SUBMISSION.md").is_file()
    assert (out_dir / "manifest.json").is_file()

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "⚠️" not in doc  # all-real data: no synthetic banner at all
    assert "## Files in this bundle" in doc
    assert "## 1. Rationale" in doc
    assert "## 2. Evidence in silico" in doc
    assert "### The predicted complexes" in doc
    assert "### The scores, and why those scores" in doc
    assert "### How the set was filtered" in doc
    assert "### How diverse the designs are" in doc
    assert "## 3. Novelty" in doc
    assert "## 4. Pitch" in doc
    assert "0.512" in doc
    assert "docs/GUIDE.md" in doc
    assert "competition_submission.csv" in doc
    assert "cysteine_count" not in doc  # column dictionary not restated

    _, rows = _read_csv(campaign / "fixture_campaign_top6.csv")
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["n_designs"] == len(rows) == 6
    assert manifest["n_synthetic_rows"] == 0


# --- synthetic banner --------------------------------------------------------


def test_synthetic_banner_when_every_row_is_synthetic(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path, records=_default_records(synthetic=True))
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()
    assert doc.startswith("# ⚠️ SYNTHETIC DEMO DATA")

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["n_synthetic_rows"] == manifest["n_designs"] == 6


def test_partial_synthetic_banner(tmp_path: Path) -> None:
    mixed = _default_records(synthetic=False)
    mixed[0].ipsae_source = "SYNTHETIC"
    mixed[0].notes = "SYNTHETIC placeholder row - not a real design"
    campaign = _build_campaign(tmp_path, records=mixed)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "PARTIALLY SYNTHETIC" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert 0 < manifest["n_synthetic_rows"] < manifest["n_designs"]


# --- missing inputs -----------------------------------------------------


def test_missing_csv_raises(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    next(campaign.glob("*_top*.csv")).unlink()

    with pytest.raises(bb.BundleError, match="no deliverable CSV"):
        bb.build_bundle(campaign, tmp_path / "bundle")


def test_missing_funnel_json_still_builds(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path, write_funnel=False)
    out_dir = tmp_path / "bundle"

    result = bb.build_bundle(campaign, out_dir)

    doc = (result / "SUBMISSION.md").read_text()
    assert "Not measured" in doc
    assert "### How the set was filtered" in doc
    assert "### How diverse the designs are" in doc

    manifest = json.loads((result / "manifest.json").read_text())
    assert manifest["funnel_json_present"] is False


def test_missing_validation_json_still_builds(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path, write_validation=False)
    out_dir = tmp_path / "bundle"

    result = bb.build_bundle(campaign, out_dir)
    assert (result / "SUBMISSION.md").is_file()
    manifest = json.loads((result / "manifest.json").read_text())
    assert manifest["validation_json_present"] is False

    doc = (result / "SUBMISSION.md").read_text()
    # Novelty's "declared contamination" item and the Pitch glycan item both
    # degrade honestly rather than guessing when validation.json is absent.
    assert "Not measured" in doc


# --- structural diversity, read dynamically from the run's own output -------


def test_structural_diversity_not_computed_is_reported_honestly(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    funnel = json.loads((campaign / "funnel.json").read_text())
    diversity = funnel["diversity_final"]
    doc = (out_dir / "SUBMISSION.md").read_text()

    if diversity["structural_computed"]:
        assert "fold cluster" in doc
    else:
        # Whatever reason the pipeline itself gives (e.g. tmtools missing)
        # must appear verbatim -- the bundle must not paraphrase a "not
        # computed" figure into a guess.
        assert diversity["structural_reason"] in doc
        assert "not computed" in doc.lower()


# --- predicted complexes -----------------------------------------------


def test_no_recorded_structures_is_reported(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    assert not (out_dir / "complexes").exists()
    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "No predicted structure files were recorded" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["complexes"]["included"] == []
    assert manifest["complexes"]["not_recorded_count"] == manifest["n_designs"]


def test_structure_file_referenced_but_missing_on_disk(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    csv_path = next(campaign.glob("*_top*.csv"))
    fields, rows = _read_csv(csv_path)
    rows[0]["structure_file"] = "out/fixture_campaign/structures/does_not_exist.cif"
    _write_csv(csv_path, fields, rows)

    result = bb.build_bundle(campaign, tmp_path / "bundle")

    doc = (result / "SUBMISSION.md").read_text()
    assert "does_not_exist.cif" in doc
    assert rows[0]["design_id"] in doc

    manifest = json.loads((result / "manifest.json").read_text())
    missing = manifest["complexes"]["missing_on_disk"]
    assert any(entry[0] == rows[0]["design_id"] for entry in missing)


def test_structure_file_present_is_copied_and_named_by_design_id(tmp_path: Path) -> None:
    # A fake repo root (pipeline/ + run.py markers) so a structure_file path
    # relative to the repo root -- as the real scoring stage writes it --
    # resolves inside it.
    fake_repo = _fake_repo(tmp_path)
    campaign = _build_campaign(fake_repo, name="pdl1_fixture")

    csv_path = next(campaign.glob("*_top*.csv"))
    fields, rows = _read_csv(csv_path)
    target_id = rows[0]["design_id"]
    structures_dir = campaign / "structures"
    structures_dir.mkdir()
    (structures_dir / f"{target_id}.cif").write_text("FAKE CIF CONTENT\n")
    rows[0]["structure_file"] = f"campaigns/pdl1_fixture/structures/{target_id}.cif"
    _write_csv(csv_path, fields, rows)

    out_dir = tmp_path / "bundle"
    result = bb.build_bundle(campaign, out_dir)

    copied = result / "complexes" / f"{target_id}.cif"
    assert copied.is_file()
    assert copied.read_text() == "FAKE CIF CONTENT\n"

    manifest = json.loads((result / "manifest.json").read_text())
    assert target_id in manifest["complexes"]["included"]


# --- do the shipped structures hold their own design? ----------------------

_THREE = {v: k for k, v in bb.THREE_TO_ONE.items()}


def _cif(chains: dict[str, str]) -> str:
    """A minimal mmCIF whose `_atom_site` loop spells out given sequences."""
    header = [
        "data_model",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_comp_id",
        "_atom_site.label_seq_id",
        "_atom_site.auth_seq_id",
        "_atom_site.label_asym_id",
        "_atom_site.auth_asym_id",
    ]
    lines = list(header)
    atom_id = 0
    for asym, seq in chains.items():
        for position, aa in enumerate(seq, start=1):
            atom_id += 1
            lines.append(
                f"ATOM {atom_id} {_THREE[aa]} {position} {position} {asym} {asym}"
            )
    return "\n".join(lines) + "\n"


def _campaign_with_one_structure(tmp_path: Path, content: str, suffix: str = ".cif"):
    fake_repo = _fake_repo(tmp_path)
    campaign = _build_campaign(fake_repo, name="seqcheck")
    csv_path = next(campaign.glob("*_top*.csv"))
    fields, rows = _read_csv(csv_path)
    design_id = rows[0]["design_id"]
    structures = campaign / "structures"
    structures.mkdir()
    (structures / f"{design_id}{suffix}").write_text(content)
    rows[0]["structure_file"] = (
        f"campaigns/seqcheck/structures/{design_id}{suffix}"
    )
    _write_csv(csv_path, fields, rows)
    return campaign, design_id, rows[0]["sequence"]


def test_a_structure_holding_its_own_design_is_confirmed(tmp_path: Path) -> None:
    campaign, design_id, sequence = _campaign_with_one_structure(tmp_path, "")
    structure = campaign / "structures" / f"{design_id}.cif"
    # Binder on chain A, an unrelated "target" chain on B, as a real refold has.
    structure.write_text(_cif({"A": sequence, "B": "GGGGGGGG"}))
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    check = json.loads((out_dir / "manifest.json").read_text())["complexes"][
        "sequence_check"
    ]
    assert check["matched"] == [design_id]
    assert check["mismatched"] == [] and check["unreadable"] == []
    assert "really is a complex of that design" in (
        out_dir / "SUBMISSION.md"
    ).read_text()


def test_a_structure_holding_a_different_design_is_reported(tmp_path: Path) -> None:
    """A mix-up here survives every other check in the package."""
    campaign, design_id, sequence = _campaign_with_one_structure(tmp_path, "")
    structure = campaign / "structures" / f"{design_id}.cif"
    structure.write_text(_cif({"A": "WYVTSRQPNMLKIHGFED", "B": "GGGGGGGG"}))
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)  # optional material: still builds

    check = json.loads((out_dir / "manifest.json").read_text())["complexes"][
        "sequence_check"
    ]
    assert check["mismatched"] == [design_id]
    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "a real inconsistency in this bundle" in doc
    assert design_id in doc
    # ...and the upload itself is untouched by it.
    _, upload = _read_csv(out_dir / "competition_submission.csv")
    assert any(r["sequence"] == sequence for r in upload)


def test_an_unparsable_structure_is_reported_not_claimed(tmp_path: Path) -> None:
    campaign, design_id, _ = _campaign_with_one_structure(
        tmp_path, "FAKE CIF CONTENT\n"
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    check = json.loads((out_dir / "manifest.json").read_text())["complexes"][
        "sequence_check"
    ]
    assert check["unreadable"] == [design_id]
    assert "Could not be parsed by this check" in (
        out_dir / "SUBMISSION.md"
    ).read_text()


def test_pdb_format_structures_are_read_too(tmp_path: Path) -> None:
    campaign, design_id, sequence = _campaign_with_one_structure(
        tmp_path, "", suffix=".pdb"
    )
    lines = [
        f"ATOM  {i:>5}  CA  {_THREE[aa]} A{i:>4}    "
        f"   0.000   0.000   0.000  1.00  0.00           C"
        for i, aa in enumerate(sequence, start=1)
    ]
    (campaign / "structures" / f"{design_id}.pdb").write_text(
        "\n".join(lines) + "\n"
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    check = json.loads((out_dir / "manifest.json").read_text())["complexes"][
        "sequence_check"
    ]
    assert check["matched"] == [design_id]


def test_complexes_beyond_the_cap_are_declared_as_such(tmp_path: Path) -> None:
    """A structure for a design the upload left out must not look submitted."""
    campaign, design_id, sequence = _campaign_with_one_structure(tmp_path, "")
    (campaign / "structures" / f"{design_id}.cif").write_text(_cif({"A": sequence}))
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=2)  # 6 ranked, 2 submitted

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "cover the whole ranked set, not only the 2 rows" in doc


def test_a_modified_residue_is_unreadable_not_a_mismatch(tmp_path: Path) -> None:
    """"Could not tell" must not be printed as "a real inconsistency"."""
    campaign, design_id, sequence = _campaign_with_one_structure(tmp_path, "")
    structure = campaign / "structures" / f"{design_id}.cif"
    # Selenomethionine in place of the first residue: a real structure's way
    # of being unmappable by a 20-code table.
    structure.write_text(
        _cif({"A": sequence}).replace(
            f"ATOM 1 {_THREE[sequence[0]]} 1 1 A A",
            "ATOM 1 MSE 1 1 A A",
        )
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    check = json.loads((out_dir / "manifest.json").read_text())["complexes"][
        "sequence_check"
    ]
    assert check["unreadable"] == [design_id]
    assert check["mismatched"] == []
    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "a real inconsistency in this bundle" not in doc
    assert "Could not be parsed by this check" in doc


def test_insertion_codes_do_not_collide_two_residues(tmp_path: Path) -> None:
    path = tmp_path / "icodes.cif"
    path.write_text(
        "data_model\nloop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "ATOM A ALA 1 ?\nATOM A CYS 1 A\nATOM A TRP 2 .\n"
    )
    # Without the insertion code in the key, 1 and 1A collide and the
    # sequence silently loses a residue.
    assert bb.chain_sequences(path) == {"A": "ACW"}


def test_chain_sequences_reads_a_real_cif_column_order(tmp_path: Path) -> None:
    """Columns are read from the loop header, not assumed by position."""
    path = tmp_path / "shuffled.cif"
    path.write_text(
        "data_model\nloop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_seq_id\n"
        "ATOM A ALA 1\nATOM A CYS 2\nATOM B TRP 1\n"
    )
    assert bb.chain_sequences(path) == {"A": "AC", "B": "W"}


# --- output directory safety -------------------------------------------


def test_refuses_to_write_the_bundle_over_its_own_campaign(tmp_path: Path) -> None:
    """--out must not name the campaign: the bundle dir is deleted first."""
    campaign = _build_campaign(tmp_path)

    with pytest.raises(bb.BundleError, match="campaign directory"):
        bb.build_bundle(campaign, campaign, force=True)
    with pytest.raises(bb.BundleError, match="parent of it"):
        bb.build_bundle(campaign, campaign.parent, force=True)

    assert next(campaign.glob("*_top*.csv")).is_file(), "campaign survived"

    # The default -- a bundle inside the campaign directory -- still works.
    bb.build_bundle(campaign, campaign / "submission_bundle")
    assert (campaign / "submission_bundle" / "SUBMISSION.md").is_file()


def test_refuses_to_clobber_unrelated_directory_without_force(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "not_a_bundle"
    out_dir.mkdir()
    (out_dir / "important_unrelated_file.txt").write_text("keep me\n")

    with pytest.raises(bb.BundleError, match="already exists"):
        bb.build_bundle(campaign, out_dir)

    bb.build_bundle(campaign, out_dir, force=True)
    assert (out_dir / "SUBMISSION.md").is_file()
    assert not (out_dir / "important_unrelated_file.txt").exists()


def test_rebuilding_a_bundle_in_place_does_not_need_force(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    bb.build_bundle(campaign, out_dir)
    assert (out_dir / "SUBMISSION.md").is_file()


# --- competition CSV: molecule_class mapping -----------------------------


def test_molecule_class_mapping_table() -> None:
    assert bb.molecule_class_for("miniprotein") == "protein"
    assert bb.molecule_class_for("peptide") == "protein"
    assert bb.molecule_class_for("nanobody") == "nanobody"
    assert bb.molecule_class_for("scfv") == "scfv"


def test_molecule_class_unknown_format_raises() -> None:
    with pytest.raises(bb.BundleError, match="no known competition"):
        bb.molecule_class_for("fab_kappa")  # pipeline never produces Fabs


def test_molecule_class_unknown_format_in_campaign_raises_on_build(tmp_path: Path) -> None:
    records = _default_records()
    records[0].binder_format = "some_future_format"
    campaign = _build_campaign(tmp_path, records=records)

    with pytest.raises(bb.BundleError, match="no known competition"):
        bb.build_bundle(campaign, tmp_path / "bundle")


# --- competition CSV: content, cap, and ordering -------------------------


def test_the_upload_csv_carries_exactly_name_and_sequence(tmp_path: Path) -> None:
    """The requirement names two columns; the upload file has those two.

    It used to have three -- `molecule_class`, from the previous round's
    spec. Pinned as an exact list rather than a subset check: a third column
    the organisers did not ask for is the failure this test exists for.
    """
    campaign = _build_campaign(tmp_path)  # 6 rows, well under the size of 50
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    _, full_rows = _read_csv(out_dir / "designs.csv")
    fields, comp_rows = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)

    assert fields == ["name", "sequence"]
    assert len(comp_rows) == len(full_rows) == 6
    assert [r["name"] for r in comp_rows] == [r["design_id"] for r in full_rows]
    assert [r["sequence"] for r in comp_rows] == [r["sequence"] for r in full_rows]
    assert all(set(r) == {"name", "sequence"} for r in comp_rows)

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["columns"] == ["name", "sequence"]
    assert (
        manifest["competition_csv"]["submitted_set_size"]
        == bb.DEFAULT_SUBMITTED_SET_SIZE
    )
    assert manifest["competition_csv"]["n_rows"] == 6


def test_the_default_submitted_set_is_fifty_ranked_best_first(
    tmp_path: Path,
) -> None:
    """50 by default, and in rank order -- the instruction, as a test.

    The campaign fixture selects 6 designs, so the size does not bind here;
    what is pinned is that the default is 50 rather than the previous round's
    20, that it comes from one place, and that the file it produces is in the
    ranked set's own order.
    """
    assert bb.DEFAULT_SUBMITTED_SET_SIZE == 50
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    _, full_rows = _read_csv(out_dir / "designs.csv")
    _, comp_rows = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    assert [r["name"] for r in comp_rows] == [r["design_id"] for r in full_rows]
    assert [int(r["rank"]) for r in full_rows] == sorted(
        int(r["rank"]) for r in full_rows
    )


def test_a_set_larger_than_the_old_cap_of_twenty_is_submitted_whole(
    tmp_path: Path,
) -> None:
    """The cap of 20 is gone as a constraint, not merely as a default.

    A campaign that ranks more than 20 designs must submit all of them under
    the default, because nothing caps it at 20 any more. With 24 designs and
    a default of 50, a leftover 20 anywhere in the path would show up here as
    4 missing rows.
    """
    records = _many_cluster_records(24)
    campaign = _build_campaign(
        tmp_path, records=records, n_final=50, min_formats=1
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    _, full_rows = _read_csv(out_dir / "designs.csv")
    _, comp_rows = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    assert len(full_rows) == 24
    assert len(comp_rows) == 24, "something is still capping the set at 20"

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["n_rows"] == 24


def test_the_old_cap_of_twenty_is_still_reachable_as_an_option(
    tmp_path: Path,
) -> None:
    """Removed as a hard constraint; kept as something you can ask for."""
    records = _many_cluster_records(24)
    campaign = _build_campaign(
        tmp_path, records=records, n_final=50, min_formats=1
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=20)

    _, comp_rows = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    assert len(comp_rows) == 20


def test_competition_csv_cap_truncates_but_full_csv_keeps_everything(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)  # 6 rows
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=3)

    _, full_rows = _read_csv(out_dir / "designs.csv")
    _, comp_rows = _read_csv(out_dir / "competition_submission.csv")

    assert len(full_rows) == 6
    assert len(comp_rows) == 3

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "3 of the 6" in doc
    assert "re-running this campaign's own diversity-aware selection" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["submitted_set_size"] == 3
    assert manifest["competition_csv"]["n_rows"] == 3
    assert manifest["competition_csv"]["diversity_reselected"] is True


def test_cap_reselection_ranks_per_row_as_the_cascade_does(tmp_path: Path) -> None:
    """The score rule must match `pipeline/selection.py`'s, row by row.

    `run_cascade` ranks each design on `ipsae_consensus if ... is not None
    else ipsae_min`. Picking one column for the whole table agrees with that
    only while the two columns are equal -- which they are today, because no
    released BoltzGen computes `esmfold2_ipsae_min`. This fixture is the
    future where they differ: the top design by `ipsae_min` is the worst by
    `ipsae_consensus`, and one row has no consensus at all, so a table-wide
    choice of either column orders the set differently from a per-row rule.
    """
    campaign = _build_campaign(tmp_path)
    csv_path = next(campaign.glob("*_top*.csv"))
    fields, rows = _read_csv(csv_path)
    # Reverse the consensus ordering, and blank one row's consensus entirely.
    for position, row in enumerate(rows):
        row["ipsae_consensus"] = f"{0.10 + 0.01 * position:.4f}"
    rows[0]["ipsae_consensus"] = ""  # falls back to its own ipsae_min, the best
    _write_csv(csv_path, fields, rows)

    out_dir = tmp_path / "bundle"
    bb.build_bundle(campaign, out_dir, competition_cap=2)

    _, comp_rows = _read_csv(out_dir / "competition_submission.csv")
    picked = [r["name"] for r in comp_rows]

    # Row 0 keeps its high ipsae_min (it has no consensus of its own), and
    # the second slot goes to the highest `ipsae_consensus` -- the LAST row
    # of the ranked file. The table-wide rule this replaced would have read
    # one blank cell as a reason to ignore every consensus value and picked
    # `rows[4]` here instead.
    assert picked == [rows[0]["design_id"], rows[-1]["design_id"]]
    # And the upload stays consistent with designs.csv's own rank order.
    assert vs_module().validate_csv_file(
        out_dir / bb.COMPETITION_CSV_NAME,
        cap=2,
        reference=vs_module().reference_from_designs_csv(out_dir / "designs.csv"),
    ) == []


def vs_module():
    import validate_submission

    return validate_submission


def _three_cluster_records() -> list[DesignRecord]:
    """3 sequence clusters of 2 designs each, built so clustering is
    unambiguous (same length, no family is a subsequence of another --
    unlike `_default_records`, where a short peptide happens to be a
    literal prefix of the nanobody sequence and the two end up in the same
    cluster). Family 3 ("hi") holds the two highest scores overall, so a
    plain top-3-by-score cut takes both of its members and none of
    family 2's.
    """
    families = {
        "lo": "AAAAAAAAAAAAAAAAAAAA",
        "mid": "DDDDDDDDDDDDDDDDDDDD",
        "hi": "KKKKKKKKKKKKKKKKKKKK",
    }
    scores = {"lo": (0.70, 0.68), "mid": (0.75, 0.72), "hi": (0.95, 0.93)}
    records = []
    for fam, base in families.items():
        for variant, mutated_residue in enumerate(("G", "E")):
            seq = mutated_residue + base[1:]  # 95% identical to its own family
            ipsae_min = scores[fam][variant]
            records.append(
                DesignRecord(
                    design_id=f"cand_{fam}_{variant}",
                    sequence=seq,
                    binder_format="peptide",
                    generator="boltzgen",
                    ipsae_min=ipsae_min,
                    ipsae_binder_to_target=round(ipsae_min + 0.02, 4),
                    ipsae_target_to_binder=ipsae_min,
                    ipsae_max=round(ipsae_min + 0.03, 4),
                    ipsae_source="boltz2+ipsae.py",
                    esmfold2_ipsae_min=None,
                    iptm=0.7,
                    pae_interaction=5.0,
                    scrmsd=1.0,
                )
            )
    return records


def test_competition_csv_cap_spans_clusters_not_just_score(tmp_path: Path) -> None:
    """Regression test for the score-only-truncation bug this task fixes.

    `_three_cluster_records` has 3 sequence clusters of 2 designs each, and
    family "hi" holds the two highest scores overall. Cutting the full,
    already-diverse 6-row set down to the top 3 **by score alone** -- the
    old behaviour -- takes both "hi" rows and none of family "mid"'s, even
    though no cluster in the full set has more than `max_per_cluster` (2)
    designs. This test would have failed under that old behaviour: it
    asserts one design from each of the 3 clusters instead.
    """
    campaign = _build_campaign(tmp_path, records=_three_cluster_records(), min_formats=1)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=3)

    _, comp_rows = _read_csv(out_dir / "competition_submission.csv")
    assert len(comp_rows) == 3
    names = {r["name"] for r in comp_rows}
    assert len(names) == 3
    families = {name.rsplit("_", 1)[0] for name in names}
    assert families == {"cand_lo", "cand_mid", "cand_hi"}


def test_competition_cap_falls_back_to_plain_truncation_without_diversity_spec(
    tmp_path: Path,
) -> None:
    """Older (or hand-built) funnel.json files carry no `diversity_spec`.

    Rather than guess at parameters the run never recorded, the builder
    falls back to the prior plain top-of-rank truncation and says so.
    """
    campaign = _build_campaign(tmp_path)  # 6 rows
    csv_path = next(campaign.glob("*_top*.csv"))
    fields, full_rows = _read_csv(csv_path)
    funnel_path = campaign / "funnel.json"
    funnel = json.loads(funnel_path.read_text())
    assert "diversity_spec" in funnel
    del funnel["diversity_spec"]
    funnel_path.write_text(json.dumps(funnel))

    out_dir = tmp_path / "bundle"
    bb.build_bundle(campaign, out_dir, competition_cap=3)

    _, comp_rows = _read_csv(out_dir / "competition_submission.csv")
    assert [r["name"] for r in comp_rows] == [r["design_id"] for r in full_rows[:3]]

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "no recorded `diversity_spec`" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["diversity_reselected"] is False


def test_competition_cap_must_be_positive(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    with pytest.raises(bb.BundleError, match="positive"):
        bb.build_bundle(campaign, tmp_path / "bundle", competition_cap=0)


# --- submitted-set size, and the reason for it -------------------------------


def test_set_size_reason_is_recorded_in_the_bundle(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"
    reason = "4 is where the set-size curve's lowest included score hits 0.61"

    bb.build_bundle(
        campaign, out_dir, competition_cap=4, set_size_reason=reason
    )

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "### How many designs, and why that many" in doc
    assert reason in doc
    assert "holds up to **4**" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["submitted_set_size"] == 4
    assert manifest["competition_csv"]["set_size_reason"] == reason
    assert manifest["competition_csv"]["set_size_reason_stated"] is True


def test_unstated_set_size_is_reported_as_an_inherited_default(
    tmp_path: Path,
) -> None:
    """A size with no argument beside it must not read as a decision.

    The nag only applies when the cap actually bound -- a cascade that
    selected fewer designs than the ceiling made no set-size choice at all,
    which is the case below it (see the next test).
    """
    campaign = _build_campaign(tmp_path)  # 6 selected designs
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=6)

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "No reason recorded" in doc
    assert "set_size_curve.py" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["set_size_reason"] is None
    assert manifest["competition_csv"]["set_size_reason_stated"] is False


def test_a_size_that_did_not_bind_is_not_called_an_inherited_default(
    tmp_path: Path,
) -> None:
    """Six designs under a declared 50 is not "left at the default".

    Saying so in a reviewer-facing document would be false: nothing was
    submitted up to the declared size, because the cascade never produced
    that many. The bundle has to say which of the two it is.
    """
    campaign = _build_campaign(tmp_path)  # 6 selected designs
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)  # default size of 50

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "The size did not bind" in doc
    assert "No reason recorded" not in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["set_size_reason_stated"] is False


def test_blank_set_size_reason_counts_as_unstated(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, set_size_reason="   ")

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["set_size_reason"] is None
    assert manifest["competition_csv"]["set_size_reason_stated"] is False


def test_cli_set_size_reason_flag(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    rc = bb.main(
        [
            str(campaign),
            "--out",
            str(tmp_path / "bundle"),
            "--competition-cap",
            "3",
            "--set-size-reason",
            "measured trade said so",
        ]
    )
    assert rc == 0
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    assert manifest["competition_csv"]["set_size_reason"] == "measured trade said so"


# --- the companion CSV: where the richer metrics went ------------------------


def test_the_companion_csv_holds_the_metrics_the_upload_may_not(
    tmp_path: Path,
) -> None:
    """The extra columns are moved out of the upload, not deleted.

    `molecule_class` is the specific one the previous round's spec put in the
    upload file. It still exists, still comes from the same mapping, and is
    still checked against the competition vocabulary -- in a file that is
    explicitly not the upload.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    fields, companion = _read_csv(out_dir / bb.COMPANION_CSV_NAME)
    _, upload = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    _, full_rows = _read_csv(out_dir / "designs.csv")

    assert fields[:3] == ["name", "submitted_rank", "molecule_class"]
    # Every column the campaign's own CSV recorded is still here.
    assert set(full_rows[0]) <= set(fields)
    assert "ipsae_min" in fields and "cluster_id" in fields

    # Same designs, same order as the upload: one pass builds both.
    assert [r["name"] for r in companion] == [r["name"] for r in upload]
    assert [r["submitted_rank"] for r in companion] == [
        str(i) for i in range(1, len(upload) + 1)
    ]
    for full, comp in zip(full_rows, companion):
        assert comp["molecule_class"] == bb.molecule_class_for(
            full["binder_format"]
        )


def test_the_companion_csv_covers_only_the_submitted_designs(
    tmp_path: Path,
) -> None:
    """It annotates what we are submitting, not the whole ranked set.

    `designs.csv` is already the whole set. A companion that silently carried
    designs the upload left out would make "the same designs, annotated" a
    false claim about the file a reviewer is reading.
    """
    campaign = _build_campaign(tmp_path)  # 6 selected
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=3)

    _, companion = _read_csv(out_dir / bb.COMPANION_CSV_NAME)
    _, upload = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    _, full_rows = _read_csv(out_dir / "designs.csv")

    assert len(companion) == len(upload) == 3
    assert len(full_rows) == 6
    assert {r["name"] for r in companion} == {r["name"] for r in upload}

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["companion_csv"]["n_rows"] == 3
    assert manifest["companion_csv"]["filename"] == bb.COMPANION_CSV_NAME


def test_the_companion_csv_does_not_leak_the_reselection_scratch_column(
    tmp_path: Path,
) -> None:
    """`_submission_score` is added to row copies to rank the re-selection.

    It is popped again before the rows are used, but the companion CSV takes
    its columns from those same row dicts -- so a missed pop would ship an
    internal scratch column as supporting material.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir, competition_cap=3)  # forces reselection

    fields, _ = _read_csv(out_dir / bb.COMPANION_CSV_NAME)
    assert bb._SUBMISSION_SCORE_KEY not in fields
    assert not any(f.startswith("_") for f in fields)

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["diversity_reselected"] is True


def test_a_campaign_column_that_would_shadow_the_companions_own_is_refused(
    tmp_path: Path,
) -> None:
    """A campaign `name` column would break the join without breaking the build.

    The companion spreads the campaign's columns after its own `name`,
    `submitted_rank` and `molecule_class`, so a collision would overwrite
    them silently -- and a `name` that is not the `design_id` the upload
    carries makes the two files unjoinable while both still look fine.
    """
    campaign = _build_campaign(tmp_path)
    csv_path = next(campaign.glob("*_top*.csv"))
    fields, rows = _read_csv(csv_path)
    for row in rows:
        row["name"] = "something else entirely"
    _write_csv(csv_path, [*fields, "name"], rows)

    with pytest.raises(bb.BundleError, match="already carries the column"):
        bb.build_bundle(campaign, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_the_upload_writer_refuses_a_row_with_an_unrequested_column() -> None:
    """The guard against the third column coming back by accident.

    `csv.DictWriter` drops unknown keys by default, which would turn a bug
    upstream into a quietly correct file -- and the next person to add a
    column to the upload rows would get no signal at all.
    """
    rows = [{"name": "d1", "sequence": "ACDEFGHIKL", "molecule_class": "protein"}]
    with pytest.raises(ValueError, match="molecule_class"):
        bb.write_competition_csv(rows, Path("/dev/null"))


def test_the_companion_writer_refuses_a_ragged_set(tmp_path: Path) -> None:
    rows = [
        {"name": "d1", "submitted_rank": "1", "ipsae_min": "0.9"},
        {"name": "d2", "submitted_rank": "2"},
    ]
    with pytest.raises(bb.BundleError, match="not rectangular"):
        bb.write_companion_csv(rows, tmp_path / "companion.csv")


# --- the short note on tools used --------------------------------------------


def test_the_bundle_writes_a_short_note_on_tools_used(tmp_path: Path) -> None:
    """The organisers ask for one, so a bundle without one is incomplete.

    "Short" is the requirement's own word, which is why the length is
    asserted: `submission/PITCH.md` is where the long argument lives, and a
    methods essay in this slot is not what was asked for.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    note_path = out_dir / bb.TOOLS_NOTE_NAME
    assert note_path.is_file()
    note = note_path.read_text()

    # Named roles: what generated, what predicted structures, what scored.
    assert "generate" in note
    assert "predict structures" in note
    assert "score" in note
    # Named tools, with versions.
    assert "BoltzGen" in note and "0.3.2" in note
    assert "Mosaic" in note and "6349d9e" in note
    assert "Boltz-2" in note and "2.2.0" in note
    assert "ipSAE" in note

    assert len(note.splitlines()) < 30, "a tools note, not a methods essay"
    assert len(note) < 3000


def test_the_tools_note_is_honest_about_the_one_unpinned_tool(
    tmp_path: Path,
) -> None:
    """A version we do not have must read as missing, not be invented."""
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    note = (out_dir / bb.TOOLS_NOTE_NAME).read_text()
    assert "unpinned" in note

    manifest = json.loads((out_dir / "manifest.json").read_text())
    tools = {t["name"]: t for t in manifest["tools_note"]["tools"]}
    ipsae = next(t for name, t in tools.items() if "ipSAE" in name)
    assert ipsae["version"] is None
    assert ipsae["pinned_in"] is None


def test_the_tools_note_names_the_generators_the_campaign_actually_ran(
    tmp_path: Path,
) -> None:
    """Read from the campaign's own `generator` column, not assumed.

    The fixture's designs come from `boltzgen`, `mosaic` and `mosaic_refined`.
    A note that listed a path this campaign never ran would be a claim about
    work that did not happen.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    note = (out_dir / bb.TOOLS_NOTE_NAME).read_text()
    _, full_rows = _read_csv(out_dir / "designs.csv")
    for generator in {r["generator"] for r in full_rows}:
        assert f"`{generator}`" in note


def test_declared_tool_versions_match_their_pins() -> None:
    """The only thing standing between `TOOLS_USED` and a confident lie.

    Every version in that table is also written in a `modal/` module, which
    is what actually runs. Nothing couples them, so this reads the pin out of
    the named file and fails when the two disagree -- the failure mode being
    a submitted tools note that names a version the campaign did not use.
    """
    for tool in bb.TOOLS_USED:
        if tool.pinned_in is None:
            assert tool.version == "", (
                f"{tool.name} names no pin file, so it must not claim a "
                f"version; it claims {tool.version!r}"
            )
            continue
        source = (REPO_ROOT / tool.pinned_in).read_text()
        assert tool.version in source, (
            f"{tool.name} is declared as {tool.version!r} but that string "
            f"does not appear in {tool.pinned_in}"
        )


def test_every_declared_tool_has_a_role_and_a_name() -> None:
    roles = {tool.role for tool in bb.TOOLS_USED}
    assert {"generate", "predict structures", "score"} <= roles
    for tool in bb.TOOLS_USED:
        assert tool.name and tool.role


# --- the averaging risk, recorded rather than resolved -----------------------


def test_the_averaging_risk_is_recorded_in_the_bundles_own_notes(
    tmp_path: Path,
) -> None:
    """Whoever decides the final count has to see this without being told.

    The previous round's published scoring repository ranked entrants on the
    MEAN score across their submitted collection. If that still holds,
    submitting 50 hurts us. The current requirements page is silent, so the
    bundle states the risk and does not resolve it.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "### How many designs, and why that many" in doc
    assert "average" in doc
    assert "previous round" in doc
    assert "says nothing about it" in doc
    assert "ranked best design first" in doc
    assert "set_size_curve.py" in doc  # how to measure the cost, if it holds

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["competition_csv"]["averaging_risk"] == bb.AVERAGING_RISK_NOTE


def test_the_averaging_risk_appears_whether_or_not_a_reason_was_given(
    tmp_path: Path,
) -> None:
    """It is a property of the decision, not of how the decision was made.

    Recording a reason for the size does not resolve whether the organisers
    average, so a bundle that states a reason must still carry the risk.
    """
    campaign = _build_campaign(tmp_path)

    for i, reason in enumerate((None, "measured on the set-size curve")):
        out_dir = tmp_path / f"bundle{i}"
        bb.build_bundle(campaign, out_dir, competition_cap=4, set_size_reason=reason)
        assert "**Unresolved:" in (out_dir / "SUBMISSION.md").read_text()


def test_the_bundle_does_not_claim_the_format_list_is_exhaustive(
    tmp_path: Path,
) -> None:
    """scFv is accepted by the organisers and not produced by this pipeline.

    Adding scFv generation is out of scope. What matters is that the bundle
    never states or implies that what this pipeline emits is the whole set of
    what may be submitted -- a reviewer reading three formats could
    reasonably conclude those are the three allowed.
    """
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "scFv as one chain with its linker" in doc
    assert "not stated to be exhaustive" in doc
    assert "it does not generate scFv" in doc


# --- CLI ---------------------------------------------------------------


def test_cli_missing_csv_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    campaign = _build_campaign(tmp_path)
    next(campaign.glob("*_top*.csv")).unlink()

    rc = bb.main([str(campaign), "--out", str(tmp_path / "bundle")])

    assert rc != 0
    assert not (tmp_path / "bundle").exists()
    assert "FAIL" in capsys.readouterr().err


def test_cli_happy_path_exits_zero(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    rc = bb.main([str(campaign), "--out", str(tmp_path / "bundle")])
    assert rc == 0
    assert (tmp_path / "bundle" / "SUBMISSION.md").is_file()
    assert (tmp_path / "bundle" / "competition_submission.csv").is_file()


def test_cli_competition_cap_flag(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    rc = bb.main(
        [str(campaign), "--out", str(tmp_path / "bundle"), "--competition-cap", "2"]
    )
    assert rc == 0
    _, comp_rows = _read_csv(tmp_path / "bundle" / "competition_submission.csv")
    assert len(comp_rows) == 2


# --- 1. Rationale --------------------------------------------------------


def test_rationale_missing_states_not_generated(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)  # no rationale.json written
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "## 1. Rationale" in doc
    assert "Not generated" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["rationale_json_present"] is False


def test_rationale_present_renders_site_and_format(tmp_path: Path) -> None:
    campaign = _build_campaign(
        tmp_path,
        write_rationale={
            "site": "Chosen because the PD-1/PD-L1 interface is well characterized.",
            "format": "Nanobody was preferred for the long CDR3 loop reach.",
        },
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "Chosen because the PD-1/PD-L1 interface is well characterized." in doc
    assert "Nanobody was preferred for the long CDR3 loop reach." in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["rationale_json_present"] is True


def test_rationale_present_but_missing_a_field_says_so(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path, write_rationale={"site": "Why this site."})
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "Why this site." in doc
    assert "Not provided by the rationale module for this campaign" in doc


def test_rationale_unknown_fields_are_surfaced_not_dropped(tmp_path: Path) -> None:
    campaign = _build_campaign(
        tmp_path,
        write_rationale={
            "site": "Why this site.",
            "format": "Why this format.",
            "confidence": "Some future field this builder doesn't know about yet.",
        },
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "Some future field this builder doesn't know about yet." in doc


# --- 3. Novelty: positive control ----------------------------------------


def test_novelty_positive_control_not_run_is_stated(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)  # no positive_control/records.jsonl
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "Not run for this campaign" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["novelty"]["positive_control_present"] is False


def _write_positive_control_fixture(
    fake_repo: Path, campaign: Path, *, positive_ipsae: float, negative_ipsae: list[float]
) -> None:
    dataset = [
        {"control_id": "tp1", "category": "true_positive"},
    ] + [
        {"control_id": f"tn{i}", "category": "true_negative"}
        for i in range(1, len(negative_ipsae) + 1)
    ]
    (fake_repo / "control").mkdir(parents=True)
    with (fake_repo / "control" / "pdl1_positive_control.jsonl").open("w") as fh:
        for row in dataset:
            fh.write(json.dumps(row) + "\n")

    scored = [{"design_id": "tp1", "ipsae_min": positive_ipsae}] + [
        {"design_id": f"tn{i}", "ipsae_min": v} for i, v in enumerate(negative_ipsae, start=1)
    ]
    (campaign / "positive_control").mkdir(parents=True)
    with (campaign / "positive_control" / "records.jsonl").open("w") as fh:
        for row in scored:
            fh.write(json.dumps(row) + "\n")


def test_novelty_positive_control_separated(tmp_path: Path) -> None:
    fake_repo = _fake_repo(tmp_path)
    campaign = _build_campaign(fake_repo, name="pc_separated")
    _write_positive_control_fixture(
        fake_repo, campaign, positive_ipsae=0.90, negative_ipsae=[0.2, 0.3, 0.25]
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "**Separated**" in doc
    assert "NOT separated" not in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["novelty"]["positive_control_present"] is True


def test_novelty_positive_control_not_separated_is_reported_honestly(tmp_path: Path) -> None:
    fake_repo = _fake_repo(tmp_path)
    campaign = _build_campaign(fake_repo, name="pc_not_separated")
    _write_positive_control_fixture(
        fake_repo, campaign, positive_ipsae=0.5, negative_ipsae=[0.6]
    )
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "**NOT separated**" in doc


def test_novelty_positive_control_resolves_the_campaigns_own_dataset(
    tmp_path: Path,
) -> None:
    """A campaign's scored controls match its own target's dataset, not the demo's."""
    fake_repo = _fake_repo(tmp_path)
    campaign = _build_campaign(fake_repo, name="pc_a5")
    _write_positive_control_fixture(
        fake_repo, campaign, positive_ipsae=0.5, negative_ipsae=[0.6]
    )
    scored = [{"design_id": "A5_scFv_true", "ipsae_min": 0.0047}] + [
        {"design_id": f"A5_shuffle_{i}", "ipsae_min": v}
        for i, v in enumerate([0.0048, 0.14, 0.68, 0.27, 0.0046])
    ]
    with (campaign / "positive_control" / "records.jsonl").open("w") as fh:
        for row in scored:
            fh.write(json.dumps(row) + "\n")
    dataset = [{"control_id": "A5_scFv_true", "category": "true_positive"}] + [
        {"control_id": f"A5_shuffle_{i}", "category": "true_negative"}
        for i in range(5)
    ]
    with (fake_repo / "control" / "5ljy_a5_positive_control.jsonl").open("w") as fh:
        for row in dataset:
            fh.write(json.dumps(row) + "\n")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "5ljy_a5_positive_control.jsonl" in doc
    assert "pdl1_positive_control.jsonl" not in doc
    assert "**NOT separated**" in doc
    assert "0.6800" in doc
    assert "Cannot determine separation" not in doc


# --- 3. Novelty: ranking against real laboratory outcomes ------------------


def _write_ground_truth_results(repo: Path, **overrides) -> Path:
    """A minimal `egfr_groundtruth/results.json`, shaped like the real one."""
    results = {
        "n_labeled": 378,
        "n_pos": 53,
        "headline": {
            # The real benchmark's own figures, so the rounding in the
            # assertions is the rounding the bundle will actually print.
            "auroc": 0.7555297532656023,
            "auroc_ci": [0.688788824383164, 0.8185805515239477],
            "enrichment": {
                "20": {
                    "k": 20,
                    "observed_hits": 5,
                    "expected_hits": 2.8042,
                    "enrichment_ratio": 1.783,
                    "p_value_at_least": 0.1324,
                }
            },
        },
        "full_cascade": [{"n_final": 20, "n_selected": 0, "n_selected_pos": 0}],
    }
    results.update(overrides)
    path = repo / bb.GROUND_TRUTH_RESULTS_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results))
    return path


def test_novelty_ground_truth_benchmark_is_read_from_its_results_file(
    tmp_path: Path,
) -> None:
    """The figure must come from the file, so a retune cannot leave it stale."""
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(fake_repo)
    campaign = _build_campaign(fake_repo, name="gt_campaign")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "AUROC of the headline score (`ipsae_min`) alone: 0.756" in doc
    assert "[0.689, 0.819]" in doc
    assert "378 designs" in doc and "53 bound" in doc
    assert "5 binder(s) against 2.80 expected" in doc
    # The unflattering half of the same measurement is not optional.
    assert "selected 0 of them" in doc


def test_novelty_ground_truth_cascade_hits_are_reported_when_it_selects(
    tmp_path: Path,
) -> None:
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(
        fake_repo,
        full_cascade=[{"n_final": 20, "n_selected": 7, "n_selected_pos": 3}],
    )
    campaign = _build_campaign(fake_repo, name="gt_campaign_hits")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "selected 7 design(s), 3 of which bound" in doc


def test_novelty_ground_truth_verdict_follows_the_number(tmp_path: Path) -> None:
    """A retune that drops the AUROC must not ship "above chance"."""
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(
        fake_repo,
        headline={"auroc": 0.41, "auroc_ci": [0.33, 0.49], "enrichment": {}},
    )
    campaign = _build_campaign(fake_repo, name="gt_below_chance")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "0.410" in doc
    assert "**not above chance**" in doc
    assert "above chance, with the whole confidence interval" not in doc


def test_novelty_ground_truth_wide_interval_is_not_called_above_chance(
    tmp_path: Path,
) -> None:
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(
        fake_repo,
        headline={"auroc": 0.56, "auroc_ci": [0.47, 0.65], "enrichment": {}},
    )
    campaign = _build_campaign(fake_repo, name="gt_wide_ci")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "chance is not excluded" in doc


def test_novelty_ground_truth_enrichment_reading_follows_the_p_value(
    tmp_path: Path,
) -> None:
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(
        fake_repo,
        headline={
            "auroc": 0.76,
            "auroc_ci": [0.69, 0.82],
            "enrichment": {
                "20": {
                    "k": 20,
                    "observed_hits": 14,
                    "expected_hits": 2.8,
                    "enrichment_ratio": 5.0,
                    "p_value_at_least": 0.0004,
                }
            },
        },
    )
    campaign = _build_campaign(fake_repo, name="gt_strong")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "unlikely to be chance at that K" in doc
    assert "a direction, not a result" not in doc


def test_novelty_ground_truth_half_written_results_do_not_crash_the_build(
    tmp_path: Path,
) -> None:
    """A results.json missing keys must not take the build down with it."""
    fake_repo = _fake_repo(tmp_path)
    _write_ground_truth_results(
        fake_repo,
        headline={"auroc": 0.75, "enrichment": {"20": {"k": 20, "observed_hits": 5}}},
        full_cascade=[{"n_final": 20}],
    )
    campaign = _build_campaign(fake_repo, name="gt_partial")
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "0.750" in doc  # the figure it does have
    assert "in the top 20 by score" not in doc  # the one it doesn't, omitted


def test_novelty_ground_truth_absent_is_not_claimed(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)  # no repo root, no results.json
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "**Not found in this build.**" in doc
    assert "AUROC" not in doc


# --- 3. Novelty: cross-generator agreement --------------------------------


def test_novelty_generator_agreement_breakdown_by_generator(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "Do the two generation paths agreeing mean anything?" in doc
    assert "`boltzgen`" in doc
    assert "`mosaic`" in doc
    assert "`mosaic_refined`" in doc
    assert "| 3 |" in doc  # 3 boltzgen rows in the default fixture


def test_novelty_generator_agreement_not_measured_without_scores() -> None:
    # Unit-level: rows with a generator but no usable score at all. Driving
    # this through the full filter cascade isn't possible -- a row with no
    # ipsae_min never survives the ipsae_threshold stage -- so this exercises
    # the renderer directly with a hand-built row.
    rows = [{"generator": "boltzgen", "ipsae_consensus": "", "ipsae_min": ""}]

    section = bb.render_generator_agreement_section(rows)

    assert "Not measured for this campaign" in section


# --- 3. Novelty / 4. Pitch: declared contamination ------------------------


def test_declared_contamination_absent_when_no_warnings(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)  # validation.json has warnings: []
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "there is nothing to disclose for this item on this run" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["novelty"]["declared_contamination_warning_count"] == 0


def test_declared_contamination_present_appears_in_novelty_and_pitch(tmp_path: Path) -> None:
    warning = (
        "chain A also contains 3 non-amino-acid residue(s), discarded "
        "before validation and not seen by either generator: NAG x3."
    )
    campaign = _build_campaign(tmp_path, validation_extra={"warnings": [warning]})
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert doc.count(warning) >= 1
    assert "Non-protein material at the target is invisible to every generator" in doc

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["novelty"]["declared_contamination_warning_count"] == 1


# --- 4. Pitch --------------------------------------------------------------


def test_pitch_section_states_failure_conditions_plainly(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)
    doc = (out_dir / "SUBMISSION.md").read_text()

    assert "## 4. Pitch" in doc
    assert "would have to be true for this submission to be wrong" in doc
    assert "not independent evidence" in doc
    assert "both generators were already selected against it" in doc
    assert "shortlist, not a prediction" in doc.lower()
    assert "0.512" in doc
