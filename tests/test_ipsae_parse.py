"""Tests for pipeline/ipsae_parse.py.

Fixtures are built by hand from the verbatim header in docs/TOOL_FACTS.md
section 1, including the worked example from the IPSAE repo (asym directions
0.448952 and 0.866498, max row 0.866498) that is the whole reason this module
refuses to read the max row.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from ipsae_parse import (  # noqa: E402
    IpsaeParseError,
    IpsaeRunError,
    IpsaeStagingError,
    expected_ipsae_txt,
    parse_all_pairs,
    parse_ipsae_txt,
    read_prediction_bundle,
    run_ipsae,
    stage_boltz_for_ipsae,
    write_prediction_bundle,
)

HEADER = (
    'Chn1 Chn2  PAE Dist  Type   ipSAE    ipSAE_d0chn ipSAE_d0dom  ipTM_af  '
    'ipTM_d0chn     pDockQ     pDockQ2    LIS       n0res  n0chn  n0dom   '
    'd0res   d0chn   d0dom  nres1   nres2   dist1   dist2  Model'
)

MODEL = "boltz_design_0001"


def row(
    chn1: str,
    chn2: str,
    row_type: str,
    ipsae: float,
    *,
    n0res: int = 412,
    nres1: int = 23,
    nres2: int = 31,
    d0res: float = 4.761,
    iptm_af: str = "0.712000",
    model: str = MODEL,
    pae: int = 10,
    dist: int = 10,
) -> str:
    """One chain-pair line, whitespace-aligned the way ipsae.py writes it."""
    return (
        f"{chn1:<4} {chn2:<4} {pae:>4} {dist:>4}  {row_type:<6} {ipsae:>8.6f} "
        f"{0.731204:>11.6f} {0.698311:>11.6f} {iptm_af:>8} {0.688000:>10.6f} "
        f"{0.421300:>10.6f} {0.389100:>10.6f} {0.512000:>9.6f} "
        f"{n0res:>6} {871:>6} {623:>6} {d0res:>7.3f} {6.012:>7.3f} "
        f"{5.333:>7.3f} {nres1:>6} {nres2:>6} {18:>7} {22:>7}  {model}"
    )


def write_fixture(path: Path, groups: list[list[str]]) -> Path:
    """Assemble a .txt with the blank first line and blank group separators."""
    lines = ["", HEADER]
    for group in groups:
        lines.extend(group)
        lines.append("")
    path.write_text("\n".join(lines) + "\n")
    return path


def worked_example(path: Path) -> Path:
    """The IPSAE repo's shipped example: a 0.42 spread between directions.

    The max row carries the chain labels in (chain2, chain1) order, which is
    the quirk a naive parser trips over.
    """
    return write_fixture(
        path,
        [[
            row("A", "B", "asym", 0.448952, nres1=23, nres2=31),
            row("B", "A", "asym", 0.866498, nres1=31, nres2=23),
            row("B", "A", "max", 0.866498, nres1=31, nres2=23),
        ]],
    )


def test_ipsae_min_comes_from_asym_rows_not_the_max_row(tmp_path):
    scores = parse_ipsae_txt(worked_example(tmp_path / "m_10_10.txt"), "A", "B")

    assert scores.ipsae_min == pytest.approx(0.448952)
    assert scores.ipsae_max == pytest.approx(0.866498)
    assert scores.ipsae_min != scores.ipsae_max
    assert scores.ipsae_binder_to_target == pytest.approx(0.448952)
    assert scores.ipsae_target_to_binder == pytest.approx(0.866498)
    assert scores.direction_spread == pytest.approx(0.417546, abs=1e-6)
    assert scores.binder_chain == "A"
    assert scores.target_chain == "B"
    assert scores.model == MODEL


def test_max_row_label_order_quirk_does_not_swap_directions(tmp_path):
    """The max row says 'B A'; that must not define which direction is which.

    A parser that took the max row's Chn1 as chain1 would hand back 0.866498
    as the binder->target direction here.
    """
    path = worked_example(tmp_path / "m_10_10.txt")
    forward = parse_ipsae_txt(path, "A", "B")
    reverse = parse_ipsae_txt(path, "B", "A")

    assert forward.ipsae_binder_to_target == pytest.approx(0.448952)
    assert reverse.ipsae_binder_to_target == pytest.approx(0.866498)
    # min is symmetric, so both orientations agree on the headline number.
    assert forward.ipsae_min == reverse.ipsae_min == pytest.approx(0.448952)
    # Direction-dependent columns follow the requested orientation.
    assert (forward.nres1, forward.nres2) == (23, 31)
    assert (reverse.nres1, reverse.nres2) == (31, 23)


def test_min_would_fail_the_filter_the_max_row_would_pass(tmp_path):
    """The concrete consequence TOOL_FACTS warns about, at the 0.61 threshold."""
    scores = parse_ipsae_txt(worked_example(tmp_path / "m_10_10.txt"), "A", "B")
    assert scores.ipsae_min < 0.61
    assert scores.ipsae_max > 0.61


def test_cutoffs_and_interface_flag_on_a_real_interface(tmp_path):
    scores = parse_ipsae_txt(worked_example(tmp_path / "m_10_10.txt"), "A", "B")
    assert scores.pae_cutoff == 10.0
    assert scores.dist_cutoff == 10.0
    assert scores.has_interface is True
    assert scores.n0res == 412
    assert scores.iptm_af == pytest.approx(0.712)


def test_zero_interface_detected_from_counts_not_d0res(tmp_path):
    """d0res stays a plausible number at zero contacts, so it cannot be the test."""
    path = write_fixture(
        tmp_path / "empty_10_10.txt",
        [[
            row("A", "B", "asym", 0.0, n0res=0, nres1=0, nres2=0, d0res=4.761),
            row("B", "A", "asym", 0.0, n0res=0, nres1=0, nres2=0, d0res=4.761),
            row("B", "A", "max", 0.0, n0res=0, nres1=0, nres2=0, d0res=4.761),
        ]],
    )
    scores = parse_ipsae_txt(path, "A", "B")

    assert scores.has_interface is False
    assert scores.ipsae_min == 0.0
    assert scores.d0res > 0  # the misleading signal, deliberately non-zero


def test_one_sided_contacts_also_count_as_no_interface(tmp_path):
    """PAE-based contacts are asymmetric; the min is meaningless if a direction is empty."""
    path = write_fixture(
        tmp_path / "half_10_10.txt",
        [[
            row("A", "B", "asym", 0.300000, n0res=12, nres1=4, nres2=6),
            row("B", "A", "asym", 0.000000, n0res=0, nres1=0, nres2=0),
            row("B", "A", "max", 0.300000, n0res=12, nres1=4, nres2=6),
        ]],
    )
    assert parse_ipsae_txt(path, "A", "B").has_interface is False


def test_absent_chain_pair_lists_what_is_present(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [
            [
                row("A", "B", "asym", 0.448952),
                row("B", "A", "asym", 0.866498),
                row("B", "A", "max", 0.866498),
            ],
            [
                row("A", "C", "asym", 0.210000),
                row("C", "A", "asym", 0.330000),
                row("C", "A", "max", 0.330000),
            ],
        ],
    )
    with pytest.raises(IpsaeParseError) as exc:
        parse_ipsae_txt(path, "A", "D")

    message = str(exc.value)
    assert "'A'" in message and "'D'" in message
    for present in ("A/B", "B/A", "A/C", "C/A"):
        assert present in message


def test_parse_all_pairs_keys_both_orientations(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [
            [
                row("A", "B", "asym", 0.448952),
                row("B", "A", "asym", 0.866498),
                row("B", "A", "max", 0.866498),
            ],
            [
                row("A", "C", "asym", 0.210000),
                row("C", "A", "asym", 0.330000),
                row("C", "A", "max", 0.330000),
            ],
            [
                row("B", "C", "asym", 0.900000),
                row("C", "B", "asym", 0.910000),
                row("C", "B", "max", 0.910000),
            ],
        ],
    )
    pairs = parse_all_pairs(path)

    assert set(pairs) == {
        ("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("B", "C"), ("C", "B"),
    }
    assert pairs[("A", "C")].ipsae_min == pytest.approx(0.210000)
    assert pairs[("C", "A")].ipsae_binder_to_target == pytest.approx(0.330000)
    assert pairs[("B", "C")].ipsae_min == pytest.approx(0.900000)


def test_blank_first_line_is_required_to_be_tolerated(tmp_path):
    """Line 1 of a real file is blank; a parser that reads it as the header dies."""
    path = worked_example(tmp_path / "m_10_10.txt")
    assert path.read_text().splitlines()[0] == ""
    assert parse_ipsae_txt(path, "A", "B").ipsae_min == pytest.approx(0.448952)


def test_whitespace_not_comma_delimited(tmp_path):
    """Adaptyv's skill doc claims CSV; a comma-split fixture must be rejected."""
    path = tmp_path / "csv_10_10.txt"
    path.write_text("\n" + HEADER.replace(" ", ",") + "\n")
    with pytest.raises(IpsaeParseError, match="expected at least 24"):
        parse_all_pairs(path)


def test_missing_header_raises(tmp_path):
    path = tmp_path / "byres_10_10.txt"
    path.write_text("\n" + row("A", "B", "asym", 0.5) + "\n")
    with pytest.raises(IpsaeParseError, match="no 'Chn1 Chn2 ...' header"):
        parse_all_pairs(path)


def test_header_only_file_raises(tmp_path):
    path = tmp_path / "m_10_10.txt"
    path.write_text("\n" + HEADER + "\n")
    with pytest.raises(IpsaeParseError, match="exits 0"):
        parse_all_pairs(path)


def test_truncated_row_raises(tmp_path):
    path = tmp_path / "m_10_10.txt"
    path.write_text("\n" + HEADER + "\nA    B      10   10  asym 0.448952\n")
    with pytest.raises(IpsaeParseError, match="expected at least 24"):
        parse_all_pairs(path)


def test_missing_asym_direction_raises(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [[
            row("A", "B", "asym", 0.448952),
            row("A", "B", "asym", 0.866498),
            row("B", "A", "max", 0.866498),
        ]],
    )
    with pytest.raises(IpsaeParseError, match="missing an asymmetric direction"):
        parse_ipsae_txt(path, "A", "B")


def test_wrong_row_count_per_pair_raises(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [[
            row("A", "B", "asym", 0.448952),
            row("B", "A", "asym", 0.866498),
        ]],
    )
    with pytest.raises(IpsaeParseError, match="asym row"):
        parse_ipsae_txt(path, "A", "B")


def test_max_row_inconsistent_with_asym_rows_raises(tmp_path):
    """Tripwire for a column offset: the max row must equal the larger direction."""
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [[
            row("A", "B", "asym", 0.448952),
            row("B", "A", "asym", 0.866498),
            row("B", "A", "max", 0.500000),
        ]],
    )
    with pytest.raises(IpsaeParseError, match="wrong offset"):
        parse_ipsae_txt(path, "A", "B")


def test_missing_iptm_is_nan_not_a_parse_failure(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [[
            row("A", "B", "asym", 0.448952, iptm_af="nan"),
            row("B", "A", "asym", 0.866498, iptm_af="nan"),
            row("B", "A", "max", 0.866498, iptm_af="nan"),
        ]],
    )
    scores = parse_ipsae_txt(path, "A", "B")
    assert np.isnan(scores.iptm_af)
    assert scores.ipsae_min == pytest.approx(0.448952)


def test_nonnumeric_ipsae_raises(tmp_path):
    path = write_fixture(
        tmp_path / "m_10_10.txt",
        [[
            row("A", "B", "asym", 0.448952).replace("0.448952", "    junk"),
            row("B", "A", "asym", 0.866498),
            row("B", "A", "max", 0.866498),
        ]],
    )
    with pytest.raises(IpsaeParseError, match="ipSAE"):
        parse_all_pairs(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(IpsaeParseError, match="not found"):
        parse_all_pairs(tmp_path / "nope_10_10.txt")


# --- staging -----------------------------------------------------------------


def make_boltz_inputs(tmp_path: Path, n: int = 8):
    cif = tmp_path / "src" / "pred.cif"
    cif.parent.mkdir(parents=True, exist_ok=True)
    cif.write_text("data_pred\n#\n")
    rng = np.random.default_rng(0)
    pae = rng.uniform(0.5, 25.0, size=(n, n))
    pae = (pae + pae.T) / 2
    plddt = rng.uniform(0.6, 0.95, size=n)
    confidence = {"pair_chains_iptm": {"0": {"0": 1.0, "1": 0.7}, "1": {"0": 0.7, "1": 1.0}}}
    return cif, pae, plddt, confidence


def test_stage_writes_the_exact_layout_ipsae_requires(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    outdir = tmp_path / "staged"
    staged = stage_boltz_for_ipsae(cif, pae, plddt, confidence, "design0001", outdir)

    assert staged == outdir.resolve() / "design0001.cif"
    assert staged.exists()
    assert np.allclose(np.load(outdir / "pae_design0001.npz")["pae"], pae)
    assert np.allclose(np.load(outdir / "plddt_design0001.npz")["plddt"], plddt)
    loaded = json.loads((outdir / "confidence_design0001.json").read_text())
    assert loaded["pair_chains_iptm"] == confidence["pair_chains_iptm"]


def test_staged_layout_survives_ipsaes_whole_path_string_replace(tmp_path):
    """Reproduce ipsae.py's sibling discovery literally and check it resolves."""
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    outdir = tmp_path / "staged"
    stage_boltz_for_ipsae(cif, pae, plddt, confidence, "design0001", outdir)

    pae_path = str((outdir.resolve() / "pae_design0001.npz"))
    assert Path(pae_path).exists()
    assert Path(pae_path.replace("pae", "plddt")).exists()
    assert Path(pae_path.replace("pae", "confidence").replace(".npz", ".json")).exists()


def test_outdir_with_forbidden_substring_is_rejected(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    bad = tmp_path / "pae_out"
    with pytest.raises(IpsaeStagingError, match="substring 'pae'"):
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, "design0001", bad)


def test_stem_with_forbidden_substring_is_rejected(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="substring 'pae'"):
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, "paex1", tmp_path / "staged")


def test_outdir_containing_legacy_format_substring_is_rejected(tmp_path):
    """Format detection is substring matching on paths, not content sniffing.

    NOTE: this test's own name must stay free of the forbidden substrings --
    pytest embeds the test name in tmp_path, so a name containing them would
    make the fixture directory itself trip the guard and the assertion would
    pass for the wrong reason.
    """
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    bad = tmp_path / "x.pdb_out"
    with pytest.raises(IpsaeStagingError) as exc:
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, "d1", bad)
    assert "substring 'pdb'" in str(exc.value)
    assert str(bad.resolve()) in str(exc.value)


@pytest.mark.parametrize("dirname", ["pdb_out", "json_out", "paeout"])
def test_forbidden_substrings_match_without_a_leading_dot(tmp_path, dirname):
    """TOOL_FACTS names `.../pdb_out/` -- no dot -- as enough to mis-trigger.

    ipsae.py's format test and its sibling-discovery replace are both plain
    substring checks, so requiring a '.' before 'pdb'/'json' misses exactly the
    case the facts file calls out.
    """
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="contains the substring"):
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, "d1", tmp_path / dirname)


@pytest.mark.parametrize(
    ("stem", "substring"), [("myjson1", "json"), ("pdb7lj1", "pdb")]
)
def test_stem_is_checked_for_format_substrings_too(tmp_path, stem, substring):
    """The stem lands inside `pae_<stem>.npz`, so it can flip the reader.

    A stem of 'myjson1' puts 'json' into the pae path and ipsae.py then reads
    the .npz as an AlphaFold3 confidence JSON.
    """
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match=f"substring '{substring}'"):
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, stem, tmp_path / "staged")


def test_uppercase_path_components_are_not_false_alarms(tmp_path):
    """str.replace and the format test are case-sensitive, so 'PDB' is safe."""
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    outdir = tmp_path / "PDB" / "staged"
    assert stage_boltz_for_ipsae(cif, pae, plddt, confidence, "d1", outdir).exists()


def test_plddt_on_0_100_scale_is_rejected(tmp_path):
    """ipsae.py multiplies Boltz pLDDT by 100; pre-scaled input collapses pDockQ."""
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="rescales"):
        stage_boltz_for_ipsae(
            cif, pae, plddt * 100.0, confidence, "d1", tmp_path / "staged"
        )


def test_confidence_without_pair_chains_iptm_is_rejected(tmp_path):
    """ipsae.py's own guard for this is overwritten, so it dies with a bare KeyError."""
    cif, pae, plddt, _ = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="pair_chains_iptm"):
        stage_boltz_for_ipsae(
            cif, pae, plddt, {"iptm": 0.7}, "d1", tmp_path / "staged"
        )


def test_scalar_interaction_matrix_is_rejected(tmp_path):
    """BoltzGen's fold_out_npz interaction_pae is a scalar, not a matrix."""
    cif, _, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="square token x token"):
        stage_boltz_for_ipsae(
            cif, np.asarray(7.3), plddt, confidence, "d1", tmp_path / "staged"
        )


def test_plddt_length_mismatch_is_rejected(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="tokens but pae is"):
        stage_boltz_for_ipsae(
            cif, pae, plddt[:-1], confidence, "d1", tmp_path / "staged"
        )


def test_bare_npy_matrix_is_accepted_and_rewrapped(tmp_path):
    """A bare pae.npy fails inside ipsae.py twice; staging converts it."""
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    npy = tmp_path / "src" / "raw.npy"
    np.save(npy, pae)
    outdir = tmp_path / "staged"
    stage_boltz_for_ipsae(cif, npy, plddt, confidence, "d1", outdir)
    assert np.allclose(np.load(outdir / "pae_d1.npz")["pae"], pae)


def test_npz_with_wrong_key_lists_the_keys_present(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    npz = tmp_path / "src" / "scores.npz"
    np.savez(npz, pae_matrix=pae)
    with pytest.raises(IpsaeStagingError, match="pae_matrix"):
        stage_boltz_for_ipsae(cif, npz, plddt, confidence, "d1", tmp_path / "staged")


def test_non_mmcif_structure_is_rejected_for_the_boltz_path(tmp_path):
    _, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    pdb = tmp_path / "src" / "pred.pdb"
    pdb.write_text("END\n")
    with pytest.raises(IpsaeStagingError, match="mmCIF"):
        stage_boltz_for_ipsae(pdb, pae, plddt, confidence, "d1", tmp_path / "staged")


def test_stem_with_path_separator_is_rejected(tmp_path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    with pytest.raises(IpsaeStagingError, match="bare filename"):
        stage_boltz_for_ipsae(cif, pae, plddt, confidence, "sub/d1", tmp_path / "staged")


# --- running -----------------------------------------------------------------


def test_expected_txt_name_zero_pads_truncated_cutoffs(tmp_path):
    cif = tmp_path / "design0001.cif"
    assert expected_ipsae_txt(cif, 10.0, 10.0).name == "design0001_10_10.txt"
    assert expected_ipsae_txt(cif, 5, 8).name == "design0001_05_08.txt"


def test_fractional_cutoff_is_rejected_not_truncated(tmp_path):
    cif = tmp_path / "design0001.cif"
    with pytest.raises(IpsaeStagingError, match="int\\(\\)"):
        expected_ipsae_txt(cif, 10.5, 10.0)


def fake_ipsae(tmp_path: Path, body: str) -> Path:
    """A stand-in for ipsae.py; the real one cannot run on macOS inputs here."""
    script = tmp_path / "fake_ipsae.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "pae_file, structure, pae_cutoff, dist_cutoff = argv\n"
        "Path(structure).parent.joinpath('argv.txt').write_text(repr(argv))\n"
        f"{body}\n"
        "sys.exit(0)\n"
    )
    return script


def staged_run_inputs(tmp_path: Path):
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    outdir = tmp_path / "staged"
    staged = stage_boltz_for_ipsae(cif, pae, plddt, confidence, "design0001", outdir)
    return staged, outdir / "pae_design0001.npz"


def test_run_ipsae_returns_the_parsed_txt(tmp_path):
    staged, pae_npz = staged_run_inputs(tmp_path)
    content = worked_example(tmp_path / "template.txt").read_text()
    script = fake_ipsae(
        tmp_path,
        "stem = Path(structure).stem\n"
        "out = Path(structure).parent / f'{stem}_{int(pae_cutoff):02d}"
        "_{int(dist_cutoff):02d}.txt'\n"
        f"out.write_text({content!r})\n",
    )

    txt = run_ipsae(script, pae_npz, staged, 10.0, 10.0)

    assert txt == staged.parent / "design0001_10_10.txt"
    assert parse_ipsae_txt(txt, "A", "B").ipsae_min == pytest.approx(0.448952)
    # Cutoffs reach ipsae.py as integer strings. Not because it requires that
    # -- it parses them with float() -- but because it int()-truncates them
    # into the output filename, so only an integer makes the filename this
    # module predicts unambiguous.
    argv = ast.literal_eval((staged.parent / "argv.txt").read_text())
    assert argv[2:] == ["10", "10"]


def test_run_ipsae_detects_silent_failure(tmp_path):
    """ipsae.py exits 0 and prints nothing even when it wrote no output."""
    staged, pae_npz = staged_run_inputs(tmp_path)
    script = fake_ipsae(tmp_path, "pass")

    with pytest.raises(IpsaeRunError, match="did not write design0001_10_10.txt"):
        run_ipsae(script, pae_npz, staged)


def test_run_ipsae_detects_unparseable_output(tmp_path):
    staged, pae_npz = staged_run_inputs(tmp_path)
    script = fake_ipsae(
        tmp_path,
        "stem = Path(structure).stem\n"
        "out = Path(structure).parent / f'{stem}_{int(pae_cutoff):02d}"
        "_{int(dist_cutoff):02d}.txt'\n"
        "out.write_text('')\n",
    )
    with pytest.raises(IpsaeRunError, match="does not parse"):
        run_ipsae(script, pae_npz, staged)


def test_run_ipsae_does_not_accept_a_stale_txt_as_this_runs_result(tmp_path):
    """The output name depends only on the stem and cutoffs, so it collides.

    ipsae.py signals failure by writing nothing, so a .txt left by an earlier
    run would otherwise be parsed and reported as a fresh, passing score.
    """
    staged, pae_npz = staged_run_inputs(tmp_path)
    stale = staged.parent / "design0001_10_10.txt"
    write_fixture(
        stale,
        [[
            row("A", "B", "asym", 0.950000),
            row("B", "A", "asym", 0.970000),
            row("B", "A", "max", 0.970000),
        ]],
    )
    stale_byres = staged.parent / "design0001_10_10_byres.txt"
    stale_byres.write_text("stale\n")
    script = fake_ipsae(tmp_path, "pass")

    with pytest.raises(IpsaeRunError, match="did not write design0001_10_10.txt"):
        run_ipsae(script, pae_npz, staged)

    assert not stale.exists()
    assert not stale_byres.exists()


def test_run_ipsae_still_succeeds_when_overwriting_a_previous_run(tmp_path):
    """Clearing the stale output must not break the normal re-run path."""
    staged, pae_npz = staged_run_inputs(tmp_path)
    (staged.parent / "design0001_10_10.txt").write_text("stale garbage\n")
    content = worked_example(tmp_path / "template.txt").read_text()
    script = fake_ipsae(
        tmp_path,
        "stem = Path(structure).stem\n"
        "out = Path(structure).parent / f'{stem}_{int(pae_cutoff):02d}"
        "_{int(dist_cutoff):02d}.txt'\n"
        f"out.write_text({content!r})\n",
    )

    txt = run_ipsae(script, pae_npz, staged, 10.0, 10.0)
    assert parse_ipsae_txt(txt, "A", "B").ipsae_min == pytest.approx(0.448952)


def test_run_ipsae_missing_script_raises(tmp_path):
    staged, pae_npz = staged_run_inputs(tmp_path)
    with pytest.raises(IpsaeRunError, match="ipsae.py not found"):
        run_ipsae(tmp_path / "absent.py", pae_npz, staged)


# --- prediction bundles ----------------------------------------------------
#
# ipSAE is a pure function of the error matrix, the pLDDT, the confidence JSON
# and the two cutoffs. The scoring stage used to delete the first three with
# the Boltz working directory, which made every later cutoff question cost a
# GPU re-fold. These cover the round trip that replaces that.


def test_prediction_bundle_round_trips(tmp_path):
    _, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    blob = write_prediction_bundle(pae, plddt, confidence)

    got_pae, got_plddt, got_conf = read_prediction_bundle(blob)

    assert np.array_equal(got_pae, pae)
    assert np.array_equal(got_plddt, plddt)
    assert got_conf == confidence


def test_prediction_bundle_round_trips_through_a_file(tmp_path):
    _, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    path = tmp_path / "d0.npz"
    path.write_bytes(write_prediction_bundle(pae, plddt, confidence))

    got_pae, got_plddt, got_conf = read_prediction_bundle(path)

    assert np.array_equal(got_pae, pae)
    assert np.array_equal(got_plddt, plddt)
    assert got_conf == confidence


def test_prediction_bundle_needs_no_pickle(tmp_path):
    """The confidence JSON travels as a unicode array, not a pickled dict.

    np.load defaults to allow_pickle=False, and a bundle that needed pickling
    would be a bundle that cannot be read back safely from disk.
    """
    _, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    path = tmp_path / "d0.npz"
    path.write_bytes(write_prediction_bundle(pae, plddt, confidence))

    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == ["confidence_json", "pae", "plddt"]


def test_bundle_restages_into_the_layout_ipsae_requires(tmp_path):
    """A kept bundle is enough to re-run ipsae.py; nothing else is needed."""
    cif, pae, plddt, confidence = make_boltz_inputs(tmp_path)
    blob = write_prediction_bundle(pae, plddt, confidence)

    got_pae, got_plddt, got_conf = read_prediction_bundle(blob)
    staged = stage_boltz_for_ipsae(
        cif, got_pae, got_plddt, got_conf, "redo0001", tmp_path / "again"
    )

    assert staged.exists()
    assert np.allclose(np.load(tmp_path / "again" / "pae_redo0001.npz")["pae"], pae)


def test_bundle_missing_an_array_lists_what_is_there(tmp_path):
    path = tmp_path / "d0.npz"
    np.savez(path, pae=np.zeros((4, 4)))

    with pytest.raises(IpsaeStagingError, match=r"missing \['plddt', 'confidence_json'\]"):
        read_prediction_bundle(path)


def test_missing_bundle_file_raises(tmp_path):
    with pytest.raises(IpsaeStagingError, match="prediction bundle not found"):
        read_prediction_bundle(tmp_path / "nope.npz")
