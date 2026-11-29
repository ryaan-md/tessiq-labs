"""Tests for the campaign config's `scoring` block.

The two fields here are the two places this pipeline diverged from the
competition organisers' own published scoring pipeline in a way that changes
the number they rank entrants on, so the loader is strict: it rejects a cutoff
that would be silently truncated, and an alignment that is not an alignment.

Everything runs with no network and no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import (  # noqa: E402
    ConfigError,
    ScoringSpec,
    load_config,
    read_a3m_query,
    scoring_to_dict,
)

PDL1 = "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQ"


def write_config(tmp_path: Path, scoring: dict | None, **extra) -> Path:
    """A minimal valid campaign YAML, pointing at a structure already in the repo."""
    body = {
        "name": "t",
        "target": {
            "structure": "targets/structures/pdl1.pdb",
            "chain": "A",
            "numbering": "author",
        },
        "hotspots": [56],
        "binders": [{"format": "miniprotein", "n_designs": 1}],
        **extra,
    }
    if scoring is not None:
        body["scoring"] = scoring
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(body))
    return path


def a3m(tmp_path: Path, query: str = PDL1, name: str = "101", extra: str = "") -> Path:
    path = tmp_path / "target.a3m"
    path.write_text(f">{name}\n{query}\n{extra}")
    return path


# --- defaults --------------------------------------------------------------


def test_defaults_match_the_organisers_published_invocation():
    """15/15 are the organisers' notebook defaults; 10 was this repo's old
    hard-coded value and is no longer what an unconfigured campaign uses."""
    spec = ScoringSpec()
    assert spec.pae_cutoff == 15.0
    assert spec.dist_cutoff == 15.0
    assert spec.target_msa is None


def test_a_config_without_a_scoring_block_gets_the_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, None))
    assert cfg.scoring == ScoringSpec()


def test_the_shipped_demo_campaign_pins_the_cutoffs_explicitly():
    """The cutoff changes the score, so the campaign file should state it
    rather than inherit it silently."""
    raw = yaml.safe_load((REPO_ROOT / "targets" / "pdl1.yaml").read_text())
    assert raw["scoring"]["pae_cutoff"] == 15
    assert raw["scoring"]["dist_cutoff"] == 15


# --- cutoffs ---------------------------------------------------------------


def test_cutoffs_are_read_from_the_config(tmp_path):
    cfg = load_config(
        write_config(tmp_path, {"pae_cutoff": 10, "dist_cutoff": 10})
    )
    assert cfg.scoring.pae_cutoff == 10.0
    assert cfg.scoring.dist_cutoff == 10.0


def test_the_old_hard_coded_value_is_still_reachable(tmp_path):
    """Changing the default must not take 10 away: it is the value every
    pre-existing scored record in this project was produced at."""
    cfg = load_config(write_config(tmp_path, {"pae_cutoff": 10}))
    assert cfg.scoring.pae_cutoff == 10.0
    assert cfg.scoring.dist_cutoff == 15.0


@pytest.mark.parametrize("field", ["pae_cutoff", "dist_cutoff"])
def test_fractional_cutoff_is_rejected(tmp_path, field):
    """ipsae.py parses the cutoff with float() but int()-truncates it into the
    output filename, so 15.5 would score differently from 15 while leaving the
    same trace on disk."""
    with pytest.raises(ConfigError, match="not a whole number"):
        load_config(write_config(tmp_path, {field: 15.5}))


@pytest.mark.parametrize("value", [0, -5, 100, 1000])
def test_cutoff_outside_the_two_digit_field_is_rejected(tmp_path, value):
    with pytest.raises(ConfigError, match="between 1 and 99"):
        load_config(write_config(tmp_path, {"pae_cutoff": value}))


def test_non_numeric_cutoff_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(write_config(tmp_path, {"pae_cutoff": "fifteen"}))


def test_boolean_cutoff_is_rejected(tmp_path):
    """bool is an int in Python; True would otherwise load as a cutoff of 1."""
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(write_config(tmp_path, {"pae_cutoff": True}))


def test_unknown_scoring_key_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"unknown scoring key\(s\) \['pae_cuttoff'\]"):
        load_config(write_config(tmp_path, {"pae_cuttoff": 15}))


def test_scoring_must_be_a_mapping(tmp_path):
    with pytest.raises(ConfigError, match="'scoring' must be a mapping"):
        load_config(write_config(tmp_path, ["pae_cutoff"]))


# --- target MSA ------------------------------------------------------------


def test_target_msa_is_resolved_and_read(tmp_path):
    msa = a3m(tmp_path)
    cfg = load_config(write_config(tmp_path, {"target_msa": str(msa)}))
    assert cfg.scoring.target_msa == msa


def test_missing_target_msa_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="target_msa not found"):
        load_config(write_config(tmp_path, {"target_msa": str(tmp_path / "no.a3m")}))


def test_target_msa_that_is_not_an_a3m_is_rejected(tmp_path):
    path = tmp_path / "target.a3m"
    path.write_text("AFTVTVPKDLYVV\n")
    with pytest.raises(ConfigError, match="not an a3m"):
        load_config(write_config(tmp_path, {"target_msa": str(path)}))


def test_empty_target_msa_is_rejected(tmp_path):
    path = tmp_path / "target.a3m"
    path.write_text(">101\n")
    with pytest.raises(ConfigError, match="no sequence"):
        load_config(write_config(tmp_path, {"target_msa": str(path)}))


def test_target_msa_with_non_residue_characters_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="non-residue characters"):
        load_config(write_config(tmp_path, {"target_msa": str(a3m(tmp_path, "AFT*VV1"))}))


@pytest.mark.parametrize("value", ["", "   ", 7, []])
def test_non_path_target_msa_is_rejected(tmp_path, value):
    with pytest.raises(ConfigError, match="must be a path to an a3m file"):
        load_config(write_config(tmp_path, {"target_msa": value}))


def test_explicit_null_target_msa_means_single_sequence_mode(tmp_path):
    cfg = load_config(write_config(tmp_path, {"target_msa": None}))
    assert cfg.scoring.target_msa is None


# --- read_a3m_query --------------------------------------------------------


def test_read_a3m_query_returns_the_first_record(tmp_path):
    path = a3m(tmp_path, extra=">UniRef100_X\tmeta\nAFTITAPKDLYVVEYGSNMTIECKFPV\n")
    assert read_a3m_query(path) == ("101", PDL1)


def test_read_a3m_query_skips_a_colabfold_cardinality_header(tmp_path):
    path = tmp_path / "t.a3m"
    path.write_text(f"#115\t1\n>101\n{PDL1}\n")
    assert read_a3m_query(path) == ("101", PDL1)


def test_read_a3m_query_joins_wrapped_lines_and_drops_gaps(tmp_path):
    path = tmp_path / "t.a3m"
    path.write_text(">q\nAFTV-TVP\nKDLY\n>other\nAAAA\n")
    assert read_a3m_query(path) == ("q", "AFTVTVPKDLY")


def test_read_a3m_query_rejects_sequence_before_the_first_header(tmp_path):
    path = tmp_path / "t.a3m"
    path.write_text("AFTVTVP\n>101\nAFTVTVP\n")
    with pytest.raises(ConfigError, match="before the first '>' header"):
        read_a3m_query(path)


# --- serialisation ---------------------------------------------------------


def test_scoring_round_trips_through_yaml(tmp_path):
    msa = a3m(tmp_path)
    original = load_config(
        write_config(tmp_path, {"pae_cutoff": 12, "dist_cutoff": 13, "target_msa": str(msa)})
    )

    again = tmp_path / "again.yaml"
    again.write_text(original.to_yaml())
    reloaded = load_config(again)

    assert reloaded.scoring == original.scoring


def test_scoring_to_dict_emits_a_yaml_safe_path(tmp_path):
    """target_msa is a Path, which yaml.safe_dump refuses outright."""
    spec = ScoringSpec(target_msa=a3m(tmp_path))
    assert yaml.safe_dump(scoring_to_dict(spec))
    assert scoring_to_dict(ScoringSpec())["target_msa"] is None


# --- the committed alignment for the demo campaign -------------------------


def test_the_shipped_demo_campaign_points_at_a_real_alignment():
    """Omitting the target MSA measurably under-scores every design (median
    ipsae_min 0.429 without it against 0.791 with it, on 28 real designs), so
    the demo campaign ships one and it has to still be there."""
    cfg = load_config(REPO_ROOT / "targets" / "pdl1.yaml")
    assert cfg.scoring.target_msa is not None
    assert cfg.scoring.target_msa.exists()


def test_the_shipped_alignment_describes_the_shipped_target():
    """The silent failure this guards: Boltz accepts an alignment of any
    protein, folds happily, and every score comes from the wrong homologs."""
    sys.path.insert(0, str(REPO_ROOT / "pipeline"))
    import validate_target as vt  # noqa: PLC0415

    cfg = load_config(REPO_ROOT / "targets" / "pdl1.yaml")
    report = vt.validate(cfg)
    assert report.ok, "the demo target itself no longer validates"

    name, query = read_a3m_query(cfg.scoring.target_msa)
    assert query == report.sequence.upper(), (
        f"targets/msa/*.a3m query record {name!r} is not chain {cfg.chain} "
        f"of the configured structure"
    )
