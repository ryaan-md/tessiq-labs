"""Tests for `run.py init`: one command from a PDB identifier (+ a partner
chain or known residues) to a written, validated campaign config.

`fetch_structure.fetch_structure` is monkeypatched to return the real,
committed `targets/structures/4zqk_reference_complex.cif` fixture --
no network access happens in this file. `run.REPO` and `config.REPO_ROOT`
are monkeypatched to an isolated tmp directory so generated structures and
campaign files never land inside the real repo tree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
import run  # noqa: E402

REAL_CIF = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"


@pytest.fixture
def isolated_repo(tmp_path, monkeypatch):
    """Redirect every repo-relative path resolution (run.py's and
    config.py's) into tmp_path, and make fetch_structure.fetch_structure
    return the real demo fixture regardless of the id asked for."""
    monkeypatch.setattr(run, "REPO", tmp_path)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run.fs, "fetch_structure", lambda pdb_id, **kw: REAL_CIF)
    return tmp_path


def _parse(*argv: str):
    return run._build_parser().parse_args(list(argv))


def test_parser_accepts_existing_stages_unchanged():
    args = _parse("validate", "targets/pdl1.yaml")
    assert args.stage == "validate"
    assert args.config == Path("targets/pdl1.yaml")


def test_init_from_partner_chain_reproduces_the_demo_hotspots(isolated_repo, capsys):
    output = isolated_repo / "campaign.yaml"
    args = _parse(
        "init", str(output),
        "--pdb", "4zqk", "--chain", "A", "--partner-chain", "B",
    )
    rc = run.cmd_init(args)
    out = capsys.readouterr().out

    assert rc == 0
    assert output.exists()
    body = yaml.safe_load(output.read_text())
    assert sorted(body["hotspots"]) == [56, 113, 122, 123, 124]
    assert body["target"]["numbering"] == "author"
    assert body["target"]["chain"] == "A"
    assert "Q66" in out  # the dropped residue shows up in the printed evidence


def test_init_extracts_single_chain_structure(isolated_repo):
    from Bio.PDB import MMCIFParser

    output = isolated_repo / "campaign.yaml"
    args = _parse("init", str(output), "--pdb", "4zqk", "--chain", "A", "--partner-chain", "B")
    run.cmd_init(args)

    body = yaml.safe_load(output.read_text())
    structure_path = isolated_repo / body["target"]["structure"]
    assert structure_path.exists()
    model = next(iter(MMCIFParser(QUIET=True).get_structure("x", str(structure_path))))
    assert [c.id for c in model] == ["A"]  # partner chain B must not be present


def test_init_with_direct_hotspots_skips_contact_computation(isolated_repo):
    output = isolated_repo / "campaign.yaml"
    args = _parse(
        "init", str(output),
        "--pdb", "4zqk", "--chain", "A", "--hotspots", "56,113,122,123,124",
    )
    rc = run.cmd_init(args)
    body = yaml.safe_load(output.read_text())
    assert rc == 0
    assert sorted(body["hotspots"]) == [56, 113, 122, 123, 124]


def test_init_requires_hotspots_or_partner_chain(isolated_repo, capsys):
    output = isolated_repo / "campaign.yaml"
    args = _parse("init", str(output), "--pdb", "4zqk", "--chain", "A")
    rc = run.cmd_init(args)
    assert rc != 0
    assert not output.exists()
    assert "either --hotspots" in capsys.readouterr().err


def test_init_rejects_malformed_hotspots(isolated_repo, capsys):
    output = isolated_repo / "campaign.yaml"
    args = _parse(
        "init", str(output), "--pdb", "4zqk", "--chain", "A", "--hotspots", "Y123,124",
    )
    rc = run.cmd_init(args)
    assert rc == 2
    assert not output.exists()
    assert "comma-separated integers" in capsys.readouterr().err


def test_init_numbering_is_forced_to_author_with_partner_chain(isolated_repo, capsys):
    output = isolated_repo / "campaign.yaml"
    args = _parse(
        "init", str(output),
        "--pdb", "4zqk", "--chain", "A", "--partner-chain", "B",
        "--numbering", "sequential",
    )
    run.cmd_init(args)
    body = yaml.safe_load(output.read_text())
    assert body["target"]["numbering"] == "author"
    assert "ignored" in capsys.readouterr().err


def test_init_writes_a_validated_and_readable_config(isolated_repo):
    """The whole point: one command produces a config `validate` accepts."""
    output = isolated_repo / "campaign.yaml"
    args = _parse("init", str(output), "--pdb", "4zqk", "--chain", "A", "--partner-chain", "B")
    rc = run.cmd_init(args)
    assert rc == 0

    cfg = config.load_config(output)
    report = run.vt.validate(cfg)
    assert report.ok, report.errors
