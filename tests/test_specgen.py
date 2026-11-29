"""Tests for pipeline/specgen.py.

Every documented upstream trap from docs/TOOL_FACTS.md section 2 that this
module defends against has a test here: author-vs-sequential numbering, the
key whitelist, one-based indices, scFv not existing, and `path:` resolving
relative to the YAML file rather than the CWD.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import specgen  # noqa: E402
from config import BinderSpec, load_config  # noqa: E402
from specgen import (  # noqa: E402
    SpecError,
    boltzgen_protocol,
    build_spec,
    scaffold_specs,
    write_specs,
)
from validate_target import validate  # noqa: E402

PDL1 = REPO_ROOT / "targets" / "pdl1.yaml"

# From docs/TOOL_FACTS.md section 2 and validate_target: PD-L1 author numbers
# 56/113/122/123/124 convert to BoltzGen one-based 39/96/105/106/107.
EXPECTED_SELECTOR = "39,96,105..107"
AUTHOR_NUMBERS = ("56", "113", "122", "123", "124")


@pytest.fixture(scope="module")
def cfg():
    return load_config(PDL1)


@pytest.fixture(scope="module")
def report(cfg):
    rep = validate(cfg)
    assert rep.ok, rep.errors
    return rep


@pytest.fixture(scope="module")
def specs(cfg, report, tmp_path_factory):
    outdir = tmp_path_factory.mktemp("specs")
    return write_specs(cfg, report, outdir)


def _spec_of(specs, fmt):
    (match,) = [s for s in specs if s.format == fmt]
    return match


def _load(spec_file):
    return yaml.safe_load(spec_file.path.read_text())


def test_protocol_mapping():
    assert boltzgen_protocol("miniprotein") == "protein-anything"
    assert boltzgen_protocol("peptide") == "peptide-anything"
    assert boltzgen_protocol("nanobody") == "nanobody-anything"


def test_scfv_raises_and_explains():
    with pytest.raises(SpecError) as excinfo:
        boltzgen_protocol("scfv")
    message = str(excinfo.value)
    assert "scfv" in message
    assert "Mosaic" in message and "BoltzGen" in message


def test_unknown_format_raises():
    with pytest.raises(SpecError, match="no BoltzGen protocol"):
        boltzgen_protocol("fab")


def test_validation_selector_is_converted(report):
    assert report.boltzgen_binding == EXPECTED_SELECTOR


def test_miniprotein_spec_carries_converted_selector(specs):
    text = _spec_of(specs, "miniprotein").path.read_text()
    assert f"binding: {EXPECTED_SELECTOR}" in text


def test_spec_contains_no_author_numbers(specs):
    """The whole point: author numbering must not reach the YAML."""
    for spec_file in specs:
        chain = _load(spec_file)["entities"]
        binding = [
            e["file"]["binding_types"][0]["chain"]["binding"]
            for e in chain
            if "file" in e and "binding_types" in e["file"]
        ]
        assert binding == [EXPECTED_SELECTOR]
        for author in AUTHOR_NUMBERS:
            assert author not in binding[0], (
                f"{spec_file.format}: author number {author} leaked into the "
                f"selector {binding[0]!r}"
            )


def test_all_keys_whitelisted(specs):
    allowed_top = specgen.TOP_LEVEL_KEYS
    for spec_file in specs:
        spec = _load(spec_file)
        assert set(spec) <= allowed_top, set(spec) - allowed_top
        for entity in spec["entities"]:
            (kind, body), = entity.items()
            assert kind in specgen.ENTITY_KINDS
            allowed = (
                specgen.PROTEIN_KEYS if kind == "protein" else specgen.FILE_KEYS
            )
            assert set(body) <= allowed, set(body) - allowed
            for inc in body.get("include", []):
                assert set(inc) == {"chain"}
                assert set(inc["chain"]) <= specgen.INCLUDE_CHAIN_KEYS
            for bt in body.get("binding_types", []):
                assert set(bt) == {"chain"}
                assert set(bt["chain"]) <= specgen.BINDING_CHAIN_KEYS
        # safety-net: the module's own assertion must agree
        specgen._assert_whitelisted(spec)


def test_offending_key_is_named_in_the_error():
    with pytest.raises(SpecError, match="num_designs"):
        specgen._assert_whitelisted({"entities": [], "num_designs": 10})
    with pytest.raises(SpecError, match="hotspots"):
        specgen._assert_whitelisted(
            {"entities": [{"file": {"path": "x.pdb", "hotspots": "1"}}]}
        )


def test_miniprotein_entities(cfg, specs):
    spec = _load(_spec_of(specs, "miniprotein"))
    designed, target = spec["entities"]
    assert designed["protein"]["sequence"] == "55..85"
    assert designed["protein"]["id"] != cfg.chain
    assert "cyclic" not in designed["protein"]
    assert target["file"]["include"] == [{"chain": {"id": cfg.chain}}]
    # structure_groups belongs INSIDE the file entity. schema.py:1926 reads it
    # as file.get("structure_groups"); because the key is on BoltzGen's global
    # whitelist, a top-level copy raises no error and is silently ignored.
    assert target["file"]["structure_groups"] == "all"
    assert "structure_groups" not in spec


def test_peptide_is_linear_by_default(specs):
    spec = _load(_spec_of(specs, "peptide"))
    designed = spec["entities"][0]["protein"]
    assert "cyclic" not in designed
    assert designed["sequence"] == "14..28"


def test_peptide_cyclic_only_when_requested(cfg):
    class CyclicPeptide(BinderSpec):
        cyclic = True

    binder = CyclicPeptide(
        format="peptide", length_min=12, length_max=20, n_designs=1
    )
    spec = build_spec(cfg, binder, "39,96", "pdl1.pdb")
    assert spec["entities"][0]["protein"]["cyclic"] is True


def test_secondary_structure_carried_through(cfg):
    ss = "H" * 60
    binder = BinderSpec(
        format="miniprotein",
        length_min=55,
        length_max=85,
        n_designs=1,
        secondary_structure=ss,
    )
    spec = build_spec(cfg, binder, EXPECTED_SELECTOR, "pdl1.pdb")
    assert spec["entities"][0]["protein"]["secondary_structure"] == ss


def test_nanobody_rejects_secondary_structure(cfg):
    binder = BinderSpec(
        format="nanobody",
        length_min=115,
        length_max=130,
        n_designs=1,
        secondary_structure="H" * 120,
    )
    with pytest.raises(SpecError, match="secondary_structure"):
        build_spec(cfg, binder, EXPECTED_SELECTOR, "pdl1.pdb")


def test_seven_vendored_scaffolds():
    paths = scaffold_specs()
    assert len(paths) == 7
    assert [p.name for p in paths] == sorted(p.name for p in paths)


def test_nanobody_spec_lists_scaffold_yamls(cfg, specs):
    spec = _load(_spec_of(specs, "nanobody"))
    target, scaffold = spec["entities"]
    assert "binding_types" in target["file"]
    paths = scaffold["file"]["path"]
    assert isinstance(paths, list) and len(paths) == 7
    assert all(p.endswith(".yaml") for p in paths)
    assert all(Path(p).name == p for p in paths)
    # Scaffolds declare their own visibility groups, so only the target entity
    # carries one, and never the top level.
    assert "structure_groups" not in spec
    assert "structure_groups" not in scaffold["file"]
    assert target["file"]["structure_groups"] == "all"


def test_referenced_files_resolve_relative_to_the_yaml(specs):
    """TOOL_FACTS: `path:` is resolved relative to the YAML, not the CWD."""
    for spec_file in specs:
        spec = _load(spec_file)
        spec_dir = spec_file.path.parent
        for entity in spec["entities"]:
            body = next(iter(entity.values()))
            ref = body.get("path")
            if ref is None:
                continue
            for name in [ref] if isinstance(ref, str) else ref:
                assert Path(name).name == name, f"{name} is not a bare basename"
                resolved = spec_dir / name
                assert resolved.is_file(), f"{resolved} missing"


def test_scaffold_cifs_resolve_next_to_their_yaml(specs):
    """Each scaffold YAML references its .cif by bare basename."""
    spec_file = _spec_of(specs, "nanobody")
    spec_dir = spec_file.path.parent
    for name in _load(spec_file)["entities"][1]["file"]["path"]:
        scaffold = spec_dir / name
        cif = yaml.safe_load(scaffold.read_text())["path"]
        assert Path(cif).name == cif
        assert (scaffold.parent / cif).is_file(), f"{cif} missing beside {scaffold}"


def test_spec_files_metadata(cfg, specs):
    by_format = {s.format: s for s in specs}
    assert set(by_format) == {b.format for b in cfg.binders if b.n_designs}
    for binder in cfg.binders:
        if not binder.n_designs:
            continue
        s = by_format[binder.format]
        assert s.n_designs == binder.n_designs
        assert s.protocol == boltzgen_protocol(binder.format)
        assert s.binding_selector == EXPECTED_SELECTOR
        assert s.path.name == f"{cfg.name}_{binder.format}.yaml"


def test_structure_name_must_be_bare_basename(cfg):
    binder = cfg.binders[0]
    with pytest.raises(SpecError, match="bare basename"):
        build_spec(cfg, binder, EXPECTED_SELECTOR, "targets/structures/pdl1.pdb")


def test_zero_index_rejected(cfg):
    with pytest.raises(SpecError, match="one-based"):
        build_spec(cfg, cfg.binders[0], "0,5..7", "pdl1.pdb")


def test_malformed_selector_rejected(cfg):
    with pytest.raises(SpecError, match="range syntax"):
        build_spec(cfg, cfg.binders[0], "Y123", "pdl1.pdb")


def test_inverted_range_rejected(cfg):
    with pytest.raises(SpecError, match="inverted range"):
        build_spec(cfg, cfg.binders[0], "107..105", "pdl1.pdb")


def test_author_numbering_caught_by_write_specs(cfg, report, tmp_path):
    """An out-of-range index is the loudest symptom of author numbering."""
    bad = replace(report, boltzgen_binding=f"{report.n_residues + 1}")
    with pytest.raises(SpecError, match="author numbering"):
        write_specs(cfg, bad, tmp_path)


def test_failed_validation_blocks_writing(cfg, report, tmp_path):
    broken = replace(report, ok=False, errors=["hotspot Y123 is buried"])
    with pytest.raises(SpecError, match="validation failed"):
        write_specs(cfg, broken, tmp_path)


def test_empty_selector_blocks_writing(cfg, report, tmp_path):
    empty = replace(report, boltzgen_binding="")
    with pytest.raises(SpecError, match="empty 'binding' selector"):
        write_specs(cfg, empty, tmp_path)


def test_scfv_binder_blocks_the_whole_run(cfg, report, tmp_path):
    with_scfv = replace(
        cfg,
        binders=[
            *cfg.binders,
            BinderSpec(
                format="scfv", length_min=235, length_max=250, n_designs=10
            ),
        ],
    )
    with pytest.raises(SpecError, match="scfv"):
        write_specs(with_scfv, report, tmp_path)


def test_zero_design_formats_are_skipped(cfg, report, tmp_path):
    only_peptide = replace(
        cfg,
        binders=[
            replace(b, n_designs=0 if b.format != "peptide" else b.n_designs)
            for b in cfg.binders
        ],
    )
    written = write_specs(only_peptide, report, tmp_path)
    assert [s.format for s in written] == ["peptide"]


def test_all_zero_designs_raises(cfg, report, tmp_path):
    none = replace(cfg, binders=[replace(b, n_designs=0) for b in cfg.binders])
    with pytest.raises(SpecError, match="no specs to write"):
        write_specs(none, report, tmp_path)
