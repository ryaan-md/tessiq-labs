"""Tests for modal/app_mosaic.py, all runnable on macOS without a GPU.

The module under test is loaded by file path: the repo has a directory called
`modal/`, and importing it as a package would shadow the real `modal` client
that app_mosaic imports.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import STANDARD_AA, FilterSpec  # noqa: E402
from validate_target import ValidationReport  # noqa: E402


def _load_module():
    path = REPO_ROOT / "modal" / "app_mosaic.py"
    spec = importlib.util.spec_from_file_location("tessiq_app_mosaic", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules, so the
    # module has to be registered before its body runs.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


am = _load_module()


# --- module hygiene --------------------------------------------------------


def test_no_heavy_imports_at_module_scope():
    """Mosaic/jax/torch cannot be installed on the macOS driver host."""
    for forbidden in ("jax", "jaxlib", "torch", "mosaic", "gemmi", "equinox"):
        assert forbidden not in sys.modules, f"{forbidden} imported at module scope"


def test_app_name():
    assert am.app.name == "tessiq-mosaic"


def test_python_is_pinned_to_312():
    assert am.PYTHON_VERSION == "3.12"
    assert "(3, 12)" in am.PYTHON_PIN_ASSERT_CMD
    assert am.PYTHON_PIN_ASSERT_CMD in _image_commands()


def test_image_is_cuda12_devel():
    assert "cuda:12" in am.CUDA_TAG
    assert "devel" in am.CUDA_TAG


def test_mosaic_install_uses_its_own_group_and_extras():
    assert "uv sync --group jax-cuda --all-extras" in am.MOSAIC_SYNC_CMD
    # uv would otherwise install into /opt/mosaic/.venv, which Modal's
    # interpreter never sees.
    assert "UV_PROJECT_ENVIRONMENT" in am.MOSAIC_SYNC_CMD
    assert am.MOSAIC_SYNC_CMD in _image_commands()


def test_mosaic_commit_is_pinned():
    assert am.MOSAIC_COMMIT
    assert f"git checkout {am.MOSAIC_COMMIT}" in _image_commands()


def test_env_wiring():
    assert am.IMAGE_ENV["MOSAIC_CACHE_DIR"] == "/cache/mosaic"
    assert am.IMAGE_ENV["HF_HOME"] == "/cache/hf"
    assert am.IMAGE_ENV["HF_HUB_CACHE"].startswith(am.CACHE_MOUNT)
    for key, value in am.IMAGE_ENV.items():
        if key.endswith(("_DIR", "_HOME", "_CACHE")):
            assert value.startswith(am.CACHE_MOUNT + "/"), key


def test_volume_mounted_at_cache():
    assert am.CACHE_MOUNT == "/cache"
    assert am.VOLUME_NAME == "tessiq-mosaic-cache"
    for name in ("warm_weights", "generate", "refine"):
        spec = _spec(name)
        assert am.CACHE_MOUNT in spec.volumes, f"{name} has no /cache volume"


@pytest.mark.parametrize("name", ["warm_weights", "generate", "refine"])
def test_gpu_functions_request_h100(name):
    assert _spec(name).gpus == "H100"


def _spec(name):
    fn = getattr(am, name)
    spec = getattr(fn, "_spec_", None)
    if spec is None:  # modal internals moved; fail loudly rather than skip
        pytest.fail(f"cannot read the function spec for {name} from modal")
    return spec


def _image_commands() -> str:
    """The image's build steps, as the single constant they are passed from."""
    commands = am.IMAGE_BUILD_COMMANDS
    assert isinstance(commands, tuple) and commands
    return "\n".join(commands)


# --- alphabet / decoder ----------------------------------------------------


def test_tokens_cover_the_standard_alphabet():
    assert len(am.MOSAIC_TOKENS) == 20
    assert set(am.MOSAIC_TOKENS) == set(STANDARD_AA)


def test_assert_tokens_match_rejects_reordering():
    am.assert_tokens_match(am.MOSAIC_TOKENS)
    am.assert_tokens_match(list(am.MOSAIC_TOKENS))
    with pytest.raises(am.MosaicInputError, match="mistranslated"):
        am.assert_tokens_match(STANDARD_AA)  # alphabetical, not Mosaic order


def test_decode_round_trips_one_hot():
    sequence = "ARNDCQEGHILKMFPSTWYV"
    onehot = am.encode_sequence(sequence)
    assert onehot.shape == (20, 20)
    assert am.decode_sequences(onehot) == sequence


def test_decode_round_trips_a_batch():
    seqs = ["ACDEF", "WYVIL"]
    batch = np.stack([am.encode_sequence(s) for s in seqs])
    assert am.decode_sequences(batch) == seqs


def test_decode_prefers_the_argmax_not_the_first_token():
    logits = np.zeros((3, 20))
    logits[0, am.MOSAIC_TOKENS.index("W")] = 0.4
    logits[1, am.MOSAIC_TOKENS.index("G")] = 2.0
    logits[2, am.MOSAIC_TOKENS.index("P")] = 0.1
    assert am.decode_sequences(logits) == "WGP"


def test_decode_rejects_nan():
    """An all-NaN row argmaxes to token 0 and looks like a real design."""
    arr = np.full((4, 20), np.nan)
    with pytest.raises(am.MosaicInputError, match="diverged"):
        am.decode_sequences(arr)


def test_decode_rejects_transposed_and_1d():
    with pytest.raises(am.MosaicInputError, match="transposed"):
        am.decode_sequences(np.zeros((20, 7)))
    with pytest.raises(am.MosaicInputError, match="got shape"):
        am.decode_sequences(np.zeros(20))


# --- tokens_to_sequence: inverse_fold's own already-decoded indices --------


def test_tokens_to_sequence_direct_lookup():
    """inverse_fold already argmaxed internally; this is a straight index
    lookup, matching examples/boltzgen_pipeline.py's own tokens_to_str."""
    idx = [am.MOSAIC_TOKENS.index(c) for c in "ACDEFG"]
    assert am.tokens_to_sequence(idx) == "ACDEFG"


def test_tokens_to_sequence_rejects_non_1d():
    with pytest.raises(am.MosaicInputError, match="1D array"):
        am.tokens_to_sequence(np.zeros((3, 20)))


def test_tokens_to_sequence_rejects_out_of_range_index():
    with pytest.raises(am.MosaicInputError, match="out of range"):
        am.tokens_to_sequence([0, 1, len(am.MOSAIC_TOKENS)])


# --- binder_length_from_features --------------------------------------------


def test_binder_length_from_features_counts_design_mask():
    """Regression test: output.backbone_coordinates.shape[0] spans the whole
    complex (binder + target), not just the binder (handoff's known-but-
    unchecked defect, confirmed on an H100 with a 20-residue binder reading
    back as 21 against a 1-residue dummy target). design_mask is the signal
    CoordsToToken itself uses to isolate the binder's own tokens."""
    design_mask = np.array([[1, 1, 1, 0, 0]])  # batched, 2D: binder=3, target=2
    assert am.binder_length_from_features({"design_mask": design_mask}) == 3


def test_binder_length_from_features_accepts_unbatched_mask():
    design_mask = np.array([1, 1, 0, 0])
    assert am.binder_length_from_features({"design_mask": design_mask}) == 2


def test_binder_length_from_features_rejects_empty_mask():
    with pytest.raises(am.MosaicInputError, match="no designed tokens"):
        am.binder_length_from_features({"design_mask": np.array([[0, 0, 0]])})


def test_encode_rejects_non_alphabet_residues():
    with pytest.raises(am.MosaicInputError, match="not in the Mosaic alphabet"):
        am.encode_sequence("ACDXF")
    with pytest.raises(am.MosaicInputError, match="not in the Mosaic alphabet"):
        am.encode_sequence("acdef")
    with pytest.raises(am.MosaicInputError):
        am.encode_sequence("")


def test_seed_simplex_is_interior_and_round_trips():
    x = am.seed_simplex("ACDEFG")
    assert x.shape == (6, 20)
    np.testing.assert_allclose(x.sum(axis=-1), np.ones(6), atol=1e-6)
    assert (x > 0).all(), "a vertex start has no gradient room"
    assert am.decode_sequences(x) == "ACDEFG"
    with pytest.raises(am.MosaicInputError):
        am.seed_simplex("ACDEFG", weight=0.0)


# --- hotspot / epitope conversion -----------------------------------------


def test_boltzgen_indices_become_zero_based():
    assert am.epitope_idx_from_boltzgen_indices([39, 96, 105, 106, 107]) == [
        38,
        95,
        104,
        105,
        106,
    ]


def test_epitope_conversion_rejects_zero_and_negative():
    """BoltzGen is 1-based; a 0 means the caller already converted."""
    with pytest.raises(am.MosaicInputError, match="1-based"):
        am.epitope_idx_from_boltzgen_indices([0, 5])
    with pytest.raises(am.MosaicInputError, match="1-based"):
        am.epitope_idx_from_boltzgen_indices([-3])


def test_epitope_conversion_rejects_non_ints_and_duplicates():
    with pytest.raises(am.MosaicInputError, match="plain ints"):
        am.epitope_idx_from_boltzgen_indices([39.0])
    with pytest.raises(am.MosaicInputError, match="plain ints"):
        am.epitope_idx_from_boltzgen_indices(["39"])
    with pytest.raises(am.MosaicInputError, match="duplicate"):
        am.epitope_idx_from_boltzgen_indices([39, 39])
    with pytest.raises(am.MosaicInputError, match="empty"):
        am.epitope_idx_from_boltzgen_indices([])


def _report(**kw) -> ValidationReport:
    base = dict(
        ok=True,
        config_name="t",
        chain="A",
        n_residues=115,
        author_range=(18, 132),
        sequence="A" * 115,
        mosaic_epitope_idx=[38, 95, 104],
    )
    base.update(kw)
    return ValidationReport(**base)


def test_epitope_idx_taken_from_validation_report():
    assert am.epitope_idx_from_report(_report()) == [38, 95, 104]


def test_epitope_idx_refuses_a_failed_report():
    bad = _report(ok=False, errors=["hotspot Y123 is buried"])
    with pytest.raises(am.MosaicInputError, match="buried"):
        am.epitope_idx_from_report(bad)


def test_epitope_idx_refuses_an_empty_report():
    with pytest.raises(am.MosaicInputError, match="no epitope"):
        am.epitope_idx_from_report(_report(mosaic_epitope_idx=[]))


# --- loss weight table -----------------------------------------------------


def test_default_weights_are_complete_and_named():
    assert set(am.REFINEMENT_WEIGHTS) == {
        "ipsae_min",
        "iptm",
        "binder_target_contact",
        "within_binder_contact",
        "radius_of_gyration",
        "sequence_recovery",
    }
    assert am.refinement_weights() == am.REFINEMENT_WEIGHTS
    assert am.refinement_weights() is not am.REFINEMENT_WEIGHTS
    assert all(v > 0 for v in am.REFINEMENT_WEIGHTS.values())


def test_weight_override_applies():
    w = am.refinement_weights(ipsae_min=3)
    assert w["ipsae_min"] == 3.0
    assert isinstance(w["ipsae_min"], float)
    assert w["iptm"] == am.W_IPTM
    assert am.REFINEMENT_WEIGHTS["ipsae_min"] == am.W_IPSAE_MIN, "mutated the table"


def test_weight_override_rejects_unknown_key():
    with pytest.raises(am.MosaicInputError, match="unknown loss weight"):
        am.refinement_weights(ipsae=1.0)


def test_weight_override_rejects_numpy_scalars():
    """Mosaic's LossTerm.__rmul__ returns NotImplemented for these."""
    with pytest.raises(am.MosaicInputError, match="float32"):
        am.refinement_weights(iptm=np.float32(0.5))


def test_weight_override_rejects_negative():
    with pytest.raises(am.MosaicInputError, match="negative"):
        am.refinement_weights(iptm=-1.0)


def test_ranking_weights_match_upstream():
    assert (am.W_RANK_IPTM, am.W_RANK_TARGET_BINDER_IPSAE, am.W_RANK_BINDER_TARGET_IPSAE) == (
        1.0,
        0.5,
        0.5,
    )


# --- objective composition -------------------------------------------------


class _Term:
    """Stand-in for mosaic.common.LossTerm with the same scalar semantics."""

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs
        self.weight: float | None = None

    def __rmul__(self, scalar):
        if type(scalar) not in (int, float):
            return NotImplemented
        self.weight = float(scalar)
        return _Sum([self])

    def __mul__(self, other):  # pragma: no cover - must never be reached
        raise AssertionError(
            "scalar must be on the LEFT of a Mosaic loss term"
        )

    def __add__(self, other):
        return _Sum([self]) + other


class _Sum:
    def __init__(self, terms):
        self.terms = list(terms)

    def __add__(self, other):
        other_terms = other.terms if isinstance(other, _Sum) else [other]
        return _Sum(self.terms + other_terms)

    def by_name(self):
        return {t.name: t for t in self.terms}


class _StubSP:
    """Stands in for mosaic.losses.structure_prediction."""

    def __getattr__(self, name):
        def factory(**kwargs):
            return _Term(name, **kwargs)

        return factory


def _objective(**kw):
    sp = _StubSP()
    kw.setdefault("epitope_idx", [38, 95, 104])
    kw.setdefault("sequence_recovery", _Term("InverseFoldingSequenceRecovery"))
    kw.setdefault("target_radius", 12.0)
    return am.build_refinement_objective(sp, **kw)


def test_refinement_objective_contains_every_required_term():
    terms = _objective().by_name()
    assert "IPSAE_min" in terms, "the differentiable ipSAE term is the point"
    assert "IPTMLoss" in terms
    assert "BinderTargetContact" in terms
    assert "WithinBinderContact" in terms
    assert "DistogramRadiusOfGyration" in terms
    assert "InverseFoldingSequenceRecovery" in terms


def test_refinement_objective_puts_python_floats_on_the_left():
    for term in _objective().terms:
        assert term.weight is not None, f"{term.name} got no scalar"
        assert type(term.weight) is float


def test_refinement_objective_weights_match_the_table():
    terms = _objective().by_name()
    assert terms["IPSAE_min"].weight == am.W_IPSAE_MIN
    assert terms["IPTMLoss"].weight == am.W_IPTM
    assert terms["BinderTargetContact"].weight == am.W_BINDER_TARGET_CONTACT
    assert terms["InverseFoldingSequenceRecovery"].weight == am.W_SEQUENCE_RECOVERY


def test_contact_term_gets_zero_based_epitope_and_20a_cutoff():
    contact = _objective().by_name()["BinderTargetContact"]
    assert contact.kwargs["epitope_idx"] == [38, 95, 104]
    assert contact.kwargs["paratope_idx"] is None
    assert contact.kwargs["contact_distance"] == am.CONTACT_DISTANCE_A == 20.0


def test_directional_ipsae_splits_the_weight():
    terms = _objective(directional_ipsae=True).by_name()
    assert "IPSAE_min" not in terms
    assert terms["BinderTargetIPSAE"].weight == am.W_IPSAE_MIN / 2
    assert terms["TargetBinderIPSAE"].weight == am.W_IPSAE_MIN / 2


def test_zero_weight_terms_are_dropped():
    weights = am.refinement_weights(radius_of_gyration=0.0)
    terms = _objective(weights=weights).by_name()
    assert "DistogramRadiusOfGyration" not in terms


def test_refinement_objective_rejects_bad_inputs():
    with pytest.raises(am.MosaicInputError, match="epitope_idx"):
        _objective(epitope_idx=[])
    with pytest.raises(am.MosaicInputError, match="0-based"):
        _objective(epitope_idx=[-1, 5])
    with pytest.raises(am.MosaicInputError, match="target_radius"):
        _objective(target_radius=0.0)
    with pytest.raises(am.MosaicInputError, match="missing"):
        _objective(weights={"iptm": 1.0})


def test_ranking_objective_is_the_upstream_three_terms():
    terms = am.build_ranking_objective(_StubSP()).by_name()
    assert terms["IPTMLoss"].weight == 1.0
    assert terms["TargetBinderIPSAE"].weight == 0.5
    assert terms["BinderTargetIPSAE"].weight == 0.5


# --- optimizer settings ----------------------------------------------------


def test_stepsize_is_point_one_root_length():
    assert am.stage_stepsize(64) == pytest.approx(0.8)
    assert type(am.stage_stepsize(75)) is float
    assert am.stage_stepsize(100) > am.stage_stepsize(50)


def test_stepsize_rejects_nonsense_lengths():
    with pytest.raises(am.MosaicInputError):
        am.stage_stepsize(0)
    with pytest.raises(am.MosaicInputError):
        am.stage_stepsize(60.0)


def test_sharpening_pass_raises_scale_only():
    assert am.SHARPEN_SCALE > 1.0
    assert 0 < am.SHARPEN_STEPS < am.REFINE_STEPS
    assert am.REFINE_STEPS == 150


def test_expected_radius_of_gyration_is_plausible():
    assert 10.0 < am.expected_radius_of_gyration(60) < 14.0
    assert am.expected_radius_of_gyration(120) > am.expected_radius_of_gyration(60)
    with pytest.raises(am.MosaicInputError):
        am.expected_radius_of_gyration(0)


# --- BoltzGen spec emission ------------------------------------------------


def _yaml(**kw) -> str:
    kw.setdefault("target_path", "/tmp/inputs/pdl1.pdb")
    kw.setdefault("chain_id", "A")
    kw.setdefault("binding", "39,96,105..107")
    kw.setdefault("length_min", 55)
    kw.setdefault("length_max", 85)
    return am.boltzgen_yaml(**kw)


def test_boltzgen_yaml_shape():
    doc = yaml.safe_load(_yaml())
    protein, target = doc["entities"]
    assert protein["protein"]["id"] == "B"
    assert protein["protein"]["sequence"] == "55..85"
    assert target["file"]["path"] == "/tmp/inputs/pdl1.pdb"
    assert target["file"]["include"] == [{"chain": {"id": "A"}}]
    binding = target["file"]["binding_types"][0]["chain"]
    assert binding["id"] == "A"
    assert binding["binding"] == "39,96,105..107"


def test_boltzgen_yaml_nests_structure_groups_in_the_file_entity():
    """schema.py:1926 reads file.get("structure_groups").

    The key is on BoltzGen's global whitelist, so a top-level copy raises no
    error and is silently ignored -- the denoiser would then see the default
    structure grouping instead of "all". Mirrors test_specgen.py.
    """
    doc = yaml.safe_load(_yaml())
    assert "structure_groups" not in doc
    assert doc["entities"][1]["file"]["structure_groups"] == "all"


def test_boltzgen_yaml_top_level_keys_are_whitelisted():
    assert set(yaml.safe_load(_yaml())) <= {"entities", "constraints"}


def test_boltzgen_yaml_fixed_length():
    doc = yaml.safe_load(_yaml(length_min=60, length_max=60))
    assert doc["entities"][0]["protein"]["sequence"] == 60


def test_boltzgen_yaml_rejects_relative_path():
    """Paths resolve relative to the YAML file, and we pass a yaml string."""
    with pytest.raises(am.MosaicInputError, match="absolute"):
        _yaml(target_path="targets/structures/pdl1.pdb")


def test_boltzgen_yaml_rejects_index_zero():
    """BoltzGen selections are 1-based; 0 is an upstream error."""
    with pytest.raises(am.MosaicInputError, match="1-based"):
        _yaml(binding="0,39")


def test_boltzgen_yaml_rejects_bad_selector_syntax():
    for bad in ("39;96", "Y123", "", "..5", "55..", "39,"):
        with pytest.raises(am.MosaicInputError, match="range syntax"):
            _yaml(binding=bad)


def test_boltzgen_yaml_rejects_reversed_range():
    with pytest.raises(am.MosaicInputError, match="reversed"):
        _yaml(binding="107..105")


def test_boltzgen_yaml_rejects_bad_chain_and_lengths():
    with pytest.raises(am.MosaicInputError, match="single alphanumeric"):
        _yaml(chain_id="AB")
    with pytest.raises(am.MosaicInputError, match="collides"):
        _yaml(chain_id="B")
    with pytest.raises(am.MosaicInputError, match="length_max"):
        _yaml(length_min=90, length_max=55)
    with pytest.raises(am.MosaicInputError, match="length_min"):
        _yaml(length_min=0)


def test_binding_selector_bounds():
    assert am.parse_binding_selector("39,96,105..107") == [39, 96, 105, 107]


# --- input staging ---------------------------------------------------------


def test_materialize_inputs_writes_files(tmp_path):
    out = am.materialize_inputs({"pdl1.pdb": b"ATOM\n"}, tmp_path / "in")
    assert out["pdl1.pdb"].read_bytes() == b"ATOM\n"
    assert out["pdl1.pdb"].is_absolute()


def test_materialize_inputs_rejects_paths(tmp_path):
    for bad in ("../escape.pdb", "sub/dir.pdb", "/etc/passwd", "", ".."):
        with pytest.raises(am.MosaicInputError):
            am.materialize_inputs({bad: b"x"}, tmp_path / "in")


def test_materialize_inputs_rejects_non_bytes(tmp_path):
    with pytest.raises(am.MosaicInputError, match="must be bytes"):
        am.materialize_inputs({"a.pdb": "ATOM"}, tmp_path / "in")


def test_materialize_inputs_rejects_empty(tmp_path):
    with pytest.raises(am.MosaicInputError, match="no input files"):
        am.materialize_inputs({}, tmp_path / "in")


# --- structure serialization ----------------------------------------------


class _StubDoc:
    def as_string(self):
        return "data_x\n_cell.length_a 1\n"


class _StubStructure:
    def make_pdb_string(self):
        return "ATOM      1  CA  ALA A   1\n"

    def make_mmcif_document(self):
        return _StubDoc()


def test_serialize_structure_both_formats():
    st = _StubStructure()
    assert am.serialize_structure(st, "pdb").startswith("ATOM")
    assert am.serialize_structure(st, "cif").startswith("data_")


def test_serialize_structure_rejects_unknown_format():
    with pytest.raises(am.MosaicInputError, match="structure_format"):
        am.serialize_structure(_StubStructure(), "mmtf")


def test_serialize_structure_rejects_non_gemmi():
    with pytest.raises(am.MosaicInputError, match="gemmi.Structure"):
        am.serialize_structure(object(), "pdb")


def test_design_result_structure_bytes():
    r = am.DesignResult(sequence="ACDEF", origin="refine:seed", structure_text="ATOM\n")
    assert r.structure_bytes == b"ATOM\n"
    assert r.metrics == {}


# --- coordinates -----------------------------------------------------------


class _Pos:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Atom:
    def __init__(self, name, xyz):
        self.name = name
        self.pos = _Pos(*xyz)


class _Residue:
    def __init__(self, atoms):
        self._atoms = atoms

    def __iter__(self):
        return iter(self._atoms)


class _Chain(list):
    pass


class _Model(list):
    pass


class _Struct(list):
    pass


def _stub_structure(n_residues: int):
    chain = _Chain(
        _Residue([_Atom("N", (0, 0, i)), _Atom("CA", (float(i), 0.0, 0.0))])
        for i in range(n_residues)
    )
    return _Struct([_Model([chain])])


def test_ca_coordinates_reads_only_ca():
    coords = am.ca_coordinates(_stub_structure(3))
    np.testing.assert_allclose(coords, [[0, 0, 0], [1, 0, 0], [2, 0, 0]])


def test_ca_coordinates_limit_truncates_to_the_binder():
    coords = am.ca_coordinates(_stub_structure(10), limit=4)
    assert coords.shape == (4, 3)


def test_ca_coordinates_fails_when_too_short():
    with pytest.raises(am.MosaicInputError, match="expected 10"):
        am.ca_coordinates(_stub_structure(3), limit=10)


def test_ca_from_backbone_picks_index_one():
    bb = np.zeros((5, 4, 3))
    bb[:, 1] = 7.0
    np.testing.assert_allclose(am.ca_from_backbone(bb), np.full((5, 3), 7.0))
    flat = np.ones((5, 3))
    np.testing.assert_allclose(am.ca_from_backbone(flat), flat)
    with pytest.raises(am.MosaicInputError, match="backbone coordinates"):
        am.ca_from_backbone(np.zeros((5, 4)))


# --- metrics / loss plumbing ----------------------------------------------


def test_scalar_metrics_keeps_scalars_and_drops_arrays():
    aux = {
        "iptm": 0.62,
        "steps": 150,
        "pae": np.zeros((4, 4)),
        "ipsae": np.float32(0.7),
        "flag": True,
    }
    out = am.scalar_metrics(aux, prefix="rank_")
    assert out["rank_iptm"] == pytest.approx(0.62)
    assert out["rank_steps"] == 150.0
    assert out["rank_ipsae"] == pytest.approx(0.7, abs=1e-6)
    assert "rank_pae" not in out
    assert "rank_flag" not in out
    assert am.scalar_metrics(None) == {}


def test_scalar_metrics_rejects_non_dict():
    with pytest.raises(am.MosaicInputError, match="aux dict"):
        am.scalar_metrics([("iptm", 0.5)])


def test_normalize_loss_output():
    assert am.normalize_loss_output((1.5, {"iptm": 0.6})) == (1.5, {"iptm": 0.6})
    assert am.normalize_loss_output(2.0) == (2.0, {})
    assert am.normalize_loss_output(np.float32(2.0))[0] == pytest.approx(2.0)
    with pytest.raises(am.MosaicInputError, match="3-tuple"):
        am.normalize_loss_output((1.0, {}, None))
    with pytest.raises(am.MosaicInputError, match="scalar loss"):
        am.normalize_loss_output(np.zeros((2, 2)))


def test_normalize_loss_output_averages_a_per_sample_aux_list():
    """build_loss's aux is a LIST of per-sample dicts, not one dict, when
    num_samples > 1 reduces the scalar value (e.g. best-of-5, reduction=
    jnp.min) -- checked on an H100. Must not crash; averaged for provenance."""
    aux_list = [{"iptm": 0.4}, {"iptm": 0.6}, {"iptm": 0.5}]
    value, metrics = am.normalize_loss_output((0.9, aux_list))
    assert value == pytest.approx(0.9)
    assert metrics["iptm"] == pytest.approx(0.5)


def test_run_diffusion_matches_jfolds_real_signature():
    """jfold.sampling.sample's real signature, checked directly on an H100
    (jfold 0.3.2): `sample(denoise, atom_mask, settings, *, key)` -- atom_mask
    before settings. The original assumed order swapped them, which failed
    on `settings.num_steps` the first time diffusion actually ran."""
    seen = {}

    def fake_sample(denoise, atom_mask, settings, *, key):
        seen.update(denoise=denoise, atom_mask=atom_mask, settings=settings, key=key)
        return "sample"

    assert am._run_diffusion(fake_sample, "d", "s", "m", "k") == "sample"
    assert seen == {"denoise": "d", "atom_mask": "m", "settings": "s", "key": "k"}


def test_group_by_length_splits_mixed_seeds():
    groups = am.group_by_length(["AAAA", "CCC", "GGGG"])
    assert groups == {3: ["CCC"], 4: ["AAAA", "GGGG"]}
    with pytest.raises(am.MosaicInputError):
        am.group_by_length([""])


def test_refold_rmsd_cutoff_defaults_to_two_point_five():
    """The real --refolding_rmsd_threshold default is 2.5, not 2.0."""
    assert am.refold_rmsd_cutoff() == 2.5
    assert am.refold_rmsd_cutoff(FilterSpec()) == 2.0
    assert am.refold_rmsd_cutoff(FilterSpec(scrmsd=1.5)) == 1.5


# --- end-to-end local driver path -----------------------------------------


def test_campaign_hotspots_convert_to_mosaic_indices():
    """The whole hotspot path, on the real demo target and real structure.

    Author numbering 56/113/122/123/124 -> BoltzGen '39,96,105..107' ->
    0-based Mosaic [38, 95, 104, 105, 106]. That last list is the example
    TOOL_FACTS section 3 gives for this target, so it is an independent check
    that nothing is off by one.
    """
    config = REPO_ROOT / "targets" / "pdl1.yaml"
    if not config.exists():  # the demo target is placeholder data
        pytest.skip(f"{config} not present")
    cfg, report = am._load_campaign(str(config))
    assert report.ok, report.errors
    assert report.boltzgen_binding == "39,96,105..107"
    assert am.epitope_idx_from_report(report) == [38, 95, 104, 105, 106]
    assert am.epitope_idx_from_boltzgen_indices([39, 96, 105, 106, 107]) == (
        am.epitope_idx_from_report(report)
    )
    spec = yaml.safe_load(
        am.boltzgen_yaml(
            target_path=cfg.structure.resolve(),
            chain_id=cfg.chain,
            binding=report.boltzgen_binding,
            length_min=cfg.binders[0].length_min,
            length_max=cfg.binders[0].length_max,
        )
    )
    assert spec["entities"][1]["file"]["binding_types"][0]["chain"]["binding"] == (
        "39,96,105..107"
    )


def test_boltzgen_yaml_rejects_unquotable_path():
    with pytest.raises(am.MosaicInputError, match="unquotable"):
        _yaml(target_path='/tmp/we"ird.pdb')


# --- candidates.jsonl wiring ------------------------------------------------


def _design(sequence="ACDEFG", origin="boltzgen", **metrics):
    return am.DesignResult(
        sequence=sequence, origin=origin, metrics=metrics,
        structure_text="data", structure_format="pdb",
    )


def test_write_results_returns_rows_matching_the_written_files(tmp_path: Path):
    results = [_design("ACDEFG", "boltzgen", ranking_loss=0.4), _design("GHIKLM", "refine:seed", objective=1.2)]
    out_dir = tmp_path / "mosaic" / "generate"
    rows = am._write_results(results, out_dir)
    assert len(rows) == 2
    assert rows[0]["name"] == "0000_boltzgen"
    assert rows[1]["name"] == "0001_refine_seed"
    assert rows[0]["structure_format"] == "pdb"
    assert (out_dir / "0000_boltzgen.pdb").exists()
    assert (out_dir / "0001_refine_seed.pdb").exists()
    import json

    on_disk = json.loads((out_dir / "metrics.json").read_text())
    assert on_disk == rows


def test_candidates_from_rows_uses_mosaic_generator_for_generate_mode():
    results = [_design("ACDEFG", "boltzgen", ranking_loss=0.4)]
    rows = am._write_results(results, Path("/tmp/unused_for_this_test") / "x")
    recs = am._candidates_from_rows(rows, "miniprotein", "generate")
    assert len(recs) == 1
    r = recs[0]
    assert r["generator"] == "mosaic"
    assert r["binder_format"] == "miniprotein"
    assert r["sequence"] == "ACDEFG"
    assert r["design_model_score"] == 0.4  # ranking_loss -> design_model_score
    assert r["structure_path"] == "mosaic/generate/miniprotein/0000_boltzgen.pdb"
    assert r["design_id"] == "mosaic_generate_miniprotein_0000_boltzgen"


def test_candidates_from_rows_uses_mosaic_refined_for_refine_mode():
    results = [_design("GHIKLM", "refine:seed", objective=1.2)]
    rows = am._write_results(results, Path("/tmp/unused_for_this_test") / "x")
    recs = am._candidates_from_rows(rows, "miniprotein", "refine")
    assert len(recs) == 1
    r = recs[0]
    assert r["generator"] == "mosaic_refined"
    assert r["design_model_score"] == 1.2  # objective -> design_model_score
    assert r["structure_path"] == "mosaic/refine/miniprotein/0000_refine_seed.pdb"


def test_candidates_from_rows_omits_score_when_absent():
    results = [_design("ACDEFG", "boltzgen")]  # no ranking_loss, no objective
    rows = am._write_results(results, Path("/tmp/unused_for_this_test") / "x")
    recs = am._candidates_from_rows(rows, "miniprotein", "generate")
    assert "design_model_score" not in recs[0]


def test_candidates_from_rows_fields_are_all_real_designrecord_fields():
    from selection import DesignRecord

    results = [_design("ACDEFG", "boltzgen", ranking_loss=0.4, iptm=0.7)]
    rows = am._write_results(results, Path("/tmp/unused_for_this_test") / "x")
    recs = am._candidates_from_rows(rows, "miniprotein", "generate")
    fields = set(DesignRecord.__dataclass_fields__)
    for r in recs:
        assert set(r) <= fields, sorted(set(r) - fields)


def test_sharded_rows_get_unique_design_ids_and_all_survive_append(tmp_path):
    """Regression: _write_results numbers names per shard (0000_, 0001_, ...),
    so two shards both produce 0000_refine_denovo. Without shard_id namespacing
    in design_id, append_candidates (dedupe on design_id) kept only the first
    shard's designs -- ~7 of 66 for a 10-shard run, silently. Merged rows carry
    shard_id; every start must survive."""
    from candidates import append_candidates

    def shard_rows(shard_id):
        results = [_design("ACDEFGHIK", "refine:denovo", objective=0.9)]
        rows = am._write_results(results, tmp_path / shard_id)
        return [{"shard_id": shard_id, **r} for r in rows]

    rows = shard_rows("refine-00of02") + shard_rows("refine-01of02")
    recs = am._candidates_from_rows(rows, "miniprotein", "refine")
    ids = [r["design_id"] for r in recs]
    assert len(set(ids)) == 2, ids

    path = tmp_path / "candidates.jsonl"
    assert append_candidates(path, recs) == 2
    assert len(path.read_text().splitlines()) == 2


class _FakeCall:
    """Stands in for a modal FunctionCall returned by Function.spawn()."""

    def __init__(self, object_id: str, result):
        self.object_id = object_id
        self._result = result

    def get(self, timeout=None, *, index=0):
        return self._result


def test_main_default_output_lands_under_the_campaign_directory(tmp_path, monkeypatch):
    """TOOL_FACTS/handoff contract: both generators write under
    out/<campaign>/, not a sibling out/mosaic/ directory, so app_score.py
    finds one candidates.jsonl per campaign regardless of generator."""
    config = REPO_ROOT / "targets" / "pdl1.yaml"
    if not config.exists():
        pytest.skip(f"{config} not present")

    fake_results = [_design("ACDEFGHIKLMNPQRSTVWY" * 3, "refine:denovo", objective=0.9)]
    monkeypatch.setattr(
        am, "refine",
        type("_R", (), {"spawn": staticmethod(lambda **kw: _FakeCall("fc-r", fake_results))})(),
    )
    monkeypatch.chdir(tmp_path)

    am.main(config=str(config), mode="refine", n_denovo=1, allow_attached=True)

    campaign_dir = tmp_path / "out" / "pdl1_demo"
    assert (campaign_dir / "refine" / "metrics.json").exists()
    candidates_path = campaign_dir / "candidates.jsonl"
    assert candidates_path.exists()
    import json

    rows = [json.loads(l) for l in candidates_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["generator"] == "mosaic_refined"
    assert rows[0]["binder_format"] == "miniprotein"


def test_main_generate_mode_covers_every_configured_binder_format(tmp_path, monkeypatch):
    """Regression test: dispatch() used to read only cfg.binders[0], so a
    multi-format campaign (the demo lists miniprotein, peptide, nanobody)
    silently generated for just the first one, with nothing reporting the
    gap. main() must dispatch every configured format."""
    config = REPO_ROOT / "targets" / "pdl1.yaml"
    if not config.exists():
        pytest.skip(f"{config} not present")

    calls: list[dict] = []

    def fake_generate_spawn(**kwargs):
        calls.append(kwargs)
        result = [_design("ACDEFGHIKLMNPQRSTVWY", "boltzgen", ranking_loss=0.1)]
        return _FakeCall(f"fc-{len(calls)}", result)

    monkeypatch.setattr(
        am, "generate", type("_G", (), {"spawn": staticmethod(fake_generate_spawn)})()
    )
    monkeypatch.chdir(tmp_path)

    am.main(config=str(config), mode="generate", num_samples=1, allow_attached=True)

    from config import load_config

    cfg = load_config(config)
    assert len(calls) == len(cfg.binders) == 3
    assert [c["length_min"] for c in calls] == [b.length_min for b in cfg.binders]

    candidates_path = tmp_path / "out" / "pdl1_demo" / "candidates.jsonl"
    import json

    rows = [json.loads(l) for l in candidates_path.read_text().splitlines()]
    assert {r["binder_format"] for r in rows} == {b.format for b in cfg.binders}
    assert len(rows) == len(cfg.binders)  # one fake design kept per format
