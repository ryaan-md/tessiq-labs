"""Tests for modal/app_boltzgen.py.

Everything here runs on macOS with no GPU, no Modal account and no network. The
module under test lives in a directory called `modal`, which shadows nothing
(a regular package in site-packages wins over a namespace directory), but it is
still loaded by file path so the test does not depend on sys.path order.

Each `TOOL_FACTS` trap the module defends against has a test named after it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "modal" / "app_boltzgen.py"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("tessiq_app_boltzgen", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bg = _load()


# --- import hygiene -------------------------------------------------------


def test_imports_on_macos_without_heavy_deps() -> None:
    """Module scope must stay free of torch/boltzgen: neither exists here."""
    fresh = {k: v for k, v in sys.modules.items()}
    for banned in ("torch", "boltzgen", "jax"):
        assert banned not in fresh, f"{banned} was imported at module scope"


def test_pandas_not_imported_at_module_scope() -> None:
    # pandas is installed locally, so absence has to be asserted deliberately
    # rather than relying on an ImportError.
    source = MODULE_PATH.read_text()
    head = source.split("class BoltzGenInvocationError", 1)[0]
    for banned in ("import pandas", "import torch", "import boltzgen", "from boltzgen"):
        assert banned not in head, f"{banned!r} appears above the first function body"


# --- image / volume / GPU wiring -----------------------------------------


def test_image_env_sets_weights_cache_vars() -> None:
    env = bg.IMAGE_ENV
    assert env["HF_HOME"].startswith(bg.WEIGHTS_MOUNT)
    assert env["HF_HUB_CACHE"].startswith(bg.WEIGHTS_MOUNT)
    assert bg.BOLTZGEN_CACHE_DIR.startswith(bg.WEIGHTS_MOUNT)


def test_uv_cache_vars_are_not_baked_into_the_image() -> None:
    """Regression test for a real first-run failure.

    Modal's own pip_install() is uv-backed and honours UV_CACHE_DIR /
    UV_PYTHON_INSTALL_DIR during the IMAGE BUILD too (confirmed empirically:
    baking them into .env() left a populated /uvcache/uv/ in the built
    image), so a Volume mounted at UV_MOUNT afterwards gets refused with
    "cannot mount volume on non-empty path". They must stay out of
    IMAGE_ENV and only be set at container runtime (UV_RUNTIME_ENV, passed
    via @app.function(env=...)).
    """
    assert "UV_CACHE_DIR" not in bg.IMAGE_ENV
    assert "UV_PYTHON_INSTALL_DIR" not in bg.IMAGE_ENV
    assert bg.UV_RUNTIME_ENV["UV_CACHE_DIR"].startswith(bg.UV_MOUNT)
    # BoltzGen provisions its ESMFold2 runtime with uv, interpreter included.
    assert bg.UV_RUNTIME_ENV["UV_PYTHON_INSTALL_DIR"].startswith(bg.UV_MOUNT)


def test_uv_runtime_env_is_set_on_both_gpu_functions() -> None:
    for fn in (bg.run_design, bg.warm_weights):
        secrets = fn._spec_.secrets
        assert len(secrets) == 1, fn
        text = str(secrets[0])
        assert "UV_CACHE_DIR" in text and "UV_PYTHON_INSTALL_DIR" in text, fn


def test_image_is_cuda_devel_with_python_312_and_pinned_boltzgen() -> None:
    assert "nvidia/cuda" in bg.CUDA_BASE_IMAGE
    assert "devel" in bg.CUDA_BASE_IMAGE
    assert bg.PYTHON_VERSION == "3.12"
    assert bg.BOLTZGEN_VERSION == "0.3.2"


def test_both_cache_volumes_mounted_on_both_gpu_functions() -> None:
    # _spec_ is modal-internal; asserted anyway because the alternative is
    # discovering a missing volume after a 45 GB re-download.
    for fn in (bg.run_design, bg.warm_weights):
        mounts = sorted(fn._spec_.volumes)
        assert bg.WEIGHTS_MOUNT in mounts, fn
        assert bg.UV_MOUNT in mounts, fn
        assert len(set(id(v) for v in fn._spec_.volumes.values())) == len(mounts)


def test_run_store_volume_is_mounted_only_where_results_are_written() -> None:
    """A finished shard must outlive the client that dispatched it."""
    assert sorted(bg.run_design._spec_.volumes) == sorted(
        [bg.WEIGHTS_MOUNT, bg.UV_MOUNT, bg.RUNS_MOUNT]
    )
    # warm_weights produces no designs, so it has nothing to persist.
    assert bg.RUNS_MOUNT not in bg.warm_weights._spec_.volumes


def test_gpu_set_on_both_functions() -> None:
    # warm_weights needs one too: `boltzgen configure` asserts
    # torch.cuda.is_available().
    assert bg.run_design._spec_.gpus == bg.GPU
    assert bg.warm_weights._spec_.gpus == bg.GPU


def test_run_timeout_is_hours_and_no_retries() -> None:
    assert bg.RUN_TIMEOUT_S >= 4 * 60 * 60
    assert bg.WARM_TIMEOUT_S >= 60 * 60
    assert "retries=0" in MODULE_PATH.read_text()


def test_app_name() -> None:
    assert bg.app.name == "tessiq-boltzgen"


def test_both_functions_share_one_image() -> None:
    assert bg.run_design._spec_.image is bg.warm_weights._spec_.image


# --- protocols ------------------------------------------------------------


def test_six_protocols_exactly() -> None:
    assert bg.PROTOCOLS == (
        "protein-anything",
        "peptide-anything",
        "protein-small_molecule",
        "nanobody-anything",
        "antibody-anything",
        "protein-redesign",
    )


def test_unknown_protocol_is_rejected_locally() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="protein-any"):
        bg.check_protocol("protein-any")


def test_scfv_is_refused_with_an_explanation() -> None:
    """TOOL_FACTS section 2: neither BoltzGen nor Mosaic implements scFv."""
    with pytest.raises(bg.BoltzGenInvocationError, match="scFv"):
        bg.protocol_for_format("scfv")


def test_known_formats_map_to_protocols() -> None:
    assert bg.protocol_for_format("miniprotein") == "protein-anything"
    assert bg.protocol_for_format("peptide") == "peptide-anything"
    assert bg.protocol_for_format("nanobody") == "nanobody-anything"


# --- argv construction ----------------------------------------------------


def test_build_run_argv_uses_underscore_flags() -> None:
    argv = bg.build_run_argv(
        spec_paths=["/w/spec.yaml"],
        output_dir="/w/out",
        protocol="protein-anything",
        num_designs=300,
        budget=30,
    )
    assert argv[:3] == ["boltzgen", "run", "/w/spec.yaml"]
    assert "--num_designs" in argv and "--num-designs" not in argv
    assert argv[argv.index("--num_designs") + 1] == "300"
    assert argv[argv.index("--budget") + 1] == "30"
    assert argv[argv.index("--protocol") + 1] == "protein-anything"
    assert argv[argv.index("--output") + 1] == "/w/out"
    assert "--input-yaml" not in argv


def test_build_run_argv_passes_multiple_specs_positionally() -> None:
    argv = bg.build_run_argv(
        spec_paths=["/w/spec.yaml", "/w/scaffolds/7eow.yaml"],
        output_dir="/w/out",
        protocol="nanobody-anything",
        num_designs=120,
        budget=12,
    )
    assert argv[2:4] == ["/w/spec.yaml", "/w/scaffolds/7eow.yaml"]
    assert argv[4].startswith("--")


def test_num_designs_default_is_never_assumed() -> None:
    """Upstream default is 10000, not the 10 the skill doc claims."""
    with pytest.raises(bg.BoltzGenInvocationError, match="10000"):
        bg.build_run_argv(["/w/s.yaml"], "/w/out", "protein-anything", 0, 30)


def test_budget_cannot_exceed_num_designs() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="budget 50 exceeds"):
        bg.build_run_argv(["/w/s.yaml"], "/w/out", "protein-anything", 10, 50)


def test_no_specs_is_rejected() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="at least one"):
        bg.build_run_argv([], "/w/out", "protein-anything", 10, 5)


def test_dashed_flag_in_extra_args_is_rejected_with_the_fix() -> None:
    with pytest.raises(bg.BoltzGenInvocationError) as exc:
        bg.validate_extra_args(["--num-workers", "4"])
    assert "--num_workers" in str(exc.value)


def test_seed_flag_is_rejected_because_it_does_not_exist() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="no --seed flag"):
        bg.validate_extra_args(["--seed", "7"])


def test_reserved_flags_cannot_be_passed_twice() -> None:
    for flag in ("--output", "--protocol", "--num_designs", "--budget", "--cache"):
        with pytest.raises(bg.BoltzGenInvocationError, match="run_design"):
            bg.validate_extra_args([flag, "x"])


def test_extra_args_allows_real_underscore_flags() -> None:
    args = ["--refolding_rmsd_threshold", "2.5", "--diffusion_batch_size=10", "positional"]
    assert bg.validate_extra_args(args) == args


# --- input materialization ------------------------------------------------


def test_materialize_preserves_relative_layout(tmp_path: Path) -> None:
    """BoltzGen resolves `file: path:` relative to the YAML, not to cwd."""
    aux = {
        "targets/structures/pdl1.pdb": b"ATOM\n",
        "scaffolds/nanobody/7eow.yaml": b"entities: []\n",
        "scaffolds/nanobody/7eow.cif": b"data_7eow\n",
    }
    spec = bg.materialize(tmp_path / "inputs", "entities: []\n", aux)
    root = tmp_path / "inputs"
    assert spec == root / "spec.yaml"
    assert (root / "targets/structures/pdl1.pdb").read_bytes() == b"ATOM\n"
    assert (root / "scaffolds/nanobody/7eow.cif").read_bytes() == b"data_7eow\n"
    assert spec.read_text() == "entities: []\n"


def test_materialize_rejects_path_escape(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="escapes"):
        bg.materialize(tmp_path, "entities: []\n", {"../evil.pdb": b"x"})


def test_materialize_rejects_absolute_key(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="absolute"):
        bg.materialize(tmp_path, "entities: []\n", {"/etc/passwd": b"x"})


def test_materialize_rejects_spec_collision(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="collides"):
        bg.materialize(tmp_path, "entities: []\n", {"spec.yaml": b"x"})


def test_materialize_rejects_non_bytes(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="must be bytes"):
        bg.materialize(tmp_path, "entities: []\n", {"t.pdb": "not bytes"})  # type: ignore[dict-item]


def test_materialize_rejects_empty_spec(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="empty"):
        bg.materialize(tmp_path, "   ", {})


# --- the NA-as-NaN trap ---------------------------------------------------

_CSV = (
    "design_id,designed_sequence,designed_chain_sequence,num_design,esmfold2_ipsae_min,final_rank\n"
    "d0001,NA,NA:MKT,1,0.72,1\n"
    "d0002,NAN,NAN:MKT,2,0.65,2\n"
    "d0003,MKTAYIAKQR,MKTAYIAKQR:MKT,3,0.63,3\n"
)


def test_read_metrics_rows_keeps_NA_as_a_sequence(tmp_path: Path) -> None:
    """`NA` is Asn-Ala. Bare pd.read_csv turns it into NaN and loses the design."""
    path = tmp_path / "all_designs_metrics.csv"
    path.write_text(_CSV)
    rows = bg.read_metrics_rows(path)
    assert rows[0]["designed_sequence"] == "NA"
    assert rows[1]["designed_sequence"] == "NAN"
    assert rows[0]["designed_chain_sequence"] == "NA:MKT"


def test_bare_read_csv_really_does_destroy_it(tmp_path: Path) -> None:
    """Proof the defence above is not theatre."""
    pd = pytest.importorskip("pandas")
    path = tmp_path / "m.csv"
    path.write_text(_CSV)
    naive = pd.read_csv(path)
    assert naive["designed_sequence"].isna().iloc[0]
    assert not pd.read_csv(path, keep_default_na=False)["designed_sequence"].isna().iloc[0]


def test_read_metrics_rows_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        bg.read_metrics_rows(tmp_path / "nope.csv")


# --- output parsing -------------------------------------------------------


def test_parse_ranked_cif_name() -> None:
    assert bg.parse_ranked_cif_name("rank3_d0007.cif") == (3, "d0007")
    assert bg.parse_ranked_cif_name("/a/b/rank12_design_x.cif") == (12, "design_x")


def test_parse_ranked_cif_name_rejects_unknown_layout() -> None:
    with pytest.raises(ValueError, match="rank<K>_<id>.cif"):
        bg.parse_ranked_cif_name("design_0001.cif")


def test_sequences_from_rows_indexes_by_identifier(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    path.write_text(_CSV)
    seqs = bg.sequences_from_rows(bg.read_metrics_rows(path))
    assert set(seqs) == {"d0001", "d0002", "d0003"}
    assert seqs["d0001"]["designed_sequence"] == "NA"
    assert seqs["d0001"]["id_column"] == "design_id"


def test_sequences_from_rows_requires_a_sequence_column() -> None:
    with pytest.raises(ValueError, match="no sequence column"):
        bg.sequences_from_rows([{"design_id": "a", "esmfold2_ipsae_min": 0.7}])


def test_sequences_from_rows_requires_an_identifier() -> None:
    with pytest.raises(ValueError, match="no design identifier"):
        bg.sequences_from_rows([{"designed_sequence": "NA"}])


def test_sequences_from_rows_empty() -> None:
    assert bg.sequences_from_rows([]) == {}


def _fake_output(root: Path, budget: int = 3) -> Path:
    out = root / "output"
    (out / "final_ranked_designs" / f"final_{budget}_designs").mkdir(parents=True)
    (out / "final_ranked_designs" / "all_designs_metrics.csv").write_text(_CSV)
    for rank, design in enumerate(["d0001", "d0002", "d0003"], start=1):
        (out / "final_ranked_designs" / f"final_{budget}_designs" / f"rank{rank}_{design}.cif").write_text(
            f"data_{design}\n"
        )
    esm = out / bg.ESMFOLD2_SCORES_DIR
    esm.mkdir(parents=True)
    refold = out / bg.REFOLD_CIF_DIR
    refold.mkdir(parents=True)
    for design in ["d0001", "d0002", "d0003", "d9999"]:
        (esm / f"{design}.npz").write_bytes(b"npz-" + design.encode())
        (esm / f"{design}.cif").write_text(f"esm_{design}\n")
        (refold / f"{design}.cif").write_text(f"refold_{design}\n")
    return out


def test_collect_outputs_gathers_rows_sequences_and_artifacts(tmp_path: Path) -> None:
    out = _fake_output(tmp_path)
    result = bg.collect_outputs(out)

    assert result["n_metrics_rows"] == 3
    assert [d["rank"] for d in result["ranked_designs"]] == [1, 2, 3]
    assert result["ranked_designs"][0]["design_id"] == "d0001"
    assert result["ranked_designs"][0]["cif"] == b"data_d0001\n"
    assert result["sequences"]["d0001"]["designed_sequence"] == "NA"

    # downstream ipSAE needs the full PAE matrix out of esmfold2_scores/*.npz,
    # not fold_out_npz (whose interaction_pae is a scalar)
    assert result["esmfold2_scores"]["d0002"] == b"npz-d0002"
    assert result["refold_cif"]["d0003"] == b"refold_d0003\n"
    assert result["esmfold2_cif"]["d0001"] == b"esm_d0001\n"
    # designs that did not make the ranked set are not shipped back
    assert "d9999" not in result["esmfold2_scores"]
    assert result["artifact_bytes"] > 0


def test_collect_outputs_requires_the_metrics_csv(tmp_path: Path) -> None:
    out = tmp_path / "output"
    (out / "final_ranked_designs").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="all_designs_metrics.csv"):
        bg.collect_outputs(out)


def test_collect_outputs_requires_ranked_designs(tmp_path: Path) -> None:
    out = tmp_path / "output"
    (out / "final_ranked_designs").mkdir(parents=True)
    (out / "final_ranked_designs" / "all_designs_metrics.csv").write_text(_CSV)
    with pytest.raises(FileNotFoundError, match="no ranked CIFs"):
        bg.collect_outputs(out)


def test_collect_outputs_refuses_oversized_return(tmp_path: Path, monkeypatch) -> None:
    out = _fake_output(tmp_path)
    monkeypatch.setattr(bg, "MAX_RETURN_BYTES", 10)
    with pytest.raises(RuntimeError, match="return limit"):
        bg.collect_outputs(out)


def test_collect_outputs_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="output directory missing"):
        bg.collect_outputs(tmp_path / "nope")


def test_persist_writes_every_artifact_group(tmp_path: Path) -> None:
    import json

    result = bg.collect_outputs(_fake_output(tmp_path))
    dest = tmp_path / "persisted"
    bg._persist(result, dest)

    assert (dest / "all_designs_metrics.csv").read_text() == _CSV
    assert json.loads((dest / "sequences.json").read_text())["d0001"]["designed_sequence"] == "NA"
    run = json.loads((dest / "run.json").read_text())
    assert run["n_ranked"] == 3
    assert run["ranked"][0] == {"rank": 1, "design_id": "d0001"}
    assert "metrics_rows" not in run
    assert (dest / "ranked" / "rank1_d0001.cif").read_bytes() == b"data_d0001\n"
    assert (dest / "esmfold2_scores" / "d0002.npz").read_bytes() == b"npz-d0002"
    assert (dest / "refold_cif" / "d0003.cif").read_bytes() == b"refold_d0003\n"


# --- candidates.jsonl wiring -----------------------------------------------
#
# dispatch()/collect() write candidates from write_merged_view's on-disk
# output (sequences.json / ranked_index.json), not from an in-memory single-
# shard result: a sharded run's designs come from several containers merged
# together. candidate_records_from_merged_view is the join over that merged
# view; its own integration into dispatch()/collect() is exercised by
# tests/test_boltzgen_concurrency.py's end-to-end sharding coverage.


def _write_merged_fixture(
    format_dir: Path,
    rows: list[dict],
) -> None:
    """Write a minimal write_merged_view()-shaped sequences.json/ranked_index.json.

    `rows` is a list of {shard_id, design_id, sequence, **metrics}; this
    builds exactly the two files write_merged_view produces, keyed and
    shaped the same way (merged_id = f"{shard_id}/{design_id}").
    """
    import json

    format_dir.mkdir(parents=True, exist_ok=True)
    sequences: dict[str, dict] = {}
    ranked: list[dict] = []
    for i, row in enumerate(rows, start=1):
        shard_id, design_id = row["shard_id"], row["design_id"]
        merged_id = f"{shard_id}/{design_id}"
        meta = {k: v for k, v in row.items() if k not in ("shard_id", "design_id")}
        sequences[merged_id] = meta | {"shard_id": shard_id, "design_id": design_id}
        ranked.append(
            {
                "shard_id": shard_id,
                "rank": i,
                "design_id": design_id,
                "merged_id": merged_id,
                "path": f"/fake/{shard_id}/ranked/rank{i}_{design_id}.cif",
            }
        )
    (format_dir / "sequences.json").write_text(json.dumps(sequences))
    (format_dir / "ranked_index.json").write_text(json.dumps(ranked))


def test_candidate_records_from_merged_view_carries_second_opinion_metrics(
    tmp_path: Path,
) -> None:
    _write_merged_fixture(
        tmp_path,
        [
            {
                "shard_id": "miniprotein-00",
                "design_id": "d0001",
                "designed_sequence": "NA",  # NA-as-NaN trap: must survive
                "esmfold2_ipsae_min": "0.72",
                "design_ptm": "0.81",
                # Regression: scrmsd is the BINDER self-consistency RMSD
                # (bb_rmsd_design), NOT the whole-complex bb_rmsd. Reading
                # bb_rmsd (~14 A, target-dominated) wrongly rejected every
                # BoltzGen design at the scrmsd<2.0 gate.
                "bb_rmsd": "14.0",
                "bb_rmsd_design": "1.1",
            },
        ],
    )
    recs = bg.candidate_records_from_merged_view(tmp_path, "miniprotein")
    assert len(recs) == 1
    r1 = recs[0]
    assert r1["design_id"] == "boltzgen_miniprotein_miniprotein-00_d0001"
    assert r1["sequence"] == "NA"
    assert r1["binder_format"] == "miniprotein"
    assert r1["generator"] == "boltzgen"
    assert r1["structure_path"] == "miniprotein/miniprotein-00/ranked/rank1_d0001.cif"
    # Coerced to float: read_metrics_table returns every column as a string
    # (even numeric ones) to protect the NA-as-a-sequence trap, on the real
    # GPU path too, not just this pandas-fallback test fixture. selection.py
    # compares these numerically, so a str here is a TypeError at select time.
    assert r1["esmfold2_ipsae_min"] == pytest.approx(0.72)
    assert r1["ptm"] == pytest.approx(0.81)
    assert r1["scrmsd"] == pytest.approx(1.1)


def test_candidate_records_from_merged_view_disambiguates_across_shards(
    tmp_path: Path,
) -> None:
    """Two shards both number their first design d0001; the merged_id join
    (not the bare design_id) must keep them as two distinct candidates."""
    _write_merged_fixture(
        tmp_path,
        [
            {"shard_id": "miniprotein-00", "design_id": "d0001", "designed_sequence": "AAAA"},
            {"shard_id": "miniprotein-01", "design_id": "d0001", "designed_sequence": "CCCC"},
        ],
    )
    recs = bg.candidate_records_from_merged_view(tmp_path, "miniprotein")
    assert {r["design_id"] for r in recs} == {
        "boltzgen_miniprotein_miniprotein-00_d0001",
        "boltzgen_miniprotein_miniprotein-01_d0001",
    }
    assert {r["sequence"] for r in recs} == {"AAAA", "CCCC"}


def test_candidate_records_from_merged_view_only_uses_designrecord_fields(
    tmp_path: Path,
) -> None:
    """Every key produced must be a real DesignRecord field, or app_score.py's
    candidates.jsonl writer raises before any GPU time is spent."""
    sys.path.insert(0, str(REPO_ROOT / "pipeline"))
    from selection import DesignRecord

    _write_merged_fixture(
        tmp_path,
        [{"shard_id": "s0", "design_id": "d1", "designed_sequence": "MKT"}],
    )
    recs = bg.candidate_records_from_merged_view(tmp_path, "nanobody")
    fields = set(DesignRecord.__dataclass_fields__)
    for r in recs:
        assert set(r) <= fields, sorted(set(r) - fields)


def test_candidate_records_from_merged_view_skips_missing_sequences(
    tmp_path: Path, capsys
) -> None:
    """A ranked entry whose merged_id has no sequences.json row is a join
    miss, not a crash: it is skipped and reported, not silently fabricated."""
    import json

    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "sequences.json").write_text("{}")
    (tmp_path / "ranked_index.json").write_text(
        json.dumps([{"shard_id": "s0", "design_id": "d1", "merged_id": "s0/d1", "path": "x.cif"}])
    )
    recs = bg.candidate_records_from_merged_view(tmp_path, "miniprotein")
    assert recs == []
    assert "no usable sequence" in capsys.readouterr().out


def test_metric_float_coerces_strings() -> None:
    assert bg._metric_float("0.81764") == pytest.approx(0.81764)
    assert bg._metric_float(0.5) == pytest.approx(0.5)


def test_metric_float_treats_none_and_blank_as_missing() -> None:
    assert bg._metric_float(None) is None
    assert bg._metric_float("") is None
    assert bg._metric_float("   ") is None


def test_metric_float_rejects_unparseable_values() -> None:
    with pytest.raises(ValueError):
        bg._metric_float("not-a-number")


# --- specgen adapter ------------------------------------------------------


def test_normalize_bundle_from_dict() -> None:
    b = bg.normalize_bundle(
        {
            "protocol": "nanobody-anything",
            "spec_yaml": "entities: []\n",
            "aux_files": {"s/7eow.cif": b"x"},
            "extra_spec_paths": ["s/7eow.yaml"],
            "num_designs": 120,
            "budget": 12,
            "name": "nanobody",
        }
    )
    assert isinstance(b, bg.SpecBundle)
    assert b.protocol == "nanobody-anything"
    assert b.extra_spec_paths == ("s/7eow.yaml",)
    assert b.num_designs == 120


def test_normalize_bundle_derives_protocol_from_format() -> None:
    b = bg.normalize_bundle({"format": "peptide", "spec_yaml": "entities: []\n"})
    assert b.protocol == "peptide-anything"
    assert b.aux_files == {}


def test_normalize_bundle_rejects_missing_spec() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="spec_yaml"):
        bg.normalize_bundle({"protocol": "protein-anything"})


def test_normalize_bundle_rejects_unknown_protocol() -> None:
    with pytest.raises(bg.BoltzGenInvocationError):
        bg.normalize_bundle({"protocol": "protein-magic", "spec_yaml": "x: 1\n"})


def test_normalize_bundle_roundtrips_specbundle() -> None:
    orig = bg.SpecBundle(protocol="protein-anything", spec_yaml="x: 1\n", name="mini")
    assert bg.normalize_bundle(orig) == orig


# --- manual-run helpers ---------------------------------------------------


def test_collect_aux_files_preserves_layout_and_skips_the_spec(tmp_path: Path) -> None:
    (tmp_path / "structures").mkdir()
    (tmp_path / "scaffolds" / "nanobody").mkdir(parents=True)
    spec = tmp_path / "spec.yaml"
    spec.write_text("entities: []\n")
    (tmp_path / "structures" / "pdl1.pdb").write_text("ATOM\n")
    (tmp_path / "scaffolds" / "nanobody" / "7eow.yaml").write_text("a: 1\n")
    (tmp_path / "scaffolds" / "nanobody" / "7eow.cif").write_text("data_7eow\n")
    (tmp_path / "notes.txt").write_text("ignored\n")

    aux = bg.collect_aux_files(tmp_path, exclude=[spec])
    assert set(aux) == {
        "structures/pdl1.pdb",
        "scaffolds/nanobody/7eow.yaml",
        "scaffolds/nanobody/7eow.cif",
    }
    assert aux["structures/pdl1.pdb"] == b"ATOM\n"


def test_collect_aux_files_size_cap(tmp_path: Path) -> None:
    (tmp_path / "big.pdb").write_bytes(b"x" * 100)
    with pytest.raises(bg.BoltzGenInvocationError, match="exceed"):
        bg.collect_aux_files(tmp_path, max_total_bytes=10)


def test_collect_aux_files_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="no files with suffixes"):
        bg.collect_aux_files(tmp_path)


def test_collect_aux_files_not_a_dir(tmp_path: Path) -> None:
    f = tmp_path / "x.pdb"
    f.write_text("ATOM\n")
    with pytest.raises(bg.BoltzGenInvocationError, match="not a directory"):
        bg.collect_aux_files(f)


def test_parse_hotspots_accepts_commas_and_spaces() -> None:
    assert bg._parse_hotspots("56,113, 122 123,124") == [56, 113, 122, 123, 124]


def test_parse_hotspots_rejects_residue_letters() -> None:
    """A hotspot copied from a paper reads `Y123`; that is not an index."""
    with pytest.raises(bg.BoltzGenInvocationError, match="plain integers"):
        bg._parse_hotspots("Y123,R113")


def test_parse_hotspots_rejects_duplicates() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="duplicates"):
        bg._parse_hotspots("56,56")


def test_parse_hotspots_rejects_empty() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="empty"):
        bg._parse_hotspots("  ")


def test_parse_hotspots_strips_comments() -> None:
    """A residue list uploaded as a file should be able to carry its provenance."""
    text = "# alanine scan, 2026-12-01\n56\n113  # strongest\n122,123\n"
    assert bg._parse_hotspots(text) == [56, 113, 122, 123]


def test_hotspots_can_be_uploaded_as_a_file(tmp_path: Path, monkeypatch, capsys) -> None:
    calls: list[object] = []
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: calls.append(kw))
    residues = tmp_path / "residues.txt"
    residues.write_text("# final epitope\n56, 113, 123\n")
    d = _hand_written_spec_dir(tmp_path)
    bg.dispatch(
        config="targets/pdl1.yaml",
        hotspots=str(residues),
        spec=str(d / "spec.yaml"),
        protocol="protein-anything",
        num_designs=10,
        budget=2,
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    text = capsys.readouterr().out
    assert "[56, 113, 123]" in text
    assert str(residues) in text
    assert calls == []


# --- subprocess streaming -------------------------------------------------


def test_stream_subprocess_relays_lines_and_returns_code() -> None:
    lines: list[str] = []
    code = bg.stream_subprocess(
        [sys.executable, "-c", "print('a'); print('b')"], echo=lines.append
    )
    assert code == 0
    assert lines[0].startswith("+ ")
    assert lines[1:] == ["a", "b"]


def test_stream_subprocess_reports_failure() -> None:
    code = bg.stream_subprocess(
        [sys.executable, "-c", "import sys; sys.exit(3)"], echo=lambda _: None
    )
    assert code == 3


# --- local entrypoint -----------------------------------------------------


def test_local_entrypoint_is_registered() -> None:
    import modal

    assert isinstance(bg.main, modal.app.LocalEntrypoint)
    assert callable(bg.dispatch)


def test_dispatch_refuses_a_missing_config(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="config error"):
        bg.dispatch(config=str(tmp_path / "nope.yaml"), dry_run=True)


def test_dispatch_refuses_when_validation_fails(tmp_path: Path, monkeypatch) -> None:
    """A buried / mis-numbered hotspot must stop the run before it costs money."""
    calls: list[object] = []
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: calls.append(kw))

    with pytest.raises(SystemExit, match="refusing to dispatch"):
        bg.dispatch(config="targets/pdl1.yaml", hotspots="99999", dry_run=False)
    assert calls == []


def _hand_written_spec_dir(tmp_path: Path) -> Path:
    """What a user assembles by hand for the --spec path."""
    d = tmp_path / "manual"
    d.mkdir()
    (d / "spec.yaml").write_text(
        "entities:\n"
        "  - protein: {id: B, sequence: 55..85}\n"
        "  - file:\n"
        "      path: pdl1.pdb\n"
        "      include: [{chain: {id: A}}]\n"
        "      binding_types: [{chain: {id: A, binding: '39,96,105..107'}}]\n"
    )
    (d / "pdl1.pdb").write_text("ATOM\n")
    return d


def test_dispatch_manual_spec_dry_run_does_not_dispatch(tmp_path: Path, monkeypatch) -> None:
    """The manual path: a hand-written spec plus the directory holding its inputs."""
    calls: list[object] = []
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: calls.append(kw))
    d = _hand_written_spec_dir(tmp_path)
    bg.dispatch(
        config="targets/pdl1.yaml",
        spec=str(d / "spec.yaml"),
        aux_root=str(d),
        protocol="protein-anything",
        num_designs=10,
        budget=2,
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    assert calls == []


def test_dispatch_through_specgen_dry_run(tmp_path: Path, monkeypatch, capsys) -> None:
    """Default path: validate, call specgen.write_specs, build bundles, stop."""
    calls: list[object] = []
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: calls.append(kw))
    bg.dispatch(config="targets/pdl1.yaml", out=str(tmp_path), dry_run=True)
    text = capsys.readouterr().out
    assert calls == []
    assert "nothing dispatched" in text
    # specgen stages one flat directory per binder format under <out>/<name>/specs
    staged = sorted(p.name for p in (tmp_path / "pdl1_demo" / "specs").iterdir())
    assert staged == ["miniprotein", "nanobody", "peptide"]


def test_bundle_from_spec_file_ships_the_whole_spec_directory(tmp_path: Path) -> None:
    """Nanobody scaffolds are referenced from inside the spec, so they ride along."""
    d = tmp_path / "nanobody"
    d.mkdir()
    (d / "pdl1_nanobody.yaml").write_text("entities: []\n")
    (d / "pdl1.pdb").write_text("ATOM\n")
    (d / "7eow.yaml").write_text("path: 7eow.cif\n")
    (d / "7eow.cif").write_text("data_7eow\n")

    class FakeSpecFile:
        path = d / "pdl1_nanobody.yaml"
        format = "nanobody"
        protocol = "nanobody-anything"
        n_designs = 120

    bundle = bg.bundle_from_spec_file(FakeSpecFile())
    assert bundle.protocol == "nanobody-anything"
    assert bundle.num_designs == 120
    assert bundle.name == "nanobody"
    assert set(bundle.aux_files) == {"pdl1.pdb", "7eow.yaml", "7eow.cif"}
    # scaffold YAMLs are aux files, not extra positional specs
    assert bundle.extra_spec_paths == ()


def test_bundle_from_spec_file_rejects_a_missing_spec(tmp_path: Path) -> None:
    class FakeSpecFile:
        path = tmp_path / "gone.yaml"
        format = "nanobody"
        protocol = "nanobody-anything"
        n_designs = 1

    with pytest.raises(bg.BoltzGenInvocationError, match="not on disk"):
        bg.bundle_from_spec_file(FakeSpecFile())


class _Cfg:
    n_final = 50


def test_designs_and_budget_prefers_flags() -> None:
    b = bg.SpecBundle(protocol="protein-anything", spec_yaml="x: 1\n", num_designs=300, budget=30)
    assert bg._designs_and_budget(b, _Cfg(), 0, 0) == (300, 30)
    assert bg._designs_and_budget(b, _Cfg(), 10, 4) == (10, 4)


def test_designs_and_budget_defaults_budget_to_n_final() -> None:
    b = bg.SpecBundle(protocol="protein-anything", spec_yaml="x: 1\n", num_designs=300)
    assert bg._designs_and_budget(b, _Cfg(), 0, 0) == (300, 50)


def test_designs_and_budget_clamps_budget_to_num_designs() -> None:
    b = bg.SpecBundle(protocol="protein-anything", spec_yaml="x: 1\n", num_designs=10)
    assert bg._designs_and_budget(b, _Cfg(), 0, 0) == (10, 10)


def test_designs_and_budget_refuses_to_assume_10000() -> None:
    b = bg.SpecBundle(protocol="protein-anything", spec_yaml="x: 1\n")
    with pytest.raises(SystemExit, match="10000"):
        bg._designs_and_budget(b, _Cfg(), 0, 0)


def test_hotspot_override_reaches_validation(tmp_path: Path, monkeypatch, capsys) -> None:
    """--hotspots replaces the YAML's residues without editing the file."""
    calls: list[object] = []
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: calls.append(kw))
    d = _hand_written_spec_dir(tmp_path)
    bg.dispatch(
        config="targets/pdl1.yaml",
        hotspots="54,56,123",
        spec=str(d / "spec.yaml"),
        protocol="protein-anything",
        num_designs=10,
        budget=2,
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    text = capsys.readouterr().out
    assert "overriding config hotspots" in text
    assert "[54, 56, 123]" in text
    # author 123 -> BoltzGen 106; the printed conversion is the eyeball check
    assert "Y123" in text
    assert calls == []


def test_unknown_spec_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--spec not found"):
        bg.dispatch(
            config="targets/pdl1.yaml",
            spec=str(tmp_path / "nope.yaml"),
            out=str(tmp_path / "out"),
            dry_run=True,
        )


# --- regressions found by adversarial review ------------------------------


def test_spec_is_materialized_at_its_position_under_the_aux_root(tmp_path: Path) -> None:
    """A spec below --aux-root must not be flattened to the root.

    BoltzGen resolves `file: path:` relative to the YAML, so relocating the
    spec re-bases every relative path inside it. Nothing errors; the run just
    reads the wrong file or none at all.
    """
    root = tmp_path / "campaign"
    (root / "specs").mkdir(parents=True)
    (root / "structures").mkdir(parents=True)
    (root / "structures" / "t.pdb").write_bytes(b"ATOM\n")
    spec = root / "specs" / "my.yaml"
    spec.write_text("entities:\n  - file:\n      path: ../structures/t.pdb\n")

    rel = bg.spec_relpath_under(spec, root)
    assert rel == "specs/my.yaml"

    inputs = tmp_path / "inputs"
    written = bg.materialize(
        inputs, spec.read_text(), bg.collect_aux_files(root, exclude=[spec]),
        spec_filename=rel,
    )
    referenced = (written.parent / "../structures/t.pdb").resolve()
    assert referenced.is_file()
    assert referenced.relative_to(inputs.resolve()).as_posix() == "structures/t.pdb"


def test_spec_outside_the_aux_root_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    root.mkdir()
    with pytest.raises(bg.BoltzGenInvocationError, match="not inside the aux root"):
        bg.spec_relpath_under(tmp_path / "elsewhere.yaml", root)


def test_specbundle_carries_the_spec_relpath_through_normalize() -> None:
    b = bg.normalize_bundle(
        {"protocol": "protein-anything", "spec_yaml": "entities: []",
         "spec_relpath": "specs/my.yaml"}
    )
    assert b.spec_relpath == "specs/my.yaml"
    assert bg.normalize_bundle(b).spec_relpath == "specs/my.yaml"


def test_bundle_from_spec_file_spec_relpath_defaults_to_the_bare_name(tmp_path: Path) -> None:
    d = tmp_path / "miniprotein"
    d.mkdir()
    (d / "s.yaml").write_text("entities: []\n")
    (d / "t.pdb").write_bytes(b"ATOM\n")
    b = bg.bundle_from_spec_file(
        type("SF", (), {"path": d / "s.yaml", "format": "miniprotein", "n_designs": 5})()
    )
    assert b.spec_relpath == "s.yaml"
    assert sorted(b.aux_files) == ["t.pdb"]


def test_uncollectable_run_is_preserved_instead_of_lost(tmp_path: Path) -> None:
    """collect_outputs() can fail after 24 H100-hours; the tree must survive."""
    output = tmp_path / "output"
    (output / "final_ranked_designs").mkdir(parents=True)
    (output / "final_ranked_designs" / "all_designs_metrics.csv").write_text("a\n1\n")
    kept = bg._preserve_failed_run(output, "protein-anything", dest_root=str(tmp_path / "kept"))
    # commit() cannot run outside a container, so the path is reported as
    # uncommitted -- but the copy itself must have happened.
    base = kept.split(" (uncommitted")[0]
    assert (Path(base) / "final_ranked_designs" / "all_designs_metrics.csv").is_file()


def test_preserve_failed_run_never_masks_the_original_error(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    kept = bg._preserve_failed_run(missing, "peptide-anything", dest_root=str(tmp_path / "k"))
    assert "could not be preserved" in kept


def test_aux_key_normalisation_matches_extra_spec_paths() -> None:
    b = bg.normalize_bundle(
        {"protocol": "nanobody-anything", "spec_yaml": "entities: []",
         "aux_files": {"./scaffold.yaml": b"path: x.cif\n"},
         "extra_specs": ["scaffold.yaml"]}
    )
    assert sorted(b.aux_files) == ["scaffold.yaml"]


def test_ligand_suffixes_are_uploadable_and_drops_are_announced(
    tmp_path: Path, capsys
) -> None:
    (tmp_path / "t.pdb").write_bytes(b"ATOM\n")
    (tmp_path / "lig.sdf").write_bytes(b"MOL\n")
    (tmp_path / "notes.md").write_bytes(b"ignore me\n")
    got = bg.collect_aux_files(tmp_path)
    assert sorted(got) == ["lig.sdf", "t.pdb"]
    assert "notes.md" in capsys.readouterr().out


def test_uploaded_hotspots_cannot_collide_with_avoid(tmp_path: Path) -> None:
    """dataclasses.replace() runs no validation, so dispatch must re-check."""
    import yaml

    raw = yaml.safe_load((REPO_ROOT / "targets" / "pdl1.yaml").read_text())
    raw["avoid"] = [123]
    raw["hotspots"] = [56, 113]
    cfg = tmp_path / "with_avoid.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="also listed under 'avoid'"):
        bg.dispatch(config=str(cfg), hotspots="56,113,123",
                    out=str(tmp_path / "out"), dry_run=True)
