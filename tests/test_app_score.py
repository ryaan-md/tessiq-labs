"""Tests for modal/app_score.py's pure helpers.

Everything exercised here runs on macOS with no GPU, no Boltz and no network
-- the module's heavy work (`score_batch`, `main`) is a GPU path and is
structural-only, same as the other two Modal apps' tests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "modal" / "app_score.py"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("tessiq_app_score", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sc = _load()


def test_fasta_binder_is_chain_a_target_is_chain_b() -> None:
    text = sc._fasta("ACDE", "MKT")
    assert text == ">A|protein|empty\nACDE\n>B|protein|empty\nMKT\n"


def test_fasta_custom_chain_ids() -> None:
    text = sc._fasta("ACDE", "MKT", binder_id="X", target_id="Y")
    assert ">X|protein|empty" in text
    assert ">Y|protein|empty" in text


# --- partition_scored: the score_error accounting ---------------------------


def test_partition_scored_splits_ok_from_failed() -> None:
    scored = [
        {"design_id": "a", "sequence": "ACDE"},
        {"design_id": "b", "score_error": "RuntimeError: boltz predict failed"},
        {"design_id": "c", "sequence": "GHIK"},
    ]
    ok, failed = sc.partition_scored(scored)
    assert [r["design_id"] for r in ok] == ["a", "c"]
    assert failed == [{"design_id": "b", "score_error": "RuntimeError: boltz predict failed"}]


def test_partition_scored_failed_rows_carry_only_id_and_error() -> None:
    """A failed fold keeps `_traceback` out of score_errors.json -- the
    count must stay visible, not become a second dumping ground."""
    scored = [
        {
            "design_id": "b",
            "sequence": "ACDE",
            "score_error": "boom",
            "_traceback": "very long traceback text" * 50,
        }
    ]
    _, failed = sc.partition_scored(scored)
    assert failed == [{"design_id": "b", "score_error": "boom"}]


def test_partition_scored_all_ok() -> None:
    scored = [{"design_id": "a"}, {"design_id": "b"}]
    ok, failed = sc.partition_scored(scored)
    assert ok == scored
    assert failed == []


def test_partition_scored_all_failed() -> None:
    scored = [{"design_id": "a", "score_error": "e1"}, {"design_id": "b", "score_error": "e2"}]
    ok, failed = sc.partition_scored(scored)
    assert ok == []
    assert len(failed) == 2


def test_partition_scored_empty() -> None:
    assert sc.partition_scored([]) == ([], [])


# --- _score_chunks / _resume_chunks: the 2026-11-28 disconnect fix ----------


class _FakeCall:
    def __init__(self, object_id: str, result):
        self.object_id = object_id
        self._result = result

    def get(self, timeout=None, *, index=0):
        return self._result


def test_score_chunks_spawns_everything_before_waiting_on_any(tmp_path, monkeypatch) -> None:
    """Preserves .map()'s concurrency: every chunk must be dispatched before
    this blocks on the first result, or chunks would run one at a time."""
    spawned_order: list[int] = []
    waited_order: list[int] = []

    def fake_spawn(designs, target_sequence):
        i = designs[0]["i"]
        spawned_order.append(i)

        class _Call(_FakeCall):
            def get(self, timeout=None, *, index=0):
                waited_order.append(i)
                return [{"design_id": f"d{i}"}]

        return _Call(f"fc-{i}", None)

    monkeypatch.setattr(sc.score_batch, "spawn", fake_spawn)

    chunks = [[{"i": i}] for i in range(4)]
    scored = sc._score_chunks(chunks, "TARGETSEQ", tmp_path / "pending")

    assert spawned_order == [0, 1, 2, 3]  # all spawned first
    assert waited_order == [0, 1, 2, 3]  # then waited on, in order
    assert [r["design_id"] for r in scored] == ["d0", "d1", "d2", "d3"]


def test_score_chunks_cleans_up_call_id_files_on_success(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        sc.score_batch, "spawn",
        lambda designs, target_sequence: _FakeCall("fc-x", [{"design_id": "d"}]),
    )
    pending_dir = tmp_path / "pending"
    sc._score_chunks([[{"i": 0}]], "SEQ", pending_dir)
    assert list(pending_dir.glob("*.call_id")) == []


def test_score_chunks_saves_call_id_before_the_first_get(tmp_path, monkeypatch) -> None:
    pending_dir = tmp_path / "pending"
    seen = {}

    def fake_spawn(designs, target_sequence):
        class _Call(_FakeCall):
            def get(self, timeout=None, *, index=0):
                seen["files_at_get_time"] = sorted(p.name for p in pending_dir.glob("*.call_id"))
                return [{"design_id": "d0"}]

        return _Call("fc-only", None)

    monkeypatch.setattr(sc.score_batch, "spawn", fake_spawn)
    sc._score_chunks([[{"i": 0}]], "SEQ", pending_dir)
    assert seen["files_at_get_time"] == ["chunk_0000.call_id"]


def test_resume_chunks_fetches_every_pending_call(tmp_path, monkeypatch) -> None:
    pending_dir = tmp_path / "pending"
    pending_dir.mkdir()
    (pending_dir / "chunk_0000.call_id").write_text("fc-a")
    (pending_dir / "chunk_0001.call_id").write_text("fc-b")

    results = {"fc-a": [{"design_id": "a"}], "fc-b": [{"design_id": "b"}]}

    class _FakeFunctionCall:
        @classmethod
        def from_id(cls, function_call_id):
            return _FakeCall(function_call_id, results[function_call_id])

    import modal as modal_pkg

    monkeypatch.setattr(modal_pkg, "FunctionCall", _FakeFunctionCall)

    scored = sc._resume_chunks(sorted(pending_dir.glob("*.call_id")))

    assert [r["design_id"] for r in scored] == ["a", "b"]
    assert list(pending_dir.glob("*.call_id")) == []


# --- main(resume=True): the end-to-end recovery path ------------------------


#
# No main()-level integration test here: app_score.py's outdir is always
# repo/out/<campaign>, with no --out override (unlike the other two apps),
# so a test exercising it for real would have to write into (and clean up)
# the actual repo's out/ directory -- too risky while a real campaign may
# be using that same path concurrently. _score_chunks/_resume_chunks above
# cover the same logic in isolation; main() just wires them together.


# --- the scoring parameters: cutoffs, the target MSA, the kept matrices -----
#
# Added 2026-11-29. These are the two divergences from the organisers' own
# published scoring pipeline that change the number they rank entrants on.
# Nothing here folds anything; what is covered is everything that decides
# *what* the GPU is asked to do and *what* comes back recorded.

import ast  # noqa: E402
import json  # noqa: E402

import pytest  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import ScoringSpec, load_config  # noqa: E402

PDL1_CHAIN_A = (
    "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRA"
    "RLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA"
)


def _write_config(tmp_path: Path, scoring: dict | None) -> Path:
    body = {
        "name": "t",
        "target": {
            "structure": "targets/structures/pdl1.pdb",
            "chain": "A",
            "numbering": "author",
        },
        "hotspots": [56],
        "binders": [{"format": "miniprotein", "n_designs": 1}],
    }
    if scoring is not None:
        body["scoring"] = scoring
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(body))
    return path


def _declared_args(func_name: str) -> list[str]:
    """Argument names of a function in modal/app_score.py, read from source.

    Read with ast rather than inspect because `@app.function` replaces the
    function with a modal.Function object, which is not introspectable as a
    callable and whose private accessors change between modal versions.
    """
    tree = ast.parse(MODULE_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return [a.arg for a in node.args.args]
    raise AssertionError(f"modal/app_score.py defines no {func_name}")


# --- the Boltz FASTA's MSA slot ---------------------------------------------


def test_fasta_without_an_msa_is_unchanged() -> None:
    """The no-MSA form has to stay byte-identical: it is what every record
    scored before this existed was folded from."""
    assert sc._fasta("AAA", "BBB") == (
        ">A|protein|empty\nAAA\n>B|protein|empty\nBBB\n"
    )


def test_fasta_puts_the_alignment_on_the_target_record_only() -> None:
    """The binder is de novo -- nothing to align it to -- and the organisers'
    notebook passes `empty` for it too."""
    text = sc._fasta("AAA", "BBB", target_msa="/work/target_msa.a3m")
    assert text == ">A|protein|empty\nAAA\n>B|protein|/work/target_msa.a3m\nBBB\n"


def test_fasta_accepts_a_path_object() -> None:
    text = sc._fasta("AAA", "BBB", target_msa=Path("/work/target_msa.a3m"))
    assert "|/work/target_msa.a3m" in text


# --- MSA provenance in the record ------------------------------------------


def test_no_msa_records_it_explicitly_rather_than_omitting_it() -> None:
    assert sc._msa_provenance(None, "") == {
        "target_msa": None,
        "target_msa_sha256": None,
        "target_msa_n_seqs": 0,
    }


def test_msa_provenance_digests_the_text_actually_folded() -> None:
    text = ">101\nAFT\n>h1\nAFS\n>h2\nAFA\n"
    got = sc._msa_provenance(text, "pdl1_demo.a3m")
    assert got["target_msa"] == "pdl1_demo.a3m"
    assert got["target_msa_n_seqs"] == 3
    # The digest is of the text, so an edited alignment cannot pass unnoticed.
    assert got["target_msa_sha256"] != sc._msa_provenance(
        text + ">h3\nAFG\n", "pdl1_demo.a3m"
    )["target_msa_sha256"]


def test_unnamed_but_supplied_msa_is_still_flagged() -> None:
    assert sc._msa_provenance(">101\nAFT\n", "")["target_msa"] == "(supplied, unnamed)"


def test_a_real_scored_row_is_accepted_by_designrecord() -> None:
    """Regression: score_batch + main write scoring-provenance fields
    (ipsae_pae_cutoff, ipsae_dist_cutoff, target_msa*, prediction_path) into
    records.jsonl, and run.py::load_records rejects unknown fields. If these
    are not DesignRecord fields, `select` crashes AFTER the paid GPU run. No
    test bridged score output to DesignRecord before this, so the suite stayed
    green while the real pipeline was broken."""
    from selection import DesignRecord

    rec = {
        "design_id": "boltzgen_miniprotein_x",
        "sequence": "ACDEFGHIKLMNPQRSTVWY",
        "binder_format": "miniprotein",
        "generator": "boltzgen",
        "ipsae_min": 0.5,
        "ipsae_max": 0.6,
        "ipsae_binder_to_target": 0.6,
        "ipsae_target_to_binder": 0.5,
        "ipsae_source": "boltz2+ipsae.py",
        "ipsae_pae_cutoff": 15.0,
        "ipsae_dist_cutoff": 15.0,
        "iptm": 0.7,
        "pdockq": 0.5,
        "pdockq2": 0.5,
        "lis": 0.4,
        "structure_path": "out/gc_5ljy/scored/structures/x.cif",
        "prediction_path": "out/gc_5ljy/scored/predictions/x.npz",
        **sc._msa_provenance(">q\nACDE\n", "gc_5ljy.a3m"),
    }
    fields = set(DesignRecord.__dataclass_fields__)
    assert set(rec) <= fields, sorted(set(rec) - fields)
    DesignRecord(**rec)


# --- record scrubbing ------------------------------------------------------


def test_public_record_drops_the_private_carriers() -> None:
    rec = {
        "design_id": "d1",
        "ipsae_min": 0.7,
        "_cif": "data_x",
        "_prediction_npz": b"\x00\x01",
        "_traceback": "boom",
    }
    assert sc._public_record(rec) == {"design_id": "d1", "ipsae_min": 0.7}


def test_public_record_leaves_the_input_untouched() -> None:
    rec = {"design_id": "d1", "_cif": "x"}
    sc._public_record(rec)
    assert "_cif" in rec


def test_prediction_bytes_would_not_survive_json() -> None:
    """Why _public_record exists at all: the bundle is bytes, and json.dumps
    raises on bytes rather than dropping them."""
    with pytest.raises(TypeError):
        json.dumps({"_prediction_npz": b"\x00"})


# --- the alignment-vs-target check -----------------------------------------


def test_no_configured_msa_means_single_sequence_mode(tmp_path) -> None:
    cfg = load_config(_write_config(tmp_path, None))
    assert sc.load_target_msa(cfg, PDL1_CHAIN_A) == (None, "")


def test_matching_alignment_is_accepted(tmp_path) -> None:
    msa = tmp_path / "target.a3m"
    msa.write_text(f">101\n{PDL1_CHAIN_A}\n>h1\n{PDL1_CHAIN_A}\n")
    cfg = load_config(_write_config(tmp_path, {"target_msa": str(msa)}))

    text, name = sc.load_target_msa(cfg, PDL1_CHAIN_A)

    assert name == "target.a3m"
    assert text == msa.read_text()


def test_alignment_of_a_different_protein_aborts(tmp_path) -> None:
    """Boltz would accept this and fold happily; every score would then come
    from an alignment of something else. Nothing downstream could detect it."""
    msa = tmp_path / "target.a3m"
    msa.write_text(">101\nMKTAYIAKQRQISFVKSHFSRQ\n")
    cfg = load_config(_write_config(tmp_path, {"target_msa": str(msa)}))

    with pytest.raises(SystemExit, match="does not describe this target"):
        sc.load_target_msa(cfg, PDL1_CHAIN_A)


def test_alignment_truncated_by_one_residue_aborts(tmp_path) -> None:
    """Same length is not the same sequence, and an off-by-one target is
    exactly what a hand-edited alignment produces."""
    msa = tmp_path / "target.a3m"
    msa.write_text(f">101\n{PDL1_CHAIN_A[:-1]}\n")
    cfg = load_config(_write_config(tmp_path, {"target_msa": str(msa)}))

    with pytest.raises(SystemExit, match="does not describe this target"):
        sc.load_target_msa(cfg, PDL1_CHAIN_A)


# --- cutoff plumbing -------------------------------------------------------


def test_score_batch_exposes_the_cutoffs_and_the_alignment() -> None:
    args = _declared_args("score_batch")
    for name in ("pae_cutoff", "dist_cutoff", "target_msa_a3m", "target_msa_name"):
        assert name in args, f"score_batch no longer takes {name}"


def test_rescore_batch_exposes_the_cutoffs() -> None:
    args = _declared_args("rescore_batch")
    assert "pae_cutoff" in args
    assert "dist_cutoff" in args


def test_score_batch_defaults_agree_with_the_config_defaults() -> None:
    """score_batch repeats the defaults because it is also the module that
    runs inside the container. If ScoringSpec moves and this does not, a
    direct score_batch call would silently score at a different cutoff."""
    spec = ScoringSpec()
    assert sc.DEFAULT_PAE_CUTOFF == spec.pae_cutoff
    assert sc.DEFAULT_DIST_CUTOFF == spec.dist_cutoff

    tree = ast.parse(MODULE_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "score_batch",
            "rescore_batch",
        ):
            names = [a.arg for a in node.args.args]
            defaults = dict(
                zip(names[len(names) - len(node.args.defaults) :], node.args.defaults)
            )
            for arg, const in (
                ("pae_cutoff", "DEFAULT_PAE_CUTOFF"),
                ("dist_cutoff", "DEFAULT_DIST_CUTOFF"),
            ):
                node_default = defaults[arg]
                assert isinstance(node_default, ast.Name), (
                    f"{node.name}({arg}=...) should default to {const}"
                )
                assert node_default.id == const


def test_score_chunks_forwards_the_scoring_parameters(tmp_path, monkeypatch) -> None:
    """The cutoffs and the alignment have to survive the spawn/resume
    dispatch, or a campaign's `scoring:` block would be read and then
    dropped on the floor."""
    seen: list[dict] = []

    class _Call:
        object_id = "fc-x"

        def get(self):
            return [{"design_id": "d"}]

    def _spawn(**kwargs):
        seen.append(kwargs)
        return _Call()

    monkeypatch.setattr(sc.score_batch, "spawn", _spawn)

    sc._score_chunks(
        [[{"design_id": "d"}]],
        "SEQ",
        tmp_path / "pending",
        score_kwargs={
            "pae_cutoff": 10.0,
            "dist_cutoff": 10.0,
            "target_msa_a3m": ">101\nSEQ\n",
            "target_msa_name": "t.a3m",
        },
    )

    assert seen[0]["pae_cutoff"] == 10.0
    assert seen[0]["dist_cutoff"] == 10.0
    assert seen[0]["target_msa_name"] == "t.a3m"


def test_score_chunks_without_scoring_parameters_still_works(tmp_path, monkeypatch) -> None:
    """--resume and any other caller that passes nothing must keep working."""
    seen: list[dict] = []

    class _Call:
        object_id = "fc-x"

        def get(self):
            return []

    monkeypatch.setattr(
        sc.score_batch, "spawn", lambda **kw: (seen.append(kw), _Call())[1]
    )

    sc._score_chunks([[{"design_id": "d"}]], "SEQ", tmp_path / "pending")

    assert set(seen[0]) == {"designs", "target_sequence"}


def test_the_image_does_not_reintroduce_the_unbuildable_numpy_pin() -> None:
    """boltz 2.2.0 requires numpy>=1.26,<2.0. Asking for anything else makes
    the image unbuildable -- pip exits non-zero during the build and no fold
    ever starts."""
    source = MODULE_PATH.read_text()
    assert '"numpy>=1.26,<2.0"' in source


def test_app_score_still_has_exactly_one_local_entrypoint() -> None:
    """`make score` and the hints run.py prints are plain
    `modal run modal/app_score.py`, with no `::name`. Modal refuses that as
    soon as the file registers a second local entrypoint, which is why the
    rescore and MSA tools live in modal/app_score_tools.py.
    """
    tree = ast.parse(MODULE_PATH.read_text())
    entrypoints = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "local_entrypoint"
            for d in node.decorator_list
        )
    ]
    assert entrypoints == ["main"]


# --- modal/app_score_tools.py wiring (structure only, no network/GPU) ------


@pytest.fixture(scope="module")
def score_tools():
    """One load per module: re-executing it would re-register its entrypoints
    on an already-cached app_score App and trip modal's duplicate-name error.
    """
    module_path = REPO_ROOT / "modal" / "app_score_tools.py"
    spec = importlib.util.spec_from_file_location("tessiq_app_score_tools", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_score_tools_reuse_the_scoring_app_and_its_functions(score_tools) -> None:
    app_score = sys.modules["app_score"]

    # The same Function objects, so a rescore runs the same ipsae.py in the
    # same image as the original score -- not a second implementation.
    assert score_tools.rescore_batch is app_score.rescore_batch
    assert score_tools.fetch_target_msa is app_score.fetch_target_msa
    assert score_tools.app is app_score.app


def test_score_tools_entrypoints_have_distinct_names(score_tools) -> None:
    assert score_tools.rescore.info.function_name == "rescore"
    assert score_tools.fetch_msa.info.function_name == "fetch_msa"
