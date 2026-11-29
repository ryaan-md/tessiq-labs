"""Tests for pipeline/diversity.py.

Includes one test per upstream trap the module defends against (TOOL_FACTS 2):
BoltzGen ships sequences only in CSV, 'NA' is a real sequence that pandas
destroys, 'designed_chain_sequence' is colon-joined, and any 'X' in a sequence
is something BoltzGen's always-on filter should already have rejected.

The structural ("fold-level") tests below need the optional `tmtools`
package; they skip (not fail) when it is not installed, so `make test` stays
green either way -- `pip install tmtools` to actually exercise them.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.StructureBuilder import StructureBuilder
from Bio.SeqUtils import seq3

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import diversity  # noqa: E402
from config import DiversitySpec  # noqa: E402
from diversity import (  # noqa: E402
    DiversityError,
    cluster,
    fold_cluster,
    identity,
    identity_matrix,
    report,
    select_diverse,
    structural_backend_available,
    structural_identity,
)

AA = "ACDEFGHIKLMNPQRSTVWY"

requires_tmtools = pytest.mark.skipif(
    not structural_backend_available(), reason="tmtools is not installed"
)


# --- structural fixtures -----------------------------------------------------
#
# Real synthetic backbones with a KNOWN structural relationship, written as
# minimal CA-only PDB files: an idealized alpha helix, the same helix with
# small coordinate noise (same fold), and an unrelated random-walk backbone
# of the same length (a different fold). No network access, no reference
# database, no real structure file needed.


def _helix_coords(n: int, rise: float = 1.5, radius: float = 2.3, turn_deg: float = 100.0) -> np.ndarray:
    coords = []
    for i in range(n):
        theta = np.radians(turn_deg * i)
        coords.append((radius * np.cos(theta), radius * np.sin(theta), rise * i))
    return np.array(coords)


def _random_walk_coords(n: int, seed: int, step: float = 3.8) -> np.ndarray:
    rng = random.Random(seed)
    pts = [np.zeros(3)]
    for _ in range(n - 1):
        v = np.array([rng.uniform(-1, 1) for _ in range(3)])
        pts.append(pts[-1] + v / np.linalg.norm(v) * step)
    return np.array(pts)


def _write_ca_pdb(path: Path, coords: np.ndarray, seq: str, chain_id: str = "A") -> Path:
    sb = StructureBuilder()
    sb.init_structure("s")
    sb.init_model(0)
    sb.init_chain(chain_id)
    sb.init_seg(" ")
    for i, (xyz, aa) in enumerate(zip(coords, seq), start=1):
        sb.init_residue(seq3(aa).upper(), " ", i, " ")
        sb.init_atom("CA", xyz, 0.0, 1.0, " ", "CA", element="C")
    io = PDBIO()
    io.set_structure(sb.get_structure())
    io.save(str(path))
    return path


@pytest.fixture
def folds(tmp_path):
    """Three CA-trace structures: helix, a near-copy of it, and an unrelated fold."""
    n = 40
    seq = (AA * 2)[:n]
    helix = _helix_coords(n)
    helix_noisy = helix + np.random.default_rng(0).normal(0, 0.3, helix.shape)
    other = _random_walk_coords(n, seed=1)
    return {
        "helix": _write_ca_pdb(tmp_path / "helix.pdb", helix, seq),
        "helix_noisy": _write_ca_pdb(tmp_path / "helix_noisy.pdb", helix_noisy, seq),
        "other_fold": _write_ca_pdb(tmp_path / "other_fold.pdb", other, seq),
    }


def _random_seq(seed: int, length: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AA) for _ in range(length))


def _mutate(seq: str, seed: int, n_mut: int) -> str:
    rng = random.Random(seed)
    chars = list(seq)
    for pos in rng.sample(range(len(seq)), n_mut):
        chars[pos] = rng.choice([a for a in AA if a != chars[pos]])
    return "".join(chars)


FAMILY_A = _random_seq(11, 64)
FAMILY_B = _random_seq(22, 64)
FAMILY_C = _random_seq(33, 64)

THREE_FAMILIES = [
    FAMILY_A,
    _mutate(FAMILY_A, 101, 4),
    _mutate(FAMILY_A, 102, 6),
    FAMILY_B,
    _mutate(FAMILY_B, 201, 4),
    FAMILY_C,
    _mutate(FAMILY_C, 301, 5),
]


# --- identity ---------------------------------------------------------------


def test_identity_of_self_is_one():
    assert identity(FAMILY_A, FAMILY_A) == 1.0


def test_identity_is_symmetric_and_bounded():
    for a, b in [(FAMILY_A, FAMILY_B), (FAMILY_A, FAMILY_A[:20])]:
        forward, backward = identity(a, b), identity(b, a)
        assert forward == backward
        assert 0.0 <= forward <= 1.0


def test_identity_normalizes_by_shorter_sequence():
    """A peptide contained in a miniprotein is 100% identical, not 31%."""
    peptide = FAMILY_A[10:30]
    assert identity(peptide, FAMILY_A) == pytest.approx(1.0)


def test_unrelated_sequences_are_far_below_the_cluster_threshold():
    assert identity(FAMILY_A, FAMILY_B) < 0.5
    assert identity(FAMILY_A, FAMILY_C) < 0.5
    assert identity(FAMILY_B, FAMILY_C) < 0.5


def test_identity_caches():
    diversity._identity_ordered.cache_clear()
    identity(FAMILY_A, FAMILY_B)
    identity(FAMILY_B, FAMILY_A)
    identity(FAMILY_A, FAMILY_B)
    info = diversity._identity_ordered.cache_info()
    assert info.misses == 1
    assert info.hits == 2


def test_identity_matrix_shape_symmetry_and_diagonal():
    m = identity_matrix(THREE_FAMILIES)
    n = len(THREE_FAMILIES)
    assert m.shape == (n, n)
    assert np.allclose(m, m.T)
    assert np.allclose(np.diag(m), 1.0)
    assert ((m >= 0.0) & (m <= 1.0)).all()


# --- clustering -------------------------------------------------------------


def test_three_obvious_clusters():
    ids = cluster(THREE_FAMILIES, 0.60)
    assert len(set(ids)) == 3
    assert ids == [0, 0, 0, 1, 1, 2, 2]


def test_cluster_ids_follow_input_order():
    shuffled = [THREE_FAMILIES[3], THREE_FAMILIES[0], THREE_FAMILIES[4]]
    assert cluster(shuffled, 0.60) == [0, 1, 0]


def test_a_short_sequence_cannot_merge_distinct_families():
    """Shorter-length normalization makes tiny peptides look similar to
    everything; full transitive closure would collapse real families."""
    ids = cluster(THREE_FAMILIES + ["NA"], 0.60)
    assert ids[:7] == [0, 0, 0, 1, 1, 2, 2]
    assert len(set(ids[:7])) == 3


def test_cluster_is_deterministic():
    assert cluster(THREE_FAMILIES, 0.60) == cluster(THREE_FAMILIES, 0.60)


def test_threshold_must_be_a_fraction_not_a_percentage():
    with pytest.raises(DiversityError, match="0.60"):
        cluster(THREE_FAMILIES, 60)
    with pytest.raises(DiversityError):
        cluster(THREE_FAMILIES, 0.0)


# --- upstream traps ---------------------------------------------------------


def test_na_is_a_valid_amino_acid_sequence():
    """'NA' is Asn-Ala and must survive; only pandas thinks it is missing."""
    assert identity("NA", "NA") == 1.0


def test_nan_sequence_raises_and_names_the_csv_trap():
    with pytest.raises(DiversityError, match="read_metrics_table"):
        identity(float("nan"), FAMILY_A)


def test_chain_joined_sequence_is_rejected():
    """designed_chain_sequence joins chains with ':'; that is the wrong column."""
    with pytest.raises(DiversityError, match="designed_chain_sequence"):
        identity(f"{FAMILY_A}:{FAMILY_B}", FAMILY_A)


def test_x_residue_is_rejected():
    with pytest.raises(DiversityError, match=r"\['X'\]"):
        identity(FAMILY_A[:-1] + "X", FAMILY_A)


def test_lowercase_sequence_is_rejected_not_coerced():
    with pytest.raises(DiversityError):
        identity(FAMILY_A.lower(), FAMILY_A)


def test_read_rows_does_not_coerce_NA(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("designed_sequence,design_ipsae_min\nNA,0.7\n")
    rows = diversity._read_rows(csv_path, ["designed_sequence", "design_ipsae_min"])
    assert rows[0]["designed_sequence"] == "NA"


def test_read_rows_names_missing_columns(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("designed_sequence\nNA\n")
    with pytest.raises(DiversityError, match="design_ipsae_min"):
        diversity._read_rows(csv_path, ["designed_sequence", "design_ipsae_min"])


def test_nan_score_raises():
    recs = [_rec(FAMILY_A, float("nan"), "miniprotein")]
    with pytest.raises(DiversityError, match="not finite"):
        select_diverse(
            recs, 1, score_key="score", seq_key="seq", format_key="fmt",
            spec=DiversitySpec(),
        )


# --- report -----------------------------------------------------------------


def test_report_fields():
    formats = ["miniprotein"] * 5 + ["peptide"] * 2
    rep = report(THREE_FAMILIES, formats, 0.60)
    assert rep.n_sequences == 7
    assert rep.n_clusters == 3
    assert rep.largest_cluster == 3
    assert rep.per_format_counts == {"miniprotein": 5, "peptide": 2}
    assert rep.length_range == (64, 64)
    assert 0.0 <= rep.mean_pairwise_identity <= rep.max_pairwise_identity <= 1.0
    assert sum(rep.identity_histogram.values()) == 7 * 6 // 2
    assert len(rep.identity_histogram) == 10
    assert rep.to_dict()["length_range"] == [64, 64]


def test_report_single_sequence_has_no_pairs():
    rep = report([FAMILY_A], ["miniprotein"], 0.60)
    assert rep.n_clusters == 1
    assert rep.mean_pairwise_identity == 0.0
    assert sum(rep.identity_histogram.values()) == 0


def test_report_identical_pair_lands_in_top_decile():
    rep = report([FAMILY_A, FAMILY_A], ["miniprotein"] * 2, 0.60)
    assert rep.identity_histogram["0.9-1.0"] == 1
    assert rep.max_pairwise_identity == 1.0


def test_report_rejects_mismatched_formats():
    with pytest.raises(DiversityError, match="parallel"):
        report(THREE_FAMILIES, ["miniprotein"], 0.60)


def test_report_rejects_empty_input():
    with pytest.raises(DiversityError, match="filter cascade"):
        report([], [], 0.60)


# --- selection --------------------------------------------------------------


def _rec(seq: str, score: float, fmt: str, **extra) -> dict:
    return {"seq": seq, "score": score, "fmt": fmt, **extra}


def _select(records, n, spec, **kw):
    return select_diverse(
        records, n, score_key="score", seq_key="seq", format_key="fmt",
        spec=spec, **kw,
    )


def _one_family(n_members: int, base_seed: int) -> list[str]:
    base = _random_seq(base_seed, 64)
    return [base] + [_mutate(base, base_seed * 1000 + i, 3) for i in range(n_members - 1)]


def test_respects_max_per_cluster():
    fam_a = _one_family(5, 41)
    fam_b = _one_family(5, 42)
    records = [_rec(s, 0.90 - i * 0.01, "miniprotein") for i, s in enumerate(fam_a)]
    records += [_rec(s, 0.70 - i * 0.01, "miniprotein") for i, s in enumerate(fam_b)]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=2, min_formats=1)
    picked = _select(records, 4, spec)
    assert len(picked) == 4
    counts: dict[int, int] = {}
    for r in picked:
        counts[r["cluster_id"]] = counts.get(r["cluster_id"], 0) + 1
    assert set(counts.values()) == {2}
    # Best of each cluster is taken first, then backfilled.
    reasons = {r["selection_reason"] for r in picked}
    assert reasons == {"top_of_cluster", "backfill"}


def test_cap_is_relaxed_only_to_fill_remaining_slots():
    """One cluster of 4 and n=3 with a cap of 2 must still return 3."""
    records = [
        _rec(s, 0.90 - i * 0.01, "miniprotein")
        for i, s in enumerate(_one_family(4, 51))
    ]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=2, min_formats=1)
    picked = _select(records, 3, spec)
    assert len(picked) == 3
    assert {r["cluster_id"] for r in picked} == {0}


def test_format_quota_honoured_for_a_rare_low_scoring_format():
    records = [
        _rec(s, 0.90 - i * 0.05, "miniprotein")
        for i, s in enumerate(
            [_random_seq(seed, 64) for seed in (61, 62, 63, 64)]
        )
    ]
    rare = _random_seq(65, 24)
    records.append(_rec(rare, 0.10, "peptide"))
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=2)

    picked = _select(records, 3, spec)
    assert len(picked) == 3
    assert {r["fmt"] for r in picked} == {"miniprotein", "peptide"}
    quota = [r for r in picked if r["selection_reason"] == "format_quota"]
    assert len(quota) == 1
    assert quota[0]["seq"] == rare
    # The quota displaced the weakest selected miniprotein (0.80), not a
    # stronger one: the four miniproteins score 0.90/0.85/0.80/0.75.
    assert [r["score"] for r in picked] == [0.90, 0.85, 0.10]


def test_format_quota_needs_no_eviction_when_slots_remain():
    records = [
        _rec(_random_seq(seed, 64), 0.9 - 0.1 * i, "miniprotein")
        for i, seed in enumerate((71, 72))
    ]
    records.append(_rec(_random_seq(73, 24), 0.05, "peptide"))
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=2)
    picked = _select(records, 5, spec)
    assert len(picked) == 3
    assert {r["fmt"] for r in picked} == {"miniprotein", "peptide"}
    assert all(r["selection_reason"] == "top_of_cluster" for r in picked)


def test_format_quota_not_invented_when_input_lacks_formats():
    records = [
        _rec(_random_seq(seed, 64), 0.9, "miniprotein") for seed in (81, 82, 83)
    ]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=3)
    picked = _select(records, 3, spec)
    assert len(picked) == 3
    assert {r["fmt"] for r in picked} == {"miniprotein"}


def test_never_returns_more_than_n():
    records = [
        _rec(_random_seq(seed, 64), 0.5 + seed / 1000, "miniprotein")
        for seed in range(90, 100)
    ]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=2, min_formats=2)
    for n in (1, 2, 3, 7, 10, 25):
        picked = _select(records, n, spec)
        assert len(picked) == min(n, len(records))


def test_returns_everything_when_n_exceeds_input():
    records = [_rec(_random_seq(seed, 64), 0.5, "miniprotein") for seed in (1, 2, 3)]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=1)
    assert len(_select(records, 50, spec)) == 3


def test_deterministic_across_two_runs():
    records = [
        _rec(s, 0.8, "miniprotein" if i % 2 else "peptide")
        for i, s in enumerate(THREE_FAMILIES)
    ]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=2, min_formats=2)
    first = _select(records, 4, spec)
    second = _select(records, 4, spec)
    assert first == second
    assert [r["seq"] for r in first] == [r["seq"] for r in second]


def test_ties_break_on_input_order():
    records = [_rec(_random_seq(seed, 64), 0.5, "miniprotein") for seed in (1, 2, 3)]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=1)
    picked = _select(records, 2, spec)
    assert [r["seq"] for r in picked] == [records[0]["seq"], records[1]["seq"]]


def test_higher_is_better_false_inverts_ranking():
    seqs = [_random_seq(seed, 64) for seed in (111, 112, 113)]
    records = [_rec(s, score, "miniprotein") for s, score in zip(seqs, [10.0, 1.0, 5.0])]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=1)
    picked = _select(records, 2, spec, higher_is_better=False)
    assert [r["score"] for r in picked] == [1.0, 5.0]


def test_input_records_are_not_mutated():
    records = [_rec(_random_seq(1, 64), 0.5, "miniprotein")]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=1, min_formats=1)
    _select(records, 1, spec)
    assert "cluster_id" not in records[0]
    assert "selection_reason" not in records[0]


def test_every_record_is_annotated_with_a_known_reason():
    records = [
        _rec(_random_seq(seed, 64), 0.5 + seed / 100, "miniprotein")
        for seed in range(120, 126)
    ]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=2, min_formats=1)
    for r in _select(records, 4, spec):
        assert r["selection_reason"] in diversity.SELECTION_REASONS
        assert isinstance(r["cluster_id"], int)


def test_missing_key_names_the_record_and_key():
    records = [{"seq": FAMILY_A, "fmt": "miniprotein"}]
    with pytest.raises(DiversityError, match=r"records\[0\]: missing key 'score'"):
        _select(records, 1, DiversitySpec())


def test_bad_spec_values_fail_loudly():
    records = [_rec(FAMILY_A, 0.5, "miniprotein")]
    with pytest.raises(DiversityError, match="max_per_cluster"):
        _select(records, 1, DiversitySpec(max_per_cluster=0))
    with pytest.raises(DiversityError, match="n: must be >= 1"):
        _select(records, 0, DiversitySpec())


def test_empty_input_selects_nothing():
    assert _select([], 5, DiversitySpec()) == []


# --- structural identity: the measure itself --------------------------------


@requires_tmtools
def test_structural_identity_of_self_is_one(folds):
    assert structural_identity(folds["helix"], folds["helix"]) == 1.0


@requires_tmtools
def test_structural_identity_distinguishes_a_known_relationship(folds):
    """A near-copy of a fold must score far higher than an unrelated fold."""
    same_fold = structural_identity(folds["helix"], folds["helix_noisy"])
    different_fold = structural_identity(folds["helix"], folds["other_fold"])
    assert same_fold > 0.8
    assert different_fold < 0.5
    assert same_fold > different_fold


@requires_tmtools
def test_structural_identity_is_symmetric(folds):
    forward = structural_identity(folds["helix"], folds["other_fold"])
    backward = structural_identity(folds["other_fold"], folds["helix"])
    assert forward == backward


@requires_tmtools
def test_structural_identity_rejects_unrecognized_format(tmp_path):
    a = tmp_path / "a.xyz"
    b = tmp_path / "b.xyz"
    a.write_text("not a structure")
    b.write_text("also not a structure")
    with pytest.raises(DiversityError, match="unrecognized structure format"):
        structural_identity(a, b)


def test_structural_identity_raises_when_tmtools_missing(monkeypatch, folds):
    monkeypatch.setattr(diversity, "tmtools", None)
    with pytest.raises(DiversityError, match="tmtools is not installed"):
        structural_identity(folds["helix"], folds["helix_noisy"])


# --- fold_cluster: composing with sequence clustering ------------------------


@requires_tmtools
def test_fold_cluster_merges_different_sequence_clusters_that_fold_alike(folds):
    # Two sequence-distinct families (so cluster() keeps them separate), but
    # every member's structure is the same fold.
    seqs = [FAMILY_A, _mutate(FAMILY_A, 401, 4), FAMILY_B, _mutate(FAMILY_B, 402, 4)]
    seq_ids = cluster(seqs, 0.60)
    assert len(set(seq_ids)) == 2  # distinct sequence families, as expected

    paths = [str(folds["helix"]), str(folds["helix"]), str(folds["helix_noisy"]), str(folds["helix_noisy"])]
    result = fold_cluster(seq_ids, paths, threshold=0.5)
    assert result.computed
    assert len(set(result.fold_ids)) == 1  # merged into one fold group
    assert result.n_structures == 4


@requires_tmtools
def test_fold_cluster_does_not_merge_different_folds(folds):
    seqs = [FAMILY_A, _mutate(FAMILY_A, 401, 4), FAMILY_B, _mutate(FAMILY_B, 402, 4)]
    seq_ids = cluster(seqs, 0.60)
    paths = [str(folds["helix"]), str(folds["helix"]), str(folds["other_fold"]), str(folds["other_fold"])]
    result = fold_cluster(seq_ids, paths, threshold=0.5)
    assert result.computed
    assert len(set(result.fold_ids)) == 2  # kept apart: genuinely different folds
    assert result.fold_ids == seq_ids


# --- fold_cluster: the missing-structure path (must degrade honestly) -------


def test_fold_cluster_not_computed_when_tmtools_missing(monkeypatch):
    monkeypatch.setattr(diversity, "tmtools", None)
    seq_ids = [0, 0, 1, 1]
    result = fold_cluster(seq_ids, ["a.pdb", "a.pdb", "b.pdb", "b.pdb"], threshold=0.5)
    assert result.computed is False
    assert result.fold_ids == seq_ids
    assert "tmtools is not installed" in result.reason


@requires_tmtools
def test_fold_cluster_not_computed_with_no_structures():
    seq_ids = [0, 0, 1, 1]
    result = fold_cluster(seq_ids, [None, "", None, None], threshold=0.5)
    assert result.computed is False
    assert result.fold_ids == seq_ids
    assert result.n_structures == 0
    assert "no predicted structures" in result.reason


@requires_tmtools
def test_fold_cluster_not_computed_with_only_one_structured_cluster(folds):
    # Only one of the two sequence clusters has any structure -- nothing to
    # compare against, so this must not invent a merge.
    seq_ids = [0, 0, 1, 1]
    paths = [str(folds["helix"]), str(folds["helix"]), None, None]
    result = fold_cluster(seq_ids, paths, threshold=0.5)
    assert result.computed is False
    assert result.fold_ids == seq_ids
    assert result.n_structures == 2


@requires_tmtools
def test_fold_cluster_ignores_a_nonexistent_structure_path(folds):
    seq_ids = [0, 1]
    paths = [str(folds["helix"]), "/no/such/file.pdb"]
    result = fold_cluster(seq_ids, paths, threshold=0.5)
    assert result.computed is False  # only one usable structure
    assert result.n_structures == 1


def test_fold_cluster_requires_parallel_lists():
    with pytest.raises(DiversityError, match="parallel"):
        fold_cluster([0, 1], ["a.pdb"], threshold=0.5)


# --- select_diverse: fold cap composes with the sequence-cluster cap -------


@requires_tmtools
def test_select_diverse_fold_cap_prefers_a_different_fold_over_a_redundant_one(folds):
    # A and B are different sequence clusters that fold the SAME way; C is a
    # third, distinct sequence cluster that folds differently.
    fam_a = _one_family(3, 41)
    fam_b = _one_family(3, 42)
    fam_c = _one_family(3, 43)
    records = (
        [_rec(s, 0.90 - i * 0.01, "miniprotein", structure=str(folds["helix"])) for i, s in enumerate(fam_a)]
        + [_rec(s, 0.70 - i * 0.01, "miniprotein", structure=str(folds["helix_noisy"])) for i, s in enumerate(fam_b)]
        + [_rec(s, 0.50 - i * 0.01, "miniprotein", structure=str(folds["other_fold"])) for i, s in enumerate(fam_c)]
    )
    spec = DiversitySpec(
        cluster_identity=0.60, max_per_cluster=3, min_formats=1,
        structural_identity=0.5, max_per_fold_cluster=2,
    )
    kwargs = dict(score_key="score", seq_key="seq", format_key="fmt", spec=spec)

    without_fold_cap = select_diverse(records, 4, **kwargs)
    with_fold_cap = select_diverse(records, 4, **kwargs, structure_key="structure")

    # Without structural awareness, plain score-order backfill takes the
    # next-best record overall: a second pick from cluster A (redundant with
    # the one already guaranteed from B). Output is rank-ordered by score.
    assert [r["seq"] for r in without_fold_cap] == [fam_a[0], fam_a[1], fam_b[0], fam_c[0]]

    # With it: one guaranteed pick per sequence cluster first (A0, B0, C0 --
    # unconditional, so the sequence-level guarantee is untouched). A and B
    # share a fold already at its cap of 2 from those two guaranteed picks,
    # so further A/B members are skipped during backfill; C's fold is only
    # at 1, so its next member is taken instead, even though it scores lower
    # than the skipped A/B candidates.
    assert [r["seq"] for r in with_fold_cap] == [fam_a[0], fam_b[0], fam_c[0], fam_c[1]]
    assert with_fold_cap[-1]["selection_reason"] == "backfill"
    fold_of_a = next(r["fold_cluster_id"] for r in with_fold_cap if r["seq"] == fam_a[0])
    fold_of_b = next(r["fold_cluster_id"] for r in with_fold_cap if r["seq"] == fam_b[0])
    fold_of_c = next(r["fold_cluster_id"] for r in with_fold_cap if r["seq"] == fam_c[0])
    assert fold_of_a == fold_of_b != fold_of_c


def test_select_diverse_without_structure_key_sets_fold_cluster_id_to_none():
    fam_a = _one_family(3, 41)
    records = [_rec(s, 0.9 - i * 0.01, "miniprotein") for i, s in enumerate(fam_a)]
    spec = DiversitySpec(cluster_identity=0.60, max_per_cluster=3, min_formats=1)
    picked = _select(records, 3, spec)
    assert all(r["fold_cluster_id"] is None for r in picked)


@requires_tmtools
def test_select_diverse_fold_cap_ignored_when_structures_missing(folds):
    """A record with no structure must never be penalized for lacking one."""
    fam_a = _one_family(3, 41)
    records = [
        _rec(s, 0.9 - i * 0.01, "miniprotein", structure=None) for i, s in enumerate(fam_a)
    ]
    spec = DiversitySpec(
        cluster_identity=0.60, max_per_cluster=3, min_formats=1, max_per_fold_cluster=1,
    )
    picked = select_diverse(
        records, 3, score_key="score", seq_key="seq", format_key="fmt", spec=spec,
        structure_key="structure",
    )
    assert len(picked) == 3
    assert all(r["fold_cluster_id"] is None for r in picked)


# --- report(): structural numbers alongside sequence numbers ---------------


def test_report_without_structure_paths_states_not_computed():
    rep = report(THREE_FAMILIES, ["miniprotein"] * 7, 0.60)
    assert rep.structural_computed is False
    assert rep.n_fold_clusters is None
    assert rep.largest_fold_cluster is None
    assert rep.structural_reason != ""


@requires_tmtools
def test_report_includes_structural_fields_when_available(folds):
    seqs = [FAMILY_A, _mutate(FAMILY_A, 401, 4), FAMILY_B, _mutate(FAMILY_B, 402, 4)]
    paths = [str(folds["helix"]), str(folds["helix"]), str(folds["helix_noisy"]), str(folds["helix_noisy"])]
    rep = report(
        seqs, ["miniprotein"] * 4, 0.60,
        structure_paths=paths, structural_threshold=0.5,
    )
    assert rep.structural_computed is True
    assert rep.n_structures == 4
    assert rep.n_fold_clusters == 1
    assert rep.largest_fold_cluster == 4
    assert rep.structural_reason == ""


def test_report_structure_paths_must_be_parallel_to_sequences():
    with pytest.raises(DiversityError, match="parallel"):
        report(
            THREE_FAMILIES, ["miniprotein"] * 7, 0.60,
            structure_paths=["a.pdb"], structural_threshold=0.5,
        )


def test_report_requires_structural_threshold_with_structure_paths():
    with pytest.raises(DiversityError, match="structural_threshold"):
        report(
            THREE_FAMILIES, ["miniprotein"] * 7, 0.60,
            structure_paths=[None] * 7,
        )


def test_structural_backend_available_matches_tmtools_import():
    assert structural_backend_available() == (diversity.tmtools is not None)
