"""Tests for pipeline/candidates.py -- the candidates.jsonl writer.

This is the contract that connects the two generators to app_score.py:
neither BoltzGen's nor Mosaic's Modal app wrote this file before, so the
dedupe/validate/concurrency behaviour here is exactly what makes the three
apps chain together.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from candidates import CandidateError, append_candidates, validate_candidate  # noqa: E402
from selection import DesignRecord  # noqa: E402


def _cand(design_id: str = "a", **extra) -> dict:
    return {
        "design_id": design_id,
        "sequence": "ACDEFGH",
        "binder_format": "miniprotein",
        "generator": "boltzgen",
        **extra,
    }


# --- validate_candidate -----------------------------------------------------


def test_validate_candidate_accepts_every_designrecord_field() -> None:
    cand = _cand(ipsae_min=0.7, esmfold2_ipsae_min=0.6, structure_path="x.cif")
    out = validate_candidate(cand)
    assert out == cand
    assert out is not cand  # a copy, not the same dict


def test_validate_candidate_rejects_unknown_field() -> None:
    with pytest.raises(CandidateError, match="unknown DesignRecord field"):
        validate_candidate(_cand(not_a_real_field=1))


def test_validate_candidate_rejects_unknown_field_matches_dataclass() -> None:
    """A field-name drift must fail here, not inside run.py::load_records."""
    try:
        validate_candidate(_cand(scrmsd_binderalone=1.0))  # typo'd field name
    except CandidateError as e:
        assert "scrmsd_binderalone" in str(e)
        for name in DesignRecord.__dataclass_fields__:
            assert name in str(e)
    else:
        pytest.fail("expected CandidateError")


def test_validate_candidate_requires_design_id() -> None:
    bad = _cand()
    del bad["design_id"]
    with pytest.raises(CandidateError, match="design_id"):
        validate_candidate(bad)


def test_validate_candidate_rejects_empty_design_id() -> None:
    with pytest.raises(CandidateError, match="design_id"):
        validate_candidate(_cand(design_id="  "))


def test_validate_candidate_requires_sequence() -> None:
    bad = _cand()
    del bad["sequence"]
    with pytest.raises(CandidateError, match="sequence"):
        validate_candidate(bad)


def test_validate_candidate_rejects_non_mapping() -> None:
    with pytest.raises(CandidateError, match="mapping"):
        validate_candidate(["not", "a", "dict"])  # type: ignore[arg-type]


# --- append_candidates: basic behaviour -------------------------------------


def test_append_creates_file_and_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "out" / "campaign" / "candidates.jsonl"
    n = append_candidates(path, [_cand("a")])
    assert n == 1
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["design_id"] == "a"


def test_append_is_a_noop_for_empty_input(tmp_path: Path) -> None:
    path = tmp_path / "candidates.jsonl"
    assert append_candidates(path, []) == 0
    assert not path.exists()


def test_append_validates_before_writing_anything(tmp_path: Path) -> None:
    """One bad record in a batch must not partially write the good ones."""
    path = tmp_path / "candidates.jsonl"
    with pytest.raises(CandidateError):
        append_candidates(path, [_cand("a"), _cand("b", bogus=1)])
    if path.exists():
        assert path.read_text() == ""


# --- append_candidates: dedupe on design_id ---------------------------------


def test_append_dedupes_within_one_call(tmp_path: Path) -> None:
    path = tmp_path / "candidates.jsonl"
    n = append_candidates(path, [_cand("a"), _cand("a")])
    assert n == 1
    assert len(path.read_text().splitlines()) == 1


def test_append_dedupes_across_calls(tmp_path: Path) -> None:
    """Same design_id written again (e.g. a re-run) does not duplicate."""
    path = tmp_path / "candidates.jsonl"
    append_candidates(path, [_cand("a")])
    n2 = append_candidates(path, [_cand("a"), _cand("b")])
    assert n2 == 1
    ids = [json.loads(l)["design_id"] for l in path.read_text().splitlines()]
    assert sorted(ids) == ["a", "b"]


def test_append_sees_the_union_regardless_of_generator_order(tmp_path: Path) -> None:
    """BoltzGen and Mosaic can append in either order; the scorer sees both."""
    path = tmp_path / "candidates.jsonl"
    boltzgen_rows = [_cand("bg_1", generator="boltzgen"), _cand("bg_2", generator="boltzgen")]
    mosaic_rows = [_cand("mo_1", generator="mosaic"), _cand("mo_2", generator="mosaic_refined")]

    append_candidates(path, mosaic_rows)
    append_candidates(path, boltzgen_rows)

    ids = {json.loads(l)["design_id"] for l in path.read_text().splitlines()}
    assert ids == {"bg_1", "bg_2", "mo_1", "mo_2"}


# --- append_candidates: concurrency ------------------------------------------


def test_concurrent_appends_from_two_threads_lose_nothing(tmp_path: Path) -> None:
    """Simulates BoltzGen and Mosaic appending at the same time.

    flock serialises real processes; within one process it still serialises
    the two threads, so this exercises the same read-dedupe-write critical
    section without needing a second interpreter.
    """
    path = tmp_path / "candidates.jsonl"
    n_per_thread = 50

    def worker(prefix: str) -> None:
        for i in range(n_per_thread):
            append_candidates(path, [_cand(f"{prefix}_{i}")])

    threads = [threading.Thread(target=worker, args=(p,)) for p in ("boltzgen", "mosaic")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = path.read_text().splitlines()
    ids = [json.loads(l)["design_id"] for l in lines]
    assert len(ids) == len(set(ids)) == 2 * n_per_thread


def test_append_raises_on_unknown_field_from_a_generator_typo(tmp_path: Path) -> None:
    """The scenario the pass condition names explicitly: a field-name drift
    must fail at the cheap (CPU, local) end, before any GPU time is spent."""
    path = tmp_path / "candidates.jsonl"
    with pytest.raises(CandidateError):
        append_candidates(path, [_cand("x", esmfold_ipsae_min=0.9)])  # typo'd
