"""Tests for the PD-L1 positive-control dataset and harness.

Everything here runs with no network and no GPU. The dataset-structure tests
exercise the committed control/pdl1_positive_control.jsonl and the generator
that produced it (which only reads a structure file already in this repo);
the harness tests exercise control/positive_control.py's summarize/render
logic against synthetic scored rows, the same shape modal/app_score.py's
score_batch would return.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "control"))

import build_control_set as bcs  # noqa: E402
import positive_control as pc  # noqa: E402

CONTROL_SET_PATH = REPO_ROOT / "control" / "pdl1_positive_control.jsonl"


def _load_app_positive_control():
    """Load modal/app_positive_control.py by file path, like the other
    modal/*.py tests do, so this does not depend on sys.path order."""
    module_path = REPO_ROOT / "modal" / "app_positive_control.py"
    spec = importlib.util.spec_from_file_location("tessiq_app_positive_control", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --- the committed dataset -------------------------------------------------


def test_committed_control_set_loads():
    records = pc.load_control_set(CONTROL_SET_PATH)
    categories = {r.category for r in records}
    assert categories == {"true_positive", "true_negative"}
    assert sum(r.category == "true_positive" for r in records) >= 1
    assert sum(r.category == "true_negative" for r in records) >= 1


def test_no_near_negative_category_present():
    """The third 'near-negative' category was explicitly scoped out."""
    records = pc.load_control_set(CONTROL_SET_PATH)
    for r in records:
        assert r.category in ("true_positive", "true_negative")


def test_every_record_has_provenance_and_consistent_length():
    for r in pc.load_control_set(CONTROL_SET_PATH):
        assert r.source.strip(), f"{r.control_id} has no source"
        assert r.notes.strip(), f"{r.control_id} has no notes"
        assert r.length == len(r.sequence)
        assert r.sequence == r.sequence.strip()


def test_every_record_is_single_chain_and_within_length_limit():
    for r in pc.load_control_set(CONTROL_SET_PATH):
        assert r.length <= 250
        assert set(r.sequence) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_negatives_match_positive_length_and_composition_exactly():
    records = pc.load_control_set(CONTROL_SET_PATH)
    positives = [r for r in records if r.category == "true_positive"]
    negatives = [r for r in records if r.category == "true_negative"]
    assert positives and negatives

    for pos in positives:
        matched = [n for n in negatives if n.length == pos.length]
        assert matched, f"no length-matched negative for {pos.control_id}"
        for neg in matched:
            assert sorted(neg.sequence) == sorted(pos.sequence), (
                f"{neg.control_id} is not a composition-matched permutation "
                f"of {pos.control_id}"
            )
            assert neg.sequence != pos.sequence


def test_negatives_are_pairwise_distinct():
    records = pc.load_control_set(CONTROL_SET_PATH)
    negatives = [r.sequence for r in records if r.category == "true_negative"]
    assert len(negatives) == len(set(negatives))


def test_build_control_set_is_reproducible(tmp_path):
    """Regenerating from the structure file reproduces the committed file."""
    out = tmp_path / "regenerated.jsonl"
    records = bcs.build_records()
    with out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    assert out.read_text() == CONTROL_SET_PATH.read_text()


def test_positive_is_pd1_ectodomain_from_the_vendored_structure():
    seq, lo, hi = bcs.extract_chain_sequence(bcs.STRUCTURE, bcs.RECEPTOR_CHAIN)
    records = pc.load_control_set(CONTROL_SET_PATH)
    (positive,) = [r for r in records if r.category == "true_positive"]
    assert positive.sequence == seq
    assert "4ZQK" in positive.source
    assert "B" in positive.source
    assert f"{lo}-{hi}" in positive.source


# --- shaping for score_batch ------------------------------------------------


def test_to_candidates_shapes_for_score_batch():
    records = pc.load_control_set(CONTROL_SET_PATH)
    candidates = pc.to_candidates(records)
    assert len(candidates) == sum(r.scoreable for r in records)
    for c, r in zip(candidates, [r for r in records if r.scoreable]):
        assert c["design_id"] == r.control_id
        assert c["sequence"] == r.sequence
        assert c["binder_format"] == "control"
        assert c["generator"] == r.category


def test_to_candidates_skips_non_scoreable_records():
    records = [
        pc.ControlRecord(
            control_id="scoreable",
            category="true_positive",
            sequence="ACDE",
            length=4,
            scoreable=True,
            source="x",
            notes="x",
        ),
        pc.ControlRecord(
            control_id="not_scoreable",
            category="true_positive",
            sequence="ACDEACDE",
            length=8,
            scoreable=False,
            source="x",
            notes="x",
        ),
    ]
    candidates = pc.to_candidates(records)
    assert [c["design_id"] for c in candidates] == ["scoreable"]


# --- loading errors ----------------------------------------------------


def test_load_control_set_rejects_missing_source(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "control_id": "x",
                "category": "true_positive",
                "sequence": "ACDE",
                "length": 4,
                "scoreable": True,
                "source": "",
                "notes": "x",
            }
        )
        + "\n"
    )
    with pytest.raises(pc.ControlSetError, match="no provenance"):
        pc.load_control_set(bad)


def test_load_control_set_rejects_unknown_category(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "control_id": "x",
                "category": "near_negative",
                "sequence": "ACDE",
                "length": 4,
                "scoreable": True,
                "source": "x",
                "notes": "x",
            }
        )
        + "\n"
    )
    with pytest.raises(pc.ControlSetError, match="category"):
        pc.load_control_set(bad)


def test_load_control_set_rejects_length_mismatch(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "control_id": "x",
                "category": "true_positive",
                "sequence": "ACDE",
                "length": 999,
                "scoreable": True,
                "source": "x",
                "notes": "x",
            }
        )
        + "\n"
    )
    with pytest.raises(pc.ControlSetError, match="length"):
        pc.load_control_set(bad)


def test_load_control_set_rejects_missing_file(tmp_path):
    with pytest.raises(pc.ControlSetError, match="not found"):
        pc.load_control_set(tmp_path / "missing.jsonl")


# --- summarize / render -----------------------------------------------------


_RECORDS = [
    pc.ControlRecord(
        control_id="pos1",
        category="true_positive",
        sequence="A" * 10,
        length=10,
        scoreable=True,
        source="x",
        notes="x",
    ),
    pc.ControlRecord(
        control_id="neg1",
        category="true_negative",
        sequence="C" * 10,
        length=10,
        scoreable=True,
        source="x",
        notes="x",
    ),
    pc.ControlRecord(
        control_id="neg2",
        category="true_negative",
        sequence="D" * 10,
        length=10,
        scoreable=True,
        source="x",
        notes="x",
    ),
]


def test_summarize_reports_clean_separation():
    scored = [
        {"design_id": "pos1", "ipsae_min": 0.80},
        {"design_id": "neg1", "ipsae_min": 0.30},
        {"design_id": "neg2", "ipsae_min": 0.25},
    ]
    summary = pc.summarize(scored, _RECORDS, threshold=0.61)
    assert summary.separated is True
    assert summary.positives_above_threshold == ["pos1"]
    assert summary.negatives_above_threshold == []
    rendered = pc.render(summary)
    assert "VERDICT: separated" in rendered


def test_summarize_reports_failed_separation_plainly():
    """A negative that outscores the positive must not be hidden or softened."""
    scored = [
        {"design_id": "pos1", "ipsae_min": 0.50},
        {"design_id": "neg1", "ipsae_min": 0.70},
        {"design_id": "neg2", "ipsae_min": 0.20},
    ]
    summary = pc.summarize(scored, _RECORDS, threshold=0.61)
    assert summary.separated is False
    assert summary.negatives_above_threshold == ["neg1"]
    rendered = pc.render(summary)
    assert "VERDICT: NOT separated" in rendered
    assert "neg1" in rendered


def test_summarize_handles_score_errors_without_hiding_them():
    scored = [
        {"design_id": "pos1", "score_error": "RuntimeError: boltz predict failed"},
        {"design_id": "neg1", "ipsae_min": 0.30},
        {"design_id": "neg2", "ipsae_min": 0.25},
    ]
    summary = pc.summarize(scored, _RECORDS, threshold=0.61)
    assert summary.separated is None  # no usable positive score
    (pos,) = summary.positives
    assert pos.ipsae_min is None
    assert "boltz predict failed" in pos.score_error
    rendered = pc.render(summary)
    assert "SCORE FAILED" in rendered
    assert "cannot be determined" in rendered


def test_summarize_ignores_rows_not_in_the_control_set():
    scored = [
        {"design_id": "pos1", "ipsae_min": 0.80},
        {"design_id": "some_unrelated_design", "ipsae_min": 0.99},
    ]
    summary = pc.summarize(scored, _RECORDS, threshold=0.61)
    assert len(summary.positives) == 1
    assert len(summary.negatives) == 0


# --- modal entrypoint wiring (structure only, no network/GPU) --------------


def test_app_positive_control_reuses_app_score_unmodified_with_distinct_entrypoint():
    """One load only: re-loading modal/app_positive_control.py a second time
    in the same process would re-register its entrypoint on the app_score
    module cached in sys.modules and raise modal's own duplicate-name error
    -- a quirk of re-executing the same App object twice, not something this
    test should trip over.
    """
    module = _load_app_positive_control()

    # app_positive_control.py imports `app` and `score_batch` from app_score
    # via a plain `from app_score import ...`, which Python's import
    # machinery caches at sys.modules["app_score"]. Reaching into that cache
    # (rather than re-loading app_score.py as a second module) proves this
    # is literally the same Function and App object, not a re-implementation.
    app_score = sys.modules["app_score"]
    assert module.score_batch is app_score.score_batch
    assert module.app is app_score.app

    # app_score.py already registers a local entrypoint called 'main' on
    # this same App (entrypoint names must be unique on an App), so this
    # module's own entrypoint needed an explicit, distinct name.
    assert callable(module.score_controls)
    assert module.score_controls.info.function_name == "score_controls"
