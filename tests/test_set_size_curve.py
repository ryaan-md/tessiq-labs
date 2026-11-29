"""Tests for pipeline/set_size_curve.py.

Fixtures are hand-built records written to `tmp_path`, in both input shapes
the module accepts (a scoring-stage JSONL and a selection-stage CSV), so the
tests exercise the real readers rather than poking at internals. None of
them needs `tmtools`: the structural pass is optional upstream, CI installs
no structure backend, and the module's contract is that it degrades to
sequence-only honestly -- which is itself asserted here.
"""

from __future__ import annotations

import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import DiversitySpec  # noqa: E402

import set_size_curve as ssc  # noqa: E402


# Six mutually dissimilar scaffolds; near-duplicates are made by mutating one
# of them, so cluster structure in a fixture is deliberate rather than
# whatever BLOSUM62 happens to think of random letters.
_SCAFFOLDS = [
    "ADEFGHIKLMNPQRSTVWYADEFGHIKLMNPQRSTVWY",
    "WYVTSRQPNMLKIHGFEDAWYVTSRQPNMLKIHGFEDA",
    "KKKKRRRREEEEDDDDKKKKRRRREEEEDDDDKKKKRR",
    "LLLLIIIIVVVVAAAALLLLIIIIVVVVAAAALLLLII",
    "SSSSTTTTNNNNQQQQSSSSTTTTNNNNQQQQSSSSTT",
    "GGGGPPPPHHHHYYYYGGGGPPPPHHHHYYYYGGGGPP",
]


def _mutate(seq: str, position: int, residue: str) -> str:
    chars = list(seq)
    chars[position] = residue
    return "".join(chars)


def _records(n: int, *, scores: list[float] | None = None) -> list[dict]:
    """`n` designs, each its own sequence cluster, descending in score."""
    out = []
    for i in range(n):
        scaffold = _SCAFFOLDS[i % len(_SCAFFOLDS)]
        # Beyond the scaffold list, keep sequences distinct without making
        # them similar: rotate the scaffold rather than mutating it.
        shift = i // len(_SCAFFOLDS)
        sequence = scaffold[shift:] + scaffold[:shift] if shift else scaffold
        out.append(
            {
                "design_id": f"d{i:02d}",
                "sequence": sequence,
                "binder_format": "miniprotein" if i % 2 else "peptide",
                "ipsae_min": (
                    scores[i] if scores is not None else round(0.95 - 0.03 * i, 4)
                ),
                "structure_path": "",
            }
        )
    return out


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def _write_csv(path: Path, records: list[dict], columns: list[str]) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in columns})
    return path


# --- reading the pool --------------------------------------------------------


def test_reads_a_scoring_stage_jsonl(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(8))
    pool, info = ssc.load_pool(src)
    assert len(pool) == 8
    assert info.n_pool == 8
    assert info.score_column == "ipsae_min"
    assert set(pool[0]) == {"design_id", "sequence", "format", "score", "structure"}


def test_reads_a_selection_stage_csv(tmp_path: Path) -> None:
    records = _records(6)
    for r in records:
        r["ipsae_consensus"] = r["ipsae_min"]
        r["structure_file"] = ""
    src = _write_csv(
        tmp_path / "designs.csv",
        records,
        ["design_id", "sequence", "binder_format", "ipsae_min",
         "ipsae_consensus", "structure_file"],
    )
    pool, info = ssc.load_pool(src)
    assert info.n_pool == 6
    # Consensus is complete here, so it wins over the bare headline score.
    assert info.score_column == "ipsae_consensus"


def test_falls_back_to_ipsae_min_when_consensus_is_incomplete(tmp_path: Path) -> None:
    records = _records(6)
    for i, r in enumerate(records):
        r["ipsae_consensus"] = "" if i == 3 else r["ipsae_min"]
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    _pool, info = ssc.load_pool(src)
    assert info.score_column == "ipsae_min"


def test_records_without_a_score_are_dropped_not_zeroed(tmp_path: Path) -> None:
    records = _records(8)
    records[2]["ipsae_min"] = None
    records[5]["ipsae_min"] = float("nan")
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    pool, info = ssc.load_pool(src)
    assert info.n_pool == 6
    assert info.dropped_no_score == 2
    assert all(r["score"] > 0 for r in pool)


def test_min_score_floor_is_applied_and_counted(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(10))
    pool, info = ssc.load_pool(src, min_score=0.80)
    assert all(r["score"] >= 0.80 for r in pool)
    assert info.dropped_below_min_score == 10 - info.n_pool
    assert info.min_score_floor == 0.80


def test_structure_root_relocates_a_moved_campaign(tmp_path: Path) -> None:
    structures = tmp_path / "structures"
    structures.mkdir()
    (structures / "d00.cif").write_text("not really a structure")
    records = _records(5)
    records[0]["structure_path"] = "out/old_campaign/structures/d00.cif"
    src = _write_jsonl(tmp_path / "records.jsonl", records)

    _pool, without = ssc.load_pool(src)
    assert without.n_structures_resolved == 0

    _pool, with_root = ssc.load_pool(src, structure_root=structures)
    assert with_root.n_structures_resolved == 1
    assert with_root.n_structures_unresolved == 4


def test_unknown_extension_is_refused(tmp_path: Path) -> None:
    src = tmp_path / "records.txt"
    src.write_text("whatever")
    with pytest.raises(ssc.CurveError, match="unrecognized extension"):
        ssc.load_pool(src)


def test_empty_pool_is_refused_with_the_counts(tmp_path: Path) -> None:
    records = _records(4)
    for r in records:
        r["ipsae_min"] = None
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    with pytest.raises(ssc.CurveError, match="every record was dropped"):
        ssc.load_pool(src)


# --- the diversity spec ------------------------------------------------------


def test_spec_defaults_are_labelled_as_defaults() -> None:
    spec, as_dict, source = ssc.load_spec(None)
    assert spec == DiversitySpec()
    assert as_dict["cluster_identity"] == DiversitySpec().cluster_identity
    assert "default" in source


def test_spec_is_read_from_a_campaign_funnel_json(tmp_path: Path) -> None:
    funnel = tmp_path / "funnel.json"
    funnel.write_text(
        json.dumps(
            {
                "funnel": [],
                "diversity_spec": dict(vars(DiversitySpec(cluster_identity=0.9))),
            }
        )
    )
    spec, _as_dict, source = ssc.load_spec(funnel)
    assert spec.cluster_identity == 0.9
    assert str(funnel) in source


def test_older_funnel_json_without_a_spec_is_refused_rather_than_guessed(
    tmp_path: Path,
) -> None:
    funnel = tmp_path / "funnel.json"
    funnel.write_text(json.dumps({"funnel": [], "n_selected": 1}))
    with pytest.raises(ssc.CurveError, match="no recorded `diversity_spec`"):
        ssc.load_spec(funnel)


# --- the sweep ---------------------------------------------------------------


def test_sweep_is_clamped_to_the_pool() -> None:
    assert ssc.sweep_sizes(12, 5, 20) == list(range(5, 13))
    assert ssc.sweep_sizes(40, 5, 20) == list(range(5, 21))


def test_sweep_refuses_a_pool_smaller_than_min_size() -> None:
    with pytest.raises(ssc.CurveError, match="fewer than --min-size"):
        ssc.sweep_sizes(3, 5, 20)


def test_curve_mean_falls_and_clusters_rise_with_set_size(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(20))
    result = ssc.analyse(src, min_size=5, max_size=20)

    assert [p.set_size for p in result.points] == list(range(5, 21))
    means = [p.collection_mean for p in result.points]
    assert means == sorted(means, reverse=True), "adding weaker designs lowers the mean"
    lows = [p.lowest_included for p in result.points]
    assert lows == sorted(lows, reverse=True)
    clusters = [p.n_seq_clusters for p in result.points]
    assert clusters == sorted(clusters)
    assert all(p.n_selected == p.set_size for p in result.points)


def test_collection_mean_matches_a_hand_computed_value(tmp_path: Path) -> None:
    scores = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40]
    src = _write_jsonl(tmp_path / "records.jsonl", _records(6, scores=scores))
    result = ssc.analyse(src, min_size=5, max_size=6)

    at_five, at_six = result.points
    assert at_five.collection_mean == pytest.approx(sum(scores[:5]) / 5)
    assert at_five.lowest_included == pytest.approx(0.50)
    assert at_six.collection_mean == pytest.approx(sum(scores) / 6)
    assert at_six.lowest_included == pytest.approx(0.40)


def test_fold_clusters_degrade_honestly_without_structures(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(10))
    result = ssc.analyse(src, min_size=5, max_size=10)
    assert result.fold_computed is False
    assert result.fold_reason
    assert result.n_pool_fold_clusters is None
    assert all(p.n_fold_clusters is None for p in result.points)
    # ...and the table says so rather than printing a zero.
    table = ssc.render_table(result)
    assert "fold clusters*" in table
    assert result.fold_reason in table


# --- the trade ---------------------------------------------------------------


def test_trade_is_mean_given_up_per_cluster_gained(tmp_path: Path) -> None:
    scores = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40]
    src = _write_jsonl(tmp_path / "records.jsonl", _records(6, scores=scores))
    result = ssc.analyse(src, min_size=5, max_size=6)
    trade = result.trade
    assert trade is not None

    mean_five = sum(scores[:5]) / 5
    mean_six = sum(scores) / 6
    assert trade.mean_given_up == pytest.approx(mean_five - mean_six)
    assert trade.seq_clusters_gained == 1
    assert trade.mean_per_seq_cluster == pytest.approx(mean_five - mean_six)
    # Sign convention: a positive cost, a negative delta.
    assert trade.mean_per_seq_cluster > 0
    assert trade.steps[0].delta_mean < 0


def test_a_step_that_buys_no_cluster_is_reported_as_such(tmp_path: Path) -> None:
    # Five distinct designs plus two near-duplicates of the first: growing
    # the set past five adds members of a cluster already represented.
    records = _records(5)
    base = records[0]["sequence"]
    for i, (position, residue) in enumerate(((1, "K"), (2, "K"))):
        records.append(
            {
                "design_id": f"dup{i}",
                "sequence": _mutate(base, position, residue),
                "binder_format": "peptide",
                "ipsae_min": 0.30 - 0.01 * i,
                "structure_path": "",
            }
        )
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    result = ssc.analyse(src, min_size=5, max_size=7)
    trade = result.trade
    assert trade is not None

    assert trade.sizes_buying_no_cluster, "growing into an existing cluster"
    assert trade.mean_lost_on_those_sizes > 0
    flat = [s for s in trade.steps if s.delta_seq_clusters == 0]
    assert flat and all(s.mean_per_seq_cluster is None for s in flat)
    assert "none gained" in ssc.render_trade_table(trade)


def test_saturation_is_the_first_size_at_full_coverage(tmp_path: Path) -> None:
    records = _records(5)
    base = records[0]["sequence"]
    records.append(
        {
            "design_id": "dup",
            "sequence": _mutate(base, 1, "K"),
            "binder_format": "peptide",
            "ipsae_min": 0.20,
            "structure_path": "",
        }
    )
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    result = ssc.analyse(src, min_size=5, max_size=6)
    assert result.trade is not None
    assert result.trade.saturation_size == 5


# --- the recommendation ------------------------------------------------------


def test_recommendation_stops_where_the_confidence_floor_breaks(
    tmp_path: Path,
) -> None:
    scores = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.40, 0.30]
    src = _write_jsonl(tmp_path / "records.jsonl", _records(8, scores=scores))
    result = ssc.analyse(src, min_size=5, max_size=8, confidence_floor=0.61)
    rec = ssc.recommendation(result)

    assert rec["recommended_set_size"] == 6
    assert rec["confidence_floor"] == 0.61
    assert rec["lowest_included_at_recommendation"] == pytest.approx(0.65)
    assert "0.61" in rec["reason"]
    assert rec["cost_of_filling_the_cap"]["from_size"] == 6
    assert rec["cost_of_filling_the_cap"]["to_size"] == 8


def test_recommendation_falls_back_to_saturation_below_the_floor(
    tmp_path: Path,
) -> None:
    # Nothing clears the floor, so the floor rule cannot pick a size.
    scores = [0.30, 0.28, 0.26, 0.24, 0.22, 0.20]
    src = _write_jsonl(tmp_path / "records.jsonl", _records(6, scores=scores))
    result = ssc.analyse(src, min_size=5, max_size=6, confidence_floor=0.61)
    rec = ssc.recommendation(result)
    assert rec["recommended_set_size"] is not None
    assert "no swept set size" in rec["reason"]


def test_recommendation_never_hard_codes_a_size(tmp_path: Path) -> None:
    """The recommendation must come out of the data, not out of the module."""
    scores = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40]
    src = _write_jsonl(tmp_path / "records.jsonl", _records(6, scores=scores))
    loose = ssc.analyse(src, min_size=5, max_size=6, confidence_floor=0.30)
    tight = ssc.analyse(src, min_size=5, max_size=6, confidence_floor=0.45)
    assert ssc.recommendation(loose)["recommended_set_size"] == 6
    assert ssc.recommendation(tight)["recommended_set_size"] == 5


def test_saturation_caps_the_recommendation_even_above_the_floor(
    tmp_path: Path,
) -> None:
    """Past saturation an extra design costs mean and buys no cluster.

    Both duplicates here score well above the floor, so the floor rule alone
    would happily take all seven; the diversity bound is what stops it.
    """
    records = _records(5, scores=[0.95, 0.94, 0.93, 0.92, 0.91])
    base = records[0]["sequence"]
    for i, (position, residue) in enumerate(((1, "K"), (2, "K"))):
        records.append(
            {
                "design_id": f"dup{i}",
                "sequence": _mutate(base, position, residue),
                "binder_format": "peptide",
                "ipsae_min": 0.90 - 0.01 * i,
                "structure_path": "",
            }
        )
    src = _write_jsonl(tmp_path / "records.jsonl", records)
    result = ssc.analyse(src, min_size=5, max_size=7, confidence_floor=0.61)

    assert all(p.lowest_included >= 0.61 for p in result.points)
    rec = ssc.recommendation(result)
    assert rec["recommended_set_size"] == 5
    assert "cluster coverage stops rising" in rec["reason"]


def test_default_confidence_floor_comes_from_the_filter_spec() -> None:
    from config import FilterSpec

    assert ssc.DEFAULT_CONFIDENCE_FLOOR == FilterSpec().ipsae_min


def test_module_defines_no_submitted_set_size_of_its_own() -> None:
    """The chosen size lives in build_bundle; this module only sweeps.

    `DEFAULT_MAX_SIZE` is the right-hand end of the sweep, and must match the
    one place the submitted-set size is defined rather than becoming a second
    copy of it. A sweep that ended below the size actually submitted would
    say nothing about the size in use.
    """
    sys.path.insert(0, str(REPO_ROOT / "submission"))
    import build_bundle as bb

    assert ssc.DEFAULT_MAX_SIZE == bb.DEFAULT_SUBMITTED_SET_SIZE


# --- outputs -----------------------------------------------------------------


def test_outputs_are_written_and_parseable(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(12))
    result = ssc.analyse(src, min_size=5, max_size=12)
    written = ssc.write_outputs(result, tmp_path / "curve")

    rows = list(csv.DictReader(written["csv"].open()))
    assert [int(r["set_size"]) for r in rows] == list(range(5, 13))

    payload = json.loads(written["json"].read_text())
    assert payload["points"][0]["set_size"] == 5
    assert payload["trade"]["first_size"] == 5
    assert payload["recommendation"]["recommended_set_size"] is not None
    assert payload["pool"]["n_pool"] == 12

    root = ET.fromstring(written["svg"].read_text())
    assert root.tag.endswith("svg")
    # Both score series and the cluster series are drawn, and the chart
    # carries its own labels rather than relying on colour alone.
    text = written["svg"].read_text()
    for label in ("collection mean", "lowest included", "sequence clusters"):
        assert label in text

    markdown = written["markdown"].read_text()
    assert "## The curve" in markdown
    assert "## The trade" in markdown
    assert "Recommendation (not a decision)" in markdown


def test_chart_declares_both_light_and_dark_surfaces(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(8))
    svg = ssc.render_svg(ssc.analyse(src, min_size=5, max_size=8))
    assert ssc._PALETTE["light"]["surface"] in svg
    assert ssc._PALETTE["dark"]["surface"] in svg
    assert "prefers-color-scheme:dark" in svg


def test_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    src = _write_jsonl(tmp_path / "records.jsonl", _records(10))
    code = ssc.main(
        [str(src), "--min-size", "5", "--max-size", "10",
         "--out-dir", str(tmp_path / "curve"), "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["points"]) == 6
    assert (tmp_path / "curve" / ssc.SVG_NAME).exists()


def test_cli_reports_a_bad_input_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    missing = tmp_path / "nope.jsonl"
    assert ssc.main([str(missing)]) == 2
    assert "[FAIL]" in capsys.readouterr().err
