"""Tests for cross_generator/convergence.py.

No network, no GPU, no structures and no `tmtools`: the statistics are
exercised on synthetic data whose answer is known by construction, and the
committed artifacts are checked against each other.

The test that matters most is `test_stratification_undoes_a_composition
_artifact`: the whole result in `docs/JUSTIFICATION.md` section 4 turns on the
stratified statistic being able to tell a within-cell association from one
manufactured by the cells having different means, so that behaviour is pinned
on a fixture where the right answer is not in doubt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "cross_generator"))

import convergence as c  # noqa: E402


def _record(design_id, sequence, generator, binder_format, score, structure=""):
    return {
        "design_id": design_id,
        "sequence": sequence,
        "generator": generator,
        "binder_format": binder_format,
        "ipsae_min": score,
        "iptm": score,
        "structure_path": structure,
    }


# --- the population, and which cell each design is compared inside ---------


def test_both_mosaic_modes_are_one_generation_path():
    """`mosaic_refined` is the Mosaic path with its extra search run, not a third path."""
    plain = _record("a", "AAAA", "mosaic", "peptide", 0.5)
    refined = _record("b", "AAAA", "mosaic_refined", "peptide", 0.5)
    boltz = _record("c", "AAAA", "boltzgen", "pdl1_demo_peptide", 0.5)
    assert c.path_of(plain) == c.path_of(refined) == "mosaic"
    assert c.path_of(boltz) == "boltzgen"


def test_an_unknown_generator_is_not_silently_assigned_a_path():
    with pytest.raises(c.ConvergenceError, match="neither generation path"):
        c.path_of(_record("a", "AAAA", "rfdiffusion", "peptide", 0.5))


def test_campaign_prefixed_formats_normalise_to_the_bare_label():
    assert c.normalised_format(_record("a", "A", "boltzgen", "pdl1_demo_nanobody", 0)) == (
        "nanobody"
    )
    assert c.normalised_format(_record("a", "A", "mosaic", "nanobody", 0)) == "nanobody"
    assert c.normalised_format(_record("a", "A", "mosaic", "miniprotein", 0)) == (
        "miniprotein"
    )
    # Not a known format suffix: left exactly as the record has it.
    assert c.normalised_format(_record("a", "A", "mosaic", "macrocycle", 0)) == "macrocycle"


def test_stratum_is_path_and_format():
    assert c.stratum_of(_record("a", "A", "boltzgen", "pdl1_demo_peptide", 0)) == (
        "boltzgen/peptide"
    )


# --- nearest neighbours ----------------------------------------------------

#        0    1    2    3
# paths: A    A    B    B
_M = np.array(
    [
        [1.0, 0.9, 0.4, 0.2],
        [0.9, 1.0, 0.1, 0.7],
        [0.4, 0.1, 1.0, 0.5],
        [0.2, 0.7, 0.5, 1.0],
    ]
)
_PATHS = ["A", "A", "B", "B"]


def test_cross_path_nearest_neighbour_searches_only_the_other_path():
    assert c.nearest_neighbour(_M, _PATHS, cross=True).tolist() == [0.4, 0.7, 0.4, 0.7]


def test_within_path_nearest_neighbour_excludes_the_design_itself():
    """Otherwise every design is its own nearest neighbour at 1.0."""
    assert c.nearest_neighbour(_M, _PATHS, cross=False).tolist() == [0.9, 0.9, 0.5, 0.5]


def test_a_design_with_no_eligible_partner_is_nan_not_zero():
    one_path = ["A", "A", "A", "A"]
    assert np.isnan(c.nearest_neighbour(_M, one_path, cross=True)).all()


def test_same_format_matching_restricts_to_the_shared_label():
    formats = ["peptide", "nanobody", "peptide", "nanobody"]
    got = c.nearest_neighbour(_M, _PATHS, cross=True, formats=formats)
    assert got.tolist() == [0.4, 0.7, 0.4, 0.7]
    # A format only one path produced has no cross-path counterpart at all.
    formats = ["miniprotein", "nanobody", "peptide", "nanobody"]
    got = c.nearest_neighbour(_M, _PATHS, cross=True, formats=formats)
    assert np.isnan(got[0])
    assert got[1] == 0.7


def test_a_matrix_that_does_not_match_the_records_is_rejected():
    with pytest.raises(c.ConvergenceError, match="expected"):
        c.nearest_neighbour(_M, ["A", "B", "A"], cross=True)


# --- the statistics --------------------------------------------------------


def test_average_ranks_share_a_tied_group_s_mean_rank():
    assert c.average_ranks([5, 1, 1, 3]).tolist() == [4.0, 1.5, 1.5, 3.0]


def test_spearman_endpoints():
    assert c.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert c.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert np.isnan(c.spearman([1, 2, 3, 4], [7, 7, 7, 7]))


def test_spearman_is_rank_based_not_value_based():
    """A monotone but wildly non-linear relation is still a perfect one."""
    assert c.spearman([1, 2, 3, 4], [1, 2, 3, 4000]) == pytest.approx(1.0)


def test_within_stratum_percentile_describes_a_design_against_its_own_cell():
    values = [1.0, 2.0, 100.0, 200.0]
    strata = ["x", "x", "y", "y"]
    assert c.within_stratum_percentile(values, strata).tolist() == [0.25, 0.75, 0.25, 0.75]


def test_within_stratum_percentile_of_a_lone_design_is_the_midpoint():
    assert c.within_stratum_percentile([3.0], ["x"]).tolist() == [0.5]


def test_stratified_spearman_equals_plain_spearman_with_one_stratum():
    x = [0.1, 0.4, 0.2, 0.9, 0.5]
    y = [0.3, 0.2, 0.8, 0.7, 0.1]
    strata = ["only"] * 5
    assert c.stratified_spearman(x, y, strata) == pytest.approx(c.spearman(x, y))


def _composition_artifact():
    """Two cells, each with a NEGATIVE internal association.

    Cell `lo` has low similarity and low scores, cell `hi` has high similarity
    and high scores, so pooling them manufactures a strong positive
    correlation that neither cell contains. This is the shape of the pilot
    pool: five cells whose medians differ by a factor of three.
    """
    sim = [0.10, 0.12, 0.14, 0.16, 0.80, 0.82, 0.84, 0.86]
    score = [0.4, 0.3, 0.2, 0.1, 0.9, 0.8, 0.7, 0.6]
    strata = ["lo"] * 4 + ["hi"] * 4
    return sim, score, strata


def test_stratification_undoes_a_composition_artifact():
    sim, score, strata = _composition_artifact()
    # Pooled: positive, although every cell in it is perfectly negative.
    assert c.spearman(sim, score) > 0.5
    assert c.stratified_spearman(sim, score, strata) == pytest.approx(-1.0)


def test_the_permutation_null_keeps_the_cells_and_breaks_only_the_association():
    """So a pooled statistic the cell composition alone explains is not significant."""
    sim, score, strata = _composition_artifact()
    pooled_p = c.permutation_p(
        sim, score, strata, statistic=c._pooled_spearman_stat, n_perm=999
    )
    stratified_p = c.permutation_p(
        sim, score, strata, statistic=c._stratified_spearman_stat, n_perm=999
    )
    assert pooled_p > 0.2, "shuffling within cells must not disturb a cell artifact"
    assert stratified_p < 0.1, "a perfect within-cell association must be detectable"


def test_permutation_p_is_never_zero():
    sim, score, strata = _composition_artifact()
    p = c.permutation_p(
        sim, score, strata, statistic=c._stratified_spearman_stat, n_perm=99
    )
    assert p >= 1 / 100


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    sim = rng.normal(size=60)
    score = sim + rng.normal(size=60)
    strata = ["a"] * 30 + ["b"] * 30
    point = c.stratified_spearman(sim, score, strata)
    lo, hi = c.bootstrap_ci(
        sim, score, strata, statistic=c._stratified_spearman_stat, n_boot=300
    )
    assert lo <= point <= hi


def test_designs_without_a_counterpart_are_excluded_and_counted():
    sim = [0.5, 0.7, float("nan"), 0.9]
    result = c.correlation_result(
        sim, [0.1, 0.2, 0.3, 0.4], ["a"] * 4, n_perm=99, n_boot=99
    )
    assert result["n"] == 3
    assert result["n_without_counterpart"] == 1


# --- the thresholded comparison -------------------------------------------


def test_threshold_result_reports_separation_within_cells():
    # In both cells the convergent designs score higher: AUC should be 1.0.
    sim = [0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1]
    score = [0.8, 0.7, 0.2, 0.1, 0.9, 0.85, 0.3, 0.25]
    strata = ["a"] * 4 + ["b"] * 4
    out = c.threshold_result(sim, score, strata, 0.6, n_boot=99, n_perm=199)
    assert out["n_convergent"] == 4
    assert out["stratified"]["auc"] == pytest.approx(1.0)
    assert out["stratified"]["cliffs_delta"] == pytest.approx(1.0)
    assert out["stratified"]["n_strata_used"] == 2


def test_a_cell_with_nothing_to_compare_is_left_out_of_the_thresholded_test():
    """An all-convergent cell carries no convergent-vs-not comparison."""
    sim = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    score = [0.5, 0.4, 0.3, 0.2, 0.9, 0.8, 0.3, 0.2]
    strata = ["all_convergent"] * 4 + ["mixed"] * 4
    out = c.threshold_result(sim, score, strata, 0.6, n_boot=99, n_perm=199)
    assert out["per_stratum"]["all_convergent"]["auc"] is None
    assert out["stratified"]["n_strata_used"] == 1
    assert out["stratified"]["n_designs_used"] == 4


def test_threshold_result_with_no_split_at_all_reports_nothing_rather_than_guessing():
    out = c.threshold_result([0.9] * 4, [0.1, 0.2, 0.3, 0.4], ["a"] * 4, 0.6)
    assert out["pooled"] is None and out["stratified"] is None


# --- input handling -------------------------------------------------------


def test_load_records_rejects_a_record_missing_a_field_it_needs(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps({"design_id": "a", "sequence": "AAA"}) + "\n")
    with pytest.raises(c.ConvergenceError, match="generator"):
        c.load_records(path)


def test_load_records_rejects_an_empty_file(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text("\n\n")
    with pytest.raises(c.ConvergenceError, match="no records"):
        c.load_records(path)


def test_structure_paths_resolve_against_a_preserved_campaign_directory(tmp_path):
    """A preserved campaign is the campaign directory, without the `out/` above it."""
    structures = tmp_path / "pdl1_demo" / "structures"
    structures.mkdir(parents=True)
    records = []
    for name in ("a", "b"):
        (structures / f"{name}.cif").write_text("")
        records.append(
            _record(
                name, "AAA", "mosaic", "peptide", 0.5, f"out/pdl1_demo/structures/{name}.cif"
            )
        )
    got = c.structure_paths(records, tmp_path)
    assert got == [str(structures / "a.cif"), str(structures / "b.cif")]


def test_structure_paths_says_so_when_nothing_resolves(tmp_path):
    records = [_record("a", "AAA", "mosaic", "peptide", 0.5, "out/x/structures/a.cif")]
    with pytest.raises(c.ConvergenceError, match="does not resolve"):
        c.structure_paths(records, tmp_path)


def test_a_record_with_no_structure_path_is_named(tmp_path):
    records = [_record("a", "AAA", "mosaic", "peptide", 0.5)]
    with pytest.raises(c.ConvergenceError, match="no structure_path"):
        c.structure_paths(records, tmp_path)


# --- the figure -----------------------------------------------------------


def _analysis_fixture():
    """Twelve designs, six per path, each sequence a little further from the base.

    Progressive mutation rather than repetition, so cross-path similarity
    actually varies inside each cell -- a cell where it is constant has no
    correlation to report and the figure would have nothing to draw.
    """
    base = "ACDEFGHIKLMNPQRSTVWY"
    records = []
    for i in range(6):
        seq = "G" * i + base[i:]
        records.append(_record(f"m{i}", seq, "mosaic", "peptide", 0.3 + 0.01 * i))
    for i in range(6):
        seq = base[: 20 - i] + "W" * i
        records.append(
            _record(f"b{i}", seq, "boltzgen", "pdl1_demo_peptide", 0.1 + 0.02 * i)
        )
    matrix = c.sequence_similarity_matrix(records)
    return records, matrix


def test_analyse_runs_without_structures_and_says_the_measures_did_not_agree_or_not(
):
    records, matrix = _analysis_fixture()
    results = c.analyse(records, matrix, None, n_perm=99, n_boot=99)
    assert results["population"]["n_designs"] == 12
    assert set(results["measures"]) == {"sequence_identity"}
    assert results["measure_agreement"] is None, (
        "with one measure there is no agreement to report"
    )


def test_the_figure_has_one_row_per_cell_plus_the_pooled_and_stratified_rows():
    records, matrix = _analysis_fixture()
    results = c.analyse(records, matrix, None, n_perm=99, n_boot=99)
    figure = c.render_figure(results)
    lines = figure.splitlines()
    assert any("pooled, all 12" in line for line in lines)
    assert any("stratified, within cell" in line for line in lines)
    assert any("mosaic/peptide (n=6)" in line for line in lines)
    # Every drawn row is the same width, or the axis does not line up.
    bars = [line for line in lines if "#" in line]
    assert len(bars) == 4  # pooled + two cells + stratified
    assert len({len(b) for b in bars}) == 1


def test_a_zero_correlation_is_drawn_on_the_zero_line():
    bar = c._bar(0.0, -0.5, 0.5)
    assert bar[(c._AXIS_WIDTH - 1) // 2] == "#"


def test_an_estimate_at_either_end_of_the_axis_lands_on_the_axis():
    """The estimate is drawn last, so it is never hidden by its own interval."""
    assert c._bar(1.0, 0.9, 1.0)[c._AXIS_WIDTH - 1] == "#"
    assert c._bar(-1.0, -1.0, -0.9)[0] == "#"


def test_a_bar_with_no_ci_still_draws_the_estimate_and_the_zero_line():
    bar = c._bar(0.5, float("nan"), float("nan"))
    assert bar.count("#") == 1
    assert bar[(c._AXIS_WIDTH - 1) // 2] == "|"


# --- the committed artifacts agree with each other ------------------------

ARTIFACTS = REPO_ROOT / "cross_generator"


def _committed_table():
    import csv

    with (ARTIFACTS / "convergence_table.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_the_committed_table_covers_the_whole_scored_pool():
    rows = _committed_table()
    results = json.loads((ARTIFACTS / "results.json").read_text())
    assert len(rows) == results["population"]["n_designs"] == 219
    by_path: dict[str, int] = {}
    for row in rows:
        by_path[row["generation_path"]] = by_path.get(row["generation_path"], 0) + 1
    assert by_path == results["population"]["by_path"]


def test_the_headline_number_is_reproducible_from_the_committed_table_alone():
    """The integrity check: table and results.json must describe one analysis.

    Recomputing the stratified correlation from the committed per-design table
    reproduces `results.json` -- so the published result can be re-derived
    without the 24 MB of predicted structures the TM-scores came from. The
    table stores similarities to 4 decimal places, which moves a handful of
    near-ties and shifts a correlation in the third decimal; the tolerance
    below is that rounding, not slack.
    """
    rows = _committed_table()
    results = json.loads((ARTIFACTS / "results.json").read_text())
    for measure, column in (
        ("sequence_identity", "cross_path_max_sequence_identity"),
        ("structural_tm_score", "cross_path_max_structural_tm_score"),
    ):
        similarity = [float(row[column]) for row in rows]
        score = [float(row["ipsae_min"]) for row in rows]
        strata = [row["stratum"] for row in rows]
        expected = results["measures"][measure]["correlation"]
        assert c.spearman(similarity, score) == pytest.approx(
            expected["pooled"]["spearman"], abs=2e-3
        )
        assert c.stratified_spearman(similarity, score, strata) == pytest.approx(
            expected["stratified"]["spearman"], abs=2e-3
        )


def test_the_figure_in_the_justification_is_the_figure_the_script_wrote():
    """A hand-edited figure in the write-up would be a fabricated result."""
    figure = (ARTIFACTS / "figure.txt").read_text().strip()
    document = (REPO_ROOT / "docs" / "JUSTIFICATION.md").read_text()
    assert figure in document, (
        "docs/JUSTIFICATION.md section 4 must carry cross_generator/figure.txt "
        "verbatim; re-run cross_generator/convergence.py and paste it back"
    )
