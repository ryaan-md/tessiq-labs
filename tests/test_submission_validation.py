"""Tests for submission/validate_submission.py and the build's refusal to ship.

Two things are under test here, and they are different things:

  1. Every rule in `validate_submission.RULES` rejects a package that breaks
     it, naming the rule and the row. One test per rule, each built by taking
     a package that passes and breaking exactly one thing -- so a test that
     fails tells you which rule stopped working.

  2. `build_bundle.build_bundle` refuses to leave a bundle behind when a rule
     is broken, including when the breakage is only visible in the file it
     wrote. "Refuses" means no output directory and a non-zero exit, not a
     warning printed above a finished package: the failure this guards
     against is a bundle that looks finished and is rejected on upload.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "submission"))

import build_bundle as bb  # noqa: E402
import validate_submission as vs  # noqa: E402

_SEQ_A = "ADEFGHIKLMNPQRSTVWY"
_SEQ_B = "WYVTSRQPNMLKIHGFEDA"
_SEQ_C = "MKETEEALKLAEKVKDEDV"


def _rows() -> list[dict[str, str]]:
    """Upload rows as the current round asks for them: `name` and `sequence`.

    These carried a third column, `molecule_class`, until the current round's
    requirements turned out to ask for two. A row with that third column is
    now a rejected row, not a valid one -- see
    `test_the_previous_rounds_molecule_class_column_is_now_rejected`.
    """
    return [
        {"name": "d1", "sequence": _SEQ_A},
        {"name": "d2", "sequence": _SEQ_B},
        {"name": "d3", "sequence": _SEQ_C},
    ]


def _reference() -> dict[str, dict]:
    return {
        "d1": {"rank": 1, "sequence": _SEQ_A},
        "d2": {"rank": 2, "sequence": _SEQ_B},
        "d3": {"rank": 3, "sequence": _SEQ_C},
    }


def _rules_broken(violations) -> set[str]:
    return {v.rule for v in violations}


def _check(rows, *, fieldnames=None, cap=50, reference=None, **kw):
    return vs.validate_table(
        fieldnames if fieldnames is not None else vs.COMPETITION_CSV_COLUMNS,
        rows,
        cap=cap,
        reference=reference,
        **kw,
    )


# --- the happy path ----------------------------------------------------------


def test_a_correct_table_passes_every_rule() -> None:
    assert _check(_rows(), reference=_reference()) == []


def test_every_rule_has_a_statement_and_a_known_provenance() -> None:
    """No rule may report itself without saying where it comes from."""
    for rule_id, (statement, source) in vs.RULES.items():
        assert statement and statement[0].islower(), rule_id
        assert source in vs.SOURCE_NOTE, rule_id


# --- one test per rule -------------------------------------------------------


def test_the_required_columns_are_exactly_name_and_sequence() -> None:
    """The requirement names two columns. This pins which two, and in order."""
    assert vs.COMPETITION_CSV_COLUMNS == ["name", "sequence"]


def test_columns_must_be_exact_and_ordered() -> None:
    violations = _check(_rows(), fieldnames=["sequence", "name"])
    assert _rules_broken(violations) == {"columns"}
    assert violations[0].source == vs.ORGANISERS


def test_extra_column_is_rejected() -> None:
    violations = _check(
        _rows(), fieldnames=["name", "sequence", "ipsae_min"]
    )
    assert "columns" in _rules_broken(violations)


def test_the_previous_rounds_molecule_class_column_is_now_rejected() -> None:
    """The column this file used to REQUIRE is now a violation.

    `molecule_class` came from the previous round's spec. The current round
    asks for `name` and `sequence`; a tolerant parser would ignore a third
    column and a strict one would reject the file, so there is no upside to
    carrying it and the rule now says so. The column itself is not lost --
    it moved to the bundle's companion CSV, which this test's counterpart in
    test_submission_builder.py covers.
    """
    violations = _check(
        _rows(), fieldnames=["name", "sequence", "molecule_class"]
    )
    assert _rules_broken(violations) == {"columns"}
    assert "molecule_class" in violations[0].detail


def test_row_count_over_the_declared_size_is_rejected() -> None:
    violations = _check(_rows(), cap=2)
    assert _rules_broken(violations) == {"row_count"}
    assert "1 over the declared submitted-set size of 2" in violations[0].detail


def test_the_row_count_is_labelled_our_choice_not_an_organiser_rule() -> None:
    """No per-team cap is stated this round, so the row count is ours.

    Reported as `CHOICE` rather than `ORGANISERS` because a reviewer reading
    this bundle must not be told we were obeying a limit that was never
    published. It is still enforced -- a file with more rows than the bundle
    says it submits is a package that contradicts its own notes.
    """
    violations = _check(_rows(), cap=2)
    assert violations[0].source == vs.CHOICE
    assert "no per-team cap" in vs.SOURCE_NOTE[vs.CHOICE]


def test_empty_table_is_rejected() -> None:
    assert "row_count" in _rules_broken(_check([]))


def test_the_default_submitted_set_size_is_fifty() -> None:
    """One number, one home. The instruction is the top 50, ranked."""
    assert vs.DEFAULT_SUBMITTED_SET_SIZE == 50
    assert not hasattr(vs, "DEFAULT_COMPETITION_CAP"), (
        "the old name is gone on purpose: two names for one number is how "
        "the second copy gets left behind"
    )


def test_the_previous_rounds_size_is_still_reachable() -> None:
    """20 stopped being a hard constraint; it did not stop being an option."""
    assert _check(_rows(), cap=20) == []
    assert _rules_broken(_check(_rows() * 7, cap=20)) >= {"row_count"}


def test_cap_itself_must_be_a_positive_int() -> None:
    with pytest.raises(ValueError, match="positive int"):
        _check(_rows(), cap=0)


def test_no_rule_reads_the_molecule_class_column_any_more() -> None:
    """The rule is gone from the upload table, not merely unused.

    A rule left in `RULES` with nothing reading it would show up in the
    bundle's rule table as "passed" against a column that is not there.
    """
    assert "molecule_class" not in vs.RULES
    rows = _rows()
    rows[1]["molecule_class"] = "not_a_class_at_all"
    # Still clean: the extra key is not a column of the table being checked,
    # and the `columns` rule is what rejects it reaching a real file.
    assert _check(rows) == []


def test_multi_chain_sequence_is_rejected_as_not_single_chain() -> None:
    rows = _rows()
    rows[0]["sequence"] = f"{_SEQ_A}:{_SEQ_B}"
    violations = _check(rows)
    assert _rules_broken(violations) == {"single_chain"}
    assert violations[0].row == 1


def test_whitespace_in_a_sequence_is_rejected_as_not_single_chain() -> None:
    rows = _rows()
    rows[0]["sequence"] = f"{_SEQ_A[:10]} {_SEQ_A[10:]}"
    assert _rules_broken(_check(rows)) == {"single_chain"}


def test_a_separator_is_not_also_reported_as_a_bad_residue() -> None:
    """The organisers' rule is reported, not the inferred one, where both fit."""
    rows = _rows()
    rows[0]["sequence"] = f"{_SEQ_A}/{_SEQ_B}"
    assert _rules_broken(_check(rows)) == {"single_chain"}


def test_too_short_is_rejected() -> None:
    rows = _rows()
    rows[2]["sequence"] = "ACDEFGHIK"  # 9 residues, one under the floor
    violations = _check(rows)
    assert _rules_broken(violations) == {"length"}
    assert violations[0].detail.startswith("9 characters")


def test_the_length_ceiling_agrees_with_the_pipeline_constant() -> None:
    """Two copies of one number, so the divergence has to fail somewhere.

    The 250-residue ceiling is the competition's rule, and this module owns
    it for the submission. `pipeline/config.MAX_BINDER_LENGTH` is the same
    number, used by the cascade's `spec_compliance` stage. Nothing stops the
    two drifting apart -- except this.
    """
    from config import MAX_BINDER_LENGTH  # noqa: PLC0415

    assert vs.MAX_DESIGN_LENGTH == MAX_BINDER_LENGTH, (
        "the submission's length ceiling and the pipeline's no longer agree; "
        "change both, or make one import the other"
    )


def test_the_pipeline_cascade_does_not_itself_enforce_the_floor(
    tmp_path: Path,
) -> None:
    """Why the length floor is checked here and not left to the cascade.

    `pipeline/selection.py`'s spec_compliance stage tests
    `0 < length <= max_binder_length`: it has no minimum of 10, so a 9-mer
    survives it, reaches the deliverable CSV, and would reach the upload.
    This test runs the real cascade to pin that gap, so nothing can start
    depending on the cascade for this rule.
    """
    records = _default_records()
    records[0].sequence = "ACDEFGHIK"  # 9 residues
    campaign = _build_campaign(tmp_path, records=records)
    csv_path = next(campaign.glob("*_top*.csv"))

    _, rows = _read_csv(csv_path)
    assert "ACDEFGHIK" in {r["sequence"] for r in rows}, (
        "the cascade rejected the 9-mer, so this test no longer pins "
        "anything -- check whether spec_compliance grew a length floor"
    )
    assert vs.MIN_DESIGN_LENGTH == 10


def test_exactly_at_the_length_bounds_passes() -> None:
    rows = _rows()[:1]
    rows[0]["sequence"] = "A" * vs.MIN_DESIGN_LENGTH
    assert _check(rows) == []
    rows[0]["sequence"] = "A" * vs.MAX_DESIGN_LENGTH
    assert _check(rows) == []


def test_too_long_is_rejected() -> None:
    rows = _rows()[:1]
    rows[0]["sequence"] = "A" * (vs.MAX_DESIGN_LENGTH + 1)
    assert _rules_broken(_check(rows)) == {"length"}


def test_nonstandard_residue_is_rejected_and_labelled_an_organiser_rule() -> None:
    """The 20 standard residues are now a STATED rule, not an inference.

    This used to be tagged `INFERRED` -- it was read off the manufacturing
    partner's capability rather than any published page. The current round's
    requirements state it directly ("the 20 standard residues"), so reporting
    it as an inference would now understate it.
    """
    rows = _rows()
    rows[1]["sequence"] = _SEQ_B[:5] + "X" + _SEQ_B[6:]
    violations = _check(rows)
    assert _rules_broken(violations) == {"residue_alphabet"}
    assert violations[0].source == vs.ORGANISERS
    assert "['X']" in violations[0].detail
    assert "6" in violations[0].detail  # 1-based position


def test_the_standard_alphabet_is_the_twenty_and_only_the_twenty() -> None:
    """The rule the requirements state, pinned as a set rather than a count."""
    assert sorted(vs.STANDARD_AA) == sorted("ACDEFGHIKLMNPQRSTVWY")
    assert len(vs.STANDARD_AA) == 20
    rows = _rows()[:1]
    rows[0]["sequence"] = vs.STANDARD_AA
    assert _check(rows) == []


def test_the_length_ceiling_is_the_stated_two_hundred_and_fifty() -> None:
    """"up to 250 aa", verbatim from the requirements."""
    assert vs.MAX_DESIGN_LENGTH == 250


def test_lowercase_residues_are_rejected() -> None:
    rows = _rows()
    rows[0]["sequence"] = _SEQ_A.lower()
    assert _rules_broken(_check(rows)) == {"residue_alphabet"}


def test_nonstandard_residues_can_be_allowed_explicitly() -> None:
    """The alphabet rule is an inference, so it has an opt-out."""
    rows = _rows()
    rows[1]["sequence"] = _SEQ_B[:5] + "X" + _SEQ_B[6:]
    assert _check(rows, allow_nonstandard_residues=True) == []


def test_missing_name_is_rejected() -> None:
    rows = _rows()
    rows[1]["name"] = ""
    assert "name_present" in _rules_broken(_check(rows))


def test_untrimmed_name_is_rejected() -> None:
    rows = _rows()
    rows[1]["name"] = " d2 "
    violations = _check(rows)
    assert "name_present" in _rules_broken(violations)


def test_duplicate_name_is_rejected() -> None:
    rows = _rows()
    rows[2]["name"] = "d1"
    violations = _check(rows, reference=_reference())
    assert "name_unique" in _rules_broken(violations)
    assert any("row 1" in v.detail for v in violations if v.rule == "name_unique")


def test_duplicate_sequence_is_rejected() -> None:
    rows = _rows()
    rows[2]["sequence"] = _SEQ_A
    violations = _check(rows)
    assert "sequence_unique" in _rules_broken(violations)


# --- rank order --------------------------------------------------------------


def test_rows_out_of_rank_order_are_rejected() -> None:
    rows = _rows()
    rows[1], rows[2] = rows[2], rows[1]
    violations = _check(rows, reference=_reference())
    assert "rank_order" in _rules_broken(violations)
    bad = [v for v in violations if v.rule == "rank_order"][0]
    assert bad.row == 3
    assert bad.source == vs.ORGANISERS


def test_not_starting_with_the_best_design_is_rejected() -> None:
    rows = _rows()[1:]  # drops rank 1
    violations = _check(rows, reference=_reference())
    assert "best_overall_first" in _rules_broken(violations)


def test_a_row_the_ranked_set_does_not_contain_is_rejected() -> None:
    rows = _rows()
    rows[2]["name"] = "a_design_from_nowhere"
    violations = _check(rows, reference=_reference())
    assert "known_design" in _rules_broken(violations)


def test_a_sequence_that_disagrees_with_the_ranked_set_is_rejected() -> None:
    rows = _rows()
    rows[1]["sequence"] = _SEQ_C[::-1]
    violations = _check(rows, reference=_reference())
    assert "known_design" in _rules_broken(violations)


def test_rank_rules_are_skipped_not_assumed_without_a_reference() -> None:
    rows = _rows()
    rows[1], rows[2] = rows[2], rows[1]
    assert _check(rows, reference=None) == []
    assert vs.rank_checked(None) is False
    assert vs.rank_checked(_reference()) is True


def test_an_empty_reference_counts_as_no_reference_not_an_empty_set() -> None:
    """Otherwise the report says two things that cannot both be true.

    A `designs.csv` that parsed to zero usable records -- a renamed id
    column, say -- would blame every submitted row for not being in the
    ranked set, while the rule report said the ordering rules were never
    checked.
    """
    assert _check(_rows(), reference={}) == []
    assert vs.rank_checked({}) is False


def test_the_rule_report_says_which_rules_were_not_checked() -> None:
    report = vs.rule_report(
        cap=20, n_rows=3, rank_was_checked=False, allow_nonstandard_residues=True
    )
    verdicts = {r["rule"]: r["verdict"] for r in report["rules"]}
    assert verdicts["rank_order"].startswith("not checked")
    assert verdicts["best_overall_first"].startswith("not checked")
    assert verdicts["residue_alphabet"].startswith("not enforced")
    assert verdicts["columns"] == "passed"
    assert report["rank_order_checked_against_ranked_set"] is False


# --- the file on disk --------------------------------------------------------


def _write(path: Path, text: str, *, bom: bool = False) -> Path:
    data = text.encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    return path


_GOOD_FILE = f"name,sequence\r\nd1,{_SEQ_A}\r\nd2,{_SEQ_B}\r\n"

# The same two designs with the previous round's third column still attached:
# a file that used to be the correct one and is now rejected on its header.
_PREVIOUS_ROUND_FILE = (
    "name,sequence,molecule_class\r\n"
    f"d1,{_SEQ_A},protein\r\n"
    f"d2,{_SEQ_B},nanobody\r\n"
)


def test_a_correct_file_passes(tmp_path: Path) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE)
    assert vs.validate_csv_file(path) == []


def test_lf_line_endings_also_pass(tmp_path: Path) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE.replace("\r\n", "\n"))
    assert vs.validate_csv_file(path) == []


def test_byte_order_mark_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE, bom=True)
    violations = vs.validate_csv_file(path)
    assert "encoding" in _rules_broken(violations)
    assert any("byte-order mark" in v.detail for v in violations)


def test_non_ascii_byte_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "upload.csv", _GOOD_FILE.replace("d1,", "d1 ,")
    )
    assert "encoding" in _rules_broken(vs.validate_csv_file(path))


def test_a_ragged_row_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "upload.csv", _GOOD_FILE + f"d3,{_SEQ_C},extra\r\n"
    )
    assert "encoding" in _rules_broken(vs.validate_csv_file(path))


def test_a_blank_row_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "upload.csv",
        f"name,sequence\r\nd1,{_SEQ_A}\r\n\r\nd2,{_SEQ_B}\r\n",
    )
    assert "encoding" in _rules_broken(vs.validate_csv_file(path))


def test_an_empty_file_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "upload.csv", "")
    assert "encoding" in _rules_broken(vs.validate_csv_file(path))


# --- the CLI -----------------------------------------------------------------


def test_cli_passes_on_a_good_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE)
    assert vs.main(["--csv", str(path)]) == 0


def test_cli_fails_on_a_bad_file(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = _write(tmp_path / "upload.csv", _PREVIOUS_ROUND_FILE)
    assert vs.main(["--csv", str(path)]) == 1
    err = capsys.readouterr().err
    assert "molecule_class" in err
    assert "NOT safe to upload" in err


def test_cli_reports_a_cap_violation_against_the_cap_it_was_given(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE)
    assert vs.main(["--csv", str(path), "--cap", "1"]) == 1
    assert "row_count" in capsys.readouterr().err


def test_cli_json_output_is_machine_readable(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = _write(tmp_path / "upload.csv", _PREVIOUS_ROUND_FILE)
    assert vs.main(["--csv", str(path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["violations"][0]["rule"] == "columns"
    assert payload["violations"][0]["source"] == vs.ORGANISERS


def test_cli_rejects_a_bad_cap_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE)
    with pytest.raises(SystemExit):
        vs.main(["--csv", str(path), "--cap", "0"])
    assert "--cap must be at least 1" in capsys.readouterr().err


def test_cli_needs_exactly_one_subject(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        vs.main([])
    with pytest.raises(SystemExit):
        vs.main([str(tmp_path), "--csv", str(tmp_path / "upload.csv")])


def test_cli_says_so_when_it_could_not_check_the_ordering(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = _write(tmp_path / "upload.csv", _GOOD_FILE)
    assert vs.main(["--csv", str(path)]) == 0
    assert "were NOT checked" in capsys.readouterr().out


# --- the build refuses -------------------------------------------------------
#
# These reuse the campaign fixture builder from test_submission_builder.py:
# campaigns built by feeding records through the real pipeline cascade, so a
# refusal here is a refusal on the pipeline's own output shape.

from test_submission_builder import (  # noqa: E402
    _build_campaign,
    _default_records,
    _read_csv,
)


def test_build_refuses_and_writes_nothing_when_a_row_breaks_a_rule(
    tmp_path: Path,
) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    # Break one row in the campaign's own deliverable CSV: a 9-mer, which the
    # cascade's spec_compliance stage does not reject (it has no length floor).
    csv_path = next(campaign.glob("*_top*.csv"))
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        rows = [dict(r) for r in reader]
    rows[1]["sequence"] = "ACDEFGHIK"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(bb.BundleError) as excinfo:
        bb.build_bundle(campaign, out_dir)

    message = str(excinfo.value)
    assert "refusing to write a submission bundle" in message
    assert "`length`" in message
    assert "row 2" in message
    assert "9 characters" in message
    assert not out_dir.exists(), "a refused build must leave nothing behind"


def test_build_refusal_names_every_broken_row_not_just_the_first(
    tmp_path: Path,
) -> None:
    campaign = _build_campaign(tmp_path)
    csv_path = next(campaign.glob("*_top*.csv"))
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        rows = [dict(r) for r in reader]
    rows[0]["sequence"] = "ACDEFGHIK"
    rows[2]["sequence"] = "ACDEFGH"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(bb.BundleError) as excinfo:
        bb.build_bundle(campaign, tmp_path / "bundle")

    message = str(excinfo.value)
    assert "row 1" in message and "row 3" in message


def test_build_refuses_when_the_cap_is_met_but_a_class_is_unmappable(
    tmp_path: Path,
) -> None:
    records = _default_records()
    records[0].binder_format = "fab_heavy_light"
    campaign = _build_campaign(tmp_path, records=records)

    with pytest.raises(bb.BundleError, match="no known competition"):
        bb.build_bundle(campaign, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_build_cli_exits_nonzero_and_prints_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    campaign = _build_campaign(tmp_path)
    csv_path = next(campaign.glob("*_top*.csv"))
    text = csv_path.read_text()
    csv_path.write_text(text.replace("ADEFGHIKLMNPQRST", "ADEFGHIKL"))

    rc = bb.main([str(campaign), "--out", str(tmp_path / "bundle")])

    assert rc == 2
    err = capsys.readouterr().err
    assert "[FAIL]" in err
    assert "`length`" in err
    assert "Nothing was written" in err
    assert not (tmp_path / "bundle").exists()


def test_build_leaves_nothing_behind_when_rendering_fails(tmp_path: Path) -> None:
    """All-or-nothing, not just for rule violations.

    The CSVs are written before the write-up is rendered, so a failure in
    rendering used to leave a directory holding exactly the two CSVs -- no
    manifest, which is what the next rebuild looks for before it is willing
    to overwrite. A malformed `egfr_groundtruth/results.json` is the real
    way to get there.
    """
    from test_submission_builder import _fake_repo

    fake_repo = _fake_repo(tmp_path)
    results = fake_repo / bb.GROUND_TRUTH_RESULTS_RELPATH
    results.parent.mkdir(parents=True)
    results.write_text("{ this is not json")
    campaign = _build_campaign(fake_repo, name="render_fails")
    out_dir = tmp_path / "bundle"

    with pytest.raises(bb.BundleError, match="malformed JSON"):
        bb.build_bundle(campaign, out_dir)

    assert not out_dir.exists(), (
        "a failed build must not leave the CSVs behind: a directory with no "
        "manifest.json is what blocks the next rebuild"
    )


def test_a_failed_build_does_not_delete_what_was_already_there(
    tmp_path: Path,
) -> None:
    """The cleanup must only remove a directory this build created."""
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "not_a_bundle"
    out_dir.mkdir()
    (out_dir / "important.txt").write_text("keep me\n")

    with pytest.raises(bb.BundleError, match="already exists"):
        bb.build_bundle(campaign, out_dir)

    assert (out_dir / "important.txt").read_text() == "keep me\n"


def test_build_records_the_rule_report_in_the_manifest(tmp_path: Path) -> None:
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    manifest = json.loads((out_dir / "manifest.json").read_text())
    report = manifest["format_validation"]
    assert {r["rule"] for r in report["rules"]} == set(vs.RULES)
    assert all(r["verdict"] == "passed" for r in report["rules"])
    assert report["rank_order_checked_against_ranked_set"] is True
    assert report["submitted_set_size"] == vs.DEFAULT_SUBMITTED_SET_SIZE

    doc = (out_dir / "SUBMISSION.md").read_text()
    assert "### The format rules this upload was checked against" in doc
    assert "CHOICE" in doc  # the one "rule" that is not the organisers'


def test_the_written_bundle_passes_the_standalone_validator(tmp_path: Path) -> None:
    """The check that matters on the day: the artifact, not the builder."""
    campaign = _build_campaign(tmp_path)
    out_dir = tmp_path / "bundle"
    bb.build_bundle(campaign, out_dir)

    assert vs.main([str(out_dir)]) == 0

    reference = vs.reference_from_designs_csv(out_dir / "designs.csv")
    assert reference  # the ordering rules were actually checkable
    assert (
        vs.validate_csv_file(
            out_dir / bb.COMPETITION_CSV_NAME, reference=reference
        )
        == []
    )


# --- binder_format normalization --------------------------------------------


def test_spec_named_binder_format_is_normalized_and_recorded() -> None:
    """The pilot's own output labelled designs `pdl1_demo_peptide`."""
    fmt, note = bb.normalize_binder_format("pdl1_demo_peptide")
    assert fmt == "peptide"
    assert note is not None and "spec name" in note
    assert bb.molecule_class_for("pdl1_demo_peptide") == "protein"


def test_an_exact_format_is_not_reported_as_normalized() -> None:
    assert bb.normalize_binder_format("nanobody") == ("nanobody", None)


def test_an_unrecognisable_format_still_raises() -> None:
    with pytest.raises(bb.BundleError, match="no known competition"):
        bb.normalize_binder_format("fab_kappa")


def test_normalization_is_reported_in_the_bundle(tmp_path: Path) -> None:
    records = _default_records()
    for record in records:
        if record.binder_format == "peptide":
            record.binder_format = "mytarget_peptide"
    campaign = _build_campaign(tmp_path, records=records)
    out_dir = tmp_path / "bundle"

    bb.build_bundle(campaign, out_dir)

    manifest = json.loads((out_dir / "manifest.json").read_text())
    notes = manifest["competition_csv"]["binder_format_normalizations"]
    assert len(notes) == 1
    assert "mytarget_peptide" in notes[0]
    assert "mytarget_peptide" in (out_dir / "SUBMISSION.md").read_text()

    # `molecule_class` is still derived and still checked against the
    # vocabulary -- it just lives in the companion CSV now, because the
    # upload file carries only the two columns the requirement names.
    upload_fields, _ = _read_csv(out_dir / bb.COMPETITION_CSV_NAME)
    assert upload_fields == ["name", "sequence"]
    _, companion = _read_csv(out_dir / bb.COMPANION_CSV_NAME)
    assert {r["molecule_class"] for r in companion} <= vs.COMPETITION_MOLECULE_CLASSES
