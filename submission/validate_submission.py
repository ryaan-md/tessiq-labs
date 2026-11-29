#!/usr/bin/env python3
"""Check a finished submission package against the competition's stated rules.

This module exists because the alternative is discovering a format problem
on upload day. Every rule the organisers state about the upload CSV is
written here as a check that runs, with the rule's own wording and where
that wording comes from attached to it, so a failure names the rule and the
row rather than printing "invalid".

The rules, and their provenance -- which is tracked per rule because they do
not all have the same standing:

  ORGANISERS   stated on the organisers' own pages for THIS round.
               - the upload is one CSV per team whose columns are `name`
                 and `sequence`
               - each design is ONE CHAIN
               - each design is up to 250 residues
               - only the 20 standard residues
               - rows are ranked, best design first

  CHOICE       how many designs we submit. The current round's page states
               NO per-team design cap, so the number of rows is our decision
               rather than a limit to obey: `DEFAULT_SUBMITTED_SET_SIZE`
               below, passed in as `cap` and never hardcoded at a call site.
               It is still enforced as a ceiling -- a file carrying more rows
               than the size this bundle declares is a package that does not
               match its own notes -- but it is labelled `CHOICE` wherever it
               is reported so nobody reads it back as an organiser rule.

  PACKAGE      not a published rule at all: an invariant of a package this
               repo built. A duplicate design name, a sequence that does not
               match the one the ranked CSV carries for that design, a row
               the ranked set has never heard of -- none of these is
               forbidden by the organisers, and each one means the package
               is not the thing the rest of the bundle describes.

Usage:

    python3 submission/validate_submission.py out/pdl1_demo/submission_bundle
    python3 submission/validate_submission.py --csv path/to/upload.csv --cap 50

Exit status is 0 when every check passes and 1 when any check fails, so this
is usable as the last step of a procedure run by someone in a hurry.
`submission/build_bundle.py` calls `check_or_raise` on the rows it is about
to write AND on the file it wrote, and refuses to leave a bundle behind when
either fails.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# --- the rules, as data ------------------------------------------------------

# The required columns of the upload file, in order. The current round's page
# asks for exactly two: "one CSV per team with the columns `name` and
# `sequence`, ranked best first". It does NOT ask for `molecule_class` -- that
# was the previous round's spec, and this module used to require it. Extra
# columns may well be harmless, but a strict parser is a real risk against no
# upside, so the `columns` rule below requires exactly these two and rejects
# anything more. The richer per-design metrics (including the binder format
# and its `molecule_class`) ship in the bundle's companion CSV instead; see
# `build_bundle.py`.
COMPETITION_CSV_COLUMNS = ["name", "sequence"]

# The fixed vocabulary the previous round's `molecule_class` column drew from.
# No longer part of the upload file, and therefore no longer a rule checked
# against it. It is kept because `build_bundle.py` still maps each design's
# `binder_format` onto it for the companion CSV, and that mapping still
# refuses to guess at a format it does not know.
COMPETITION_MOLECULE_CLASSES = frozenset(
    {"protein", "nanobody", "scfv", "fab_kappa", "fab_lambda"}
)

MIN_DESIGN_LENGTH = 10
MAX_DESIGN_LENGTH = 250

# How many designs we submit, and the only place that number is written.
# Threaded through as the `cap` parameter everywhere rather than read as a
# literal, so changing it is one flag rather than a code edit.
#
# WHY 50. The current round's page states no per-team design cap at all, so
# this is not a limit being obeyed -- it is a choice. 50 is the captain's
# instruction: submit the top 50, ranked best first, and cut later if needed.
# The previous round's per-target limit of 20 is still reachable, as
# `--cap 20` here and `--competition-cap 20` on `build_bundle.py`; it is no
# longer a hard constraint on what the pipeline can produce.
#
# There is one unresolved risk attached to submitting more rather than fewer,
# and it is recorded in the bundle's own notes rather than guessed at here:
# see `build_bundle.AVERAGING_RISK_NOTE`.
DEFAULT_SUBMITTED_SET_SIZE = 50

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

# Characters that mean "this cell holds more than one chain" (or holds a
# padded/wrapped sequence) rather than "this residue letter is wrong". They
# are checked separately from the residue alphabet because they are
# different rules about different mistakes: a `:`-joined two-chain design
# should be reported against the one-chain rule that actually forbids it,
# not as a bad residue letter.
CHAIN_SEPARATORS = ":/|\\,;.-*+_"

ORGANISERS = "ORGANISERS"
CHOICE = "CHOICE"
PACKAGE = "PACKAGE"

# There is no `INFERRED` tag any more. It existed for exactly one rule --
# that only the 20 standard residues are permitted, which was read off the
# manufacturing partner's stated capability rather than any published page.
# The current round's requirements state it directly, so that rule is
# ORGANISERS and the tag has nothing left to label. `--allow-nonstandard-
# residues` survives as the opt-out, which is still worth having if a later
# round widens the alphabet; it just no longer downgrades a rule to an
# inference.
SOURCE_NOTE = {
    ORGANISERS: "stated on the organisers' pages for this round",
    CHOICE: (
        "OUR OWN CHOICE of how many designs to submit -- the organisers "
        "state no per-team cap for this round"
    ),
    PACKAGE: "integrity of a package this repo built; not a published rule",
}

# rule id -> (one-line statement of the rule, provenance)
RULES: dict[str, tuple[str, str]] = {
    "columns": (
        f"the CSV's columns are exactly {COMPETITION_CSV_COLUMNS}, in that order",
        ORGANISERS,
    ),
    "row_count": (
        "the CSV carries at least one design and at most the submitted-set "
        "size this bundle declares",
        CHOICE,
    ),
    "rank_order": (
        "rows are in our own rank order, best design first",
        ORGANISERS,
    ),
    "single_chain": (
        "every design is one chain: one unbroken run of residue letters, "
        "with no chain separator, whitespace or padding",
        ORGANISERS,
    ),
    "length": (
        f"every design is at most {MAX_DESIGN_LENGTH} residues (the "
        f"organisers' ceiling) and at least {MIN_DESIGN_LENGTH} (ours: the "
        "organisers state no floor, and a shorter cell is a packaging "
        "accident rather than a binder)",
        ORGANISERS,
    ),
    "residue_alphabet": (
        f"every residue is one of the {len(STANDARD_AA)} standard amino acids, "
        "uppercase",
        ORGANISERS,
    ),
    "name_present": (
        "every design has a name, with no leading or trailing whitespace",
        PACKAGE,
    ),
    "name_unique": ("no design name appears twice", PACKAGE),
    "sequence_unique": (
        "no sequence appears twice (a duplicate spends a row of the "
        "submitted set without adding a design)",
        PACKAGE,
    ),
    "encoding": (
        "the file is plain ASCII with no byte-order mark and no ragged or "
        "blank rows",
        PACKAGE,
    ),
    "known_design": (
        "every submitted row is a design the ranked set actually contains, "
        "carrying that design's own sequence",
        PACKAGE,
    ),
    "best_overall_first": (
        "row 1 is the full ranked set's own best design, as the bundle's "
        "SUBMISSION.md states it is",
        PACKAGE,
    ),
}


class SubmissionInvalid(RuntimeError):
    """Raised when a package violates a rule. Carries the violations."""

    def __init__(self, violations: Sequence["Violation"], subject: str) -> None:
        self.violations = list(violations)
        self.subject = subject
        super().__init__(render(self.violations, subject))


@dataclass(frozen=True)
class Violation:
    """One broken rule, at one place, in terms a tired reader can act on."""

    rule: str
    row: int | None  # 1-based data row (CSV line number is row + 1)
    name: str | None
    detail: str

    @property
    def rule_text(self) -> str:
        return RULES[self.rule][0]

    @property
    def source(self) -> str:
        return RULES[self.rule][1]

    def render(self) -> str:
        where = "file" if self.row is None else f"row {self.row}"
        if self.name:
            where += f" ({self.name})"
        return (
            f"[{self.source}] rule `{self.rule}` broken at {where}\n"
            f"    rule:  {self.rule_text}\n"
            f"    found: {self.detail}"
        )


def render(violations: Sequence[Violation], subject: str) -> str:
    if not violations:
        return f"{subject}: all checks passed"
    head = (
        f"{subject}: {len(violations)} rule violation(s). This package is NOT "
        "safe to upload."
    )
    body = "\n".join(v.render() for v in violations)
    # Only the tags this report actually used. Explaining a provenance that
    # nothing in the report carries is noise between a reader on a deadline
    # and the rows they have to go and fix.
    used = [k for k in SOURCE_NOTE if any(v.source == k for v in violations)]
    tail = (
        "\nProvenance of each tag above:\n"
        + "\n".join(f"  {k}: {SOURCE_NOTE[k]}" for k in used)
    )
    return f"{head}\n\n{body}\n{tail}"


# --- the checks --------------------------------------------------------------


def validate_table(
    fieldnames: Sequence[str] | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    cap: int = DEFAULT_SUBMITTED_SET_SIZE,
    reference: Mapping[str, Mapping[str, Any]] | None = None,
    allow_nonstandard_residues: bool = False,
) -> list[Violation]:
    """Check an in-memory upload table. Returns every violation found.

    `fieldnames` is the column order as written (None when the caller has
    only rows and the column order is checked elsewhere). `rows` are the
    upload rows in file order.

    `reference`, when given, maps design name -> the ranked set's own record
    for that design, carrying at least `rank` (1 = best) and `sequence`. It
    is what makes the rank-order rule checkable at all: "best first" is a
    claim about an ordering that lives outside this file. Without it the
    rank rules are skipped rather than assumed -- `rank_checked()` says
    which happened, so a caller can refuse to report a package as validated
    when the strongest ordering rule was never actually tested.

    Collecting every violation rather than raising on the first one is
    deliberate: on a deadline, learning that three rows are short is worth
    more than learning that one is.
    """
    # A bad size is a caller bug, not a package violation: raise before
    # collecting anything, so the error is about the argument rather than
    # buried in a report the caller never asked for.
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise ValueError(f"cap must be a positive int, got {cap!r}")

    out: list[Violation] = []

    if fieldnames is not None and list(fieldnames) != COMPETITION_CSV_COLUMNS:
        out.append(
            Violation(
                "columns",
                None,
                None,
                f"columns are {list(fieldnames)}",
            )
        )

    if not rows:
        out.append(Violation("row_count", None, None, "the CSV has no data rows"))
    elif len(rows) > cap:
        out.append(
            Violation(
                "row_count",
                None,
                None,
                f"{len(rows)} rows, {len(rows) - cap} over the declared "
                f"submitted-set size of {cap}",
            )
        )

    seen_names: dict[str, int] = {}
    seen_seqs: dict[str, int] = {}

    for i, row in enumerate(rows, start=1):
        raw_name = row.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
        label = name.strip() or None

        if not name.strip():
            out.append(Violation("name_present", i, None, f"name is {raw_name!r}"))
        elif name != name.strip():
            out.append(
                Violation(
                    "name_present",
                    i,
                    label,
                    f"name has leading/trailing whitespace: {raw_name!r}",
                )
            )
        else:
            first = seen_names.get(name)
            if first is not None:
                out.append(
                    Violation("name_unique", i, label, f"already used at row {first}")
                )
            else:
                seen_names[name] = i

        raw_seq = row.get("sequence")
        seq = raw_seq if isinstance(raw_seq, str) else ""

        separators = sorted(
            {c for c in seq if c in CHAIN_SEPARATORS or c.isspace()}
        )
        if separators:
            out.append(
                Violation(
                    "single_chain",
                    i,
                    label,
                    "sequence holds character(s) "
                    f"{[c if not c.isspace() else repr(c) for c in separators]}, "
                    "which mean more than one chain (or a padded cell), not a "
                    "residue",
                )
            )

        bad_residues = sorted(
            {
                c
                for c in seq
                if c not in STANDARD_AA
                and not (c in CHAIN_SEPARATORS or c.isspace())
            }
        )
        if bad_residues and not allow_nonstandard_residues:
            offenders = set(bad_residues)
            positions = [
                str(p) for p, c in enumerate(seq, start=1) if c in offenders
            ]
            out.append(
                Violation(
                    "residue_alphabet",
                    i,
                    label,
                    f"character(s) {bad_residues} at 1-based position(s) "
                    f"{', '.join(positions[:12])}"
                    f"{' ...' if len(positions) > 12 else ''}",
                )
            )

        if not (MIN_DESIGN_LENGTH <= len(seq) <= MAX_DESIGN_LENGTH):
            out.append(
                Violation(
                    "length",
                    i,
                    label,
                    f"{len(seq)} characters"
                    + (" (empty sequence)" if not seq else ""),
                )
            )

        if seq:
            first_seq = seen_seqs.get(seq)
            if first_seq is not None:
                out.append(
                    Violation(
                        "sequence_unique",
                        i,
                        label,
                        f"identical to the sequence at row {first_seq}",
                    )
                )
            else:
                seen_seqs[seq] = i

    # No `molecule_class` check here any more: the current round's upload file
    # does not carry that column, so a rule about its vocabulary would have
    # nothing to read. The check did not disappear -- it moved to where the
    # column now lives. `build_bundle.molecule_class_for` maps each design's
    # `binder_format` onto `COMPETITION_MOLECULE_CLASSES` for the companion
    # CSV and still raises on a format it has no mapping for, so an unknown
    # format still refuses the whole build.

    out.extend(_rank_violations(rows, reference))
    return out


def _rank_violations(
    rows: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Any]] | None,
) -> list[Violation]:
    """Check best-first ordering against the ranked set the rows came from.

    The organisers ask for our own rank order, best first. That cannot be
    read off the upload CSV alone -- it carries no score -- so it is checked
    against the ranked deliverable (`designs.csv`), joined on design name.

    An EMPTY mapping counts as no reference, not as a ranked set containing
    nothing. Otherwise a `designs.csv` that parsed to zero usable records --
    a renamed id column, say -- would blame every submitted row for not
    being in the ranked set, while `rank_checked` simultaneously reported
    the ordering rules as never checked. Both statements cannot be true.
    """
    if not reference or not rows:
        return []

    out: list[Violation] = []
    ranks: list[tuple[int, int, str | None]] = []  # (row, rank, name)

    for i, row in enumerate(rows, start=1):
        name = (row.get("name") or "").strip()
        label = name or None
        ref = reference.get(name)
        if ref is None:
            out.append(
                Violation(
                    "known_design",
                    i,
                    label,
                    "this name is not in the ranked set, so its rank -- and "
                    "therefore the file's ordering -- cannot be checked",
                )
            )
            continue
        ref_seq = ref.get("sequence")
        row_seq = row.get("sequence")
        if isinstance(ref_seq, str) and ref_seq and ref_seq != row_seq:
            out.append(
                Violation(
                    "known_design",
                    i,
                    label,
                    "sequence does not match the one the ranked set carries "
                    "for this design",
                )
            )
        rank = ref.get("rank")
        if not isinstance(rank, int):
            out.append(
                Violation(
                    "known_design",
                    i,
                    label,
                    f"the ranked set carries no usable rank for it ({rank!r})",
                )
            )
            continue
        ranks.append((i, rank, label))

    for (prev_row, prev_rank, _), (row, rank, label) in zip(ranks, ranks[1:]):
        if rank <= prev_rank:
            out.append(
                Violation(
                    "rank_order",
                    row,
                    label,
                    f"ranked {rank} in the full set, but the row above it "
                    f"(row {prev_row}) is ranked {prev_rank}: the file is not "
                    "best-first",
                )
            )

    if ranks:
        best_available = min(
            (r for r in (ref.get("rank") for ref in reference.values())
             if isinstance(r, int)),
            default=None,
        )
        first_row, first_rank, first_label = ranks[0]
        if best_available is not None and first_rank != best_available:
            lead = (
                "this row"
                if first_row == 1
                else f"this row is the first whose rank could be read, and it"
            )
            out.append(
                Violation(
                    "best_overall_first",
                    first_row,
                    first_label,
                    f"{lead} is ranked {first_rank} in the full set, not "
                    f"{best_available}",
                )
            )
    return out


def rank_checked(reference: Mapping[str, Mapping[str, Any]] | None) -> bool:
    """Whether the rank-order rules were actually testable."""
    return bool(reference)


# --- reading the real files --------------------------------------------------


def read_upload_csv(
    path: Path,
) -> tuple[list[str] | None, list[dict[str, str]], list[Violation]]:
    """Parse an upload CSV as the platform would see it, bytes first.

    Encoding problems are reported as violations rather than raised: a BOM or
    a stray non-ASCII byte is exactly the kind of thing that survives every
    in-memory check and then fails on upload, so it belongs in the same
    report as the rest.
    """
    out: list[Violation] = []
    raw = path.read_bytes()

    if raw.startswith(b"\xef\xbb\xbf"):
        out.append(
            Violation(
                "encoding",
                None,
                None,
                "the file starts with a UTF-8 byte-order mark, so the first "
                "column name is not read as `name` by a strict parser",
            )
        )
        raw = raw[3:]
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        out.append(
            Violation(
                "encoding",
                None,
                None,
                f"the file is not plain ASCII: {exc}",
            )
        )
        text = raw.decode("utf-8", errors="replace")

    records = list(csv.reader(io.StringIO(text, newline="")))
    if not records:
        out.append(Violation("encoding", None, None, "the file is empty"))
        return None, [], out

    header = records[0]
    rows: list[dict[str, str]] = []
    for line_no, record in enumerate(records[1:], start=2):
        data_row = len(rows) + 1
        if not record:
            out.append(
                Violation(
                    "encoding",
                    None,
                    None,
                    f"line {line_no} is blank; a blank line inside a CSV is a "
                    "row with no fields",
                )
            )
            continue
        if len(record) != len(header):
            out.append(
                Violation(
                    "encoding",
                    data_row,
                    record[0] if record else None,
                    f"line {line_no} has {len(record)} field(s), the header "
                    f"has {len(header)}",
                )
            )
        rows.append(dict(zip(header, record)))
    return header, rows, out


def reference_from_designs_csv(path: Path) -> dict[str, dict[str, Any]]:
    """Build the name -> ranked record map from the full deliverable CSV.

    `designs.csv` is `<campaign>_top<N>.csv` copied into the bundle: one row
    per selected design, carrying `rank` (1 = best), `design_id` and
    `sequence`. The upload CSV's `name` is that `design_id`.
    """
    reference: dict[str, dict[str, Any]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("design_id") or "").strip()
            if not name:
                continue
            raw_rank = (row.get("rank") or "").strip()
            try:
                rank: int | None = int(raw_rank)
            except ValueError:
                rank = None
            reference[name] = {"rank": rank, "sequence": row.get("sequence") or ""}
    return reference


def reference_from_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Same map, from the ranked rows already in memory.

    Used by `build_bundle.py`, which has just read the deliverable CSV and
    should not re-read it from disk to check the file it is about to write.
    Rows without a usable `rank` column fall back to their position in the
    sequence, which is the order the pipeline's own `write_csv` sorted them
    into (best first).
    """
    reference: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(rows, start=1):
        name = (row.get("design_id") or "").strip()
        if not name:
            continue
        raw_rank = str(row.get("rank") or "").strip()
        try:
            rank = int(raw_rank)
        except ValueError:
            rank = position
        reference[name] = {"rank": rank, "sequence": row.get("sequence") or ""}
    return reference


def validate_csv_file(
    path: Path,
    *,
    cap: int = DEFAULT_SUBMITTED_SET_SIZE,
    reference: Mapping[str, Mapping[str, Any]] | None = None,
    allow_nonstandard_residues: bool = False,
) -> list[Violation]:
    """Validate the upload CSV as it exists on disk."""
    fieldnames, rows, violations = read_upload_csv(path)
    return violations + validate_table(
        fieldnames,
        rows,
        cap=cap,
        reference=reference,
        allow_nonstandard_residues=allow_nonstandard_residues,
    )


def check_or_raise(
    violations: Sequence[Violation],
    subject: str,
) -> None:
    """Raise `SubmissionInvalid` when anything is wrong, with the full report."""
    if violations:
        raise SubmissionInvalid(violations, subject)


def rule_report(
    *,
    cap: int,
    n_rows: int,
    rank_was_checked: bool,
    allow_nonstandard_residues: bool,
) -> dict[str, Any]:
    """The machine-readable record of what was checked, for a manifest.

    Written by `build_bundle.py` into the bundle's `manifest.json`. A package
    that merely says "validated" does not say against what; this lists every
    rule by id, its wording, its provenance, and whether it was checked or
    deliberately skipped.
    """
    rules = []
    for rule_id, (text, source) in RULES.items():
        if rule_id in ("rank_order", "best_overall_first") and not rank_was_checked:
            verdict = "not checked: no ranked set was available to check against"
        elif rule_id == "residue_alphabet" and allow_nonstandard_residues:
            verdict = "not enforced: --allow-nonstandard-residues was passed"
        else:
            verdict = "passed"
        rules.append(
            {"rule": rule_id, "statement": text, "source": source, "verdict": verdict}
        )
    return {
        # Named for what it is -- the size we chose -- rather than "cap",
        # which would read to a reviewer as a limit the organisers set.
        "submitted_set_size": cap,
        "n_rows": n_rows,
        "rank_order_checked_against_ranked_set": rank_was_checked,
        "nonstandard_residues_allowed": allow_nonstandard_residues,
        "source_notes": SOURCE_NOTE,
        "rules": rules,
    }


def rule_summary_markdown(report: Mapping[str, Any]) -> str:
    """One compact table of what was checked, for SUBMISSION.md."""
    lines = [
        "Before this bundle was written, the upload CSV was checked "
        "mechanically against every rule below -- both as rows in memory and "
        "as the file on disk, read back after writing. The build refuses to "
        "produce a bundle when any check fails, so a bundle existing at all "
        "means these passed.",
        "",
        "| Rule | What it requires | Where the rule comes from | Verdict |",
        "| --- | --- | --- | --- |",
    ]
    for rule in report.get("rules", []):
        lines.append(
            f"| `{rule['rule']}` | {rule['statement']} | {rule['source']} | "
            f"{rule['verdict']} |"
        )
    lines.append("")
    lines.append(
        "`ORGANISERS` rules are stated on the organisers' pages for this "
        "round: two columns named `name` and `sequence`, one chain per "
        "design, up to 250 residues, the 20 standard residues, ranked best "
        "first. `CHOICE` marks the one rule that is not a rule at all -- how "
        "many designs to submit. The organisers state no per-team cap, so "
        "the row count is our decision; it is enforced as a ceiling only so "
        "that the file cannot disagree with the size this bundle says it "
        "submits. `PACKAGE` rules are this repo's own integrity checks on "
        "the package."
    )
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Check a submission package against the competition's stated "
            "rules. Exits 0 when every check passes, 1 when any fails."
        )
    )
    ap.add_argument(
        "bundle",
        type=Path,
        nargs="?",
        help=(
            "a bundle directory written by submission/build_bundle.py "
            "(validates its competition_submission.csv against its designs.csv)"
        ),
    )
    ap.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="validate this upload CSV directly instead of a bundle directory",
    )
    ap.add_argument(
        "--designs-csv",
        type=Path,
        default=None,
        help=(
            "the full ranked CSV to check best-first ordering against; "
            "defaults to <bundle>/designs.csv. Without one, the rank-order "
            "rules are reported as not checked rather than assumed to hold"
        ),
    )
    ap.add_argument(
        "--cap",
        type=int,
        default=DEFAULT_SUBMITTED_SET_SIZE,
        help=(
            "the submitted-set size to enforce as a ceiling "
            f"(default: {DEFAULT_SUBMITTED_SET_SIZE}). The organisers state "
            "no per-team cap for this round, so this is our own declared "
            "size, not a limit of theirs"
        ),
    )
    ap.add_argument(
        "--allow-nonstandard-residues",
        action="store_true",
        help=(
            "downgrade the residue-alphabet rule to a note. The current "
            "round states the 20-standard-residue rule directly, so this is "
            "not an escape from an inference any more -- it exists only for "
            "the case where a later round widens the alphabet"
        ),
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="print the violations as JSON instead of prose",
    )
    args = ap.parse_args(argv)

    if bool(args.bundle) == bool(args.csv):
        ap.error("pass exactly one of a bundle directory or --csv")
    # A bad --cap would otherwise reach validate_table and raise ValueError
    # at someone in a hurry, as a traceback.
    if args.cap < 1:
        ap.error(f"--cap must be at least 1, got {args.cap}")

    if args.csv:
        upload = args.csv
        designs = args.designs_csv
    else:
        upload = args.bundle / "competition_submission.csv"
        designs = args.designs_csv or (args.bundle / "designs.csv")
        if not upload.is_file():
            print(
                f"[FAIL] {upload} does not exist; is "
                f"{args.bundle} a bundle directory?",
                file=sys.stderr,
            )
            return 1

    if not upload.is_file():
        print(f"[FAIL] no such file: {upload}", file=sys.stderr)
        return 1

    reference = None
    if designs is not None and designs.is_file():
        reference = reference_from_designs_csv(designs)

    violations = validate_csv_file(
        upload,
        cap=args.cap,
        reference=reference,
        allow_nonstandard_residues=args.allow_nonstandard_residues,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "subject": str(upload),
                    "ok": not violations,
                    "rank_order_checked": rank_checked(reference),
                    "violations": [
                        {
                            "rule": v.rule,
                            "source": v.source,
                            "row": v.row,
                            "name": v.name,
                            "statement": v.rule_text,
                            "found": v.detail,
                        }
                        for v in violations
                    ],
                },
                indent=2,
            )
        )
        return 1 if violations else 0

    if violations:
        print(f"[FAIL] {render(violations, str(upload))}", file=sys.stderr)
        return 1

    print(f"[OK] {upload}: every check passed")
    if not rank_checked(reference):
        print(
            "     NOTE: no ranked CSV was available, so the rank-order rules "
            "('best first') were NOT checked.",
        )
    if args.allow_nonstandard_residues:
        print(
            "     NOTE: --allow-nonstandard-residues was passed, so the "
            "residue-alphabet rule was not enforced.",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
