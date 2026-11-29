#!/usr/bin/env python3
"""Assemble a finished campaign directory into a self-contained submission bundle.

The competition's rubric scores four things, and three of them reward the
quality of the argument rather than the quality of the numbers:

    Rationale           -- why this site, why this format.
    Evidence in silico   -- predicted complexes, the scores and why those
                            scores, how the team filtered, how diverse the
                            designs are.
    Novelty              -- how new the methods and approach are.
    Pitch                -- clear, and honest about what could fail.

This script reads a finished campaign's own output files back and writes a
`SUBMISSION.md` with one section per criterion, in that order, plus an
unscored "Files in this bundle" section explaining what to upload. The
reasoning is stated in prose rather than left for a reviewer to reconstruct.

    python3 submission/build_bundle.py out/pdl1_demo
    python3 submission/build_bundle.py out/pdl1_demo --out /tmp/bundle
    python3 submission/build_bundle.py out/pdl1_demo --competition-cap 12 \
        --set-size-reason "12 is where the set-size curve's marginal cost ..."

Every number this script prints is read from the campaign's own output
files. If an expected file is missing, or a row doesn't carry a figure, the
bundle says so explicitly instead of guessing or carrying over an example.

Nothing is written until the upload CSV's own rows have passed every rule in
`submission/validate_submission.py`, and the file written is then read back
off disk and checked again. A package that breaks a rule leaves no files
behind and the error names the rule and the row: the failure mode this
guards against is a bundle that looks finished and is rejected on upload.

Three CSVs and a tools note come out of this, and which is which matters:

    competition_submission.csv   THE UPLOAD. Exactly the two columns the
                                 organisers ask for, `name` and `sequence`,
                                 ranked best first. Nothing else.
    submitted_designs_with_metrics.csv
                                 the same designs, with every metric the
                                 campaign recorded for them plus the binder
                                 format and its `molecule_class`. Supporting
                                 material; never the upload.
    designs.csv                  the full ranked set, unmodified.
    TOOLS.md                     the short note on tools used, which the
                                 organisers ask for alongside the CSV.

The upload file carries ONLY `name` and `sequence` because that is what the
requirement names. It used to carry `molecule_class` as well, from the
previous round's spec, and that column has moved to
`submitted_designs_with_metrics.csv`: extra columns may be harmless, but a
strict parser is a real risk against no upside.

The submitted set holds up to `--competition-cap` designs (default
`DEFAULT_SUBMITTED_SET_SIZE`, 50). When the full set already fits, every row
goes. When it doesn't, this script reruns the same diversity-aware selection
`pipeline/selection.py` used to build the full set --
`pipeline/diversity.py::select_diverse` -- capped at `--competition-cap`
instead of the campaign's larger `n_final`, so the rows actually submitted
carry the same cluster/fold-spread guarantee the full set does, rather than
inheriting whatever spread a plain score-sorted prefix happens to have. See
`select_competition_rows` below.

The current round's page states NO per-team design cap, so that number is a
choice rather than a limit: `--set-size-reason` records the argument for the
size this bundle actually submits, in `SUBMISSION.md` and in
`manifest.json`, so the choice is visible rather than inherited. One
unresolved risk bears on it -- the previous round ranked entrants on the
MEAN score across their collection, which would punish submitting more --
and every bundle states it rather than resolving it; see
`AVERAGING_RISK_NOTE`.

Rationale module contract
--------------------------
A separate module (under `pipeline/`, owned by someone else) is expected to
write `rationale.json` into the campaign directory, alongside `funnel.json`
and `validation.json`. Until it lands -- or for a campaign it never ran
against -- this script degrades cleanly: the Rationale section says plainly
that no argument was generated, rather than inventing one.

The contract this script reads, tolerantly: a JSON object at
`<campaign_dir>/rationale.json` with optional string fields `site` (why this
site/target/epitope) and `format` (why this binder format). Any other
string-valued top-level field is surfaced too, under "additional notes",
so a close-but-not-exact shape still shows up rather than being silently
dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# This script's own repo location, so it can reuse pipeline/diversity.py's
# selection logic -- rather than reimplementing it -- to re-cap the
# competition CSV at its own, smaller size. Independent of
# `find_repo_root`/`campaign_dir` below, which locate the repo a *campaign's*
# structure files came from; this is simply where this script itself lives.
_PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))

# This script's own directory, so `validate_submission` imports whether this
# file is run as a script (where it is already on the path) or imported as a
# module from somewhere else.
_SUBMISSION_DIR = Path(__file__).resolve().parent
if str(_SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(_SUBMISSION_DIR))

from config import DiversitySpec  # noqa: E402
from diversity import DiversityError, select_diverse  # noqa: E402

import validate_submission as vs  # noqa: E402

MANIFEST_NAME = "manifest.json"
COMPETITION_CSV_NAME = "competition_submission.csv"
# The companion file. Everything the upload file is not allowed to carry --
# every metric the campaign recorded, the binder format, its competition
# `molecule_class` -- for exactly the designs that are being submitted. The
# organisers encourage supporting material, and our own analysis needs these
# columns; the point of a second file is that neither need is a reason to put
# a column the requirement did not ask for into the file that gets parsed.
COMPANION_CSV_NAME = "submitted_designs_with_metrics.csv"
TOOLS_NOTE_NAME = "TOOLS.md"

# Scratch column `select_competition_rows` ranks on, added to copies of the
# campaign's rows and removed again before they are used. Named with a
# leading underscore so it cannot collide with a column the pipeline writes.
_SUBMISSION_SCORE_KEY = "_submission_score"
RATIONALE_FILENAME = "rationale.json"
POSITIVE_CONTROL_RELPATH = Path("positive_control") / "records.jsonl"
CONTROL_DATASET_RELPATH = Path("control") / "pdl1_positive_control.jsonl"

# The upload CSV's required columns and the `molecule_class` vocabulary are
# RULES, not choices this script makes, and the submitted-set size is one
# number with one home. All three live in
# `submission/validate_submission.py` beside the checks that enforce them --
# one definition, checked and used from the same place. Re-exported here
# because callers (and this file) have always read them off this module.
#
# `DEFAULT_SUBMITTED_SET_SIZE` is not an organiser cap. The current round's
# page states no per-team limit at all, so it is our declared size; pass a
# different one as `--competition-cap`, with `--set-size-reason` recording
# why. The previous round's limit of 20 is still reachable that way.
COMPETITION_CSV_COLUMNS = vs.COMPETITION_CSV_COLUMNS
COMPETITION_MOLECULE_CLASSES = vs.COMPETITION_MOLECULE_CLASSES
DEFAULT_SUBMITTED_SET_SIZE = vs.DEFAULT_SUBMITTED_SET_SIZE

# The one risk attached to the size of the submitted set that this repository
# cannot resolve, written into every bundle so that whoever decides the final
# count sees it rather than rediscovering it.
#
# It is stated as an open question on purpose. The previous round's scoring
# repository is a published fact; whether it still applies is not, and the
# current page the requirements came from is silent on it. Guessing either way
# -- padding to 50 as if averaging were gone, or cutting to a handful as if it
# were certain -- would be a decision dressed up as a finding.
AVERAGING_RISK_NOTE = (
    "**Unresolved: how many designs to submit may be a scored choice.** The "
    "previous round's published scoring repository ranked entrants by the "
    "**average** score across their whole submitted collection. Under that "
    "rule every design below a set's own mean lowers the rank, submitting "
    "more actively hurts, and the right size is small. The current round's "
    "requirements page says nothing about it either way, so we do not know "
    "whether it still applies. This bundle is ranked best design first, "
    "which protects us if the organisers take a top-N of the file -- and "
    "does nothing for us if they average the whole of it. The count is "
    "therefore a live decision, not a setting: it is "
    "`--competition-cap`, and `pipeline/set_size_curve.py` measures what "
    "each size costs in collection mean and buys in distinct clusters if "
    "the averaging rule turns out to hold."
)

# Recorded when no `--set-size-reason` is given, so the bundle says plainly
# that the size is an unexamined default rather than implying a decision
# nobody made.
UNSTATED_SET_SIZE_REASON = (
    "no reason recorded: the set size was left at this repository's default "
    "without a stated argument for submitting that many. The organisers "
    "state no per-team cap, so the default is a choice nobody defended "
    "rather than a limit obeyed -- and see the averaging risk below for why "
    "the number can cost real rank. Run `pipeline/set_size_curve.py` against "
    "this campaign's scored records and pass the chosen size as "
    "`--competition-cap` with `--set-size-reason`"
)

# This pipeline's `binder_format` values, relabeled into that vocabulary.
# `peptide` and `miniprotein` are both single-chain proteins in the
# competition's scheme; there is no separate "peptide" class to submit as.
#
# This table is what THIS PIPELINE produces, and it is not the organisers'
# list of accepted formats. Theirs, as published, is any binder format --
# miniprotein, peptide, nanobody (VHH) or scFv as one chain with its linker
# -- and is not stated to be exhaustive. `scfv` appears below because the
# mapping is known, not because the pipeline can generate one: specgen
# refuses scFv (docs/TOOL_FACTS.md section 2). Nothing here or in the
# generated bundle should be read as the complete set of what may be
# submitted.
BINDER_FORMAT_TO_MOLECULE_CLASS: dict[str, str] = {
    "miniprotein": "protein",
    "peptide": "protein",
    "nanobody": "nanobody",
    "scfv": "scfv",
}

# The short note on tools used, which the organisers ask for alongside the
# CSV. Declared here, as a table, for two reasons: the bundle has to name
# versions and nothing in a campaign's output records them, and a note that
# drifts out of step with what actually ran is worse than no note.
#
# `pinned_in` is the file that actually pins each version, and
# `tests/test_submission_builder.py::test_declared_tool_versions_match_their_pins`
# reads those files and fails when a row here disagrees with one. That test is
# the only thing standing between this table and a confident lie, so do not
# edit a version here without changing the pin it names.
@dataclass(frozen=True)
class ToolUsed:
    role: str  # what it was used FOR, in the organisers' terms
    name: str
    version: str  # "" when genuinely unpinned; say so rather than invent one
    pinned_in: str | None  # repo-relative file holding the pin, or None
    note: str = ""


TOOLS_USED: list[ToolUsed] = [
    ToolUsed(
        role="generate",
        name="BoltzGen",
        version="0.3.2",
        pinned_in="modal/app_boltzgen.py",
        note="one-shot binder generation, the wide path",
    ),
    ToolUsed(
        role="generate",
        name="Mosaic (escalante-bio/mosaic)",
        version="6349d9e",
        pinned_in="modal/app_mosaic.py",
        note=(
            "gradient refinement against the differentiable ipSAE term, the "
            "deep path; a git commit, not a release"
        ),
    ),
    ToolUsed(
        role="predict structures",
        name="Boltz-2",
        version="2.2.0",
        pinned_in="modal/app_score.py",
        note="co-folding of each design with the target",
    ),
    ToolUsed(
        role="score",
        name="ipSAE (dunbracklab/IPSAE, ipsae.py)",
        version="",
        pinned_in=None,
        note=(
            "the ranking metric, run as the authors' own script against "
            "Boltz-2's output. Cloned at build time from the repository's "
            "default branch and NOT pinned to a commit: stated rather than "
            "implied, because it means a rebuild could score against a "
            "different revision"
        ),
    ),
]

# One reviewer-facing sentence per known funnel stage: what it rejects, and
# why that matters. Keyed by the stage names pipeline/selection.py emits
# (`run_cascade`'s `funnel` list); the actual thresholds in each sentence
# come from that stage's own recorded `rationale`, not from this dict.
STAGE_EXPLANATIONS: dict[str, str] = {
    "generated": (
        "The starting pool: every candidate either generator produced, "
        "before any filtering."
    ),
    "spec_compliance": (
        "Rejects designs that violate the competition's hard format rules "
        "(more than one chain, too long, or a non-standard residue). These "
        "are disqualifying regardless of how well a design would otherwise "
        "score."
    ),
    "dedupe": (
        "Rejects exact duplicate sequences. Both generators can "
        "independently rediscover the same sequence, and counting a "
        "duplicate twice would inflate the apparent size of the set "
        "without adding an independent design."
    ),
    "sequence_qc": (
        "Rejects sequences with manufacturability red flags -- an unpaired "
        "cysteine, long hydrophobic runs, poor solubility, or known "
        "liability motifs such as deamidation or glycosylation sites. These "
        "are properties of the sequence alone and don't depend on a "
        "structure prediction. Which of them are actually applied is the "
        "stage's own recorded rationale in the funnel table above, not this "
        "sentence: two gates this stage used to run -- a blanket cysteine "
        "ban and a predicted-instability cutoff -- were measured against 378 "
        "real laboratory outcomes, found to be removing real binders faster "
        "than non-binders, and turned off."
    ),
    "self_consistency": (
        "Rejects designs whose predicted backbone, refolded with the "
        "target present, deviates too far from the shape they were "
        "designed to have. A binder that can't keep its own designed "
        "shape under refolding is less likely to fold as intended."
    ),
    "interface_confidence": (
        "Rejects designs where the structure predictor itself is not "
        "confident the two chains form a defined interface at all, "
        "independent of the headline ipSAE threshold applied next."
    ),
    "ipsae_threshold": (
        "Rejects designs below the refold confidence threshold for "
        "actually forming a binder-target interface -- the primary "
        "structural evidence gate in this pipeline."
    ),
    "diversity_select": (
        "Not a quality rejection: this stage caps how many designs from "
        "the same sequence family can appear in the final set and "
        "guarantees representation across binder formats, so the "
        "submitted set isn't one lucky hit repeated fifty times."
    ),
}

SCORING_RATIONALE = """\
**Why a different model scores the design than the one that designed it,
and how far that argument actually goes.** Every selected design is
re-folded by Boltz-2 and ipSAE is recomputed on that refold, so no score in
this bundle is a generator's own opinion of its own output: a score produced
by the designing model partly measures that model agreeing with itself, not
whether a binder and target actually form an interface. The limit of the
argument is stated here rather than left to be discovered. Boltz-2 did not
*write* these sequences, but it is not a predictor they are naive to --
BoltzGen's own filter ranks its candidates on Boltz-2 confidence, and this
pipeline's Mosaic path ranks and gradient-refines against Boltz-2 as well,
so candidates arrive already selected to make Boltz-2 confident. "The scorer
never designed this sequence" is accurate. "The scorer has never seen
anything like this sequence" is not, and this bundle does not claim it.

**Why the headline number is the lower of the two directions, not the
higher one the scoring script prints by default.** The Dunbrack `ipsae.py`
reference implementation prints the `max` of the two asymmetric ipSAE
directions (binder->target, target->binder). The published 0.61
rule-of-thumb threshold for "probably a real interface" is defined on the
`min` of those two directions, not the `max`. This bundle's headline column,
`ipsae_min`, is derived from the two directional rows rather than read off
the row the tool prints first.

**One predictor does the ranking, and the measurement that it is not an
idiosyncratic one.** The ranking rests on `ipsae_min` alone. On the 28 real
scored designs from this project's first end-to-end run, ranking on
`ipsae_min` reproduced the ordering the organisers' own published scoring
pipeline produces, exactly: Spearman 1.0000, Kendall tau 1.0000 (0 discordant
pairs of 377), top-20 overlap 20/20, top-5 5/5, and the same 8 of 28 designs
above the 0.61 threshold. That is one target and one run, so the magnitudes
are a single sample; the ordering agreement is the claim being made.

**Why `ipsae_consensus` is in the CSV but equal to `ipsae_min`.** It was
designed as `min(ipsae_min, esmfold2_ipsae_min)` -- a second ipSAE from
ESMFold2, computed by BoltzGen, taken conservatively so that a design
scoring well on only one predictor could not be carried by it. **No released
BoltzGen computes that column.** All 28 release artifacts (wheel and sdist)
of all 14 published versions were scanned byte-wise for the case-insensitive
substring `esm`: zero hits (`docs/TOOL_FACTS.md`). `esmfold2_ipsae_min` and
`ipsae_disagreement` are therefore empty on every real row, and
`ipsae_consensus` equals `ipsae_min` exactly. The columns are kept so the
absence is visible in the data rather than only in prose. Had that second
score existed it would not have been independent corroboration either:
BoltzGen, Boltz-2 and ESMFold2 share architectural ancestry, so agreement
between them is a consistency check between related models.
"""

HONEST_LIMITATION = """\
A pre-registered benchmark ([binder-bench](\
https://github.com/ninaphatak/binder-bench)) tested 378 experimentally
assayed de novo binders against a real target and compared their ipSAE
scores to whether they actually bound. ipSAE's accuracy at telling real
binders from non-binders was **0.512** -- on a scale where 0.5 is a coin
flip and 1.0 is a perfect predictor. That is the *raw* metric, measured by
someone else; this pipeline's own scoring of the same 378 designs separates
them better, and the figures are under "Novelty" above rather than repeated
here, because they are a measurement this bundle makes of itself.

Both numbers point the same way about what a ranking is. ipSAE is the best
available in-silico proxy, and it is what this competition's rubric asks
for, but this bundle is a **prioritised shortlist, not a prediction that any
design binds.** Row 1 of the CSV is the design the available evidence likes
best among the ones generated -- it is not a design known, or even strongly
expected, to actually bind the target in a lab. Two measured reasons to hold
that line rather than merely say it: the separation above is built on 53
real binders on one target that is not this one, and inside the designs that
clear this cascade's own threshold the score has no ordering power left at
all. Treat every ranking in this bundle as a shortlist to test, not a
verdict.
"""

NOVELTY_FRAMING = """\
The generative models used here -- BoltzGen and Mosaic -- are the same ones
available to any other team entering this competition; they are not
themselves a novel contribution of this project. What is genuinely unusual
here is the epistemic work: checking whether this project's own scoring and
selection can be trusted, rather than only reporting what it produced. Each
item below is assembled from whatever of that checking work actually exists
for this build; an item with nothing to show is reported as not done, not
assumed.
"""

_IPSAE_THRESHOLD_RE = re.compile(r"ipSAE_min\s*>\s*([0-9.]+)")


class BundleError(RuntimeError):
    """A problem serious enough that no bundle should be written."""


@dataclass
class ComplexCollection:
    included: list[str] = field(default_factory=list)
    missing_on_disk: list[tuple[str, str]] = field(default_factory=list)
    not_recorded: list[str] = field(default_factory=list)


def find_repo_root(start: Path) -> Path | None:
    """Walk upward from `start` looking for the repo's own marker files."""
    cur = start.resolve()
    for _ in range(8):
        if (cur / "pipeline").is_dir() and (cur / "run.py").is_file():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent
    return None


def find_csv(campaign_dir: Path) -> Path:
    name = campaign_dir.name
    exact = campaign_dir / f"{name}_top50.csv"
    if exact.exists():
        return exact
    matches = sorted(campaign_dir.glob(f"{name}_top*.csv"))
    if not matches:
        raise BundleError(
            f"no deliverable CSV found in {campaign_dir} (expected a file "
            f"like '{name}_top50.csv', written by `./run.py select`)"
        )
    if len(matches) > 1:
        raise BundleError(
            f"more than one candidate CSV in {campaign_dir}: "
            f"{[m.name for m in matches]}; pass an unambiguous campaign dir"
        )
    return matches[0]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(row) for row in reader]
    if not rows:
        raise BundleError(f"{path}: has a header but no data rows")
    return rows


def read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise BundleError(f"{path}: malformed JSON: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise BundleError(f"{path}:{i}: malformed JSON: {exc}") from exc
    return out


def _floats(rows: list[dict[str, str]], col: str) -> list[float]:
    out = []
    for r in rows:
        raw = (r.get(col) or "").strip()
        if not raw:
            continue
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def is_synthetic_row(row: dict[str, str]) -> bool:
    source = (row.get("ipsae_source") or "")
    notes = (row.get("notes") or "")
    return "SYNTHETIC" in source or "SYNTHETIC" in notes


def synthetic_banner(rows: list[dict[str, str]]) -> str | None:
    total = len(rows)
    n_synth = sum(1 for r in rows if is_synthetic_row(r))
    if n_synth == 0:
        return None
    if n_synth == total:
        return (
            "# ⚠️ SYNTHETIC DEMO DATA -- NOT A REAL SUBMISSION\n\n"
            f"Every one of the {total} rows in this bundle is a synthetic "
            "placeholder sequence from a dry run of the pipeline "
            "(`ipsae_source` / `notes` marks each one `SYNTHETIC`). No real "
            "binder was designed or scored. This bundle exists to exercise "
            "the submission builder, not to be evaluated as a competition "
            "entry."
        )
    return (
        "# ⚠️ PARTIALLY SYNTHETIC CAMPAIGN\n\n"
        f"{n_synth} of {total} rows in this bundle are synthetic placeholder "
        "sequences from a dry run (`ipsae_source` / `notes` marks them "
        "`SYNTHETIC`). This campaign is not a finished real run; do not "
        "evaluate it as a competition submission."
    )


def collect_complexes(
    rows: list[dict[str, str]], repo_root: Path | None, campaign_dir: Path, dest: Path
) -> ComplexCollection:
    dest.mkdir(parents=True, exist_ok=True)
    out = ComplexCollection()
    for row in rows:
        design_id = row.get("design_id") or "UNKNOWN"
        sf = (row.get("structure_file") or "").strip()
        if not sf:
            out.not_recorded.append(design_id)
            continue
        candidate = Path(sf)
        if candidate.is_absolute():
            src = candidate
        elif repo_root is not None:
            src = repo_root / candidate
        else:
            src = campaign_dir.parent / candidate
        if src.is_file():
            ext = src.suffix or ".cif"
            shutil.copy2(src, dest / f"{design_id}{ext}")
            out.included.append(design_id)
        else:
            out.missing_on_disk.append((design_id, sf))
    return out


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# What `chain_sequences` emits for a three-letter code it cannot map.
UNKNOWN_RESIDUE = "X"


def chain_sequences(path: Path) -> dict[str, str] | None:
    """One-letter sequence per chain in an mmCIF or PDB file, or None.

    Returns None rather than raising when the file is in a layout this
    cannot read: the structures are optional supporting material, so a
    parsing limitation here must never be able to block an upload. The
    caller reports "could not check" in that case.

    mmCIF column positions are read from the `_atom_site` loop header
    rather than assumed, because Boltz-2's output order is not guaranteed
    and silently reading the wrong column would make every design look
    mismatched.

    `UNKNOWN_RESIDUE` ("X") marks a three-letter code this does not map --
    a selenomethionine, a modified or non-standard residue. The caller must
    treat a chain containing it as unreadable rather than as a mismatch: the
    sequence it produces cannot match any design's, and blaming the design
    for that would be this check inventing an inconsistency.
    """
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None

    # Keyed by (position, insertion code): dropping the insertion code would
    # collide two residues onto one key and silently shorten the sequence.
    chains: dict[str, dict[tuple[int, str], str]] = {}

    if path.suffix.lower() in (".cif", ".mmcif"):
        columns: list[str] = []
        in_loop = False
        for line in text.splitlines():
            if line.startswith("_atom_site."):
                columns.append(line.split(".", 1)[1].strip())
                in_loop = True
                continue
            if in_loop and line.startswith(("ATOM", "HETATM")):
                fields = line.split()
                if len(fields) != len(columns):
                    return None
                record = dict(zip(columns, fields))
                comp = record.get("label_comp_id")
                seq_id = record.get("auth_seq_id") or record.get("label_seq_id")
                asym = (
                    record.get("auth_asym_id")
                    or record.get("label_asym_id")
                    or "?"
                )
                if comp is None or seq_id is None:
                    return None
                try:
                    position = int(seq_id)
                except ValueError:
                    continue
                icode = record.get("pdbx_PDB_ins_code") or ""
                if icode in ("?", "."):  # mmCIF's two spellings of "absent"
                    icode = ""
                chains.setdefault(asym, {})[(position, icode)] = THREE_TO_ONE.get(
                    comp, UNKNOWN_RESIDUE
                )
    else:
        for line in text.splitlines():
            if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
                continue
            comp = line[17:20].strip()
            asym = line[21:22].strip() or "?"
            try:
                position = int(line[22:26])
            except ValueError:
                continue
            icode = line[26:27].strip()
            chains.setdefault(asym, {})[(position, icode)] = THREE_TO_ONE.get(
                comp, UNKNOWN_RESIDUE
            )

    if not chains:
        return None
    return {
        asym: "".join(residues[k] for k in sorted(residues))
        for asym, residues in chains.items()
    }


def verify_complex_sequences(
    rows: list[dict[str, str]], complexes: ComplexCollection, dest: Path
) -> dict[str, list[str]]:
    """Does each shipped structure actually contain its design's sequence?

    A structure filed under design X that holds a different molecule is a
    quiet way to discredit the whole bundle: a reviewer opens the complex,
    reads off a sequence, and it is not the one in the CSV. Nothing upstream
    checks this -- `structure_file` is a path recorded by the scoring stage,
    and a mix-up there survives every other check in this package.

    Reported, not enforced. The complexes are optional material and the
    upload CSV does not depend on them, so a mismatch (or a file this cannot
    parse) is stated loudly in `SUBMISSION.md` and `manifest.json` rather
    than refusing to produce a submission over supporting material.

    `mismatched` is reserved for the case this check can actually establish:
    the file parsed, no chain in it carries this design's sequence, and
    nothing about the parse was uncertain. Everything else -- a file that
    would not parse, a chain holding a residue code this reader does not
    map, a row with no sequence to compare against -- goes to `unreadable`,
    because "could not tell" printed as "a real inconsistency" would be this
    check manufacturing a defect.
    """
    by_id = {row.get("design_id"): row.get("sequence") or "" for row in rows}
    result: dict[str, list[str]] = {"matched": [], "mismatched": [], "unreadable": []}
    for design_id in complexes.included:
        expected = by_id.get(design_id, "")
        candidates = sorted(dest.glob(f"{design_id}.*"))
        if not candidates:
            result["unreadable"].append(design_id)
            continue
        sequences = chain_sequences(candidates[0])
        if sequences is None or not expected:
            result["unreadable"].append(design_id)
        elif expected in sequences.values():
            result["matched"].append(design_id)
        elif any(UNKNOWN_RESIDUE in seq for seq in sequences.values()):
            result["unreadable"].append(design_id)
        else:
            result["mismatched"].append(design_id)
    return result


def render_filtering_section(funnel: dict[str, Any] | None) -> str:
    if funnel is None or not funnel.get("funnel"):
        return (
            "**Not measured.** No `funnel.json` was found for this campaign "
            "(it is written by `./run.py select`), so the filter cascade "
            "cannot be reported here. No counts are estimated in its place."
        )
    lines = [
        "| stage | in | out | dropped | rationale |",
        "|---|---:|---:|---:|---|",
    ]
    for stage in funnel["funnel"]:
        lines.append(
            f"| `{stage['name']}` | {stage['n_in']} | {stage['n_out']} | "
            f"{stage['n_dropped']} | {stage['rationale']} |"
        )
    lines.append("")
    for stage in funnel["funnel"]:
        explanation = STAGE_EXPLANATIONS.get(stage["name"])
        if explanation is None:
            continue
        lines.append(
            f"- **`{stage['name']}`** ({stage['n_in']} → {stage['n_out']}, "
            f"{stage['n_dropped']} dropped): {explanation}"
        )
    return "\n".join(lines)


def render_diversity_section(funnel: dict[str, Any] | None) -> str:
    diversity = (funnel or {}).get("diversity_final")
    if not diversity:
        return (
            "**Not measured.** No diversity report was found for the final "
            "set (expected under `diversity_final` in `funnel.json`)."
        )
    lines = [
        "Sequence diversity is measured as pairwise sequence identity: a "
        "global BLOSUM62 alignment between every pair of selected "
        "sequences, normalized by the length of the shorter sequence, with "
        "sequences greedily grouped into clusters at a fixed identity "
        "threshold (`pipeline/diversity.py`).",
        "",
        f"- final set: **{diversity['n_sequences']}** designs in "
        f"**{diversity['n_clusters']}** sequence clusters "
        f"(largest cluster: {diversity['largest_cluster']} designs)",
        f"- mean pairwise identity: **{diversity['mean_pairwise_identity']:.3f}**"
        f" (median {diversity['median_pairwise_identity']:.3f}, "
        f"max {diversity['max_pairwise_identity']:.3f})",
        f"- binder format spread: {diversity['per_format_counts']}",
        f"- sequence length range: {diversity['length_range'][0]}"
        f"-{diversity['length_range'][1]} aa",
        "",
    ]
    if diversity.get("structural_computed"):
        lines.append(
            "**Structural (fold-level) diversity was also measured**, via "
            "pairwise TM-score between predicted binder structures "
            "(`pipeline/diversity.py`'s `fold_cluster`, merging sequence "
            "clusters whose structures fold alike):"
        )
        lines.append("")
        lines.append(
            f"- **{diversity.get('n_fold_clusters')}** fold cluster(s) "
            f"across **{diversity.get('n_structures')}**/{diversity['n_sequences']} "
            "designs that had a predicted structure to compare "
            f"(largest fold cluster: {diversity.get('largest_fold_cluster')} designs)"
        )
    else:
        reason = diversity.get("structural_reason") or "not stated by the run"
        lines.append(
            "**Structural diversity (e.g. TM-score / fold-level clustering) "
            f"was not computed for this campaign: {reason}.** The figures "
            "above describe sequence diversity only and may understate how "
            "diverse the designs are structurally; this is stated rather "
            "than filled in with a sequence-only figure standing in for it."
        )
    return "\n".join(lines)


def render_scoring_section(rows: list[dict[str, str]]) -> str:
    ipsae_min_vals = _floats(rows, "ipsae_min")
    consensus_vals = _floats(rows, "ipsae_consensus")
    footer_bits = []
    if ipsae_min_vals:
        footer_bits.append(
            f"`ipsae_min` across the {len(ipsae_min_vals)} selected designs "
            f"ranges {min(ipsae_min_vals):.3f}-{max(ipsae_min_vals):.3f}"
        )
    if consensus_vals:
        footer_bits.append(
            f"`ipsae_consensus` ranges {min(consensus_vals):.3f}-"
            f"{max(consensus_vals):.3f}"
        )
    footer = ""
    if footer_bits:
        footer = "\n\nIn this run, " + "; ".join(footer_bits) + " (read from `designs.csv`)."
    return SCORING_RATIONALE + footer


def render_complexes_section(
    complexes: ComplexCollection,
    n_total: int,
    sequence_check: dict[str, list[str]] | None = None,
    n_submitted: int | None = None,
) -> str:
    lines = []
    if complexes.included:
        lines.append(
            f"**{len(complexes.included)}** of {n_total} selected designs' "
            "predicted structures are included under `complexes/`, one file "
            "per design, named `<design_id>.<ext>` so each can be matched "
            "to its row in `designs.csv` by `design_id` without guesswork."
        )
        if n_submitted is not None and n_submitted < n_total:
            lines.append("")
            lines.append(
                f"These cover the whole ranked set, not only the "
                f"{n_submitted} rows of the upload CSV: a structure here "
                "whose design is absent from "
                f"`{COMPETITION_CSV_NAME}` is one the submitted set left "
                "out, kept because the evidence for a design does not stop "
                "being evidence when the submitted set does not reach it."
            )
    if sequence_check is not None and complexes.included:
        matched = sequence_check.get("matched") or []
        mismatched = sequence_check.get("mismatched") or []
        unreadable = sequence_check.get("unreadable") or []
        lines.append("")
        if matched and not mismatched and not unreadable:
            lines.append(
                f"Each of those {len(matched)} files was parsed and one of its "
                "chains carries exactly the sequence `designs.csv` lists for "
                "that design -- so the structure filed under a design really "
                "is a complex of that design, not of another one."
            )
        else:
            lines.append(
                "Checked whether each file actually contains its design's own "
                "sequence on one of its chains: "
                f"**{len(matched)} match**, "
                f"**{len(mismatched)} do not**, "
                f"{len(unreadable)} could not be parsed to tell."
            )
            if mismatched:
                lines.append("")
                lines.append(
                    "The mismatched files are a real inconsistency in this "
                    "bundle and are listed rather than quietly shipped: "
                    + ", ".join(f"`{d}`" for d in mismatched)
                    + ". The upload CSV does not depend on them -- it carries "
                    "the sequences from `designs.csv` -- but a reviewer "
                    "reading a sequence off one of these structures would not "
                    "get the design the CSV submitted."
                )
            if unreadable:
                lines.append("")
                lines.append(
                    "Could not be parsed by this check (a layout its reader "
                    "does not handle; the file itself may be fine): "
                    + ", ".join(f"`{d}`" for d in unreadable)
                    + "."
                )
    if complexes.not_recorded:
        if not complexes.included and not complexes.missing_on_disk:
            lines.append(
                f"**No predicted structure files were recorded for any of "
                f"the {n_total} selected designs** (the `structure_file` "
                "column is empty for every row). This campaign's scoring "
                "stage did not persist a structure per design, so no "
                "complexes are included in this bundle -- this is reported "
                "rather than left silent or filled in with a placeholder."
            )
        else:
            lines.append(
                f"{len(complexes.not_recorded)} design(s) have no recorded "
                "structure file at all (empty `structure_file` column): "
                f"{', '.join(complexes.not_recorded)}."
            )
    if complexes.missing_on_disk:
        lines.append(
            f"{len(complexes.missing_on_disk)} design(s) recorded a "
            "structure file path that no longer exists on disk, so it could "
            "not be copied into this bundle:"
        )
        for design_id, path in complexes.missing_on_disk:
            lines.append(f"  - `{design_id}`: `{path}`")
    return "\n".join(lines)


def normalize_binder_format(binder_format: str) -> tuple[str, str | None]:
    """Resolve a `binder_format` to one of this pipeline's four known formats.

    Returns `(format, note)`; `note` is None for an exact match and a
    sentence naming what was normalized otherwise.

    The BoltzGen path does not always label a design with its bare format.
    Specs are written as `<campaign>_<format>.yaml` (`pipeline/specgen.py`),
    and the collected designs of the project's own 219-candidate pilot came
    back carrying `binder_format: "pdl1_demo_peptide"` -- the spec's name,
    not the format. That is a labelling bug upstream of this script, in the
    generator's collection step, and this script cannot fix it there. What it
    can do is refuse to be the reason a whole package is unbuildable over it,
    while never silently inventing a class: a value of the form
    `<anything>_<known format>` resolves to that known format and the
    normalization is recorded in the bundle (`SUBMISSION.md` and
    `manifest.json`), so a reader sees that a label was repaired rather than
    read.

    Anything else still raises. An unmapped class on the actual upload CSV is
    a submission-format bug, not something to default to "protein" and hope.
    """
    fmt = (binder_format or "").strip()
    if fmt in BINDER_FORMAT_TO_MOLECULE_CLASS:
        return fmt, None

    # Longest suffix wins, so a format whose name ends in another's (none
    # today, but the table is editable) resolves to the more specific one.
    for known in sorted(BINDER_FORMAT_TO_MOLECULE_CLASS, key=len, reverse=True):
        if fmt.endswith(f"_{known}"):
            return known, (
                f"`binder_format` {fmt!r} was read as {known!r}: the generator "
                f"labelled these designs with their spec name "
                f"(`<campaign>_<format>`) instead of their format"
            )

    raise BundleError(
        f"binder_format {binder_format!r} has no known competition "
        f"molecule_class mapping (known: "
        f"{sorted(BINDER_FORMAT_TO_MOLECULE_CLASS)}, or any of those with a "
        "campaign-name prefix); refusing to mislabel a competition "
        "submission rather than guess one"
    )


def molecule_class_for(binder_format: str) -> str:
    """Map this pipeline's `binder_format` to the competition's fixed vocabulary.

    Raises rather than guesses when a format has no known mapping -- see
    `normalize_binder_format`.
    """
    fmt, _ = normalize_binder_format(binder_format)
    cls = BINDER_FORMAT_TO_MOLECULE_CLASS[fmt]
    assert cls in COMPETITION_MOLECULE_CLASSES  # nosec: internal consistency check
    return cls


def select_competition_rows(
    rows: list[dict[str, str]],
    cap: int,
    diversity_spec: dict[str, Any] | None,
) -> tuple[list[dict[str, str]], bool, str]:
    """Choose which of the full ranked rows reach the competition CSV.

    Returns (chosen_rows, reselected, reason).

    When the full set already fits under `cap`, every row goes -- there is
    nothing to truncate, so no diversity concern. When it doesn't, this
    reruns `pipeline/diversity.py::select_diverse` on the full set, capped
    at `cap` instead of the campaign's larger `n_final`, using the same
    cluster/fold-identity thresholds the campaign itself used (recorded by
    `pipeline/selection.py::write_json` as `funnel.json`'s `diversity_spec`).
    That is what makes the rows actually submitted carry the same
    cluster/fold-spread guarantee the full set does, instead of inheriting
    whatever spread the first `cap` rows of a plain score-sorted list
    happen to have -- a diverse 50 can concentrate its top-20-by-score in a
    handful of clusters even though no cluster has more than
    `max_per_cluster` members overall.

    Falls back to plain top-of-rank truncation, and says so, when this
    campaign's `funnel.json` carries no `diversity_spec` (an older run, or
    one with no `funnel.json` at all) -- there is no recorded parameter set
    to rerun the selection with, so inventing one would be a guess rather
    than a measurement.
    """
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise BundleError(
            f"the submitted-set size must be a positive int, got {cap!r}"
        )
    if len(rows) <= cap:
        return (
            list(rows),
            False,
            "the full ranked set already fits within the submitted-set size; "
            "nothing to truncate",
        )
    if diversity_spec is None:
        return (
            list(rows[:cap]),
            False,
            "no `diversity_spec` was recorded in funnel.json for this "
            "campaign, so the diversity-aware selection could not be rerun "
            "at the submitted-set size; falling back to plain top-of-rank "
            "truncation by score",
        )

    try:
        spec = DiversitySpec(**diversity_spec)
    except TypeError as exc:
        raise BundleError(f"funnel.json's diversity_spec is malformed: {exc}") from exc

    # Rank on the same quantity `pipeline/selection.py` ranked on, by the
    # same rule, PER ROW: `ipsae_consensus` where the row has one, else
    # `ipsae_min` (selection.py:`run_cascade`, which builds
    # `r.ipsae_consensus if r.ipsae_consensus is not None else r.ipsae_min`).
    #
    # Choosing one column for the whole table instead would agree with that
    # only while the two columns are equal -- which they are today, because
    # no released BoltzGen computes `esmfold2_ipsae_min` and
    # `ipsae_consensus` therefore equals `ipsae_min` on every real row. The
    # day that column exists and differs on any row, a table-wide choice
    # would order the re-selection differently from `designs.csv`'s own
    # `rank`, and the rank-order check would turn that disagreement into a
    # refusal to build a perfectly good campaign.
    scored = []
    for row in rows:
        consensus = (row.get("ipsae_consensus") or "").strip()
        copy = dict(row)
        copy[_SUBMISSION_SCORE_KEY] = consensus or (row.get("ipsae_min") or "").strip()
        scored.append(copy)

    try:
        picked = select_diverse(
            scored,
            cap,
            score_key=_SUBMISSION_SCORE_KEY,
            seq_key="sequence",
            format_key="binder_format",
            spec=spec,
            structure_key="structure_file",
        )
    except DiversityError as exc:
        raise BundleError(
            f"could not rerun diversity-aware selection at the submitted-set "
            f"size: {exc}"
        ) from exc

    for row in picked:
        row.pop(_SUBMISSION_SCORE_KEY, None)

    return (
        picked,
        True,
        f"re-ran the campaign's own diversity-aware selection at the "
        f"submitted-set size of {cap} "
        "(instead of truncating the full ranked set by score alone), so the "
        "submitted rows carry the same cluster/fold-spread guarantee the full "
        "set does",
    )


def build_competition_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    """Map already-chosen rows onto the upload file and its companion.

    Which rows to choose, and in what order, is decided upstream by
    `select_competition_rows`; this only relabels columns.

    Returns `(upload_rows, companion_rows, format_notes)`.

    `upload_rows` carry exactly `COMPETITION_CSV_COLUMNS` -- `name` and
    `sequence` -- because that is what the requirement asks for, and a strict
    parser is a real risk against no upside for a third column nobody
    requested.

    `companion_rows` are the same designs in the same order, carrying
    `molecule_class` and the binder format and every column the campaign's
    own CSV recorded. The two are built together, from one pass, so they
    cannot describe different sets of designs.

    `format_notes` is every distinct repair `normalize_binder_format` had to
    make, so the bundle can say that a label was normalized instead of hiding
    it inside a relabeling.
    """
    # The three columns the companion adds in front of the campaign's own.
    # Spreading `**row` after them means a campaign CSV that already had one
    # of these names would silently overwrite it -- and overwriting `name`
    # would break the join to the upload file without breaking the build.
    # Refuse instead: a collision means the pipeline's output schema grew a
    # column that needs a decision, not a default.
    added = ("name", "submitted_rank", "molecule_class")
    for i, row in enumerate(rows, start=1):
        clash = sorted(set(added) & set(row))
        if clash:
            raise BundleError(
                f"row {i} ({row.get('design_id', '')}) of the campaign's own "
                f"CSV already carries the column(s) {clash}, which the "
                f"companion CSV adds. Writing it would overwrite the "
                f"campaign's value (or, for `name`, silently break the join "
                f"to {COMPETITION_CSV_NAME}). Rename the pipeline's column "
                "or the companion's; do not let one shadow the other."
            )

    upload: list[dict[str, str]] = []
    companion: list[dict[str, str]] = []
    notes: list[str] = []
    # Every unmappable format, not just the first: on a deadline, one error
    # naming all three bad rows beats three rebuilds.
    failures: list[str] = []
    for i, row in enumerate(rows, start=1):
        design_id = row.get("design_id", "")
        raw_format = row.get("binder_format", "")
        try:
            _, note = normalize_binder_format(raw_format)
        except BundleError as exc:
            failures.append(f"  row {i} ({design_id}): {exc}")
            continue
        if note is not None and note not in notes:
            notes.append(note)
        upload.append({"name": design_id, "sequence": row.get("sequence", "")})
        # `name` and `submitted_rank` first, so the join key to the upload
        # file and this design's place in the submitted order are the two
        # things a reader sees without scrolling. The campaign's own columns
        # follow, unmodified: `rank` among them is the rank in the FULL
        # ranked set, which is not the same number as `submitted_rank`
        # whenever the set was re-selected at a smaller size.
        companion.append(
            {
                "name": design_id,
                "submitted_rank": str(len(upload)),
                "molecule_class": molecule_class_for(raw_format),
                **row,
            }
        )
    if failures:
        raise BundleError(
            "refusing to write a submission bundle: "
            f"{len(failures)} row(s) carry a `binder_format` with no known "
            "competition `molecule_class`.\n" + "\n".join(failures) + "\n"
            "Nothing was written."
        )
    return upload, companion, notes


def write_competition_csv(competition_rows: list[dict[str, str]], path: Path) -> Path:
    """Write the upload file: exactly the required columns, nothing else.

    `extrasaction="raise"` rather than the default `"ignore"`: a row that
    somehow carries a column the requirement does not ask for must stop the
    build, not be quietly dropped on the way out. Silently correct output
    from wrong input is how the previous round's third column survived as
    long as it did.
    """
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=COMPETITION_CSV_COLUMNS, extrasaction="raise"
        )
        w.writeheader()
        w.writerows(competition_rows)
    return path


def write_companion_csv(companion_rows: list[dict[str, str]], path: Path) -> Path:
    """Write the supporting-material CSV for exactly the submitted designs.

    The column order is taken from the first row and every later row is
    checked against it, so a campaign CSV whose rows disagree about their own
    columns fails here rather than producing a ragged file.
    """
    if not companion_rows:
        raise BundleError(
            "refusing to write an empty companion CSV: no designs were "
            "selected for submission"
        )
    fieldnames = list(companion_rows[0])
    for i, row in enumerate(companion_rows[1:], start=2):
        if list(row) != fieldnames:
            raise BundleError(
                f"row {i} of the submitted set carries different columns "
                f"from row 1 ({sorted(set(row) ^ set(fieldnames))}); the "
                "campaign's own CSV is not rectangular"
            )
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="raise")
        w.writeheader()
        w.writerows(companion_rows)
    return path


def render_tools_note(rows: list[dict[str, str]]) -> str:
    """The short note on tools used, which the organisers ask for.

    Short is the specification, not a style preference: the requirement is "a
    short note on the tools used", and `submission/PITCH.md` already exists
    for the long-form argument. This names what was used to generate, to
    predict structures and to score, with versions, and stops.

    The generators listed as having actually produced the submitted designs
    are read from the campaign's own `generator` column rather than assumed
    from `TOOLS_USED`, so a note on a campaign that ran only one path does
    not claim both.
    """
    generators = sorted(
        {(row.get("generator") or "").strip() for row in rows} - {""}
    )
    lines = [
        "# Tools used",
        "",
        "Short note, as asked for alongside the CSV. Each version below is "
        "the one this repository pins for that tool, not a figure recorded "
        "by the campaign: a campaign's output files do not carry tool "
        f"versions. `{MANIFEST_NAME}` lists the same tools machine-readably, "
        "naming the file each pin lives in so any claim here can be checked "
        "against the code that ran.",
        "",
        "| Used to | Tool | Version |",
        "| --- | --- | --- |",
    ]
    for tool in TOOLS_USED:
        version = tool.version or "unpinned (see note)"
        lines.append(f"| {tool.role} | {tool.name} | `{version}` |")
    lines.append("")
    for tool in TOOLS_USED:
        if tool.note:
            lines.append(f"- **{tool.name}** -- {tool.note}.")
    lines.append("")
    if generators:
        lines.append(
            "The submitted designs' own `generator` column names "
            + ", ".join(f"`{g}`" for g in generators)
            + f", recorded per design in `{COMPANION_CSV_NAME}`."
        )
    else:
        lines.append(
            "This campaign's CSV records no `generator` for its designs, so "
            "which path produced which design cannot be stated from it."
        )
    lines.append("")
    lines.append(
        "Everything above ran on Modal (`modal/`); the filter cascade, "
        "diversity selection and this bundle are this repository's own code."
    )
    return "\n".join(lines)


def render_set_size_note(
    cap: int, reason: str | None, n_competition_rows: int, n_rows: int
) -> str:
    """State the submitted-set size, why it is that size, and the open risk.

    The organisers state no per-team cap, so the size of the set is a choice
    this team makes. A bundle that shows a set of N without saying why N has
    not actually made that choice -- it has inherited one -- so this section
    says which it is, and ends with `AVERAGING_RISK_NOTE` in every case,
    because the reason the number might cost rank is unresolved regardless of
    how the number was arrived at.
    """
    stated = (reason or "").strip()
    head = (
        f"The submitted set holds up to **{cap}** design(s); this bundle's "
        f"`{COMPETITION_CSV_NAME}` carries {n_competition_rows} of the "
        f"{n_rows} in the full ranked set, ranked best design first. The "
        "organisers state no per-team design cap for this round, so this "
        "number is our own choice and not a limit we were given."
    )
    if stated:
        body = f"{head} The reason recorded for that size: {stated}"
    elif n_competition_rows < cap:
        # The nag below would be a false statement here: nothing was submitted
        # "up to the declared size", because the cascade did not produce that
        # many.
        body = (
            f"{head} The size did not bind -- the filter cascade selected "
            f"{n_rows} design(s), fewer than the {cap} this bundle would "
            "submit -- so every selected design is submitted and no set-size "
            "choice was made. To submit fewer than were selected, pass "
            "`--competition-cap` with `--set-size-reason`."
        )
    else:
        body = (
            f"{head} {UNSTATED_SET_SIZE_REASON[0].upper()}"
            f"{UNSTATED_SET_SIZE_REASON[1:]}."
        )
    return f"{body}\n\n{AVERAGING_RISK_NOTE}"


def render_files_note(
    csv_name: str,
    n_rows: int,
    cap: int,
    n_competition_rows: int,
    reselected: bool,
) -> str:
    # Whether the upload CSV's rows are the ranked file's rows, in the same
    # order, or a diversity-aware re-selection out of it. Said explicitly
    # because "the top N" and "N chosen for spread" are different claims and
    # a reviewer cannot tell which one they are holding from the file alone.
    if n_competition_rows == n_rows:
        order_note = (
            "These are the same designs as `designs.csv`'s, in the same "
            "order: nothing was truncated or re-selected, so this file is "
            "two columns of that one and nothing else."
        )
    else:
        order_note = (
            "Row 1 is always this run's single best-scoring design (the same "
            f"row 1 as `{csv_name}`'s), since the top score always clears its "
            "own cluster/fold first -- but per the above, rows after it are "
            "not guaranteed to be a prefix of that file."
        )

    if n_competition_rows == n_rows:
        capped_note = f"all {n_competition_rows} selected designs"
    elif reselected:
        capped_note = (
            f"{n_competition_rows} of the {n_rows} selected designs, chosen by "
            f"re-running this campaign's own diversity-aware selection "
            f"(`pipeline/diversity.py::select_diverse`) at {cap} instead "
            "of the campaign's larger `n_final` -- **not** the top rows of "
            f"`{csv_name}` by score alone. Membership can differ from a plain "
            "prefix of that file: a lower-scoring design can appear here "
            "because it is the strongest member of a cluster or fold a plain "
            "score cut would have skipped, and a higher-scoring one can be "
            "left out because its cluster already has a representative in "
            "this smaller set"
        )
    else:
        capped_note = (
            f"the top {n_competition_rows} of {n_rows} selected designs "
            f"(this bundle's declared submitted-set size, {cap}), taken by "
            "score alone -- this campaign's `funnel.json` has no recorded "
            "`diversity_spec` to rerun the diversity-aware selection at this "
            "smaller size, so no cluster/fold-spread guarantee is made for "
            "this file specifically (see `designs.csv`'s own diversity "
            "numbers for the larger set)"
        )
    return (
        f"This bundle carries three CSVs and a tools note. Only one of the "
        f"three is the upload.\n\n"
        f"**1. `{COMPETITION_CSV_NAME}` -- THE FILE TO UPLOAD.** Exactly the "
        "two columns the requirement names and nothing else "
        f"(`{'`, `'.join(COMPETITION_CSV_COLUMNS)}`), ranked best design "
        f"first, covering {capped_note}. {order_note} `name` is "
        f"`{csv_name}`'s own `design_id` and `sequence` is its `sequence`: a "
        "column selection, not a new computation. No further column is "
        "included, deliberately -- a third column the requirement does not "
        "ask for could only ever be ignored by a tolerant parser or reject "
        "the file outright with a strict one.\n\n"
        f"**2. `{COMPANION_CSV_NAME}` ({n_competition_rows} rows) -- the "
        "same designs, annotated.** Supporting material, never the upload. "
        "It carries, for exactly the designs being submitted, every metric "
        "the campaign recorded plus `molecule_class` (this design's "
        "`binder_format` mapped onto the competition's class vocabulary) and "
        "`submitted_rank` (its place in the upload file, which is not the "
        f"same as the `rank` column's place in the full set whenever the set "
        "was re-selected at a smaller size). Join it to the upload on "
        "`name`.\n\n"
        "On formats: the organisers accept any binder format -- miniprotein, "
        "peptide, nanobody (VHH), or scFv as one chain with its linker -- "
        "and that list is as published, not stated to be exhaustive. This "
        "pipeline generates the first three; it does not generate scFv, and "
        "`binder_format` in the files above therefore names only what it "
        "produced, never the set of what may be submitted.\n\n"
        f"**3. `{csv_name}` ({n_rows} rows) -- the full ranked set,** "
        "unmodified, copied into this bundle as `designs.csv`. The "
        "organisers encourage extra metrics and a write-up alongside the "
        "minimal upload, because which designs get synthesized is decided on "
        "predicted design quality, novelty, and method novelty, not by "
        "re-sorting on any single column. Row 1 is the best design by the "
        "final selection, and rows are sorted best-to-worst. The headline "
        "column, and the only column the ranking rests on, is `ipsae_min`; "
        "`ipsae_consensus` is present but equals it, for the reason given "
        "under \"Evidence in silico\" -> \"The scores, and why those "
        "scores\" below.\n\n"
        f"**And `{TOOLS_NOTE_NAME}`** -- the short note on the tools used, "
        "which the organisers ask for alongside the CSV: what generated the "
        "designs, what predicted their structures, what scored them, with "
        "versions.\n\n"
        "No CSV restates the full column dictionary. For a "
        "column-by-column explanation of every field in `designs.csv`, see "
        "`docs/GUIDE.md`, section 6 (\"What's in the CSV\"), and section 8 "
        "(\"The honest limit\") in the source repository this campaign was "
        "run from."
    )


# --- 1. Rationale ------------------------------------------------------------


def read_rationale(campaign_dir: Path) -> dict[str, Any] | None:
    return read_json_if_present(campaign_dir / RATIONALE_FILENAME)


def render_rationale_section(rationale: dict[str, Any] | None) -> str:
    if rationale is None:
        return (
            f"**Not generated.** No `{RATIONALE_FILENAME}` was found for "
            "this campaign. This pipeline does not (yet, or for this run) "
            "produce a structured argument for why this site and this "
            "binder format were chosen. Rather than invent one here, this "
            "bundle states plainly that the argument was not generated."
        )
    site = rationale.get("site") or rationale.get("site_rationale")
    fmt = rationale.get("format") or rationale.get("format_rationale")
    parts = []
    parts.append(
        f"**Why this site.** {site}"
        if site
        else "**Why this site.** Not provided by the rationale module for this campaign."
    )
    parts.append(
        f"**Why this format.** {fmt}"
        if fmt
        else "**Why this format.** Not provided by the rationale module for this campaign."
    )
    known = {"site", "site_rationale", "format", "format_rationale"}
    extra = {
        k: v
        for k, v in rationale.items()
        if k not in known and isinstance(v, str) and v.strip()
    }
    if extra:
        parts.append("**Additional notes from the rationale module.**")
        for k, v in sorted(extra.items()):
            parts.append(f"- *{k}*: {v}")
    return "\n\n".join(parts)


# --- 3. Novelty ---------------------------------------------------------------


def _discarded_warnings(validation: dict[str, Any] | None) -> list[str]:
    if not validation:
        return []
    return [w for w in validation.get("warnings", []) if "discarded" in w.lower()]


def _ipsae_threshold(funnel: dict[str, Any] | None) -> float | None:
    if not funnel:
        return None
    for stage in funnel.get("funnel", []):
        if stage.get("name") != "ipsae_threshold":
            continue
        m = _IPSAE_THRESHOLD_RE.search(stage.get("rationale", ""))
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def _resolve_control_dataset(
    repo_root: Path, scored_rows: list[dict[str, Any]]
) -> Path | None:
    """Pick the committed control dataset whose ids the scored rows carry.

    A campaign scores its own target's control (e.g. the 5LJY A5 scFv), not
    necessarily the demo PD-L1 one. Matching by id overlap keeps the section
    honest about which dataset it read instead of assuming the demo's.
    """
    ids = {r.get("design_id") for r in scored_rows}
    best: Path | None = None
    best_overlap = 0
    for cand in sorted((repo_root / "control").glob("*_positive_control.jsonl")):
        overlap = len(ids & {r.get("control_id") for r in read_jsonl(cand)})
        if overlap > best_overlap:
            best, best_overlap = cand, overlap
    if best is not None:
        return best
    legacy = repo_root / CONTROL_DATASET_RELPATH
    return legacy if legacy.is_file() else None


def render_positive_control_section(
    campaign_dir: Path, repo_root: Path | None, funnel: dict[str, Any] | None
) -> str:
    scored_path = campaign_dir / POSITIVE_CONTROL_RELPATH
    if not scored_path.exists():
        return (
            "**Not run for this campaign.** A positive control exists in "
            "this project (`control/`: a known PD-1/PD-L1 binder plus five "
            "shuffled negatives, scored through the identical refold-and-"
            "score path a real design uses), but it has not been "
            f"executed for this campaign -- no "
            f"`{POSITIVE_CONTROL_RELPATH.as_posix()}` was found under "
            f"`{campaign_dir}`. Run `modal run "
            "modal/app_positive_control.py::score_controls` to produce it. "
            "No calibration result is reported in its place -- but one "
            "exists for the demo target and it is not flattering, so it is "
            "named here rather than left to be found: scored through that "
            "same path, **a shuffle of the real PD-1 binder outscores the "
            "real binder**, by 0.066 with a target alignment and 0.066 "
            "without one. One positive and five negatives, on one target, "
            "against a re-fold noise floor of +/-0.2 that is larger than "
            "the margin -- so it establishes a direction rather than a "
            "magnitude, and the direction is the wrong one "
            "(`docs/TOOL_FACTS.md` section 1)."
        )
    if repo_root is None:
        return (
            "**Present but unreadable.** "
            f"`{POSITIVE_CONTROL_RELPATH.as_posix()}` exists under "
            f"`{campaign_dir}`, but this bundle could not locate the repo "
            "root to read the committed control dataset needed to "
            "interpret it."
        )
    scored_rows = read_jsonl(scored_path)
    dataset_path = _resolve_control_dataset(repo_root, scored_rows)
    if dataset_path is None:
        return (
            "**Present but unreadable.** "
            f"`{POSITIVE_CONTROL_RELPATH.as_posix()}` exists under "
            f"`{campaign_dir}`, but none of the committed control datasets "
            "under `control/` carries ids matching these scored rows, so "
            "they cannot be matched back to which control they are."
        )
    dataset_rows = read_jsonl(dataset_path)
    by_id = {r.get("control_id"): r for r in dataset_rows if r.get("control_id")}
    threshold = _ipsae_threshold(funnel)

    positives: list[float] = []
    negatives: list[float] = []
    failed: list[str] = []
    for row in scored_rows:
        rec = by_id.get(row.get("design_id"))
        if rec is None:
            continue
        val = row.get("ipsae_min")
        if val is None:
            failed.append(str(row.get("design_id", "?")))
            continue
        bucket = positives if rec.get("category") == "true_positive" else negatives
        bucket.append(float(val))

    lines = [
        f"**Run.** {len(scored_rows)} control sequence(s) scored "
        f"(`{POSITIVE_CONTROL_RELPATH.as_posix()}`), matched against the "
        f"committed dataset (`{dataset_path.name}`).",
        "",
    ]
    if failed:
        lines.append(f"- {len(failed)} control(s) failed to score: {', '.join(failed)}")
    if not positives or not negatives:
        lines.append(
            "- **Cannot determine separation**: a usable `ipsae_min` is "
            "missing from the known-binder side, the shuffled-negative "
            "side, or both."
        )
        return "\n".join(lines)

    separated = min(positives) > max(negatives)
    lines.append(
        f"- known binder(s) (n={len(positives)}): ipsae_min range "
        f"{min(positives):.4f}-{max(positives):.4f}"
    )
    lines.append(
        f"- shuffled negatives (n={len(negatives)}): ipsae_min range "
        f"{min(negatives):.4f}-{max(negatives):.4f}"
    )
    if separated:
        lines.append(
            "- **Separated**: every scored known binder scored above every "
            "scored shuffled negative."
        )
    else:
        lines.append(
            "- **NOT separated**: at least one shuffled negative scored as "
            "high as, or higher than, a known binder. On this control, this "
            "pipeline's scoring does not cleanly tell a real binder "
            "from an arbitrary sequence of the same length and composition."
        )
    if threshold is not None:
        n_pos_pass = sum(1 for v in positives if v >= threshold)
        n_neg_pass = sum(1 for v in negatives if v >= threshold)
        lines.append(
            f"- against this campaign's own filter threshold (ipsae_min > "
            f"{threshold}): {n_pos_pass}/{len(positives)} known binder(s) "
            f"clear it, {n_neg_pass}/{len(negatives)} shuffled negative(s) "
            "clear it."
        )
    return "\n".join(lines)


GROUND_TRUTH_RESULTS_RELPATH = Path("egfr_groundtruth") / "results.json"
GROUND_TRUTH_AUDIT_RELPATH = Path("egfr_groundtruth") / "cascade_audit.json"


def render_benchmark_replication_section(repo_root: Path | None) -> str:
    """Report this project's own measurement against real laboratory outcomes.

    Every figure is read from `egfr_groundtruth/results.json` at build time,
    never copied into this file: that benchmark is re-run when the filter
    cascade is retuned, and a bundle quoting a stale AUROC would be the
    worst kind of wrong. When the file is absent -- a checkout where the
    benchmark has not been run -- this says so rather than reaching for the
    external number instead.
    """
    not_done = (
        "**Not found in this build.** This project does have a module that "
        "scores its own ranking against published experimental outcomes "
        "(`egfr_groundtruth/`), but no `results.json` from it was found in "
        "the repository this campaign was run from, so no figure is "
        "reported here. The only outcome-correlation number available "
        "otherwise is an external one -- the binder-bench AUC of 0.512 "
        "cited under \"Pitch\" below -- and it is a property of ipSAE in "
        "someone else's benchmark, not a measurement this pipeline has made "
        "of itself."
    )
    if repo_root is None:
        return not_done
    results = read_json_if_present(repo_root / GROUND_TRUTH_RESULTS_RELPATH)
    if not results:
        return not_done

    n_labeled = results.get("n_labeled")
    n_pos = results.get("n_pos")
    headline = results.get("headline") or {}
    auroc = headline.get("auroc")
    ci = headline.get("auroc_ci") or []

    lines = [
        "**Done, on someone else's target and someone else's wet-lab "
        "results.** This pipeline's own held-out scoring path "
        "(`modal/app_score.py::score_batch`: Boltz-2 refold + `ipsae.py`) "
        "was run over a published design competition round whose designs "
        "were actually assayed, and its ranking compared against which "
        f"ones bound. Dataset: {n_labeled} designs with both a known "
        f"outcome and a usable score, of which {n_pos} bound. Full method, "
        "provenance and caveats: `egfr_groundtruth/REPORT.md` in the source "
        "repository.",
        "",
    ]
    if isinstance(auroc, (int, float)):
        numeric_ci = (
            [float(v) for v in ci]
            if len(ci) == 2 and all(isinstance(v, (int, float)) for v in ci)
            else None
        )
        ci_text = (
            f" (95% bootstrap CI [{numeric_ci[0]:.3f}, {numeric_ci[1]:.3f}])"
            if numeric_ci
            else ""
        )
        # The verdict is computed from the number, never written beside it:
        # this section exists so a retune cannot leave a stale figure in a
        # submission, and a hardcoded "above chance" would reintroduce
        # exactly that -- with the sentence surviving a number that no
        # longer supports it.
        if numeric_ci and numeric_ci[0] > 0.5:
            verdict = (
                "above chance, with the whole confidence interval above 0.5"
            )
        elif auroc > 0.5 and numeric_ci:
            verdict = (
                "above 0.5 as a point estimate, but the confidence interval "
                f"reaches down to {numeric_ci[0]:.3f}, so chance is not "
                "excluded"
            )
        elif auroc > 0.5:
            verdict = "above 0.5 as a point estimate; no interval was recorded"
        else:
            verdict = (
                "**not above chance** -- this ranking did not beat a coin "
                "flip on this dataset"
            )
        lines.append(
            f"- **AUROC of the headline score (`ipsae_min`) alone: "
            f"{auroc:.3f}**{ci_text} -- {verdict}."
        )
        lines.append(
            "  How this sits with the 0.512 cited under \"Pitch\": that "
            "pre-registered benchmark and this one are both over 378 assayed "
            "designs from the same published EGFR round, so this is most "
            "likely the same population measured twice -- raw ipSAE there, "
            "this pipeline's own refold-and-rescore path here -- rather than "
            "two different datasets. The two have not been matched design by "
            "design, so that identity is an inference from the target and the "
            "count; the 0.512 is reported alongside rather than treated as "
            "superseded."
        )
    top = next(
        (
            e
            for e in (headline.get("enrichment") or {}).values()
            if isinstance(e, dict)
            and e.get("k") == 20
            and all(
                isinstance(e.get(key), (int, float))
                for key in (
                    "observed_hits",
                    "expected_hits",
                    "enrichment_ratio",
                    "p_value_at_least",
                )
            )
        ),
        None,
    )
    if top:
        p_value = float(top["p_value_at_least"])
        # Same rule as the AUROC verdict: the reading of the p-value is
        # derived from it, not asserted next to it.
        if p_value <= 0.01:
            reading = "unlikely to be chance at that K"
        elif p_value <= 0.05:
            reading = "weak evidence at that K, on a conventional 0.05 line"
        else:
            reading = "a direction, not a result: chance is not excluded"
        lines.append(
            f"- in the top {top['k']} by score: {top['observed_hits']} "
            f"binder(s) against {float(top['expected_hits']):.2f} expected "
            f"from a random draw of {top['k']} "
            f"({float(top['enrichment_ratio']):.2f}x, P(>= observed by "
            f"chance) = {p_value:.4f}) -- {reading}."
        )

    # The held-out enrichment, which is the figure that benchmark's own
    # report says to quote: the full-set cascade below runs at a threshold
    # fitted on part of that same pool, so it is partly in-sample and reads
    # better than the pipeline earned. Both are reported, each labelled with
    # what it is, and the held-out one goes first.
    audit = read_json_if_present(repo_root / GROUND_TRUTH_AUDIT_RELPATH) or {}
    after = audit.get("holdout_after") or {}
    before = audit.get("holdout_before_ours") or {}
    pop = audit.get("population") or {}
    if all(
        isinstance(after.get(k), (int, float))
        for k in ("n_selected_pos", "expected_pos", "enrichment_ratio", "p_value")
    ):
        p_held = float(after["p_value"])
        reading = (
            "unlikely to be chance"
            if p_held <= 0.01
            else "significant on a conventional 0.05 line, and modestly so"
            if p_held <= 0.05
            else "a direction, not a result: chance is not excluded"
        )
        lines.append(
            f"- **held out — the figure to quote: {after['n_selected_pos']} "
            f"real binder(s) on a {after.get('n_selected')}-design shortlist, "
            f"against {float(after['expected_pos']):.2f} expected from a blind "
            f"draw of the same size ({float(after['enrichment_ratio']):.2f}x, "
            f"p = {p_held:.3f})** -- {reading}. Measured on the "
            f"{pop.get('n_holdout')}-design half of that dataset that no "
            f"threshold was fitted on, of which {pop.get('n_holdout_pos')} "
            "bound."
        )
        if isinstance(before.get("n_selected"), int):
            lines.append(
                f"  Before the filter audit the same cascade selected "
                f"{before['n_selected']} designs on that held-out half, and "
                f"therefore {before.get('n_selected_pos', 0)} binders: the "
                "gain is a change from nothing, not an improvement on "
                "something. `egfr_groundtruth/CASCADE_AUDIT.md` has the "
                "per-rule measurements behind the changes."
            )
        if isinstance(after.get("auroc_survivors"), (int, float)):
            lines.append(
                f"  And the part of it that does not flatter the ranking: "
                f"inside the {after.get('n_survivors')}-design survivor pool "
                f"the score's AUROC is "
                f"{float(after['auroc_survivors']):.3f} -- the threshold has "
                "already spent its ordering power, so the cascade is doing "
                "the work above the cut and the ranking is not doing much "
                "below it."
            )

    cascade = results.get("full_cascade") or []
    # 20 is the shortlist size this benchmark was RUN at and recorded under,
    # not a competition rule: the current round states no per-team cap. The
    # lookup therefore stays at 20 -- changing it would stop matching the
    # recorded result -- and the prose below calls it what it is.
    at_cap = next(
        (c for c in cascade if isinstance(c, dict) and c.get("n_final") == 20), None
    )
    if at_cap is not None:
        n_selected = at_cap.get("n_selected")
        n_selected_pos = at_cap.get("n_selected_pos")
        if n_selected == 0:
            lines.append(
                "- **and the part that does not flatter us: the full filter "
                "cascade, run unmodified over those same designs at the "
                "shortlist size of 20 this benchmark was run at, selected 0 of "
                "them.** The "
                "ranking is informative and the cascade's thresholds, on "
                "that target, rejected everything -- `egfr_groundtruth/"
                "REPORT.md` attributes most of it to one sequence-QC "
                "default (cysteines) that most real binders in that set "
                "violate. It is reported here because a bundle that only "
                "showed the AUROC would be hiding the more important half "
                "of its own measurement."
            )
        elif isinstance(n_selected, int):
            bound = (
                f", {n_selected_pos} of which bound"
                if isinstance(n_selected_pos, int)
                else " (how many of them bound was not recorded)"
            )
            lines.append(
                f"- over the **whole** labelled set, the full filter cascade "
                f"at the shortlist size of 20 this benchmark was run at selected "
                f"{n_selected} design(s){bound} -- a larger number than the "
                "held-out one above, and partly in-sample: the `ipsae_min` "
                "threshold it runs at was fitted on part of this pool. It is "
                "reported for shape; the held-out figure is the result."
            )

    lines.append("")
    lines.append(
        "What this does not establish: it is one target, one competition "
        f"round and {n_pos} positives, none of them this campaign's target, "
        "so it measures whether this scoring path ranks better than chance "
        "somewhere real -- not how it will rank on the target we are "
        "actually submitting."
    )
    return "\n".join(lines)


def render_generator_agreement_section(rows: list[dict[str, str]]) -> str:
    by_gen: dict[str, list[float]] = {}
    for row in rows:
        gen = (row.get("generator") or "").strip() or "unknown"
        raw = (row.get("ipsae_consensus") or row.get("ipsae_min") or "").strip()
        if not raw:
            continue
        try:
            by_gen.setdefault(gen, []).append(float(raw))
        except ValueError:
            continue

    lines = [
        "Both generation paths in this pipeline sample candidate backbones "
        "from the same diffusion step: BoltzGen's own generator uses it "
        "directly, and this pipeline's Mosaic generator path also starts "
        "from BoltzGen diffusion output before SolubleMPNN inverse-folding "
        "and Boltz-2 refinement (`docs/TOOL_FACTS.md`, \"What Mosaic's "
        "BoltzGen pipeline actually does\"). They are not two independently "
        "proposed structural hypotheses -- they are one stochastic "
        "proposer with two different downstream sequence-design-and-"
        "refinement pipelines layered on it.",
        "",
        "That matters for what agreement between them is worth. If the two "
        "generators' selected designs look similar, that could mean both "
        "paths independently converged on a real binding solution, or it "
        "could mean both inherited the same bias from the shared backbone "
        "sampler. This bundle cannot tell those two apart from agreement "
        "alone -- a third, structurally independent proposer would be "
        "needed to.",
        "",
        "What has been measured is the weaker question, on a 219-design "
        "pilot campaign: does a design that the other path also arrived at "
        "score better? It does not. Within comparable designs -- same "
        "generation path, same binder format -- the correlation between a "
        "design's similarity to the nearest thing the other path produced "
        "and its own `ipsae_min` is zero: Spearman rho -0.004 by sequence "
        "identity, +0.014 by structural TM-score, both with 95% intervals "
        "spanning zero. Pooled over the whole run the correlation looks "
        "positive (+0.25 and +0.40) and that is an artifact of the five "
        "(path, format) cells having very different score distributions. So "
        "no promotion rule for cross-path agreement is applied anywhere in "
        "this pipeline's selection (`cross_generator/` in the source "
        "repository has the script, the per-design table and every number).",
        "",
    ]
    if not by_gen:
        lines.append(
            "**Not measured for this campaign**: no selected row carries "
            "both a `generator` value and a usable score, so no "
            "per-generator breakdown can be computed."
        )
        return "\n".join(lines)

    lines.append(
        f"Per-generator breakdown of this campaign's {len(rows)} selected "
        "designs, read from `designs.csv`:"
    )
    lines.append("")
    lines.append("| generator | n | score range (ipsae_consensus, else ipsae_min) |")
    lines.append("|---|---:|---|")
    for gen in sorted(by_gen):
        vals = by_gen[gen]
        lines.append(f"| `{gen}` | {len(vals)} | {min(vals):.3f}-{max(vals):.3f} |")
    return "\n".join(lines)


def render_declared_contamination_section(validation: dict[str, Any] | None) -> str:
    if validation is None:
        return (
            "**Not measured.** No `validation.json` was found for this "
            "campaign, so whether any non-protein material was discarded "
            "from the target cannot be reported."
        )
    warnings = _discarded_warnings(validation)
    if not warnings:
        return (
            "This campaign's target validation (`validation.json`) "
            "recorded no non-protein material discarded from the target "
            "chain -- there is nothing to disclose for this item on this "
            "run. (`pipeline/validate_target.py` always drops any "
            "non-amino-acid residue before validation, for every target; "
            "this run's target simply had none.)"
        )
    lines = [
        "This campaign's target validation found, and declared, "
        "non-protein material in the target chain that every generator and "
        "every downstream filter is blind to -- `validate_target.py` drops "
        "it before validation and reports it here rather than letting it "
        "disappear silently:",
        "",
    ]
    for w in warnings:
        lines.append(f"- {w}")
    lines.append("")
    lines.append(
        "No stage in the filter cascade (spec_compliance, dedupe, "
        "sequence_qc, self_consistency, interface_confidence, "
        "ipsae_threshold, diversity_select) examines the target's "
        "completeness -- every one of them scores the generated binder. "
        "This disclosure is a deliberate supplement to the automated "
        "filters, not something any of them was designed to catch."
    )
    return "\n".join(lines)


def render_novelty_section(
    rows: list[dict[str, str]],
    funnel: dict[str, Any] | None,
    validation: dict[str, Any] | None,
    campaign_dir: Path,
    repo_root: Path | None,
) -> str:
    parts = [NOVELTY_FRAMING]
    parts.append("### Positive control")
    parts.append("")
    parts.append(render_positive_control_section(campaign_dir, repo_root, funnel))
    parts.append("")
    parts.append("### Ranking measured against published laboratory outcomes")
    parts.append("")
    parts.append(render_benchmark_replication_section(repo_root))
    parts.append("")
    parts.append("### Do the two generation paths agreeing mean anything?")
    parts.append("")
    parts.append(render_generator_agreement_section(rows))
    parts.append("")
    parts.append("### Declared contamination")
    parts.append("")
    parts.append(render_declared_contamination_section(validation))
    return "\n".join(parts)


# --- 4. Pitch -----------------------------------------------------------------


def render_glycan_pitch_item(validation: dict[str, Any] | None) -> str:
    base = (
        "`pipeline/validate_target.py` drops any non-amino-acid residue (a "
        "glycan, a bound ligand, a metal) from the target chain before "
        "anything else runs, for every campaign, by design -- neither "
        "BoltzGen nor Mosaic is ever shown it."
    )
    if validation is None:
        return (
            base + " Whether this campaign's target had any such material "
            "is not measured here (no `validation.json` present)."
        )
    warnings = _discarded_warnings(validation)
    if warnings:
        return (
            base
            + " For this campaign specifically, it did: "
            + " ".join(warnings)
            + " If any of that material is what actually mediates binding "
            "at this site, every design in this bundle was generated and "
            "scored blind to it, no matter how well it scores against the "
            "protein-only structure used."
        )
    return (
        base + " For this campaign specifically, `validation.json` "
        "recorded none -- the target chain used here had no non-protein "
        "material to drop."
    )


def render_pitch_section(rows: list[dict[str, str]], validation: dict[str, Any] | None) -> str:
    parts = [
        "What would have to be true for this submission to be wrong, "
        "stated plainly rather than buried in a subordinate clause.",
        "",
        "### What the score can and cannot do, and why this is a shortlist rather than a prediction",
        "",
        HONEST_LIMITATION,
        "### The two generators are not independent evidence",
        "",
        (
            "BoltzGen's own generator and this pipeline's Mosaic generator "
            "path both sample candidate backbones from the same BoltzGen "
            "diffusion step (see Novelty, above); they differ downstream, "
            "not in their structural proposer. If that shared proposer has "
            "a systematic blind spot for this target -- a binding mode or "
            "fold family it simply cannot produce -- both halves of this "
            "set miss it together, and agreement between them would not "
            "have caught that."
        ),
        "",
        "### The ranking rests on one predictor, and both generators were already selected against it",
        "",
        (
            "Every design here is ranked on `ipsae_min`, computed from a "
            "Boltz-2 refold. Boltz-2 did not write any of these sequences, "
            "but neither generator is naive to it: BoltzGen's own filter "
            "ranks its candidates on its Boltz-2 confidence outputs "
            "(`design_to_target_iptm`, `design_ptm`, "
            "`neg_min_design_to_target_pae`, two PLIP contact counts and "
            "delta-SASA), and this pipeline's Mosaic path ranks its refolds "
            "on a Boltz-2 loss and can gradient-refine against a "
            "differentiable ipSAE. The intended guard against that -- "
            "taking the minimum against a second, differently-trained "
            "predictor's ipSAE (`esmfold2_ipsae_min`), so a design could "
            "not be carried by the one predictor it was tuned toward -- is "
            "**not in force**, because no released BoltzGen computes that "
            "column (see \"The scores, and why those scores\"). A design "
            "that scores well by exploiting Boltz-2 specifically is the "
            "failure mode this submission cannot currently rule out."
        ),
        "",
        "### Non-protein material at the target is invisible to every generator",
        "",
        render_glycan_pitch_item(validation),
    ]
    return "\n".join(parts)


def build_bundle(
    campaign_dir: Path,
    out_dir: Path,
    *,
    force: bool = False,
    competition_cap: int = DEFAULT_SUBMITTED_SET_SIZE,
    set_size_reason: str | None = None,
    allow_nonstandard_residues: bool = False,
) -> Path:
    """Assemble a bundle, or leave nothing behind.

    All-or-nothing, and for one reason: a directory holding two of the five
    files is the thing a finished package most looks like, and the next
    rebuild refuses to overwrite it (it has no `manifest.json`, so it does
    not look like ours) until someone passes `--force`. So the output
    directory is removed on ANY failure after it was created -- a broken rule,
    a malformed file somewhere in the repo, a bug in this script.

    Only a directory this call created is removed. A failure that happens
    before that -- a rule violation, a refusal to clobber an unrelated
    directory -- leaves the filesystem untouched, including whatever was
    already at `out_dir`.
    """
    owned: list[Path] = []
    try:
        return _assemble_bundle(
            campaign_dir,
            out_dir,
            owned=owned,
            force=force,
            competition_cap=competition_cap,
            set_size_reason=set_size_reason,
            allow_nonstandard_residues=allow_nonstandard_residues,
        )
    except BaseException:
        for path in owned:
            shutil.rmtree(path, ignore_errors=True)
        raise


def _assemble_bundle(
    campaign_dir: Path,
    out_dir: Path,
    *,
    owned: list[Path],
    force: bool = False,
    competition_cap: int = DEFAULT_SUBMITTED_SET_SIZE,
    set_size_reason: str | None = None,
    allow_nonstandard_residues: bool = False,
) -> Path:
    """The body of `build_bundle`. Appends to `owned` once `out_dir` is ours."""
    if not campaign_dir.is_dir():
        raise BundleError(f"not a directory: {campaign_dir}")

    csv_path = find_csv(campaign_dir)
    rows = read_csv_rows(csv_path)
    funnel = read_json_if_present(campaign_dir / "funnel.json")
    validation = read_json_if_present(campaign_dir / "validation.json")
    rationale = read_rationale(campaign_dir)

    # Choose and check the upload rows BEFORE anything is written. A package
    # that breaks a rule must leave no files behind at all: half a bundle in
    # the output directory is worse than none, because the thing it most
    # looks like is a finished one.
    diversity_spec = (funnel or {}).get("diversity_spec")
    competition_source_rows, reselected, reselect_reason = select_competition_rows(
        rows, competition_cap, diversity_spec
    )
    competition_rows, companion_rows, format_notes = build_competition_rows(
        competition_source_rows
    )
    reference = vs.reference_from_rows(rows)
    try:
        vs.check_or_raise(
            vs.validate_table(
                COMPETITION_CSV_COLUMNS,
                competition_rows,
                cap=competition_cap,
                reference=reference,
                allow_nonstandard_residues=allow_nonstandard_residues,
            ),
            f"the {len(competition_rows)} row(s) selected for "
            f"{COMPETITION_CSV_NAME} from {csv_path}",
        )
    except vs.SubmissionInvalid as exc:
        raise BundleError(
            f"refusing to write a submission bundle.\n\n{exc}\n\n"
            "Nothing was written. Fix the campaign (or the submitted-set "
            "size) and rebuild."
        ) from exc

    # The output directory is deleted before it is rebuilt, so --out must
    # never name the campaign itself or anything above it: that would delete
    # the GPU output this bundle is made of, and --force would silently allow
    # it. A bundle INSIDE the campaign directory -- the default
    # `out/<name>/submission_bundle` -- is unaffected.
    resolved_out = out_dir.resolve()
    resolved_campaign = campaign_dir.resolve()
    if resolved_out == resolved_campaign or resolved_out in resolved_campaign.parents:
        raise BundleError(
            f"--out {out_dir} is the campaign directory ({campaign_dir}) or a "
            "parent of it. The bundle directory is deleted and rebuilt, so "
            "that would destroy the campaign this bundle is built from. "
            "Choose an --out below or outside it (the default, "
            f"{campaign_dir / 'submission_bundle'}, is fine)."
        )

    if out_dir.exists():
        is_ours = (out_dir / MANIFEST_NAME).exists()
        if any(out_dir.iterdir()) and not is_ours and not force:
            raise BundleError(
                f"{out_dir} already exists, is non-empty, and doesn't look "
                "like a bundle this script wrote; pass --force to overwrite "
                "it, or choose a different --out"
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    # From here on the directory is this call's to clean up: see build_bundle.
    owned.append(out_dir)

    shutil.copy2(csv_path, out_dir / "designs.csv")
    write_competition_csv(competition_rows, out_dir / COMPETITION_CSV_NAME)
    write_companion_csv(companion_rows, out_dir / COMPANION_CSV_NAME)
    (out_dir / TOOLS_NOTE_NAME).write_text(
        render_tools_note(competition_source_rows) + "\n"
    )

    # Check the file that will actually be uploaded, read back off disk as a
    # stranger's parser would see it. The in-memory check above cannot catch a
    # byte-order mark, a quoting accident or a ragged row, and those are
    # exactly the failures that survive every check made before writing.
    try:
        vs.check_or_raise(
            vs.validate_csv_file(
                out_dir / COMPETITION_CSV_NAME,
                cap=competition_cap,
                reference=reference,
                allow_nonstandard_residues=allow_nonstandard_residues,
            ),
            f"{out_dir / COMPETITION_CSV_NAME}, read back from disk",
        )
    except vs.SubmissionInvalid as exc:
        raise BundleError(
            f"the upload CSV this build wrote does not satisfy the rules.\n\n"
            f"{exc}\n\nThe half-written bundle at {out_dir} was removed."
        ) from exc

    rule_report = vs.rule_report(
        cap=competition_cap,
        n_rows=len(competition_rows),
        rank_was_checked=vs.rank_checked(reference),
        allow_nonstandard_residues=allow_nonstandard_residues,
    )

    repo_root = find_repo_root(campaign_dir)
    complexes = collect_complexes(rows, repo_root, campaign_dir, out_dir / "complexes")
    sequence_check = verify_complex_sequences(rows, complexes, out_dir / "complexes")
    if not complexes.included:
        # Don't ship an empty directory; its absence is itself informative.
        shutil.rmtree(out_dir / "complexes", ignore_errors=True)

    banner = synthetic_banner(rows)

    doc: list[str] = []
    if banner:
        doc.append(banner)
        doc.append("")
    doc.append(f"# Submission bundle: {campaign_dir.name}")
    doc.append("")
    doc.append(
        f"Built from `{campaign_dir}` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
        "Every figure below is read from that campaign's own output files; "
        "where a figure was not produced by the run, that is stated rather "
        "than estimated."
    )
    doc.append("")
    if validation:
        doc.append(
            f"Target: chain `{validation.get('chain', '?')}` of the "
            f"configured target structure, {validation.get('n_residues', '?')} "
            f"residues, hotspots "
            f"{', '.join(h.get('label', '?') for h in validation.get('hotspots', []))}."
        )
        doc.append("")
    doc.append(
        "This competition's rubric scores four things, and three of them "
        "reward the quality of the argument rather than the quality of the "
        "numbers. The sections below are named after exactly those four "
        "criteria, in that order -- **Rationale**, **Evidence in silico**, "
        "**Novelty**, **Pitch** -- plus one unscored section up front "
        "listing what each file in this bundle is for and which one to "
        "upload."
    )
    doc.append("")
    doc.append("## Files in this bundle")
    doc.append("")
    doc.append(
        render_files_note(
            csv_path.name, len(rows), competition_cap, len(competition_rows), reselected
        )
    )
    doc.append("")
    doc.append("### How many designs, and why that many")
    doc.append("")
    doc.append(
        render_set_size_note(
            competition_cap, set_size_reason, len(competition_rows), len(rows)
        )
    )
    doc.append("")
    doc.append("### The format rules this upload was checked against")
    doc.append("")
    doc.append(vs.rule_summary_markdown(rule_report))
    if format_notes:
        doc.append("")
        doc.append(
            "One label in the source CSV had to be normalized before it could "
            "be mapped onto the competition's vocabulary. Recorded here "
            "rather than absorbed silently, because it means a column in the "
            "campaign's own output is wrong:"
        )
        doc.append("")
        for note in format_notes:
            doc.append(f"- {note}")
    doc.append("")
    doc.append("## 1. Rationale")
    doc.append("")
    doc.append(render_rationale_section(rationale))
    doc.append("")
    doc.append("## 2. Evidence in silico")
    doc.append("")
    doc.append("### The predicted complexes")
    doc.append("")
    doc.append(
        render_complexes_section(
            complexes, len(rows), sequence_check, len(competition_rows)
        )
    )
    doc.append("")
    doc.append("### The scores, and why those scores")
    doc.append("")
    doc.append(render_scoring_section(rows))
    doc.append("")
    doc.append("### How the set was filtered")
    doc.append("")
    doc.append(render_filtering_section(funnel))
    doc.append("")
    doc.append("### How diverse the designs are")
    doc.append("")
    doc.append(render_diversity_section(funnel))
    doc.append("")
    doc.append("## 3. Novelty")
    doc.append("")
    doc.append(render_novelty_section(rows, funnel, validation, campaign_dir, repo_root))
    doc.append("")
    doc.append("## 4. Pitch")
    doc.append("")
    doc.append(render_pitch_section(rows, validation))

    (out_dir / "SUBMISSION.md").write_text("\n".join(doc) + "\n")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_campaign_dir_name": campaign_dir.name,
        "source_csv": csv_path.name,
        "n_designs": len(rows),
        "n_synthetic_rows": sum(1 for r in rows if is_synthetic_row(r)),
        "funnel_json_present": funnel is not None,
        "validation_json_present": validation is not None,
        "rationale_json_present": rationale is not None,
        "novelty": {
            "positive_control_present": (
                campaign_dir / POSITIVE_CONTROL_RELPATH
            ).exists(),
            "declared_contamination_warning_count": len(
                _discarded_warnings(validation)
            ),
        },
        "competition_csv": {
            "filename": COMPETITION_CSV_NAME,
            "columns": list(COMPETITION_CSV_COLUMNS),
            # The chosen submitted-set size and its argument, recorded
            # together: a size with no reason beside it is an inherited
            # default, and the manifest says which this run was. Not called
            # "cap": the organisers set no per-team limit this round, so the
            # number is ours.
            "submitted_set_size": competition_cap,
            "set_size_reason": (set_size_reason or "").strip() or None,
            "set_size_reason_stated": bool((set_size_reason or "").strip()),
            "averaging_risk": AVERAGING_RISK_NOTE,
            "n_rows": len(competition_rows),
            "diversity_reselected": reselected,
            "selection_note": reselect_reason,
            # Read off the companion rows, which is where `molecule_class`
            # now lives: the upload file carries only `name` and `sequence`.
            "molecule_class_counts": {
                cls: sum(1 for r in companion_rows if r["molecule_class"] == cls)
                for cls in sorted({r["molecule_class"] for r in companion_rows})
            },
            # Labels this build had to repair to map the campaign's own
            # `binder_format` onto the competition vocabulary. Empty on a
            # campaign whose formats are labelled correctly.
            "binder_format_normalizations": format_notes,
        },
        "companion_csv": {
            "filename": COMPANION_CSV_NAME,
            "n_rows": len(companion_rows),
            "columns": list(companion_rows[0]) if companion_rows else [],
        },
        "tools_note": {
            "filename": TOOLS_NOTE_NAME,
            "tools": [
                {
                    "role": tool.role,
                    "name": tool.name,
                    "version": tool.version or None,
                    "pinned_in": tool.pinned_in,
                    "note": tool.note,
                }
                for tool in TOOLS_USED
            ],
        },
        "format_validation": rule_report,
        "complexes": {
            "included": complexes.included,
            "missing_on_disk": complexes.missing_on_disk,
            "not_recorded_count": len(complexes.not_recorded),
            # Whether each shipped structure actually holds its own design's
            # sequence on one of its chains. Reported, never enforced: the
            # complexes are optional material (see verify_complex_sequences).
            "sequence_check": sequence_check,
        },
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")

    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign_dir", type=Path, help="e.g. out/pdl1_demo")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output bundle directory (default: <campaign_dir>/submission_bundle)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="overwrite --out even if it already holds unrelated content",
    )
    ap.add_argument(
        "--competition-cap",
        type=int,
        default=DEFAULT_SUBMITTED_SET_SIZE,
        help=(
            "how many designs to submit, ranked best first "
            f"(default: {DEFAULT_SUBMITTED_SET_SIZE}). The organisers state "
            "no per-team cap for this round, so this is our own choice, not "
            "a limit: the previous round's 20 is reachable as "
            "`--competition-cap 20`. The number can cost real rank if "
            "entrants are still ranked on their collection's mean score "
            "(see the averaging risk every bundle records) -- "
            "pipeline/set_size_curve.py measures what each size costs"
        ),
    )
    ap.add_argument(
        "--set-size-reason",
        default=None,
        help=(
            "why the submitted set is --competition-cap designs, recorded in "
            "SUBMISSION.md and manifest.json. Without it the bundle says the "
            "size is an unexamined default rather than implying a decision"
        ),
    )
    ap.add_argument(
        "--allow-nonstandard-residues",
        action="store_true",
        help=(
            "do not enforce the residue-alphabet rule. The current round "
            "states that rule -- only the 20 standard residues -- directly, "
            "so this exists only for the case where a later round widens "
            "the alphabet. The bundle records that it was not enforced"
        ),
    )
    args = ap.parse_args(argv)

    out_dir = args.out or (args.campaign_dir / "submission_bundle")

    try:
        result = build_bundle(
            args.campaign_dir,
            out_dir,
            force=args.force,
            competition_cap=args.competition_cap,
            set_size_reason=args.set_size_reason,
            allow_nonstandard_residues=args.allow_nonstandard_residues,
        )
    except BundleError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    print(f"[OK] wrote submission bundle to {result}")
    print(f"     upload:    {result / COMPETITION_CSV_NAME}")
    print(f"     tools note:{result / TOOLS_NOTE_NAME}")
    print(f"     metrics:   {result / COMPANION_CSV_NAME}  (NOT the upload)")
    print(f"     overview:  {result / 'SUBMISSION.md'}")

    # Structure/sequence mismatches do not fail the build -- the complexes are
    # optional material -- but they must not be discoverable only by reading
    # the manifest, so they get a line of their own here.
    check = (
        (read_json_if_present(result / MANIFEST_NAME) or {})
        .get("complexes", {})
        .get("sequence_check")
        or {}
    )
    if check.get("mismatched") or check.get("unreadable"):
        print(
            f"[WARN]  {len(check.get('mismatched') or [])} shipped structure(s) "
            "do NOT carry their own design's sequence, "
            f"{len(check.get('unreadable') or [])} could not be parsed to "
            "tell. The upload CSV is unaffected; see SUBMISSION.md, "
            '"The predicted complexes".',
            file=sys.stderr,
        )
    print(
        "     every rule in manifest.json's `format_validation` was checked "
        "against this file, in memory and again on disk"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
