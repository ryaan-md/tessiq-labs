"""Sequence-level QC and developability liabilities.

This is the last gate before a design is ordered, and it is the only gate that
needs no GPU: everything here runs on the amino-acid string alone. Thresholds
and the liability motifs come from Adaptyv's protein-qc skill as transcribed in
`docs/TOOL_FACTS.md` section 4.

Two upstream traps are defended against explicitly:

* `Bio.SeqUtils.ProtParam.ProteinAnalysis` raises on anything outside the 20
  standard letters -- `KeyError` from gravy/instability, `ValueError` from
  molecular_weight. BoltzGen's own hard filters reject `X` but inverse-folding
  output has been seen to carry it, so the alphabet is checked FIRST and an
  invalid sequence degrades to a failing report instead of an exception that
  would abort a whole batch.
* BoltzGen reports its own `liability_*` columns, but it does not report the
  cysteine parity or the hydrophobic-run length that the expression gates are
  defined on, so those are recomputed here rather than trusted.

Usage:
    qc.py <sequences.txt|sequences.fasta> [--json]
    cat seqs.txt | qc.py -
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from Bio.SeqUtils.ProtParam import ProteinAnalysis

try:  # imported as `pipeline.qc`; keeps one FilterSpec class, not two
    from .config import MAX_BINDER_LENGTH, STANDARD_AA, FilterSpec
except ImportError:  # run directly as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import MAX_BINDER_LENGTH, STANDARD_AA, FilterSpec  # noqa: E402

# Verbatim from TOOL_FACTS.md section 4. Do not "improve" these patterns --
# they are the ones the published thresholds were measured against.
LIABILITIES: dict[str, tuple[str, str]] = {
    "deamidation": (r"N[GSNTH]", "NG/NS high, NN/NT moderate"),
    "isomerization": (r"D[GSTDH]", "Asp isomerization"),
    "N-glycosylation": (r"N[^P][ST]", "NxS/T sequon"),
    "polybasic": (r"[KR]{3,}", "proteolysis / charge patch"),
    "hydrophobic_run": (r"[AILMFWVY]{6,}", "aggregation"),
}

# Fixed-width motifs are counted with overlap, because adjacent sites are
# chemically distinct: "NNN" carries two deamidation-prone amides, and plain
# non-overlapping scanning would report one. The quantified patterns
# (polybasic, hydrophobic_run) are counted without overlap, since one run is
# one liability however long it is.
_OVERLAPPING = frozenset({"deamidation", "isomerization", "N-glycosylation"})

# Same residue set as the hydrophobic_run regex, kept separate so the run
# length can be measured below the regex's {6,} floor -- FilterSpec defaults to
# max_hydrophobic_run=5, which the regex alone cannot see.
HYDROPHOBIC = frozenset("AILMFWVY")

# Adaptyv's low-complexity heuristic: either a short homopolymer or a sequence
# dominated by the small/flexible residues that inverse folding over-produces.
HOMOPOLYMER_RUN_LIMIT = 4
LOW_COMPLEXITY_RESIDUES = frozenset("AGS")
LOW_COMPLEXITY_FRACTION = 0.50

_COMPILED: dict[str, re.Pattern[str]] = {
    name: re.compile(f"(?={pattern})" if name in _OVERLAPPING else pattern)
    for name, (pattern, _note) in LIABILITIES.items()
}


@dataclass(frozen=True)
class SequenceQC:
    sequence: str
    length: int
    valid_alphabet: bool
    cysteine_count: int
    odd_cysteines: bool
    liabilities: dict[str, list[int]]
    liability_count: int
    max_hydrophobic_run: int
    gravy: float
    instability_index: float
    isoelectric_point: float
    molecular_weight: float
    aromaticity: float
    max_homopolymer_run: int
    low_complexity: bool
    passes: bool
    failures: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _longest_run(sequence: str, members: frozenset[str] | None = None) -> int:
    """Longest run of residues in `members`, or of one identical residue."""
    best = run = 0
    prev = ""
    for aa in sequence:
        if members is None:
            run = run + 1 if aa == prev else 1
        elif aa in members:
            run += 1
        else:
            run = 0
        prev = aa
        best = max(best, run)
    return best


def _find_liabilities(sequence: str) -> dict[str, list[int]]:
    return {
        name: [m.start() for m in pattern.finditer(sequence)]
        for name, pattern in _COMPILED.items()
    }


def assess(
    sequence: str,
    filters: FilterSpec,
    max_length: int = MAX_BINDER_LENGTH,
) -> SequenceQC:
    """Score one binder sequence against the hard gates in `filters`.

    Never raises on sequence content: a non-standard residue yields
    `valid_alphabet=False`, `passes=False` and NaN for the ProtParam-derived
    metrics. An empty or non-string input is a caller bug, not a bad design,
    and does raise.
    """
    if not isinstance(sequence, str):
        raise TypeError(
            f"sequence must be str, got {type(sequence).__name__} "
            f"({sequence!r}). A NaN here usually means a metrics CSV was read "
            f"with bare pd.read_csv -- see TOOL_FACTS section 2."
        )
    if not sequence.strip():
        raise ValueError("sequence is empty; nothing to assess")
    if sequence != sequence.strip():
        raise ValueError(
            f"sequence has leading/trailing whitespace: {sequence!r}. "
            f"Strip it at the parser, so the offending record is identifiable."
        )
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")

    failures: list[str] = []

    bad = sorted({aa for aa in sequence if aa not in STANDARD_AA})
    valid_alphabet = not bad
    if bad:
        positions = {
            aa: [i for i, c in enumerate(sequence) if c == aa][:5] for aa in bad
        }
        failures.append(
            f"non-standard residue(s) {bad} at 0-based position(s) "
            f"{positions} (first 5 each); only {STANDARD_AA} are allowed"
        )

    length = len(sequence)
    if length > max_length:
        failures.append(
            f"length {length} exceeds the {max_length} aa single-chain limit"
        )

    cysteine_count = sequence.count("C")
    odd_cysteines = cysteine_count % 2 == 1
    if filters.forbid_cysteine and cysteine_count:
        failures.append(
            f"forbid_cysteine is set and the sequence has {cysteine_count} "
            f"cysteine(s) at {[i for i, c in enumerate(sequence) if c == 'C']}"
        )
    if filters.require_even_cysteines and odd_cysteines:
        failures.append(
            f"odd cysteine count ({cysteine_count}); an unpaired cysteine "
            f"invites disulfide scrambling"
        )
    if filters.max_cysteines is not None and cysteine_count > filters.max_cysteines:
        failures.append(
            f"{cysteine_count} cysteine(s) exceeds "
            f"max_cysteines={filters.max_cysteines}"
        )

    liabilities = _find_liabilities(sequence)
    liability_count = sum(len(v) for v in liabilities.values())

    max_hydrophobic_run = _longest_run(sequence, HYDROPHOBIC)
    if (
        filters.max_hydrophobic_run is not None
        and max_hydrophobic_run > filters.max_hydrophobic_run
    ):
        failures.append(
            f"hydrophobic run of {max_hydrophobic_run} exceeds "
            f"max_hydrophobic_run={filters.max_hydrophobic_run}"
        )

    max_homopolymer_run = _longest_run(sequence)
    frac_low = (
        sum(sequence.count(aa) for aa in LOW_COMPLEXITY_RESIDUES) / length
        if length
        else 0.0
    )
    low_complexity = (
        max_homopolymer_run >= HOMOPOLYMER_RUN_LIMIT
        or frac_low > LOW_COMPLEXITY_FRACTION
    )

    # ProtParam is only safe once the alphabet is known-good; NaN marks "not
    # computed" so a 0.0 is never mistaken for a measured value.
    if valid_alphabet:
        pa = ProteinAnalysis(sequence)
        gravy = float(pa.gravy())
        instability_index = float(pa.instability_index())
        isoelectric_point = float(pa.isoelectric_point())
        molecular_weight = float(pa.molecular_weight())
        aromaticity = float(pa.aromaticity())

        # A None threshold means the gate is not applied at all -- see
        # FilterSpec. The metric is still measured and still reported, so a
        # deleted gate stays visible in the deliverable CSV rather than
        # disappearing from it.
        if (
            filters.instability_index is not None
            and instability_index >= filters.instability_index
        ):
            failures.append(
                f"instability index {instability_index:.1f} >= "
                f"{filters.instability_index}"
            )
        if filters.gravy is not None and gravy >= filters.gravy:
            failures.append(f"GRAVY {gravy:.2f} >= {filters.gravy}")
    else:
        gravy = instability_index = isoelectric_point = math.nan
        molecular_weight = aromaticity = math.nan
        failures.append(
            "ProtParam metrics not computed (gravy / instability / pI / MW / "
            "aromaticity are NaN) because the alphabet is invalid"
        )

    return SequenceQC(
        sequence=sequence,
        length=length,
        valid_alphabet=valid_alphabet,
        cysteine_count=cysteine_count,
        odd_cysteines=odd_cysteines,
        liabilities=liabilities,
        liability_count=liability_count,
        max_hydrophobic_run=max_hydrophobic_run,
        gravy=gravy,
        instability_index=instability_index,
        isoelectric_point=isoelectric_point,
        molecular_weight=molecular_weight,
        aromaticity=aromaticity,
        max_homopolymer_run=max_homopolymer_run,
        low_complexity=low_complexity,
        passes=not failures,
        failures=failures,
    )


def assess_many(
    sequences: Iterable[str],
    filters: FilterSpec,
    max_length: int = MAX_BINDER_LENGTH,
) -> list[SequenceQC]:
    """Assess a batch, preserving input order.

    Deliberately does not deduplicate: callers rank by design id and need the
    row count to match.
    """
    out: list[SequenceQC] = []
    for i, seq in enumerate(sequences):
        try:
            out.append(assess(seq, filters, max_length=max_length))
        except (TypeError, ValueError) as e:
            raise type(e)(f"sequence {i}: {e}") from e
    return out


def read_sequences(path: Path | str) -> list[str]:
    """Read sequences from a FASTA or one-per-line text file ('-' = stdin)."""
    text = sys.stdin.read() if str(path) == "-" else Path(path).read_text()
    if ">" in text:
        seqs: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                current = []
            elif line.strip():
                current.append(line.strip())
        if current:
            seqs.append("".join(current))
    else:
        seqs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not seqs:
        raise ValueError(f"no sequences found in {path}")
    return seqs


def render(reports: list[SequenceQC]) -> str:
    L: list[str] = []
    n_pass = sum(r.passes for r in reports)
    L.append(f"sequence QC: {n_pass}/{len(reports)} pass")
    L.append("")
    L.append(
        f"  {'#':>3}  {'len':>4}  {'C':>2}  {'hrun':>4}  {'gravy':>6}  "
        f"{'instab':>6}  {'pI':>5}  {'liab':>4}  {'lowcx':>5}  verdict"
    )
    for i, r in enumerate(reports):
        gravy = "n/a" if math.isnan(r.gravy) else f"{r.gravy:.2f}"
        instab = "n/a" if math.isnan(r.instability_index) else f"{r.instability_index:.1f}"
        pi = "n/a" if math.isnan(r.isoelectric_point) else f"{r.isoelectric_point:.2f}"
        L.append(
            f"  {i:>3}  {r.length:>4}  {r.cysteine_count:>2}  "
            f"{r.max_hydrophobic_run:>4}  {gravy:>6}  {instab:>6}  {pi:>5}  "
            f"{r.liability_count:>4}  {str(r.low_complexity):>5}  "
            f"{'PASS' if r.passes else 'FAIL'}"
        )
    L.append("")
    for i, r in enumerate(reports):
        if r.failures:
            L.append(f"  [{i}] {r.sequence}")
            for f in r.failures:
                L.append(f"      x {f}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sequence-level QC for binders.")
    ap.add_argument("sequences", help="FASTA, one-per-line text, or '-' for stdin")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--max-length",
        type=int,
        default=MAX_BINDER_LENGTH,
        help=f"single-chain length cap (default {MAX_BINDER_LENGTH})",
    )
    args = ap.parse_args()

    try:
        seqs = read_sequences(args.sequences)
        reports = assess_many(seqs, FilterSpec(), max_length=args.max_length)
    except (OSError, TypeError, ValueError) as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        print(render(reports))
    return 0 if all(r.passes for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
