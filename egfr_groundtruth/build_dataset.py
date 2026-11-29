#!/usr/bin/env python3
"""Turn the raw Adaptyv EGFR round-2 files into a validated ground-truth
dataset: one row per synthesised design, with its measured outcome and the
AlphaFold2 metrics Adaptyv already computed.

No network access: reads only egfr_groundtruth/data/raw/*, which
fetch_dataset.py must have already fetched and validated. Every assumption
this benchmark depends on is re-checked here and raises loudly if violated,
because a silent schema drift here would corrupt every number downstream.

What "binding" actually means
------------------------------
Adaptyv's assay is Bio-Layer Interferometry (BLI): a 1:1 kinetic fit per
replicate yields a KD, bucketed into `binding_strength` in
{none, weak, medium, strong}, which collapses to the boolean `binding` (true
iff binding_strength is weak/medium/strong). That boolean, not a raw KD
cutoff, is the ground-truth label this benchmark uses -- see
data/PROVENANCE.md for why, and for the discrepancy between the
competition's headline "53 binders" and the 55 this dataset snapshot shows.

A design with `expression == "none"` was never produced in enough quantity
to be assayed at all (BLI requires >=0.02 ug/mL expressed protein -- see the
fetched README.md): its `binding` is reported here as `None`
("untested"), never coerced to False. Conflating "did not bind" with "was
never made" would overstate how informative a negative result is.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
from config import STANDARD_AA  # noqa: E402

RAW_DIR = REPO_ROOT / "egfr_groundtruth" / "data" / "raw"
OUT_DIR = REPO_ROOT / "egfr_groundtruth" / "data"

_BINDING_STRENGTHS = {"none", "weak", "medium", "strong", "unknown"}
_EXPRESSION_LEVELS = {"none", "low", "medium", "high"}
_BINDING_BOOL_STRS = {"true", "false", "unknown"}


class DatasetError(ValueError):
    """Raised when the raw data doesn't match what this benchmark assumes."""


@dataclass(frozen=True)
class Design:
    design_id: str
    username: str
    sequence: str
    length: int
    expression: str  # "none" | "low" | "medium" | "high"
    expressed: bool  # expression != "none"
    tested_for_binding: bool  # was actually assayed (== expressed, checked below)
    binding: bool | None  # None iff not tested_for_binding
    binding_strength: str  # "none" | "weak" | "medium" | "strong" | "unknown"
    kd: float | None
    af2_pae_interaction: float
    af2_iptm: float
    af2_plddt: float
    esm_pll: float
    similarity_check: float | None


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise DatasetError(f"{path} not found -- run fetch_dataset.py first")
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise DatasetError(f"{path}: no data rows")
    return rows


def _parse_float(value: str, where: str) -> float | None:
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as e:
        raise DatasetError(f"{where}: not numeric: {value!r}") from e


def recover_target_sequence(destress_rows: list[dict], designs_by_id: dict[str, dict]) -> str:
    """Recover the fixed EGFR construct from the AF2 complex sequences.

    Every design's structure prediction was made against the *same* EGFR
    target. destress_binder_with_egfr.csv's `full_sequence` is each design's
    own binder sequence immediately followed by the target -- so stripping
    the binder (known from result_summary.csv) off the front of every row
    and checking that the remainder is identical across all of them both
    recovers the target sequence and independently proves it is in fact
    constant, without trusting any single row or an external accession
    number. See PROVENANCE.md for why this is preferred over e.g. looking up
    a UniProt sequence by hand.
    """
    suffixes: set[str] = set()
    n_checked = 0
    for row in destress_rows:
        dn = row["design_name"]
        full = row["full_sequence"]
        design = designs_by_id.get(dn)
        if design is None:
            for suf in ("_chainA", "_A_chainA", "_B_chainB"):
                if dn.endswith(suf) and dn[: -len(suf)] in designs_by_id:
                    design = designs_by_id[dn[: -len(suf)]]
                    break
        if design is None:
            raise DatasetError(
                f"destress_binder_with_egfr.csv design_name {dn!r} has no "
                f"matching row in result_summary.csv (checked exact id and "
                f"known chain-label suffixes)"
            )
        binder_seq = design["sequence"]
        if not full.startswith(binder_seq):
            raise DatasetError(
                f"{dn}: full_sequence does not start with this design's own "
                f"binder sequence; the complex layout assumption is wrong"
            )
        suffixes.add(full[len(binder_seq) :])
        n_checked += 1

    if n_checked == 0:
        raise DatasetError("destress_binder_with_egfr.csv: no rows to check")
    if len(suffixes) != 1:
        raise DatasetError(
            f"expected exactly one shared EGFR target sequence across "
            f"{n_checked} designs' AF2 complexes, found {len(suffixes)} "
            f"distinct suffixes -- the one-fixed-target assumption is wrong"
        )
    (target,) = suffixes
    bad = sorted(set(target) - set(STANDARD_AA))
    if bad:
        raise DatasetError(f"recovered EGFR target has non-standard residue(s) {bad}")
    return target


def split_reference_controls(result_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split out Adaptyv's own assay controls from the competitor submissions.

    `result_summary.csv` has 402 rows, not the 400 the README and
    `destress_binder_with_egfr.csv` both say were "selected designs": two
    rows (`Cetuximab_scFv`, a clinically-approved anti-EGFR antibody
    fragment, and `Human_EGF`, EGFR's natural ligand) have an empty
    `username` and no AF2/ESM metrics -- they are Adaptyv's own known-binder
    plate controls, not blind design submissions, and were never run through
    the same computational scoring Adaptyv applied to every real entry.

    Excluding them is also what makes this benchmark's binder count (53)
    match the competition's own headline number: 55 rows have
    `binding == true`, but 2 of those are these controls. See
    PROVENANCE.md.
    """
    controls = [r for r in result_rows if not r["username"].strip()]
    designs = [r for r in result_rows if r["username"].strip()]
    expected_control_ids = {"Cetuximab_scFv", "Human_EGF"}
    got = {r["name"].strip() for r in controls}
    if got != expected_control_ids:
        raise DatasetError(
            f"expected exactly the reference controls {expected_control_ids}, "
            f"found {got} -- re-check the exclusion rule against upstream data"
        )
    return designs, controls


def build_designs(result_rows: list[dict]) -> list[Design]:
    designs: list[Design] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(result_rows):
        where = f"result_summary.csv row {i + 2}"  # +2: header + 1-indexing
        design_id = row["name"].strip()
        if not design_id:
            raise DatasetError(f"{where}: empty design name")
        if design_id in seen_ids:
            raise DatasetError(f"{where}: duplicate design_id {design_id!r}")
        seen_ids.add(design_id)

        sequence = row["sequence"].strip()
        if not sequence:
            raise DatasetError(f"{where} ({design_id}): empty sequence")
        if sequence != row["sequence"]:
            raise DatasetError(f"{where} ({design_id}): sequence has leading/trailing whitespace")
        bad = sorted(set(sequence) - set(STANDARD_AA))
        if bad:
            raise DatasetError(
                f"{where} ({design_id}): sequence has non-standard residue(s) {bad}"
            )

        expression = row["expression"].strip()
        if expression not in _EXPRESSION_LEVELS:
            raise DatasetError(
                f"{where} ({design_id}): unexpected expression {expression!r}, "
                f"expected one of {sorted(_EXPRESSION_LEVELS)}"
            )
        expressed = expression != "none"

        binding_str = row["binding"].strip().lower()
        if binding_str not in _BINDING_BOOL_STRS:
            raise DatasetError(
                f"{where} ({design_id}): unexpected binding {binding_str!r}"
            )
        tested_for_binding = binding_str != "unknown"
        if tested_for_binding != expressed:
            raise DatasetError(
                f"{where} ({design_id}): binding is "
                f"{'' if tested_for_binding else 'not '}determinate but expression is "
                f"{expression!r} -- the 'untested iff unexpressed' assumption broke"
            )
        binding = {"true": True, "false": False}.get(binding_str) if tested_for_binding else None

        binding_strength = row["binding_strength"].strip()
        if binding_strength not in _BINDING_STRENGTHS:
            raise DatasetError(
                f"{where} ({design_id}): unexpected binding_strength {binding_strength!r}"
            )

        kd = _parse_float(row["kd"], f"{where} ({design_id}) kd")
        pae = _parse_float(row["pae_interaction"], f"{where} ({design_id}) pae_interaction")
        iptm = _parse_float(row["iptm"], f"{where} ({design_id}) iptm")
        plddt = _parse_float(row["plddt"], f"{where} ({design_id}) plddt")
        esm_pll = _parse_float(row["esm_pll"], f"{where} ({design_id}) esm_pll")
        similarity = _parse_float(row["similarity_check"], f"{where} ({design_id}) similarity_check")
        if pae is None or iptm is None or plddt is None or esm_pll is None:
            raise DatasetError(
                f"{where} ({design_id}): AF2/ESM metrics should always be present "
                f"(Adaptyv computes them pre-assay); got pae={pae} iptm={iptm} "
                f"plddt={plddt} esm_pll={esm_pll}"
            )

        designs.append(
            Design(
                design_id=design_id,
                username=row["username"].strip(),
                sequence=sequence,
                length=len(sequence),
                expression=expression,
                expressed=expressed,
                tested_for_binding=tested_for_binding,
                binding=binding,
                binding_strength=binding_strength,
                kd=kd,
                af2_pae_interaction=pae,
                af2_iptm=iptm,
                af2_plddt=plddt,
                esm_pll=esm_pll,
                similarity_check=similarity,
            )
        )
    return designs


def main() -> int:
    result_rows = _read_csv(RAW_DIR / "result_summary.csv")
    destress_rows = _read_csv(RAW_DIR / "destress_binder_with_egfr.csv")

    design_rows, control_rows = split_reference_controls(result_rows)
    designs = build_designs(design_rows)
    designs_by_id = {d.design_id: {"sequence": d.sequence} for d in designs}
    target_sequence = recover_target_sequence(destress_rows, designs_by_id)

    n = len(designs)
    n_expressed = sum(d.expressed for d in designs)
    n_tested = sum(d.tested_for_binding for d in designs)
    n_binders = sum(bool(d.binding) for d in designs)
    if n_tested != n_expressed:
        raise DatasetError("internal: tested count should equal expressed count")
    if n != 400:
        raise DatasetError(f"expected 400 competition designs after excluding controls, got {n}")
    if n_binders != 53:
        raise DatasetError(
            f"expected 53 binders (matching the competition's own headline "
            f"figure), got {n_binders} -- re-check split_reference_controls"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    designs_path = OUT_DIR / "egfr_round2_designs.jsonl"
    with designs_path.open("w") as fh:
        for d in designs:
            fh.write(json.dumps(asdict(d)) + "\n")

    controls_path = OUT_DIR / "reference_controls.jsonl"
    with controls_path.open("w") as fh:
        for row in control_rows:
            fh.write(json.dumps(row) + "\n")

    target_path = OUT_DIR / "egfr_target.fasta"
    target_path.write_text(
        f">EGFR_ectodomain recovered_from=destress_binder_with_egfr.csv "
        f"n_designs_cross_checked={len(destress_rows)} length={len(target_sequence)}\n"
        + "\n".join(target_sequence[i : i + 60] for i in range(0, len(target_sequence), 60))
        + "\n"
    )

    print(f"[OK] {n} competition designs ({len(control_rows)} reference controls excluded: "
          f"{sorted(r['name'] for r in control_rows)})")
    print(f"[OK] {n_expressed} expressed, {n - n_expressed} never expressed (untested, not 'did not bind')")
    print(f"[OK] of the {n_tested} tested, {n_binders} bound ({n_binders / n_tested:.1%})")
    print(f"[OK] EGFR target recovered: {len(target_sequence)} aa, cross-checked against all {len(destress_rows)} designs")
    print(f"[OK] wrote {designs_path}")
    print(f"[OK] wrote {controls_path}")
    print(f"[OK] wrote {target_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DatasetError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        raise SystemExit(2) from None
