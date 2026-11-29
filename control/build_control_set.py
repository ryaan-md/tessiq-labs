#!/usr/bin/env python3
"""Build the positive-control dataset for the PD-L1 scoring pipeline.

Why this exists
----------------
The pipeline's refold ipSAE score (modal/app_score.py, pipeline/ipsae_parse.py)
has a documented weakness: a pre-registered benchmark against 378
experimentally assayed de novo binders found its accuracy at predicting real
binding was 0.512 -- chance. A positive control cannot fix that, but it tells
us honestly whether *this* pipeline's scoring path can tell a real PD-L1
binder apart from an arbitrary sequence of the same length and composition.

Two categories, deliberately:

  true_positive -- the PD-1 ectodomain, chain B of the solved PD-1/PD-L1
                   co-crystal 4ZQK, already vendored at
                   targets/structures/4zqk_reference_complex.cif. PD-1 is
                   PD-L1's natural receptor, and the two are crystallised
                   together in that file (chain A = PD-L1, chain B = PD-1).
                   It is a real, single-chain, well-under-250-aa sequence:
                   scoreable by this pipeline exactly as a design would be.

  true_negative -- shuffled permutations of the true positive. Shuffling
                   holds length and amino-acid composition exactly constant
                   (so the comparison cannot be confounded by either) while
                   destroying the folded structure and binding surface.
                   Each negative uses a distinct, recorded seed, so it is
                   reproducible from this script alone.

A third "near-negative" category was explicitly scoped out of this task and
is not included here.

This script makes no network calls and uses no GPU: it only reads a
structure file already committed to this repository and writes a JSONL
dataset. Re-running it regenerates control/pdl1_positive_control.jsonl byte
for byte (the only randomness is random.Random(seed), seeded per negative).

Usage:
    control/build_control_set.py [--out control/pdl1_positive_control.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from Bio.PDB import MMCIFParser

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from validate_target import AA3_TO_1  # noqa: E402  (same mapping the rest of the pipeline uses)

STRUCTURE = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"
PDB_ID = "4ZQK"
RECEPTOR_CHAIN = "B"  # PD-1 ectodomain; chain A in the same file is PD-L1
LIGAND_CHAIN = "A"

N_NEGATIVES = 5
NEGATIVE_SEED_START = 1  # seeds 1..N_NEGATIVES; 0 is reserved (campaign seed)


def extract_chain_sequence(structure_path: Path, chain_id: str) -> tuple[str, int, int]:
    """Read one chain's standard-amino-acid sequence straight off the structure.

    Selects standard amino acids with a resolved CA atom, in file order --
    the same residue selection pipeline/validate_target.py uses for a target
    chain -- so this dataset is built the same way the rest of the pipeline
    reads a chain.
    """
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("control", str(structure_path))
    model = next(iter(structure))
    if chain_id not in [c.id for c in model]:
        raise SystemExit(f"chain {chain_id!r} not found in {structure_path}")

    residues: list[str] = []
    authors: list[int] = []
    for res in model[chain_id]:
        if res.id[0] != " ":  # HETATM, waters, ligands
            continue
        name = res.get_resname()
        if name not in AA3_TO_1 or "CA" not in res:
            continue
        residues.append(AA3_TO_1[name])
        authors.append(res.id[1])

    if not residues:
        raise SystemExit(f"chain {chain_id!r} in {structure_path} has no standard amino acids")
    return "".join(residues), authors[0], authors[-1]


def shuffled(sequence: str, seed: int) -> str:
    """A length- and composition-matched negative: a random permutation.

    random.Random(seed).shuffle() on the list of residues holds the multiset
    of amino acids exactly constant while destroying the ordering a folded
    interface depends on.
    """
    chars = list(sequence)
    random.Random(seed).shuffle(chars)
    return "".join(chars)


def build_records() -> list[dict]:
    _pdl1_seq, pdl1_lo, pdl1_hi = extract_chain_sequence(STRUCTURE, LIGAND_CHAIN)
    pd1_seq, pd1_lo, pd1_hi = extract_chain_sequence(STRUCTURE, RECEPTOR_CHAIN)

    records: list[dict] = [
        {
            "control_id": "pdl1_tp_pd1_ectodomain",
            "category": "true_positive",
            "sequence": pd1_seq,
            "length": len(pd1_seq),
            "scoreable": True,
            "source": (
                f"PDB {PDB_ID} chain {RECEPTOR_CHAIN} (author residues "
                f"{pd1_lo}-{pd1_hi}), extracted from "
                "targets/structures/4zqk_reference_complex.cif with "
                "Bio.PDB.MMCIFParser, selecting standard amino acids with a "
                "resolved CA atom -- the same residue selection "
                "pipeline/validate_target.py uses for the scoring target."
            ),
            "notes": (
                "PD-1 ectodomain. PD-1 is PD-L1's natural receptor; this "
                f"sequence is chain {RECEPTOR_CHAIN} of the solved PD-1/PD-L1 "
                f"co-crystal {PDB_ID}, in which it is bound to PD-L1 "
                f"(chain {LIGAND_CHAIN}, author {pdl1_lo}-{pdl1_hi} in the "
                "same file -- the chain targets/pdl1.yaml scores designs "
                f"against). Single chain, {len(pd1_seq)} aa, well under the "
                "250 aa single-chain limit -- scoreable by this pipeline "
                "exactly as a design would be."
            ),
        }
    ]

    for i in range(N_NEGATIVES):
        seed = NEGATIVE_SEED_START + i
        records.append(
            {
                "control_id": f"pdl1_tn_shuffle_seed{seed:02d}",
                "category": "true_negative",
                "sequence": shuffled(pd1_seq, seed),
                "length": len(pd1_seq),
                "scoreable": True,
                "source": (
                    f"random.Random({seed}).shuffle() applied to the residue "
                    "list of control_id=pdl1_tp_pd1_ectodomain (this script, "
                    "control/build_control_set.py). Deterministic and "
                    "reproducible by re-running this script; no external "
                    "source."
                ),
                "notes": (
                    "No known relationship to PD-L1. Exact same length and "
                    "amino-acid composition as the true positive (a "
                    "permutation of the same multiset of residues), so the "
                    "comparison is not confounded by size or composition; "
                    "shuffling destroys the folded structure and binding "
                    "surface the true positive actually has."
                ),
            }
        )

    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "control" / "pdl1_positive_control.jsonl",
    )
    args = ap.parse_args()

    records = build_records()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    n_pos = sum(r["category"] == "true_positive" for r in records)
    n_neg = sum(r["category"] == "true_negative" for r in records)
    print(
        f"[OK] wrote {len(records)} control record(s) "
        f"({n_pos} positive, {n_neg} negative) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
