#!/usr/bin/env python3
"""Reproduce, live, the crystallographic-water finding Section 7 shows.

The pipeline's target validator refuses a campaign whose hotspot is buried
inside the protein where no binder could reach it. That check measures solvent
accessibility over every atom in the structure file -- and a crystal structure
file contains the water the crystal was grown in. Ordered water sits on the
protein's surface, so counting it as protein makes genuinely exposed residues
read as buried.

This script measures the size of that effect the only way worth showing on
camera: by running the project's own SASA code twice over the same structure,
once with crystallographic solvent left in and once with it held out, and
counting the residues that cross the project's own buried threshold between
the two runs. Nothing is transcribed and no figure is quoted.

Usage:
    .venv/bin/python film/evidence/water-exposure.py [--out FILE] [PDBID ...]

Defaults to the two structures the fix was measured on. Writes the table to
film/evidence/water-exposure.out, which is the text the Section 7 frame draws.

Needs the project venv (Biopython, numpy) and one network fetch per structure,
through the same PDBe mirror `pipeline/fetch_structure.py` uses. Structures are
cached outside the repository tree by default: this is film material, and
targets/ belongs to the pipeline.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from Bio.PDB import MMCIFParser, PDBParser  # noqa: E402
from Bio.PDB.SASA import ShrakeRupley  # noqa: E402

from pipeline.fetch_structure import fetch_structure  # noqa: E402
from pipeline.validate_target import (  # noqa: E402
    AA3_TO_1, BURIED_RSA, CRYSTALLOGRAPHIC_SOLVENT, MAX_ASA,
)

DEFAULTS = ["1aki:A", "1ppi:A"]


def measure(path: pathlib.Path, chain_id: str, hold_out_solvent: bool) -> dict:
    """Relative SASA per residue, with crystallographic solvent in or out.

    This is the project's own measurement -- the same parser, the same
    Shrake-Rupley implementation, the same Tien et al. maxima and the same
    buried threshold as pipeline/validate_target.py. The only thing that
    changes between the two calls is whether solvent is detached first.
    """
    suffix = path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in (".cif", ".mmcif") else PDBParser(QUIET=True)
    model = next(iter(parser.get_structure("target", str(path))))

    solvent = 0
    for chain in model:
        for res in list(chain):
            if res.id[0] == " ":
                continue
            if res.get_resname().strip().upper() in CRYSTALLOGRAPHIC_SOLVENT:
                solvent += 1
                if hold_out_solvent:
                    chain.detach_child(res.id)

    ShrakeRupley().compute(model, level="R")

    buried, total = [], 0
    for res in model[chain_id]:
        if res.id[0] != " ":
            continue
        name = res.get_resname()
        if name not in AA3_TO_1 or "CA" not in res:
            continue
        total += 1
        rsa = getattr(res, "sasa", 0.0) / MAX_ASA[AA3_TO_1[name]]
        if rsa < BURIED_RSA:
            buried.append((AA3_TO_1[name], res.id[1], round(rsa, 3)))

    return {"n_residues": total, "n_solvent": solvent, "buried": buried}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", default=DEFAULTS,
                    help="PDBID:CHAIN (default: the two the fix was measured on)")
    ap.add_argument("--out", default=str(REPO / "film" / "evidence" / "water-exposure.out"))
    ap.add_argument("--cache", default="",
                    help="where to cache fetched structures (default: "
                         "film/assets/structures, which is not committed)")
    args = ap.parse_args(argv)

    cache = pathlib.Path(args.cache) if args.cache else REPO / "film" / "assets" / "structures"
    cache.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in (args.ids or DEFAULTS):
        pdb_id, _, chain_id = spec.partition(":")
        chain_id = chain_id or "A"
        print(f"fetching {pdb_id} -> {cache}", file=sys.stderr)
        path = fetch_structure(pdb_id, cache_dir=cache)
        with_water = measure(path, chain_id, hold_out_solvent=False)
        without = measure(path, chain_id, hold_out_solvent=True)
        wrongly = {b[:2] for b in with_water["buried"]} - {b[:2] for b in without["buried"]}
        rows.append({
            "id": pdb_id.upper(), "chain": chain_id,
            "n_residues": with_water["n_residues"],
            "n_solvent": with_water["n_solvent"],
            "buried_with": len(with_water["buried"]),
            "buried_without": len(without["buried"]),
            "wrongly": len(wrongly),
        })
        print(f"  {pdb_id.upper()} chain {chain_id}: "
              f"{rows[-1]['wrongly']} residues wrongly buried", file=sys.stderr)

    when = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    lines = [
        "# Section 7's second finding, measured live rather than quoted.",
        "#",
        "# The exposure check that refuses a campaign when a hotspot is buried was",
        "# measuring over every atom in the file, crystallographic water included --",
        "# water that is there because of how the crystal was grown, not because it",
        "# is part of the biology. It sits on the surface and shadows the protein.",
        "#",
        "# Produced by film/evidence/water-exposure.py, which runs the project's own",
        f"# SASA code twice over each structure. Generated {when}.",
        "#",
        "# Water and cryoprotectants are now held out of the measurement. Glycans,",
        "# metals, cofactors and bound ligands are deliberately left in, because",
        "# those can genuinely cover a surface and a binder would have to deal with",
        "# them. Everything dropped is still reported in the validator's warning.",
        "",
        "$ film/evidence/water-exposure.py",
        "",
        f"{'structure':<16}{'residues':>10}{'waters':>9}"
        f"{'buried, water in':>19}{'water held out':>17}{'wrongly buried':>17}",
    ]
    for r in rows:
        lines.append(
            f"{r['id'] + ' chain ' + r['chain']:<16}{r['n_residues']:>10}{r['n_solvent']:>9}"
            f"{r['buried_with']:>19}{r['buried_without']:>17}{r['wrongly']:>17}"
        )
    worst = max(rows, key=lambda r: r["wrongly"]) if rows else None
    if worst:
        lines += [
            "",
            f"  -> {worst['wrongly']} of {worst['n_residues']} residues in "
            f"{worst['id']} chain {worst['chain']} were reported buried only",
            f"     because {worst['n_solvent']} crystallographic waters were "
            f"counted as protein.",
        ]

    out = pathlib.Path(args.out)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
