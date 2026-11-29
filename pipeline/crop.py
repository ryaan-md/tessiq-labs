#!/usr/bin/env python3
"""Crop a target chain to one domain, keeping the full-length numbering.

Why this exists
---------------
The organisers' suggested workflow says that if GPU memory runs out on a
large target, crop it to the domain being targeted -- and say so in the
pitch. This module is that capability. It is OFF unless a campaign declares
`target.crop`, because cropping discards real structure and should follow a
measurement, not a hunch. See `docs/GUIDE.md` and `targets/campaign.yaml`.

The one invariant that makes cropping safe
------------------------------------------
**Author numbering is preserved exactly.** A cropped residue keeps the number
it had in the deposited file, so every hotspot, every `avoid` residue, and
anything shown to a judge stays expressible in the original full-length
protein's numbering. Nothing downstream has to know a crop happened in order
to report a residue correctly.

That works because of a verified property of the writer (confirmed by reading
the bytes `Bio.PDB.MMCIFIO` emits, not from its documentation -- see
`docs/TOOL_FACTS.md` section 5):

  * `auth_seq_id` is written as the residue's own author number, unchanged.
  * `label_seq_id` is **renumbered from 1**, consecutively, over the polymer
    residues actually written, and is `.` for heteroatoms.

BoltzGen selects on the stored polymer sequence position and its README is
explicit that `label_seq_id` matches the selection index "when sequence
numbering starts at 1 and is consecutive". A file written here satisfies that
by construction, so the 1-based index `validate_target.py` computes from
observed residue order is the index BoltzGen wants -- for a cropped file
exactly as for an uncropped one. The crop therefore needs no special case
downstream; it only needs the mapping recorded, which `CropResult` does.

What is kept
------------
  * Polymer residues of the target chain whose AUTHOR number falls in
    [start, end], inclusive.
  * Any heteroatom residue (a bound metal, a glycan, a cofactor) within
    bonding distance of those residues, so a catalytic zinc follows the
    domain it belongs to instead of being silently deleted. Heteroatoms are
    matched by distance, never by number: water numbering is independent of
    the polymer's, so an author-number window would keep an arbitrary
    handful of unrelated waters.

Everything else -- other chains, the rest of the chain, far-away solvent --
is dropped, and counted in `CropResult` so the drop is reported rather than
assumed.

Usage:
    crop.py <structure> <chain> <start> <end> <out.cif>
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser, Select

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ConfigError, CropSpec  # noqa: E402

# Matches validate_target.HETERO_BOND_DISTANCE_A. Duplicated rather than
# imported because validate_target imports this module, and a cycle between
# them would be worse than one shared number with a comment on it.
ATTACHED_HETERO_DISTANCE_A = 2.5


class CropError(ConfigError):
    """Raised when a crop cannot be applied as asked."""


@dataclass
class CropResult:
    """What a crop did, in enough detail to state it factually in a pitch."""

    applied: bool
    chain: str
    requested_start: int
    requested_end: int
    source_structure: str
    cropped_structure: str
    # Full-length chain, before cropping.
    n_residues_full: int
    author_range_full: tuple[int, int]
    # The crop itself.
    n_residues_cropped: int
    author_range_cropped: tuple[int, int]
    n_hetero_kept: int = 0
    n_hetero_dropped: int = 0
    other_chains_dropped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Cropped 1-based polymer position -> author number in the full-length
    # protein. This is the mapping back to full length; it is also exactly
    # what `label_seq_id` in the written file holds, by the invariant above.
    index_to_author: dict[int, int] = field(default_factory=dict)

    @property
    def fraction_kept(self) -> float:
        return (
            self.n_residues_cropped / self.n_residues_full
            if self.n_residues_full
            else 0.0
        )

    def author_for_index(self, index1: int) -> int:
        """Full-length author number for a 1-based index into the crop."""
        try:
            return self.index_to_author[index1]
        except KeyError:
            raise CropError(
                f"index {index1} is outside the crop "
                f"(valid 1..{self.n_residues_cropped})"
            ) from None

    def to_dict(self) -> dict:
        """Recorded in the campaign's validation.json, so that whether a crop
        happened -- and which residues it covers, in the original numbering --
        is a fact read off the run rather than remembered.
        """
        return {
            "applied": self.applied,
            "chain": self.chain,
            "requested_author_range": [self.requested_start, self.requested_end],
            "author_range_cropped": list(self.author_range_cropped),
            "author_range_full": list(self.author_range_full),
            "n_residues_cropped": self.n_residues_cropped,
            "n_residues_full": self.n_residues_full,
            "fraction_kept": round(self.fraction_kept, 4),
            "n_hetero_kept": self.n_hetero_kept,
            "n_hetero_dropped": self.n_hetero_dropped,
            "other_chains_dropped": list(self.other_chains_dropped),
            "source_structure": self.source_structure,
            "cropped_structure": self.cropped_structure,
            "notes": list(self.notes),
        }

    def summary(self) -> str:
        return (
            f"cropped chain {self.chain} to author {self.author_range_cropped[0]}-"
            f"{self.author_range_cropped[1]} "
            f"({self.n_residues_cropped} of {self.n_residues_full} residues, "
            f"{self.fraction_kept * 100:.0f}% of the full-length chain)"
        )


def _parser_for(path: Path):
    suffix = path.suffix.lower()
    return (
        MMCIFParser(QUIET=True)
        if suffix in (".cif", ".mmcif")
        else PDBParser(QUIET=True)
    )


class _KeepSelected(Select):
    """Accept exactly the residues chosen by `apply_crop`."""

    def __init__(self, chain_id: str, keep: set):
        self.chain_id = chain_id
        self.keep = keep

    def accept_chain(self, chain) -> bool:
        return chain.id == self.chain_id

    def accept_residue(self, residue) -> bool:
        return residue.id in self.keep


def apply_crop(
    structure_path: Path,
    chain_id: str,
    crop: CropSpec,
    out_path: Path,
) -> CropResult:
    """Write `chain_id` restricted to author numbers [crop.start, crop.end].

    Returns a `CropResult` carrying the mapping back to full-length author
    numbering. Raises `CropError` if the requested window contains no
    observed polymer residue -- cropping to nothing is always a mistake, and
    an empty target would otherwise fail much later with a confusing message.
    """
    structure_path = Path(structure_path)
    out_path = Path(out_path)
    structure = _parser_for(structure_path).get_structure("target", str(structure_path))
    model = next(iter(structure))

    available = [c.id for c in model]
    if chain_id not in available:
        raise CropError(
            f"chain {chain_id!r} not found in {structure_path.name}; "
            f"available chains: {available}"
        )
    chain = model[chain_id]

    polymer = [r for r in chain if r.id[0] == " "]
    if not polymer:
        raise CropError(
            f"chain {chain_id!r} in {structure_path.name} has no polymer residues"
        )
    full_authors = [r.id[1] for r in polymer]

    kept_polymer = [r for r in polymer if crop.start <= r.id[1] <= crop.end]
    if not kept_polymer:
        raise CropError(
            f"crop {crop.start}..{crop.end} (author numbering) selects no "
            f"observed residue in chain {chain_id}. That chain spans author "
            f"{full_authors[0]}-{full_authors[-1]}. Check the crop bounds are "
            f"author numbers (the numbers written in the structure file), not "
            f"sequential positions."
        )

    # Heteroatoms follow the window by distance, never by number -- see the
    # module docstring.
    kept_xyz = np.vstack(
        [
            np.array([a.coord for a in r if a.element != "H"], dtype=float)
            for r in kept_polymer
        ]
    )
    hetero = [r for r in chain if r.id[0] != " "]
    kept_hetero = []
    for het in hetero:
        coords = np.array([a.coord for a in het if a.element != "H"], dtype=float)
        if not coords.size:
            continue
        d = np.linalg.norm(coords[:, None, :] - kept_xyz[None, :, :], axis=-1).min()
        if d <= ATTACHED_HETERO_DISTANCE_A:
            kept_hetero.append(het)

    keep_ids = {r.id for r in kept_polymer} | {r.id for r in kept_hetero}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    io_ = MMCIFIO()
    io_.set_structure(structure)
    io_.save(str(out_path), _KeepSelected(chain_id, keep_ids))

    notes: list[str] = []
    other_chains = [c for c in available if c != chain_id]
    if other_chains:
        notes.append(
            f"chain(s) {other_chains} were present in the source file and are "
            f"not in the crop, so any burial of the target surface by those "
            f"chains is no longer accounted for in the solvent-accessibility "
            f"check."
        )
    dropped_front = sum(1 for a in full_authors if a < crop.start)
    dropped_back = sum(1 for a in full_authors if a > crop.end)
    if dropped_front or dropped_back:
        notes.append(
            f"{dropped_front} residue(s) before and {dropped_back} after the "
            f"crop window were removed. A binder designed against this crop "
            f"has not seen them; if the real binding site sits against that "
            f"removed surface, the crop is wrong."
        )

    result = CropResult(
        applied=True,
        chain=chain_id,
        requested_start=crop.start,
        requested_end=crop.end,
        source_structure=str(structure_path),
        cropped_structure=str(out_path),
        n_residues_full=len(polymer),
        author_range_full=(full_authors[0], full_authors[-1]),
        n_residues_cropped=len(kept_polymer),
        author_range_cropped=(kept_polymer[0].id[1], kept_polymer[-1].id[1]),
        n_hetero_kept=len(kept_hetero),
        n_hetero_dropped=len(hetero) - len(kept_hetero),
        other_chains_dropped=other_chains,
        notes=notes,
        index_to_author={i: r.id[1] for i, r in enumerate(kept_polymer, start=1)},
    )

    # The written file is the thing everything downstream reads, so check the
    # invariant the rest of the pipeline relies on against the bytes actually
    # produced rather than trusting the writer.
    _verify_written_crop(out_path, chain_id, result)
    return result


def _verify_written_crop(out_path: Path, chain_id: str, result: CropResult) -> None:
    """Re-read the cropped file and confirm author numbering survived.

    This is the invariant the hotspot mapping rests on. If a future Biopython
    changed how `MMCIFIO` writes numbering, every downstream residue label
    would be quietly wrong, so it is checked here once, cheaply.
    """
    reread = MMCIFParser(QUIET=True).get_structure("check", str(out_path))
    model = next(iter(reread))
    if chain_id not in model:
        raise CropError(
            f"{out_path} was written but does not contain chain {chain_id!r}"
        )
    authors = [r.id[1] for r in model[chain_id] if r.id[0] == " "]
    expected = [result.index_to_author[i] for i in sorted(result.index_to_author)]
    if authors != expected:
        raise CropError(
            f"{out_path}: author numbering did not survive the crop write. "
            f"Expected {expected[:5]}... got {authors[:5]}.... Refusing: every "
            f"hotspot label downstream would be wrong."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Crop a target chain to one domain.")
    ap.add_argument("structure", type=Path)
    ap.add_argument("chain")
    ap.add_argument("start", type=int, help="first author number to keep (inclusive)")
    ap.add_argument("end", type=int, help="last author number to keep (inclusive)")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    try:
        result = apply_crop(
            args.structure, args.chain, CropSpec(args.start, args.end), args.out
        )
    except ConfigError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    print(f"[OK] {result.summary()}")
    print(f"     written: {result.cropped_structure}")
    print(
        f"     heteroatoms: {result.n_hetero_kept} kept (bonded to the crop), "
        f"{result.n_hetero_dropped} dropped"
    )
    print(
        f"     full-length author range: {result.author_range_full[0]}-"
        f"{result.author_range_full[1]} ({result.n_residues_full} residues)"
    )
    for note in result.notes:
        print(f"     ! {note}")
    print(
        "\n     Author numbering is preserved, so hotspots and anything shown "
        "stay\n     expressible in the full-length protein's numbering."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
