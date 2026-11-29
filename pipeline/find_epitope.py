#!/usr/bin/env python3
"""Derive interface (epitope) residues on a target chain from a reference
complex, and suggest a spatially coherent subset suitable for one binder
interface.

Every residue number this module reports is AUTHOR numbering -- the numbers
written in the PDB/CIF file, matching what a person reads off a structure or
a paper. BoltzGen/Mosaic indices are not computed here; `validate_target.py`
converts author numbers to those once hotspots are declared in a campaign
config.

This only SUGGESTS hotspots. It never writes them into a campaign config by
itself -- `run.py init` does that, and only after printing the suggestion
and the evidence for it, so a person can check it before trusting it (the
same spirit as validate_target's "does 123 really come back as a tyrosine").

Usage:
  find_epitope.py <complex.cif> <target_chain> <partner_chain> [cutoff_A]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_target import MAX_HOTSPOT_SPREAD_A  # noqa: E402

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

DEFAULT_CUTOFF_A = 5.0
# Default candidate-pool size before coherence pruning. 6 sits at the top of
# validate_target's own "3-6 is the usual range" guidance.
DEFAULT_MAX_CANDIDATES = 6
DEFAULT_MIN_CONTACTS = 1


class EpitopeError(Exception):
    """Raised when a reference complex or chain cannot be read."""


@dataclass(eq=False)  # `ca` is an ndarray; value equality would be ambiguous
class ContactResidue:
    resnum: int
    icode: str
    aa: str
    n_contacts: int
    min_dist: float
    ca: np.ndarray

    @property
    def label(self) -> str:
        return f"{self.aa}{self.resnum}{self.icode}"

    @property
    def _evidence_key(self) -> tuple[int, float]:
        # Weaker evidence sorts smaller: fewer contacts, then farther min_dist.
        return (self.n_contacts, -self.min_dist)


@dataclass
class EpitopeSuggestion:
    source: str
    target_chain: str
    partner_chain: str
    cutoff: float
    numbering: str  # always "author" -- see module docstring
    candidates: list[ContactResidue]  # the top-N pool considered
    kept: list[ContactResidue]  # the spatially coherent patch
    dropped: list[tuple[ContactResidue, str]]  # residue + reason it was cut
    max_pairwise_ca: float
    max_spread_threshold: float
    # Every residue with >=1 contact, i.e. compute_contacts()'s full return
    # value, not just the top `max_candidates` pool. Optional (defaults to
    # empty) so existing callers that build an EpitopeSuggestion by hand
    # (e.g. run.py's `init`, which calls suggest_patch directly rather than
    # suggest_hotspots) are unaffected. pipeline/rationale.py uses this to
    # report how many weaker-contact residues were never even considered,
    # not just the ones considered-and-dropped.
    contacts: list[ContactResidue] = field(default_factory=list)

    @property
    def hotspots(self) -> list[int]:
        return sorted(r.resnum for r in self.kept)


def load_chain(path: str, chain_id: str) -> list[dict]:
    path = str(path)
    parser = MMCIFParser(QUIET=True) if path.lower().endswith((".cif", ".mmcif")) else PDBParser(QUIET=True)
    try:
        model = next(iter(parser.get_structure("s", path)))
    except Exception as e:
        raise EpitopeError(f"{path} does not parse as a structure: {e}") from None
    if chain_id not in model:
        raise EpitopeError(
            f"chain {chain_id!r} not in {path}; present: {[c.id for c in model]}"
        )
    out = []
    for res in model[chain_id]:
        if res.id[0] != " ":  # skip HETATM/water
            continue
        name = res.get_resname()
        if name not in AA3:
            continue
        coords = np.array([a.coord for a in res if a.element != "H"])
        out.append(
            {
                "resnum": res.id[1],
                "icode": res.id[2].strip(),
                "aa": AA3[name],
                "coords": coords,
                "ca": res["CA"].coord if "CA" in res else coords.mean(axis=0),
            }
        )
    if not out:
        raise EpitopeError(f"chain {chain_id!r} in {path} has no standard amino acids")
    return out


def compute_contacts(
    path: str, target_chain: str, partner_chain: str, cutoff: float = DEFAULT_CUTOFF_A
) -> list[ContactResidue]:
    """Rank target_chain residues by heavy-atom contact count with partner_chain.

    Only residues with >=1 contact are returned, ranked by contact count
    (ties broken by proximity). Numbers are author numbering, read straight
    off the structure.
    """
    target = load_chain(path, target_chain)
    partner = load_chain(path, partner_chain)
    partner_xyz = np.vstack([r["coords"] for r in partner])

    rows: list[ContactResidue] = []
    for r in target:
        d = np.linalg.norm(r["coords"][:, None, :] - partner_xyz[None, :, :], axis=-1)
        n_contacts = int((d < cutoff).sum())
        if n_contacts > 0:
            rows.append(
                ContactResidue(
                    resnum=r["resnum"],
                    icode=r["icode"],
                    aa=r["aa"],
                    n_contacts=n_contacts,
                    min_dist=float(d.min()),
                    ca=np.asarray(r["ca"], dtype=float),
                )
            )
    rows.sort(key=lambda c: (-c.n_contacts, c.min_dist))
    return rows


def max_pairwise_spread(
    residues: list[ContactResidue],
) -> tuple[float, tuple[ContactResidue, ContactResidue] | None]:
    """Max pairwise CA-CA distance among residues, and the pair that sets it."""
    if len(residues) < 2:
        return 0.0, None
    coords = np.array([r.ca for r in residues])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    i, j = np.unravel_index(int(d.argmax()), d.shape)
    return float(d[i, j]), (residues[i], residues[j])


def suggest_patch(
    contacts: list[ContactResidue],
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_spread: float = MAX_HOTSPOT_SPREAD_A,
    min_contacts: int = DEFAULT_MIN_CONTACTS,
) -> tuple[list[ContactResidue], list[ContactResidue], list[tuple[ContactResidue, str]], float]:
    """Suggest a spatially coherent hotspot patch from ranked contacts.

    Takes the `max_candidates` highest-contact residues as the candidate
    pool, then repeatedly drops the weaker-evidence member of whichever
    pair sets the pool's max pairwise CA-CA spread, until that spread is
    within `max_spread` (validate_target's own single-interface limit).

    Returns (candidates, kept, dropped, max_pairwise_ca_of_kept).
    """
    candidates = [c for c in contacts if c.n_contacts >= min_contacts][:max_candidates]
    pool = list(candidates)
    dropped: list[tuple[ContactResidue, str]] = []

    while True:
        spread, pair = max_pairwise_spread(pool)
        if pair is None or spread <= max_spread:
            break
        a, b = pair
        weaker = min(pair, key=lambda c: c._evidence_key)
        stronger = b if weaker is a else a
        reason = (
            f"including it would widen the patch to {spread:.1f} A "
            f"(vs {stronger.label}), over the {max_spread:.0f} A single-"
            f"interface limit"
        )
        dropped.append((weaker, reason))
        pool.remove(weaker)

    final_spread, _ = max_pairwise_spread(pool)
    return candidates, pool, dropped, final_spread


def suggest_hotspots(
    path: str,
    target_chain: str,
    partner_chain: str,
    cutoff: float = DEFAULT_CUTOFF_A,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_spread: float = MAX_HOTSPOT_SPREAD_A,
    min_contacts: int = DEFAULT_MIN_CONTACTS,
) -> EpitopeSuggestion:
    """End-to-end: reference complex + chains -> a coherent hotspot suggestion."""
    contacts = compute_contacts(path, target_chain, partner_chain, cutoff)
    candidates, kept, dropped, spread = suggest_patch(
        contacts, max_candidates=max_candidates, max_spread=max_spread, min_contacts=min_contacts
    )
    return EpitopeSuggestion(
        source=str(path),
        target_chain=target_chain,
        partner_chain=partner_chain,
        cutoff=cutoff,
        numbering="author",
        candidates=candidates,
        kept=kept,
        dropped=dropped,
        max_pairwise_ca=spread,
        max_spread_threshold=max_spread,
        contacts=contacts,
    )


def render_suggestion(suggestion: EpitopeSuggestion) -> str:
    L: list[str] = []
    L.append(
        f"hotspot suggestion: {suggestion.source} target={suggestion.target_chain} "
        f"partner={suggestion.partner_chain} cutoff={suggestion.cutoff}A "
        f"(author numbering)"
    )
    L.append("")
    L.append("  candidates (ranked by heavy-atom contact count):")
    for c in suggestion.candidates:
        mark = "kept" if c in suggestion.kept else "dropped"
        L.append(
            f"    {c.label:>6}  {c.n_contacts:>4} contacts  "
            f"min_dist {c.min_dist:>5.2f} A  [{mark}]"
        )
    L.append("")
    L.append(
        f"  kept (spatially coherent patch): "
        f"{', '.join(c.label for c in suggestion.kept) or '(none)'}"
    )
    L.append(
        f"    max pairwise CA-CA: {suggestion.max_pairwise_ca:.1f} A "
        f"(limit {suggestion.max_spread_threshold:.0f} A)"
    )
    if suggestion.dropped:
        L.append("  dropped (met the contact threshold but broke spatial coherence):")
        for res, reason in suggestion.dropped:
            L.append(f"    {res.label} ({res.n_contacts} contacts) -- {reason}")
    L.append(f"  resnums: {','.join(str(h) for h in suggestion.hotspots)}")
    L.append("")
    L.append(
        "  This is a SUGGESTION, not a decision. Check these residue identities"
    )
    L.append(
        "  against what you expect before trusting them, then confirm the final"
    )
    L.append("  list in a campaign config and run `run.py validate`.")
    return "\n".join(L)


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    path, target_chain, partner_chain = sys.argv[1], sys.argv[2], sys.argv[3]
    cutoff = float(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_CUTOFF_A

    try:
        contacts = compute_contacts(path, target_chain, partner_chain, cutoff)
    except EpitopeError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    print(f"# {path} target={target_chain} partner={partner_chain} cutoff={cutoff}A")
    print(f"# interface residues (>=1 heavy-atom contact): {len(contacts)}")
    print(f"{'resnum':>7} {'aa':>3} {'contacts':>9} {'min_dist':>9}")
    for c in contacts:
        print(f"{str(c.resnum) + c.icode:>7} {c.aa:>3} {c.n_contacts:>9} {c.min_dist:>9.2f}")

    print()
    suggestion = suggest_hotspots(path, target_chain, partner_chain, cutoff)
    print(render_suggestion(suggestion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
