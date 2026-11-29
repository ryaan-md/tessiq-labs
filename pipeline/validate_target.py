"""Validate a campaign config against the actual target structure.

This exists because of one specific failure mode: hotspot residues given in the
wrong numbering convention. The run still completes, the designs still score
well, and they are aimed at the wrong patch of surface. Nothing downstream
catches it.

BoltzGen is explicit (README): residue selections are 1-based positions within
the STORED POLYMER SEQUENCE, "Do not use the author number auth_seq_id".
Mosaic's epitope_idx is 0-based into the target token block. Author numbering
(what you read off a PDB or a paper) is a third thing. This module converts
between all three from observed coordinates, and refuses to guess.

Usage:
    validate_target.py <config.yaml> [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    REPO_ROOT,
    STANDARD_AA,
    ConfigError,
    TargetConfig,
    load_config,
)
from crop import CropResult, apply_crop  # noqa: E402

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

# Tien et al. 2013, theoretical maximum solvent accessibility (A^2), used to
# turn absolute SASA into a relative value.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "Q": 225.0,
    "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0,
}

# A hotspot below this relative SASA is buried and cannot be contacted by a
# binder. This is the most common cause of a campaign that produces confident
# designs which cannot possibly work.
BURIED_RSA = 0.15
LOW_RSA = 0.25

# Crystallographic solvent: present because of how the crystal was grown, not
# because it is part of the biology. These are EXCLUDED from the solvent-
# accessibility computation below; everything else -- metals, glycans,
# cofactors, bound ligands -- is left in place, because those can genuinely
# occlude a surface in vivo and a binder really would have to deal with them.
#
# This matters far more than it looks. SASA is computed over every atom in the
# file, so a few hundred ordered waters sitting on the surface shadow the
# protein and drive the relative-SASA numbers down. Measured on real
# structures (see the PR for this module's water fix):
#
#   1AKI chain A (129 aa,  78 waters): 15 of 129 residues read as BURIED
#   1PPI chain A (496 aa, 393 waters): 81 of 496 residues read as BURIED
#
# "Buried" is a hard error that tells the user a binder cannot contact the
# residue and suggests they have the numbering convention wrong -- advice
# that is simply false for a genuinely exposed residue with a water on it.
# The effect scales with how many waters were resolved, which scales with
# structure size and resolution, so it is invisible on a small, water-free
# demo target and severe on a large well-resolved one. Stripping water alone
# accounted for 100% of the false burials in both cases above; the bound
# Ca(2+) and Cl(-) in 1PPI contributed none, so keeping them is free.
#
# The members below are exactly water plus the three cryoprotectants already
# named as such in HETERO_NAMES, so the list stays traceable rather than
# being an open-ended denylist of anything inconvenient.
CRYSTALLOGRAPHIC_SOLVENT = frozenset(
    {
        "HOH",  # water
        "DOD",  # heavy water (neutron / deuterated structures)
        "GOL",  # glycerol
        "EDO",  # ethylene glycol
        "PEG",  # polyethylene glycol
    }
)

# Adaptyv's guidance: hotspots should sit within one contactable patch.
MAX_HOTSPOT_SPREAD_A = 15.0

# A covalent bond is ~1.2-1.8 A; a metal coordination bond runs ~1.9-2.6 A.
# 2.5 A catches both while not flagging every crystallographic water that
# happens to sit nearby without being attached to anything.
HETERO_BOND_DISTANCE_A = 2.5

# Friendly names for common non-polymer residues, so a warning says "zinc
# ion" rather than making the reader look up "ZN". Anything absent from this
# table is reported by its raw three-letter code instead -- never silently.
HETERO_NAMES = {
    "HOH": "water",
    "NAG": "N-acetylglucosamine (glycan)",
    "NDG": "N-acetylglucosamine (glycan, alpha)",
    "BMA": "beta-D-mannose (glycan)",
    "MAN": "alpha-D-mannose (glycan)",
    "FUC": "fucose (glycan)",
    "SIA": "sialic acid (glycan)",
    "GAL": "galactose (glycan)",
    "ZN": "zinc ion",
    "MG": "magnesium ion",
    "CA": "calcium ion",
    "MN": "manganese ion",
    "FE": "iron ion",
    "CU": "copper ion",
    "NA": "sodium ion",
    "K": "potassium ion",
    "CL": "chloride ion",
    "SO4": "sulfate ion",
    "PO4": "phosphate ion",
    "GOL": "glycerol (cryoprotectant)",
    "EDO": "ethylene glycol (cryoprotectant)",
    "PEG": "polyethylene glycol (cryoprotectant)",
    "MSE": "selenomethionine (modified residue)",
    "SEP": "phosphoserine (modified residue)",
    "TPO": "phosphothreonine (modified residue)",
    "PTR": "phosphotyrosine (modified residue)",
}


@dataclass
class Residue:
    rank1: int  # 1-based position among observed residues -> BoltzGen
    rank0: int  # 0-based                                  -> Mosaic epitope_idx
    author: int  # number as written in the file
    icode: str
    aa: str
    ca: np.ndarray
    heavy_atoms: np.ndarray  # all non-H atom coords, for heteroatom proximity
    rsa: float | None = None


@dataclass
class DiscardedHetero:
    """A non-amino-acid residue (HETATM) in the target chain, dropped before
    validation. Usually never used to fail a campaign -- see the
    module-level note in `validate()` -- but recorded so a silently-missing
    cofactor, glycan, or modified residue shows up somewhere a person will
    read it. The one exception is `has_backbone`: see `validate()`.
    """

    resname: str
    author: int
    icode: str
    coords: np.ndarray  # all heavy atoms
    has_backbone: bool = False  # has N, CA, and C -- see `validate()`


@dataclass
class ChainLoad:
    """One chain's parsed residues plus how the parse itself went.

    `load_target_chain` returns only (residues, discarded) for its existing
    callers. This carries the two extra facts `validate()` has to report
    rather than swallow: whether solvent accessibility could be computed at
    all, and how much crystallographic solvent was held out of it.
    """

    residues: list[Residue]
    discarded: list[DiscardedHetero]
    sasa_ok: bool = True
    sasa_error: str = ""
    solvent_excluded: dict[str, int] = field(default_factory=dict)

    @property
    def n_solvent_excluded(self) -> int:
        return sum(self.solvent_excluded.values())


@dataclass
class ValidationReport:
    ok: bool
    config_name: str
    chain: str
    n_residues: int
    author_range: tuple[int, int]
    sequence: str
    hotspots: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    boltzgen_binding: str = ""
    mosaic_epitope_idx: list[int] = field(default_factory=list)
    max_pairwise_ca: float = 0.0
    # The structure file every downstream stage must actually read. Equal to
    # cfg.structure normally; the cropped derivative when a crop is declared,
    # so a crop cannot be declared and then silently ignored by specgen.
    structure_used: str = ""
    # None when no crop was declared. CropResult.to_dict() otherwise, so
    # whether a crop happened and which residues it covers is recorded in the
    # run's own output and can be stated factually in the pitch.
    crop: dict | None = None
    # False when solvent accessibility could not be computed, which disables
    # the buried-hotspot gate. Never silently: see validate().
    sasa_available: bool = True

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "config": self.config_name,
            "chain": self.chain,
            "n_residues": self.n_residues,
            "author_range": list(self.author_range),
            "sequence": self.sequence,
            "hotspots": self.hotspots,
            "boltzgen_binding": self.boltzgen_binding,
            "mosaic_epitope_idx": self.mosaic_epitope_idx,
            "max_pairwise_ca_A": round(self.max_pairwise_ca, 2),
            "structure_used": self.structure_used,
            "crop": self.crop,
            "sasa_available": self.sasa_available,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def load_target_chain_detailed(structure_path: Path, chain_id: str) -> ChainLoad:
    """Read one chain's standard amino acids, in file order, with SASA.

    SASA is computed on the FULL structure so that burial by other polymer
    chains is accounted for -- a residue exposed in an isolated chain may be
    buried in the biological assembly.

    Crystallographic solvent is held out of that computation; see
    CRYSTALLOGRAPHIC_SOLVENT for the measurements that forced this. It is
    still reported as discarded material, because it is removed from the SASA
    calculation only, not from the record of what was in the file.

    Also returns every non-amino-acid residue (HETATM) found in the same
    chain -- a glycan, a bound ligand, a metal, a crystallization additive --
    which standard-amino-acid filtering below would otherwise drop with no
    record at all.
    """
    suffix = structure_path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in (".cif", ".mmcif") else PDBParser(QUIET=True)
    structure = parser.get_structure("target", str(structure_path))
    model = next(iter(structure))

    available = [c.id for c in model]
    if chain_id not in available:
        raise ConfigError(
            f"chain {chain_id!r} not found in {structure_path.name}; "
            f"available chains: {available}"
        )

    # Collect the target chain's heteroatoms BEFORE any are detached for the
    # SASA computation, so a water held out of SASA is still reported.
    discarded: list[DiscardedHetero] = []
    for res in model[chain_id]:
        if res.id[0] == " ":
            continue
        atoms = np.array([a.coord for a in res if a.element != "H"], dtype=float)
        if atoms.size:
            names = {a.get_name() for a in res}
            discarded.append(
                DiscardedHetero(
                    resname=res.get_resname(),
                    author=res.id[1],
                    icode=res.id[2].strip(),
                    coords=atoms,
                    has_backbone={"N", "CA", "C"} <= names,
                )
            )

    # Detach crystallographic solvent from every chain, not just the target's:
    # a water on a neighbouring chain shadows this surface just the same.
    solvent_excluded: dict[str, int] = {}
    for chain in model:
        for res in list(chain):
            if res.id[0] == " ":
                continue
            name = res.get_resname().strip().upper()
            if name in CRYSTALLOGRAPHIC_SOLVENT:
                solvent_excluded[name] = solvent_excluded.get(name, 0) + 1
                chain.detach_child(res.id)

    sasa_ok = True
    sasa_error = ""
    try:
        ShrakeRupley().compute(model, level="R")
    except Exception as e:  # noqa: BLE001
        # SASA never blocks validation -- but it silently disables the
        # buried-hotspot gate, which is the check that catches a campaign
        # aimed at a surface no binder can reach. validate() turns this into
        # a warning rather than leaving the report to print "n/a" and PASS.
        sasa_ok = False
        sasa_error = f"{type(e).__name__}: {e}"

    residues: list[Residue] = []
    for res in model[chain_id]:
        if res.id[0] != " ":  # HETATM, ligands (solvent already detached)
            continue
        name = res.get_resname()
        if name not in AA3_TO_1 or "CA" not in res:
            continue
        aa = AA3_TO_1[name]
        sasa = getattr(res, "sasa", None)
        rsa = None if sasa is None else round(sasa / MAX_ASA[aa], 3)
        idx = len(residues)
        residues.append(
            Residue(
                rank1=idx + 1,
                rank0=idx,
                author=res.id[1],
                icode=res.id[2].strip(),
                aa=aa,
                ca=np.asarray(res["CA"].coord, dtype=float),
                heavy_atoms=np.array([a.coord for a in res if a.element != "H"], dtype=float),
                rsa=rsa,
            )
        )

    if not residues:
        raise ConfigError(
            f"chain {chain_id!r} in {structure_path.name} has no standard amino "
            f"acids with CA atoms"
        )
    return ChainLoad(
        residues=residues,
        discarded=discarded,
        sasa_ok=sasa_ok,
        sasa_error=sasa_error,
        solvent_excluded=solvent_excluded,
    )


def load_target_chain(
    structure_path: Path, chain_id: str
) -> tuple[list[Residue], list[DiscardedHetero]]:
    """(residues, discarded) for callers that do not need the parse details.

    See `load_target_chain_detailed`, which this wraps.
    """
    load = load_target_chain_detailed(structure_path, chain_id)
    return load.residues, load.discarded


def _format_ranges(indices: list[int]) -> str:
    """Collapse sorted ints into BoltzGen range syntax: 5..7,13."""
    if not indices:
        return ""
    out: list[str] = []
    start = prev = indices[0]
    for i in indices[1:]:
        if i == prev + 1:
            prev = i
            continue
        out.append(str(start) if start == prev else f"{start}..{prev}")
        start = prev = i
    out.append(str(start) if start == prev else f"{start}..{prev}")
    return ",".join(out)


def _min_atom_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())


def _residues_near(
    het: DiscardedHetero, residues: list[Residue], cutoff: float = HETERO_BOND_DISTANCE_A
) -> list[Residue]:
    return [r for r in residues if _min_atom_distance(het.coords, r.heavy_atoms) <= cutoff]


def _heteroatoms_near(
    res: Residue, discarded: list[DiscardedHetero], cutoff: float = HETERO_BOND_DISTANCE_A
) -> list[DiscardedHetero]:
    return [h for h in discarded if _min_atom_distance(res.heavy_atoms, h.coords) <= cutoff]


def _hetero_label(resname: str) -> str:
    friendly = HETERO_NAMES.get(resname)
    return f"{friendly} ({resname})" if friendly else resname


def _glycosylation_sequon(residues: list[Residue], res: Residue) -> bool:
    """N-X-S/T sequon starting at this residue (Asn, X != Pro, then Ser/Thr)."""
    if res.aa != "N":
        return False
    i = res.rank0
    if i + 2 >= len(residues):
        return False
    return residues[i + 1].aa != "P" and residues[i + 2].aa in ("S", "T")


def crop_output_path(cfg: TargetConfig) -> Path:
    """Where a campaign's cropped structure is materialized.

    Under the campaign's own out/ directory, beside the validation.json that
    records the crop, and named for the window so two crops of one target
    cannot collide.
    """
    assert cfg.crop is not None
    stem = Path(cfg.structure).stem
    return (
        REPO_ROOT
        / "out"
        / cfg.name
        / "cropped"
        / f"{stem}_{cfg.chain}_crop{cfg.crop.start}-{cfg.crop.end}.cif"
    )


def validate(
    cfg: TargetConfig,
    *,
    strict_heteroatom_hotspots: bool = False,
    crop_out_path: Path | None = None,
) -> ValidationReport:
    """Validate a campaign config against its target structure.

    `strict_heteroatom_hotspots` is opt-in and OFF by default: when set, a
    hotspot bonded to a discarded heteroatom (see below) becomes a hard
    error instead of a warning. Every other heteroatom-related note stays a
    warning regardless -- this never changes an existing pass/fail outcome
    on its own.

    When the campaign declares `target.crop`, the crop is materialized here
    and validation runs against the cropped structure, so that the indices
    this reports are the indices of the file the generators will actually be
    given. `crop_out_path` overrides where that file is written (tests).
    """
    crop_result: CropResult | None = None
    structure = cfg.structure
    if cfg.crop is not None:
        out = crop_out_path if crop_out_path is not None else crop_output_path(cfg)
        crop_result = apply_crop(cfg.structure, cfg.chain, cfg.crop, out)
        structure = Path(crop_result.cropped_structure)

    load = load_target_chain_detailed(structure, cfg.chain)
    residues, discarded = load.residues, load.discarded
    by_author: dict[int, Residue] = {}
    for r in residues:
        # Insertion codes collapse onto the same author number; ipsae.py has
        # the same blind spot, so flag rather than silently pick one.
        by_author.setdefault(r.author, r)
    by_rank1 = {r.rank1: r for r in residues}

    report = ValidationReport(
        ok=True,
        config_name=cfg.name,
        chain=cfg.chain,
        n_residues=len(residues),
        author_range=(residues[0].author, residues[-1].author),
        sequence="".join(r.aa for r in residues),
        structure_used=str(structure),
        crop=crop_result.to_dict() if crop_result is not None else None,
        sasa_available=load.sasa_ok,
    )

    if crop_result is not None:
        report.warnings.append(
            f"target is CROPPED: {crop_result.summary()}. Author numbering is "
            f"preserved, so the residue labels below are full-length numbers, "
            f"but the BoltzGen/Mosaic indices are positions within the crop. "
            f"The generators and the scorer all see only this window."
        )
        for note in crop_result.notes:
            report.warnings.append(f"crop: {note}")

    if not load.sasa_ok:
        # Without SASA every hotspot's rsa is None, so the buried check below
        # silently does nothing and the report prints "n/a" next to a PASS.
        # Say so instead of letting a reader assume the gate ran.
        report.warnings.append(
            f"solvent accessibility could not be computed "
            f"({load.sasa_error}), so the buried-hotspot check DID NOT RUN. "
            f"A hotspot pointing into the protein core would not be caught "
            f"here. Check exposure by hand before spending GPU time."
        )

    icodes = [r for r in residues if r.icode]
    if icodes:
        report.warnings.append(
            f"{len(icodes)} residue(s) carry insertion codes "
            f"(e.g. {icodes[0].author}{icodes[0].icode}). ipsae.py ignores "
            f"insertion codes entirely, so interface residue counts may be off."
        )

    # A HETATM residue with a full N/CA/C backbone (selenomethionine, a
    # phosphorylated residue, ...) is a resolved in-chain modified amino acid,
    # not a missing-density gap -- see the hard error below. Author numbers
    # it occupies are excluded here so the generic contiguity warning only
    # fires for genuine gaps, and the two messages do not talk past each
    # other about the same residue.
    modified_in_chain = [h for h in discarded if h.has_backbone]
    modified_authors = {h.author for h in modified_in_chain}

    authors = [r.author for r in residues]
    if authors != list(range(authors[0], authors[0] + len(authors))):
        gaps = [
            (authors[i], authors[i + 1])
            for i in range(len(authors) - 1)
            if authors[i + 1] != authors[i] + 1
            and not set(range(authors[i] + 1, authors[i + 1])) <= modified_authors
        ]
        if gaps:
            report.warnings.append(
                f"author numbering is not contiguous ({len(gaps)} gap(s), e.g. "
                f"{gaps[0][0]}->{gaps[0][1]}). Sequential indices are computed from "
                f"observed residues, so they do NOT equal author-minus-offset."
            )

    # A residue stored as HETATM but carrying a full N/CA/C backbone is not a
    # ligand, ion, or water -- it is a resolved, in-chain modified amino acid
    # (selenomethionine, a phosphorylated residue, ...) that AA3_TO_1 does not
    # recognize. Standard-amino-acid filtering above silently drops it from
    # `residues`, which does two things at once: a hotspot placed exactly on
    # it becomes "not observed" even though it plainly is, and -- far worse
    # -- every residue after it gets a rank1/rank0 that is short by one
    # position versus whatever BoltzGen/Mosaic's own parser does if (unlike
    # this code) it counts the modified residue as occupying a sequence
    # position, which a real backbone-bearing residue should. Nothing
    # downstream can detect that kind of silent, cumulative off-by-one, so
    # this refuses rather than emit indices this code cannot verify are
    # right. See docs/TOOL_FACTS.md section 2 on why a missing SEQRES makes
    # this ambiguous for BoltzGen specifically.
    if modified_in_chain:
        for h in modified_in_chain:
            report.errors.append(
                f"chain {cfg.chain} residue {h.author} ({_hetero_label(h.resname)}) "
                f"is stored as HETATM but has a full N/CA/C backbone -- a "
                f"modified amino acid resolved in the chain, not a ligand. "
                f"This pipeline's sequential numbering (BoltzGen index / "
                f"Mosaic epitope_idx) is computed only from residues "
                f"AA3_TO_1 recognizes, so this residue is skipped and every "
                f"residue after it would be assigned an index that may be "
                f"off by one or more. Refusing rather than guess: supply a "
                f"structure with this residue converted to its standard "
                f"equivalent (e.g. MSE -> MET) or removed."
            )

    # Standard-amino-acid filtering above drops every HETATM with no record.
    # That is fine for a water or a crystallization additive; it is a silent
    # wrong answer for a glycan or metal that is the actual reason a residue
    # looks like a hotspot. Report presence AND proximity -- presence alone
    # does not say whether the discarded material was at the chosen binding
    # site or across the protein from it.
    any_bonded_to_chain = False
    if discarded:
        by_name: dict[str, list[DiscardedHetero]] = defaultdict(list)
        for h in discarded:
            by_name[h.resname].append(h)

        parts: list[str] = []
        for name, group in sorted(by_name.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            nearby: dict[int, str] = {}
            for h in group:
                for r in _residues_near(h, residues):
                    nearby[r.author] = f"{r.aa}{r.author}"
            if nearby:
                any_bonded_to_chain = True
                shown = [nearby[k] for k in sorted(nearby)]
                cap = 6
                tail = "" if len(shown) <= cap else f", +{len(shown) - cap} more"
                parts.append(
                    f"{_hetero_label(name)} x{len(group)} "
                    f"(bonded near: {', '.join(shown[:cap])}{tail})"
                )
            else:
                parts.append(
                    f"{_hetero_label(name)} x{len(group)} "
                    f"(not within bonding distance of chain {cfg.chain})"
                )
        report.warnings.append(
            f"chain {cfg.chain} also contains {len(discarded)} non-amino-acid "
            f"residue(s), discarded before validation and not seen by either "
            f"generator: {'; '.join(parts)}. If any of these mediate binding "
            f"(a cofactor, a glycan, a metal) the designed binder will not "
            f"account for them."
        )

        if structure.suffix.lower() == ".pdb" and any_bonded_to_chain:
            report.warnings.append(
                "target.structure is a PDB file, and at least one discarded "
                "heteroatom above is bonded to the polymer chain (consistent "
                "with a modified residue, e.g. a glycan or MSE/SEP, rather "
                "than a free ligand or water). BoltzGen's README documents "
                "that parsing a polymer subchain containing HETATM residues "
                "requires SEQRES, because it cannot otherwise tell a "
                "modified residue from a bound ligand -- without it, "
                "BoltzGen may mis-index residues or refuse rather than "
                "crash, which is a silent-wrong-answer failure. Prefer "
                "mmCIF with explicit polymer membership (this pipeline's "
                "own fetch path already produces mmCIF); if you supply a "
                "PDB file with modified residues by hand, make sure it "
                "carries SEQRES."
            )

    # Pair each resolved residue with the number the user actually wrote.
    # Zipping cfg.hotspots against the resolved list in the renderer would
    # misalign the moment one hotspot fails to resolve, so the report would
    # claim e.g. "999 -> Y123" exactly when the user most needs the truth.
    resolved: list[tuple[int, Residue]] = []
    for h in cfg.hotspots:
        if cfg.numbering == "author":
            res = by_author.get(h)
            if res is None:
                near = sorted(by_author, key=lambda a: abs(a - h))[:3]
                # A crop is by far the likeliest reason a hotspot that exists
                # in the deposited structure is not here, so name it rather
                # than leaving the user to compare ranges themselves.
                extra = ""
                if crop_result is not None and not (
                    crop_result.requested_start <= h <= crop_result.requested_end
                ):
                    extra = (
                        f" This target is cropped to author "
                        f"{crop_result.author_range_cropped[0]}-"
                        f"{crop_result.author_range_cropped[1]} and {h} falls "
                        f"outside that window, so the crop excluded it: either "
                        f"widen target.crop to cover this hotspot or drop the "
                        f"hotspot."
                    )
                report.errors.append(
                    f"hotspot {h} is not an observed residue in chain "
                    f"{cfg.chain} (author numbering). Chain spans "
                    f"{report.author_range[0]}-{report.author_range[1]}; "
                    f"nearest observed: {near}.{extra}"
                )
                continue
        else:
            res = by_rank1.get(h)
            if res is None:
                report.errors.append(
                    f"hotspot {h} is out of range for sequential numbering "
                    f"(chain has {len(residues)} residues, valid 1..{len(residues)})."
                )
                continue
        resolved.append((h, res))

    for given, res in resolved:
        entry = {
            "given": given,
            "author": res.author,
            "aa": res.aa,
            "label": f"{res.aa}{res.author}",
            "boltzgen_index": res.rank1,
            "mosaic_index": res.rank0,
            "rsa": res.rsa,
        }
        if res.rsa is not None and res.rsa < BURIED_RSA:
            entry["buried"] = True
            report.errors.append(
                f"hotspot {res.aa}{res.author} is buried (relative SASA "
                f"{res.rsa:.2f} < {BURIED_RSA}). A binder cannot contact it. "
                f"Either this is the wrong numbering convention, or pick a "
                f"different residue."
            )
        elif res.rsa is not None and res.rsa < LOW_RSA:
            entry["buried"] = False
            report.warnings.append(
                f"hotspot {res.aa}{res.author} is only marginally exposed "
                f"(relative SASA {res.rsa:.2f})."
            )
        else:
            entry["buried"] = False

        if discarded:
            near_het = _heteroatoms_near(res, discarded)
            if near_het:
                descr = ", ".join(_hetero_label(h.resname) for h in near_het)
                msg = (
                    f"hotspot {res.aa}{res.author} is bonded to a discarded "
                    f"heteroatom ({descr}). The modeled bare side chain may "
                    f"not match the true surface at this position -- this "
                    f"is exactly the case the validation gate cannot see on "
                    f"its own."
                )
                if strict_heteroatom_hotspots:
                    report.errors.append(
                        msg + " Refusing because strict_heteroatom_hotspots is set."
                    )
                else:
                    report.warnings.append(msg)

        if _glycosylation_sequon(residues, res):
            nxt1, nxt2 = residues[res.rank0 + 1], residues[res.rank0 + 2]
            report.warnings.append(
                f"hotspot {res.aa}{res.author} starts an N-X-S/T "
                f"N-glycosylation sequon ({res.aa}{res.author}-"
                f"{nxt1.aa}{nxt1.author}-{nxt2.aa}{nxt2.author}). If this "
                f"site is glycosylated in vivo, the modeled bare side chain "
                f"may not reflect the true surface."
            )

        report.hotspots.append(entry)

    if len(resolved) >= 2:
        coords = np.array([r.ca for _, r in resolved])
        d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        report.max_pairwise_ca = float(d.max())
        if report.max_pairwise_ca > MAX_HOTSPOT_SPREAD_A:
            i, j = np.unravel_index(int(d.argmax()), d.shape)
            report.warnings.append(
                f"hotspots span {report.max_pairwise_ca:.1f} A CA-CA "
                f"({resolved[i][1].aa}{resolved[i][1].author} to "
                f"{resolved[j][1].aa}{resolved[j][1].author}), wider than the ~"
                f"{MAX_HOTSPOT_SPREAD_A:.0f} A a single binder interface "
                f"typically covers. Consider splitting into two campaigns."
            )

    if len(resolved) > 8:
        report.warnings.append(
            f"{len(resolved)} hotspots is a lot; over-constraining the site "
            f"reduces the solution space. 3-6 is the usual range."
        )
    if 0 < len(resolved) < 3:
        report.warnings.append(
            f"only {len(resolved)} hotspot(s); the binder may dock anywhere "
            f"nearby. 3-6 is the usual range."
        )

    avoid_idx: list[int] = []
    for a in cfg.avoid:
        res = by_author.get(a) if cfg.numbering == "author" else by_rank1.get(a)
        if res is None:
            report.warnings.append(f"avoid residue {a} not found; ignoring.")
        else:
            avoid_idx.append(res.rank1)

    report.boltzgen_binding = _format_ranges(sorted(r.rank1 for _, r in resolved))
    report.mosaic_epitope_idx = sorted(r.rank0 for _, r in resolved)

    bad = set(report.sequence) - set(STANDARD_AA)
    if bad:
        report.warnings.append(f"target sequence contains non-standard residues: {sorted(bad)}")

    report.ok = not report.errors
    return report


def render(report: ValidationReport, cfg: TargetConfig) -> str:
    L: list[str] = []
    mark = "PASS" if report.ok else "FAIL"
    L.append(f"[{mark}] target validation: {report.config_name}")
    L.append("")
    L.append(f"  structure      {cfg.structure}")
    L.append(f"  chain          {report.chain}")
    L.append(
        f"  residues       {report.n_residues} observed, author numbering "
        f"{report.author_range[0]}-{report.author_range[1]}"
    )
    L.append(f"  numbering      config declares '{cfg.numbering}'")
    if report.crop is not None:
        c = report.crop
        L.append(
            f"  crop           ON: author {c['author_range_cropped'][0]}-"
            f"{c['author_range_cropped'][1]} of {c['author_range_full'][0]}-"
            f"{c['author_range_full'][1]} "
            f"({c['n_residues_cropped']}/{c['n_residues_full']} residues, "
            f"{c['fraction_kept'] * 100:.0f}%)"
        )
        L.append(f"                 generators read {report.structure_used}")
        L.append(
            "                 author numbers above are full-length; "
            "BoltzGen/Mosaic indices are within the crop"
        )
    else:
        L.append("  crop           off (full chain)")
    L.append("")
    L.append("  hotspots")
    L.append(f"    {'given':>8}  {'residue':>8}  {'BoltzGen':>9}  {'Mosaic':>7}  {'relSASA':>8}")
    for h in report.hotspots:
        flag = "  <-- BURIED" if h.get("buried") else ""
        rsa = "n/a" if h["rsa"] is None else f"{h['rsa']:.2f}"
        L.append(
            f"    {h['given']:>8}  {h['label']:>8}  {h['boltzgen_index']:>9}  "
            f"{h['mosaic_index']:>7}  {rsa:>8}{flag}"
        )
    unresolved = [h for h in cfg.hotspots if h not in {e["given"] for e in report.hotspots}]
    for u in unresolved:
        L.append(f"    {u:>8}  {'UNRESOLVED':>8}  {'-':>9}  {'-':>7}  {'-':>8}")
    if report.max_pairwise_ca:
        L.append(f"    max pairwise CA-CA: {report.max_pairwise_ca:.1f} A")
    L.append("")
    L.append("  emitted selectors")
    L.append(f"    BoltzGen YAML   binding: {report.boltzgen_binding}")
    L.append(f"    Mosaic          epitope_idx={report.mosaic_epitope_idx}")
    L.append("")
    L.append("  binder formats")
    for b in cfg.binders:
        weight = "" if b.weight is None else f" (weight {b.weight})"
        L.append(
            f"    {b.format:<12} {b.length_min}-{b.length_max} aa, "
            f"n={b.n_designs}{weight}"
        )
    L.append(f"    total designs requested: {cfg.total_designs}")
    L.append("")

    # A campaign whose budget was derived from a stale survival rate is the
    # one failure this gate can catch for free: print the assumption so it is
    # read before the GPU bill, not after.
    if cfg.budget is not None:
        b = cfg.budget
        L.append("  generation budget")
        L.append(
            f"    {b.total} candidate(s) = "
            f"ceil({b.shortlist} shortlist x {b.headroom} headroom / "
            f"{b.survival_rate} measured survival), rounded up from {b.required}"
        )
        for name, count in b.shares.items():
            L.append(f"    {name:<12} {count}")
        L.append(
            f"    expected survivors at {b.survival_rate}: "
            f"{b.expected_survivors:.1f} (shortlist is {b.shortlist})"
        )
        L.append("")

    if report.warnings:
        L.append(f"  warnings ({len(report.warnings)})")
        for w in report.warnings:
            L.append(f"    ! {w}")
        L.append("")
    if report.errors:
        L.append(f"  errors ({len(report.errors)})")
        for e in report.errors:
            L.append(f"    x {e}")
        L.append("")
        L.append("  Refusing to proceed. Fix the config and re-run.")
    else:
        L.append("  Check the 'residue' column above against what you expect")
        L.append("  (e.g. that 123 really is a tyrosine). That one-line eyeball")
        L.append("  is the cheapest defence against a wasted campaign.")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a report")
    ap.add_argument(
        "--strict-heteroatom-hotspots",
        action="store_true",
        help="refuse (instead of warn) when a hotspot is bonded to a discarded "
        "heteroatom (a glycan, a metal, ...); off by default",
    )
    args = ap.parse_args()

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"[FAIL] config error: {e}", file=sys.stderr)
        return 2

    try:
        report = validate(cfg, strict_heteroatom_hotspots=args.strict_heteroatom_hotspots)
    except ConfigError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(render(report, cfg))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
