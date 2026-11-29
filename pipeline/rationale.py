#!/usr/bin/env python3
"""Argue for the hotspot site and the binder format, not just score them.

The competition's rubric scores four things, and only one of them --
"Evidence in silico" -- was ever produced by this pipeline. The other three
("Rationale: why this site, why this format", "Novelty", "Pitch: honest
about what could fail") reward the quality of an argument, not a number.
This module builds that argument for "why this site" and "why this format"
out of evidence the rest of the pipeline already computes and then
discards: contact counts (find_epitope.py), per-residue solvent exposure and
hotspot spread (validate_target.py), and -- new here -- a coarse geometric
read of the patch's shape and size, since nothing upstream computes that at
all.

Two things this module is careful about, because a judge can check both:

1. Every number it reports is either read from `validate_target.py`'s own
   computation, or computed fresh here from the same structure, never
   invented. Where evidence is genuinely unavailable (no reference complex
   was supplied, too few hotspots to estimate a shape), it says so in those
   words instead of filling the gap with a plausible-sounding guess.
2. The target is not known in advance (docs/TOOL_FACTS.md and the project
   handoff are explicit about this), so nothing here is specific to PD-L1
   or any other placeholder target. Every threshold is a named constant
   with a stated reason, applied the same way to whatever structure and
   hotspots a campaign config supplies.

This produces a structured record (`RationaleReport.to_dict()`), not prose
formatting -- the submission bundle (`submission/build_bundle.py`, owned by
another task) is expected to render it, the way it already renders
`funnel.json` and `validation.json`.

Usage (standalone; does not require run.py):
    python pipeline/rationale.py targets/pdl1.yaml
    python pipeline/rationale.py targets/pdl1.yaml \\
        --reference-complex targets/structures/4zqk_reference_complex.cif \\
        --partner-chain B
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    FORMAT_LENGTH_DEFAULTS,
    REPO_ROOT,
    ConfigError,
    TargetConfig,
    load_config,
)
import find_epitope as fe  # noqa: E402
from find_epitope import ContactResidue, EpitopeSuggestion  # noqa: E402
import specgen  # noqa: E402
from validate_target import (  # noqa: E402
    BURIED_RSA,
    LOW_RSA,
    MAX_ASA,
    MAX_HOTSPOT_SPREAD_A,
    Residue,
    ValidationReport,
    load_target_chain,
    render as render_validation,
    validate,
)

# --------------------------------------------------------------------------
# Geometry constants. Every one is a heuristic proxy, not a physical law --
# see the caveat text emitted alongside `SiteGeometry.shape`. Thresholds are
# relative to the target's OWN chain wherever possible (percentiles, not
# absolute counts) so the same numbers are not biased by protein size.
# --------------------------------------------------------------------------

# Radius for the "how much of the chain's own mass surrounds this point"
# proxy. Big enough to catch a loop folding back from elsewhere in the
# chain, small enough to stay local to the patch rather than averaging over
# the whole protein.
CROWD_RADIUS_A = 12.0
# Exclude residues this close in sequence so ordinary backbone curvature
# (every residue sits near its own neighbors) doesn't dominate the count --
# only genuinely distant-in-sequence parts of the chain folding back nearby
# should count as "crowding".
CROWD_EXCLUDE_NEIGHBORS = 3
# A patch whose mean crowding sits at or above this percentile of the whole
# chain's own crowding distribution is more enclosed by the chain's own mass
# than a typical point on this protein's surface -- read as concave/pocket.
CONCAVE_PERCENTILE = 65.0
# ... at or below this percentile, more open than typical -- read as
# flat/convex.
FLAT_PERCENTILE = 35.0

# Need at least this many resolved hotspots before a footprint-shape PCA
# means anything at all (2 points only ever define a line).
MIN_HOTSPOTS_FOR_ELONGATION = 3
# A third point is always coplanar with any two others; a meaningful
# planarity estimate needs a fourth.
MIN_HOTSPOTS_FOR_PLANARITY = 4
# lambda1/lambda2 (PCA of hotspot CA coordinates) at or above this means the
# footprint is more than twice as long as it is wide -- a groove/channel
# shape rather than a round patch. This check fires before crowding is even
# looked at, because an elongated footprint is a groove regardless of how
# enclosed it is.
ELONGATION_GROOVE_RATIO = 2.5
# Tie-breaker only, used when crowding alone falls between the flat/concave
# percentiles above. lambda2/lambda3 at or above this means the hotspot
# footprint lies close to a single plane, which reads as a flat patch even
# when the crowding signal was inconclusive; below it, the footprint
# genuinely extends in three dimensions, which reads as a cupped/concave
# region instead.
PLANARITY_FLAT_RATIO = 4.0

# General, target-independent facts about each format's practicality. These
# are NOT measurements of the target -- they are stated as such -- but the
# brief for "why this format" explicitly asks for "how hard it is to
# express and how it behaves as a molecule", which this pipeline has no way
# to measure for an arbitrary target.
FORMAT_GENERAL_PROPERTIES: dict[str, list[str]] = {
    "peptide": [
        "General property, not measured for this target: a short linear "
        "(or cyclic) peptide is usually made by chemical synthesis rather "
        "than expression, so manufacturability is rarely the bottleneck, "
        "but an unscaffolded peptide is often floppy and more sensitive to "
        "protease degradation than a folded protein.",
    ],
    "miniprotein": [
        "General property, not measured for this target: a designed "
        "miniprotein is a single rigid fold that typically expresses well "
        "in bacteria and is comparatively stable, but its larger, flatter "
        "interface conforms less readily to a surface with real curvature "
        "than a loop-based format.",
    ],
    "nanobody": [
        "General property, not measured for this target: a nanobody is a "
        "validated antibody format with mature production pipelines, but "
        "it is a bigger, disulfide-bonded molecule to express and purify "
        "than a peptide or miniprotein, and CDR redesign on a fixed "
        "framework is more constrained than de novo backbone design.",
    ],
    "scfv": [
        "General property, not measured for this target: an scFv folds "
        "two chemically fused domains (VH-linker-VL) and is historically "
        "more prone to aggregation and linker-dependent misfolding than a "
        "single-domain format, on top of the tooling gap below.",
    ],
}


class RationaleError(ValueError):
    """Raised when the inputs don't support a rationale (no hotspots, a
    mismatched reference complex, etc.) -- never raised for "the evidence
    is weak", which is reported in the record instead of refused.
    """


# --------------------------------------------------------------------------
# Site rationale
# --------------------------------------------------------------------------


@dataclass
class HotspotEvidence:
    given: int
    author: int
    aa: str
    label: str
    rsa: float | None
    exposure: str  # "buried" | "marginal" | "exposed" | "unknown"
    sasa_A2: float | None  # absolute solvent-accessible area, derived from rsa
    n_contacts: int | None  # heavy-atom contacts with the reference partner
    min_contact_dist_A: float | None


@dataclass
class RejectedCandidate:
    label: str
    n_contacts: int | None
    reason: str


@dataclass
class SiteGeometry:
    n_hotspots: int
    max_pairwise_ca_A: float
    spread_limit_A: float
    within_spread_limit: bool
    total_exposed_area_A2: float | None
    mean_rsa: float | None
    crowding_percentile: float | None
    elongation_ratio: float | None
    planarity_ratio: float | None
    shape: str  # "flat" | "concave" | "grooved" | "indeterminate"
    shape_basis: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


@dataclass
class SiteRationale:
    basis: str  # "reference_complex_contacts" | "not_measured"
    basis_detail: str
    candidates_evaluated: bool
    hotspots: list[HotspotEvidence]
    rejected_candidates: list[RejectedCandidate]
    geometry: SiteGeometry
    bindable: bool
    bindability_notes: list[str]


# --------------------------------------------------------------------------
# Format rationale
# --------------------------------------------------------------------------


@dataclass
class FormatAssessment:
    format: str
    configured: bool
    n_designs_configured: int
    tooling_supported: bool
    tooling_note: str | None
    recommended: bool
    reasons: list[str]
    general_properties: list[str]


@dataclass
class FormatRationale:
    recommended: list[str]
    configured: list[str]
    agrees_with_config: bool
    assessments: list[FormatAssessment]
    notes: list[str]


@dataclass
class RationaleReport:
    campaign: str
    site: SiteRationale
    format: FormatRationale

    def to_dict(self) -> dict:
        """The on-disk `rationale.json` shape.

        `submission/build_bundle.py` (merged separately, see its own
        "Rationale module contract" docstring section) reads this file back
        and reads `site`/`format` as plain strings to drop straight into
        the submission's prose -- not as nested objects. `site_evidence`/
        `format_evidence` carry every measured number and reason behind
        those two paragraphs, for anything that wants more than the prose
        (a future bundle revision, a judge who wants to check a number, a
        test). This keeps the record itself structured, as asked, while
        still handing the one consumer that exists today the shape it
        actually reads.
        """
        return {
            "campaign": self.campaign,
            "site": render_site_prose(self.site),
            "format": render_format_prose(self.format),
            "site_evidence": dataclasses.asdict(self.site),
            "format_evidence": dataclasses.asdict(self.format),
        }


# --------------------------------------------------------------------------
# Pure helpers (no I/O) -- unit-testable in isolation
# --------------------------------------------------------------------------


def _exposure_class(rsa: float | None) -> str:
    if rsa is None:
        return "unknown"
    if rsa < BURIED_RSA:
        return "buried"
    if rsa < LOW_RSA:
        return "marginal"
    return "exposed"


def _abs_sasa(aa: str, rsa: float | None) -> float | None:
    """Invert validate_target's relative SASA back into absolute A^2.

    validate_target.py computes `rsa = sasa / MAX_ASA[aa]` and keeps only
    the ratio; `sasa = rsa * MAX_ASA[aa]` recovers the absolute area without
    re-running ShrakeRupley a second time.
    """
    if rsa is None:
        return None
    return round(rsa * MAX_ASA[aa], 1)


def _percentile_rank(value: float, population: list[float]) -> float:
    """Percentage of `population` that is <= value, in [0, 100]."""
    arr = np.asarray(population, dtype=float)
    if arr.size == 0:
        return 50.0
    return float(100.0 * np.mean(arr <= value))


def _crowding_counts(
    residues: list[Residue],
    *,
    radius: float = CROWD_RADIUS_A,
    exclude: int = CROWD_EXCLUDE_NEIGHBORS,
) -> list[int]:
    """Same-chain CA count within `radius` of each residue's CA.

    Excludes the residue itself and its `exclude` nearest sequence
    neighbors on each side. A point on a convex bump has few non-sequential
    neighbors nearby because the chain curves away from it; a point at the
    bottom of a concave, re-entrant surface has more, because the chain
    wraps around it on multiple sides. Ordered by position in `residues`
    (i.e. observed-chain order), not by author number, so gaps in author
    numbering never affect which residues count as "nearby in sequence".
    """
    n = len(residues)
    if n == 0:
        return []
    coords = np.array([r.ca for r in residues])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    counts = []
    for i in range(n):
        row = d[i].copy()
        lo, hi = max(0, i - exclude), min(n, i + exclude + 1)
        row[lo:hi] = np.inf
        counts.append(int((row < radius).sum()))
    return counts


def _pca_eigs(points: np.ndarray) -> tuple[float, float, float]:
    """Descending eigenvalues (lambda1 >= lambda2 >= lambda3) of the
    mean-centered covariance of `points` (an (n, 3) array)."""
    centered = points - points.mean(axis=0)
    cov = (centered.T @ centered) / max(1, len(points) - 1)
    eigs = np.linalg.eigvalsh(cov)[::-1]
    return float(eigs[0]), float(eigs[1]), float(eigs[2])


def _residues_by_author(residues: list[Residue]) -> dict[int, Residue]:
    """Same tie-break as validate_target.validate(): first occurrence wins
    when an insertion code collapses two residues onto one author number.
    """
    by_author: dict[int, Residue] = {}
    for r in residues:
        by_author.setdefault(r.author, r)
    return by_author


def classify_site_geometry(
    hotspot_residues: list[Residue],
    all_residues: list[Residue],
    *,
    max_pairwise_ca: float,
    spread_limit: float = MAX_HOTSPOT_SPREAD_A,
) -> SiteGeometry:
    """Estimate how large the hotspot patch is and what shape it reads as.

    This is the one thing the brief for "why this format" asks for that
    nothing upstream computes: patch size (from already-computed RSA) and a
    coarse flat/concave/grooved read (new geometry, computed here). Both are
    reported with the numbers behind them, and the shape label always comes
    with an explicit caveat that it is a proxy, not a cavity detector.
    """
    n = len(hotspot_residues)
    caveats: list[str] = []
    basis: list[str] = []

    rsas = [r.rsa for r in hotspot_residues if r.rsa is not None]
    mean_rsa = round(float(np.mean(rsas)), 3) if rsas else None
    if len(rsas) < n:
        caveats.append(
            f"{n - len(rsas)} of {n} hotspot(s) have no computed relative "
            f"SASA on this structure; exposed-area and shape figures below "
            f"only cover the rest."
        )
    areas = [a for a in (_abs_sasa(r.aa, r.rsa) for r in hotspot_residues) if a is not None]
    total_area = round(float(sum(areas)), 1) if areas else None

    all_counts = _crowding_counts(all_residues)
    count_by_author = {r.author: c for r, c in zip(all_residues, all_counts)}
    hotspot_counts = [count_by_author[r.author] for r in hotspot_residues]
    crowding_percentile: float | None = None
    if hotspot_counts and all_counts:
        mean_count = float(np.mean(hotspot_counts))
        crowding_percentile = round(_percentile_rank(mean_count, all_counts), 1)
        basis.append(
            f"mean same-chain CA count within {CROWD_RADIUS_A:.0f} A of the "
            f"hotspots (excluding +/-{CROWD_EXCLUDE_NEIGHBORS} sequence "
            f"neighbors) is {mean_count:.1f}: crowding percentile {crowding_percentile:.0f} "
            f"out of this chain's own {len(all_residues)} residues"
        )

    elongation: float | None = None
    planarity: float | None = None
    if n >= MIN_HOTSPOTS_FOR_ELONGATION:
        l1, l2, l3 = _pca_eigs(np.array([r.ca for r in hotspot_residues]))
        elongation = round(l1 / max(l2, 1e-6), 2)
        basis.append(
            f"hotspot-footprint PCA eigenvalues (A^2): {l1:.1f}, {l2:.1f}, "
            f"{l3:.1f}; elongation lambda1/lambda2 = {elongation:.2f}"
        )
        if n >= MIN_HOTSPOTS_FOR_PLANARITY:
            planarity = round(l2 / max(l3, 1e-6), 2)
            basis.append(f"planarity lambda2/lambda3 = {planarity:.2f}")
        else:
            caveats.append(
                f"only {n} hotspots resolved (need >= "
                f"{MIN_HOTSPOTS_FOR_PLANARITY} for a planarity estimate); "
                f"planarity not computed"
            )
    else:
        caveats.append(
            f"only {n} hotspot(s) resolved (need >= "
            f"{MIN_HOTSPOTS_FOR_ELONGATION} to estimate a footprint shape "
            f"at all); elongation/planarity not computed"
        )

    shape = "indeterminate"
    if elongation is not None and elongation >= ELONGATION_GROOVE_RATIO:
        shape = "grooved"
        basis.append(
            f"elongation {elongation:.2f} >= {ELONGATION_GROOVE_RATIO:.1f} -> "
            f"footprint reads as grooved/elongated rather than round"
        )
    elif crowding_percentile is not None and crowding_percentile >= CONCAVE_PERCENTILE:
        shape = "concave"
        basis.append(
            f"crowding percentile {crowding_percentile:.0f} >= "
            f"{CONCAVE_PERCENTILE:.0f} -> more enclosed by the chain's own "
            f"mass than a typical point on this surface -> concave/pocket-like"
        )
    elif crowding_percentile is not None and crowding_percentile <= FLAT_PERCENTILE:
        shape = "flat"
        basis.append(
            f"crowding percentile {crowding_percentile:.0f} <= "
            f"{FLAT_PERCENTILE:.0f} -> more open than a typical point on "
            f"this surface -> flat/convex"
        )
    elif planarity is not None:
        if planarity >= PLANARITY_FLAT_RATIO:
            shape = "flat"
            basis.append(
                f"crowding was inconclusive; planarity {planarity:.2f} >= "
                f"{PLANARITY_FLAT_RATIO:.1f} -> footprint lies close to one "
                f"plane -> flat (tie-break)"
            )
        else:
            shape = "concave"
            basis.append(
                f"crowding was inconclusive; planarity {planarity:.2f} < "
                f"{PLANARITY_FLAT_RATIO:.1f} -> footprint genuinely extends "
                f"in three dimensions -> concave (tie-break)"
            )
    else:
        caveats.append(
            "neither the elongation, crowding, nor planarity signal was "
            "decisive; shape is reported as indeterminate rather than guessed"
        )

    caveats.append(
        "Shape is a coarse geometric proxy computed only from this one "
        "chain (same-chain CA crowding percentile, plus PCA "
        "elongation/planarity of the hotspot footprint), not a "
        "cavity-detection algorithm such as fpocket or CASTp, and it does "
        "not model the binder side at all. Treat the label as a hint and "
        "check the numbers above, not as a verdict."
    )

    return SiteGeometry(
        n_hotspots=n,
        max_pairwise_ca_A=round(max_pairwise_ca, 2),
        spread_limit_A=spread_limit,
        within_spread_limit=max_pairwise_ca <= spread_limit,
        total_exposed_area_A2=total_area,
        mean_rsa=mean_rsa,
        crowding_percentile=crowding_percentile,
        elongation_ratio=elongation,
        planarity_ratio=planarity,
        shape=shape,
        shape_basis=basis,
        caveats=caveats,
    )


def build_site_rationale(
    cfg: TargetConfig,
    validation: ValidationReport,
    *,
    epitope: EpitopeSuggestion | None = None,
) -> SiteRationale:
    """Build the "why this site" case for `cfg`'s hotspots.

    `epitope`, if given, must have been computed against the same target
    chain (typically via `find_epitope.suggest_hotspots`); it supplies the
    contact-count evidence for "what the site is" and the dropped-candidate
    evidence for "what was rejected". Without it, those sections honestly
    report that the evidence was not measured here, rather than guessing at
    why the hotspots were chosen.
    """
    if not validation.hotspots:
        raise RationaleError(
            "validation produced no resolved hotspots; there is no site to "
            "argue for. Run validate_target.validate() first and fix the config."
        )
    if epitope is not None and epitope.target_chain != cfg.chain:
        raise RationaleError(
            f"epitope evidence was computed for chain {epitope.target_chain!r}, "
            f"but this campaign's target chain is {cfg.chain!r}; refusing to "
            f"attach mismatched contact evidence"
        )

    residues, _discarded = load_target_chain(cfg.structure, cfg.chain)
    by_author = _residues_by_author(residues)
    hotspot_residues = [by_author[h["author"]] for h in validation.hotspots]

    contacts_by_author: dict[int, ContactResidue] = {}
    if epitope is not None:
        for c in epitope.candidates:
            contacts_by_author[c.resnum] = c

    hotspot_evidence: list[HotspotEvidence] = []
    bindability_notes: list[str] = []
    bindable = True
    for h in validation.hotspots:
        rsa = h["rsa"]
        exposure = _exposure_class(rsa)
        if exposure == "buried":
            bindable = False
            bindability_notes.append(
                f"{h['label']} is buried (relative SASA {rsa:.2f} < "
                f"{BURIED_RSA}); a binder cannot contact a buried residue."
            )
        elif exposure == "marginal":
            bindability_notes.append(
                f"{h['label']} is only marginally exposed (relative SASA {rsa:.2f})."
            )
        elif exposure == "unknown":
            bindability_notes.append(
                f"{h['label']}: relative SASA could not be computed on this "
                f"structure, so its exposure was not measured."
            )
        c = contacts_by_author.get(h["author"])
        hotspot_evidence.append(
            HotspotEvidence(
                given=h["given"], author=h["author"], aa=h["aa"], label=h["label"],
                rsa=rsa, exposure=exposure, sasa_A2=_abs_sasa(h["aa"], rsa),
                n_contacts=c.n_contacts if c is not None else None,
                min_contact_dist_A=round(c.min_dist, 2) if c is not None else None,
            )
        )

    if len(validation.hotspots) >= 2:
        within_limit = validation.max_pairwise_ca <= MAX_HOTSPOT_SPREAD_A
        if not within_limit:
            bindable = False
            bindability_notes.append(
                f"hotspots span {validation.max_pairwise_ca:.1f} A CA-CA, "
                f"over the {MAX_HOTSPOT_SPREAD_A:.0f} A limit a single "
                f"binder interface typically reaches; residues spread "
                f"wider than this cannot all be contacted by one binder."
            )
        else:
            bindability_notes.append(
                f"hotspots span {validation.max_pairwise_ca:.1f} A CA-CA, "
                f"within the {MAX_HOTSPOT_SPREAD_A:.0f} A single-interface limit."
            )
    else:
        bindability_notes.append(
            "only one hotspot resolved; spatial spread is not applicable."
        )

    candidates_evaluated = epitope is not None
    rejected = [
        RejectedCandidate(label=res.label, n_contacts=res.n_contacts, reason=reason)
        for res, reason in (epitope.dropped if epitope is not None else [])
    ]

    if epitope is not None:
        extra = [c for c in epitope.contacts if c not in epitope.candidates]
        extra_note = ""
        if extra:
            lo = min(c.n_contacts for c in extra)
            hi = max(c.n_contacts for c in extra)
            extra_note = (
                f" {len(extra)} further residue(s) had >=1 contact but "
                f"ranked below the considered pool of {len(epitope.candidates)}"
                f" (contacts {lo}-{hi}); they were not evaluated for spatial "
                f"coherence at all."
            )
        basis = "reference_complex_contacts"
        basis_detail = (
            f"Hotspots were ranked by heavy-atom contact count "
            f"(<{epitope.cutoff:.1f} A) with chain {epitope.partner_chain} of "
            f"{epitope.source}, then pruned to a spatially coherent patch "
            f"(pipeline/find_epitope.py).{extra_note}"
        )
    else:
        basis = "not_measured"
        basis_detail = (
            "No reference complex was supplied to this computation, so "
            "contact-based evidence for why these particular residues were "
            "picked over others is not available here -- the hotspots are "
            "taken as given in the campaign config. Supply "
            "--reference-complex/--partner-chain to pipeline/rationale.py "
            "(or pass an EpitopeSuggestion to build_site_rationale) to "
            "compute contact evidence."
        )

    geometry = classify_site_geometry(
        hotspot_residues, residues,
        max_pairwise_ca=validation.max_pairwise_ca,
        spread_limit=MAX_HOTSPOT_SPREAD_A,
    )

    return SiteRationale(
        basis=basis,
        basis_detail=basis_detail,
        candidates_evaluated=candidates_evaluated,
        hotspots=hotspot_evidence,
        rejected_candidates=rejected,
        geometry=geometry,
        bindable=bindable,
        bindability_notes=bindability_notes,
    )


# --------------------------------------------------------------------------
# Format rationale
# --------------------------------------------------------------------------


def build_format_rationale(cfg: TargetConfig, site: SiteRationale) -> FormatRationale:
    """Recommend a binder format from the measured site geometry, and state
    the case against the formats not recommended.

    This never silently changes what gets generated -- `cfg.binders` is
    read only to report what's already configured, never written. Only
    `run.py`/the campaign config decide what's actually generated.
    """
    configured = {b.format: b for b in cfg.binders if b.n_designs > 0}
    shape = site.geometry.shape

    assessments: list[FormatAssessment] = []
    recommended: list[str] = []
    for fmt in sorted(FORMAT_LENGTH_DEFAULTS):
        try:
            specgen.boltzgen_protocol(fmt)
            tooling_supported, tooling_note = True, None
        except specgen.SpecError as e:
            tooling_supported, tooling_note = False, str(e)

        reasons: list[str] = []
        is_rec = False
        if not tooling_supported:
            reasons.append(
                "Not recommended: unsupported by this pipeline's generators "
                "regardless of site geometry (see tooling_note)."
            )
        elif shape == "grooved":
            if fmt == "peptide":
                is_rec = True
                reasons.append(
                    "Recommended: the chosen site's footprint reads as "
                    "elongated/grooved (geometry.shape_basis); a short "
                    "peptide can reach into a narrow channel that a larger "
                    "rigid interface would bridge over rather than fill."
                )
            elif fmt == "miniprotein":
                reasons.append(
                    "Not favored: the site reads as grooved rather than a "
                    "broad flat face, and a miniprotein's single rigid "
                    "interface is a comparatively poor match for a narrow "
                    "channel."
                )
            elif fmt == "nanobody":
                reasons.append(
                    "Not favored: CDR loops suit a concave pocket more "
                    "directly than an elongated groove, though a nanobody "
                    "is not disqualified here."
                )
        elif shape == "concave":
            if fmt == "nanobody":
                is_rec = True
                reasons.append(
                    "Recommended: the site reads as concave/pocket-like "
                    "(geometry.shape_basis); a nanobody's CDR loops are "
                    "built to insert into a concavity that a flat rigid "
                    "interface would only touch at the rim."
                )
            elif fmt == "miniprotein":
                reasons.append(
                    "Not favored: a rigid, largely flat interface conforms "
                    "less well to a concave pocket than a loop-based "
                    "interface does."
                )
            elif fmt == "peptide":
                reasons.append(
                    "Not favored: a peptide could reach into the pocket, "
                    "but buries comparatively little interface area, which "
                    "is a weaker case than a format built around loop "
                    "insertion."
                )
        elif shape == "flat":
            if fmt == "miniprotein":
                is_rec = True
                reasons.append(
                    "Recommended: the site reads as a comparatively "
                    "flat/convex patch (geometry.shape_basis); a "
                    "miniprotein's larger rigid interface has more surface "
                    "to match an extended, open face than a peptide or a "
                    "loop-based format."
                )
            elif fmt == "peptide":
                reasons.append(
                    "Not favored: a peptide buries comparatively little "
                    "area, which suits a groove more than an extended flat "
                    "face."
                )
            elif fmt == "nanobody":
                reasons.append(
                    "Not favored: CDR loops are shaped for curvature, not "
                    "an extended flat interface."
                )
        else:  # indeterminate
            reasons.append(
                "No recommendation from geometry alone: site shape was not "
                "measured decisively (see geometry.caveats). Running more "
                "than one format in parallel hedges this uncertainty -- "
                "this pipeline already supports that."
            )

        assessments.append(
            FormatAssessment(
                format=fmt,
                configured=fmt in configured,
                n_designs_configured=configured[fmt].n_designs if fmt in configured else 0,
                tooling_supported=tooling_supported,
                tooling_note=tooling_note,
                recommended=is_rec,
                reasons=reasons,
                general_properties=list(FORMAT_GENERAL_PROPERTIES.get(fmt, [])),
            )
        )
        if is_rec:
            recommended.append(fmt)

    configured_formats = sorted(configured)
    agrees = bool(recommended) and set(recommended) <= set(configured_formats)

    notes: list[str] = []
    if site.geometry.total_exposed_area_A2 is not None:
        notes.append(
            f"Measured total exposed area of the hotspot set: "
            f"{site.geometry.total_exposed_area_A2:.0f} A^2 (sum of absolute "
            f"SASA, derived from validate_target's relative SASA). For "
            f"reference, a typical protein-protein interface buries roughly "
            f"several hundred to ~1500 A^2 -- general domain knowledge, not "
            f"something this pipeline measured for this target."
        )
    if not recommended:
        notes.append(
            "No format is strongly favored by the measured site geometry; "
            "see each format's reasons."
        )
    elif not agrees:
        notes.append(
            f"Geometry favors {recommended}, but the config currently "
            f"generates {configured_formats or '[]'}. This is a "
            f"recommendation, not a decision -- the campaign config stays "
            f"in control of what actually gets generated."
        )
    else:
        notes.append(
            f"The configured formats {configured_formats} already include "
            f"every geometry-favored format {recommended}."
        )

    return FormatRationale(
        recommended=recommended,
        configured=configured_formats,
        agrees_with_config=agrees,
        assessments=assessments,
        notes=notes,
    )


def build_rationale(
    cfg: TargetConfig,
    validation: ValidationReport,
    *,
    epitope: EpitopeSuggestion | None = None,
) -> RationaleReport:
    site = build_site_rationale(cfg, validation, epitope=epitope)
    fmt = build_format_rationale(cfg, site)
    return RationaleReport(campaign=cfg.name, site=site, format=fmt)


# --------------------------------------------------------------------------
# Prose rendering (the `site`/`format` strings submission/build_bundle.py
# reads out of rationale.json)
# --------------------------------------------------------------------------


def render_site_prose(site: SiteRationale) -> str:
    """The "why this site" argument as a few paragraphs of prose.

    Every sentence either names a measured number already carried on
    `site`/`site.geometry`, or says plainly that the evidence isn't
    available -- nothing here is computed fresh.
    """
    g = site.geometry
    paras: list[str] = []

    evidence_bits = [
        f"{h.label} ({h.n_contacts} contacts)" if h.n_contacts is not None else h.label
        for h in site.hotspots
    ]
    if site.basis == "reference_complex_contacts":
        paras.append(
            f"This site's hotspots -- {', '.join(evidence_bits)} -- were "
            f"ranked by heavy-atom contact count with the reference "
            f"partner and pruned to a spatially coherent patch "
            f"({site.basis_detail})"
        )
    else:
        paras.append(
            f"{site.basis_detail} The hotspots this argument covers: "
            f"{', '.join(evidence_bits)}."
        )

    paras.append(
        f"Physical bindability: {'nothing measured here rules it out' if site.bindable else 'at least one measurement argues against it'} "
        f"-- {' '.join(site.bindability_notes)}"
    )

    size_bit = (
        f"total exposed area ~{g.total_exposed_area_A2:.0f} A^2 across the hotspots"
        if g.total_exposed_area_A2 is not None
        else "exposed area could not be computed"
    )
    paras.append(
        f"The surface reads as **{g.shape}** ({'; '.join(g.shape_basis) or 'insufficient evidence to say more'}), "
        f"{size_bit}. {' '.join(g.caveats)}"
    )

    if not site.candidates_evaluated:
        paras.append(
            "What was rejected and why: not evaluated here -- no reference "
            "complex was supplied to this computation, so there is no "
            "candidate pool to report rejections from."
        )
    elif site.rejected_candidates:
        rej_bits = [f"{r.label} ({r.n_contacts} contacts) -- {r.reason}" for r in site.rejected_candidates]
        paras.append("Candidates considered and rejected: " + "; ".join(rej_bits) + ".")
    else:
        paras.append(
            "Candidates considered and rejected: none -- every residue in "
            "the considered pool was kept."
        )

    return "\n\n".join(paras)


def render_format_prose(fmt: FormatRationale) -> str:
    """The "why this format" argument as a few paragraphs of prose."""
    by_format = {a.format: a for a in fmt.assessments}
    paras: list[str] = []

    if fmt.recommended:
        rec = fmt.recommended[0]
        reason = by_format[rec].reasons[0] if by_format[rec].reasons else ""
        paras.append(reason)
    else:
        indeterminate = next(
            (a.reasons[0] for a in fmt.assessments if a.reasons and a.tooling_supported), ""
        )
        paras.append(indeterminate or "No format is recommended by the measured site geometry.")

    against = [
        f"**{a.format}**: {a.reasons[0]}"
        for a in fmt.assessments
        if not a.recommended and a.reasons
    ]
    if against:
        paras.append("Case against the formats not recommended -- " + "; ".join(against) + ".")

    general = [
        f"**{a.format}**: {p}"
        for a in fmt.assessments
        for p in a.general_properties
    ]
    if general:
        paras.append(
            "Practical differences between the formats, independent of "
            "this site's geometry -- " + " ".join(general)
        )

    paras.extend(fmt.notes)
    return "\n\n".join(paras)


# --------------------------------------------------------------------------
# Rendering + CLI
# --------------------------------------------------------------------------


def render_rationale(report: RationaleReport) -> str:
    L: list[str] = []
    s, f = report.site, report.format
    L.append(f"rationale: {report.campaign}")
    L.append("")
    L.append("why this site")
    L.append(f"  basis: {s.basis}")
    L.append(f"    {s.basis_detail}")
    L.append("")
    L.append(f"  {'hotspot':>8}  {'contacts':>8}  {'relSASA':>8}  {'absSASA':>9}  exposure")
    for h in s.hotspots:
        contacts = "n/a" if h.n_contacts is None else str(h.n_contacts)
        rsa = "n/a" if h.rsa is None else f"{h.rsa:.2f}"
        sasa = "n/a" if h.sasa_A2 is None else f"{h.sasa_A2:.1f}"
        L.append(f"    {h.label:>8}  {contacts:>8}  {rsa:>8}  {sasa:>9}  {h.exposure}")
    L.append("")
    L.append(f"  bindable: {s.bindable}")
    for note in s.bindability_notes:
        L.append(f"    - {note}")
    L.append("")
    L.append(f"  surface: shape={s.geometry.shape}")
    for b in s.geometry.shape_basis:
        L.append(f"    - {b}")
    for c in s.geometry.caveats:
        L.append(f"    ! {c}")
    L.append("")
    if s.candidates_evaluated:
        L.append(f"  rejected candidates ({len(s.rejected_candidates)}):")
        for r in s.rejected_candidates:
            L.append(f"    - {r.label} ({r.n_contacts} contacts): {r.reason}")
    else:
        L.append("  rejected candidates: not evaluated (no reference complex supplied)")
    L.append("")
    L.append("why this format")
    L.append(f"  recommended: {f.recommended or '(none)'}")
    L.append(f"  configured:  {f.configured}")
    for a in f.assessments:
        mark = "REC" if a.recommended else "   "
        support = "" if a.tooling_supported else " [unsupported by tooling]"
        L.append(f"  [{mark}] {a.format}{support}")
        for r in a.reasons:
            L.append(f"        {r}")
    L.append("")
    for n in f.notes:
        L.append(f"  note: {n}")
    return "\n".join(L)


def _epitope_from_args(args: argparse.Namespace, cfg: TargetConfig) -> EpitopeSuggestion | None:
    if not args.reference_complex and not args.partner_chain:
        return None
    if not (args.reference_complex and args.partner_chain):
        raise RationaleError(
            "--reference-complex and --partner-chain must be given together"
        )
    try:
        return fe.suggest_hotspots(
            args.reference_complex,
            cfg.chain,
            args.partner_chain,
            cutoff=args.cutoff,
            max_candidates=args.max_candidates,
        )
    except fe.EpitopeError as e:
        raise RationaleError(str(e)) from None


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument(
        "--reference-complex", type=Path, default=None,
        help="co-crystal structure to compute contact evidence from (optional)",
    )
    ap.add_argument(
        "--partner-chain", default=None,
        help="binding partner chain id within --reference-complex",
    )
    ap.add_argument("--cutoff", type=float, default=fe.DEFAULT_CUTOFF_A)
    ap.add_argument("--max-candidates", type=int, default=fe.DEFAULT_MAX_CANDIDATES)
    ap.add_argument(
        "--out", type=Path, default=None,
        help="write the JSON record here (default: out/<campaign>/rationale.json)",
    )
    ap.add_argument("--json", action="store_true", help="print JSON instead of a rendered report")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    report = validate(cfg)
    if not report.ok:
        print(render_validation(report, cfg), file=sys.stderr)
        print(
            "\n[ABORT] target validation failed; fix the config before "
            "arguing for a site that doesn't resolve.",
            file=sys.stderr,
        )
        return 1

    try:
        epitope = _epitope_from_args(args, cfg)
        rationale = build_rationale(cfg, report, epitope=epitope)
    except RationaleError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    out_path = args.out or (REPO_ROOT / "out" / cfg.name / "rationale.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rationale.to_dict(), indent=2))

    if args.json:
        print(json.dumps(rationale.to_dict(), indent=2))
    else:
        print(render_rationale(rationale))
    print(f"\n  written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
