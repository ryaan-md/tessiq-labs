"""Target / campaign configuration.

One YAML file fully describes a design campaign. Swapping targets or hotspots
means editing that file -- no code changes.

Numbering is the single most dangerous field here, so it is explicit and
validated rather than inferred. See `validate_target.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

# Hard constraints from the deliverable spec: one chain per design,
# <=250 aa, 20 standard residues only.
MAX_BINDER_LENGTH = 250

BinderFormat = Literal["miniprotein", "peptide", "nanobody", "scfv"]

# Sensible length envelopes per format. `scfv` is VH-linker-VL expressed as a
# single chain, which is why it sits near the 250 aa ceiling.
FORMAT_LENGTH_DEFAULTS: dict[str, tuple[int, int]] = {
    "peptide": (12, 30),
    "miniprotein": (50, 90),
    "nanobody": (110, 130),
    "scfv": (235, 250),
}


class ConfigError(ValueError):
    """Raised for a malformed or self-inconsistent campaign config."""


@dataclass(frozen=True)
class BinderSpec:
    """One binder format to generate, and how many."""

    format: BinderFormat
    length_min: int
    length_max: int
    n_designs: int
    # BoltzGen accepts a per-position secondary-structure string (H/E/L).
    # Only meaningful for miniprotein; None lets the model choose.
    secondary_structure: str | None = None
    # Set only when the campaign declares a `budget:` block: this format's
    # integer share of the wide path's candidates. `n_designs` above is then
    # derived from it, and this is kept so `to_yaml()` round-trips the input
    # the campaign actually wrote rather than the number that fell out of it.
    weight: int | None = None

    def __post_init__(self) -> None:
        if self.format not in FORMAT_LENGTH_DEFAULTS:
            raise ConfigError(
                f"unknown binder format {self.format!r}; "
                f"expected one of {sorted(FORMAT_LENGTH_DEFAULTS)}"
            )
        if self.length_min < 1 or self.length_max < self.length_min:
            raise ConfigError(
                f"{self.format}: bad length range "
                f"[{self.length_min}, {self.length_max}]"
            )
        if self.length_max > MAX_BINDER_LENGTH:
            raise ConfigError(
                f"{self.format}: length_max {self.length_max} exceeds the "
                f"{MAX_BINDER_LENGTH} aa single-chain limit"
            )
        if self.n_designs < 0:
            raise ConfigError(f"{self.format}: n_designs must be >= 0")
        if self.weight is not None and self.weight < 0:
            raise ConfigError(f"{self.format}: weight must be >= 0, got {self.weight}")
        if self.secondary_structure is not None:
            bad = set(self.secondary_structure) - set("HEL")
            if bad:
                raise ConfigError(
                    f"{self.format}: secondary_structure may only contain "
                    f"H/E/L, found {sorted(bad)}"
                )
            n = len(self.secondary_structure)
            if not (self.length_min <= n <= self.length_max):
                raise ConfigError(
                    f"{self.format}: secondary_structure is {n} long, outside "
                    f"length range [{self.length_min}, {self.length_max}]"
                )


@dataclass(frozen=True)
class FilterSpec:
    """Thresholds for the filter cascade.

    `ipsae_min` is the Dunbrack ipSAE reduced as min(binder->target,
    target->binder) -- NOT the `max` row that ipsae.py actually prints.

    **Every default below is now a measured decision, not an inherited one.**
    The published starting points (Adaptyv's protein-qc skill, Overath et al.
    2025) were audited against 378 EGFR round-2 designs with real laboratory
    binding outcomes and 400 with real expression outcomes. Two of them were
    removing real binders FASTER than they removed non-binders, i.e. making a
    shortlist worse than no filter at all. See `egfr_groundtruth/CASCADE_AUDIT.md`
    for the per-stage table, and `egfr_groundtruth/stage_audit.py` for the code
    that produces it.

    Where a default is a fitted number it was fitted on the train half of that
    benchmark's stratified split and its effect quoted from the held-out half,
    never from the data it was fitted on.

    A numeric sequence-QC gate accepts None, meaning "this gate is not
    applied". That is how a stage gets deleted rather than quietly widened to
    a value that passes everything: a None is visible in the config and in
    `vars(filters)`, where `instability_index: 1e9` would read as a threshold
    somebody still believes in.
    """

    # The ONE fitted change, refit on the train half by Youden's J. The
    # published 0.61 is a cutoff for a different score population: on
    # held-out data it admitted 5 designs of 190, which cannot fill a
    # 20-design shortlist at all. The score itself is sound (AUROC 0.756);
    # it was the cutoff that was in the wrong place.
    ipsae_min: float = 0.0795
    # UNCHANGED at the published value, deliberately. A train fit on this
    # pipeline's own Boltz-2 iptm produced 0.668 and it was NOT shipped:
    # iptm and ipsae_min are two readings of the same Boltz-2 complex
    # prediction (Spearman 0.786 on the train half), and of the 117 designs
    # the fitted iptm cutoff removes there, only 8 are ones the fitted
    # ipsae_min cutoff had not already removed. One fitted cutoff per
    # independent signal; ipsae_min gets it because it separates better.
    # iptm stays the loose sanity floor it was meant to be: is there a
    # predicted interface at all. That call was made on train alone, so the
    # held-out result stays out-of-sample.
    iptm: float = 0.50
    # DEAD KNOB, recorded rather than removed: `run_cascade` never reads
    # this. No stage applies a binder-pLDDT threshold, so declaring one here
    # states a check the pipeline does not perform. It is left in place
    # because the `plddt_binder` CSV *column* is real and reported, and
    # removing the field would be a breaking change for callers mid-campaign
    # -- but nothing may describe this as a filter the cascade applies.
    # Wiring it up, or deleting it, is a separate decision.
    plddt_binder: float = 0.80
    # NOT fitted and, on a real campaign, NOT APPLIED. Nothing in this
    # repository's scoring path writes `pae_interaction`: the only producer
    # is run.py's SYNTHETIC demo generator, and `run_cascade` passes a None
    # straight through. So this half of the interface_confidence stage is
    # inert on real data -- the funnel's rationale now says so per run rather
    # than claiming a check it cannot make. The threshold is kept at the
    # published value because the fix is to record the input, not to invent a
    # number; that needs the scoring stage, which this change does not touch.
    pae_interaction: float = 10.0
    # Self-consistency: design backbone vs. the Boltz-2 refold. NOT fitted --
    # also absent from this benchmark's records.
    scrmsd: float = 2.0

    # --- Sequence-level QC ---
    # Kept, and the evidence is unusually clean: all 53 real binders in the
    # benchmark have an EVEN cysteine count, so this rule removed zero of them
    # while removing ~14% of the non-binders. An even count permits properly
    # paired disulfides and still excludes a lone unpaired thiol, which is the
    # chemistry the cysteine rule was written for in the first place.
    require_even_cysteines: bool = True
    # Changed from True, and NOT because it improves a benchmark number: 40 of
    # the 53 designs that genuinely bound the target in the laboratory (75.5%)
    # contain a cysteine. The blanket ban discarded three quarters of the
    # molecules that demonstrably work before any score was consulted.
    # Disulfide-stabilized formats (nanobody, scFv) carry conserved cysteines.
    # The aggregation risk the ban existed to prevent is a free-thiol risk,
    # and `require_even_cysteines` above is the rule that actually addresses
    # it. Cost of this change, stated plainly: among cysteine-containing
    # designs 8.9% failed to express, against 0.6% of cysteine-free ones.
    forbid_cysteine: bool = False
    # None = no cap. A cap was evaluated and buys nothing: at 6 it removes 1 of
    # 53 real binders and 9 of 325 non-binders (near-inert, and it changes
    # nothing on held-out data); at 4 it removes 58.5% of the real binders
    # (31 of 53, 2.32x the non-binder rate).
    max_cysteines: int | None = None
    max_hydrophobic_run: int | None = 5
    # DELETED (None), on two independent measurements rather than on the
    # shortlist number. Against binding it removed 69.8% of real binders vs
    # 45.5% of non-binders (1.53x, p=0.001) -- an inverted filter. Against
    # EXPRESSION, the only thing it claims to predict, it removed 48.9% of
    # designs that did express vs 54.5% of those that did not: no
    # discrimination, and mean instability
    # is highest in the strongest-expressing group. ProtParam's index is known
    # to score flexible-linker constructs (scFv, fusions) harshly independent
    # of real stability, and those are exactly the binders it was removing.
    instability_index: float | None = None
    # Kept. Costs no binders -- applied alone to the labelled set it removes
    # 11 designs of 378 and none of them bound -- so it is cheap, but it is
    # near-inert on this data and must not be described as a working filter.
    # Deleting it changes the held-out survivor pool not at all: that row of
    # the sensitivity table is bit-identical with and without.
    gravy: float | None = 0.4

    def __post_init__(self) -> None:
        if self.max_cysteines is not None and self.max_cysteines < 0:
            raise ConfigError(
                f"max_cysteines must be >= 0 or None (no cap), got {self.max_cysteines}"
            )
        if self.max_hydrophobic_run is not None and self.max_hydrophobic_run < 1:
            raise ConfigError(
                f"max_hydrophobic_run must be >= 1 or None (gate off), "
                f"got {self.max_hydrophobic_run}"
            )


@dataclass(frozen=True)
class ScoringSpec:
    """How the scoring stage invokes Boltz-2 and `ipsae.py`.

    These exist as config rather than constants because the competition
    organisers publish their own scoring pipeline
    (`adaptyvbio/nipah_ipsae_pipeline`, `Boltz-IPSAE.ipynb`) and it sets two of
    them differently from this repository's original hard-coded values. They
    rank entrants on the score, so a divergence here makes our absolute
    numbers non-comparable to a competitor running their notebook.

    pae_cutoff
        Third positional argument to `ipsae.py`. **This one changes the ipSAE
        value itself.** Their notebook's `calculate_ipsae` defaults to 15.0 and
        its call site passes nothing, so 15 is what they run; this repository
        used to hard-code 10. Raising it admits more residue pairs into each
        aligned residue's set, which raises `n0res`, `d0res` and so every
        pair's `ptm` contribution -- while also admitting pairs whose own
        contribution is low and pulls the mean down. The two effects oppose
        each other, so the net sign is an empirical question, not a derivable
        one. Measured on 28 real designs: see docs/TOOL_FACTS.md section 1.

    dist_cutoff
        Fourth positional argument. Inert for ipSAE -- it only reaches the
        `dist1`/`dist2` residue counters and the output filename, never
        `ipsae_d0res_byres`. Configurable so the whole invocation can be made
        identical to theirs (they pass 15 for both), and measured to be inert
        rather than assumed so.

    target_msa
        Path to an a3m alignment for the target chain, or None for
        single-sequence mode. Their notebook supplies a precomputed a3m for
        the target and `"empty"` for the binder; this repository used to pass
        `"empty"` for both. A different alignment is a different structure
        prediction, hence a different error matrix, hence a different score --
        so this is a divergence in the *prediction*, not in the scoring.
    """

    pae_cutoff: float = 15.0
    dist_cutoff: float = 15.0
    target_msa: Path | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("pae_cutoff", self.pae_cutoff),
            ("dist_cutoff", self.dist_cutoff),
        ):
            if float(value) != int(value):
                raise ConfigError(
                    f"scoring.{label}={value} is not a whole number. ipsae.py "
                    f"parses its cutoffs with float() but truncates them with "
                    f"int() when it bakes them into its output filename, so a "
                    f"fractional cutoff would change the score while leaving "
                    f"no trace in the filename the parser looks for."
                )
            if not 0 < int(value) <= 99:
                raise ConfigError(
                    f"scoring.{label}={value} must be between 1 and 99; "
                    f"ipsae.py formats it into a two-digit filename field."
                )


@dataclass(frozen=True)
class CropSpec:
    """Restrict the target to one author-numbered residue range (a domain).

    The organisers' suggested workflow says to crop a large target to the
    domain being targeted if GPU memory runs out, and to say so in the pitch.
    This is that capability: OFF unless a campaign declares `crop:`, because
    cropping throws away real structure and must be a measured decision, not
    a default.

    `start`/`end` are AUTHOR numbers, inclusive -- the numbers printed in the
    PDB/CIF file and in papers, i.e. the same convention a person reads a
    domain boundary off a structure in. They are deliberately not sequential
    indices: a domain boundary is quoted in author numbering by every source
    you would get one from.

    Cropping requires `numbering: author` for the campaign's hotspots. Under
    `sequential` numbering a hotspot index means "position among observed
    residues", which silently changes meaning the moment residues are removed
    from the front of the chain -- the same class of silent off-by-N failure
    this whole module exists to refuse. See `pipeline/crop.py`.
    """

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ConfigError(
                f"crop: inverted range {self.start}..{self.end} "
                f"(start must be <= end; both are author numbers, inclusive)"
            )

    @property
    def label(self) -> str:
        return f"{self.start}-{self.end}"


@dataclass(frozen=True)
class DiversitySpec:
    """How the final set is diversified.

    Selecting strictly top-N by score collapses onto one sequence family.
    We cluster first and take the best member per cluster.
    """

    # Sequences at or above this identity are treated as the same design.
    cluster_identity: float = 0.60
    # Never return more than this many designs from one cluster.
    max_per_cluster: int = 2
    # Guarantee representation across binder formats where available.
    min_formats: int = 2

    # --- structural ("fold-level") diversity, alongside the above ---
    # Two designs in DIFFERENT sequence clusters whose predicted structures
    # score at or above this TM-score are treated as the same fold and
    # merged into one fold group for selection purposes, so a sequence-level
    # cluster cap cannot be beaten just by mutating around it. 0.5 is the
    # standard same-fold cutoff (Zhang & Skolnick 2005). Requires the
    # optional `tmtools` package and a predicted structure per design; when
    # either is unavailable, this is simply not computed -- see
    # pipeline/diversity.py.
    structural_identity: float = 0.50
    # Never return more than this many designs from one fold group, once the
    # one-per-sequence-cluster guarantee is already satisfied.
    max_per_fold_cluster: int = 2

# --- the generation budget -------------------------------------------------
#
# The two generation paths a campaign's candidates can come from. BoltzGen is
# the wide path (independent one-shot draws, cheap each, shards perfectly);
# Mosaic is the narrow, deep path (a gradient loop through Boltz-2 per start,
# an order of magnitude more GPU-seconds each). `budget.paths` weights them.
GENERATION_PATHS: tuple[str, ...] = ("boltzgen", "mosaic")


def apportion(total: int, weights: Sequence[int]) -> list[int]:
    """Split `total` into integer shares proportional to `weights`.

    Largest remainder, so the shares sum to exactly `total` and the split is
    deterministic rather than whatever float rounding happens to produce.
    Ties go to the earlier entry, so re-ordering the list cannot silently move
    a design from one format to another.
    """
    if total < 0:
        raise ConfigError(f"cannot apportion a negative total ({total})")
    if not weights:
        raise ConfigError("cannot apportion across an empty weight list")
    if any(w < 0 for w in weights):
        raise ConfigError(f"weights must be >= 0, got {list(weights)}")
    denom = sum(weights)
    if denom == 0:
        raise ConfigError("weights are all zero; nothing to apportion across")

    base = [total * w // denom for w in weights]
    remainders = [(total * w) % denom for w in weights]
    short = total - sum(base)
    for i in sorted(range(len(weights)), key=lambda i: (-remainders[i], i))[:short]:
        base[i] += 1
    return base


@dataclass(frozen=True)
class BudgetSpec:
    """How many candidates to generate, derived rather than guessed.

    One measurement sets a campaign's size: the fraction of generated
    candidates that survive the whole filter cascade. On the pilot of
    2026-11-29, 219 candidates went in and 10 came out -- 10/219 = 0.0457.

        required = ceil(shortlist * headroom / survival_rate)

    `shortlist` is how many designs the campaign has to end with (the
    competition's per-target cap is 20).

    `headroom` is not padding. The survivor count is a binomial draw, not a
    quotient: at the bare expectation (survival_rate 0.046, n = 435) the
    expected number of survivors is 20 and the standard deviation is 4.3, so
    roughly half of all runs finish under the cap. headroom = 1.5 raises the
    expectation to 30, which puts 20 about two standard deviations below it.

    `total` then rounds `required` UP to the next multiple of the path
    weights' sum, so every share below is an exact integer and nobody has to
    reverse-engineer a rounding rule to check the arithmetic by hand.

    THE ONE NUMBER TO EDIT IS `survival_rate`. It is the only input here that
    is a measurement rather than a choice, and it is the one that moves: a
    retuned cascade raises it, and the whole budget -- totals, per-path
    shares, per-format design counts -- re-derives from the single edit.
    """

    survival_rate: float
    shortlist: int = 20
    headroom: float = 1.5
    # Generation path -> integer weight. Integers rather than fractions so the
    # apportionment below is exact and the intent is legible: 9:1 reads as
    # "nine candidates from the wide path for every one from the deep path".
    paths: dict[str, int] = field(
        default_factory=lambda: {"boltzgen": 9, "mosaic": 1}
    )

    def __post_init__(self) -> None:
        if not 0.0 < self.survival_rate <= 1.0:
            raise ConfigError(
                f"budget.survival_rate must be in (0, 1], got "
                f"{self.survival_rate}. It is a fraction of generated "
                f"candidates, not a percentage: write 0.046, not 4.6."
            )
        if self.shortlist < 1:
            raise ConfigError(
                f"budget.shortlist must be >= 1, got {self.shortlist}"
            )
        if self.headroom < 1.0:
            raise ConfigError(
                f"budget.headroom must be >= 1.0, got {self.headroom}; a "
                f"factor below 1 would budget for fewer survivors than the "
                f"shortlist needs"
            )
        if not self.paths:
            raise ConfigError("budget.paths must name at least one generation path")
        unknown = sorted(set(self.paths) - set(GENERATION_PATHS))
        if unknown:
            raise ConfigError(
                f"budget.paths names unknown generation path(s) {unknown}; "
                f"expected a subset of {list(GENERATION_PATHS)}"
            )
        for name, weight in self.paths.items():
            if not isinstance(weight, int) or isinstance(weight, bool):
                raise ConfigError(
                    f"budget.paths.{name} must be a plain integer weight, got "
                    f"{weight!r}"
                )
            if weight < 0:
                raise ConfigError(f"budget.paths.{name} must be >= 0, got {weight}")
        if sum(self.paths.values()) < 1:
            raise ConfigError(
                "budget.paths weights are all zero, so no path would generate "
                "anything"
            )

    @property
    def required(self) -> int:
        """Candidates needed for `shortlist` survivors with `headroom`."""
        return math.ceil(self.shortlist * self.headroom / self.survival_rate)

    @property
    def total(self) -> int:
        """`required`, rounded up so every path share is an exact integer."""
        step = sum(self.paths.values())
        return step * math.ceil(self.required / step)

    @property
    def shares(self) -> dict[str, int]:
        """Candidates per generation path. Sums to `total` exactly."""
        names = list(self.paths)
        counts = apportion(self.total, [self.paths[n] for n in names])
        return dict(zip(names, counts))

    def share(self, path: str) -> int:
        """This path's candidate count, or 0 if the campaign omits it."""
        return self.shares.get(path, 0)

    @property
    def expected_survivors(self) -> float:
        """What `total` candidates are expected to leave at `survival_rate`."""
        return self.total * self.survival_rate

    def explain(self) -> str:
        """The arithmetic, as text, for a dispatch log or a report."""
        shares = self.shares
        split = ", ".join(f"{n} {c}" for n, c in shares.items())
        return (
            f"budget: {self.total} candidates "
            f"(ceil({self.shortlist} shortlist x {self.headroom} headroom / "
            f"{self.survival_rate} survival) = {self.required}, rounded up to "
            f"{self.total}); split {split}; "
            f"{self.expected_survivors:.1f} survivors expected"
        )


@dataclass(frozen=True)
class TargetConfig:
    name: str
    structure: Path
    chain: str
    numbering: Literal["author", "sequential"]
    hotspots: list[int]
    binders: list[BinderSpec]
    filters: FilterSpec = field(default_factory=FilterSpec)
    diversity: DiversitySpec = field(default_factory=DiversitySpec)
    scoring: ScoringSpec = field(default_factory=ScoringSpec)
    # Optional domain crop. None means the full chain is used -- the default,
    # and what every campaign should use unless a measurement says otherwise.
    crop: CropSpec | None = None
    # Set when the campaign derives its candidate count from the measured
    # survival rate instead of writing per-format `n_designs` by hand. When it
    # is set, every `binders[].n_designs` above was computed from it, and the
    # Mosaic dispatch reads its own item count from `budget.share("mosaic")`.
    budget: BudgetSpec | None = None
    n_final: int = 50
    # Minimum score a design must carry to be ADMITTED TO THE SUBMITTED SET --
    # a separate, later gate than `filters.ipsae_min`, which decides what
    # survives the cascade at all. None (the default) means the submitted set
    # is drawn from every survivor, which is what every campaign so far did.
    #
    # It exists because the selection step was measured on its own and one
    # lever moved: `egfr_groundtruth/selection_power.py` sweeps this floor,
    # chooses it on the benchmark's train half and reports held-out, and found
    # 0.15 takes the held-out shortlist from 6 real binders to 8 (2.11x a
    # blind draw -> 2.81x, p=0.044 -> 0.002). The mechanism is NOT better
    # ranking: strict top-20-by-score is 8 either way. The floor stops the
    # diversity cap promoting a weak cluster representative into a submission
    # slot, which is all it does and all it is claimed to do.
    #
    # Shipped OFF on purpose, which is a coordination fact rather than a
    # statistical one: switching the default on moves the benchmark's
    # published held-out figure from 6 to 8, and that figure is quoted in
    # README.md and docs/. Flipping it is a deliberate,
    # repo-wide edit, not a side effect of the measurement that recommends it.
    # See `egfr_groundtruth/SELECTION_POWER.md` section 1.
    submission_score_floor: float | None = None
    description: str = ""
    # Optional: residues to keep the binder away from (e.g. glycosylation,
    # crystal-contact artefacts). Same numbering convention as `hotspots`.
    avoid: list[int] = field(default_factory=list)
    seed: int = 0

    @property
    def total_designs(self) -> int:
        return sum(b.n_designs for b in self.binders)

    def to_yaml(self) -> str:
        return yaml.safe_dump(_config_to_dict(self), sort_keys=False)


def _config_to_dict(cfg: TargetConfig) -> dict[str, Any]:
    return {
        "name": cfg.name,
        "description": cfg.description,
        "seed": cfg.seed,
        "target": {
            "structure": str(cfg.structure),
            "chain": cfg.chain,
            "numbering": cfg.numbering,
            **(
                {"crop": {"start": cfg.crop.start, "end": cfg.crop.end}}
                if cfg.crop is not None
                else {}
            ),
        },
        "hotspots": list(cfg.hotspots),
        "avoid": list(cfg.avoid),
        **(
            {
                "budget": {
                    "shortlist": cfg.budget.shortlist,
                    "survival_rate": cfg.budget.survival_rate,
                    "headroom": cfg.budget.headroom,
                    "paths": dict(cfg.budget.paths),
                }
            }
            if cfg.budget is not None
            else {}
        ),
        "binders": [
            {
                "format": b.format,
                "length_min": b.length_min,
                "length_max": b.length_max,
                # Whichever of the two the campaign declared: a weight under a
                # budget, an absolute count without one. Emitting both would
                # produce a file load_config refuses.
                **(
                    {"weight": b.weight}
                    if cfg.budget is not None
                    else {"n_designs": b.n_designs}
                ),
                **(
                    {"secondary_structure": b.secondary_structure}
                    if b.secondary_structure
                    else {}
                ),
            }
            for b in cfg.binders
        ],
        "filters": vars(cfg.filters),
        "diversity": vars(cfg.diversity),
        "scoring": scoring_to_dict(cfg.scoring),
        "n_final": cfg.n_final,
        # Emitted even when None, so a round-tripped campaign file shows the
        # gate exists and is off rather than leaving a reader to wonder
        # whether this version of the pipeline has it at all.
        "submission_score_floor": cfg.submission_score_floor,
    }


def scoring_to_dict(scoring: ScoringSpec) -> dict[str, Any]:
    # target_msa is a Path, which yaml.safe_dump refuses; emit it as the text
    # that would be written back into the YAML.
    return {
        "pae_cutoff": scoring.pae_cutoff,
        "dist_cutoff": scoring.dist_cutoff,
        "target_msa": str(scoring.target_msa) if scoring.target_msa else None,
    }


def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path)


_SCORING_KEYS = ("pae_cutoff", "dist_cutoff", "target_msa")


def _load_scoring(path: Path, raw: Any) -> ScoringSpec:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: 'scoring' must be a mapping")
    unknown = sorted(set(raw) - set(_SCORING_KEYS))
    if unknown:
        raise ConfigError(
            f"{path}: unknown scoring key(s) {unknown}; "
            f"expected any of {list(_SCORING_KEYS)}"
        )

    defaults = ScoringSpec()
    for key in ("pae_cutoff", "dist_cutoff"):
        value = raw.get(key, getattr(defaults, key))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: scoring.{key} must be a number, got {value!r}")

    msa_raw = raw.get("target_msa")
    target_msa: Path | None = None
    if msa_raw is not None:
        if not isinstance(msa_raw, str) or not msa_raw.strip():
            raise ConfigError(
                f"{path}: scoring.target_msa must be a path to an a3m file, "
                f"got {msa_raw!r}"
            )
        target_msa = _resolve(msa_raw.strip())
        if not target_msa.exists():
            raise ConfigError(f"{path}: scoring.target_msa not found: {target_msa}")
        try:
            read_a3m_query(target_msa)
        except ConfigError as exc:
            raise ConfigError(f"{path}: scoring.target_msa {target_msa}: {exc}") from exc

    try:
        return ScoringSpec(
            pae_cutoff=float(raw.get("pae_cutoff", defaults.pae_cutoff)),
            dist_cutoff=float(raw.get("dist_cutoff", defaults.dist_cutoff)),
            target_msa=target_msa,
        )
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def read_a3m_query(path: str | Path) -> tuple[str, str]:
    """Return (query name, query sequence) from the first record of an a3m.

    a3m encodes insertions relative to the query as lowercase letters and
    deletions as '-'. The query row itself carries neither by construction, so
    gaps are dropped and the result upper-cased rather than trying to tell an
    insertion from a lowercase residue. Boltz takes the first record as the
    query, so this is the sequence the alignment actually describes -- and the
    one that has to match the target chain, or the MSA silently describes a
    different protein than the one being folded.
    """
    path = Path(path)
    name: str | None = None
    chunks: list[str] = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith(">"):
            if name is not None:
                break
            name = line[1:].strip()
            continue
        if name is None:
            raise ConfigError(
                "sequence data before the first '>' header; this is not an a3m"
            )
        chunks.append(line.strip())
    if name is None:
        raise ConfigError("no '>' header found; this is not an a3m")
    query = "".join(chunks).replace("-", "").upper()
    if not query:
        raise ConfigError(f"the first record ({name!r}) has no sequence")
    bad = sorted(set(query) - set(STANDARD_AA) - {"X"})
    if bad:
        raise ConfigError(
            f"the first record ({name!r}) contains non-residue characters {bad}"
        )
    return name, query


def load_config(path: str | Path) -> TargetConfig:
    """Parse and structurally validate a campaign YAML.

    Raises ConfigError with an actionable message. This does NOT check the
    hotspots against the structure -- `validate_target.py` does that, because
    it needs to read coordinates.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")

    for key in ("name", "target", "hotspots", "binders"):
        if key not in raw:
            raise ConfigError(f"{path}: missing required key {key!r}")

    tgt = raw["target"]
    if not isinstance(tgt, dict):
        raise ConfigError(f"{path}: 'target' must be a mapping")
    for key in ("structure", "chain", "numbering"):
        if key not in tgt:
            raise ConfigError(f"{path}: missing required key target.{key!r}")

    numbering = tgt["numbering"]
    if numbering not in ("author", "sequential"):
        raise ConfigError(
            f"{path}: target.numbering must be 'author' (the numbers written "
            f"in the PDB/CIF file) or 'sequential' (1-indexed position, "
            f"counting observed residues from 1), got {numbering!r}"
        )

    structure = _resolve(tgt["structure"])
    if not structure.exists():
        raise ConfigError(f"{path}: target.structure not found: {structure}")

    crop = None
    crop_raw = tgt.get("crop")
    if crop_raw is not None:
        if not isinstance(crop_raw, dict):
            raise ConfigError(
                f"{path}: target.crop must be a mapping with 'start' and 'end' "
                f"(inclusive author numbers), got {crop_raw!r}"
            )
        missing = [k for k in ("start", "end") if k not in crop_raw]
        if missing:
            raise ConfigError(f"{path}: target.crop is missing {missing}")
        extra = sorted(set(crop_raw) - {"start", "end"})
        if extra:
            raise ConfigError(
                f"{path}: target.crop has unknown key(s) {extra}; "
                f"only 'start' and 'end' are accepted"
            )
        if not all(isinstance(crop_raw[k], int) for k in ("start", "end")):
            raise ConfigError(
                f"{path}: target.crop start/end must be plain integers "
                f"(author numbers), got "
                f"{ {k: crop_raw[k] for k in ('start', 'end')} }"
            )
        # Under 'sequential' numbering a hotspot index counts observed
        # residues from the start of the chain, so removing residues ahead of
        # it silently renumbers every hotspot. Refuse rather than guess which
        # chain the user meant their indices to be relative to.
        if numbering != "author":
            raise ConfigError(
                f"{path}: target.crop requires target.numbering: author. "
                f"Under 'sequential' numbering a hotspot is a position among "
                f"observed residues, so cropping residues off the front of "
                f"the chain would silently change which residue every hotspot "
                f"refers to. Re-express the hotspots as author numbers (the "
                f"numbers written in the structure file) and set "
                f"numbering: author."
            )
        crop = CropSpec(start=int(crop_raw["start"]), end=int(crop_raw["end"]))

    hotspots = raw["hotspots"]
    if not isinstance(hotspots, list) or not hotspots:
        raise ConfigError(f"{path}: 'hotspots' must be a non-empty list of ints")
    if not all(isinstance(h, int) for h in hotspots):
        raise ConfigError(
            f"{path}: 'hotspots' must be plain integers. Write 123, not 'Y123' "
            f"-- the residue letter is checked against the structure instead."
        )
    if len(set(hotspots)) != len(hotspots):
        dupes = sorted({h for h in hotspots if hotspots.count(h) > 1})
        raise ConfigError(f"{path}: duplicate hotspots {dupes}")

    avoid = raw.get("avoid") or []
    if not all(isinstance(a, int) for a in avoid):
        raise ConfigError(f"{path}: 'avoid' must be a list of integers")
    overlap = sorted(set(avoid) & set(hotspots))
    if overlap:
        raise ConfigError(f"{path}: residues in both hotspots and avoid: {overlap}")

    budget = None
    budget_raw = raw.get("budget")
    if budget_raw is not None:
        if not isinstance(budget_raw, dict):
            raise ConfigError(
                f"{path}: 'budget' must be a mapping with 'survival_rate' and "
                f"optionally 'shortlist', 'headroom' and 'paths', got "
                f"{budget_raw!r}"
            )
        known = {"shortlist", "survival_rate", "headroom", "paths"}
        extra = sorted(set(budget_raw) - known)
        if extra:
            raise ConfigError(
                f"{path}: budget has unknown key(s) {extra}; accepted: "
                f"{sorted(known)}"
            )
        if "survival_rate" not in budget_raw:
            raise ConfigError(
                f"{path}: budget needs 'survival_rate' -- the measured "
                f"fraction of generated candidates that survive the whole "
                f"cascade. There is no default: a guessed rate is exactly "
                f"what this block exists to replace."
            )
        paths_raw = budget_raw.get("paths")
        if paths_raw is not None and not isinstance(paths_raw, dict):
            raise ConfigError(
                f"{path}: budget.paths must be a mapping of generation path "
                f"to integer weight, got {paths_raw!r}"
            )
        budget = BudgetSpec(
            survival_rate=float(budget_raw["survival_rate"]),
            shortlist=int(budget_raw.get("shortlist", 20)),
            headroom=float(budget_raw.get("headroom", 1.5)),
            **({"paths": dict(paths_raw)} if paths_raw is not None else {}),
        )

    binders_raw = raw["binders"]
    if not isinstance(binders_raw, list) or not binders_raw:
        raise ConfigError(f"{path}: 'binders' must be a non-empty list")
    for i, b in enumerate(binders_raw):
        if not isinstance(b, dict) or "format" not in b:
            raise ConfigError(f"{path}: binders[{i}] needs a 'format' key")

    # A campaign declares its generation scale exactly one way. Under a
    # `budget:` block each format carries a `weight` and its design count is
    # derived; without one each format carries an absolute `n_designs`. Both
    # at once would leave two numbers that disagree the moment either moves,
    # which is the whole failure this block exists to remove.
    weighted = [i for i, b in enumerate(binders_raw) if "weight" in b]
    counted = [i for i, b in enumerate(binders_raw) if "n_designs" in b]
    if budget is not None:
        if counted:
            raise ConfigError(
                f"{path}: binders[{counted[0]}] sets 'n_designs' while the "
                f"campaign declares a 'budget:' block. The budget derives "
                f"every design count, so an absolute count here would be a "
                f"second source of truth. Replace it with 'weight'."
            )
        if len(weighted) != len(binders_raw):
            missing = [i for i in range(len(binders_raw)) if i not in weighted]
            raise ConfigError(
                f"{path}: binders[{missing[0]}] has no 'weight'. Under a "
                f"'budget:' block every binder needs one -- it is that "
                f"format's share of the wide path's candidates."
            )
        for i in weighted:
            w = binders_raw[i]["weight"]
            if not isinstance(w, int) or isinstance(w, bool) or w < 0:
                raise ConfigError(
                    f"{path}: binders[{i}].weight must be a non-negative "
                    f"plain integer, got {w!r}"
                )
        weights = [int(b["weight"]) for b in binders_raw]
        if sum(weights) == 0:
            raise ConfigError(
                f"{path}: every binder weight is 0, so the budget would "
                f"generate nothing"
            )
        # The wide path's share is what BoltzGen generates; Mosaic's share is
        # read separately by modal/app_mosaic.py, which is the only thing that
        # dispatches it.
        design_counts = apportion(budget.share("boltzgen"), weights)
    elif weighted:
        raise ConfigError(
            f"{path}: binders[{weighted[0]}] sets 'weight' but the campaign "
            f"declares no 'budget:' block, so there is no total to take a "
            f"share of. Add a budget, or give an absolute 'n_designs'."
        )
    else:
        design_counts = [int(b.get("n_designs", 0)) for b in binders_raw]

    binders = []
    for i, b in enumerate(binders_raw):
        fmt = b["format"]
        lo_d, hi_d = FORMAT_LENGTH_DEFAULTS.get(fmt, (50, 90))
        binders.append(
            BinderSpec(
                format=fmt,
                length_min=int(b.get("length_min", lo_d)),
                length_max=int(b.get("length_max", hi_d)),
                n_designs=design_counts[i],
                secondary_structure=b.get("secondary_structure"),
                weight=int(b["weight"]) if budget is not None else None,
            )
        )
    if sum(b.n_designs for b in binders) == 0:
        raise ConfigError(
            f"{path}: the campaign generates 0 designs"
            + (
                f" -- budget.paths gives the wide path "
                f"{budget.share('boltzgen')} of {budget.total} candidates"
                if budget is not None
                else " (all binder formats have n_designs: 0)"
            )
        )

    filters = FilterSpec(**(raw.get("filters") or {}))
    diversity = DiversitySpec(**(raw.get("diversity") or {}))
    scoring = _load_scoring(path, raw.get("scoring") or {})

    n_final = int(raw.get("n_final", 50))
    if n_final < 1:
        raise ConfigError(f"{path}: n_final must be >= 1")

    floor_raw = raw.get("submission_score_floor")
    submission_score_floor: float | None = None
    if floor_raw is not None:
        try:
            submission_score_floor = float(floor_raw)
        except (TypeError, ValueError):
            raise ConfigError(
                f"{path}: submission_score_floor must be a number or absent, "
                f"got {floor_raw!r}"
            )
        # An ipSAE score is a probability-like quantity in [0, 1]; a floor
        # outside it is either a typo or a different metric, and both are
        # worth refusing loudly rather than silently selecting nothing.
        if not (0.0 <= submission_score_floor <= 1.0):
            raise ConfigError(
                f"{path}: submission_score_floor must be in [0, 1] "
                f"(it is compared against ipSAE), got {submission_score_floor}"
            )
        if submission_score_floor < filters.ipsae_min:
            raise ConfigError(
                f"{path}: submission_score_floor ({submission_score_floor}) is "
                f"below filters.ipsae_min ({filters.ipsae_min}), so it can "
                f"never remove anything the cascade did not already remove. "
                f"Either raise it above the cascade gate or omit it"
            )

    return TargetConfig(
        name=raw["name"],
        structure=structure,
        chain=str(tgt["chain"]),
        numbering=numbering,
        hotspots=[int(h) for h in hotspots],
        binders=binders,
        filters=filters,
        diversity=diversity,
        scoring=scoring,
        crop=crop,
        budget=budget,
        n_final=n_final,
        submission_score_floor=submission_score_floor,
        description=raw.get("description", ""),
        avoid=[int(a) for a in avoid],
        seed=int(raw.get("seed", 0)),
    )
