"""Mosaic on Modal: BoltzGen generation plus gradient refinement on ipSAE.

Two GPU entry points:

  generate()  mirrors Mosaic's examples/boltzgen_pipeline.py -- BoltzGen
              diffusion -> SolubleMPNN inverse folding -> Boltz-2 refold
              best-of-N -> backbone-RMSD filter. See docs/TOOL_FACTS.md
              section 3, "What Mosaic's BoltzGen pipeline actually does".

  refine()    the differentiator. BoltzGen output is only *ranked* upstream;
              `BoltzGenOutput` carries no distogram/PAE/pLDDT, so no `sp.*`
              term applies to it. Here the sequences are re-expressed as
              simplex points and optimised through Boltz-2 against a composite
              objective that contains the *differentiable* ipSAE term, so
              ipSAE_min -- the metric the 0.61 ship/no-ship threshold is
              defined on -- is maximised directly instead of merely filtered.

Nothing in this module may import jax, torch, gemmi or mosaic at module scope:
Mosaic is linux x86_64 + CUDA 12 only (TOOL_FACTS section 3) and this file has
to import, and be unit-tested, on the macOS driver host. Every heavy import
lives inside a function body. For the same reason nothing from `pipeline/` is
imported at module scope either -- the container imports this module, and the
Mosaic image has no biopython and no copy of `pipeline/`. The campaign
dataclasses are imported lazily, in the local-only helpers that need them.

Both stages shard across containers -- diffusion samples for `generate`,
refinement starts for `refine` -- up to MAX_CONCURRENT_GPUS at a time, and a
shard produces the designs the single-container run would have produced for
its positions (see generate_schedule / refine_schedule). Dispatch is detached
by default and refuses to start attached: an attached `modal run` takes every
GPU in flight down with the client, which is how a dropped local connection
destroyed ~24 minutes of paid H100 progress.

Manual run (hotspots come from the campaign YAML, so swapping in the real
residues later is a one-file edit, no code change):

    modal run modal/app_mosaic.py --config targets/pdl1.yaml --dry-run
    modal run --detach modal/app_mosaic.py --config targets/pdl1.yaml \
        --mode refine

    # resume; only the shards that did not finish are re-run
    modal run --detach modal/app_mosaic.py --config targets/pdl1.yaml \
        --mode refine --run-id 20261129T010203Z-1a2b
"""

from __future__ import annotations

import math
import re
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import modal

if TYPE_CHECKING:  # local-only; see module docstring
    from config import FilterSpec
    from validate_target import ValidationReport


app = modal.App("tessiq-mosaic")

# --- image / runtime -------------------------------------------------------

# Mosaic pins `requires-python == "3.12.*"` and `required-environments =
# linux x86_64`, and installs jax[cuda12]. A devel (not runtime) CUDA base is
# needed because jax's XLA emits PTX through ptxas at run time.
PYTHON_VERSION = "3.12"
CUDA_TAG = "nvidia/cuda:12.8.1-devel-ubuntu22.04"

MOSAIC_GIT_URL = "https://github.com/escalante-bio/mosaic.git"
# HEAD verified in docs/TOOL_FACTS.md. Pinned: Mosaic is pre-1.0 and renames
# loss terms between commits, which would silently change the objective.
MOSAIC_COMMIT = "6349d9e"
MOSAIC_REPO_DIR = "/opt/mosaic"

# `uv sync` would otherwise build /opt/mosaic/.venv, which the interpreter
# Modal actually runs never sees. Point uv at that interpreter's prefix.
MOSAIC_SYNC_CMD = (
    f"cd {MOSAIC_REPO_DIR} && "
    "UV_PROJECT_ENVIRONMENT=$(python -c 'import sys; print(sys.prefix)') "
    "uv sync --group jax-cuda --all-extras"
)

# Fail at build time, not 40 minutes into a design run, if the base image's
# python drifts off Mosaic's hard pin.
PYTHON_PIN_ASSERT_CMD = (
    "python -c \"import sys; "
    "assert sys.version_info[:2] == (3, 12), "
    "'mosaic requires python 3.12.*, image has ' + sys.version\""
)

CACHE_MOUNT = "/cache"
VOLUME_NAME = "tessiq-mosaic-cache"

IMAGE_ENV: dict[str, str] = {
    "MOSAIC_CACHE_DIR": f"{CACHE_MOUNT}/mosaic",
    "HF_HOME": f"{CACHE_MOUNT}/hf",
    # TOOL_FACTS section 2: HF_HOME and HF_HUB_CACHE are warmed separately
    # upstream, so set both rather than relying on the derived default.
    "HF_HUB_CACHE": f"{CACHE_MOUNT}/hf/hub",
    "PYTHONUNBUFFERED": "1",
}

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Kept as a constant because a modal Image records its build steps in a
# closure that only runs against the server, so this list is the only thing a
# local test can check.
IMAGE_BUILD_COMMANDS: tuple[str, ...] = (
    PYTHON_PIN_ASSERT_CMD,
    f"git clone --filter=blob:none {MOSAIC_GIT_URL} {MOSAIC_REPO_DIR}",
    f"cd {MOSAIC_REPO_DIR} && git checkout {MOSAIC_COMMIT}",
    MOSAIC_SYNC_CMD,
)

image = (
    modal.Image.from_registry(CUDA_TAG, add_python=PYTHON_VERSION)
    # wget: mosaic.models.boltzgen.load_boltzgen() shells out to it to fetch
    # BoltzGen's checkpoint files; first real run failed with
    # FileNotFoundError: 'wget' without it.
    .apt_install("git", "curl", "wget", "build-essential")
    .pip_install("uv")
    .run_commands(*IMAGE_BUILD_COMMANDS)
    .env(IMAGE_ENV)
    # Mosaic's examples are marimo notebooks that read data by relative path
    # (TOOL_FACTS section 3), and jfold resolves its moldir the same way.
    .workdir(MOSAIC_REPO_DIR)
)

GPU = "H100"  # probed: H100 80GB, driver 620.70.06 (TOOL_FACTS header)
WARM_TIMEOUT_S = 3600
DESIGN_TIMEOUT_S = 7200

# --- concurrency -----------------------------------------------------------
#
# Both stages here are loops over independent starting points -- diffusion
# samples in `generate`, seed sequences in `refine` -- so they shard across
# containers instead of running one after another in a single GPU.
#
# The limit is the workspace's GPU headroom and is enforced twice: as
# `max_containers` on both GPU functions, so the platform refuses to exceed
# it, and as the shard count, so nothing queues out of sight.
MAX_CONCURRENT_GPUS = 10
# Container start here is dominated by jax/XLA warm-up plus the Boltz-2 and
# MPNN checkpoint load, which is minutes, so shards are kept coarse.
SAMPLES_PER_SHARD = 8
STARTS_PER_SHARD = 4

# --- how many items this stage runs ----------------------------------------
#
# This is the DEEP path. A refinement start is a gradient loop through Boltz-2
# (REFINE_STEPS + SHARPEN_STEPS passes), which is an order of magnitude more
# GPU-seconds than one BoltzGen draw, and its proposer *is* BoltzGen -- so
# extra breadth here is both expensive and correlated with the wide path's.
# Its value is per-candidate quality, not coverage.
#
# So the count comes from the campaign's `budget.paths.mosaic` share when the
# campaign declares a budget (pipeline/config.py has the arithmetic), and the
# two constants below are only the fallback for a campaign that writes no
# budget block. `--num-samples` / `--n-denovo` still override either.
FALLBACK_NUM_SAMPLES = 8
FALLBACK_N_DENOVO = 4

# One JSON file per finished shard, written to the cache volume before the
# shard returns. A shard that completes is kept even if the client that
# dispatched it is gone; `--collect-only` reads them back and a resumed run
# skips them.
RUNS_SUBDIR = "runs"
POLL_INTERVAL_S = 10.0
HEARTBEAT_EVERY_S = 60.0

# `FunctionCall.get(timeout=0)` raises the *builtin* TimeoutError while a
# shard is still running, whereas modal's own TimeoutError subclasses do not
# subclass it and mean something else entirely (the result expired, or the
# shard exceeded its timeout -- both failures). See the same note in
# modal/app_boltzgen.py; the two files cannot share a module because
# `modal run <file>` mounts only that one file into the container.
OUTPUT_GONE_ERRORS: tuple[type[BaseException], ...] = (modal.exception.OutputExpiredError,)
PENDING_ERRORS: tuple[type[BaseException], ...] = (TimeoutError,)

# A transport failure on this side says nothing about the shard, which is
# still running and still billing, so polling again is the right answer --
# up to a bound, so a connection that never returns does not leave the
# dispatcher polling for ever.
#
# Listed one by one rather than as OSError: `FunctionCall.get()` re-raises the
# *remote* exception, and a remote OSError (a disk-full write, a missing file)
# would then be retried for five minutes and reported as "may still be
# running", which is the opposite of the truth. The builtin TimeoutError is
# also an OSError subclass, and "still running" stays out of this tuple only
# because `except PENDING_ERRORS` is matched first -- do not reorder them.
TRANSIENT_POLL_ERRORS: tuple[type[BaseException], ...] = (
    modal.exception.ConnectionError,
    ConnectionError,
    socket.gaierror,
)
MAX_TRANSIENT_POLLS = 30

# --- objective weights -----------------------------------------------------
#
# Every weight is a named constant with its provenance so the objective is
# auditable and tunable in one place. Mosaic losses are lower-is-better and
# compose by `scalar * term`; the scalar MUST be a python int/float and MUST
# be on the left (TOOL_FACTS section 3).

# examples/boltzgen_pipeline.py, verbatim:
#   ranking_loss = 1.0 * IPTMLoss() + 0.5 * TargetBinderIPSAE() + 0.5 * BinderTargetIPSAE()
W_RANK_IPTM = 1.0
W_RANK_TARGET_BINDER_IPSAE = 0.5
W_RANK_BINDER_TARGET_IPSAE = 0.5

# Refinement weights. ipSAE_min carries the heaviest confidence weight because
# it is the metric the deliverable ranks on and the one with a published
# threshold (TOOL_FACTS section 4: standard 0.61, stringent 0.70); iptm keeps
# the weight it has in the upstream ranking loss.
W_IPSAE_MIN = 2.0
W_IPTM = W_RANK_IPTM
# examples/boltz_notebook.py uses `2 * sp.BinderTargetContact()` and an
# unweighted `sp.WithinBinderContact()`.
W_BINDER_TARGET_CONTACT = 2.0
W_WITHIN_BINDER_CONTACT = 1.0
# No upstream precedent. Kept small: it is a shape regulariser against
# extended/tendril binders, not a design goal.
W_RADIUS_OF_GYRATION = 0.3
# examples/boltz_notebook.py uses `5.0 * InverseFoldingSequenceRecovery(...)`.
# This is what keeps the simplex optimum designable rather than adversarial.
W_SEQUENCE_RECOVERY = 5.0

REFINEMENT_WEIGHTS: dict[str, float] = {
    "ipsae_min": W_IPSAE_MIN,
    "iptm": W_IPTM,
    "binder_target_contact": W_BINDER_TARGET_CONTACT,
    "within_binder_contact": W_WITHIN_BINDER_CONTACT,
    "radius_of_gyration": W_RADIUS_OF_GYRATION,
    "sequence_recovery": W_SEQUENCE_RECOVERY,
}

# BinderTargetContact's own default (TOOL_FACTS section 3 example).
CONTACT_DISTANCE_A = 20.0
# examples/boltz_notebook.py: InverseFoldingSequenceRecovery(mpnn, temp=0.01).
MPNN_RECOVERY_TEMP = 0.01
# examples/boltzgen_pipeline.py biases Cys to -1e6 in the MPNN logits, and
# that upstream choice is why this bias is here.
#
# It is NOT justified by FilterSpec any more: `forbid_cysteine` is now False,
# because 75.5% of the designs that genuinely bound in the laboratory carry a
# cysteine (egfr_groundtruth/CASCADE_AUDIT.md). This generator-side
# suppression therefore now goes FURTHER than the filter does -- Mosaic will
# not produce a cysteine-containing design at all, so relaxing the filter
# cannot by itself widen what this generator offers. Whether to relax the bias
# too is a generator question with its own cost (Mosaic's inverse folding was
# not validated without it) and is deliberately left alone here.
MPNN_CYS_BIAS = -1e6
MPNN_SAMPLING_TEMP = 0.1

# simplex_APGM settings. stepsize = 0.1*sqrt(L) per TOOL_FACTS section 3;
# the notebook's flat 0.1 is tuned for a 75-mer, which is what sqrt(L)/sqrt(75)
# reproduces to within a factor of 1.2.
STEPSIZE_COEFFICIENT = 0.1
REFINE_STEPS = 150
SHARPEN_STEPS = 25
# `scale` sharpens the simplex projection; the notebook raises it to 1.5 for
# the final pass. Its stepsize also jumps 0.1 -> 0.5 there, but that factor on
# top of a length-scaled stepsize overshoots the simplex, so only scale moves.
SHARPEN_SCALE = 1.5
APGM_MOMENTUM = 0.0
# A seed sequence is a vertex of the simplex, where a projected gradient step
# has nowhere to go. Keep most of the mass on the seed but leave some on the
# alternatives so the first steps carry signal.
SEED_SIMPLEX_WEIGHT = 0.9

# Boltz-2 recycling during refinement. 1 is the cheap setting that still
# produces a usable distogram/PAE; raise it for a final scoring pass.
REFINE_RECYCLING_STEPS = 1

# BoltzGen generation settings, from examples/boltzgen_pipeline.py.
BOLTZGEN_RECYCLING_STEPS = 3
BOLTZGEN_SAMPLING_STEPS = 500
BOLTZGEN_STEP_SCALE = 2.0
BOLTZGEN_NOISE_SCALE = 0.88
REFOLD_NUM_SAMPLES = 5
# TOOL_FACTS section 2: the real `--refolding_rmsd_threshold` default is 2.5,
# not the 2.0 Adaptyv's skill doc claims. Section 3 step 5 filters all three
# backbone RMSDs on it.
FILTER_RMSD_A = 2.5

POSTTRAINING_REPO = "escalante-bio/boltzgen-posttraining"
POSTTRAINING_FILE = "boltzgen1_diverse_rl.eqx"

# mosaic.common.TOKENS, read out of upstream. Duplicated here so the decoder
# is testable on macOS; every GPU body asserts the two still agree, because a
# reordered alphabet would silently mistranslate every design.
MOSAIC_TOKENS = "ARNDCQEGHILKMFPSTWYV"

STRUCTURE_FORMATS = ("pdb", "cif")

_BINDING_RE = re.compile(r"^\d+(\.\.\d+)?(,\d+(\.\.\d+)?)*$")


class MosaicInputError(ValueError):
    """Raised for an input this module refuses to send to a GPU."""


@dataclass(frozen=True)
class DesignResult:
    """One design, with everything needed to score or ship it."""

    sequence: str
    origin: str
    metrics: dict[str, float] = field(default_factory=dict)
    structure_text: str = ""
    structure_format: str = "pdb"

    @property
    def structure_bytes(self) -> bytes:
        return self.structure_text.encode("utf-8")


# --- pure helpers (unit-tested on macOS) -----------------------------------


def assert_tokens_match(tokens: str | Sequence[str]) -> None:
    """Guard against upstream reordering the amino-acid alphabet."""
    joined = tokens if isinstance(tokens, str) else "".join(tokens)
    if joined != MOSAIC_TOKENS:
        raise MosaicInputError(
            f"mosaic.common.TOKENS is {joined!r} but this module decodes "
            f"against {MOSAIC_TOKENS!r}. Every sequence would be "
            f"mistranslated. Update MOSAIC_TOKENS and re-check any stored "
            f"design."
        )


def decode_sequences(array: Any, *, tokens: str = MOSAIC_TOKENS) -> Any:
    """Argmax over the last axis into one-letter sequences.

    Accepts (N, A) -> str or (B, N, A) -> list[str]. NaN is rejected rather
    than argmaxed: numpy returns index 0 for an all-NaN row, which would turn
    a diverged optimisation into a plausible-looking poly-alanine.
    """
    import numpy as np

    a = np.asarray(array)
    if a.ndim not in (2, 3):
        raise MosaicInputError(
            f"expected a (N, {len(tokens)}) or (B, N, {len(tokens)}) array, "
            f"got shape {a.shape}"
        )
    if a.shape[-1] != len(tokens):
        raise MosaicInputError(
            f"last axis is {a.shape[-1]} but the alphabet has {len(tokens)} "
            f"tokens (shape {a.shape}); the array is probably transposed"
        )
    if not np.isfinite(a).all():
        raise MosaicInputError(
            "array contains NaN/inf; the optimisation diverged and argmax "
            "would silently return token 0 for those positions"
        )
    idx = np.asarray(a).argmax(-1)
    if idx.ndim == 1:
        return "".join(tokens[int(i)] for i in idx)
    return ["".join(tokens[int(i)] for i in row) for row in idx]


def tokens_to_sequence(indices: Any, *, tokens: str = MOSAIC_TOKENS) -> str:
    """Map already-chosen integer token indices to a one-letter sequence.

    `mosaic.losses.protein_mpnn.inverse_fold` runs its own Gumbel-argmax
    jacobi decoding internally and returns a 1D array of indices, not a
    one-hot/logit array -- `examples/boltzgen_pipeline.py`'s own
    `tokens_to_str` does exactly this direct lookup. Calling
    `decode_sequences` on that return (which argmaxes a last axis of size
    `len(tokens)`) is the wrong function: on a 1D integer array it instead
    argmaxed over positions, corrupting the result.
    """
    import numpy as np

    arr = np.asarray(indices)
    if arr.ndim != 1:
        raise MosaicInputError(f"expected a 1D array of token indices, got shape {arr.shape}")
    bad = sorted({int(i) for i in arr if not (0 <= int(i) < len(tokens))})
    if bad:
        raise MosaicInputError(
            f"token index out of range for a {len(tokens)}-letter alphabet: {bad}"
        )
    return "".join(tokens[int(i)] for i in arr)


def binder_length_from_features(features: Any) -> int:
    """Count tokens belonging to the binder actually being designed.

    `design_mask` is the same per-token "this token is part of the designed
    entity" signal `CoordsToToken.__init__` uses to pick design atoms
    (TOOL_FACTS section 3). `output.backbone_coordinates.shape[0]` spans the
    WHOLE diffused complex (binder + target), not just the binder -- checked
    directly on an H100: a 20-residue binder against a 1-residue dummy
    target read back as 21 from backbone_coordinates, corrupting every
    length-dependent term downstream (mpnn_bias shape, inverse_fold's own
    jacobi decoding length, the three backbone-RMSD comparisons).
    """
    import numpy as np

    mask = np.asarray(features["design_mask"])
    if mask.ndim == 2:
        mask = mask[0]
    n = int(mask.astype(bool).sum())
    if n < 1:
        raise MosaicInputError(f"design_mask has no designed tokens (shape {mask.shape})")
    return n


def encode_sequence(sequence: str, *, tokens: str = MOSAIC_TOKENS) -> Any:
    """One-hot encode a sequence against `tokens`, rejecting anything else."""
    import numpy as np

    if not sequence:
        raise MosaicInputError("empty sequence")
    bad = sorted({c for c in sequence if c not in tokens})
    if bad:
        raise MosaicInputError(
            f"sequence contains {bad} which are not in the Mosaic alphabet "
            f"{tokens!r} (lowercase and X are not accepted): {sequence!r}"
        )
    out = np.zeros((len(sequence), len(tokens)), dtype=np.float32)
    for i, c in enumerate(sequence):
        out[i, tokens.index(c)] = 1.0
    return out


def seed_simplex(
    sequence: str,
    *,
    tokens: str = MOSAIC_TOKENS,
    weight: float = SEED_SIMPLEX_WEIGHT,
) -> Any:
    """Turn a seed sequence into an interior simplex point.

    See SEED_SIMPLEX_WEIGHT: a pure one-hot start is a vertex with no gradient
    room under the projected step.
    """
    if not 0.0 < weight <= 1.0:
        raise MosaicInputError(f"seed weight must be in (0, 1], got {weight}")
    onehot = encode_sequence(sequence, tokens=tokens)
    n_tokens = len(tokens)
    return onehot * weight + (1.0 - weight) / n_tokens


def epitope_idx_from_boltzgen_indices(indices: Iterable[int]) -> list[int]:
    """1-based BoltzGen selection indices -> 0-based Mosaic `epitope_idx`.

    Two different conventions for the same residues (TOOL_FACTS sections 2 and
    3). Index 0 is invalid in BoltzGen, so it is a sure sign the caller already
    converted and would be off by one twice.
    """
    out: list[int] = []
    seen: set[int] = set()
    for i in indices:
        if isinstance(i, bool) or not isinstance(i, int):
            raise MosaicInputError(
                f"epitope indices must be plain ints, got {i!r} "
                f"({type(i).__name__})"
            )
        if i < 1:
            raise MosaicInputError(
                f"BoltzGen residue index {i} is invalid: indices are 1-based "
                f"and 0 is an error upstream. Pass the BoltzGen index, not an "
                f"already-0-based Mosaic index."
            )
        if i in seen:
            raise MosaicInputError(f"duplicate epitope index {i}")
        seen.add(i)
        out.append(i - 1)
    if not out:
        raise MosaicInputError("empty epitope selection")
    return sorted(out)


def epitope_idx_from_report(report: ValidationReport) -> list[int]:
    """Take the 0-based Mosaic indices straight off a ValidationReport.

    `pipeline/validate_target.py` already does author <-> BoltzGen <-> Mosaic
    conversion from observed coordinates; re-deriving it here is how the two
    drift apart.
    """
    if not report.ok:
        raise MosaicInputError(
            "target validation failed, refusing to design against it:\n  "
            + "\n  ".join(report.errors)
        )
    idx = list(report.mosaic_epitope_idx)
    if not idx:
        raise MosaicInputError("validation report carries no epitope indices")
    if any(i < 0 for i in idx):
        raise MosaicInputError(f"negative Mosaic epitope index in {idx}")
    return sorted(idx)


def refinement_weights(**overrides: float) -> dict[str, float]:
    """The auditable loss-weight table, with validated overrides.

    Mosaic's `LossTerm.__rmul__` returns NotImplemented for anything that is
    not a python int/float, which surfaces much later as an unrelated
    TypeError, so the types are checked here. numpy/jax scalars are the usual
    offenders: np.float32 is not a float, and np.float64 only passes
    isinstance by accident of subclassing.
    """
    weights = dict(REFINEMENT_WEIGHTS)
    unknown = sorted(set(overrides) - set(weights))
    if unknown:
        raise MosaicInputError(
            f"unknown loss weight(s) {unknown}; valid keys are "
            f"{sorted(weights)}"
        )
    for key, value in overrides.items():
        if type(value) not in (int, float):
            raise MosaicInputError(
                f"weight {key}={value!r} is {type(value).__name__}; Mosaic "
                f"requires a plain python int or float on the left of a loss "
                f"term"
            )
        if value < 0:
            raise MosaicInputError(
                f"weight {key}={value} is negative. Mosaic losses are "
                f"lower-is-better, so a negative weight optimises against the "
                f"term."
            )
        weights[key] = float(value)
    return weights


def build_ranking_objective(sp: Any) -> Any:
    """The upstream ranking loss, used to pick the best refold of N.

    examples/boltzgen_pipeline.py, unchanged -- it decides which refold is
    kept, so it is deliberately not retuned here.
    """
    return (
        W_RANK_IPTM * sp.IPTMLoss()
        + W_RANK_TARGET_BINDER_IPSAE * sp.TargetBinderIPSAE()
        + W_RANK_BINDER_TARGET_IPSAE * sp.BinderTargetIPSAE()
    )


def build_refinement_objective(
    sp: Any,
    *,
    epitope_idx: Sequence[int],
    weights: dict[str, float] | None = None,
    sequence_recovery: Any,
    target_radius: float,
    directional_ipsae: bool = False,
) -> Any:
    """Compose the refinement objective.

    `sp` is `mosaic.losses.structure_prediction`, passed in so this stays
    importable and testable without jax. `sequence_recovery` is a constructed
    InverseFoldingSequenceRecovery (it needs a loaded MPNN, hence not built
    here).

    Zero-weight terms are dropped rather than multiplied by 0.0: Boltz-2 would
    still pay for their gradients.
    """
    w = dict(REFINEMENT_WEIGHTS) if weights is None else weights
    missing = sorted(set(REFINEMENT_WEIGHTS) - set(w))
    if missing:
        raise MosaicInputError(f"loss weight table is missing {missing}")
    idx = [int(i) for i in epitope_idx]
    if not idx:
        raise MosaicInputError("refinement needs a non-empty epitope_idx")
    if any(i < 0 for i in idx):
        raise MosaicInputError(
            f"epitope_idx must be 0-based into the target token block, got "
            f"{idx}"
        )
    if target_radius <= 0:
        raise MosaicInputError(f"target_radius must be > 0, got {target_radius}")

    terms: list[tuple[float, Any]] = []
    if directional_ipsae:
        # Same quantity, split by direction; halved so the total ipSAE
        # pressure matches the IPSAE_min form.
        half = w["ipsae_min"] / 2.0
        terms.append((half, sp.BinderTargetIPSAE()))
        terms.append((half, sp.TargetBinderIPSAE()))
    else:
        terms.append((w["ipsae_min"], sp.IPSAE_min()))
    terms.append((w["iptm"], sp.IPTMLoss()))
    terms.append(
        (
            w["binder_target_contact"],
            sp.BinderTargetContact(
                epitope_idx=idx,
                paratope_idx=None,
                contact_distance=CONTACT_DISTANCE_A,
            ),
        )
    )
    terms.append((w["within_binder_contact"], sp.WithinBinderContact()))
    terms.append(
        (
            w["radius_of_gyration"],
            sp.DistogramRadiusOfGyration(target_radius=float(target_radius)),
        )
    )
    terms.append((w["sequence_recovery"], sequence_recovery))

    total = None
    for weight, term in terms:
        if weight == 0:
            continue
        scaled = float(weight) * term  # scalar on the LEFT; see TOOL_FACTS 3
        total = scaled if total is None else total + scaled
    if total is None:
        raise MosaicInputError("every loss weight is zero; nothing to optimise")
    return total


def stage_stepsize(binder_length: int) -> float:
    """simplex_APGM stepsize: 0.1 * sqrt(L) (TOOL_FACTS section 3)."""
    if not isinstance(binder_length, int) or isinstance(binder_length, bool):
        raise MosaicInputError(
            f"binder_length must be an int, got {binder_length!r}"
        )
    if binder_length < 1:
        raise MosaicInputError(f"binder_length must be >= 1, got {binder_length}")
    return float(STEPSIZE_COEFFICIENT * math.sqrt(binder_length))


def expected_radius_of_gyration(binder_length: int) -> float:
    """Rg of a compact globular protein, Angstrom.

    Rg ~= 2.2 * N^0.38 (Dima & Thirumalai 2004 scaling for folded proteins).
    Used as the target for the radius-of-gyration term so the penalty is
    two-sided instead of rewarding collapse.
    """
    if not isinstance(binder_length, int) or isinstance(binder_length, bool):
        raise MosaicInputError(
            f"binder_length must be an int, got {binder_length!r}"
        )
    if binder_length < 1:
        raise MosaicInputError(f"binder_length must be >= 1, got {binder_length}")
    return float(2.2 * binder_length**0.38)


def refold_rmsd_cutoff(filters: FilterSpec | None = None) -> float:
    """Backbone-RMSD cutoff for the refold filter."""
    if filters is None:
        return FILTER_RMSD_A
    value = float(filters.scrmsd)
    if value <= 0:
        raise MosaicInputError(f"FilterSpec.scrmsd must be > 0, got {value}")
    return value


def parse_binding_selector(binding: str) -> list[int]:
    """Validate BoltzGen range syntax and return every bound it names.

    Grammar per TOOL_FACTS section 2: `13`, `5..7` (inclusive), comma
    separated. The open forms (`..5`, `55..`) are legal upstream but are
    rejected here: an unbounded epitope is never what a hotspot list meant.
    """
    if not isinstance(binding, str) or not _BINDING_RE.match(binding):
        raise MosaicInputError(
            f"binding selector {binding!r} is not BoltzGen range syntax "
            f"(e.g. '39,96,105..107')"
        )
    bounds: list[int] = []
    for token in binding.split(","):
        parts = [int(p) for p in token.split("..")]
        if len(parts) == 2 and parts[1] < parts[0]:
            raise MosaicInputError(
                f"binding range {token!r} is reversed; ranges are inclusive "
                f"low..high"
            )
        bounds.extend(parts)
    return bounds


def ca_from_backbone(coords: Any) -> Any:
    """CA coordinates out of a BoltzGen backbone array.

    `BoltzGenOutput.backbone_coordinates` is (N, 4, 3) in N/CA/C/O order, the
    same layout `mosaic.losses.protein_mpnn.load_chain` returns. Shapes are
    checked rather than assumed, because silently RMSD-ing N against CA would
    just look like a worse model.
    """
    import numpy as np

    a = np.asarray(coords)
    if a.ndim == 2 and a.shape[-1] == 3:
        return a
    if a.ndim == 3 and a.shape[-1] == 3 and a.shape[1] >= 2:
        return a[:, 1]
    raise MosaicInputError(
        f"expected backbone coordinates of shape (N, 3) or (N, >=2, 3), got "
        f"{a.shape}"
    )


def ca_coordinates(structure: Any, *, chain_index: int = 0, limit: int | None = None) -> Any:
    """CA coordinates of one chain of a gemmi Structure.

    Taken off the written structure rather than out of Boltz-2's internal
    coordinate tensor: `pred.st` is the one representation whose layout is
    documented, and it is also what gets shipped, so an RMSD computed here
    describes the file the reviewer will open.
    """
    import numpy as np

    model = structure[0]
    chain = model[chain_index]
    out: list[list[float]] = []
    for residue in chain:
        for atom in residue:
            if atom.name == "CA":
                pos = atom.pos
                out.append([pos.x, pos.y, pos.z])
                break
        if limit is not None and len(out) >= limit:
            break
    if not out:
        raise MosaicInputError(
            f"chain {chain_index} of the predicted structure has no CA atoms"
        )
    if limit is not None and len(out) < limit:
        raise MosaicInputError(
            f"chain {chain_index} has {len(out)} CA atoms, expected {limit}"
        )
    return np.asarray(out, dtype=float)


def boltzgen_yaml(
    *,
    target_path: str | Path,
    chain_id: str,
    binding: str,
    length_min: int,
    length_max: int,
    binder_id: str = "B",
) -> str:
    """Emit a BoltzGen spec for one binder against one target chain.

    Grammar per TOOL_FACTS section 2 (unknown keys raise upstream). `binding`
    is expected verbatim from `ValidationReport.boltzgen_binding`, which is
    already 1-based into the stored polymer sequence -- NOT author numbering.
    """
    path = Path(target_path)
    if any(c in str(path) for c in '"\\\n'):
        # The YAML is assembled as text, so a path that needs escaping would
        # silently produce a spec pointing somewhere else.
        raise MosaicInputError(f"target_path contains an unquotable character: {path}")
    if not path.is_absolute():
        # Paths in the YAML resolve relative to the YAML file, and we pass a
        # yaml *string*, so a relative path would resolve against the image
        # workdir instead of the written input.
        raise MosaicInputError(
            f"target_path must be absolute, got {path}; a relative path in a "
            f"yaml_string resolves against {MOSAIC_REPO_DIR}"
        )
    if len(chain_id) != 1 or not chain_id.isalnum():
        raise MosaicInputError(
            f"chain_id must be a single alphanumeric character, got "
            f"{chain_id!r} (ipsae.py and the PDB format are one-char only)"
        )
    if len(binder_id) != 1 or not binder_id.isalnum():
        raise MosaicInputError(f"binder_id must be one character, got {binder_id!r}")
    if binder_id == chain_id:
        raise MosaicInputError(
            f"binder_id {binder_id!r} collides with the target chain id"
        )
    for name, value in (("length_min", length_min), ("length_max", length_max)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise MosaicInputError(f"{name} must be an int >= 1, got {value!r}")
    if length_max < length_min:
        raise MosaicInputError(
            f"length_max {length_max} < length_min {length_min}"
        )
    for bound in parse_binding_selector(binding):
        if bound < 1:
            raise MosaicInputError(
                f"binding selector {binding!r} contains index {bound}; "
                f"BoltzGen selections are 1-based and 0 is an error"
            )

    sequence = str(length_min) if length_min == length_max else f"{length_min}..{length_max}"
    return (
        "entities:\n"
        "  - protein:\n"
        f"      id: {binder_id}\n"
        f"      sequence: {sequence}\n"
        "  - file:\n"
        f'      path: "{path}"\n'
        "      include:\n"
        f"        - chain: {{id: {chain_id}}}\n"
        "      binding_types:\n"
        "        - chain:\n"
        f"            id: {chain_id}\n"
        f"            binding: {binding}\n"
        # Must be INSIDE the file entity. schema.py:1926 reads it as
        # file.get("structure_groups", None); because the key is also on
        # BoltzGen's global whitelist, a top-level copy raises no error and is
        # silently ignored (TOOL_FACTS section 2). pipeline/specgen.py nests it
        # the same way.
        '      structure_groups: "all"\n'
    )


def materialize_inputs(files: dict[str, bytes], dest: str | Path) -> dict[str, Path]:
    """Write caller-supplied structure bytes into `dest`, flat and sanitised.

    The names come over the wire from the driver host, so they are treated as
    untrusted: no separators, no traversal, no absolute paths.
    """
    base = Path(dest)
    base.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, blob in files.items():
        if not name or name in (".", ".."):
            raise MosaicInputError(f"invalid input filename {name!r}")
        if "/" in name or "\\" in name or Path(name).is_absolute():
            raise MosaicInputError(
                f"input filename {name!r} must be a bare filename, not a path"
            )
        if not isinstance(blob, (bytes, bytearray)):
            raise MosaicInputError(
                f"input {name!r} must be bytes, got {type(blob).__name__}"
            )
        path = base / name
        path.write_bytes(bytes(blob))
        out[name] = path.resolve()
    if not out:
        raise MosaicInputError("no input files supplied")
    return out


def serialize_structure(structure: Any, fmt: str = "pdb") -> str:
    """gemmi Structure -> PDB or mmCIF text."""
    if fmt not in STRUCTURE_FORMATS:
        raise MosaicInputError(
            f"structure_format must be one of {list(STRUCTURE_FORMATS)}, got "
            f"{fmt!r}"
        )
    if fmt == "pdb":
        writer = getattr(structure, "make_pdb_string", None)
        if writer is None:
            raise MosaicInputError(
                f"{type(structure).__name__} has no make_pdb_string(); "
                f"expected a gemmi.Structure"
            )
        return writer()
    doc = getattr(structure, "make_mmcif_document", None)
    if doc is None:
        raise MosaicInputError(
            f"{type(structure).__name__} has no make_mmcif_document(); "
            f"expected a gemmi.Structure"
        )
    return doc().as_string()


def scalar_metrics(aux: Any, *, prefix: str = "") -> dict[str, float]:
    """Flatten a Mosaic aux dict to JSON-safe floats.

    Non-scalars (per-residue PAE rows, trajectories) are dropped: they belong
    in the npz sidecar, not in a metrics row.
    """
    if aux is None:
        return {}
    if not isinstance(aux, dict):
        raise MosaicInputError(
            f"expected a loss aux dict, got {type(aux).__name__}"
        )
    out: dict[str, float] = {}
    for key, value in aux.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[f"{prefix}{key}"] = float(value)
            continue
        if getattr(value, "ndim", None) == 0:
            out[f"{prefix}{key}"] = float(value)
    return out


def normalize_loss_output(result: Any) -> tuple[float, dict[str, float]]:
    """Mosaic losses return (value, aux); accept a bare scalar too.

    `aux` comes back as a LIST of per-sample dicts, not one dict, when
    `build_loss`'s `num_samples > 1` reduces the scalar `value` across
    samples (e.g. `reduction=jnp.min` for best-of-N, TOOL_FACTS section 3)
    -- checked directly on an H100. There is no single principled way to
    reduce an arbitrary diagnostics dict the same way `value` was reduced,
    so each sample's aux is kept separately upstream; averaged here into one
    dict, since these are provenance diagnostics, not filtering inputs.
    """
    if isinstance(result, tuple):
        if len(result) != 2:
            raise MosaicInputError(
                f"expected (value, aux) from the loss, got a {len(result)}-tuple"
            )
        value, aux = result
        if isinstance(aux, (list, tuple)):
            merged: dict[str, list[float]] = {}
            for item in aux:
                for k, v in scalar_metrics(item).items():
                    merged.setdefault(k, []).append(v)
            aux = {k: sum(vals) / len(vals) for k, vals in merged.items()}
        return float(value), scalar_metrics(aux)
    if isinstance(result, (int, float)) or getattr(result, "ndim", None) == 0:
        return float(result), {}
    raise MosaicInputError(
        f"cannot read a scalar loss out of {type(result).__name__}"
    )


def _run_diffusion(sample_fn: Any, denoise: Any, sampler: Any, atom_mask: Any, key: Any) -> Any:
    """Single seam onto `jfold.sampling.sample`.

    Isolated, and the assumed argument order was wrong on first real run: the
    real signature (checked directly on an H100 against jfold 0.3.2) is
    `sample(denoise, atom_mask, settings, *, key)` -- atom_mask before the
    sampler settings, not after. The previous order silently handed the
    `settings` parameter an `atom_mask` array, which failed on
    `settings.num_steps` the moment diffusion actually ran. If upstream
    renames an argument again, this is the only line to fix.
    """
    return sample_fn(denoise, atom_mask, sampler, key=key)


def group_by_length(sequences: Sequence[str]) -> dict[int, list[str]]:
    """Group seeds by length.

    Boltz-2 features are built for one binder length, so mixed-length seeds
    need one feature set each rather than silently truncating.
    """
    groups: dict[int, list[str]] = {}
    for seq in sequences:
        if not isinstance(seq, str) or not seq:
            raise MosaicInputError(f"seed sequence {seq!r} is not a non-empty string")
        groups.setdefault(len(seq), []).append(seq)
    return dict(sorted(groups.items()))


# --- sharding (pure; what decides the wall-clock) --------------------------


@dataclass(frozen=True)
class MosaicShard:
    """One container's slice of a stage.

    `item_indices` are positions in the *unsharded* run: sample i of
    `generate`, start i of `refine`. They are indices rather than data
    because that is what makes the split free of consequence -- see
    generate_schedule/refine_schedule, where a shard derives exactly the keys
    the whole run would have used for those positions.
    """

    mode: str
    index: int
    n_shards: int
    item_indices: tuple[int, ...]

    @property
    def shard_id(self) -> str:
        return f"{self.mode}-{self.index:02d}of{self.n_shards:02d}"

    @property
    def n_items(self) -> int:
        return len(self.item_indices)


def index_shards(n_items: int, n_shards: int) -> list[tuple[int, ...]]:
    """Split `range(n_items)` into `n_shards` contiguous, balanced blocks.

    Every index appears exactly once: the shards together do the whole job,
    which is the only reason this is safe to do at all.
    """
    if n_items < 1:
        raise MosaicInputError(f"nothing to shard: n_items={n_items}")
    if n_shards < 1:
        raise MosaicInputError(f"n_shards must be >= 1, got {n_shards}")
    if n_shards > n_items:
        raise MosaicInputError(
            f"cannot split {n_items} item(s) across {n_shards} shards; an "
            f"empty shard is a GPU that costs money and designs nothing"
        )
    base, extra = divmod(n_items, n_shards)
    out: list[tuple[int, ...]] = []
    start = 0
    for i in range(n_shards):
        size = base + (1 if i < extra else 0)
        out.append(tuple(range(start, start + size)))
        start += size
    return out


def plan_mosaic_shards(
    mode: str,
    n_items: int,
    *,
    items_per_shard: int,
    max_shards: int = MAX_CONCURRENT_GPUS,
    shards: int = 0,
) -> list[MosaicShard]:
    """Plan a stage's shards. `shards=1` reproduces the single-container run."""
    if mode not in ("generate", "refine"):
        raise MosaicInputError(f"unknown mode {mode!r}")
    if shards:
        n_shards = min(shards, n_items)
    else:
        n_shards = max(1, min(max_shards, n_items, -(-n_items // items_per_shard)))
    return [
        MosaicShard(mode=mode, index=i, n_shards=n_shards, item_indices=block)
        for i, block in enumerate(index_shards(n_items, n_shards))
    ]


def generate_schedule(
    num_samples: int,
    sample_key: Any,
    split: Any,
    mine: Sequence[int] | None = None,
) -> list[tuple[int, Any]]:
    """The (index, key) pairs `generate` samples, for a shard or the whole run.

    `num_samples` is always the *total* for the campaign, never the shard's
    share: `jax.random.split(key, n)` depends on n, so a shard that split the
    key its own way would diffuse from different noise and produce different
    designs. Splitting the full stream and taking a slice of it means a
    sharded run samples exactly what the unsharded run would have sampled.
    """
    if num_samples < 1:
        raise MosaicInputError(f"num_samples must be >= 1, got {num_samples}")
    indices = list(range(num_samples)) if mine is None else [int(i) for i in mine]
    bad = [i for i in indices if not 0 <= i < num_samples]
    if bad:
        raise MosaicInputError(
            f"sample indices {bad} are outside the run's 0..{num_samples - 1}"
        )
    keys = split(sample_key, num_samples)
    return [(i, keys[i]) for i in indices]


@dataclass(frozen=True)
class RefineStart:
    """One refinement start, with the keys the unsharded run would give it."""

    index: int
    length: int
    origin: str
    x0: Any
    feature_key: Any
    opt_key: Any
    sharpen_key: Any
    score_key: Any


def refine_schedule(
    starts: Mapping[int, Sequence[tuple[str, Any]]],
    key: Any,
    split: Any,
    mine: Sequence[int] | None = None,
) -> list[RefineStart]:
    """Walk every refinement start in order, returning only this shard's.

    `refine`'s keys are a chain -- each start splits the key the previous one
    left behind -- so a shard cannot simply start from its own slice. It
    replays the whole chain and executes only its own positions: splitting a
    key is free, and the result is that a shard's designs are bit-for-bit the
    designs the unsharded run would have produced for those positions.

    The iteration order (length groups ascending, starts within a group in
    input order) is the unsharded order, and `index` is the position in it.
    """
    wanted = None if mine is None else {int(i) for i in mine}
    out: list[RefineStart] = []
    global_index = 0
    for length, bucket in sorted(starts.items()):
        key, feature_key = split(key)
        for origin, x0 in bucket:
            key, opt_key, sharpen_key, score_key = split(key, 4)
            if wanted is None or global_index in wanted:
                out.append(
                    RefineStart(
                        index=global_index,
                        length=length,
                        origin=origin,
                        x0=x0,
                        feature_key=feature_key,
                        opt_key=opt_key,
                        sharpen_key=sharpen_key,
                        score_key=score_key,
                    )
                )
            global_index += 1
    if wanted is not None:
        missing = sorted(wanted - {r.index for r in out})
        if missing:
            raise MosaicInputError(
                f"start indices {missing} do not exist in a run with "
                f"{global_index} start(s); the shard plan and the inputs "
                f"disagree"
            )
    return out


# --- detachment ------------------------------------------------------------


def detached_from_argv(argv: Sequence[str] | None = None) -> bool:
    """True when this process was started as `modal run --detach`.

    Duplicated from modal/app_boltzgen.py rather than imported: `modal run
    <file>` mounts only that file into the container, so a shared helper
    module would not exist remotely.
    """
    args = list(sys.argv if argv is None else argv)
    for arg in args[1:]:
        if arg.endswith(".py") or "::" in arg:
            break
        if arg in ("-d", "--detach"):
            return True
    return False


def require_detached(allow_attached: bool = False, argv: Sequence[str] | None = None) -> bool:
    """Refuse to start GPU work that a local network blip could kill."""
    detached = detached_from_argv(argv)
    if detached or allow_attached:
        return detached
    raise SystemExit(
        "[FAIL] refusing to dispatch from an attached client.\n"
        "  An attached `modal run` stops the App when this process dies, so a\n"
        "  dropped connection kills every GPU in flight and throws away the\n"
        "  work already paid for. Run it detached:\n"
        "\n"
        "      make mosaic             # already detached\n"
        "      modal run --detach modal/app_mosaic.py --config <yaml>\n"
        "\n"
        "  --allow-attached overrides this for a deliberate short foreground run."
    )


def new_run_id() -> str:
    """A sortable, collision-resistant id for one dispatch."""
    import random
    import time

    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{random.randrange(16**4):04x}"


def safe_store_id(value: str, *, field: str) -> str:
    """Validate a run/shard id before it becomes a path on the volume."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value
    ):
        raise MosaicInputError(
            f"{field} {value!r} must be 1-128 characters of [A-Za-z0-9._-] and "
            f"start alphanumeric; it is used as a filename on the cache volume"
        )
    return value


# --- the run store ---------------------------------------------------------


def results_to_json(results: Sequence[DesignResult]) -> str:
    """Serialise a shard's designs for the run store, structures included."""
    import json

    return json.dumps(
        [
            {
                "sequence": r.sequence,
                "origin": r.origin,
                "metrics": dict(r.metrics),
                "structure_text": r.structure_text,
                "structure_format": r.structure_format,
            }
            for r in results
        ],
        indent=2,
    )


def results_from_json(text: str) -> list[DesignResult]:
    import json

    data = json.loads(text)
    if not isinstance(data, list):
        raise MosaicInputError("run store record is not a list of designs")
    return [
        DesignResult(
            sequence=str(d["sequence"]),
            origin=str(d.get("origin", "")),
            metrics={str(k): float(v) for k, v in (d.get("metrics") or {}).items()},
            structure_text=str(d.get("structure_text", "")),
            structure_format=str(d.get("structure_format", "pdb")),
        )
        for d in data
    ]


def shard_record_path(run_id: str, shard_id: str, root: str | Path = CACHE_MOUNT) -> Path:
    return (
        Path(root)
        / RUNS_SUBDIR
        / safe_store_id(run_id, field="run_id")
        / f"{safe_store_id(shard_id, field='shard_id')}.json"
    )


def persist_shard_results(
    results: Sequence[DesignResult],
    run_id: str,
    shard_id: str,
    *,
    root: str | Path = CACHE_MOUNT,
    commit: Any = None,
) -> str:
    """Write a finished shard to the run store, atomically.

    The record is written to `.part` and renamed, so the presence of
    `<shard_id>.json` means "this shard finished" and never "this shard was
    half uploaded when the container died".
    """
    path = shard_record_path(run_id, shard_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(results_to_json(results))
    tmp.replace(path)
    if commit is not None:
        commit()
    elif root == CACHE_MOUNT:
        volume.commit()
    print(f"shard {shard_id} persisted to {path} ({len(results)} design(s))")
    return path.as_posix()


# --- GPU functions ---------------------------------------------------------


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE_MOUNT: volume},
    timeout=WARM_TIMEOUT_S,
)
def warm_weights(include_boltzgen: bool = True) -> dict[str, Any]:
    """Instantiate the models once so the volume holds every checkpoint.

    Boltz-2, SolubleMPNN and BoltzGen all fetch on first construction; doing
    it inside a design run means paying ~45 GB of download on a GPU that is
    otherwise idle, and racing it across parallel containers.
    """
    import jax

    from mosaic.common import TOKENS
    from mosaic.models.boltz2 import Boltz2
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol

    assert_tokens_match(TOKENS)

    report: dict[str, Any] = {"devices": [str(d) for d in jax.devices()]}
    Boltz2()
    report["boltz2"] = "ok"
    load_mpnn_sol()
    report["mpnn_sol"] = "ok"

    if include_boltzgen:
        from mosaic.models.boltzgen import load_boltzgen

        load_boltzgen()
        report["boltzgen"] = "ok"
        report["posttraining_rl"] = str(_download_posttraining_weights())

    volume.commit()
    report["cache_mount"] = CACHE_MOUNT
    return report


def _download_posttraining_weights() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(POSTTRAINING_REPO, POSTTRAINING_FILE))


def _load_boltzgen(use_posttraining_rl: bool) -> Any:
    """Load BoltzGen, optionally overlaying the RL'd post-training weights.

    `load_boltzgen(checkpoint_dir=...)` only knows the hardcoded filenames
    `boltzgen1_diverse.ckpt` / `boltzgen1_adherence.ckpt`, so the
    post-training file cannot be passed to it. It is an equinox serialisation
    of the same pytree, which is why it is layered on with
    tree_deserialise_leaves instead.
    """
    import equinox as eqx

    from mosaic.models.boltzgen import load_boltzgen

    model = load_boltzgen()
    if not use_posttraining_rl:
        return model
    return eqx.tree_deserialise_leaves(_download_posttraining_weights(), like=model)


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE_MOUNT: volume},
    timeout=DESIGN_TIMEOUT_S,
    max_containers=MAX_CONCURRENT_GPUS,
)
def generate(
    *,
    target_files: dict[str, bytes],
    target_structure_name: str,
    target_sequence: str,
    chain_id: str,
    binding: str,
    length_min: int,
    length_max: int,
    num_samples: int = 8,
    use_posttraining_rl: bool = True,
    num_sampling_steps: int = BOLTZGEN_SAMPLING_STEPS,
    mpnn_temp: float = MPNN_SAMPLING_TEMP,
    filter_rmsd: float = FILTER_RMSD_A,
    structure_format: str = "pdb",
    seed: int = 0,
    num_samples_total: int = 0,
    sample_indices: list[int] | None = None,
    run_id: str = "",
    shard_id: str = "",
) -> list[DesignResult]:
    """BoltzGen generator path (TOOL_FACTS section 3, steps 1-5).

    Returns only designs whose three backbone RMSDs are below `filter_rmsd`;
    the rejected ones are counted in the log, not returned, because every
    downstream stage would have to re-filter them.

    `sample_indices` runs only those samples of a `num_samples_total`-sample
    run, which is how the stage shards across containers. The keys come from
    splitting the full stream, so sample i is the same design whether it was
    produced by one container or by five -- see generate_schedule.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    import mosaic.losses.structure_prediction as sp
    from jfold.sampling import sample as sample_boltzgen
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import inverse_fold
    from mosaic.models.boltz2 import Boltz2
    from mosaic.models.boltzgen import (
        BoltzGenOutput,
        CoordsToToken,
        boltzgen_denoiser,
        boltzgen_sampler,
        boltzgen_trunk,
        load_features_and_structure_writer,
    )
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol
    from mosaic.structure_prediction import TargetChain
    from mosaic.util import calculate_rmsd

    assert_tokens_match(TOKENS)
    if structure_format not in STRUCTURE_FORMATS:
        raise MosaicInputError(f"unknown structure_format {structure_format!r}")
    if num_samples < 1:
        raise MosaicInputError(f"num_samples must be >= 1, got {num_samples}")

    paths = materialize_inputs(target_files, "/tmp/tessiq_inputs")
    if target_structure_name not in paths:
        raise MosaicInputError(
            f"target_structure_name {target_structure_name!r} is not among the "
            f"uploaded files {sorted(paths)}"
        )
    spec = boltzgen_yaml(
        target_path=paths[target_structure_name],
        chain_id=chain_id,
        binding=binding,
        length_min=length_min,
        length_max=length_max,
    )

    features, _writer = load_features_and_structure_writer(yaml_string=spec)
    # Fixed for every sample in this call: one spec execution realises one
    # binder length from the requested range, and `features`/the diffusion
    # trunk below are built once from it.
    binder_length = binder_length_from_features(features)
    boltzgen = _load_boltzgen(use_posttraining_rl)
    boltz2 = Boltz2()
    mpnn = load_mpnn_sol()
    coords2token = CoordsToToken(features)

    key = jax.random.key(seed)
    trunk_key, sample_key = jax.random.split(key)
    trunk = boltzgen_trunk(
        boltzgen,
        features,
        recycling_steps=BOLTZGEN_RECYCLING_STEPS,
        key=trunk_key,
        deterministic=True,
    )

    ranking_loss = build_ranking_objective(sp)
    denoise, atom_mask = boltzgen_denoiser(boltzgen, features, *trunk)
    sampler = boltzgen_sampler(
        boltzgen.structure_module,
        num_sampling_steps,
        step_scale=jnp.array(BOLTZGEN_STEP_SCALE),
        noise_scale=jnp.array(BOLTZGEN_NOISE_SCALE),
    )

    schedule = generate_schedule(
        num_samples_total or num_samples, sample_key, jax.random.split, sample_indices
    )
    print(
        f"[generate] shard {shard_id or '<unsharded>'}: samples "
        f"{[i for i, _ in schedule]} of {num_samples_total or num_samples}"
    )

    results: list[DesignResult] = []
    n_rejected = 0
    for i, subkey in schedule:
        diffusion_key, mpnn_key, refold_key, alone_key = jax.random.split(subkey, 4)
        # jfold.sampling.sample returns Float[Array, "A 3"] -- no leading
        # batch axis. BoltzGenOutput's properties (full_sequence,
        # backbone_coordinates, structure_coordinates) all index `self.sample
        # [0]` expecting one, so the raw result must be batched with [None]
        # first; examples/boltzgen_pipeline.py confirms this exact pattern.
        # Without it, `self.sample[0]` was a single atom's (3,) vector, and
        # the crash surfaced three calls downstream in inverse_fold() as a
        # reshape-size mismatch, not here.
        sample = _run_diffusion(sample_boltzgen, denoise, sampler, atom_mask, diffusion_key)[None]
        output = BoltzGenOutput(
            sample=sample, features=features, coords2token=coords2token
        )
        # Cys biased out of the MPNN logits exactly as upstream does. This is
        # now STRICTER than the downstream filter, which permits paired
        # cysteines -- see MPNN_CYS_BIAS.
        mpnn_bias = (
            jnp.zeros((binder_length, len(TOKENS)))
            .at[:, TOKENS.index("C")]
            .set(MPNN_CYS_BIAS)
        )
        mpnn_sequence = inverse_fold(
            mpnn,
            binder_length,
            output,
            mpnn_temp,
            mpnn_key,
            bias=mpnn_bias,
        )
        sequence = tokens_to_sequence(mpnn_sequence, tokens=TOKENS)

        onehot = jnp.asarray(encode_sequence(sequence, tokens=TOKENS))
        complex_features = boltz2.binder_features(
            binder_length=binder_length,
            chains=[TargetChain(target_sequence, use_msa=False)],
            key=refold_key,
        )
        # Best-of-N refold under the upstream ranking loss (step 3).
        # build_loss defaults to reduction=jnp.mean (TOOL_FACTS section 3), and
        # Mosaic losses are lower-is-better, so "best of 5" is jnp.min. Leaving
        # the default would rank on the *mean* of the five refolds, which is a
        # different and strictly weaker criterion than the one upstream uses.
        complex_loss = boltz2.build_loss(
            loss=ranking_loss,
            features=complex_features,
            recycling_steps=REFINE_RECYCLING_STEPS,
            num_samples=REFOLD_NUM_SAMPLES,
            reduction=jnp.min,
        )
        ranking_value, metrics = normalize_loss_output(
            complex_loss(onehot, key=refold_key)
        )
        complex_pred = boltz2.predict(
            PSSM=onehot, features=complex_features, key=refold_key
        )
        # Step 4: the binder alone, to catch sequences that only fold when the
        # target holds them in place.
        alone_features = boltz2.binder_features(
            binder_length=binder_length, chains=[], key=alone_key
        )
        alone_pred = boltz2.predict(
            PSSM=onehot, features=alone_features, key=alone_key
        )

        # Step 5: the three backbone RMSDs. The binder is always the first
        # chain at token offset 0 (TOOL_FACTS section 3), so chain 0 of the
        # refolded complex is the binder. `output.backbone_coordinates`
        # spans the WHOLE complex, same as the binder_length bug above, so
        # it must be sliced to the binder before comparing against
        # complex_ca/alone_ca, which are already limited to binder_length.
        design_ca = ca_from_backbone(output.backbone_coordinates)[:binder_length]
        complex_ca = ca_coordinates(complex_pred.st, chain_index=0, limit=binder_length)
        alone_ca = ca_coordinates(alone_pred.st, chain_index=0, limit=binder_length)
        rmsds = {
            "bb_rmsd": float(calculate_rmsd(design_ca, complex_ca)),
            "bb_rmsd_binder_alone": float(calculate_rmsd(design_ca, alone_ca)),
            "bb_rmsd_complex_vs_alone": float(calculate_rmsd(complex_ca, alone_ca)),
        }
        metrics.update(rmsds)
        metrics["ranking_loss"] = ranking_value
        metrics["iptm"] = float(getattr(complex_pred, "iptm", float("nan")))
        metrics["binder_length"] = float(binder_length)
        # The index in the whole run, not in this shard: it is what makes a
        # design traceable back to the sample that produced it.
        metrics["sample_index"] = float(i)

        if max(rmsds.values()) >= filter_rmsd:
            n_rejected += 1
            print(
                f"[generate] design {i} rejected: backbone RMSDs {rmsds} "
                f"not all < {filter_rmsd}"
            )
            continue

        results.append(
            DesignResult(
                sequence=sequence,
                origin="boltzgen",
                metrics=metrics,
                structure_text=serialize_structure(complex_pred.st, structure_format),
                structure_format=structure_format,
            )
        )

    print(
        f"[generate] {len(results)} kept / {n_rejected} rejected of "
        f"{len(schedule)} sampled"
    )
    if run_id and shard_id:
        persist_shard_results(results, run_id, shard_id)
    return results


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE_MOUNT: volume},
    timeout=DESIGN_TIMEOUT_S,
    max_containers=MAX_CONCURRENT_GPUS,
)
def refine(
    *,
    target_sequence: str,
    epitope_idx: list[int],
    seed_sequences: list[str] | None = None,
    binder_length: int | None = None,
    n_denovo: int = 0,
    n_steps: int = REFINE_STEPS,
    sharpen_steps: int = SHARPEN_STEPS,
    weight_overrides: dict[str, float] | None = None,
    directional_ipsae: bool = False,
    recycling_steps: int = REFINE_RECYCLING_STEPS,
    structure_format: str = "pdb",
    seed: int = 0,
    start_indices: list[int] | None = None,
    run_id: str = "",
    shard_id: str = "",
) -> list[DesignResult]:
    """Gradient-refine sequences against the differentiable ipSAE objective.

    `seed_sequences` refines existing designs (BoltzGen output, or anything
    else); `binder_length` + `n_denovo` starts from random logits instead.
    Both may be given.

    `start_indices` refines only those starts of the whole run, which is how
    the stage shards across containers. Every shard is given every seed and
    replays the whole key chain, executing only its own positions, so a
    sharded run produces the same designs as a single container would --
    see refine_schedule.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    import mosaic.losses.structure_prediction as sp
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery
    from mosaic.models.boltz2 import Boltz2
    from mosaic.optimizers import simplex_APGM
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol
    from mosaic.structure_prediction import TargetChain

    assert_tokens_match(TOKENS)
    if structure_format not in STRUCTURE_FORMATS:
        raise MosaicInputError(f"unknown structure_format {structure_format!r}")
    seeds = list(seed_sequences or [])
    if not seeds and n_denovo < 1:
        raise MosaicInputError(
            "nothing to refine: pass seed_sequences, or binder_length with "
            "n_denovo >= 1"
        )
    if n_denovo > 0 and not binder_length:
        raise MosaicInputError(
            f"n_denovo={n_denovo} needs binder_length; de-novo starts have no "
            f"sequence to take a length from"
        )
    if not target_sequence:
        raise MosaicInputError("target_sequence is empty")
    weights = refinement_weights(**(weight_overrides or {}))
    idx = [int(i) for i in epitope_idx]

    boltz2 = Boltz2()
    mpnn = load_mpnn_sol()
    key = jax.random.key(seed)

    # One feature set per distinct binder length (see group_by_length).
    starts: dict[int, list[tuple[str, Any]]] = {}
    for length, group in group_by_length(seeds).items():
        starts[length] = [
            ("refine:seed", jnp.asarray(seed_simplex(s, tokens=TOKENS))) for s in group
        ]
    if n_denovo > 0:
        length = int(binder_length)  # validated above
        key, denovo_key = jax.random.split(key)
        bucket = starts.setdefault(length, [])
        for subkey in jax.random.split(denovo_key, n_denovo):
            # Same initialisation as examples/boltz_notebook.py.
            bucket.append(
                (
                    "refine:denovo",
                    jax.nn.softmax(
                        0.5 * jax.random.gumbel(key=subkey, shape=(length, len(TOKENS)))
                    ),
                )
            )

    schedule = refine_schedule(starts, key, jax.random.split, start_indices)
    print(
        f"[refine] shard {shard_id or '<unsharded>'}: starts "
        f"{[s.index for s in schedule]}"
    )

    # One feature set / loss per binder length, built the first time a start
    # of that length is actually executed. The keys are the ones refine_schedule
    # handed out, so a shard that skips a length group still consumed that
    # group's key and the next group gets the key it would have got anyway.
    built: dict[int, tuple[Any, Any, float]] = {}

    results: list[DesignResult] = []
    for start in schedule:
        length = start.length
        if length not in built:
            features = boltz2.binder_features(
                binder_length=length,
                chains=[TargetChain(target_sequence, use_msa=False)],
                key=start.feature_key,
            )
            objective = build_refinement_objective(
                sp,
                epitope_idx=idx,
                weights=weights,
                sequence_recovery=InverseFoldingSequenceRecovery(
                    mpnn, temp=jnp.array(MPNN_RECOVERY_TEMP)
                ),
                target_radius=expected_radius_of_gyration(length),
                directional_ipsae=directional_ipsae,
            )
            # sp.* terms are not callable by an optimizer until build_loss
            # wraps them with the model and its features (TOOL_FACTS 3).
            built[length] = (
                features,
                boltz2.build_loss(
                    loss=objective, features=features, recycling_steps=recycling_steps
                ),
                stage_stepsize(length),
            )
        features, loss, stepsize = built[length]

        _, pssm = simplex_APGM(
            loss_function=loss,
            x=start.x0,
            n_steps=n_steps,
            stepsize=stepsize,
            momentum=APGM_MOMENTUM,
            key=start.opt_key,
        )
        # Same unpacking as the main pass: simplex_APGM returns the
        # iterate second, which is why `x=pssm` above is the second
        # element. Taking the first element here would hand
        # decode_sequences the optimiser's bookkeeping, not a PSSM.
        if sharpen_steps >= 1:
            _, sharper = simplex_APGM(
                loss_function=loss,
                x=pssm,
                n_steps=sharpen_steps,
                stepsize=stepsize,
                scale=SHARPEN_SCALE,
                momentum=APGM_MOMENTUM,
                key=start.sharpen_key,
            )
        else:
            sharper = pssm
        sequence = decode_sequences(np.asarray(sharper), tokens=TOKENS)
        # Score the discrete sequence, not the simplex point: the PSSM
        # optimum routinely scores better than anything orderable as DNA.
        onehot = jnp.asarray(encode_sequence(sequence, tokens=TOKENS))
        value, metrics = normalize_loss_output(loss(onehot, key=start.score_key))
        pred = boltz2.predict(PSSM=onehot, features=features, key=start.score_key)
        metrics["objective"] = value
        metrics["iptm"] = float(getattr(pred, "iptm", float("nan")))
        metrics["binder_length"] = float(length)
        metrics["stepsize"] = stepsize
        metrics["start_index"] = float(start.index)
        results.append(
            DesignResult(
                sequence=sequence,
                origin=start.origin,
                metrics=metrics,
                structure_text=serialize_structure(pred.st, structure_format),
                structure_format=structure_format,
            )
        )
        print(
            f"[refine] start {start.index} {start.origin} L={length} "
            f"objective={value:.4f} {sequence}"
        )

    if run_id and shard_id:
        persist_shard_results(results, run_id, shard_id)
    return results


# --- local driver ----------------------------------------------------------


def _load_campaign(config_path: str) -> tuple[Any, Any]:
    """Load + validate a campaign YAML, reusing the pipeline modules.

    Imported here rather than at module scope: the Mosaic image has neither
    biopython nor a copy of pipeline/.
    """
    pipeline_dir = Path(__file__).resolve().parent.parent / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import load_config
    from validate_target import validate

    cfg = load_config(config_path)
    report = validate(cfg)
    return cfg, report


def _write_results(results: Sequence[DesignResult], out_dir: Path) -> list[dict[str, Any]]:
    """Write a shard's designs into `out_dir`, replacing what was there.

    Replacing, not adding to: a shard can be run a second time (deliberately,
    with --only-shards) and the second attempt may keep fewer designs than the
    first. metrics.json is rewritten wholesale either way, so a structure file
    left behind by the earlier attempt would sit in the directory with nothing
    referring to it -- a design that looks shipped and is not in any table.
    """
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in (*out_dir.glob("*.pdb"), *out_dir.glob("*.cif")):
        stale.unlink(missing_ok=True)
    (out_dir / "metrics.json").unlink(missing_ok=True)
    rows = []
    for i, r in enumerate(results):
        name = f"{i:04d}_{r.origin.replace(':', '_')}"
        structure = out_dir / f"{name}.{r.structure_format}"
        structure.write_bytes(r.structure_bytes)
        rows.append(
            {
                "name": name,
                "sequence": r.sequence,
                "origin": r.origin,
                "structure": str(structure),
                "structure_format": r.structure_format,
                **r.metrics,
            }
        )
    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {len(rows)} design(s) to {out_dir}")
    return rows


def _candidates_from_rows(
    rows: Sequence[dict[str, Any]], binder_format: str, mode: str
) -> list[dict[str, Any]]:
    """Build `DesignRecord`-shaped candidate dicts from `_write_results` rows.

    `generator` is `mosaic` for the BoltzGen-diffusion generate() path and
    `mosaic_refined` for the gradient-refined refine() path. Only
    `ranking_loss` (generate) / `objective` (refine) -- Mosaic's own
    self-score -- is carried, as `design_model_score`; `structure_path` is
    relative to the campaign directory.
    """
    generator = "mosaic_refined" if mode == "refine" else "mosaic"
    out: list[dict[str, Any]] = []
    for row in rows:
        score = row.get("ranking_loss", row.get("objective"))
        # _write_results numbers names per shard (0000_, 0001_, ...), so across
        # a sharded run the bare name collides and append_candidates (which
        # dedupes on design_id) would silently keep only the first shard's
        # designs. Merged rows carry shard_id; namespace by it so every start
        # survives. Bare rows (single-shard tests) keep the historical id.
        shard_id = row.get("shard_id", "")
        name = f"{shard_id}_{row['name']}" if shard_id else row["name"]
        rec: dict[str, Any] = {
            "design_id": f"mosaic_{mode}_{binder_format}_{name}",
            "sequence": row["sequence"],
            "binder_format": binder_format,
            "generator": generator,
            "structure_path": (
                f"mosaic/{mode}/{binder_format}/{name}.{row['structure_format']}"
            ),
        }
        if score is not None:
            rec["design_model_score"] = float(score)
        out.append(rec)
    return out


def write_merged_metrics(stage_dir: Path, shard_dirs: Mapping[str, Path]) -> list[dict[str, Any]]:
    """One metrics.json over every shard of a stage.

    Derived, never authoritative: each shard's own directory keeps exactly
    what a single-container run would have written, structures included.
    Designs are ordered by their index in the unsharded run where they have
    one, so the merged table reads the same whatever the shard layout was.
    """
    import json

    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for shard_id, directory in sorted(shard_dirs.items()):
        path = Path(directory) / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"{shard_id}: no metrics.json at {path}")
        for row in json.loads(path.read_text()):
            rows.append({"shard_id": shard_id, **row})
    rows.sort(
        key=lambda r: (
            r.get("start_index", r.get("sample_index", 0.0)),
            r["shard_id"],
            r["name"],
        )
    )
    (stage_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"merged {len(shard_dirs)} shard(s) into {stage_dir}: {len(rows)} design(s)")
    return rows


# --- the dispatch window ---------------------------------------------------
#
# This mirrors run_shards() in modal/app_boltzgen.py deliberately rather than
# sharing it: `modal run <file>` mounts only the entrypoint file into the
# container, so a shared helper module would exist locally and be missing
# remotely -- a failure that only shows up on a paid GPU.


@dataclass
class MosaicShardState:
    """One shard's outcome, named so a single failure is actionable."""

    shard: MosaicShard
    status: str = "pending"
    call_id: str = ""
    error: str = ""
    n_designs: int = 0

    @property
    def shard_id(self) -> str:
        return self.shard.shard_id

    def record(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "mode": self.shard.mode,
            "index": self.shard.index,
            "n_shards": self.shard.n_shards,
            "item_indices": list(self.shard.item_indices),
            "status": self.status,
            "call_id": self.call_id,
            "error": self.error,
            "n_designs": self.n_designs,
        }


def run_mosaic_shards(
    shards: Sequence[MosaicShard],
    *,
    spawn: Any,
    persist: Any,
    max_concurrency: int = MAX_CONCURRENT_GPUS,
    poll_interval_s: float = POLL_INTERVAL_S,
    heartbeat_s: float = HEARTBEAT_EVERY_S,
    echo: Any = print,
    sleep: Any = None,
    now: Any = None,
    states_out: list[MosaicShardState] | None = None,
) -> list[MosaicShardState]:
    """Run every shard, at most `max_concurrency` at a time.

    One shard's failure is one shard's failure: it is recorded and the others
    are left to finish, because cancelling them would throw away GPU time
    that has already been spent. Each shard is handed to `persist` the moment
    it lands rather than at the end, so an interrupted run keeps what finished.
    """
    import time

    sleep = time.sleep if sleep is None else sleep
    now = time.monotonic if now is None else now
    if max_concurrency < 1:
        raise MosaicInputError(f"max_concurrency must be >= 1, got {max_concurrency}")

    states = {s.shard_id: MosaicShardState(shard=s) for s in shards}
    if states_out is not None:
        states_out.extend(states[s.shard_id] for s in shards)
    queue = list(shards)
    inflight: dict[str, Any] = {}
    transient: dict[str, int] = {}
    started_at: dict[str, float] = {}
    last_heartbeat = now()

    while queue or inflight:
        while queue and len(inflight) < max_concurrency:
            shard = queue.pop(0)
            state = states[shard.shard_id]
            try:
                call = spawn(shard)
            except Exception as exc:  # noqa: BLE001 -- one shard, not the run
                state.status = "failed"
                state.error = f"spawn: {type(exc).__name__}: {exc}"
                echo(f"[{shard.shard_id}] FAILED to dispatch: {state.error}")
                continue
            state.status = "running"
            state.call_id = str(getattr(call, "object_id", "") or "")
            inflight[shard.shard_id] = call
            started_at[shard.shard_id] = now()
            echo(
                f"[{shard.shard_id}] dispatched to {GPU}: "
                f"{shard.n_items} item(s) {list(shard.item_indices)} "
                f"call={state.call_id or '<none>'}"
            )

        progressed = False
        for shard_id, call in list(inflight.items()):
            state = states[shard_id]
            try:
                results = call.get(timeout=0)
            except OUTPUT_GONE_ERRORS as exc:
                inflight.pop(shard_id, None)
                progressed = True
                state.status = "failed"
                state.error = (
                    f"{type(exc).__name__}: {exc} -- the result is no longer "
                    f"retrievable; this shard's designs may still be in the "
                    f"run store on volume {VOLUME_NAME}, see --collect-only"
                )
                echo(f"[{shard_id}] FAILED: {state.error}")
                continue
            except PENDING_ERRORS:
                continue
            except TRANSIENT_POLL_ERRORS as exc:
                transient[shard_id] = transient.get(shard_id, 0) + 1
                if transient[shard_id] < MAX_TRANSIENT_POLLS:
                    echo(
                        f"[{shard_id}] poll failed ({type(exc).__name__}: {exc}); "
                        f"retrying ({transient[shard_id]}/{MAX_TRANSIENT_POLLS})"
                    )
                    continue
                inflight.pop(shard_id, None)
                progressed = True
                state.status = "failed"
                state.error = (
                    f"{type(exc).__name__}: {exc} -- the poll failed "
                    f"{transient[shard_id]} times in a row. The shard may still "
                    f"be running; a resume reuses it if it finished rather than "
                    f"paying for it twice"
                )
                echo(f"[{shard_id}] FAILED: {state.error}")
                continue
            except Exception as exc:  # noqa: BLE001 -- one shard, not the run
                inflight.pop(shard_id, None)
                progressed = True
                state.status = "failed"
                state.error = f"{type(exc).__name__}: {exc}"
                echo(f"[{shard_id}] FAILED: {state.error}")
                continue

            inflight.pop(shard_id, None)
            transient.pop(shard_id, None)
            progressed = True
            state.n_designs = len(results or [])
            # Marked done before `persist` runs: the shard is finished and its
            # designs are already in the run store, and `persist` only makes
            # the local copy. A manifest written from inside that callback
            # would otherwise call this shard "running".
            state.status = "done"
            try:
                persist(state.shard, results)
            except Exception as exc:  # noqa: BLE001
                state.status = "failed"
                state.error = f"persist: {type(exc).__name__}: {exc}"
                echo(f"[{shard_id}] FINISHED but could not be written: {state.error}")
                continue
            done = sum(1 for s in states.values() if s.status in ("done", "reused"))
            echo(
                f"[{shard_id}] done: {state.n_designs} design(s) kept "
                f"({done}/{len(states)} shards complete, {len(inflight)} running, "
                f"{len(queue)} waiting)"
            )

        if inflight and not progressed:
            if now() - last_heartbeat >= heartbeat_s:
                last_heartbeat = now()
                oldest = max((now() - started_at[s] for s in inflight), default=0.0)
                echo(
                    f"... {len(inflight)} shard(s) running, {len(queue)} waiting, "
                    f"longest {oldest / 60:.1f} min: {sorted(inflight)}"
                )
            sleep(poll_interval_s)

    return [states[s.shard_id] for s in shards]


def completed_shard_records(
    run_id: str, *, vol: Any = None, echo: Any = print
) -> dict[str, str]:
    """shard_id -> volume path, for every shard the run store says finished.

    The record is renamed into place, so its presence means the shard
    finished and not that it was half uploaded.
    """
    safe_store_id(run_id, field="run_id")
    target = volume if vol is None else vol
    prefix = f"{RUNS_SUBDIR}/{run_id}"
    out: dict[str, str] = {}
    try:
        entries = target.listdir(prefix, recursive=True)
    except Exception as exc:  # noqa: BLE001 -- a missing run is not an error
        echo(f"note: run store has nothing for {run_id} yet ({type(exc).__name__}: {exc})")
        return out
    for entry in entries:
        path = str(getattr(entry, "path", entry))
        name = path.rsplit("/", 1)[-1]
        if name.endswith(".json") and not name.endswith(".json.part"):
            out[name[: -len(".json")]] = path
    return out


def read_shard_record(path: str, *, vol: Any = None) -> list[DesignResult]:
    target = volume if vol is None else vol
    blob = b"".join(target.read_file(path))
    return results_from_json(blob.decode("utf-8"))


def dispatch(
    config: str,
    mode: str = "refine",
    binder_length: int = 0,
    n_denovo: int = 0,
    num_samples: int = 0,
    seed_fasta: str = "",
    out: str = "out",
    warm: bool = False,
    shards: int = 0,
    max_concurrency: int = MAX_CONCURRENT_GPUS,
    run_id: str = "",
    only_shards: str = "",
    allow_attached: bool = False,
    collect_only: bool = False,
    dry_run: bool = False,
    binder_format: str = "",
) -> None:
    """Run one stage by hand against a campaign YAML.

        modal run modal/app_mosaic.py --config targets/pdl1.yaml --dry-run
        modal run --detach modal/app_mosaic.py --config targets/pdl1.yaml \\
            --mode generate
        modal run --detach modal/app_mosaic.py --config targets/pdl1.yaml \\
            --mode refine --seed-fasta out/boltzgen/best.fasta
        modal run --detach modal/app_mosaic.py --config targets/pdl1.yaml --warm

    --detach is not optional: dispatch refuses to start from an attached
    client, because an attached client takes every GPU in flight down with it.
    --dry-run validates and prints the plan without dispatching, and needs no
    detachment because it spends nothing.

    The stage is split across containers -- diffusion samples for `generate`,
    refinement starts for `refine` -- up to --max-concurrency GPUs at once,
    and every shard produces the designs the single-container run would have
    produced for its positions (generate_schedule / refine_schedule).

    Dispatch is detached by default, so a dropped local connection no longer
    kills the GPUs. Each shard writes its designs to the run store before
    returning them, so --run-id resumes a run and re-runs only what did not
    finish, and --collect-only just fetches what is already there.

    The hotspots are read from the YAML and converted by validate_target, so
    dropping in the real residues later needs no code change.

    One call to dispatch() runs one binder format: `--binder-format` picks
    which of the campaign's cfg.binders to use for `--mode generate` (default
    cfg.binders[0]); `--mode refine` keeps a single binder_length per call,
    or seeds of whatever lengths were supplied, so it ignores --binder-format.
    `main()` below is what actually covers every configured format in one
    `modal run` -- it calls this once per format, each under its own
    out/<campaign>/<mode>/<format>/ subtree so their shards never collide.
    """
    import time

    cfg, report = _load_campaign(config)
    if not report.ok:
        for err in report.errors:
            print(f"  x {err}")
        raise SystemExit(
            f"target validation failed for {config}; refusing to spend GPU time"
        )
    epitope_idx = epitope_idx_from_report(report)
    print(
        f"target {cfg.name} chain {cfg.chain}: "
        f"{len(report.sequence)} aa, epitope_idx={epitope_idx} "
        f"(BoltzGen binding: {report.boltzgen_binding})"
    )

    if mode not in ("generate", "refine"):
        raise SystemExit(f"unknown mode {mode!r}; expected 'generate' or 'refine'")

    spec = cfg.binders[0]
    if binder_format:
        try:
            spec = next(s for s in cfg.binders if s.format == binder_format)
        except StopIteration:
            raise SystemExit(
                f"[FAIL] no binder format {binder_format!r} in {config}; have "
                f"{[s.format for s in cfg.binders]}"
            )

    target_structure = (
        Path(report.structure_used) if report.structure_used else cfg.structure
    )
    if report.crop is not None:
        print(
            f"target is CROPPED to author "
            f"{report.crop['author_range_cropped'][0]}-"
            f"{report.crop['author_range_cropped'][1]} "
            f"({report.crop['n_residues_cropped']}/"
            f"{report.crop['n_residues_full']} residues); shipping "
            f"{target_structure.name}"
        )

    # out/<campaign>/<mode>/ -- "refine"/"generate" never collide with
    # app_boltzgen.py's own out/<campaign>/boltzgen/<run_id>/ tree, while
    # candidates.jsonl sits one level up, shared, at
    # out/<campaign>/candidates.jsonl where app_score.py reads it.
    # Only suffixed with the format when one was named explicitly, so the
    # path stays unsuffixed for every caller that (like every dispatch()
    # call site before --binder-format existed) never names one, and so
    # main()'s per-format loop below gives each format its own shard
    # namespace without the two colliding.
    stage_dir = Path(out) / cfg.name / mode
    if binder_format:
        stage_dir = stage_dir / binder_format
    shard_root = stage_dir / "shards"

    if collect_only:
        if not run_id:
            raise SystemExit(
                "[FAIL] --collect-only needs --run-id; it is printed when a run "
                f"is dispatched and recorded in {stage_dir / 'manifest.json'}"
            )
        records = completed_shard_records(run_id)
        if not records:
            raise SystemExit(
                f"[FAIL] the run store on volume {VOLUME_NAME} has no finished "
                f"shard for run {run_id}."
            )
        print(f"run {run_id}: {len(records)} finished shard(s) in the run store")
        dirs: dict[str, Path] = {}
        for shard_id, path in sorted(records.items()):
            try:
                _write_results(read_shard_record(path), shard_root / shard_id)
            except Exception as exc:  # noqa: BLE001 -- one shard, not the run
                print(f"[{shard_id}] could not be collected: {type(exc).__name__}: {exc}")
                continue
            dirs[shard_id] = shard_root / shard_id
        if dirs:
            rows = write_merged_metrics(stage_dir, dirs)
            _append_candidates(out, cfg.name, rows, spec.format, mode)
        return

    # --- what the stage is made of, and how it is split -------------------
    seeds: list[str] = []
    if mode == "refine" and seed_fasta:
        # pipeline/qc.py already joins wrapped FASTA records and falls back
        # to one-sequence-per-line. Reading the file line-by-line here
        # instead would split every wrapped record into fragments and
        # refine each fragment as its own (shorter) binder.
        # sys.path was extended by _load_campaign above.
        from qc import read_sequences

        try:
            seeds = [s.upper() for s in read_sequences(Path(seed_fasta))]
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read seeds from {seed_fasta}: {exc}")

    length = binder_length or cfg.binders[0].length_max

    # This stage's size: the campaign's deep-path share unless a flag says
    # otherwise. See FALLBACK_* above for why the deep path takes the small
    # share, and pipeline/config.py for how the share is derived.
    budget = getattr(cfg, "budget", None)
    deep_share = budget.share("mosaic") if budget is not None else 0
    if budget is not None:
        print(
            f"{budget.explain()}\n"
            f"  deep path (this dispatch): {deep_share} item(s)"
        )

    if mode == "generate":
        num_samples = num_samples or deep_share or FALLBACK_NUM_SAMPLES
        denovo = 0
        n_items = num_samples
        items_per_shard = SAMPLES_PER_SHARD
    else:
        if seeds:
            # Narrow and deep: refine the wide path's best `deep_share`
            # sequences rather than all of them. A seed file holds every
            # candidate BoltzGen kept, and refining all of them would make
            # the deep path as wide as the wide one at many times the cost.
            denovo = n_denovo
            if deep_share and len(seeds) > deep_share:
                print(
                    f"budget: refining the first {deep_share} of "
                    f"{len(seeds)} seed sequence(s) from {seed_fasta}"
                )
                seeds = seeds[:deep_share]
        else:
            denovo = n_denovo or deep_share or FALLBACK_N_DENOVO
        n_items = len(seeds) + denovo
        items_per_shard = STARTS_PER_SHARD
    if n_items < 1:
        raise SystemExit(
            f"[FAIL] nothing to run: mode={mode} has no items "
            f"(seeds={len(seeds)}, n_denovo={denovo}, num_samples={num_samples})"
        )

    try:
        plan = plan_mosaic_shards(
            mode,
            n_items,
            items_per_shard=items_per_shard,
            max_shards=max_concurrency,
            shards=shards,
        )
    except MosaicInputError as exc:
        raise SystemExit(f"[FAIL] {exc}")

    # `selected` is what may be dispatched; `plan` stays whole. Narrowing the
    # plan itself would drop the run's other shards from the manifest and from
    # the merged table, rewriting it with a fraction of the stage.
    selected = {s.shard_id for s in plan}
    if only_shards:
        wanted = {s.strip() for s in re.split(r"[,\s]+", only_shards) if s.strip()}
        unknown = sorted(wanted - selected)
        if unknown:
            raise SystemExit(
                f"[FAIL] --only-shards names shard(s) this plan does not "
                f"contain: {unknown}. The plan is {sorted(selected)}."
            )
        selected = wanted
        if run_id:
            print(
                f"\n--only-shards: dispatching {sorted(selected)}. The rest of "
                f"run {run_id} comes from the run store where it finished, so "
                f"the merged table still describes the whole stage."
            )
        else:
            print(
                "\nNOTE: --only-shards without --run-id starts a new run, so "
                "nothing else exists to merge with and the merged table will "
                "describe only the selected shard(s). To re-run part of an "
                "existing run and keep the rest, pass that run's --run-id too."
            )

    print(
        f"\n{mode}: {n_items} item(s) across {len(plan)} shard(s), "
        f"{max_concurrency} at a time"
    )
    for shard in plan:
        mark = "" if shard.shard_id in selected else "   (not selected)"
        print(f"  {shard.shard_id:<20} items={list(shard.item_indices)}{mark}")

    if dry_run:
        print("\n--dry-run: validated and planned, nothing dispatched.")
        return

    detached = require_detached(allow_attached)
    if not detached:
        print(
            "\nWARNING: running attached (--allow-attached). If this client "
            "dies, every GPU in flight dies with it."
        )

    # After the detachment check, not before: --warm bills a GPU, and the one
    # thing worse than refusing a run is refusing it after paying for it.
    if warm:
        print(warm_weights.remote())

    resuming = bool(run_id)
    run_id = safe_store_id(run_id or new_run_id(), field="run_id")
    existing = completed_shard_records(run_id) if resuming else {}
    if resuming:
        print(
            f"resuming run {run_id}: {len(existing)} shard(s) already in the "
            f"run store"
        )

    print(f"\nrun id   {run_id}")
    if app.app_id:
        # The run outlives this terminal, so say how to watch it from another.
        print(f"watch    modal app logs {app.app_id}")
        print(f"         https://modal.com/id/{app.app_id}")
    print(
        f"resume   modal run --detach modal/app_mosaic.py --config {config} "
        f"--mode {mode} --run-id {run_id}"
    )
    print(
        f"collect  modal run modal/app_mosaic.py --config {config} "
        f"--mode {mode} --run-id {run_id} --collect-only"
    )
    print()

    # report.structure_used, not cfg.structure: when the campaign declares a
    # crop, the cropped derivative is what validation measured its indices
    # against, so it is what Mosaic must see. Read once and shipped to every
    # shard.
    target_files = (
        {target_structure.name: target_structure.read_bytes()}
        if mode == "generate"
        else {}
    )

    def _spawn(shard: MosaicShard) -> Any:
        if mode == "generate":
            return generate.spawn(
                target_files=target_files,
                target_structure_name=target_structure.name,
                target_sequence=report.sequence,
                chain_id=cfg.chain,
                binding=report.boltzgen_binding,
                length_min=spec.length_min,
                length_max=spec.length_max,
                num_samples=shard.n_items,
                num_samples_total=n_items,
                sample_indices=list(shard.item_indices),
                filter_rmsd=refold_rmsd_cutoff(cfg.filters),
                seed=cfg.seed,
                run_id=run_id,
                shard_id=shard.shard_id,
            )
        return refine.spawn(
            target_sequence=report.sequence,
            epitope_idx=epitope_idx,
            # Every shard gets every seed: the key chain is replayed in full
            # and only this shard's positions are executed, which is what
            # makes a sharded refinement produce the same designs.
            seed_sequences=seeds,
            binder_length=length,
            n_denovo=denovo,
            start_indices=list(shard.item_indices),
            seed=cfg.seed,
            run_id=run_id,
            shard_id=shard.shard_id,
        )

    states: list[MosaicShardState] = []
    started = time.monotonic()

    def _write_manifest() -> None:
        import json

        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "campaign": cfg.name,
                    "config": config,
                    "mode": mode,
                    "app_name": app.name,
                    "app_id": str(app.app_id or ""),
                    "detached": detached,
                    "gpu": GPU,
                    "max_concurrency": max_concurrency,
                    "cache_volume": VOLUME_NAME,
                    "n_items": n_items,
                    "wall_clock_s": round(time.monotonic() - started, 1),
                    "shards": [s.record() for s in states],
                },
                indent=2,
            )
        )

    def _persist_one(shard: MosaicShard, results: Sequence[DesignResult]) -> None:
        _write_results(list(results), shard_root / shard.shard_id)
        _write_manifest()

    # A shard named on --only-shards is re-run even if the run store already
    # has it: naming it is how that is asked for. Everything else that
    # finished is reused whether or not this invocation selected it, so the
    # merged table below still covers the whole stage.
    pending_ids = {
        s.shard_id
        for s in plan
        if s.shard_id in selected and (bool(only_shards) or s.shard_id not in existing)
    }
    for shard in plan:
        if shard.shard_id in pending_ids:
            continue
        if shard.shard_id not in existing:
            # Neither selected nor already finished: never run.
            states.append(MosaicShardState(shard=shard, status="skipped"))
            continue
        state = MosaicShardState(shard=shard, status="reused")
        try:
            designs = read_shard_record(existing[shard.shard_id])
            state.n_designs = len(designs)
            _write_results(designs, shard_root / shard.shard_id)
        except Exception as exc:  # noqa: BLE001
            state.status = "failed"
            state.error = f"collect: {type(exc).__name__}: {exc}"
        states.append(state)

    run_mosaic_shards(
        [s for s in plan if s.shard_id in pending_ids],
        spawn=_spawn,
        persist=_persist_one,
        max_concurrency=max_concurrency,
        states_out=states,
    )
    order = {s.shard_id: i for i, s in enumerate(plan)}
    states.sort(key=lambda s: order.get(s.shard_id, 0))
    _write_manifest()

    dirs = {
        s.shard_id: shard_root / s.shard_id
        for s in states
        if s.status in ("done", "reused")
    }
    if dirs:
        rows = write_merged_metrics(stage_dir, dirs)
        _append_candidates(out, cfg.name, rows, spec.format, mode)

    kept = sum(s.n_designs for s in states if s.status in ("done", "reused"))
    print(
        f"\n{mode}: {kept} design(s) from "
        f"{len(dirs)}/{len(states)} shard(s) in "
        f"{(time.monotonic() - started) / 60:.1f} min"
    )
    skipped = [s for s in states if s.status == "skipped"]
    if skipped:
        print(
            f"{len(skipped)} shard(s) were neither selected nor already "
            f"finished, so they have never run and are NOT in the merged "
            f"table: {', '.join(s.shard_id for s in skipped)}"
        )
    failed = [s for s in states if s.status == "failed"]
    if failed:
        raise SystemExit(
            f"\n[FAIL] {len(failed)}/{len(states)} shard(s) failed:\n"
            + "\n".join(f"  {s.shard_id}: {s.error}" for s in failed)
            + f"\nEverything that finished is kept under {shard_root} and in "
            f"the run store on volume {VOLUME_NAME}. Re-run only the missing "
            f"shards with:\n"
            f"    modal run --detach modal/app_mosaic.py --config {config} "
            f"--mode {mode} --run-id {run_id}"
        )


def _append_candidates(
    out: str, campaign_name: str, rows: list[dict[str, Any]], binder_format: str, mode: str
) -> None:
    """Append one stage's merged rows to the campaign-wide candidates.jsonl.

    campaign_dir is Path(out)/campaign_name regardless of which format this
    stage ran -- main()'s per-format loop varies stage_dir (via
    --binder-format), never `out`, precisely so every format's candidates
    land in the one file app_score.py reads.
    """
    from candidates import append_candidates  # sys.path extended by _load_campaign

    records = _candidates_from_rows(rows, binder_format, mode)
    candidates_path = Path(out) / campaign_name / "candidates.jsonl"
    n_new = append_candidates(candidates_path, records)
    print(
        f"[{binder_format}] appended {n_new} new candidate(s) "
        f"({len(records)} from this run) to {candidates_path}"
    )


def main(
    config: str,
    mode: str = "refine",
    binder_length: int = 0,
    # 0, not a hardcoded count: dispatch() derives the run size from the
    # campaign's budget.share("mosaic") when these are 0. A nonzero default
    # here shadows the budget via dispatch's `n_denovo or deep_share`
    # fallback, which silently dispatched 4 starts instead of the budgeted 66.
    n_denovo: int = 0,
    num_samples: int = 0,
    seed_fasta: str = "",
    out: str = "out",
    warm: bool = False,
    shards: int = 0,
    max_concurrency: int = MAX_CONCURRENT_GPUS,
    run_id: str = "",
    only_shards: str = "",
    allow_attached: bool = False,
    collect_only: bool = False,
    dry_run: bool = False,
    binder_format: str = "",
) -> None:
    """CLI entrypoint.

    `--mode refine`, or `--mode generate` with an explicit --binder-format,
    dispatches exactly once: straight through to dispatch(). `--mode
    generate` with no --binder-format dispatches once per configured binder
    format instead -- a campaign with several formats (the pdl1 demo lists
    miniprotein, peptide, nanobody) must actually produce all of them, not
    just cfg.binders[0]. Each format gets its own run id (so their shards
    never collide in the run store) and prints its own dispatch() window; a
    failed format does not stop the others from being attempted.
    """
    if mode != "generate" or binder_format:
        dispatch(
            config,
            mode=mode,
            binder_length=binder_length,
            n_denovo=n_denovo,
            num_samples=num_samples,
            seed_fasta=seed_fasta,
            out=out,
            warm=warm,
            shards=shards,
            max_concurrency=max_concurrency,
            run_id=run_id,
            only_shards=only_shards,
            allow_attached=allow_attached,
            collect_only=collect_only,
            dry_run=dry_run,
            binder_format=binder_format,
        )
        return

    cfg, _ = _load_campaign(config)
    warmed = False
    failed_formats: list[str] = []
    for spec in cfg.binders:
        print(f"\n=== mosaic generate: {spec.format} ===")
        run_id_f = f"{run_id}-{spec.format}" if run_id else ""
        try:
            dispatch(
                config,
                mode=mode,
                binder_length=binder_length,
                n_denovo=n_denovo,
                num_samples=num_samples,
                seed_fasta=seed_fasta,
                out=out,
                warm=warm and not warmed,
                shards=shards,
                max_concurrency=max_concurrency,
                run_id=run_id_f,
                only_shards=only_shards,
                allow_attached=allow_attached,
                collect_only=collect_only,
                dry_run=dry_run,
                binder_format=spec.format,
            )
        except SystemExit as exc:
            print(f"[FAIL] {spec.format}: {exc}")
            failed_formats.append(spec.format)
        warmed = warmed or warm

    if dry_run:
        return
    if failed_formats:
        raise SystemExit(
            f"\n[FAIL] {len(failed_formats)} format(s) had failed shard(s): "
            f"{', '.join(failed_formats)}"
        )


# Registered rather than decorated so the implementation stays an ordinary
# callable: a LocalEntrypoint object cannot be invoked from a test, and the
# dispatch window and the refusal to run attached are the parts most worth
# testing. Same arrangement as modal/app_boltzgen.py.
main = app.local_entrypoint()(main)
