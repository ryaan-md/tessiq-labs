"""Modal app: BoltzGen binder design on an H100.

Contract is docs/TOOL_FACTS.md section 2. The things that are easy to get wrong
and expensive to discover mid-run, all handled here:

  * Flags use underscores (`--num_designs`), and `--seed` does not exist.
  * `boltzgen download all` fetches ~6 GB of Boltz artifacts only; the uv
    runtime is separate, which is why there are two cache volumes and a
    GPU-backed warm step. The ~33 GB ESMFold2 / ESMC weight stack is NOT
    fetched any more -- see `warm_weights` for why, and for what to restore
    if upstream `main` is ever adopted.
  * `boltzgen configure` asserts `torch.cuda.is_available()`, so weights cannot
    be warmed in a CPU-only build step.
  * `NA` is a valid amino-acid sequence, so the metrics CSV must never be read
    with a bare `pd.read_csv`.

Heavy imports (torch, boltzgen, pandas, Bio) are confined to function bodies so
this module imports and unit-tests on macOS, where neither BoltzGen nor Mosaic
can run at all.

Concurrency, which is what sets how long a campaign takes:

  * Every binder format is dispatched at the same time, and each format is
    split across containers, up to MAX_CONCURRENT_GPUS at once. The limit is
    enforced on both sides -- `max_containers` on run_design and the width of
    the local dispatch window -- so work over the limit waits here, named in
    the log, instead of queueing invisibly on the server.
  * Dispatch is detached by default (`make boltzgen` passes --detach) and
    refuses to start attached without --allow-attached. An attached client
    takes the App down with it, which is how a dropped laptop connection
    killed three concurrent jobs and ~24 minutes of paid H100 progress.
  * Each shard writes its finished artifacts to the run volume before it
    returns them, so a shard that completes is kept even if the client that
    dispatched it is gone. --run-id resumes a run and re-runs only the shards
    that did not finish; --collect-only just fetches what is already there.

Manual run (the only supported way to start a campaign):

    modal run modal/app_boltzgen.py --config targets/pdl1.yaml --dry-run
    modal run --detach modal/app_boltzgen.py --config targets/pdl1.yaml \
        --hotspots 56,113,122,123,124
    modal run --detach modal/app_boltzgen.py --config targets/pdl1.yaml \
        --hotspots targets/my_residues.txt --num-designs 300

    # resume a run; only the shards that did not finish are re-run
    modal run --detach modal/app_boltzgen.py --config targets/pdl1.yaml \
        --run-id 20261129T010203Z-1a2b

One-off weight warm (do this once per Modal workspace, ~6 GB, GPU-backed):

    modal run modal/app_boltzgen.py::warm_weights
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_NAME = "tessiq-boltzgen"

# BoltzGen's own Dockerfile base. Kept identical deliberately: its wheels are
# cu121 and its flash-attn/custom kernels expect nvcc from a -devel image. The
# Modal host supplies the driver (probed: H100 80GB, driver 620.70.06, cc 9.0)
# rather than this image, which is what would make upstream `main`'s CUDA 13
# ESMFold2 runtime possible at all -- that runtime is not installed here (see
# `warm_weights`).
CUDA_BASE_IMAGE = "nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04"

# Upstream pins 3.11; 3.12 is what the rest of this pipeline uses and boltzgen
# 0.3.2 declares no upper bound.
PYTHON_VERSION = "3.12"

BOLTZGEN_VERSION = "0.3.2"

# uv is in the image, with a persistent cache volume, for the upstream `main`
# path: `main` adds uv as a runtime dependency to provision its isolated
# ESMFold2 runtime. The pinned 0.3.2 does not shell out to uv at all
# (docs/TOOL_FACTS.md section 2, "Weights / environment"), so on this release
# the uv cache stays empty -- see `warm_weights`.
UV_VERSION = "0.5.11"

WEIGHTS_VOLUME_NAME = "tessiq-boltzgen-weights"
UV_VOLUME_NAME = "tessiq-boltzgen-uvcache"

WEIGHTS_MOUNT = "/cache"
UV_MOUNT = "/uvcache"

# Boltz artifacts + moldir, fetched by `boltzgen download all --cache`.
BOLTZGEN_CACHE_DIR = f"{WEIGHTS_MOUNT}/boltzgen"

# ~6 GB plus headroom across the two volumes: the Boltz artifacts, and an
# empty uv cache on this release. It was budgeted at ~45 GB while the
# ESMFold2/ESMC weights were fetched; they no longer are (see
# `warm_weights`).
#
# UV_CACHE_DIR / UV_PYTHON_INSTALL_DIR are deliberately NOT in IMAGE_ENV
# below (see UV_RUNTIME_ENV instead): Modal's own pip_install() is
# uv-backed and honours these vars during the IMAGE BUILD too, not only at
# container runtime, no matter where .env() sits relative to pip_install()
# in the chain. Baking them in writes real files under UV_MOUNT while
# building the image, and Modal then refuses to mount a Volume onto that
# now-non-empty path -- confirmed directly: `.env({..., "UV_CACHE_DIR":
# "/uvcache/uv"})` before `pip_install("uv", "boltzgen")` left a populated
# /uvcache/uv/ baked into the built image, and warm_weights/run_design
# failed on first run with "cannot mount volume on non-empty path:
# '/uvcache'". This is independent of the uv cache being empty on 0.3.2 --
# it is Modal's own build tooling using uv, not BoltzGen's.
IMAGE_ENV: dict[str, str] = {
    "HF_HOME": f"{WEIGHTS_MOUNT}/hf",
    "HF_HUB_CACHE": f"{WEIGHTS_MOUNT}/hf/hub",
    "TORCH_HOME": f"{WEIGHTS_MOUNT}/torch",
    # Subprocess output is relayed line by line into the Modal log.
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
}

# Set only at container runtime (`@app.function(env=...)`), never baked into
# the image -- see the note on IMAGE_ENV above.
UV_RUNTIME_ENV: dict[str, str] = {
    "UV_CACHE_DIR": f"{UV_MOUNT}/uv",
    # uv downloads its own interpreter for the ESM runtime; without this it
    # lands in the container filesystem and is re-downloaded every cold start.
    "UV_PYTHON_INSTALL_DIR": f"{UV_MOUNT}/python",
}

GPU = "H100"

# Hours, not minutes: 10k designs at production scale is an overnight job.
RUN_TIMEOUT_S = 24 * 60 * 60
WARM_TIMEOUT_S = 6 * 60 * 60

# TOOL_FACTS section 2: exactly these six, and `boltzgen run` rejects anything
# else. Checked locally so a typo costs nothing instead of an H100-hour.
PROTOCOLS: tuple[str, ...] = (
    "protein-anything",
    "peptide-anything",
    "protein-small_molecule",
    "nanobody-anything",
    "antibody-anything",
    "protein-redesign",
)

PROTOCOL_FOR_FORMAT: dict[str, str] = {
    "miniprotein": "protein-anything",
    "peptide": "peptide-anything",
    "nanobody": "nanobody-anything",
}

# Flags this module owns. A caller passing them again through extra_args would
# produce two values for one flag, which argparse resolves silently.
RESERVED_FLAGS: tuple[str, ...] = (
    "--output",
    "--protocol",
    "--num_designs",
    "--budget",
    "--cache",
)

SPEC_FILENAME = "spec.yaml"

# If collect_outputs() cannot read a finished run, the output tree is copied
# here before the error is raised. It lives on the container's local disk
# otherwise, so without this a 24-hour H100 run is lost to a parse error.
FAILED_RUN_DIR = f"{WEIGHTS_MOUNT}/failed_runs"

# Output layout, relative to --output. From TOOL_FACTS section 2 'Outputs'.
METRICS_CSV_RELPATH = "final_ranked_designs/all_designs_metrics.csv"
RANKED_CIF_GLOB = "final_ranked_designs/final_*_designs/rank*.cif"
INVERSE_FOLDED_DIR = "intermediate_designs_inverse_folded"
ESMFOLD2_SCORES_DIR = f"{INVERSE_FOLDED_DIR}/esmfold2_scores"
REFOLD_CIF_DIR = f"{INVERSE_FOLDED_DIR}/refold_cif"

# Columns that may carry the per-design identifier used in `rank<K>_<id>.cif`.
# Tried in order; the ranked-CIF filenames are the authority on the real one.
ID_COLUMN_CANDIDATES: tuple[str, ...] = (
    "design_id",
    "design_name",
    "name",
    "id",
    "design",
    "num_design",
)

SEQUENCE_COLUMNS: tuple[str, ...] = ("designed_sequence", "designed_chain_sequence")

# Modal serialises the return value. Ranked CIFs are small, but ESMFold2 .npz
# are a few MB each; refuse rather than hang on a multi-GB pickle.
MAX_RETURN_BYTES = 256 * 1024 * 1024

# `--cache` is documented for `boltzgen download`; passing it to `run` keeps the
# run pointed at the same volume directory. Flip to False if a boltzgen release
# ever rejects it on `run`.
PASS_CACHE_FLAG_TO_RUN = True

# `.sdf`/`.mol`/`.mol2` are here because `protein-small_molecule` is a protocol
# this module accepts, and a ligand that is silently left out of the upload
# fails the run on the H100 rather than locally.
ALLOWED_AUX_SUFFIXES: tuple[str, ...] = (
    ".pdb", ".cif", ".mmcif", ".yaml", ".yml", ".fasta", ".fa",
    ".sdf", ".mol", ".mol2",
)

MAX_AUX_TOTAL_BYTES = 64 * 1024 * 1024

# --- concurrency -----------------------------------------------------------
#
# Generation is the long pole of a campaign and it divides cleanly, so it runs
# wide instead of one format after another. Two different limits:
#
#   MAX_CONCURRENT_GPUS  the workspace's GPU headroom. It is enforced twice on
#                        purpose -- as `max_containers` on run_design, so the
#                        platform refuses to exceed it, and as the width of the
#                        local dispatch window, so anything over the limit
#                        waits *here*, named in the log, instead of queueing
#                        invisibly on the server.
#   DESIGNS_PER_SHARD    the target size of one shard. A shard is the unit of
#                        failure and of re-payment, so it is kept small enough
#                        that losing one is cheap, and large enough that the
#                        container start plus weight mount is amortised.
MAX_CONCURRENT_GPUS = 10
DESIGNS_PER_SHARD = 60

# Every shard writes its own finished artifacts here before it returns them,
# so a shard that completes is a shard that is kept: the local client can die,
# the network can drop, and the designs are still on this volume under
# <run_id>/<shard_id>/. `collect` reads them back and a resumed dispatch skips
# anything already marked DONE.
RUNS_VOLUME_NAME = "tessiq-boltzgen-runs"
RUNS_MOUNT = "/runs"
SHARD_DONE_MARKER = "DONE"
SHARD_RECORD_FILENAME = "run.json"

# How often the dispatcher polls its in-flight shards, and how often it says
# something even when nothing has changed -- a run nobody can watch is not an
# improvement over a run that blocks.
POLL_INTERVAL_S = 10.0
HEARTBEAT_EVERY_S = 60.0

# What `FunctionCall.get(timeout=0)` raises, and why the distinction is not
# cosmetic. "Not finished yet" is the *builtin* TimeoutError, while modal's own
# `modal.exception.TimeoutError` does not subclass it and covers two different
# things: OutputExpiredError (the result is gone for good -- the shard's
# artifacts are on the run volume or nowhere) and FunctionTimeoutError (the
# shard really did exceed its own timeout, which is a failure). Catching the
# wrong one either marks every poll as a failed shard or polls a dead shard
# forever, so the three cases are separated here and asserted in the tests.
OUTPUT_GONE_ERRORS: tuple[type[BaseException], ...] = (modal.exception.OutputExpiredError,)
PENDING_ERRORS: tuple[type[BaseException], ...] = (TimeoutError,)

# A transport failure on this side says nothing about the shard, which is
# still running and still billing. Polling again is the right answer, up to a
# bound -- a connection that never returns must not leave the dispatcher
# polling for ever.
#
# Listed one by one rather than as OSError, deliberately. `FunctionCall.get()`
# re-raises the *remote* exception, and an OSError is exactly what a remote
# failure looks like: FileNotFoundError when `boltzgen` is not on PATH in the
# image, or a disk-full error writing the output tree. Retrying those wastes
# five minutes of polling and then reports a dead shard as "may still be
# running", which is the opposite of the truth.
#
# Note also that the builtin TimeoutError IS an OSError subclass: "still
# running" stays out of this tuple only because `except PENDING_ERRORS` is
# matched first. Do not reorder those two clauses.
TRANSIENT_POLL_ERRORS: tuple[type[BaseException], ...] = (
    modal.exception.ConnectionError,
    ConnectionError,
    socket.gaierror,
)
MAX_TRANSIENT_POLLS = 30

# A recursive volume listing includes directories, and `read_file` on one is
# an error. `str(FileEntryType.DIRECTORY)` is "2", not the member name, so the
# enum itself is what the comparison has to use.
try:  # pragma: no cover - import shape only
    from modal.types import FileEntryType as _FileEntryType

    DIRECTORY_ENTRY: Any = _FileEntryType.DIRECTORY
except ImportError:  # pragma: no cover
    DIRECTORY_ENTRY = None

app = modal.App(APP_NAME)

weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
uv_volume = modal.Volume.from_name(UV_VOLUME_NAME, create_if_missing=True)
runs_volume = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

VOLUMES: dict[str, modal.Volume] = {
    WEIGHTS_MOUNT: weights_volume,
    UV_MOUNT: uv_volume,
}

# run_design also mounts the run store; warm_weights has nothing to persist.
RUN_VOLUMES: dict[str, modal.Volume] = VOLUMES | {RUNS_MOUNT: runs_volume}

IMAGE = (
    modal.Image.from_registry(CUDA_BASE_IMAGE, add_python=PYTHON_VERSION)
    .apt_install("git", "curl", "ca-certificates")
    .pip_install(f"uv=={UV_VERSION}", f"boltzgen=={BOLTZGEN_VERSION}")
    .env(IMAGE_ENV)
)


class BoltzGenInvocationError(ValueError):
    """Raised for a request that BoltzGen would reject or silently misread."""


@dataclass(frozen=True)
class SpecBundle:
    """One `boltzgen run` invocation's worth of input.

    `aux_files` keys are POSIX-relative paths interpreted against the root of
    the materialized tree, because BoltzGen resolves `file: path:` relative to
    the YAML file and not to the working directory. Preserving that layout is
    the whole reason this is a dict rather than a flat list of blobs.

    `spec_relpath` is the spec's own position in that same tree. It matters
    whenever the spec does not sit at the root: writing it anywhere else
    re-bases every relative `path:` inside it, which BoltzGen then resolves
    against the wrong directory with no error.
    """

    protocol: str
    spec_yaml: str
    aux_files: dict[str, bytes] = field(default_factory=dict)
    spec_relpath: str = SPEC_FILENAME
    # Additional spec YAMLs already present in aux_files, passed as extra
    # positional args. Nanobody/antibody protocols take scaffold YAMLs this way.
    extra_spec_paths: tuple[str, ...] = ()
    num_designs: int | None = None
    budget: int | None = None
    name: str = ""


def check_protocol(protocol: str) -> str:
    if protocol not in PROTOCOLS:
        raise BoltzGenInvocationError(
            f"unknown BoltzGen protocol {protocol!r}; expected one of {list(PROTOCOLS)}"
        )
    return protocol


def protocol_for_format(binder_format: str) -> str:
    try:
        return PROTOCOL_FOR_FORMAT[binder_format]
    except KeyError:
        raise BoltzGenInvocationError(
            f"binder format {binder_format!r} has no BoltzGen protocol. "
            f"Supported: {sorted(PROTOCOL_FOR_FORMAT)}. "
            f"scFv is deliberately absent -- neither BoltzGen nor Mosaic "
            f"implements it (TOOL_FACTS section 2, 'Binder formats')."
        ) from None


def validate_extra_args(extra_args: Sequence[str] | None) -> list[str]:
    """Reject the three ways extra_args silently corrupts a run."""
    args = list(extra_args or [])
    for arg in args:
        if not isinstance(arg, str):
            raise BoltzGenInvocationError(f"extra_args must all be str, got {arg!r}")
        if not arg.startswith("--"):
            continue
        name = arg.split("=", 1)[0]
        if "-" in name[2:]:
            raise BoltzGenInvocationError(
                f"BoltzGen flags use underscores, not dashes: {name!r} should be "
                f"{'--' + name[2:].replace('-', '_')!r} (TOOL_FACTS section 2, 'CLI')"
            )
        if name == "--seed":
            raise BoltzGenInvocationError(
                "there is no --seed flag; the diffusion step is not seedable from "
                "the CLI. Only `filtering random_state` is. Record design counts "
                "and sequence hashes instead of expecting a replayable run."
            )
        if name in RESERVED_FLAGS:
            raise BoltzGenInvocationError(
                f"{name!r} is set by run_design(); passing it through extra_args "
                f"would hand boltzgen two values for one flag"
            )
    return args


def build_run_argv(
    spec_paths: Sequence[str],
    output_dir: str,
    protocol: str,
    num_designs: int,
    budget: int,
    extra_args: Sequence[str] | None = None,
    cache_dir: str | None = BOLTZGEN_CACHE_DIR,
) -> list[str]:
    """Assemble the `boltzgen run` command line.

    Pure, so the exact argv is asserted in tests rather than discovered on an
    H100. Note the upstream defaults this always overrides: --num_designs is
    10000 and --budget is 30 if omitted.
    """
    check_protocol(protocol)
    if not spec_paths:
        raise BoltzGenInvocationError("no spec YAML given; boltzgen run needs at least one")
    if num_designs < 1:
        raise BoltzGenInvocationError(
            f"num_designs must be >= 1, got {num_designs}. Do not rely on the "
            f"upstream default -- it is 10000, not 10."
        )
    if budget < 1:
        raise BoltzGenInvocationError(f"budget must be >= 1, got {budget}")
    if budget > num_designs:
        raise BoltzGenInvocationError(
            f"budget {budget} exceeds num_designs {num_designs}; the final set "
            f"cannot be larger than the generated set"
        )

    argv = ["boltzgen", "run", *spec_paths]
    argv += ["--output", output_dir]
    argv += ["--protocol", protocol]
    argv += ["--num_designs", str(num_designs)]
    argv += ["--budget", str(budget)]
    if cache_dir and PASS_CACHE_FLAG_TO_RUN:
        argv += ["--cache", cache_dir]
    argv += validate_extra_args(extra_args)
    return argv


# --- shard planning (pure; this is what decides the wall-clock) ------------


@dataclass(frozen=True)
class ShardPlan:
    """One `boltzgen run` invocation's share of one format's work.

    A shard changes only *how much* of a format is generated in one container:
    the spec, the protocol and every other flag are the format's, unchanged.
    `num_designs` across a format's shards sums to the format's num_designs
    and `budget` sums to its budget, so the merged output of the shards is the
    same size as the single run they replace.
    """

    name: str
    protocol: str
    index: int
    n_shards: int
    num_designs: int
    budget: int

    @property
    def shard_id(self) -> str:
        """Stable, sortable, filesystem-safe identity for this shard.

        It names the shard in the log, on the run volume, in the manifest and
        in the resume command, so one failed shard out of ten is identifiable
        and re-runnable on its own.
        """
        return f"{self.name}-{self.index:02d}of{self.n_shards:02d}"


def split_designs(total: int, parts: int) -> list[int]:
    """Split `total` designs across `parts` shards, as evenly as possible.

    Sums back to `total` exactly -- the whole point is that sharding changes
    where designs are generated, not how many.
    """
    if parts < 1:
        raise BoltzGenInvocationError(f"parts must be >= 1, got {parts}")
    if total < parts:
        raise BoltzGenInvocationError(
            f"cannot split {total} design(s) across {parts} shards; a shard "
            f"with no designs is a container that costs money and generates "
            f"nothing"
        )
    base, extra = divmod(total, parts)
    return [base + 1] * extra + [base] * (parts - extra)


def split_budget(budget: int, shard_designs: Sequence[int]) -> list[int]:
    """Split a format's ranked-set budget across its shards.

    Each shard keeps a share of the final ranked set proportional to the
    designs it generates, and the shares sum to exactly `budget`, so the
    merged ranked set has the size the unsharded run would have produced.

    The ranking *within* a share is per-shard rather than global, which is why
    `budget` is left at the campaign's n_final rather than tightened here: the
    cross-format cut is pipeline/selection.py's job, made on the full
    candidate set, and it stays that way.
    """
    parts = len(shard_designs)
    total = sum(shard_designs)
    if parts < 1:
        raise BoltzGenInvocationError("no shards to split a budget across")
    if budget < parts:
        raise BoltzGenInvocationError(
            f"budget {budget} is smaller than the shard count {parts}; "
            f"boltzgen rejects --budget 0, so plan fewer shards"
        )
    if budget > total:
        raise BoltzGenInvocationError(
            f"budget {budget} exceeds the {total} design(s) being generated"
        )
    if min(shard_designs) < 1:
        # Otherwise the floor-at-1 below would hand a shard a budget larger
        # than the number of designs it generates, which boltzgen rejects.
        raise BoltzGenInvocationError(
            f"every shard must generate at least one design, got {list(shard_designs)}"
        )

    share = [max(1, (budget * n) // total) for n in shard_designs]
    order = sorted(
        range(parts),
        key=lambda i: (-((budget * shard_designs[i]) % total), -shard_designs[i], i),
    )
    while sum(share) < budget:
        for i in order:
            if sum(share) == budget:
                break
            if share[i] < shard_designs[i]:
                share[i] += 1
    while sum(share) > budget:
        # Only reachable when the floor-at-1 above overshot, i.e. many tiny
        # shards; budget >= parts guarantees someone is above 1.
        i = max(range(parts), key=lambda i: (share[i], shard_designs[i]))
        if share[i] <= 1:
            break
        share[i] -= 1
    if sum(share) != budget:
        raise BoltzGenInvocationError(
            f"could not split budget {budget} across shards {list(shard_designs)}"
        )
    return share


def allocate_shards(
    sizes: Sequence[int],
    *,
    max_shards: int = MAX_CONCURRENT_GPUS,
    designs_per_shard: int = DESIGNS_PER_SHARD,
    budgets: Sequence[int] | None = None,
) -> list[int]:
    """How many shards each format gets out of a fixed pool of slots.

    Slots go to whichever format currently has the largest shard, which
    minimises the largest shard -- and the largest shard, not the total, is
    the wall-clock. The pilot's 300/120/120 comes out as 5/2/2, every shard 60
    designs, rather than the 3/3/3 an even split of the slots would give (100,
    40, 40), because the run ends when the slowest container ends.

    A format never gets more shards than it has designs, than its budget
    allows (boltzgen rejects `--budget 0`), or than `designs_per_shard` asks
    for. That last cap means the GPU limit is a ceiling rather than a quota:
    the pilot's 540 designs come out as 9 shards of 60, not 10 of 54, because
    the tenth container would shave about a minute off a twelve-minute run and
    add a whole container start to the bill. `--shards N` overrides it when
    wall-clock is worth more than that.
    """
    if max_shards < 1:
        raise BoltzGenInvocationError(f"max_shards must be >= 1, got {max_shards}")
    if designs_per_shard < 1:
        raise BoltzGenInvocationError(
            f"designs_per_shard must be >= 1, got {designs_per_shard}"
        )
    if not sizes:
        return []
    for i, n in enumerate(sizes):
        if n < 1:
            raise BoltzGenInvocationError(f"format {i} has {n} designs")

    caps = []
    for i, n in enumerate(sizes):
        cap = min(n, -(-n // designs_per_shard))
        if budgets is not None:
            cap = min(cap, max(1, budgets[i]))
        caps.append(max(1, cap))

    counts = [1] * len(sizes)
    # One slot each is non-negotiable: every format must run. If there are
    # more formats than slots the dispatch window -- not the plan -- is what
    # keeps the GPU count legal, and it says so in the log.
    slots = max(0, min(max_shards, sum(caps)) - len(sizes))
    while slots > 0:
        candidates = [i for i in range(len(sizes)) if counts[i] < caps[i]]
        if not candidates:
            break
        i = max(candidates, key=lambda i: (sizes[i] / counts[i], -i))
        counts[i] += 1
        slots -= 1
    return counts


def plan_shards(
    requests: Sequence[tuple[str, str, int, int]],
    *,
    max_shards: int = MAX_CONCURRENT_GPUS,
    designs_per_shard: int = DESIGNS_PER_SHARD,
    shards_per_format: int = 0,
) -> list[ShardPlan]:
    """Turn (name, protocol, num_designs, budget) per format into shards.

    `shards_per_format` overrides the automatic allocation for every format,
    for measurement and for the one-shard-per-format case that reproduces the
    old sequential behaviour exactly.
    """
    names = [name for name, _, _, _ in requests]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise BoltzGenInvocationError(
            f"two spec bundles share the name(s) {duplicates}; shard ids and "
            f"output directories are keyed on it"
        )

    sizes = [n for _, _, n, _ in requests]
    budgets = [k for _, _, _, k in requests]
    if shards_per_format:
        if shards_per_format < 1:
            raise BoltzGenInvocationError(
                f"shards_per_format must be >= 1, got {shards_per_format}"
            )
        counts = [min(shards_per_format, n, k) for n, k in zip(sizes, budgets)]
    else:
        counts = allocate_shards(
            sizes,
            max_shards=max_shards,
            designs_per_shard=designs_per_shard,
            budgets=budgets,
        )

    plans: list[ShardPlan] = []
    for (name, protocol, num_designs, budget), n_shards in zip(requests, counts):
        check_protocol(protocol)
        per_shard = split_designs(num_designs, n_shards)
        per_budget = split_budget(budget, per_shard)
        for i, (n, k) in enumerate(zip(per_shard, per_budget)):
            plans.append(
                ShardPlan(
                    name=name,
                    protocol=protocol,
                    index=i,
                    n_shards=n_shards,
                    num_designs=n,
                    budget=k,
                )
            )
    return plans


def render_plan(
    plans: Sequence[ShardPlan],
    *,
    max_concurrency: int,
    selected: Sequence[str] | set[str] | None = None,
) -> str:
    """The table printed before dispatch, and the honest version of it.

    It says what will run at the same time and what will wait, because the
    failure this guards against is a plan that looks ten-wide and is actually
    queued three deep somewhere else.
    """
    chosen = None if selected is None else set(selected)
    lines = [
        f"{len(plans)} shard(s) across "
        f"{len({p.name for p in plans})} format(s), "
        f"{max_concurrency} at a time:"
    ]
    for p in plans:
        mark = "" if chosen is None or p.shard_id in chosen else "   (not selected)"
        lines.append(
            f"  {p.shard_id:<24} protocol={p.protocol:<20} "
            f"num_designs={p.num_designs:<5} budget={p.budget}{mark}"
        )
    waiting = max(0, len(plans if chosen is None else chosen) - max_concurrency)
    if waiting:
        lines.append(
            f"  ({waiting} shard(s) will wait in the local dispatch window "
            f"until a GPU frees up)"
        )
    return "\n".join(lines)


def safe_relpath(key: str) -> PurePosixPath:
    """Validate an aux-file key as a relative path that stays under the root."""
    if not isinstance(key, str) or not key.strip():
        raise BoltzGenInvocationError(f"aux_files key must be a non-empty string, got {key!r}")
    if key.startswith("/") or (len(key) > 1 and key[1] == ":"):
        raise BoltzGenInvocationError(
            f"aux_files key {key!r} is absolute; keys are relative to the spec's "
            f"directory because BoltzGen resolves file paths relative to the YAML"
        )
    rel = PurePosixPath(key)
    if ".." in rel.parts:
        raise BoltzGenInvocationError(f"aux_files key {key!r} escapes the working directory")
    if rel.name in ("", ".", ".."):
        raise BoltzGenInvocationError(f"aux_files key {key!r} does not name a file")
    return rel


def materialize(
    root: Path,
    spec_yaml: str,
    aux_files: Mapping[str, bytes] | None = None,
    spec_filename: str = SPEC_FILENAME,
) -> Path:
    """Write the spec and its aux files into `root`, preserving relative layout.

    Returns the spec path. The spec sits at the root so that aux keys such as
    `targets/structures/pdl1.pdb` resolve exactly as written in the YAML.
    """
    if not isinstance(spec_yaml, str) or not spec_yaml.strip():
        raise BoltzGenInvocationError("spec_yaml is empty; nothing to run")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    spec_rel = safe_relpath(spec_filename)
    spec_path = root / spec_rel
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(spec_yaml)

    for key, blob in (aux_files or {}).items():
        rel = safe_relpath(key)
        if rel == spec_rel:
            raise BoltzGenInvocationError(
                f"aux_files key {key!r} collides with the spec file written at the "
                f"same path"
            )
        if not isinstance(blob, (bytes, bytearray)):
            raise BoltzGenInvocationError(
                f"aux_files[{key!r}] must be bytes, got {type(blob).__name__}"
            )
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bytes(blob))
    return spec_path


def stream_subprocess(
    argv: Sequence[str],
    cwd: str | Path | None = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Run argv, relaying each output line to `echo`, and return the exit code.

    stderr is folded into stdout so the Modal log preserves interleaving; a
    BoltzGen run prints progress for hours and a buffered capture would show
    nothing until it ended.
    """
    echo("+ " + " ".join(str(a) for a in argv))
    proc = subprocess.Popen(
        [str(a) for a in argv],
        cwd=None if cwd is None else str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        echo(line.rstrip("\n"))
    return proc.wait()


def _run_checked(argv: Sequence[str], cwd: str | Path | None = None) -> None:
    code = stream_subprocess(argv, cwd=cwd)
    if code != 0:
        raise RuntimeError(
            f"command failed with exit code {code}: {' '.join(str(a) for a in argv)}"
        )


def _scalar(value: Any) -> Any:
    """Unwrap numpy scalars so the returned dict is plain-python picklable."""
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "ndim", None) == 0:
        return item()
    return value


def read_metrics_rows(csv_path: str | Path) -> list[dict[str, Any]]:
    """Read a BoltzGen metrics CSV without destroying the sequence column.

    `NA` is a valid amino-acid sequence (Asn-Ala) and a bare `pd.read_csv` turns
    it into NaN, so a design silently loses its sequence. BoltzGen ships
    `read_metrics_table` for exactly this; the pandas fallback exists only so
    this function is testable off-GPU, and must keep `keep_default_na=False`.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"metrics CSV not found: {path}")

    try:
        from boltzgen.data.parse.table import read_metrics_table
    except ImportError:
        import pandas as pd

        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    else:
        frame = read_metrics_table(str(path))

    records = frame.to_dict("records") if hasattr(frame, "to_dict") else list(frame)
    rows = [{str(k): _scalar(v) for k, v in row.items()} for row in records]

    for col in SEQUENCE_COLUMNS:
        if col in (rows[0] if rows else {}):
            for i, row in enumerate(rows):
                if not isinstance(row[col], str):
                    raise ValueError(
                        f"{path}: {col} in row {i} came back as "
                        f"{row[col]!r} ({type(row[col]).__name__}) instead of a "
                        f"string -- the NA-as-NaN trap is not being defended"
                    )
    return rows


def parse_ranked_cif_name(filename: str) -> tuple[int, str]:
    """`rank3_design_0007.cif` -> (3, 'design_0007')."""
    match = re.fullmatch(r"rank(\d+)_(.+)\.cif", Path(filename).name)
    if match is None:
        raise ValueError(
            f"ranked CIF {filename!r} does not match rank<K>_<id>.cif; the output "
            f"layout in TOOL_FACTS section 2 has changed"
        )
    return int(match.group(1)), match.group(2)


def sequences_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index the sequence columns by per-design identifier."""
    if not rows:
        return {}
    columns = set(rows[0])
    present = [c for c in SEQUENCE_COLUMNS if c in columns]
    if not present:
        raise ValueError(
            f"metrics table has no sequence column; expected one of "
            f"{list(SEQUENCE_COLUMNS)}, got {sorted(columns)}"
        )
    id_col = next((c for c in ID_COLUMN_CANDIDATES if c in columns), None)
    if id_col is None:
        raise ValueError(
            f"metrics table has no design identifier; expected one of "
            f"{list(ID_COLUMN_CANDIDATES)}, got {sorted(columns)}"
        )

    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row[id_col])
        entry: dict[str, Any] = {"id_column": id_col}
        for col in present:
            entry[col] = row[col]
        # `esmfold2_ipsae_min` is harvested only `if col in columns`, and no
        # released BoltzGen writes it (docs/TOOL_FACTS.md section 2), so on
        # every real run this is dormant rather than wrong. Kept because it is
        # a correct reading of unreleased upstream's contract.
        for col in (
            "num_design", "final_rank", "esmfold2_ipsae_min", "quality_score",
            "design_ptm", "bb_rmsd", "bb_rmsd_design",
        ):
            if col in columns:
                entry[col] = row[col]
        out[key] = entry
    return out


def _read_dir(path: Path, suffix: str, keys: Iterable[str] | None = None) -> dict[str, bytes]:
    if not path.is_dir():
        return {}
    wanted = None if keys is None else set(keys)
    out: dict[str, bytes] = {}
    for f in sorted(path.glob(f"*{suffix}")):
        stem = f.name[: -len(suffix)] if suffix else f.name
        if wanted is not None and stem not in wanted:
            continue
        out[stem] = f.read_bytes()
    return out


def collect_outputs(output_dir: str | Path, strict: bool = True) -> dict[str, Any]:
    """Gather everything a caller needs to persist a finished run.

    Pure filesystem work, so it is tested against a synthetic output tree.
    `esmfold2_scores/<id>.npz` and `refold_cif/<id>.cif` are included because
    downstream ipSAE scoring reads the full PAE matrix out of the npz --
    `fold_out_npz/<id>.npz` holds `interaction_pae` as a SCALAR and is useless
    for that.
    """
    out = Path(output_dir)
    if not out.is_dir():
        raise FileNotFoundError(f"BoltzGen output directory missing: {out}")

    metrics_path = out / METRICS_CSV_RELPATH
    if not metrics_path.exists():
        existing = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.csv"))
        raise FileNotFoundError(
            f"{METRICS_CSV_RELPATH} not found under {out}; CSVs present: {existing}"
        )

    rows = read_metrics_rows(metrics_path)

    ranked: list[dict[str, Any]] = []
    for cif in sorted(out.glob(RANKED_CIF_GLOB)):
        rank, design_id = parse_ranked_cif_name(cif.name)
        ranked.append(
            {
                "rank": rank,
                "design_id": design_id,
                "filename": cif.name,
                "relpath": cif.relative_to(out).as_posix(),
                "cif": cif.read_bytes(),
            }
        )
    ranked.sort(key=lambda d: d["rank"])
    if strict and not ranked:
        raise FileNotFoundError(
            f"no ranked CIFs matched {RANKED_CIF_GLOB!r} under {out}; the run "
            f"produced metrics but no final designs"
        )

    ranked_ids = [d["design_id"] for d in ranked]
    esmfold2 = _read_dir(out / ESMFOLD2_SCORES_DIR, ".npz", ranked_ids or None)
    esmfold2_cif = _read_dir(out / ESMFOLD2_SCORES_DIR, ".cif", ranked_ids or None)
    refold = _read_dir(out / REFOLD_CIF_DIR, ".cif", ranked_ids or None)

    result: dict[str, Any] = {
        "metrics_rows": rows,
        "metrics_csv": metrics_path.read_bytes(),
        "sequences": sequences_from_rows(rows),
        "ranked_designs": ranked,
        "esmfold2_scores": esmfold2,
        "esmfold2_cif": esmfold2_cif,
        "refold_cif": refold,
        "n_metrics_rows": len(rows),
        "n_ranked": len(ranked),
    }

    total = total_artifact_bytes(result)
    result["artifact_bytes"] = total
    if total > MAX_RETURN_BYTES:
        raise RuntimeError(
            f"artifacts total {total} bytes, over the {MAX_RETURN_BYTES} byte "
            f"return limit. Lower --budget (currently {len(ranked)} ranked "
            f"designs); run_design() preserves this output tree on the weights "
            f"volume before re-raising, so nothing is lost."
        )
    return result


def total_artifact_bytes(result: Mapping[str, Any]) -> int:
    total = len(result.get("metrics_csv") or b"")
    for d in ("esmfold2_scores", "esmfold2_cif", "refold_cif"):
        total += sum(len(v) for v in (result.get(d) or {}).values())
    total += sum(len(d["cif"]) for d in (result.get("ranked_designs") or []))
    return total


def normalize_bundle(obj: Any) -> SpecBundle:
    """Accept whatever specgen hands back and coerce it to a SpecBundle.

    specgen is a sibling module; this keeps the Modal app from caring whether it
    returns dataclasses or dicts, while still refusing anything missing the two
    fields that actually matter.
    """
    if isinstance(obj, SpecBundle):
        return SpecBundle(
            protocol=check_protocol(obj.protocol),
            spec_yaml=obj.spec_yaml,
            aux_files=dict(obj.aux_files),
            spec_relpath=safe_relpath(obj.spec_relpath).as_posix(),
            extra_spec_paths=tuple(obj.extra_spec_paths),
            num_designs=obj.num_designs,
            budget=obj.budget,
            name=obj.name,
        )

    def pick(*names: str, default: Any = None) -> Any:
        for name in names:
            if isinstance(obj, Mapping):
                if name in obj:
                    return obj[name]
            elif hasattr(obj, name):
                return getattr(obj, name)
        return default

    spec_yaml = pick("spec_yaml", "yaml", "spec")
    protocol = pick("protocol")
    if not isinstance(spec_yaml, str) or not spec_yaml.strip():
        raise BoltzGenInvocationError(
            f"specgen bundle has no usable 'spec_yaml' (got {spec_yaml!r}); a "
            f"bundle needs at least 'protocol' and 'spec_yaml'"
        )
    if not isinstance(protocol, str):
        fmt = pick("format", "binder_format")
        if not isinstance(fmt, str):
            raise BoltzGenInvocationError(
                "specgen bundle has neither 'protocol' nor 'format'; cannot tell "
                "BoltzGen which protocol to run"
            )
        protocol = protocol_for_format(fmt)

    aux = pick("aux_files", "files", default={}) or {}
    if not isinstance(aux, Mapping):
        raise BoltzGenInvocationError(
            f"specgen bundle 'aux_files' must be a mapping of relpath -> bytes, "
            f"got {type(aux).__name__}"
        )
    extra = pick("extra_spec_paths", "extra_specs", "scaffold_specs", default=()) or ()
    num_designs = pick("num_designs", "n_designs")
    budget = pick("budget")
    spec_relpath = pick("spec_relpath", default=SPEC_FILENAME) or SPEC_FILENAME
    return SpecBundle(
        protocol=check_protocol(protocol),
        spec_yaml=spec_yaml,
        aux_files={safe_relpath(k).as_posix(): bytes(v) for k, v in aux.items()},
        spec_relpath=safe_relpath(spec_relpath).as_posix(),
        extra_spec_paths=tuple(str(p) for p in extra),
        num_designs=None if num_designs is None else int(num_designs),
        budget=None if budget is None else int(budget),
        name=str(pick("name", default="") or ""),
    )


def bundle_from_spec_file(spec_file: Any, root: str | Path | None = None) -> SpecBundle:
    """Turn one `specgen.SpecFile` into an uploadable bundle.

    specgen writes each spec into its own flat directory holding every file the
    YAML references by bare basename, so shipping that whole directory keyed by
    basename reproduces the layout BoltzGen resolves against. The nanobody
    scaffold YAMLs are referenced from inside the spec's `entities`, so they
    ride along as aux files and are NOT passed as extra positional specs.
    """
    path = Path(spec_file.path if hasattr(spec_file, "path") else spec_file["path"])
    if not path.exists():
        raise BoltzGenInvocationError(f"specgen reported a spec that is not on disk: {path}")
    fmt = getattr(spec_file, "format", "") or ""
    protocol = getattr(spec_file, "protocol", "") or protocol_for_format(fmt)
    n_designs = getattr(spec_file, "n_designs", None)
    # specgen sets `keep` only for a campaign that derives its scale from a
    # measured survival rate; there it is n_designs, so nothing the campaign
    # paid to generate is thrown away before the cascade sees it. None leaves
    # the n_final fallback in _designs_and_budget in place for campaigns that
    # still write absolute per-format counts.
    keep = getattr(spec_file, "keep", None)
    base = Path(root) if root else path.parent
    return normalize_bundle(
        {
            "protocol": protocol,
            "spec_yaml": path.read_text(),
            "aux_files": collect_aux_files(base, exclude=[path]),
            "spec_relpath": spec_relpath_under(path, base),
            "num_designs": n_designs,
            "budget": keep,
            "name": fmt or path.stem,
        }
    )


def spec_relpath_under(spec_path: str | Path, root: str | Path) -> str:
    """The spec's path relative to the aux root, as it must be materialized.

    BoltzGen resolves `file: path:` relative to the YAML, so the spec has to be
    written at the same position in the uploaded tree that it occupies on disk.
    Flattening it to the root silently re-bases every relative path inside it.
    """
    spec = Path(spec_path).resolve()
    base = Path(root).resolve()
    try:
        rel = spec.relative_to(base)
    except ValueError:
        raise BoltzGenInvocationError(
            f"spec {spec} is not inside the aux root {base}, so its relative "
            f"`path:` entries cannot be reproduced in the upload. Point "
            f"--aux-root at a directory that contains the spec."
        ) from None
    return safe_relpath(rel.as_posix()).as_posix()


def collect_aux_files(
    root: str | Path,
    exclude: Iterable[str | Path] = (),
    suffixes: Sequence[str] = ALLOWED_AUX_SUFFIXES,
    max_total_bytes: int = MAX_AUX_TOTAL_BYTES,
) -> dict[str, bytes]:
    """Read every structure/spec file under `root`, keyed by relative path.

    Used by the manual path, where the user points at a directory holding a
    hand-written spec plus its target structure and nanobody scaffolds. The
    relative layout is preserved because BoltzGen resolves `file: path:`
    relative to the YAML.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise BoltzGenInvocationError(f"aux root is not a directory: {base}")
    skip = {Path(p).resolve() for p in exclude}

    out: dict[str, bytes] = {}
    skipped: list[str] = []
    total = 0
    for f in sorted(base.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() not in suffixes:
            skipped.append(f.relative_to(base).as_posix())
            continue
        if f.resolve() in skip:
            continue
        blob = f.read_bytes()
        total += len(blob)
        if total > max_total_bytes:
            raise BoltzGenInvocationError(
                f"aux files under {base} exceed {max_total_bytes} bytes at "
                f"{f.relative_to(base).as_posix()}; point --aux-root at a "
                f"directory holding only this campaign's inputs"
            )
        out[f.relative_to(base).as_posix()] = blob
    if not out:
        raise BoltzGenInvocationError(
            f"no files with suffixes {list(suffixes)} found under {base}"
        )
    if skipped:
        # Said out loud rather than dropped: a structure or ligand the spec
        # references but that is not uploaded fails only on the H100.
        print(
            f"note: {len(skipped)} file(s) under {base} were not uploaded "
            f"(suffix not in {list(suffixes)}): {skipped[:10]}"
            + (" ..." if len(skipped) > 10 else "")
        )
    return out


@app.function(
    image=IMAGE,
    gpu=GPU,
    timeout=WARM_TIMEOUT_S,
    retries=0,
    volumes=VOLUMES,
    env=UV_RUNTIME_ENV,
)
def warm_weights(skip_configure: bool = False) -> dict[str, Any]:
    """Populate both cache volumes. Run once per workspace.

    Needs a GPU even though it downloads nothing GPU-specific: `boltzgen
    configure` asserts `torch.cuda.is_available()` and checks the device's
    kernel capability while resolving its pipeline config, so it cannot be
    done in a CPU build step or in an image layer. (Verified directly on an
    H100: `configure`'s own --help says "Generate resolved pipeline
    configuration files without executing steps", and its output shows no
    uv/ESMFold2 runtime provisioning -- consistent with the finding below
    that 0.3.2 does not shell out to uv at all.)

    Decision, 2026-11-29: the ~33 GB ESMFold2 / ESMC weight fetch was removed
    -------------------------------------------------------------------------
    This function used to `snapshot_download` `biohub/ESMFold2` and
    `biohub/ESMC-6B` (~33 GB, upstream's own figure) on top of the ~6 GB of
    Boltz artifacts. Those weights existed here for exactly one purpose: to
    obtain `esmfold2_ipsae_min`, the second predictor `ipsae_consensus` was
    designed around.

    **Nothing in the pinned release can read them.** BoltzGen 0.3.2 contains
    no ESMFold2: no step, no dependency, no such column -- all 28 release
    artifacts of all 14 published versions were scanned byte-wise for the
    case-insensitive substring `esm`, zero hits (docs/TOOL_FACTS.md section 2).
    So the download produced a 33 GB volume that no code path opened.

    **What removing it saves:** ~33 GB of download and ~33 GB of persistent
    Modal volume per workspace (the cache budget drops from ~45 GB to the
    ~6 GB of Boltz artifacts), and the warm step's dominant cost in time.

    **What it breaks: nothing reachable on 0.3.2.** The `esmfold2_scores/`
    harvesting in `collect_outputs` and the `esmfold2_ipsae_min` column pickup
    in `read_metrics_table` are a correct reading of unreleased upstream's
    contract, so they are left in place, dormant: `_read_dir` returns `{}` for
    a directory that does not exist and the column is copied only `if col in
    columns`. They cost nothing and document the intended shape.

    **What to restore if upstream `main` is ever adopted:** this fetch, pinned
    to the revisions `docs/TOOL_FACTS.md` records, *plus* `main`'s separate
    CUDA 13 runtime env and its uv provisioning (the `tessiq-boltzgen-uvcache`
    volume exists for exactly that path and stays empty on 0.3.2) -- and note
    that `main`'s ESMFold2 is mandatory and replaces BoltzGen's own ranking
    terms, which is why that upgrade was examined and declined rather than
    deferred (same section).
    """
    import os
    import shutil
    import tempfile

    for key in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    Path(BOLTZGEN_CACHE_DIR).mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {}

    import torch

    report["cuda_available"] = torch.cuda.is_available()
    if not report["cuda_available"]:
        raise RuntimeError(
            "no CUDA device visible inside warm_weights; `boltzgen configure` "
            "asserts torch.cuda.is_available() and will abort"
        )
    report["device"] = torch.cuda.get_device_name(0)

    # ~6 GB: the 6 ARTIFACTS entries (Boltz weights + moldir). Explicitly NOT
    # the ESMFold2 stack.
    _run_checked(["boltzgen", "download", "all", "--cache", BOLTZGEN_CACHE_DIR])

    if not skip_configure:
        # `boltzgen configure` is NOT a bare "warm the environment" command --
        # its own --help says "Generate resolved pipeline configuration files
        # without executing steps", and it requires a real design_spec plus
        # --output (confirmed on an H100: a bare call failed with "the
        # following arguments are required: design_spec, --output"). It is
        # GPU-gated (it asserts torch.cuda.is_available()) regardless, and on
        # 0.3.2 provisions no uv runtime -- that is a `main`-only addition --
        # so if a release ever rejects the subcommand, run with
        # --skip-configure rather than adding the ESMFold2 stack back. A
        # throwaway, protocol-generic spec is enough to resolve the config
        # and exercise the GPU-gated kernel/device check.
        work = Path(tempfile.mkdtemp(prefix="tessiq-boltzgen-configure-"))
        spec_path = work / "warm_spec.yaml"
        spec_path.write_text("entities:\n  - protein:\n      id: A\n      sequence: 20\n")
        _run_checked(
            [
                "boltzgen", "configure", str(spec_path),
                "--output", str(work / "configure_out"),
                "--protocol", "protein-anything",
                "--cache", BOLTZGEN_CACHE_DIR,
            ]
        )

    report["cache_usage"] = {
        WEIGHTS_MOUNT: shutil.disk_usage(WEIGHTS_MOUNT).used,
        UV_MOUNT: shutil.disk_usage(UV_MOUNT).used,
    }

    weights_volume.commit()
    uv_volume.commit()
    return report


@app.function(
    image=IMAGE,
    gpu=GPU,
    timeout=RUN_TIMEOUT_S,
    retries=0,
    volumes=RUN_VOLUMES,
    # The platform-side half of the concurrency limit. The dispatcher already
    # keeps its window this wide; this is what makes a mistake (or a second
    # dispatch started by hand) queue on the server instead of exceeding the
    # workspace's GPU headroom.
    max_containers=MAX_CONCURRENT_GPUS,
    env=UV_RUNTIME_ENV,
)
def run_design(
    spec_yaml: str,
    aux_files: dict[str, bytes],
    protocol: str,
    num_designs: int,
    budget: int,
    extra_args: list[str] | None = None,
    extra_spec_paths: list[str] | None = None,
    spec_relpath: str = SPEC_FILENAME,
    run_id: str = "",
    shard_id: str = "",
) -> dict[str, Any]:
    """Run one BoltzGen shard and return its designs and artifacts.

    retries=0 on purpose: a retry is another multi-hour H100 run, and because
    the diffusion step is not seedable the retry would not even reproduce the
    first attempt. Shards are the retry unit instead, and they are re-run
    deliberately from the manifest.

    With `run_id`/`shard_id` set, the finished artifacts are written to the run
    volume *before* they are returned. The return value is then a convenience
    for a driver that is still connected, not the only copy: a shard that
    finishes while the local client is gone is still a shard that is kept, and
    `collect` reads it back.
    """
    import os
    import tempfile
    import time

    function_started = time.time()

    check_protocol(protocol)
    extra = validate_extra_args(extra_args)
    # Normalise both sides before comparing: './x.yaml' and 'x.yaml' name the
    # same file on disk after materialize(), so they must match here too.
    aux_files = {safe_relpath(k).as_posix(): v for k, v in aux_files.items()}
    spec_rels = [safe_relpath(p).as_posix() for p in (extra_spec_paths or [])]
    missing = [p for p in spec_rels if p not in aux_files]
    if missing:
        raise BoltzGenInvocationError(
            f"extra_spec_paths not present in aux_files: {missing}; available: "
            f"{sorted(aux_files)}"
        )

    # Local container disk, not the volume: BoltzGen writes intermediates
    # continuously and the volumes exist for caches that must outlive the run.
    work = Path(tempfile.mkdtemp(prefix="tessiq-boltzgen-"))
    inputs = work / "inputs"
    output = work / "output"
    spec_path = materialize(inputs, spec_yaml, aux_files, spec_filename=spec_relpath)

    argv = build_run_argv(
        spec_paths=[str(spec_path), *[str(inputs / p) for p in spec_rels]],
        output_dir=str(output),
        protocol=protocol,
        num_designs=num_designs,
        budget=budget,
        extra_args=extra,
    )

    print(f"materialized {len(aux_files)} aux file(s) under {inputs}")
    for key in sorted(aux_files):
        print(f"  {key}  ({len(aux_files[key])} bytes)")

    started = time.time()
    code = stream_subprocess(argv, cwd=inputs)
    elapsed = time.time() - started
    if code != 0:
        raise RuntimeError(
            f"boltzgen run exited {code} after {elapsed / 60:.1f} min; argv was "
            f"{' '.join(argv)}"
        )

    # collect_outputs() can fail on a run that cost 24 H100-hours: a missing
    # column, an unexpected filename, or a return payload over the size cap.
    # `output` is on container-local disk and dies with the container, so the
    # tree is copied to the persistent volume before the error escapes --
    # otherwise the whole run is unrecoverable.
    try:
        result = collect_outputs(output)
    except Exception as exc:
        kept = _preserve_failed_run(output, protocol)
        raise RuntimeError(
            f"the BoltzGen run finished but its outputs could not be collected "
            f"({type(exc).__name__}: {exc}). The output tree has been copied to "
            f"{kept} on volume {WEIGHTS_VOLUME_NAME}; inspect it with "
            f"`modal volume ls {WEIGHTS_VOLUME_NAME} {kept}` rather than "
            f"re-running."
        ) from exc

    result["argv"] = argv
    result["protocol"] = protocol
    result["num_designs"] = num_designs
    result["budget"] = budget
    result["elapsed_s"] = round(elapsed, 1)
    result["gpu"] = GPU
    result["torch_cuda_device"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    result["run_id"] = run_id
    result["shard_id"] = shard_id

    # The run itself may have pulled further HF shards; keep them.
    weights_volume.commit()
    uv_volume.commit()

    # Billable time is the container's lifetime, which starts before this body
    # does: function_s excludes the image pull and the volume mount (and the
    # artifact upload below), so the cost-per-design it feeds is a floor, not
    # an estimate. It is set before the upload so that the copy kept on the
    # volume carries it too -- that copy is what a collected run is costed
    # from.
    result["function_s"] = round(time.time() - function_started, 1)

    if run_id and shard_id:
        result["run_store_path"] = persist_shard(result, run_id, shard_id)

    print(
        f"done in {elapsed / 60:.1f} min: {result['n_metrics_rows']} rows, "
        f"{result['n_ranked']} ranked designs, {result['artifact_bytes']} bytes"
    )
    return result


def safe_store_id(value: str, *, field: str) -> str:
    """Validate a run/shard id before it becomes a directory name.

    Both are generated locally, but they arrive over the wire and are used to
    build paths on a persistent volume, so they are checked rather than
    trusted.
    """
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise BoltzGenInvocationError(
            f"{field} {value!r} must be 1-128 characters of [A-Za-z0-9._-] and "
            f"start alphanumeric; it is used as a directory name on the run "
            f"volume"
        )
    return value


def persist_shard(
    result: Mapping[str, Any],
    run_id: str,
    shard_id: str,
    *,
    root: str = RUNS_MOUNT,
    commit: Callable[[], Any] | None = None,
) -> str:
    """Write one finished shard into the run store and mark it complete.

    The DONE marker is written last and committed last, so a shard that was
    interrupted half-way through its upload is never mistaken for one that can
    be skipped on resume.
    """
    import json
    import time

    dest = Path(root) / safe_store_id(run_id, field="run_id") / safe_store_id(
        shard_id, field="shard_id"
    )
    _persist(result, dest)
    (dest / SHARD_DONE_MARKER).write_text(
        json.dumps(
            {
                "shard_id": shard_id,
                "run_id": run_id,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "n_metrics_rows": result.get("n_metrics_rows"),
                "n_ranked": result.get("n_ranked"),
                "elapsed_s": result.get("elapsed_s"),
            },
            indent=2,
        )
    )
    (commit or runs_volume.commit)()
    print(f"shard {shard_id} persisted to {dest} on volume {RUNS_VOLUME_NAME}")
    return dest.as_posix()


def _preserve_failed_run(output: Path, protocol: str, dest_root: str = FAILED_RUN_DIR) -> str:
    """Copy a finished-but-uncollectable output tree onto the weights volume."""
    import shutil
    import time

    dest = Path(dest_root) / f"{time.strftime('%Y%m%dT%H%M%S')}-{protocol}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output, dest, dirs_exist_ok=True)
    except Exception as exc:  # never mask the original failure
        return f"<could not be preserved: {type(exc).__name__}: {exc}>"
    # Committed separately: the copy has already succeeded by this point, and a
    # commit failure must not be reported as the data having been lost.
    try:
        weights_volume.commit()
    except Exception as exc:
        return f"{dest.as_posix()} (uncommitted: {type(exc).__name__}: {exc})"
    return dest.as_posix()


def _import_pipeline_module(name: str) -> Any:
    """Import a pipeline/*.py module by file path.

    They are written as flat top-level modules (validate_target.py does
    `from config import ...`), so the pipeline directory goes on sys.path
    rather than being treated as a package.
    """
    import importlib
    import importlib.util

    pipeline_dir = str(REPO_ROOT / "pipeline")
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise BoltzGenInvocationError(
            f"could not import pipeline/{name}.py ({exc}). Expected it at "
            f"{REPO_ROOT / 'pipeline' / (name + '.py')}."
        ) from exc


def _parse_hotspots(text: str) -> list[int]:
    """Parse a residue list given inline or read out of a file.

    Comments are stripped so a residue list can carry its provenance ("# from
    the alanine scan, 2026-12-01") instead of being an unexplained row of
    integers.
    """
    out: list[int] = []
    for part in re.split(r"[,\s]+", re.sub(r"#[^\n]*", " ", text).strip()):
        if not part:
            continue
        if not re.fullmatch(r"-?\d+", part):
            raise BoltzGenInvocationError(
                f"--hotspots takes plain integers; got {part!r}. Write 123, not "
                f"'Y123' -- validate_target checks the residue identity for you."
            )
        out.append(int(part))
    if not out:
        raise BoltzGenInvocationError("--hotspots was empty")
    if len(set(out)) != len(out):
        dupes = sorted({h for h in out if out.count(h) > 1})
        raise BoltzGenInvocationError(f"--hotspots has duplicates: {dupes}")
    return out


def _designs_and_budget(
    bundle: SpecBundle, cfg: Any, num_designs_flag: int, budget_flag: int
) -> tuple[int, int]:
    """Resolve the two counts, preferring the CLI flag over the bundle.

    `budget` is the size of the final ranked set BoltzGen keeps per spec --
    how many of the designs it generates actually leave as candidates.

    A campaign with a `budget:` block states it: specgen sets it to n_designs,
    so the cross-format cut is made by pipeline/selection.py on the full
    candidate set rather than pre-truncated per format.

    The fallback for a campaign that does not is the campaign's `n_final`,
    which is better than BoltzGen's own default of 30 but is still the wrong
    quantity -- n_final sizes the SUBMITTED set, not the candidate pool, so it
    caps each format at 20-50 candidates however many designs were paid for.
    Declare a `budget:` block rather than relying on it.
    """
    n = num_designs_flag or bundle.num_designs or 0
    if n < 1:
        raise SystemExit(
            f"[FAIL] bundle {bundle.name or bundle.protocol!r} has no design "
            f"count; pass --num-designs. The upstream default is 10000, so it "
            f"is never assumed here."
        )
    k = budget_flag or bundle.budget or min(n, int(getattr(cfg, "n_final", 0) or 0))
    if k < 1:
        raise SystemExit(
            f"[FAIL] bundle {bundle.name or bundle.protocol!r} has no budget and "
            f"the config sets no n_final; pass --budget."
        )
    return int(n), int(min(k, n))


ARTIFACT_GROUPS: tuple[str, ...] = (
    "ranked",
    "esmfold2_scores",
    "esmfold2_cif",
    "refold_cif",
)
ARTIFACT_FILES: tuple[str, ...] = (
    "all_designs_metrics.csv",
    "sequences.json",
    SHARD_RECORD_FILENAME,
)


def _persist(result: Mapping[str, Any], dest: Path) -> None:
    """Write one shard's artifacts into `dest`, replacing what was there.

    Replacing, not adding to: a shard can be run a second time -- deliberately
    with --only-shards, or because a retry of the whole run reached it -- and
    each attempt numbers its designs from 1. Since the diffusion step is not
    seedable, attempt 2's `rank1_design_0003.cif` is a different design from
    attempt 1's `rank1_design_0007.cif`, and leaving both behind gives the
    merged ranked index two rank-1 entries for one shard while the metrics CSV
    (which is rewritten wholesale) describes only the second attempt.

    Only the files and directories this function owns are cleared.
    """
    import json
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    for group in ARTIFACT_GROUPS:
        shutil.rmtree(dest / group, ignore_errors=True)
    for name in (*ARTIFACT_FILES, SHARD_DONE_MARKER):
        (dest / name).unlink(missing_ok=True)
    (dest / "all_designs_metrics.csv").write_bytes(result["metrics_csv"])
    (dest / "sequences.json").write_text(json.dumps(result["sequences"], indent=2))
    # run.json is the human-readable provenance record; the bulky and the
    # already-written-elsewhere keys are left out of it.
    skip = {
        "metrics_csv",
        "metrics_rows",
        "ranked_designs",
        "esmfold2_scores",
        "esmfold2_cif",
        "refold_cif",
        "sequences",
    }
    (dest / "run.json").write_text(
        json.dumps(
            {k: v for k, v in result.items() if k not in skip}
            | {"ranked": [{"rank": d["rank"], "design_id": d["design_id"]}
                          for d in result.get("ranked_designs") or []]},
            indent=2,
            default=str,
        )
    )
    for group, suffix in (("esmfold2_scores", ".npz"), ("esmfold2_cif", ".cif"),
                          ("refold_cif", ".cif")):
        sub = dest / group
        blobs = result.get(group) or {}
        if blobs:
            sub.mkdir(parents=True, exist_ok=True)
        for design_id, blob in blobs.items():
            (sub / f"{design_id}{suffix}").write_bytes(blob)
    ranked_dir = dest / "ranked"
    for entry in result.get("ranked_designs") or []:
        ranked_dir.mkdir(parents=True, exist_ok=True)
        (ranked_dir / entry["filename"]).write_bytes(entry["cif"])
    print(f"wrote artifacts to {dest}")


# --- detachment ------------------------------------------------------------


def detached_from_argv(argv: Sequence[str] | None = None) -> bool:
    """True when this process was started as `modal run --detach`.

    There is no public way to ask a running App whether it is detached
    (`RunningApp` does not carry the flag), and the answer decides whether it
    is safe to put hours of H100 time in flight, so it is read off the command
    line that started the CLI. Only the arguments *before* the app file are
    considered: `--detach` is an option on `modal run` itself, and a campaign
    flag that happened to contain the word is not a promise about anything.
    """
    args = list(sys.argv if argv is None else argv)
    for arg in args[1:]:
        if arg.endswith(".py") or "::" in arg:
            break
        if arg in ("-d", "--detach"):
            return True
    return False


def require_detached(allow_attached: bool = False, argv: Sequence[str] | None = None) -> bool:
    """Refuse to start GPU work that a local network blip could kill.

    An attached `modal run` ties the App's life to this process: when the
    laptop's connection dropped mid-run, three concurrent jobs died with it
    and took ~24 minutes of H100 progress that had already been paid for. A
    detached App survives the client, so detaching is the default and running
    attached has to be asked for.
    """
    detached = detached_from_argv(argv)
    if detached or allow_attached:
        return detached
    raise SystemExit(
        "[FAIL] refusing to dispatch from an attached client.\n"
        "  An attached `modal run` stops the App when this process dies, so a\n"
        "  dropped connection kills every GPU in flight and throws away the\n"
        "  work already paid for. Run it detached:\n"
        "\n"
        "      make boltzgen            # already detached\n"
        "      modal run --detach modal/app_boltzgen.py --config <yaml>\n"
        "\n"
        "  --allow-attached overrides this for a deliberate short foreground\n"
        "  run (a --dry-run never needs it)."
    )


def new_run_id(now: Callable[[], float] | None = None) -> str:
    """A sortable, collision-resistant id for one dispatch.

    It names the directory on the run volume, so resume and collect are both
    'the same run id as before' rather than 'whatever was most recent'.
    """
    import random
    import time

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(None if now is None else now()))
    return f"{stamp}-{random.randrange(16**4):04x}"


# --- the dispatch window ---------------------------------------------------


@dataclass
class ShardState:
    """What is known about one shard, and all that a reader needs to act.

    `status` is the legibility requirement: with ten things in flight, a
    summary that says "something failed" is useless. Every shard ends as
    exactly one of done / failed / reused, carries its own error text, and is
    named by an id that goes straight into the resume command.
    """

    plan: ShardPlan
    status: str = "pending"
    call_id: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    function_s: float = 0.0
    n_metrics_rows: int = 0
    n_ranked: int = 0
    # False only for a reused shard whose own run.json could not be read: its
    # designs are intact, its GPU time is unknown, and the summary says so
    # instead of folding a zero into the cost per design.
    stats_known: bool = True

    @property
    def shard_id(self) -> str:
        return self.plan.shard_id

    def record(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "name": self.plan.name,
            "protocol": self.plan.protocol,
            "index": self.plan.index,
            "n_shards": self.plan.n_shards,
            "num_designs": self.plan.num_designs,
            "budget": self.plan.budget,
            "status": self.status,
            "call_id": self.call_id,
            "error": self.error,
            "elapsed_s": self.elapsed_s,
            "function_s": self.function_s,
            "n_metrics_rows": self.n_metrics_rows,
            "n_ranked": self.n_ranked,
            "stats_known": self.stats_known,
        }


def run_shards(
    plans: Sequence[ShardPlan],
    *,
    spawn: Callable[[ShardPlan], Any],
    persist: Callable[[ShardPlan, Mapping[str, Any]], None],
    max_concurrency: int = MAX_CONCURRENT_GPUS,
    poll_interval_s: float = POLL_INTERVAL_S,
    heartbeat_s: float = HEARTBEAT_EVERY_S,
    echo: Callable[[str], None] = print,
    sleep: Callable[[float], None] | None = None,
    now: Callable[[], float] | None = None,
    states_out: list[ShardState] | None = None,
) -> list[ShardState]:
    """Run every shard, at most `max_concurrency` at a time, and report.

    `spawn` returns a handle with `.object_id` and `.get(timeout=...)`; that is
    `Function.spawn`'s contract, and it is injected so the scheduler itself is
    testable and measurable without a GPU.

    Three properties this function exists for:

      * The window is enforced here, so work over the limit waits locally and
        visibly instead of queueing on the server where nobody is looking.
      * One shard's failure is one shard's failure. It is recorded and the
        others are left to finish, because cancelling them would throw away
        GPU time that has already been spent.
      * Each shard is handed to `persist` the moment it lands, rather than at
        the end, so an interrupted run keeps every shard that finished.

    `states_out`, if given, is filled with the live `ShardState` objects
    before anything is dispatched. They are mutated in place, so a caller can
    write a manifest from inside `persist` that describes the run as it stands
    rather than as it was planned.
    """
    import time

    sleep = time.sleep if sleep is None else sleep
    now = time.monotonic if now is None else now

    if max_concurrency < 1:
        raise BoltzGenInvocationError(
            f"max_concurrency must be >= 1, got {max_concurrency}"
        )

    states = {p.shard_id: ShardState(plan=p) for p in plans}
    if states_out is not None:
        states_out.extend(states[p.shard_id] for p in plans)
    queue = list(plans)
    inflight: dict[str, Any] = {}
    transient: dict[str, int] = {}
    started_at: dict[str, float] = {}
    last_heartbeat = now()
    t0 = now()

    while queue or inflight:
        while queue and len(inflight) < max_concurrency:
            plan = queue.pop(0)
            state = states[plan.shard_id]
            try:
                call = spawn(plan)
            except Exception as exc:  # noqa: BLE001 -- one shard, not the run
                state.status = "failed"
                state.error = f"spawn: {type(exc).__name__}: {exc}"
                echo(f"[{plan.shard_id}] FAILED to dispatch: {state.error}")
                continue
            state.status = "running"
            state.call_id = str(getattr(call, "object_id", "") or "")
            inflight[plan.shard_id] = call
            started_at[plan.shard_id] = now()
            echo(
                f"[{plan.shard_id}] dispatched to {GPU}: "
                f"num_designs={plan.num_designs} budget={plan.budget} "
                f"call={state.call_id or '<none>'}"
            )

        progressed = False
        for shard_id, call in list(inflight.items()):
            state = states[shard_id]
            try:
                result = call.get(timeout=0)
            except OUTPUT_GONE_ERRORS as exc:
                inflight.pop(shard_id, None)
                progressed = True
                state.status = "failed"
                state.error = (
                    f"{type(exc).__name__}: {exc} -- the result is no longer "
                    f"retrievable; the shard's artifacts may still be on "
                    f"volume {RUNS_VOLUME_NAME}, see `collect`"
                )
                echo(f"[{shard_id}] FAILED: {state.error}")
                continue
            except PENDING_ERRORS:
                continue
            except TRANSIENT_POLL_ERRORS as exc:
                # The shard itself is unaffected by a network hiccup on this
                # side, and it is still running and still billing, so treat a
                # transport error as "ask again" rather than as a dead shard.
                # Bounded, because a connection that never comes back must not
                # leave the dispatcher polling for ever.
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
                echo(f"[{shard_id}] FAILED after {(now() - started_at[shard_id]) / 60:.1f} min: {state.error}")
                continue

            inflight.pop(shard_id, None)
            transient.pop(shard_id, None)
            progressed = True
            state.elapsed_s = float(result.get("elapsed_s") or 0.0)
            state.function_s = float(result.get("function_s") or 0.0)
            state.n_metrics_rows = int(result.get("n_metrics_rows") or 0)
            state.n_ranked = int(result.get("n_ranked") or 0)
            # Marked done before `persist` runs, not after: the shard really is
            # finished at this point -- its artifacts are already committed to
            # the run volume -- and `persist` only makes the local copy. A
            # manifest written from inside that callback would otherwise
            # describe this shard as still running, which is exactly the
            # situation the manifest exists to report on.
            state.status = "done"
            try:
                persist(state.plan, result)
            except Exception as exc:  # noqa: BLE001
                state.status = "failed"
                state.error = f"persist: {type(exc).__name__}: {exc}"
                echo(f"[{shard_id}] FINISHED but could not be written locally: {state.error}")
                continue
            done = sum(1 for s in states.values() if s.status in ("done", "reused"))
            echo(
                f"[{shard_id}] done in {state.elapsed_s / 60:.1f} min: "
                f"{state.n_metrics_rows} rows, {state.n_ranked} ranked "
                f"({done}/{len(states)} shards complete, "
                f"{len(inflight)} running, {len(queue)} waiting)"
            )

        if inflight and not progressed:
            if now() - last_heartbeat >= heartbeat_s:
                last_heartbeat = now()
                oldest = max(
                    (now() - started_at[s] for s in inflight), default=0.0
                )
                echo(
                    f"... {len(inflight)} shard(s) running, {len(queue)} waiting, "
                    f"{(now() - t0) / 60:.1f} min elapsed, longest shard "
                    f"{oldest / 60:.1f} min: {sorted(inflight)}"
                )
            sleep(poll_interval_s)

    return [states[p.shard_id] for p in plans]


def _restore_shard_stats(state: ShardState, shard_dir: Path) -> bool:
    """Read a reused shard's own run.json back into its state.

    A resumed run's summary and manifest are costed from these numbers, so a
    reused shard that reported zeros would make the campaign look cheaper per
    design the more of it was reused -- the opposite of the truth.

    Returns False if the record cannot be read. That is not fatal: the shard's
    designs are still there and still belong in the merge, it is only the cost
    accounting that is incomplete, and `stats_known` says so rather than
    quietly reporting a zero.
    """
    import json

    record = Path(shard_dir) / SHARD_RECORD_FILENAME
    try:
        data = json.loads(record.read_text())
    except (OSError, ValueError):
        return False
    state.elapsed_s = float(data.get("elapsed_s") or 0.0)
    state.function_s = float(data.get("function_s") or 0.0)
    state.n_metrics_rows = int(data.get("n_metrics_rows") or 0)
    state.n_ranked = int(data.get("n_ranked") or 0)
    return True


def render_summary(states: Sequence[ShardState], *, wall_clock_s: float) -> str:
    """The end-of-run table: what ran, what it cost, and what to re-run.

    `gpu time` and `gpu per design` are the whole run's, reused shards
    included: a resume that re-ran one shard of nine still cost nine shards'
    worth of GPU, and reporting only this invocation's would understate the
    campaign.
    """
    gpu_s = sum(s.function_s for s in states)
    designs = sum(s.plan.num_designs for s in states if s.status in ("done", "reused"))
    lines = [
        "",
        f"{'shard':<24} {'status':<8} {'designs':>7} {'rows':>6} {'ranked':>6} {'min':>7}",
    ]
    for s in states:
        lines.append(
            f"{s.shard_id:<24} {s.status:<8} {s.plan.num_designs:>7} "
            f"{s.n_metrics_rows:>6} {s.n_ranked:>6} {s.elapsed_s / 60:>7.1f}"
        )
    lines.append("")
    lines.append(f"wall clock      {wall_clock_s / 60:.1f} min")
    lines.append(f"gpu time        {gpu_s / 3600:.2f} GPU-hours (sum over shards)")
    if designs:
        lines.append(
            f"gpu per design  {gpu_s / designs:.1f} GPU-seconds "
            f"({designs} designs generated)"
        )
    unknown = [s for s in states if not s.stats_known]
    if unknown:
        lines.append(
            f"gpu time is a lower bound: {len(unknown)} reused shard(s) could "
            f"not be costed ({', '.join(s.shard_id for s in unknown)})"
        )
    skipped = [s for s in states if s.status == "skipped"]
    if skipped:
        lines.append("")
        lines.append(
            f"{len(skipped)} shard(s) were neither selected nor already "
            f"finished, so they have never run and are NOT in the merged "
            f"per-format view: {', '.join(s.shard_id for s in skipped)}"
        )
    failed = [s for s in states if s.status == "failed"]
    if failed:
        lines.append("")
        lines.append(f"{len(failed)} shard(s) failed:")
        for s in failed:
            lines.append(f"  {s.shard_id}: {s.error}")
    return "\n".join(lines)


# --- run store / manifest --------------------------------------------------


def manifest_dir(out_root: Path, campaign: str, run_id: str) -> Path:
    return Path(out_root) / campaign / "boltzgen" / run_id


def write_manifest(
    path: Path,
    *,
    run_id: str,
    campaign: str,
    config: str,
    states: Sequence[ShardState],
    detached: bool,
    max_concurrency: int,
    wall_clock_s: float,
    app_id: str = "",
) -> Path:
    """Record the run so it can be followed, collected or resumed later.

    This is the file that makes a detached dispatch usable: it holds every
    shard's id, its Modal call id and its outcome, which is what `collect`
    re-attaches to after the client that started the run is gone.
    """
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "campaign": campaign,
        "config": config,
        "app_name": APP_NAME,
        "app_id": app_id,
        "detached": detached,
        "gpu": GPU,
        "max_concurrency": max_concurrency,
        "runs_volume": RUNS_VOLUME_NAME,
        "wall_clock_s": round(wall_clock_s, 1),
        "gpu_seconds": round(sum(s.function_s for s in states), 1),
        "shards": [s.record() for s in states],
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def read_manifest(path: Path) -> dict[str, Any]:
    import json

    text = Path(path).read_text()
    data = json.loads(text)
    if not isinstance(data, dict) or "shards" not in data:
        raise BoltzGenInvocationError(f"{path} is not a dispatch manifest")
    return data


def completed_shards(run_id: str, *, volume: Any = None, echo: Callable[[str], None] = print) -> set[str]:
    """Shard ids that the run volume says are finished and complete.

    Only a DONE marker counts. It is written after every artifact and
    committed last, so a shard that was interrupted mid-upload is re-run
    rather than silently half-collected.
    """
    vol = runs_volume if volume is None else volume
    safe_store_id(run_id, field="run_id")
    out: set[str] = set()
    try:
        entries = vol.listdir(f"{run_id}", recursive=True)
    except Exception as exc:  # noqa: BLE001 -- a missing run is not an error
        echo(f"note: run store has nothing for {run_id} yet ({type(exc).__name__}: {exc})")
        return out
    for entry in entries:
        rel = PurePosixPath(str(getattr(entry, "path", entry)))
        parts = rel.parts
        if parts and parts[-1] == SHARD_DONE_MARKER and len(parts) >= 2:
            out.add(parts[-2])
    return out


def download_shard(
    run_id: str,
    shard_id: str,
    dest: Path,
    *,
    volume: Any = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Copy one finished shard off the run volume into `dest`.

    This is the path that pays off detaching: the designs are fetched from the
    volume, so whether the client that dispatched them is still alive does not
    matter.
    """
    vol = runs_volume if volume is None else volume
    safe_store_id(run_id, field="run_id")
    safe_store_id(shard_id, field="shard_id")
    prefix = f"{run_id}/{shard_id}"
    entries = vol.listdir(prefix, recursive=True)
    dest = Path(dest)
    n = 0
    for entry in entries:
        if DIRECTORY_ENTRY is not None and getattr(entry, "type", None) == DIRECTORY_ENTRY:
            continue
        remote = str(getattr(entry, "path", entry))
        rel = PurePosixPath(remote)
        try:
            rel = rel.relative_to(prefix)
        except ValueError:
            rel = PurePosixPath(rel.name)
        if rel.name == SHARD_DONE_MARKER:
            continue
        target = dest / Path(*rel.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            for chunk in vol.read_file(remote):
                fh.write(chunk)
        n += 1
    echo(f"[{shard_id}] collected {n} file(s) from volume {RUNS_VOLUME_NAME} into {dest}")
    return n


# --- merging shards back into one per-format view --------------------------


def merge_metrics_csv(shard_dirs: Mapping[str, Path]) -> str:
    """Concatenate the shards' metrics CSVs under one `shard_id` column.

    Each shard's own CSV is kept verbatim beside it; this derived file exists
    so that one format reads as one table again. The header is the UNION of the
    shards' columns, with missing cells filled empty: BoltzGen emits
    content-dependent auxiliary columns (a liability_* family appears only when
    a design carries that liability; designfolding-* only when a shard ran that
    refold step), so shards of the SAME protocol legitimately differ in their
    auxiliary columns. Requiring identical headers dropped whole formats on a
    real sharded run. The core columns every shard shares (id, designed_sequence,
    the scores the candidate builder reads) are present in all shards and are
    unaffected by the union.
    """
    import csv
    import io

    header: list[str] = []
    seen: set[str] = set()
    tables: list[tuple[str, list[str], list[list[str]]]] = []
    for shard_id, directory in sorted(shard_dirs.items()):
        path = Path(directory) / "all_designs_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"{shard_id}: no metrics CSV at {path}")
        # keep_default_na has no analogue here on purpose: the csv module does
        # not interpret values at all, so the NA-as-NaN trap cannot fire.
        reader = csv.reader(io.StringIO(path.read_text()))
        shard_rows = list(reader)
        if not shard_rows:
            raise ValueError(f"{shard_id}: metrics CSV {path} is empty")
        shard_header = shard_rows[0]
        for col in shard_header:
            if col not in seen:
                seen.add(col)
                header.append(col)
        tables.append((shard_id, shard_header, shard_rows[1:]))

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["shard_id", *header])
    for shard_id, shard_header, body in tables:
        index = {c: i for i, c in enumerate(shard_header)}
        for row in body:
            unified = [
                row[index[c]] if c in index and index[c] < len(row) else ""
                for c in header
            ]
            writer.writerow([shard_id, *unified])
    return buf.getvalue()


def merge_sequences(shard_dirs: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Merge the shards' sequences.json, namespacing the design ids.

    BoltzGen numbers designs from 1 inside each run, so two shards both have a
    `design_0001`. The merged key is `<shard_id>/<design_id>` and the shard is
    recorded in the row, which keeps every design traceable to the container
    that made it.
    """
    import json

    out: dict[str, dict[str, Any]] = {}
    for shard_id, directory in sorted(shard_dirs.items()):
        path = Path(directory) / "sequences.json"
        if not path.exists():
            raise FileNotFoundError(f"{shard_id}: no sequences.json at {path}")
        data = json.loads(path.read_text())
        for design_id, row in data.items():
            key = f"{shard_id}/{design_id}"
            if key in out:
                raise ValueError(f"duplicate merged design id {key}")
            out[key] = dict(row) | {"shard_id": shard_id, "design_id": design_id}
    return out


def merge_ranked_index(shard_dirs: Mapping[str, Path]) -> list[dict[str, Any]]:
    """Index every shard's ranked CIFs without renaming any of them.

    The `rank<K>_<id>.cif` filenames are the documented output layout, so they
    are left exactly as BoltzGen wrote them and disambiguated by directory
    instead. `rank` stays per-shard: the real cross-format cut is made
    downstream on scores, not on these ranks.
    """
    out: list[dict[str, Any]] = []
    for shard_id, directory in sorted(shard_dirs.items()):
        ranked_dir = Path(directory) / "ranked"
        for cif in sorted(ranked_dir.glob("rank*.cif")) if ranked_dir.is_dir() else []:
            rank, design_id = parse_ranked_cif_name(cif.name)
            out.append(
                {
                    "shard_id": shard_id,
                    "rank": rank,
                    "design_id": design_id,
                    "merged_id": f"{shard_id}/{design_id}",
                    "path": cif.as_posix(),
                }
            )
    out.sort(key=lambda d: (d["shard_id"], d["rank"]))
    return out


def write_merged_view(format_dir: Path, shard_dirs: Mapping[str, Path]) -> dict[str, Any]:
    """Write the per-format merged view over the shard directories.

    Derived, never authoritative: the shards' own files are untouched, so the
    raw output of every container is still exactly what BoltzGen wrote.
    """
    import json

    format_dir = Path(format_dir)
    format_dir.mkdir(parents=True, exist_ok=True)
    csv_text = merge_metrics_csv(shard_dirs)
    sequences = merge_sequences(shard_dirs)
    ranked = merge_ranked_index(shard_dirs)
    (format_dir / "all_designs_metrics.csv").write_text(csv_text)
    (format_dir / "sequences.json").write_text(json.dumps(sequences, indent=2))
    (format_dir / "ranked_index.json").write_text(json.dumps(ranked, indent=2))
    summary = {
        "shards": sorted(shard_dirs),
        "n_metrics_rows": max(0, len(csv_text.strip().splitlines()) - 1),
        "n_sequences": len(sequences),
        "n_ranked": len(ranked),
    }
    (format_dir / "shards.json").write_text(json.dumps(summary, indent=2))
    print(
        f"merged {len(shard_dirs)} shard(s) into {format_dir}: "
        f"{summary['n_metrics_rows']} rows, {summary['n_ranked']} ranked designs"
    )
    return summary


def _metric_float(value: Any) -> float | None:
    """Coerce a metrics-table cell to float, or None if it is empty/missing.

    `boltzgen.data.parse.table.read_metrics_table` reads every column as a
    string (the whole point is protecting the `NA`-as-a-sequence trap), so
    numeric columns come back as strings even on the real GPU path -- not
    just in the local pandas fallback. Checked on an H100: `pipeline/
    selection.py`'s filter cascade compares `r.scrmsd < f.scrmsd` and raised
    `TypeError: '<' not supported between instances of 'str' and 'float'`
    the first time a real campaign reached the select stage.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return float(value)


def candidate_records_from_merged_view(
    format_dir: str | Path, binder_format: str
) -> list[dict[str, Any]]:
    """Build `DesignRecord`-shaped candidate dicts from `write_merged_view`'s output.

    Reads `sequences.json` / `ranked_index.json` back off disk rather than
    taking an in-memory result, because a sharded run's designs come from
    several containers merged together, not one dispatch() return value.
    Joined on `merged_id` (`<shard_id>/<design_id>`), the only key that is
    unique across shards -- a bare `design_id` collides between every
    container, since BoltzGen numbers designs from 1 inside each run.

    Carries the BoltzGen-native metrics that become the second opinion in
    the ranking -- `esmfold2_ipsae_min`, `design_ptm` -> `ptm`, `bb_rmsd_design`
    -> `scrmsd` (the binder chain's self-consistency RMSD) -- and
    `structure_path`, relative to the campaign directory.
    """
    import json

    format_dir = Path(format_dir)
    sequences = json.loads((format_dir / "sequences.json").read_text())
    ranked = json.loads((format_dir / "ranked_index.json").read_text())

    out: list[dict[str, Any]] = []
    missing: list[str] = []
    for entry in ranked:
        merged_id = entry["merged_id"]
        meta = sequences.get(merged_id)
        sequence = None
        if meta is not None:
            sequence = meta.get("designed_sequence") or meta.get("designed_chain_sequence")
        if not sequence:
            missing.append(merged_id)
            continue
        rec: dict[str, Any] = {
            "design_id": f"boltzgen_{binder_format}_{merged_id.replace('/', '_')}",
            "sequence": sequence,
            "binder_format": binder_format,
            "generator": "boltzgen",
            "structure_path": f"{binder_format}/{entry['shard_id']}/ranked/"
            f"{Path(entry['path']).name}",
        }
        esmfold2_ipsae_min = _metric_float(meta.get("esmfold2_ipsae_min"))
        if esmfold2_ipsae_min is not None:
            rec["esmfold2_ipsae_min"] = esmfold2_ipsae_min
        ptm = _metric_float(meta.get("design_ptm"))
        if ptm is not None:
            rec["ptm"] = ptm
        # scrmsd is the BINDER's self-consistency: the design chain's refolded
        # backbone vs its designed backbone. That is `bb_rmsd_design`, NOT
        # `bb_rmsd` (the whole-complex RMSD, dominated by target movement,
        # median ~14 A here). Reading bb_rmsd wrongly rejected all 588 BoltzGen
        # designs at the scrmsd<2.0 gate; bb_rmsd_design (median ~1.3 A) is the
        # metric the guide defines and BoltzGen's own filter_rmsd_design uses.
        scrmsd = _metric_float(meta.get("bb_rmsd_design"))
        if scrmsd is not None:
            rec["scrmsd"] = scrmsd
        out.append(rec)
    if missing:
        print(
            f"[warn] {len(missing)} ranked design(s) had no usable sequence in "
            f"the metrics table, skipped: {missing[:10]}"
            + (" ..." if len(missing) > 10 else "")
        )
    return out


def dispatch(
    config: str = "targets/pdl1.yaml",
    hotspots: str = "",
    protocol: str = "",
    spec: str = "",
    aux_root: str = "",
    num_designs: int = 0,
    budget: int = 0,
    extra_args: str = "",
    out: str = "out",
    dry_run: bool = False,
    shards: int = 0,
    designs_per_shard: int = DESIGNS_PER_SHARD,
    max_concurrency: int = MAX_CONCURRENT_GPUS,
    run_id: str = "",
    only_shards: str = "",
    allow_attached: bool = False,
    collect_only: bool = False,
) -> None:
    """Validate locally, then dispatch to the H100. Refuses to dispatch on error.

    Every format runs at the same time, and each format is split across
    containers, up to --max-concurrency GPUs at once. The run is identified by
    a --run-id; pass the same one again to resume, and only the shards that
    did not finish are re-run:

        make boltzgen                                     # detached, sharded
        make boltzgen-resume RUN=20261129T010203Z-1a2b     # re-run what failed
        make boltzgen-collect RUN=20261129T010203Z-1a2b    # fetch from volume

    --collect-only skips dispatching entirely and only fetches a previous
    run's finished shards off the run volume, which is how a run whose client
    died is recovered.

    --shards N forces N shards per format (N=1 reproduces the old
    one-container-per-format behaviour, which is what the before/after
    measurement compares against).

    --hotspots overrides the config's residue list without editing the YAML, as
    either the residues themselves or a file holding them (comments allowed):

        modal run modal/app_boltzgen.py --config targets/pdl1.yaml \
            --hotspots 56,113,122,123,124
        modal run modal/app_boltzgen.py --config targets/pdl1.yaml \
            --hotspots targets/my_residues.txt

    The residues are read in whatever `target.numbering` the config declares,
    and the validation table printed before dispatch shows each one's residue
    identity and converted BoltzGen index -- check it.

    --spec/--aux-root bypass specgen entirely and submit a hand-written BoltzGen
    YAML plus the directory holding its structures and scaffolds.

    --resume recovers a dispatch a local crash or network drop interrupted
    between the GPU call finishing and this process persisting it -- every
    dispatch below is spawned rather than called directly, and its call id
    saved to disk first, for exactly this reason (2026-11-28 incident: a
    local network drop killed three concurrent dispatches, and without
    --detach that also stopped the remote GPU work, losing real progress).
    """
    import dataclasses

    if collect_only:
        # Nothing to validate and nothing to build: this is a pure fetch of a
        # run that was already dispatched and validated.
        collect(config=config, run_id=run_id, out=out)
        return

    cfg_module = _import_pipeline_module("config")
    vt = _import_pipeline_module("validate_target")

    config_path = Path(config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path

    try:
        cfg = cfg_module.load_config(config_path)
    except cfg_module.ConfigError as exc:
        raise SystemExit(f"[FAIL] config error: {exc}")

    out_root = Path(out)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root

    if hotspots:
        # --hotspots takes either the residues themselves or a file holding
        # them, so a finished epitope study can be dropped in as a file without
        # editing the campaign YAML.
        source = Path(hotspots)
        if not source.is_absolute():
            source = REPO_ROOT / source
        text = source.read_text() if source.is_file() else hotspots
        new = _parse_hotspots(text)
        # dataclasses.replace() runs no validation, so the consistency checks
        # load_config() applies to `hotspots` have to be re-applied here or an
        # uploaded residue list can produce a config load_config would reject.
        clash = sorted(set(new) & set(cfg.avoid))
        if clash:
            raise SystemExit(
                f"[FAIL] uploaded hotspots {clash} are also listed under "
                f"'avoid' in {config_path}. Remove them from one list or the "
                f"other -- the campaign cannot both target and avoid a residue."
            )
        print(
            f"overriding config hotspots {cfg.hotspots} with {new}, interpreted "
            f"as '{cfg.numbering}' numbering "
            f"(from {source if source.is_file() else '--hotspots'})"
        )
        cfg = dataclasses.replace(cfg, hotspots=new)

    try:
        report = vt.validate(cfg)
    except cfg_module.ConfigError as exc:
        raise SystemExit(f"[FAIL] {exc}")
    print(vt.render(report, cfg))

    if not report.ok:
        raise SystemExit(
            "[FAIL] target validation failed; refusing to dispatch. An H100 run "
            "aimed at the wrong residues scores just as well as a correct one."
        )

    # Say what survival rate this run's scale was derived from. A campaign
    # whose budget assumed a stale rate is the one failure mode the derivation
    # cannot catch by itself, so every dispatch records the assumption.
    if getattr(cfg, "budget", None) is not None:
        print(f"\n{cfg.budget.explain()}")
        print(
            f"  wide path (this dispatch): {cfg.budget.share('boltzgen')} "
            f"candidate(s); deep path (modal/app_mosaic.py): "
            f"{cfg.budget.share('mosaic')}"
        )

    extra = validate_extra_args([a for a in re.split(r"\s+", extra_args.strip()) if a])

    if spec:
        spec_path = Path(spec)
        if not spec_path.is_absolute():
            spec_path = REPO_ROOT / spec_path
        if not spec_path.exists():
            raise SystemExit(f"[FAIL] --spec not found: {spec_path}")
        root = Path(aux_root) if aux_root else spec_path.parent
        if not root.is_absolute():
            root = REPO_ROOT / root
        try:
            resolved_protocol = check_protocol(
                protocol or protocol_for_format(cfg.binders[0].format)
            )
            bundles = [
                SpecBundle(
                    protocol=resolved_protocol,
                    spec_yaml=spec_path.read_text(),
                    aux_files=collect_aux_files(root, exclude=[spec_path]),
                    # Not spec_path.name: the spec must land at the same
                    # position in the uploaded tree that it occupies under
                    # --aux-root, or BoltzGen resolves its relative `path:`
                    # entries against the wrong directory.
                    spec_relpath=spec_relpath_under(spec_path, root),
                    name=spec_path.stem,
                )
            ]
        except BoltzGenInvocationError as exc:
            raise SystemExit(f"[FAIL] {exc}")
    else:
        specgen = _import_pipeline_module("specgen")
        if not hasattr(specgen, "write_specs"):
            raise SystemExit(
                "[FAIL] pipeline/specgen.py has no write_specs(cfg, report, outdir). "
                "Either restore it, or hand-write a BoltzGen spec and pass "
                "--spec <file> --aux-root <dir>."
            )
        stage = out_root / cfg.name / "specs"
        try:
            spec_files = specgen.write_specs(cfg, report, stage)
        except (specgen.SpecError, cfg_module.ConfigError) as exc:
            raise SystemExit(f"[FAIL] specgen: {exc}")
        print(specgen.render_specs(spec_files))
        bundles = [bundle_from_spec_file(sf) for sf in spec_files]

    if not bundles:
        raise SystemExit("[FAIL] no spec bundles to run")

    print()
    by_name: dict[str, SpecBundle] = {}
    requests: list[tuple[str, str, int, int]] = []
    for b in bundles:
        n, k = _designs_and_budget(b, cfg, num_designs, budget)
        name = b.name or b.protocol
        by_name[name] = b
        requests.append((name, b.protocol, n, k))
        print(
            f"  {name:<24} protocol={b.protocol} "
            f"num_designs={n} budget={k} aux={len(b.aux_files)}"
        )

    try:
        plans = plan_shards(
            requests,
            max_shards=max_concurrency,
            designs_per_shard=designs_per_shard,
            shards_per_format=shards,
        )
    except BoltzGenInvocationError as exc:
        raise SystemExit(f"[FAIL] {exc}")

    # `selected` is what may be dispatched; `plans` stays whole. Narrowing the
    # plan itself would drop the run's other shards from the manifest and from
    # the merge, which would rewrite the per-format view with a fraction of
    # the campaign -- on the exact command the failure message recommends.
    selected = {p.shard_id for p in plans}
    if only_shards:
        wanted = {s.strip() for s in re.split(r"[,\s]+", only_shards) if s.strip()}
        unknown = sorted(wanted - selected)
        if unknown:
            raise SystemExit(
                f"[FAIL] --only-shards names shard(s) that this plan does not "
                f"contain: {unknown}. The plan is {sorted(selected)}. A shard id "
                f"depends on the shard count, so pass the same --shards / "
                f"--designs-per-shard the original run used."
            )
        selected = wanted
        if run_id:
            print(
                f"\n--only-shards: dispatching {sorted(selected)}. The rest of "
                f"run {run_id} is taken from the run volume where it finished, "
                f"so the merged per-format view still describes the whole run."
            )
        else:
            print(
                "\nNOTE: --only-shards without --run-id starts a new run, so "
                "nothing else exists to merge with and the merged per-format "
                "view will describe only the selected shard(s). To re-run part "
                "of an existing run and keep the rest, pass that run's "
                "--run-id as well."
            )

    print()
    print(render_plan(plans, max_concurrency=max_concurrency, selected=selected))

    if dry_run:
        print()
        print("--dry-run: validated and specs built, nothing dispatched.")
        return

    detached = require_detached(allow_attached)
    if not detached:
        print(
            "\nWARNING: running attached (--allow-attached). If this client "
            "dies, every GPU in flight dies with it."
        )

    resuming = bool(run_id)
    run_id = safe_store_id(run_id or new_run_id(), field="run_id")
    already = completed_shards(run_id) if resuming else set()
    if resuming:
        print(
            f"\nresuming run {run_id}: {len(already)} shard(s) already complete "
            f"on volume {RUNS_VOLUME_NAME}"
        )

    run_dir = manifest_dir(out_root, cfg.name, run_id)
    manifest = run_dir / "manifest.json"
    shard_root = run_dir / "shards"

    print(f"\nrun id   {run_id}")
    print(f"manifest {manifest}")
    if app.app_id:
        # The run outlives this terminal, so say how to watch it from another
        # one. Both commands are also recorded in the manifest.
        print(f"watch    modal app logs {app.app_id}")
        print(f"         https://modal.com/id/{app.app_id}")
    print(
        f"resume   modal run --detach modal/app_boltzgen.py --config {config} "
        f"--run-id {run_id}"
    )
    print(
        f"collect  modal run modal/app_boltzgen.py --config {config} "
        f"--run-id {run_id} --collect-only"
    )
    print()

    import time

    started = time.monotonic()
    states: list[ShardState] = []

    def _spawn(plan: ShardPlan) -> Any:
        # The spec and its structures are uploaded once per shard rather than
        # once per format. They are the same few hundred KB the single call
        # uploaded (MAX_AUX_TOTAL_BYTES caps them at 64 MB), against hours of
        # H100 time saved, so the duplication is left alone.
        bundle = by_name[plan.name]
        return run_design.spawn(
            spec_yaml=bundle.spec_yaml,
            aux_files=bundle.aux_files,
            protocol=plan.protocol,
            num_designs=int(plan.num_designs),
            budget=int(plan.budget),
            extra_args=extra,
            extra_spec_paths=list(bundle.extra_spec_paths),
            spec_relpath=bundle.spec_relpath,
            run_id=run_id,
            shard_id=plan.shard_id,
        )

    def _persist_one(plan: ShardPlan, result: Mapping[str, Any]) -> None:
        _persist(result, shard_root / plan.shard_id)
        # The manifest is rewritten on every shard rather than at the end, so
        # that a run interrupted half-way still records what finished and what
        # has to be re-run.
        write_manifest(
            manifest,
            run_id=run_id,
            campaign=cfg.name,
            config=config,
            states=states,
            detached=detached,
            max_concurrency=max_concurrency,
            wall_clock_s=time.monotonic() - started,
            app_id=str(app.app_id or ""),
        )

    # A shard named on --only-shards is re-run even if the volume says it
    # finished: naming it is the way to ask for that. Everything else that
    # finished is reused, whether or not this invocation selected it, so the
    # merge below still sees the whole run.
    pending_ids = {
        p.shard_id
        for p in plans
        if p.shard_id in selected and (bool(only_shards) or p.shard_id not in already)
    }
    reused_ids = {p.shard_id for p in plans if p.shard_id in already} - pending_ids
    pending_plans = [p for p in plans if p.shard_id in pending_ids]
    reused = [p for p in plans if p.shard_id in reused_ids]
    skipped = [p for p in plans if p.shard_id not in pending_ids | reused_ids]
    for plan in reused:
        dest = shard_root / plan.shard_id
        state = ShardState(plan=plan, status="reused")
        try:
            if not (dest / SHARD_RECORD_FILENAME).exists():
                download_shard(run_id, plan.shard_id, dest)
        except Exception as exc:  # noqa: BLE001
            state.status = "failed"
            state.error = f"collect: {type(exc).__name__}: {exc}"
        else:
            # Without this a resumed run reports its reused shards as zero
            # rows and zero seconds, which makes the campaign look cheaper per
            # design the more of it was reused.
            state.stats_known = _restore_shard_stats(state, dest)
            if not state.stats_known:
                print(
                    f"[{plan.shard_id}] reused, but {dest / SHARD_RECORD_FILENAME} "
                    f"could not be read: its designs are kept and merged, its "
                    f"GPU time is not counted below"
                )
        states.append(state)
    for plan in skipped:
        # Not selected and not finished: never run, so it is neither a
        # success to merge nor a failure to re-run.
        states.append(ShardState(plan=plan, status="skipped"))

    run_shards(
        pending_plans,
        spawn=_spawn,
        persist=_persist_one,
        max_concurrency=max_concurrency,
        states_out=states,
    )
    # Keep the manifest ordered the way the plan is, not the way shards landed.
    order = {p.shard_id: i for i, p in enumerate(plans)}
    states.sort(key=lambda s: order.get(s.shard_id, 0))

    wall_clock_s = time.monotonic() - started
    write_manifest(
        manifest,
        run_id=run_id,
        campaign=cfg.name,
        config=config,
        states=states,
        detached=detached,
        max_concurrency=max_concurrency,
        wall_clock_s=wall_clock_s,
        app_id=str(app.app_id or ""),
    )

    candidates_mod = _import_pipeline_module("candidates")
    for name in sorted({p.name for p in plans}):
        dirs = {
            s.shard_id: shard_root / s.shard_id
            for s in states
            if s.plan.name == name and s.status in ("done", "reused")
        }
        if not dirs:
            print(f"[{name}] no shard completed; nothing to merge")
            continue
        format_dir = out_root / cfg.name / name
        try:
            write_merged_view(format_dir, dirs)
        except (OSError, ValueError) as exc:
            print(f"[{name}] shards kept, merge failed: {type(exc).__name__}: {exc}")
            continue
        records = candidate_records_from_merged_view(format_dir, name)
        candidates_path = out_root / cfg.name / "candidates.jsonl"
        n_new = candidates_mod.append_candidates(candidates_path, records)
        print(
            f"[{name}] appended {n_new} new candidate(s) ({len(records)} from "
            f"this run) to {candidates_path}"
        )

    print(render_summary(states, wall_clock_s=wall_clock_s))
    failed = [s for s in states if s.status == "failed"]
    if failed:
        raise SystemExit(
            f"\n[FAIL] {len(failed)}/{len(states)} shard(s) failed. Everything "
            f"that finished is kept, locally under {shard_root} and on volume "
            f"{RUNS_VOLUME_NAME} under {run_id}/. Re-run only the missing "
            f"shards with:\n"
            f"    modal run --detach modal/app_boltzgen.py --config {config} "
            f"--run-id {run_id}\n"
            f"(or just the named ones with --only-shards "
            f"{','.join(s.shard_id for s in failed)})"
        )


def collect(
    config: str = "targets/pdl1.yaml",
    run_id: str = "",
    out: str = "out",
) -> None:
    """Fetch a dispatched run's shards off the run volume and merge them.

    This is the other half of detaching. The shards write their artifacts to
    the volume before returning them, so a run whose client died -- or one
    deliberately left to finish alone -- is collected afterwards with:

        modal run modal/app_boltzgen.py --config targets/pdl1.yaml \
            --run-id 20261129T010203Z-1a2b --collect-only

    It is reached through `dispatch(collect_only=True)` rather than being its
    own local entrypoint, because a second entrypoint in this file would make
    the documented `modal run modal/app_boltzgen.py --config ...` ambiguous
    and the CLI would refuse to run either.

    It prints which shards are still missing, so "still running" and "failed
    and needs re-running" do not look the same.
    """
    if not run_id:
        raise SystemExit(
            "[FAIL] --run-id is required; it is printed when a run is "
            "dispatched and stored in out/<campaign>/boltzgen/<run-id>/"
            "manifest.json"
        )
    safe_store_id(run_id, field="run_id")

    cfg_module = _import_pipeline_module("config")
    config_path = Path(config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    try:
        cfg = cfg_module.load_config(config_path)
    except cfg_module.ConfigError as exc:
        raise SystemExit(f"[FAIL] config error: {exc}")

    out_root = Path(out)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    run_dir = manifest_dir(out_root, cfg.name, run_id)
    shard_root = run_dir / "shards"

    done = sorted(completed_shards(run_id))
    if not done:
        raise SystemExit(
            f"[FAIL] volume {RUNS_VOLUME_NAME} has no completed shard for run "
            f"{run_id}. If the run is still going, its shards appear here as "
            f"they finish."
        )

    print(f"run {run_id}: {len(done)} completed shard(s) on the volume")
    collected: list[str] = []
    for shard_id in done:
        try:
            download_shard(run_id, shard_id, shard_root / shard_id)
        except Exception as exc:  # noqa: BLE001 -- one shard, not the run
            print(f"[{shard_id}] could not be collected: {type(exc).__name__}: {exc}")
            continue
        collected.append(shard_id)

    manifest = run_dir / "manifest.json"
    planned: list[str] = []
    if manifest.exists():
        try:
            planned = [s["shard_id"] for s in read_manifest(manifest)["shards"]]
        except (OSError, ValueError, KeyError, BoltzGenInvocationError) as exc:
            print(f"note: {manifest} could not be read ({exc})")

    candidates_mod = _import_pipeline_module("candidates")
    for name in sorted({shard_id.rsplit("-", 1)[0] for shard_id in collected}):
        dirs = {
            shard_id: shard_root / shard_id
            for shard_id in collected
            if shard_id.rsplit("-", 1)[0] == name
        }
        format_dir = out_root / cfg.name / name
        try:
            write_merged_view(format_dir, dirs)
        except (OSError, ValueError) as exc:
            print(f"[{name}] merge failed: {type(exc).__name__}: {exc}")
            continue
        records = candidate_records_from_merged_view(format_dir, name)
        candidates_path = out_root / cfg.name / "candidates.jsonl"
        n_new = candidates_mod.append_candidates(candidates_path, records)
        print(
            f"[{name}] appended {n_new} new candidate(s) ({len(records)} from "
            f"this run) to {candidates_path}"
        )

    missing = [s for s in planned if s not in collected]
    if missing:
        print(
            f"\n{len(missing)} planned shard(s) have not finished: "
            f"{', '.join(missing)}\n"
            f"If they are no longer running, re-run only those:\n"
            f"    modal run --detach modal/app_boltzgen.py --config {config} "
            f"--run-id {run_id}"
        )


# Registered rather than decorated so the implementations stay ordinary
# callables: a LocalEntrypoint object cannot be invoked from a test, and the
# "refuse to dispatch on validation failure" rule is the part most worth
# testing.
main = app.local_entrypoint()(dispatch)
