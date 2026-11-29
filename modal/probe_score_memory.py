"""Measure Boltz-2 peak GPU memory in the scoring stage, by target size.

Why this exists
---------------
`modal/app_score.py` folds every candidate in complex with the full target.
Whether that fits on the GPU at a given target size is the question that
decides whether the target has to be cropped to a domain -- and the
organisers' suggested workflow says to crop if memory runs out and to say so
in the pitch. That decision should rest on a measurement, not on an estimate,
so this probe makes the measurement.

It deliberately mirrors the scoring path that actually runs: same pinned
Boltz version, same `boltz predict` invocation and flags (including
`--write_full_pae`, which materializes the residue x residue PAE matrix and
is a real contributor to the footprint, and `--no_kernels`, which every
working scoring call in this repo needs). A number measured with a different
invocation would not transfer.

Two details of that invocation are not cosmetic, and this probe was briefly
wrong about both because it was written against an earlier `app_score.py`
that had them wrong too: the image must not pin numpy>=2.0 (boltz 2.2.0
requires numpy<2.0, so the image cannot build at all), and the predict call
needs `--no_kernels` (boltz 2.2.0 defaults to a fused
triangular-multiplication kernel from `cuequivariance_torch`, which is not
installed and is not a declared boltz dependency, so every fold dies with
ModuleNotFoundError in about 30 seconds). `app_score.py` has since been
fixed the same way, so the two now agree; keep them that way, or a number
measured here stops describing the real run.

Peak memory is sampled from `nvidia-smi` in a background thread rather than
read from torch, because `boltz` runs as a subprocess: in-process
`torch.cuda.max_memory_allocated()` would see none of it. What is reported is
therefore the whole-process footprint on the device, which is the number that
actually decides whether a run OOMs.

Usage
-----
Measure one campaign's real target (the production use -- run this before
committing to a long scoring run on a new target):

    modal run --detach modal/probe_score_memory.py --config targets/campaign.yaml

Measure an arbitrary labelled set of target sequences (the size sweep):

    modal run --detach modal/probe_score_memory.py \\
        --sequences-json modal/memory_sweep_sequences.json \\
        --extra-binder-length 120

where the JSON is {"label": "SEQUENCE", ...} and `_`-prefixed keys are
provenance notes rather than cases. `modal/memory_sweep_sequences.json` is
the committed sweep across the plausible target size range; see
docs/GUIDE.md for what the numbers it produces mean.

`--detach` is not decoration: a long dispatch is tied to the local client by
default, so a brief local network drop kills work already running remotely.
Results are also committed to the Modal volume, so they survive the client
going away entirely.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "tessiq-probe-score-memory"
CACHE = "/cache"
WORK = "/work"

app = modal.App(APP_NAME)

# The same volume app_score.py warms, so the Boltz-2 weights are shared and
# this probe does not pay to download them again.
cache_volume = modal.Volume.from_name("tessiq-score-cache", create_if_missing=True)

# Must stay in lockstep with modal/app_score.py: a memory number measured
# against a different Boltz build does not transfer to the real run.
BOLTZ_VERSION = "2.2.0"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget")
    .pip_install(
        f"boltz=={BOLTZ_VERSION}",
        # No numpy pin on purpose: boltz 2.2.0 already requires
        # numpy>=1.26,<2.0 transitively, and pinning it again here is how the
        # same conflict comes back the next time either side moves. Asking
        # for >=2.0 on top of it is what made this image, and app_score.py's,
        # fail to build at all (egfr_groundtruth/README.md,
        # docs/JUSTIFICATION.md section 9).
        "gemmi>=0.6.5",
        "biopython",
        "pandas",
        "pyyaml",
    )
    .env({"HF_HOME": f"{CACHE}/hf", "BOLTZ_CACHE": f"{CACHE}/boltz"})
)

# Mid-range miniprotein length from FORMAT_LENGTH_DEFAULTS (50-90), so the
# binder contribution matches what a real campaign mostly generates.
DEFAULT_BINDER_LEN = 70
# A neutral, soluble, cysteine-free filler. This probe measures the cost of
# folding a complex of a given SIZE; it is not a design and the sequence is
# not meant to bind anything.
_FILLER = "GSEEKLAEKLAEQLAKQLAEKGSSEEALRKAAELLEKAKKLLEQGSDPEKLKQLAEEAIKKAQELLKKG"


def _binder(length: int) -> str:
    reps = (length // len(_FILLER)) + 1
    return (_FILLER * reps)[:length]


def _fasta(binder: str, target: str) -> str:
    """Identical layout to app_score.py: binder is chain A, target chain B."""
    return f">A|protein|empty\n{binder}\n>B|protein|empty\n{target}\n"


@app.function(
    image=image,
    volumes={CACHE: cache_volume},
    gpu="H100",
    timeout=60 * 60 * 2,
)
def measure(
    cases: list[dict],
    recycling_steps: int = 3,
    diffusion_samples: int = 1,
) -> list[dict]:
    """Fold each binder:target case and report peak device memory for it.

    `cases` is a list of {label, target_sequence, binder_length}. A case that
    OOMs is recorded as a result with `oom: true`, not raised -- finding the
    ceiling is the point, so hitting it must not abort the sweep.
    """
    import re
    import shutil
    import subprocess
    import threading
    import time

    def gpu_total_mib() -> int:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        return int(out.stdout.strip().splitlines()[0])

    def gpu_used_mib() -> int:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        return int(out.stdout.strip().splitlines()[0])

    total_mib = gpu_total_mib()
    baseline_mib = gpu_used_mib()
    results: list[dict] = []

    for case in cases:
        label = case["label"]
        target = case["target_sequence"]
        binder = _binder(int(case.get("binder_length", DEFAULT_BINDER_LEN)))
        n_tokens = len(binder) + len(target)

        work = Path(WORK) / re.sub(r"[^A-Za-z0-9_.-]", "_", label)
        work.mkdir(parents=True, exist_ok=True)
        fasta = work / "complex.fasta"
        fasta.write_text(_fasta(binder, target))
        pred = work / "pred"

        peak = {"mib": baseline_mib}
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                try:
                    peak["mib"] = max(peak["mib"], gpu_used_mib())
                except Exception:  # noqa: BLE001, S110
                    pass
                stop.wait(0.5)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "boltz", "predict", str(fasta),
                "--out_dir", str(pred),
                "--cache", f"{CACHE}/boltz",
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                "--write_full_pae",
                "--output_format", "mmcif",
                "--override",
                # boltz 2.2.0 defaults to a fused triangular-multiplication
                # kernel from `cuequivariance_torch`, which is not installed
                # and is not a declared boltz dependency; without this flag
                # every fold dies with ModuleNotFoundError in ~30s, which
                # looks like a fast clean run and measures nothing. The plain
                # pytorch path this selects is the path the real scoring runs
                # take (modal/app_score.py, egfr_groundtruth/
                # score_candidates.py), so the memory numbers transfer.
                "--no_kernels",
            ],
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        stop.set()
        sampler.join(timeout=5)

        stderr = proc.stderr or ""
        oom = proc.returncode != 0 and bool(
            re.search(r"out of memory|CUDA out of memory|OutOfMemoryError", stderr, re.I)
        )
        row = {
            "label": label,
            "target_length": len(target),
            "binder_length": len(binder),
            "n_tokens": n_tokens,
            "peak_gpu_mib": peak["mib"],
            "peak_gpu_gib": round(peak["mib"] / 1024, 2),
            "gpu_total_mib": total_mib,
            "gpu_total_gib": round(total_mib / 1024, 2),
            "fraction_of_gpu": round(peak["mib"] / total_mib, 4),
            "baseline_mib": baseline_mib,
            "wall_seconds": round(elapsed, 1),
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "oom": oom,
        }
        if proc.returncode != 0:
            row["stderr_tail"] = stderr[-1500:]
        results.append(row)
        print(
            f"[{label}] target={len(target)}aa tokens={n_tokens} "
            f"peak={row['peak_gpu_gib']}GiB/{row['gpu_total_gib']}GiB "
            f"({row['fraction_of_gpu'] * 100:.0f}%) {elapsed:.0f}s "
            f"rc={proc.returncode}{' OOM' if oom else ''}",
            flush=True,
        )
        shutil.rmtree(pred, ignore_errors=True)

    # Committed to the volume so a dropped local client cannot lose the
    # measurement this whole dispatch exists to produce.
    out_path = Path(CACHE) / "probe_score_memory.json"
    out_path.write_text(json.dumps({"boltz": BOLTZ_VERSION, "results": results}, indent=2))
    cache_volume.commit()
    print(f"\nresults committed to volume at {out_path}")
    return results


def summarize(results: list[dict]) -> tuple[list[str], bool]:
    """Render the sweep as a table plus the one conclusion it supports.

    Returns `(lines, clean)`. `clean` is False when some case failed for a
    reason other than memory, which is the trap this function exists to
    close: a fold that dies early -- a missing kernel package, a bad flag --
    still has a sampled "peak", so the table fills in, every row looks
    plausible, and a sweep where nothing folded at all reads exactly like a
    sweep where everything fitted comfortably. That happened on the first
    run of this probe. A measurement that was never taken must not be
    allowed to answer the question, so a broken case blocks the verdict
    instead of quietly widening the apparent headroom.
    """
    lines = [
        "=== Boltz-2 scoring-stage peak GPU memory ===",
        f"boltz=={BOLTZ_VERSION}, H100, --no_kernels (the path real scoring "
        f"runs take)",
        "",
        f"{'label':<28}{'target':>7}{'tokens':>8}{'peak GiB':>10}"
        f"{'% GPU':>8}{'secs':>7}  status",
    ]
    for r in results:
        status = "OOM" if r.get("oom") else ("ok" if r["ok"] else f"rc={r['returncode']}")
        lines.append(
            f"{r['label']:<28}{r['target_length']:>7}{r['n_tokens']:>8}"
            f"{r['peak_gpu_gib']:>10.2f}{r['fraction_of_gpu'] * 100:>7.0f}%"
            f"{r['wall_seconds']:>7.0f}  {status}"
        )

    broken = [r for r in results if not r["ok"] and not r.get("oom")]
    if broken:
        lines.append("")
        lines.append(
            f"[FAILED] {len(broken)} of {len(results)} case(s) did not fold, and "
            f"not because of memory. Those rows measure nothing -- their peak is "
            f"only what had been allocated when the process died -- so this "
            f"sweep supports no conclusion about cropping until they run clean."
        )
        for r in broken:
            tail = (r.get("stderr_tail") or "").strip().splitlines()
            lines.append(f"  {r['label']}: rc={r['returncode']} {tail[-1] if tail else ''}")
        return lines, False

    ok = [r for r in results if r["ok"]]
    if ok:
        worst = max(ok, key=lambda r: r["peak_gpu_mib"])
        headroom = worst["gpu_total_mib"] - worst["peak_gpu_mib"]
        lines.append("")
        lines.append(
            f"largest target that completed: {worst['target_length']} aa at "
            f"{worst['peak_gpu_gib']} GiB "
            f"({worst['fraction_of_gpu'] * 100:.0f}% of a "
            f"{worst['gpu_total_gib']} GiB H100), "
            f"{round(headroom / 1024, 1)} GiB spare"
        )

    oomed = [r for r in results if r.get("oom")]
    if oomed:
        lines.append(
            f"OOM from {min(r['target_length'] for r in oomed)} aa upward -- "
            f"crop the target to the domain being aimed at "
            f"(set target.crop in the campaign; see pipeline/crop.py)."
        )
    else:
        lines.append(
            "No OOM in this sweep: cropping is NOT required at these sizes and "
            "should stay off."
        )
    return lines, True


@app.local_entrypoint()
def main(
    config: str = "",
    sequences_json: str = "",
    binder_length: int = DEFAULT_BINDER_LEN,
    extra_binder_length: int = 0,
) -> None:
    import sys

    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "pipeline"))

    cases: list[dict] = []
    if sequences_json:
        payload = json.loads(Path(sequences_json).read_text())
        # `_`-prefixed keys carry provenance notes, not sequences.
        for label, seq in payload.items():
            if label.startswith("_"):
                continue
            cases.append(
                {"label": label, "target_sequence": seq, "binder_length": binder_length}
            )
    elif config:
        from config import load_config  # noqa: PLC0415
        import validate_target as vt  # noqa: PLC0415

        cfg = load_config(repo / config if not Path(config).is_absolute() else config)
        report = vt.validate(cfg)
        if not report.ok:
            print(vt.render(report, cfg))
            raise SystemExit("[ABORT] target validation failed")
        label = cfg.name + ("_cropped" if report.crop else "")
        cases.append(
            {
                "label": label,
                "target_sequence": report.sequence,
                "binder_length": binder_length,
            }
        )
        print(
            f"[info] measuring {label}: {len(report.sequence)} aa target"
            + (
                f" (CROPPED from {report.crop['n_residues_full']} aa)"
                if report.crop
                else " (full chain)"
            )
        )
    else:
        raise SystemExit(
            "give either --config <campaign.yaml> (measure that campaign's "
            "target) or --sequences-json <path> (measure a labelled set)"
        )

    if extra_binder_length and cases:
        biggest = max(cases, key=lambda c: len(c["target_sequence"]))
        cases.append(
            {
                "label": f"{biggest['label']}_binder{extra_binder_length}",
                "target_sequence": biggest["target_sequence"],
                "binder_length": extra_binder_length,
            }
        )

    cases.sort(key=lambda c: len(c["target_sequence"]))
    print(f"[info] {len(cases)} case(s), smallest first so a ceiling is found late")

    results = measure.remote(cases)

    lines, clean = summarize(results)
    print()
    for line in lines:
        print(line)
    if not clean:
        raise SystemExit(1)
