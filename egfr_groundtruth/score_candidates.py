"""Score the EGFR round-2 ground-truth designs through the pipeline's
held-out scoring path: Boltz-2 refold + Dunbrack's `ipsae.py`, the same
predictor and the same parsing (`pipeline/ipsae_parse.py`, unmodified) a
real design goes through in `modal/app_score.py`.

Why this is not simply `from app_score import app, score_batch`
-----------------------------------------------------------------
`modal/app_positive_control.py` does exactly that, and this file was
originally written to do the same. It can't: `modal/app_score.py`'s Modal
image pins `numpy>=2.0,<2.5` alongside `boltz==2.2.0`, but boltz 2.2.0
itself requires `numpy<2.0,>=1.26` -- a direct conflict, so pip's resolver
fails and the image has never been able to build. This is a real,
pre-existing bug in `modal/app_score.py` (confirmed by actually trying to
run it: `modal run egfr_groundtruth/score_candidates.py` failed at image
build with exactly this `ResolutionImpossible` before this file was
rewritten), not something introduced by this benchmark -- see
`egfr_groundtruth/REPORT.md` for the full error and a pointer for whoever
owns `modal/` to fix the pin.

This task's brief explicitly forbids editing anything under `modal/`
(several other workers are live there), so this module defines its own
Modal app with the same image minus that one broken constraint, and copies
`score_batch`'s body verbatim rather than reimplementing it: same Boltz-2
version, same `--write_full_pae`/`--output_format mmcif` invocation, same
`pipeline/ipsae_parse.py` staging and parsing, same cache volume (so the
already-warmed Boltz-2 weights in `tessiq-score-cache` are reused -- no
re-download). The only change from `modal/app_score.py::score_batch` is the
one dependency-version fix. Delete this duplicate and switch back to
importing `app_score.score_batch` once that image builds for real.

Cost
----
This is a genuine paid Modal H100 job. `egfr_groundtruth/data/scored/
pilot_cost.json` / `full_run_cost.json` record the measured wall time;
`egfr_groundtruth/REPORT.md` reports the resulting cost estimate. Run the
pilot first:

    modal run egfr_groundtruth/score_candidates.py::score_egfr_groundtruth --limit 10

then the full set once the pilot's cost-per-design is known to be sane,
with `--detach` (a local network blip killed one run of this while this
benchmark was being built -- `--detach` keeps the GPU side running through
that even though the local client drops; results are written per chunk and
`--resume`, the default, skips whatever's already in `out` either way):

    modal run --detach egfr_groundtruth/score_candidates.py::score_egfr_groundtruth

Predicted structures (`_cif`) are discarded rather than written to disk:
this benchmark only needs the numeric ipSAE fields, and 400 structure files
would be a lot of binary weight to commit for numbers that are reproducible
on demand by re-running this entrypoint.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))

# TEMPORARY SCAFFOLDING -- see module docstring above. `app`, `image`, and
# `score_batch` below duplicate modal/app_score.py's `app`/`image`/
# `score_batch` (plus one dependency fix); delete all three and import from
# app_score instead as soon as that module's image builds.
APP_NAME = "tessiq-score-egfr-groundtruth"
CACHE = "/cache"
WORK = "/work"

app = modal.App(APP_NAME)

# Same volume name modal/app_score.py uses -- the Boltz-2 weights it already
# warmed (boltz2_aff.ckpt, boltz2_conf.ckpt, mols) are reused, not re-fetched.
cache_volume = modal.Volume.from_name("tessiq-score-cache", create_if_missing=True)

# Identical to modal/app_score.py's image EXCEPT the numpy pin, which is
# dropped rather than fixed-and-narrowed: boltz==2.2.0 already requires
# numpy<2.0,>=1.26 transitively, and pinning it again here would just
# reintroduce a version of the same conflict against boltz's own
# pyproject.toml the next time either one changes.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget")
    .pip_install(
        "boltz==2.2.0",
        "gemmi>=0.6.5",
        "biopython",
        "pandas",
        "pyyaml",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/dunbracklab/IPSAE /opt/ipsae"
    )
    .env(
        {
            "HF_HOME": f"{CACHE}/hf",
            "BOLTZ_CACHE": f"{CACHE}/boltz",
            "IPSAE_PY": "/opt/ipsae/ipsae.py",
        }
    )
    .add_local_dir(REPO / "pipeline", remote_path="/opt/tessiq/pipeline")
)

DATASET = REPO / "egfr_groundtruth" / "data" / "egfr_round2_designs.jsonl"
TARGET_FASTA = REPO / "egfr_groundtruth" / "data" / "egfr_target.fasta"
DEFAULT_OUT = REPO / "egfr_groundtruth" / "data" / "scored" / "records.jsonl"


def _fasta(binder: str, target: str, binder_id: str = "A", target_id: str = "B") -> str:
    """Boltz multi-record FASTA. Identical to modal/app_score.py::_fasta."""
    return (
        f">{binder_id}|protein|empty\n{binder}\n"
        f">{target_id}|protein|empty\n{target}\n"
    )


@app.function(
    image=image,
    volumes={CACHE: cache_volume},
    gpu="H100",
    timeout=60 * 60 * 6,
    retries=1,
)
def score_batch(
    designs: list[dict],
    target_sequence: str,
    recycling_steps: int = 3,
    diffusion_samples: int = 1,
) -> list[dict]:
    """Verbatim copy of modal/app_score.py::score_batch -- see this file's
    module docstring for why. Any future edit here should also go there
    (or, once the image bug is fixed, this function should be deleted and
    callers should import app_score.score_batch directly again).
    """
    import os
    import shutil
    import subprocess
    import sys as _sys
    import traceback

    _sys.path.insert(0, "/opt/tessiq/pipeline")
    import numpy as np
    from ipsae_parse import parse_ipsae_txt, run_ipsae, stage_boltz_for_ipsae

    ipsae_py = Path(os.environ["IPSAE_PY"])
    out: list[dict] = []

    for i, d in enumerate(designs):
        rec = dict(d)
        work = Path(WORK) / f"d{i:05d}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            fasta = work / "complex.fasta"
            fasta.write_text(_fasta(d["sequence"], target_sequence))

            pred = work / "pred"
            cmd = [
                "boltz", "predict", str(fasta),
                "--out_dir", str(pred),
                "--cache", f"{CACHE}/boltz",
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                "--write_full_pae",
                "--output_format", "mmcif",
                "--override",
                # boltz 2.2.0 defaults to a fused triangular-multiplication
                # kernel from the `cuequivariance_torch` package, which is not
                # installed (nor is it one of boltz's declared dependencies --
                # see this file's module docstring for the other image bug).
                # --no_kernels falls back to the equivalent plain-pytorch path.
                "--no_kernels",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"boltz predict failed ({proc.returncode}): "
                    f"{proc.stderr[-2000:]}"
                )

            cifs = sorted(pred.rglob("*_model_0.cif")) or sorted(pred.rglob("*.cif"))
            paes = sorted(pred.rglob("pae_*.npz")) or sorted(pred.rglob("*pae*.np[zy]"))
            plddts = sorted(pred.rglob("plddt_*.npz")) or sorted(pred.rglob("*plddt*.np[zy]"))
            confs = sorted(pred.rglob("confidence_*.json"))
            if not cifs or not paes:
                raise RuntimeError(
                    f"boltz produced no usable PAE/structure; saw: "
                    f"{[p.name for p in pred.rglob('*')][:25]}"
                )

            def _arr(paths, key):
                if not paths:
                    return None
                p = paths[0]
                if p.suffix == ".npz":
                    with np.load(p) as z:
                        return z[key] if key in z else z[list(z.keys())[0]]
                return np.load(p)

            conf = json.loads(confs[0].read_text()) if confs else {}

            staged_dir = work / "ips"
            structure = stage_boltz_for_ipsae(
                structure=cifs[0],
                pae=_arr(paes, "pae"),
                plddt=_arr(plddts, "plddt"),
                confidence_json=conf,
                stem=f"d{i:05d}",
                outdir=staged_dir,
            )
            txt = run_ipsae(ipsae_py, staged_dir / f"pae_d{i:05d}.npz", structure, 10.0, 10.0)
            s = parse_ipsae_txt(txt, binder_chain="A", target_chain="B")

            rec.update(
                ipsae_min=s.ipsae_min,
                ipsae_max=s.ipsae_max,
                ipsae_binder_to_target=s.ipsae_binder_to_target,
                ipsae_target_to_binder=s.ipsae_target_to_binder,
                ipsae_source="boltz2+ipsae.py",
                iptm=s.iptm_af if s.iptm_af >= 0 else None,
                pdockq=s.pdockq,
                pdockq2=s.pdockq2,
                lis=s.lis,
            )
            if not s.has_interface:
                rec["notes"] = (rec.get("notes") or "") + " no interface contacts;"
            rec["structure_path"] = str(structure.name)
            rec["_cif"] = structure.read_text()
        except Exception as e:  # noqa: BLE001
            rec["score_error"] = f"{type(e).__name__}: {e}"
            rec["_traceback"] = traceback.format_exc()[-2000:]
        finally:
            shutil.rmtree(work / "pred", ignore_errors=True)
        out.append(rec)

    return out


def load_target_sequence(path: Path = TARGET_FASTA) -> str:
    lines = [ln for ln in path.read_text().splitlines() if ln]
    if not lines or not lines[0].startswith(">"):
        raise ValueError(f"{path}: expected a FASTA header on line 1")
    return "".join(lines[1:])


def load_candidates(limit: int = 0) -> list[dict]:
    """Shape the ground-truth dataset into what score_batch expects.

    `generator` is tagged distinctly from the real pipeline's
    'boltzgen'/'mosaic' values -- these designs came from neither; they are
    other competitors' entries into a previous, published Adaptyv round,
    used here only as an evaluation benchmark. Never as a source of
    sequences to submit anywhere -- see egfr_groundtruth/README.md.
    """
    designs = [json.loads(ln) for ln in DATASET.read_text().splitlines() if ln.strip()]
    if limit:
        designs = designs[:limit]
    return [
        {
            "design_id": d["design_id"],
            "sequence": d["sequence"],
            "binder_format": "egfr_groundtruth",
            "generator": "adaptyv_egfr_round2",
        }
        for d in designs
    ]


def _already_done(outpath: Path) -> set[str]:
    """design_ids already present in a previous (possibly interrupted) run's
    output file -- resume skips these rather than re-paying to score them.
    """
    if not outpath.exists():
        return set()
    done = set()
    for ln in outpath.read_text().splitlines():
        if ln.strip():
            done.add(json.loads(ln)["design_id"])
    return done


@app.local_entrypoint()
def score_egfr_groundtruth(
    limit: int = 0, batch: int = 20, out: str = "", resume: bool = True
) -> None:
    """Fold every ground-truth design against the recovered EGFR ectodomain
    and compute ipSAE. `--limit N` runs only the first N designs (the
    pilot). Results are written to `out` incrementally, one map() chunk at
    a time, specifically so that a lost local connection (this is a long-
    running job over a local network link, and it has happened) loses at
    most the in-flight chunk's results, not the whole run. `--resume` (the
    default) skips any design_id already present in `out` from an earlier,
    interrupted attempt rather than re-paying Modal for it; pass
    `--no-resume` to rescore everything from a clean slate.
    """
    target_sequence = load_target_sequence()
    candidates = load_candidates(limit=limit)
    outpath = Path(out) if out else DEFAULT_OUT
    outpath.parent.mkdir(parents=True, exist_ok=True)

    skip: set[str] = _already_done(outpath) if resume else set()
    if skip:
        before = len(candidates)
        candidates = [c for c in candidates if c["design_id"] not in skip]
        print(f"[info] resume: {before - len(candidates)} design(s) already in {outpath}, skipping")
    if not candidates:
        print("[OK] nothing left to score")
        return

    print(
        f"[info] scoring {len(candidates)} EGFR ground-truth design(s) against "
        f"the {len(target_sequence)} aa recovered EGFR ectodomain (batch={batch})"
    )

    chunks = [candidates[i : i + batch] for i in range(0, len(candidates), batch)]
    t0 = time.monotonic()
    n_scored = 0
    n_err = 0
    with outpath.open("a") as fh:
        for result in score_batch.map(chunks, kwargs={"target_sequence": target_sequence}):
            for r in result:
                r = dict(r)
                r.pop("_cif", None)
                if r.get("score_error"):
                    n_err += 1
                    r.pop("_traceback", None)
                fh.write(json.dumps(r) + "\n")
                n_scored += 1
            fh.flush()
    elapsed_s = time.monotonic() - t0

    print(f"[OK] scored {n_scored - n_err}/{n_scored} this run; {n_err} failed "
          f"({len(skip)} more already done from a previous run)")
    print(f"     wall time: {elapsed_s:.1f} s ({elapsed_s / 60:.2f} min)")
    print(f"     records: {outpath}")

    timing_path = outpath.parent / ("pilot_cost.json" if limit else "full_run_cost.json")
    timing_path.write_text(
        json.dumps(
            {
                "n_requested": len(candidates),
                "n_skipped_already_done": len(skip),
                "n_scored": n_scored,
                "n_errors": n_err,
                "wall_time_s": elapsed_s,
                "note": (
                    "wall_time_s is local_entrypoint wall-clock across all "
                    "score_batch.map() chunks, which run concurrently on "
                    "separate H100 containers; it is NOT total billed "
                    "GPU-seconds. See REPORT.md for the billed-cost estimate."
                ),
            },
            indent=2,
        )
    )
    print(f"     timing: {timing_path}")
