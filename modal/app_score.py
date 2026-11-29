"""Scoring: refold every candidate with Boltz-2 and compute ipSAE.

Why this stage exists separately from generation:

ipSAE is a structure-predictor confidence score. If the model that scores a
sequence is the model that designed it, a high score partly measures the
model's agreement with itself. So every candidate from every generator is
re-folded here, by one uniform predictor, and ipSAE is recomputed from that.

Scoring basis
-------------
This stage folds with **Boltz-2** and runs Dunbrack's `ipsae.py` on the
result, giving one comparable number across both generators: the `ipsae_min`
column. That column is the only score the ranking rests on.

Two limitations, both verified rather than assumed
--------------------------------------------------
**1. Held out from designing, not from selection.** Boltz-2 wrote none of
these sequences, but BoltzGen's own filter ranks its candidates on Boltz-2
confidence outputs, and the Mosaic path ranks its refolds on a Boltz-2 loss
and can gradient-refine against a differentiable ipSAE. Candidates therefore
arrive here already selected to make Boltz-2 confident. "The scorer never
designed this sequence" is accurate; "the scorer has never seen anything
like this sequence" is not. See docs/JUSTIFICATION.md section 4; it is the
single most important caveat on every number this stage emits.

**2. The consensus column has one input.** `ipsae_consensus` was designed as
`min(ipsae_min, esmfold2_ipsae_min)` so that a design could not be carried
by whichever predictor it had been tuned toward. **No released BoltzGen
computes `esmfold2_ipsae_min`**: all 28 release artifacts (wheel and sdist)
of all 14 published versions were scanned byte-wise for the case-insensitive
substring `esm`, with zero hits (docs/TOOL_FACTS.md section 2). This stage
never produces that column, `ipsae_disagreement` is therefore always empty,
and `ipsae_consensus` equals `ipsae_min` on every real row. Nothing in this
pipeline's output may describe the ranking as the agreement of two
predictors. Had the second score existed it would not have been independent
corroboration either: BoltzGen, Boltz-2 and ESMFold2 share architectural
ancestry, so their agreement is a consistency check between related models.

What was measured in place of that second predictor: ranking on `ipsae_min`
alone reproduced the organisers' own published scoring pipeline's ordering
exactly on the 28 real scored designs -- Spearman 1.0000, Kendall tau 1.0000,
top-20 overlap 20/20 (docs/JUSTIFICATION.md section 1). Running a genuinely
different predictor over both generators' output remains a worthwhile
follow-up, not something to claim was done.

Matching the organisers' invocation
-----------------------------------
The organisers publish the pipeline they score submissions with
(`adaptyvbio/nipah_ipsae_pipeline`, `Boltz-IPSAE.ipynb`) and rank entrants on
the resulting number, so anything this stage does differently makes our
absolute scores incomparable to theirs. Two things did:

  - the PAE cutoff handed to `ipsae.py`, which changes the score. Theirs is
    15; this file hard-coded 10. Now `scoring.pae_cutoff` in the campaign
    config, recorded in every scored record because the cutoff cannot be
    recovered from the score afterwards. Measured on 28 real designs before
    the default moved -- docs/TOOL_FACTS.md section 1.
  - the target's MSA, which changes the *prediction* and so the score. Theirs
    supplies a precomputed alignment; this file passed `empty` for both
    chains. Now `scoring.target_msa`. This one is large: median `ipsae_min`
    0.429 without it against 0.791 with it -- but it is adopted for
    comparability and not for accuracy. The PD-L1 positive control's margin
    between the real binder and five shuffles of it is unchanged by the
    alignment (-0.066 either way), because the shuffles rise with the binder.
    Do not describe it as a better prediction.

Each fold's predicted-alignment-error matrix is kept next to the structure
rather than deleted with the Boltz working directory. ipSAE is a pure
function of that matrix, the pLDDT, the confidence JSON and the two cutoffs,
so keeping it turns every later cutoff question from a GPU re-fold ($1.50 per
28 designs) into a CPU second ($0.0009) -- see modal/app_score_tools.py.

    modal run modal/app_score.py --config targets/pdl1.yaml
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "tessiq-score"
CACHE = "/cache"
WORK = "/work"

# Fallbacks for a direct score_batch call that passes no cutoffs. A campaign
# run goes through `main`, which reads them from the config's ScoringSpec --
# the same numbers, repeated here rather than imported because this module is
# also the one that executes inside the container.
DEFAULT_PAE_CUTOFF = 15.0
DEFAULT_DIST_CUTOFF = 15.0

# Where the error matrices land, relative to a campaign's out/<name>/ dir.
PREDICTIONS_DIR = "predictions"

app = modal.App(APP_NAME)

cache_volume = modal.Volume.from_name("tessiq-score-cache", create_if_missing=True)

# Boltz is pinned: its output layout and npz key names are part of the
# contract ipsae.py's sibling-file discovery depends on.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget")
    .pip_install(
        "boltz==2.2.0",
        # boltz==2.2.0 pins numpy<2.0,>=1.26 (checked against PyPI metadata
        # directly, since the upstream README does not mention it); asking
        # for >=2.0 here made the image build fail with ResolutionImpossible
        # on first real run.
        "numpy>=1.26,<2.0",
        "gemmi>=0.6.5",
        "biopython",
        "pandas",
        "pyyaml",
    )
    # Vendored rather than pip-installed: `ipsae` on PyPI is a third-party
    # repackaging, and this pipeline depends on exact output-format details of
    # the Dunbrack original.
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
    .add_local_dir(
        Path(__file__).resolve().parent.parent / "pipeline",
        remote_path="/opt/tessiq/pipeline",
    )
)


@app.function(
    image=image,
    volumes={CACHE: cache_volume},
    gpu="H100",
    timeout=60 * 60,
)
def warm_weights() -> str:
    """Pull Boltz-2 weights into the volume once.

    Needs a GPU because Boltz resolves its device at load time.
    """
    import subprocess

    Path(f"{CACHE}/boltz").mkdir(parents=True, exist_ok=True)
    fasta = Path("/tmp/warm.fasta")
    # `|empty` (boltz/data/parse/schema.py) is required or boltz tries to
    # auto-generate an MSA and aborts without --use_msa_server; score_batch's
    # own _fasta() already does this, this dummy input was missing it.
    fasta.write_text(">A|protein|empty\nGSHMKEEL\n")
    subprocess.run(
        ["boltz", "predict", str(fasta), "--out_dir", "/tmp/warm",
         "--cache", f"{CACHE}/boltz", "--override", "--no_kernels"],
        check=False,
    )
    cache_volume.commit()
    return f"boltz cache warmed at {CACHE}/boltz"


def _score_chunks(
    chunks: list[list[dict]],
    target_sequence: str,
    pending_dir: Path,
    score_kwargs: dict | None = None,
) -> list[dict]:
    """Spawn every chunk concurrently (preserving `.map()`'s parallelism),
    saving each chunk's call id to disk before waiting on any of them.

    2026-11-28 incident: a local network drop killed a concurrent dispatch
    mid-batch, and a finished-but-unreturned result was lost because nothing
    outside the dying process's memory recorded that the GPU work had
    happened. Saving the call id first means a crash here loses nothing --
    `main(..., resume=True)` fetches the same results without re-folding.
    """
    pending_dir.mkdir(parents=True, exist_ok=True)

    def _spawn_one(i_chunk: tuple[int, list[dict]]) -> tuple[Path, modal.functions.FunctionCall]:
        i, chunk = i_chunk
        call = score_batch.spawn(
            designs=chunk,
            target_sequence=target_sequence,
            **(score_kwargs or {}),
        )
        call_id_path = pending_dir / f"chunk_{i:04d}.call_id"
        call_id_path.write_text(call.object_id)
        return call_id_path, call

    # Dispatch from threads, not a serial for-loop: a blocking spawn() sent one
    # at a time only ever shows the scheduler a single queued input, so it never
    # scales past one GPU. Enqueueing every chunk at once lets it fan out.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, len(chunks))) as pool:
        pending = list(pool.map(_spawn_one, enumerate(chunks)))

    scored: list[dict] = []
    for call_id_path, call in pending:
        scored.extend(call.get())
        call_id_path.unlink(missing_ok=True)
    return scored


def _resume_chunks(call_id_paths: list[Path]) -> list[dict]:
    """Recover chunks a local crash left pending after `_score_chunks`."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from resilient_call import resume_call  # noqa: PLC0415

    scored: list[dict] = []
    for call_id_path in call_id_paths:
        scored.extend(resume_call(call_id_path))
    return scored


def partition_scored(scored: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split scored designs into (ok, failed).

    `failed` carries only `design_id` + `score_error`, which is what gets
    written to `score_errors.json` -- a failed fold must stay visible rather
    than silently vanishing when it is dropped from `records.jsonl`, which
    has no slot for a design with no structure.
    """
    ok: list[dict] = []
    failed: list[dict] = []
    for r in scored:
        if r.get("score_error"):
            failed.append({"design_id": r.get("design_id"), "score_error": r["score_error"]})
        else:
            ok.append(r)
    return ok, failed


def _fasta(
    binder: str,
    target: str,
    binder_id: str = "A",
    target_id: str = "B",
    target_msa: str | Path | None = None,
) -> str:
    """Boltz multi-record FASTA.

    The binder is chain A and the target chain B, consistently, because the
    ipSAE direction labels downstream are keyed on those chain ids.

    The third `|` field is Boltz's MSA slot (`boltz/data/parse/fasta.py:76-84`):
    a path to an a3m or csv alignment, or the literal `empty` for
    single-sequence mode. The binder is always `empty` -- it is a de novo
    sequence with no homologs worth aligning, and the organisers' own notebook
    does the same. The target takes an alignment when the campaign supplies
    one, because theirs does and that changes the prediction.
    """
    target_field = str(target_msa) if target_msa else "empty"
    return (
        f">{binder_id}|protein|empty\n{binder}\n"
        f">{target_id}|protein|{target_field}\n{target}\n"
    )


def _msa_provenance(a3m_text: str | None, name: str) -> dict:
    """Which alignment a record was scored against, recorded in the record.

    The alignment is an input to the structure prediction, so it is not
    recoverable from the score afterwards -- the same sequence with and
    without an MSA gives two different numbers with nothing to tell them
    apart. The digest is of the exact text the container folded with.
    """
    import hashlib

    if not a3m_text:
        return {"target_msa": None, "target_msa_sha256": None, "target_msa_n_seqs": 0}
    return {
        "target_msa": name or "(supplied, unnamed)",
        "target_msa_sha256": hashlib.sha256(a3m_text.encode()).hexdigest(),
        "target_msa_n_seqs": sum(
            1 for line in a3m_text.splitlines() if line.startswith(">")
        ),
    }


def load_target_msa(cfg, target_sequence: str) -> tuple[str | None, str]:
    """Read the campaign's target alignment and check it describes the target.

    Returns (a3m text or None, a short name for the record). An alignment
    whose query is not the chain being folded is the dangerous failure here:
    Boltz would accept it, the fold would succeed, and every score would
    silently come from an alignment of a different protein. So the query row
    is compared against the sequence `validate_target` read out of the
    structure, and a mismatch aborts.
    """
    if cfg.scoring.target_msa is None:
        return None, ""

    import sys  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from config import read_a3m_query  # noqa: PLC0415

    path = Path(cfg.scoring.target_msa)
    text = path.read_text()
    name, query = read_a3m_query(path)
    expected = target_sequence.upper()
    if query != expected:
        diff_at = next(
            (i + 1 for i, (a, b) in enumerate(zip(query, expected)) if a != b),
            min(len(query), len(expected)) + 1,
        )
        raise SystemExit(
            f"[ABORT] scoring.target_msa {path} does not describe this target.\n"
            f"  its query record ({name!r}) is {len(query)} aa\n"
            f"  the target chain {cfg.chain} is {len(expected)} aa\n"
            f"  first difference at position {diff_at}\n"
            f"  Boltz would accept this alignment and fold happily; every "
            f"score would come from an alignment of a different protein."
        )
    return text, path.name


def _public_record(rec: dict) -> dict:
    """Strip the private, non-JSON-serialisable carriers from a scored record.

    score_batch ships the mmCIF text and the prediction bundle back inside the
    record under underscore-prefixed keys; the local entrypoint writes those to
    files and must not leave them in the JSONL. `_prediction_npz` is `bytes`,
    which json.dumps raises on rather than skipping.
    """
    return {k: v for k, v in rec.items() if not k.startswith("_")}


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
    pae_cutoff: float = DEFAULT_PAE_CUTOFF,
    dist_cutoff: float = DEFAULT_DIST_CUTOFF,
    target_msa_a3m: str | None = None,
    target_msa_name: str = "",
) -> list[dict]:
    """Fold binder:target for each design and compute ipSAE on the result.

    `designs` is a list of {design_id, sequence, ...}. Returns the same dicts
    augmented with ipSAE fields. A design that fails to fold or score comes
    back with `score_error` set rather than being dropped, so the funnel can
    account for it.

    Every returned record also carries `_prediction_npz`: the error matrix,
    pLDDT and confidence JSON of the fold it was scored from. Those are the
    only inputs to ipSAE besides the two cutoffs, so keeping them is what
    makes a cutoff question answerable without a GPU. They are attached
    before ipSAE runs, so even a record that failed to score comes back with
    the prediction that failed.
    """
    import os
    import shutil
    import subprocess
    import sys
    import traceback

    sys.path.insert(0, "/opt/tessiq/pipeline")
    import numpy as np
    from ipsae_parse import (
        parse_ipsae_txt,
        run_ipsae,
        stage_boltz_for_ipsae,
        write_prediction_bundle,
    )

    ipsae_py = Path(os.environ["IPSAE_PY"])
    out: list[dict] = []

    # One alignment for the whole batch: it describes the target, which does
    # not vary by design. Kept out of the per-design directory so re-running
    # a design cannot leave a half-written copy behind.
    msa_path: Path | None = None
    if target_msa_a3m:
        msa_path = Path(WORK) / "target_msa.a3m"
        msa_path.parent.mkdir(parents=True, exist_ok=True)
        msa_path.write_text(target_msa_a3m)
    msa_fields = _msa_provenance(target_msa_a3m, target_msa_name)

    for i, d in enumerate(designs):
        did = d["design_id"]
        rec = dict(d)
        # The working directory must not contain the substring "pae": ipsae.py
        # locates its sibling files with a blind str.replace over the whole
        # path. stage_boltz_for_ipsae asserts this, but keep the name clean.
        work = Path(WORK) / f"d{i:05d}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            fasta = work / "complex.fasta"
            fasta.write_text(
                _fasta(d["sequence"], target_sequence, target_msa=msa_path)
            )

            pred = work / "pred"
            cmd = [
                "boltz", "predict", str(fasta),
                "--out_dir", str(pred),
                "--cache", f"{CACHE}/boltz",
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                # Without this Boltz emits only summary confidence, not the
                # residue x residue matrix ipSAE needs.
                "--write_full_pae",
                "--output_format", "mmcif",
                "--override",
                # boltz==2.2.0's fast triangular-mult path imports
                # cuequivariance_torch, which this image does not install, so
                # without this flag every fold dies mid-forward with
                # ModuleNotFoundError (`boltz/model/layers/triangular_mult.py:22`;
                # the only guard is compute capability >= 8.0,
                # `boltz/model/models/boltz2.py:360-366`, and the H100 is 9.0).
                #
                # Corrected 2026-11-29: this comment used to say the flag
                # "costs nothing" because cuequivariance's fast path only
                # supports SM100f (B200/B300), not H100. That limit is real
                # but it belongs to `triangle_attention`, a different
                # function. The one boltz calls here,
                # `triangle_multiplicative_update`, is a Triton kernel with no
                # SM100f restriction (its documented limit is hidden_dim
                # multiples of 32), so it does run on sm_90. Treat this flag
                # as an UNMEASURED numerical change -- the same mathematics by
                # a different implementation -- not a free one. Installing
                # cuequivariance-torch + cuequivariance-ops{,-torch}-cu13
                # instead was verified to work (3 x 28 designs, 28/28 each),
                # which is the comparison still to make.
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
            pae_arr = _arr(paes, "pae")
            plddt_arr = _arr(plddts, "plddt")

            # Attached before scoring: a prediction that then fails to score
            # is exactly the one worth being able to re-examine.
            rec["_prediction_npz"] = write_prediction_bundle(pae_arr, plddt_arr, conf)

            staged_dir = work / "ips"
            structure = stage_boltz_for_ipsae(
                structure=cifs[0],
                pae=pae_arr,
                plddt=plddt_arr,
                confidence_json=conf,
                stem=f"d{i:05d}",
                outdir=staged_dir,
            )
            txt = run_ipsae(
                ipsae_py,
                staged_dir / f"pae_d{i:05d}.npz",
                structure,
                pae_cutoff,
                dist_cutoff,
            )
            s = parse_ipsae_txt(txt, binder_chain="A", target_chain="B")

            rec.update(
                ipsae_min=s.ipsae_min,
                ipsae_max=s.ipsae_max,
                ipsae_binder_to_target=s.ipsae_binder_to_target,
                ipsae_target_to_binder=s.ipsae_target_to_binder,
                ipsae_source="boltz2+ipsae.py",
                # Read back off ipsae.py's own output rather than echoed from
                # the argument, so the record states the cutoff the script
                # actually used. ipSAE cannot be compared across cutoffs, and
                # the cutoff is not recoverable from the score.
                ipsae_pae_cutoff=s.pae_cutoff,
                ipsae_dist_cutoff=s.dist_cutoff,
                iptm=s.iptm_af if s.iptm_af >= 0 else None,
                pdockq=s.pdockq,
                pdockq2=s.pdockq2,
                lis=s.lis,
                **msa_fields,
            )
            if not s.has_interface:
                rec["notes"] = (rec.get("notes") or "") + " no interface contacts;"
            rec["structure_path"] = str(structure.name)
            rec["_cif"] = structure.read_text()
        except Exception as e:  # noqa: BLE001
            rec["score_error"] = f"{type(e).__name__}: {e}"
            rec["_traceback"] = traceback.format_exc()[-2000:]
            rec.update(msa_fields)
            rec.setdefault("ipsae_pae_cutoff", float(pae_cutoff))
            rec.setdefault("ipsae_dist_cutoff", float(dist_cutoff))
        finally:
            shutil.rmtree(work / "pred", ignore_errors=True)
        out.append(rec)

    return out


@app.function(image=image, timeout=60 * 60, cpu=2.0)
def rescore_batch(
    items: list[dict],
    pae_cutoff: float = DEFAULT_PAE_CUTOFF,
    dist_cutoff: float = DEFAULT_DIST_CUTOFF,
) -> list[dict]:
    """Recompute ipSAE from already-folded predictions. No GPU.

    Each item is {design_id, cif (text), prediction_npz (bytes)} -- the
    structure and the bundle `score_batch` kept. ipSAE is a pure function of
    those plus the two cutoffs, so this answers "what would this design have
    scored at a different cutoff" exactly, on the same matrix, with no
    re-folding and therefore no fold-to-fold noise in the comparison.

    This runs on the identical image as `score_batch`, so it is the same
    `ipsae.py` at the same commit, not a second implementation.
    """
    import os
    import sys
    import traceback

    sys.path.insert(0, "/opt/tessiq/pipeline")
    from ipsae_parse import (
        parse_ipsae_txt,
        read_prediction_bundle,
        run_ipsae,
        stage_boltz_for_ipsae,
    )

    ipsae_py = Path(os.environ["IPSAE_PY"])
    out: list[dict] = []

    for i, item in enumerate(items):
        did = item["design_id"]
        rec: dict = {"design_id": did}
        work = Path(WORK) / f"r{i:05d}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            pae, plddt, conf = read_prediction_bundle(item["prediction_npz"])
            cif = work / "src.cif"
            cif.write_text(item["cif"])
            staged_dir = work / "ips"
            structure = stage_boltz_for_ipsae(
                structure=cif,
                pae=pae,
                plddt=plddt,
                confidence_json=conf,
                stem=f"r{i:05d}",
                outdir=staged_dir,
            )
            txt = run_ipsae(
                ipsae_py,
                staged_dir / f"pae_r{i:05d}.npz",
                structure,
                pae_cutoff,
                dist_cutoff,
            )
            s = parse_ipsae_txt(txt, binder_chain="A", target_chain="B")
            rec.update(
                ipsae_min=s.ipsae_min,
                ipsae_max=s.ipsae_max,
                ipsae_binder_to_target=s.ipsae_binder_to_target,
                ipsae_target_to_binder=s.ipsae_target_to_binder,
                ipsae_pae_cutoff=s.pae_cutoff,
                ipsae_dist_cutoff=s.dist_cutoff,
                iptm=s.iptm_af if s.iptm_af >= 0 else None,
                pdockq=s.pdockq,
                pdockq2=s.pdockq2,
                lis=s.lis,
                n0res=s.n0res,
                d0res=s.d0res,
                dist1=s.dist1,
                dist2=s.dist2,
                has_interface=s.has_interface,
            )
        except Exception as e:  # noqa: BLE001
            rec["score_error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-2000:]
        out.append(rec)

    return out


@app.function(image=image, timeout=60 * 30, cpu=1.0)
def fetch_target_msa(sequence: str) -> str:
    """Obtain an a3m alignment for one sequence from the ColabFold MMseqs2 API.

    This is the same call Boltz makes for `--use_msa_server`
    (`boltz/main.py:483`, the unpaired branch), via Boltz's own vendored
    client, so the alignment a campaign folds with is the one Boltz would have
    generated for itself.

    It is also, on the evidence, where the organisers' own `nipah.a3m` came
    from: the query record in that file is named `>101`, and 101 is the
    hard-coded starting index this client numbers submitted queries from
    (`boltz/data/msa/mmseqs2.py:65`). Their README says only "a precompute
    MSA" with no method.

    Separate from scoring on purpose. Scoring must be reproducible from files
    in the repository, not from whatever a third-party server returns today.
    """
    from boltz.data.msa.mmseqs2 import run_mmseqs2

    a3m = run_mmseqs2(
        [sequence],
        "/tmp/msa",
        use_env=True,
        use_pairing=False,
    )[0]
    if not a3m.strip():
        raise RuntimeError("the MSA server returned an empty alignment")
    return a3m


@app.local_entrypoint()
def main(
    config: str = "targets/pdl1.yaml", limit: int = 0, batch: int = 25, resume: bool = False
) -> None:
    """Fold and score every candidate.

    --resume recovers a dispatch a local crash or network drop interrupted
    between a chunk's GPU work finishing and this process collecting it --
    every chunk is spawned rather than mapped directly, and its call id
    saved to disk first, for exactly this reason (2026-11-28 incident: a
    local network drop killed a concurrent dispatch mid-batch, losing a
    finished-but-unreturned result).
    """
    import sys

    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "pipeline"))
    from config import load_config  # noqa: PLC0415

    cfg = load_config(repo / config if not Path(config).is_absolute() else config)
    outdir = repo / "out" / cfg.name
    pending_dir = outdir / ".pending_calls"

    if resume:
        from resilient_call import pending_calls  # noqa: PLC0415

        calls = pending_calls(pending_dir)
        if not calls:
            print(f"[info] no pending calls under {pending_dir}")
            return
        scored = _resume_chunks(calls)
    else:
        import validate_target as vt  # noqa: PLC0415

        report = vt.validate(cfg)
        if not report.ok:
            print(vt.render(report, cfg))
            raise SystemExit("[ABORT] target validation failed")

        msa_text, msa_name = load_target_msa(cfg, report.sequence)

        candidates_path = outdir / "candidates.jsonl"
        if not candidates_path.exists():
            raise SystemExit(
                f"no candidates at {candidates_path}\n"
                f"Run generation first:\n"
                f"    modal run modal/app_boltzgen.py --config {config}\n"
                f"    modal run modal/app_mosaic.py   --config {config}"
            )
        designs = [
            json.loads(l) for l in candidates_path.read_text().splitlines() if l.strip()
        ]
        if limit:
            designs = designs[:limit]
        print(f"[info] scoring {len(designs)} candidate(s) against {cfg.name} chain {cfg.chain}")
        print(
            f"[info] ipsae.py cutoffs: pae={cfg.scoring.pae_cutoff:g} "
            f"dist={cfg.scoring.dist_cutoff:g}; "
            f"target MSA: {msa_name or 'none (empty)'}"
        )

        chunks = [designs[i : i + batch] for i in range(0, len(designs), batch)]
        scored = _score_chunks(
            chunks,
            report.sequence,
            pending_dir,
            score_kwargs={
                "pae_cutoff": cfg.scoring.pae_cutoff,
                "dist_cutoff": cfg.scoring.dist_cutoff,
                "target_msa_a3m": msa_text,
                "target_msa_name": msa_name,
            },
        )

    (outdir / "structures").mkdir(parents=True, exist_ok=True)
    (outdir / PREDICTIONS_DIR).mkdir(parents=True, exist_ok=True)
    records_path = outdir / "scored" / "records.jsonl"
    records_path.parent.mkdir(parents=True, exist_ok=True)

    # Written before partitioning, so a FAILED fold keeps its matrix too:
    # that is the one a score failure has to be diagnosed from, and it cost
    # the same GPU minutes as a successful one. partition_scored reduces a
    # failed row to design_id + score_error, so this has to happen first.
    n_pred = 0
    for r in scored:
        bundle = r.pop("_prediction_npz", None)
        if bundle:
            q = outdir / PREDICTIONS_DIR / f"{r['design_id']}.npz"
            q.write_bytes(bundle)
            r["prediction_path"] = str(q.relative_to(repo))
            n_pred += 1

    ok, errors = partition_scored(scored)
    n_err = len(errors)
    with records_path.open("w") as fh:
        for r in ok:
            cif = r.pop("_cif", None)
            r.pop("_traceback", None)
            if cif:
                p = outdir / "structures" / f"{r['design_id']}.cif"
                p.write_text(cif)
                r["structure_path"] = str(p.relative_to(repo))
            fh.write(json.dumps(_public_record(r)) + "\n")

    # Failed folds are dropped from records.jsonl (the funnel downstream has
    # no slot for a design with no structure), but the count must stay
    # visible rather than silently vanish -- this stage's own docstring says
    # the funnel can account for them.
    errors_path = outdir / "scored" / "score_errors.json"
    errors_path.write_text(
        json.dumps({"n_total": len(scored), "n_failed": n_err, "errors": errors}, indent=2)
    )

    print(f"[OK] scored {len(scored) - n_err}/{len(scored)}; {n_err} failed")
    print(f"     records:     {records_path}")
    print(f"     errors:      {errors_path}")
    print(f"     predictions: {outdir / PREDICTIONS_DIR} ({n_pred} kept)")
    print(f"     next:        ./run.py select {config}")
