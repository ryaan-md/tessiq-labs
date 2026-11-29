"""Two CPU-only tools that sit beside the scoring stage.

`rescore` recomputes ipSAE from predictions already on disk, at whatever
cutoffs you ask for. It exists because the PAE cutoff changes the ipSAE value
and the value carries no record of which cutoff produced it, so the only
honest way to choose a cutoff is to score the same predictions at both and
look. Since modal/app_score.py now keeps each fold's error matrix, that
comparison is a CPU second per design instead of a GPU re-fold -- and it is a
*paired* comparison on one matrix, with no fold-to-fold noise mixed in.

`fetch_msa` obtains an a3m for the campaign target from the ColabFold MMseqs2
server, the same way Boltz's own `--use_msa_server` does. The organisers'
pipeline folds the target against a precomputed alignment; this repository
folded it against nothing, which is a different prediction and so a different
score. Generating the alignment is deliberately a separate, explicit step:
scoring reads a file committed to the repository, not whatever a third-party
server happens to return today.

These live in their own file so `modal run modal/app_score.py` stays
unambiguous -- Modal requires `::name` as soon as a file registers more than
one local entrypoint. The remote functions they call are defined in
modal/app_score.py, which is the file Modal mounts for them; see
modal/app_positive_control.py for the same arrangement.

    modal run modal/app_score_tools.py::rescore --config targets/pdl1.yaml \
        --pae-cutoff 10 --dist-cutoff 10
    modal run modal/app_score_tools.py::fetch_msa --config targets/pdl1.yaml \
        --out targets/msa/pdl1.a3m
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `app_score`
sys.path.insert(0, str(REPO / "pipeline"))

from app_score import (  # noqa: E402  (reuse the scoring path, unmodified)
    PREDICTIONS_DIR,
    app,
    fetch_target_msa,
    rescore_batch,
)


def _load_cfg(config: str):
    from config import load_config  # noqa: PLC0415

    path = Path(config) if Path(config).is_absolute() else REPO / config
    return load_config(path)


@app.local_entrypoint(name="rescore")
def rescore(
    config: str = "targets/pdl1.yaml",
    pae_cutoff: float = 0.0,
    dist_cutoff: float = 0.0,
    indir: str = "",
    out: str = "",
    batch: int = 25,
) -> None:
    """Re-run ipsae.py over kept predictions at the given cutoffs.

    Cutoffs default to the campaign's `scoring` block; 0 means "not
    overridden" because no cutoff of 0 is meaningful.
    """
    cfg = _load_cfg(config)
    pae = pae_cutoff or cfg.scoring.pae_cutoff
    dist = dist_cutoff or cfg.scoring.dist_cutoff

    campaign = Path(indir) if indir else REPO / "out" / cfg.name
    if not campaign.is_absolute():
        campaign = REPO / campaign
    preds = campaign / PREDICTIONS_DIR
    records_path = campaign / "scored" / "records.jsonl"

    if not records_path.exists():
        raise SystemExit(f"no scored records at {records_path}")
    base = [json.loads(l) for l in records_path.read_text().splitlines() if l.strip()]
    if not preds.is_dir() or not any(preds.glob("*.npz")):
        raise SystemExit(
            f"no kept predictions under {preds}.\n"
            f"ipSAE cannot be recomputed from a structure alone -- it needs the\n"
            f"predicted-alignment-error matrix, and runs from before this was\n"
            f"added deleted it (modal/app_score.py used to rmtree the Boltz\n"
            f"output directory). Re-score this campaign on a GPU to produce\n"
            f"them:\n"
            f"    modal run modal/app_score.py --config {config}"
        )

    items: list[dict] = []
    missing: list[str] = []
    for r in base:
        did = r["design_id"]
        npz = preds / f"{did}.npz"
        cif = campaign / "structures" / f"{did}.cif"
        if not npz.exists() or not cif.exists():
            missing.append(did)
            continue
        items.append(
            {
                "design_id": did,
                "cif": cif.read_text(),
                "prediction_npz": npz.read_bytes(),
            }
        )

    print(
        f"[info] rescoring {len(items)}/{len(base)} design(s) from {campaign} "
        f"at pae={pae:g} dist={dist:g}"
    )
    if missing:
        print(f"[warn] no prediction or structure on disk for: {missing}")
    if not items:
        raise SystemExit("[ABORT] nothing to rescore")

    chunks = [items[i : i + batch] for i in range(0, len(items), batch)]
    rescored: list[dict] = []
    for result in rescore_batch.map(
        chunks, kwargs={"pae_cutoff": pae, "dist_cutoff": dist}
    ):
        rescored.extend(result)

    outpath = (
        Path(out)
        if out
        else campaign / "scored" / f"rescored_pae{int(pae):02d}_dist{int(dist):02d}.jsonl"
    )
    if not outpath.is_absolute():
        outpath = REPO / outpath
    outpath.parent.mkdir(parents=True, exist_ok=True)

    by_id = {r["design_id"]: r for r in base}
    n_err = 0
    with outpath.open("w") as fh:
        for r in rescored:
            if r.get("score_error"):
                n_err += 1
            merged = dict(by_id.get(r["design_id"], {}))
            merged.update(r)
            fh.write(json.dumps(merged) + "\n")

    print(f"[OK] rescored {len(rescored) - n_err}/{len(rescored)}; {n_err} failed")
    print(f"     records: {outpath}")


@app.local_entrypoint(name="fetch_msa")
def fetch_msa(config: str = "targets/pdl1.yaml", out: str = "") -> None:
    """Fetch an a3m for the campaign target and write it where scoring can read it."""
    import hashlib  # noqa: PLC0415

    import validate_target as vt  # noqa: PLC0415
    from config import read_a3m_query  # noqa: PLC0415

    cfg = _load_cfg(config)
    report = vt.validate(cfg)
    if not report.ok:
        print(vt.render(report, cfg))
        raise SystemExit("[ABORT] target validation failed")

    print(
        f"[info] requesting an alignment for {cfg.name} chain {cfg.chain} "
        f"({len(report.sequence)} aa) from the ColabFold MMseqs2 server"
    )
    a3m = fetch_target_msa.remote(report.sequence)

    outpath = Path(out) if out else REPO / "targets" / "msa" / f"{cfg.name}.a3m"
    if not outpath.is_absolute():
        outpath = REPO / outpath
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(a3m)

    name, query = read_a3m_query(outpath)
    if query != report.sequence.upper():
        raise SystemExit(
            f"[ABORT] the server returned an alignment whose query record "
            f"({name!r}, {len(query)} aa) is not the target chain "
            f"({len(report.sequence)} aa). Wrote it to {outpath} for "
            f"inspection but it must not be used for scoring."
        )

    n_seqs = sum(1 for line in a3m.splitlines() if line.startswith(">"))
    print(f"[OK] wrote {outpath}")
    print(f"     query record: {name!r} ({len(query)} aa, matches the target)")
    print(f"     sequences:    {n_seqs}")
    print(f"     sha256:       {hashlib.sha256(a3m.encode()).hexdigest()}")
    print("     Point the campaign at it with:")
    print(f"       scoring:\n         target_msa: {outpath.relative_to(REPO)}")
