"""Positive control: fold and score known PD-1/PD-L1 binders and shuffled
negatives through the exact same refold-and-score path the generated designs
use.

This file does not modify modal/app_score.py. It imports that module's `app`
and `score_batch` unchanged and registers one more local entrypoint on the
same Modal app, so the control set is folded and scored by the identical GPU
function -- same image, same Boltz-2 version, same ipsae.py invocation -- a
real design would go through.

See control/positive_control.py for how the control set is loaded and the
result is read, and control/pdl1_positive_control.jsonl for the dataset
itself and its provenance.

Cost: the control set is 6 short single-chain sequences (~106-115 aa) folded
against the ~115 aa PD-L1 target -- the same handful of H100-minutes per
design as any other candidate through this scoring path, times 6. This has
NOT been run as part of building this harness; see control/README.md for
why and for the estimate this number is based on.

    modal run modal/app_positive_control.py::score_controls --config targets/pdl1.yaml
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `app_score`, its sibling module
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "control"))

from app_score import (  # noqa: E402  (reuse the scoring path, unmodified)
    PREDICTIONS_DIR,
    _public_record,
    app,
    load_target_msa,
    score_batch,
)


@app.local_entrypoint(name="score_controls")
def score_controls(
    config: str = "targets/pdl1.yaml", out: str = "", control_set: str = ""
) -> None:
    # Named explicitly: modal/app_score.py already registers a local
    # entrypoint called `main` on this same App, and entrypoint names must be
    # unique within an App.
    import positive_control as pc  # noqa: PLC0415
    from config import load_config  # noqa: PLC0415
    import validate_target as vt  # noqa: PLC0415

    cfg_path = REPO / config if not Path(config).is_absolute() else Path(config)
    cfg = load_config(cfg_path)
    report = vt.validate(cfg)
    if not report.ok:
        print(vt.render(report, cfg))
        raise SystemExit("[ABORT] target validation failed")

    records = pc.load_control_set(control_set) if control_set else pc.load_control_set()
    designs = pc.to_candidates(records)
    skipped = [r.control_id for r in records if not r.scoreable]
    print(
        f"[info] scoring {len(designs)} control sequence(s) against "
        f"{cfg.name} chain {cfg.chain}"
        + (f"; skipped (not scoreable): {skipped}" if skipped else "")
    )

    # The control has to go through the identical scoring parameters as a real
    # design, or its thresholds mean nothing: the PAE cutoff and the target
    # alignment both change the number the control is being judged against.
    msa_text, msa_name = load_target_msa(cfg, report.sequence)
    print(
        f"[info] ipsae.py cutoffs: pae={cfg.scoring.pae_cutoff:g} "
        f"dist={cfg.scoring.dist_cutoff:g}; target MSA: {msa_name or 'none (empty)'}"
    )

    scored: list[dict] = []
    for result in score_batch.map(
        [designs],
        kwargs={
            "target_sequence": report.sequence,
            "pae_cutoff": cfg.scoring.pae_cutoff,
            "dist_cutoff": cfg.scoring.dist_cutoff,
            "target_msa_a3m": msa_text,
            "target_msa_name": msa_name,
        },
    ):
        scored.extend(result)

    outpath = Path(out) if out else REPO / "out" / cfg.name / "positive_control" / "records.jsonl"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    preds = outpath.parent / PREDICTIONS_DIR
    with outpath.open("w") as fh:
        for r in scored:
            r = dict(r)
            bundle = r.pop("_prediction_npz", None)
            if bundle:
                preds.mkdir(parents=True, exist_ok=True)
                q = preds / f"{r['design_id']}.npz"
                q.write_bytes(bundle)
                r["prediction_path"] = str(q)
            fh.write(json.dumps(_public_record(r)) + "\n")

    n_err = sum(1 for r in scored if r.get("score_error"))
    print(f"[OK] scored {len(scored) - n_err}/{len(scored)}; {n_err} failed")
    print(f"     records: {outpath}")

    summary = pc.summarize(scored, records, threshold=cfg.filters.ipsae_min)
    print()
    print(pc.render(summary))
