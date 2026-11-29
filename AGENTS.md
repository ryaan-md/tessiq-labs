# AGENTS.md — operating guide for coding agents

This repo is a protein binder-design pipeline plus its public evidence and explainer site.
Read [`README.md`](README.md) first; this file is the literal operating sequence and the
rules that keep a run honest and cheap. Humans: [`docs/GUIDE.md`](docs/GUIDE.md) and
[`docs/TARGET_DAY.md`](docs/TARGET_DAY.md) cover the same ground with more prose.

## Ground rules

1. **Stop and report on any mismatch.** If a command's output disagrees with these docs or
   with a committed record, stop. Do not invent a flag, substitute a command, or edit a
   config to make an error disappear.
2. **Never hand-edit generated artifacts.** CSVs, `funnel.json`, `report.md`, bundles and
   `data/` snapshots are produced by code. Change the code or the config, then regenerate.
3. **Never invent a number.** Every figure you write must trace to a committed file or to
   output you just produced. Missing data is stated as missing, not estimated.
4. **GPU stages cost money.** Dispatch them one at a time, deliberately, and report spend.
   Free stages first, always.
5. **A final set of 0 designs is a stop, not a tuning opportunity.** Do not lower
   `filters.ipsae_min` (or any gate) to fill a set. Report the empty funnel instead.

## Free local sequence (no GPU, no network spend)

```bash
make setup                                  # .venv + deps (uv, Python 3.12)
make test                                   # full suite; must be green before anything else
make validate TARGET=<campaign.yaml>        # HARD GATE: hotspots must resolve
make specs    TARGET=<campaign.yaml>        # BoltzGen spec files
make demo     TARGET=<campaign.yaml>        # synthetic end-to-end dry run (marked SYNTHETIC)
make select   TARGET=<campaign.yaml>        # cascade + diversity + deliverable CSV
make set-size-curve SCORED=out/<campaign>/scored/records.jsonl
```

`validate` re-runs automatically before every GPU stage and exits non-zero on failure.
Eyeball its residue column: the amino-acid letter it prints for each hotspot is the check
that the numbering convention is right. A wrong convention fails silently otherwise.

## GPU stages (Modal, H100s — real money)

```bash
make boltzgen-plan TARGET=<campaign.yaml>   # free: shard plan, no dispatch
make mosaic-plan   TARGET=<campaign.yaml>   # free: shard plan, no dispatch
make boltzgen      TARGET=<campaign.yaml>   # detached, sharded
make mosaic        TARGET=<campaign.yaml>   # detached; MODE=refine|generate
make score         TARGET=<campaign.yaml>   # Boltz-2 refold + ipSAE, detached
```

- **Detached is mandatory.** The dispatchers refuse attached starts; a dropped local
  connection must not kill paid GPUs.
- Each run prints a **run id**. Recover without re-paying:
  `make boltzgen-resume RUN=<id>` / `make boltzgen-collect RUN=<id>` (same for `mosaic-*`);
  scoring resumes with `make score-resume` (per-chunk call ids on disk).
- After any run: confirm `modal app list` shows everything stopped and
  `modal billing summary` billed cost is unchanged. This workspace runs on credits;
  leaving an app running spends them.
- Count-match before selecting: `candidates.jsonl` rows ≈ the budget total, and
  `scored/records.jsonl` rows == candidates rows, with `score_errors.json` inspected.

## Submission sequence

```bash
python submission/build_bundle.py out/<campaign> --competition-cap <N> \
    --set-size-reason "<why N, in one sentence>"
python submission/validate_submission.py out/<campaign>/submission_bundle
```

The upload CSV is exactly `name,sequence`, ranked best first. The set size is a recorded
decision, not a default: `pipeline/set_size_curve.py` measures what each size costs in
collection mean and buys in clusters. Re-run the validator on the exact file immediately
before any upload.

## Forbidden improvisations

- Flipping `target.numbering` because a hotspot reads BURIED (more likely the partner
  chain is still in the structure file).
- Passing `--allow-nonstandard-residues` or `--force` to silence a validator.
- Deleting or widening a filter gate to make a funnel non-empty.
- Publishing a `SYNTHETIC`-marked snapshot as campaign output.
- Copying internal working notes, run-state memos or bulk GPU artifacts into this public
  repo; committed evidence is the light set under `out/<campaign>/` (see its README).

## Where things live

| Question | File |
|---|---|
| How do I run it? | `README.md`, `docs/GUIDE.md` |
| Submission-day checklist | `docs/TARGET_DAY.md` |
| Why each decision? | `docs/JUSTIFICATION.md`, `docs/EXPLAINER.md` |
| What do the upstream tools actually do? | `docs/TOOL_FACTS.md` |
| Is the score validated against lab outcomes? | `egfr_groundtruth/REPORT.md`, `CASCADE_AUDIT.md` |
| What fails? | `control/README.md`, `submission/PITCH.md` §4 |
| Campaign evidence & provenance | `out/gc_5ljy/README.md` |