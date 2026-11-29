# Campaign snapshot: `gc_5ljy` (Hantaan virus Gc, PDB 5LJY chain A)

Committed evidence from the paid run of 2026-11-29. Every figure quoted in the README, the
docs and the website traces to a file in this directory.

| File | What it is |
|---|---|
| `candidates.jsonl` | all **700** generated candidates (588 BoltzGen + 112 Mosaic-refined), the generator→scorer contract |
| `scored/records.jsonl` | all **700** Boltz-2 + ipSAE scored records, 0 score errors |
| `scored/score_errors.json` | the (empty) failure ledger — kept so absence of failures is visible |
| `funnel.json`, `report.md` | per-stage in/out counts with derived rationale, and the human-readable report |
| `rationale.json`, `validation.json` | measured site geometry / hotspot validation for the chosen patch |
| `gc_5ljy_top20.csv`, `gc_5ljy_top50.csv` | ranked deliverable CSVs at two set sizes |
| `set_size_curve/` | what each submitted-set size costs in collection mean and buys in clusters |
| `positive_control/records.jsonl` | the co-crystallized antibody A5 (as scFv) + 5 shuffles, scored through the identical path |
| `submission_bundle/` | the upload CSV (20 designs), metrics CSV, 25 predicted complexes, SUBMISSION.md, TOOLS.md, manifest |

## Snapshot provenance — read before comparing counts

The selection and the bundle were built when the scored pool held **654** designs
(588 BoltzGen + 66 Mosaic). A later Mosaic shard appended **46** more designs, all scored
(`records.jsonl` now holds 700), *after* the bundle was built. So:

- `funnel.json` / `report.md` / `submission_bundle/` describe the **654-design selection**
  (64 above the ipSAE gate → 25 above the 0.15 submission floor → 25 selected, 20 uploaded).
- `candidates.jsonl` / `scored/records.jsonl` describe the **full 700-design pool**.

The bundle is the deliverable as submitted; it was not rebuilt after the last shard landed.
To rebuild it from the full pool (free, local, same filters):

```bash
make select TARGET=input/gc_5ljy.yaml
python submission/build_bundle.py out/gc_5ljy --competition-cap 20 \
    --set-size-reason "20 keeps the collection mean high while covering every cluster"
python submission/validate_submission.py out/gc_5ljy/submission_bundle
```

Bulk artifacts (per-design PAE matrices, the 700 predicted complexes, generator run stores)
are intentionally not committed — they are regenerable with the commands in the root README
and account for ~1 GB of GPU output. The 25 complexes that ship with the submission are
committed under `submission_bundle/complexes/`.