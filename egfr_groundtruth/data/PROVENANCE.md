# Data provenance

## Source

[adaptyvbio/egfr_competition_2](https://github.com/adaptyvbio/egfr_competition_2),
pinned to commit `7076113f1a68873ff9ebdbef5a7369b90f4d920f` (2026-11-26) --
see `data/raw/manifest.json` for the exact fetch (URLs, sha256 of every
downloaded file, fetch timestamp). Re-fetch with
`egfr_groundtruth/fetch_dataset.py`.

**License**: data is [ODbL](https://opendatacommons.org/licenses/odbl/),
code is Apache-2.0 (the fetched `LICENSE.md`). Attribution: Adaptyv Bio,
EGFR Protein Design Competition round 2, hosted in partnership with Polaris
and Dimension.

## What's in the dataset

`egfr_groundtruth/data/egfr_round2_designs.jsonl`: one row per **design**
(`build_dataset.py::Design`), built from `results/result_summary.csv`
after excluding 2 reference controls (below). `egfr_groundtruth/data/
reference_controls.jsonl`: those 2 excluded rows, kept for transparency.
`egfr_groundtruth/data/egfr_target.fasta`: the recovered EGFR target
sequence (below).

### The 400-vs-402 discrepancy, resolved

`result_summary.csv` has 402 data rows, but the README and
`destress_binder_with_egfr.csv` both say 400 designs were selected and
synthesised. The difference is exactly 2 rows with an **empty `username`**
and no AF2/ESM metrics: `Cetuximab_scFv` (a clinically-approved anti-EGFR
antibody fragment) and `Human_EGF` (EGFR's natural ligand). These are
Adaptyv's own known-binder plate controls, not blind competitor
submissions -- confirmed by their absence from `destress_binder_with_egfr.csv`
(400 rows, matching the README's count) and the empty `username` field.
`build_dataset.py::split_reference_controls` excludes them and asserts
exactly these two IDs are what gets excluded, so a future upstream change
that adds or removes a control fails loudly rather than silently changing
the population.

### "53 binders", resolved

Excluding the 2 controls above, 55 - 2 = **53** of the 400 designs have
`binding == true` -- matching the competition's own headline number exactly.
(Both controls are themselves `binding == true`, which is why they inflate
the naive count to 55 if not excluded -- a real binder control is not
surprising to find bound, but it would be double-counted here without
being the output of anyone's design pipeline.)

### What "binding" actually measures

Adaptyv's assay is Bio-Layer Interferometry (BLI): a multi-cycle kinetic
assay (antigen concentrations 1000-10 nM, duplicate measurements, 1:1
binding-model fit per replicate) yields a KD per replicate
(`replicate_summary.csv`), summarised per design
(`result_summary.csv::kd`, and the `binding_strength` bucket it falls into:
`none` / `weak` / `medium` / `strong`). This benchmark's boolean `binding`
field is `binding_strength in {weak, medium, strong}` (i.e. Adaptyv's own
`binding` column, taken as-is) -- not a KD cutoff chosen here. 347 of 400
designs have no fitted KD at all (`binding_strength == none`): BLI did not
detect binding, not "binding was weak but measured."

### Expression vs. binding -- the distinction the task asked to preserve

22 of the 400 designs have `expression == "none"`: fewer than 0.02 µg/mL
protein was produced by Adaptyv's cell-free expression system (the
fetched `README.md`'s stated cutoff), so the design was **never
synthesised in enough quantity to test**, not tested-and-failed. Those 22
designs have `binding == "unknown"` in the raw data; this benchmark stores
that as `binding: null` and `tested_for_binding: false`, and **every
statistic in `egfr_groundtruth/REPORT.md` excludes them** rather than
counting them as non-binders. `build_dataset.py` asserts
`tested_for_binding == expressed` for every row and raises if that ever
breaks, specifically because it is the invariant this distinction depends
on. AF2/ESM metrics (`pae_interaction`, `iptm`, `plddt`, `esm_pll`) are
still present for these 22: they are computed from the sequence alone,
before any wet-lab step, so non-expression doesn't affect them.

Of the 378 expressed-and-tested designs, 53 bound (14.0%).

### The EGFR target sequence

Recovered directly from the competition's own data, not looked up
independently: `destress_binder_with_egfr.csv::full_sequence` is each
design's AF2 structure prediction, as one concatenated sequence --
empirically, each design's own binder sequence (from `result_summary.csv`)
followed by one shared 621-residue suffix. `build_dataset.py::
recover_target_sequence` strips every design's own sequence off the front
of its `full_sequence` row and asserts the 400 remainders are byte-for-byte
identical before trusting the result -- so the target sequence is
cross-validated against all 400 designs' own AF2 predictions, not asserted
from one row or an external accession number. It is consistent with human
EGFR (UniProt P00533) extracellular domain (domains I-IV, approximately
mature residues 25-645).

This is the sequence `score_candidates.py` folds every design against, so
the scoring in this benchmark targets exactly what Adaptyv modelled, and by
extension what the real assay's immobilised antigen was.

## Columns kept (`egfr_round2_designs.jsonl`)

| field | source | meaning |
|---|---|---|
| `design_id` | `name` | Unique per design (verified). |
| `username` | `username` | Submitting team/person. |
| `sequence` | `sequence` | The binder sequence as submitted; validated as the 20 standard amino acids, no leading/trailing whitespace. |
| `length` | derived | `len(sequence)`. |
| `expression` | `expression` | `none` \| `low` \| `medium` \| `high`. |
| `expressed` | derived | `expression != "none"`. |
| `tested_for_binding` | derived | Whether BLI was actually run (`== expressed`, asserted). |
| `binding` | `binding` | `true` / `false` / `null` (never tested). |
| `binding_strength` | `binding_strength` | `none` \| `weak` \| `medium` \| `strong` \| `unknown`. |
| `kd` | `kd` | Fitted dissociation constant (M), or `null` if no fit. |
| `af2_pae_interaction`, `af2_iptm`, `af2_plddt` | `pae_interaction`, `iptm`, `plddt` | **Adaptyv's own** AlphaFold2/ColabFold metrics (5 models, 3 recycles, 3 seeds, with templates) -- not this pipeline's Boltz-2/ipSAE scoring. Used for the cascade's `interface_confidence` stage (see REPORT.md section 4) precisely because they are an independent AF2 run, already paid for by Adaptyv, rather than a second refold this benchmark would have to pay for again. |
| `esm_pll` | `esm_pll` | ESM2 (`esm2_t33_650M_UR50D`) pseudo-log-likelihood, unnormalised by length. |
| `similarity_check` | `similarity_check` | `identity * coverage` against reference databases; `null` if no match. Not used by this benchmark's metrics, kept for completeness. |

Not kept: `dna` (reverse-translated construct, irrelevant to scoring),
`design_models` (generation method self-reported by the submitter, free
text).

## What was fetched but not committed

`destress_binder_with_egfr.csv` (used only to recover and cross-validate
the EGFR target sequence above) is not committed: it is 1.1 MB of mostly
unrelated DE-STRESS structural metrics, and the one fact this benchmark
needs from it (the recovered target sequence) is committed separately in
`egfr_target.fasta` with its own provenance header. Re-fetch it with
`fetch_dataset.py` to re-run the cross-validation.
