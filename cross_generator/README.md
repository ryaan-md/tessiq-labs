# Does agreement between the two generation paths predict a better design?

One measurement, over the 219 scored candidates of the PD-L1 pilot campaign.
The result and its caveats are written up in **`docs/JUSTIFICATION.md` §4,
"Does their agreement predict a better design?"** — that section is what to
read; this directory is the arithmetic behind it.

**The answer is no.** Within designs that are actually comparable — same
generation path, same binder format — a design's similarity to the nearest
thing the other path produced is unrelated to its `ipsae_min`
(stratified Spearman ρ = −0.004, 95% CI [−0.13, +0.13], p = 0.95 by a
within-cell permutation test; structural TM-score version ρ = +0.014, CI
[−0.12, +0.14], p = 0.84). Pooled over the whole run the correlation looks
positive (+0.25 and +0.40), and that is an artifact of the five (path, format)
cells having very different score distributions: shuffling scores *within*
cells reproduces the pooled correlation about half the time (p = 0.56), so the
cell composition explains it on its own.

**The shared-proposer caveat applies to all of it.** Mosaic's generation path
*is* BoltzGen's diffusion (`docs/JUSTIFICATION.md` §4), so what is measured
here is cross-method consistency under two different selection pressures, not
two models agreeing from scratch. This measurement can take a widely used
heuristic off the table; it cannot put independence back on it.

## Files

| File | What it is |
|---|---|
| `convergence.py` | The analysis. Its module docstring defines convergence and says why each choice (per-design, two similarity measures, the pipeline's own thresholds, stratification, the control) was made that way. |
| `results.json` | Every number, including the ones the write-up does not quote: per-cell correlations, the thresholded comparison, the within-path control, and three sensitivity analyses. |
| `convergence_table.csv` | One row per design: its cell, its score, and its nearest-neighbour similarity across and within its path, by both measures. The TM-scores in it cannot be recomputed without the campaign's 24 MB of structures, so this table is the committed record of them. |
| `figure.txt` | The figure `docs/JUSTIFICATION.md` §4 carries, written by `render_figure`. A test asserts the document's copy is this file verbatim. |
| `data/pilot_records.jsonl` | The input: the pilot's 219 scored records, byte for byte as the scoring stage wrote them. `data/PROVENANCE.md` has the hashes and the population table. |

## Re-running it

Sequence convergence only — no structures, no optional dependency, about a
minute:

```bash
.venv/bin/python cross_generator/convergence.py --no-structural
```

With the structural half, which needs `tmtools` (optional, `pip install
tmtools`) and the campaign's predicted structures, about 2½ minutes:

```bash
.venv/bin/python cross_generator/convergence.py \
    --structures-root <dir holding pdl1_demo/structures/>
```

Everything is seeded (`SEED = 0`, 20 000 permutations, 2 000 bootstrap
resamples), so a re-run on the same input reproduces `results.json` exactly.
Without `tmtools` or without `--structures-root`, the structural half is
reported as not computed rather than guessed, and the sequence half is
unaffected.

To run it on another campaign, point `--records` at that campaign's
`scored/records.jsonl`. The script needs at least two generation paths in the
records and a finite `ipsae_min` on every row; it names the record that fails
either condition rather than dropping it.

## What this does not measure

- **Whether convergent designs bind.** The outcome variable is `ipsae_min`, a
  confidence score rather than an outcome: it separates real binders from
  non-binders at AUROC 0.756 on 378 laboratory-tested designs
  (`egfr_groundtruth/`) and has no ordering power inside the designs that
  clear the cascade's own threshold. A null result against the score is a
  null result about the score.
- **Convergence of the refinement search.** Every record in this campaign is
  `mosaic` or `boltzgen`; the Mosaic path's gradient-refinement mode — the one
  genuinely different search in the pipeline — did not run, so nothing here
  describes it.
- **Survival through the cascade.** Ten designs of 219 reached the final set,
  under the cascade as it stood before the filter audit.
  Asking whether convergent designs survive more often is the same question
  with a sample too small to answer, so it is not asked here.
