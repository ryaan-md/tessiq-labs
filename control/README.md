# PD-L1 positive control

A ranked list of ipSAE scores has nothing to calibrate against on its own.
This directory adds that calibration: it runs sequences with a known,
documented relationship to PD-L1 through the pipeline's existing scoring
path (`modal/app_score.py::score_batch`, unmodified) and reports where they
land relative to the filter threshold the real pipeline uses.

It matters more than usual here because the score itself has a documented
weakness: a pre-registered benchmark against 378 experimentally assayed
de novo binders found ipSAE's accuracy at predicting real binding was
0.512 — chance (recorded in `egfr_groundtruth/REPORT.md`). This control cannot
fix that. It can only
show, honestly, whether this pipeline's scoring distinguishes a known
PD-L1 binder from an arbitrary sequence at all.

## What's here

| File | What |
|---|---|
| `pdl1_positive_control.jsonl` | The committed control dataset (6 records). |
| `build_control_set.py` | Regenerates the dataset above from `targets/structures/4zqk_reference_complex.cif`. No network, no GPU. |
| `positive_control.py` | Harness: loads the control set, shapes it for `score_batch`, and summarizes/renders the scored result. No network, no GPU. |
| `../modal/app_positive_control.py` | The one piece that actually touches a GPU: imports `score_batch` from `modal/app_score.py` unmodified and runs the control set through it. |

## The dataset

Two categories (a third, "near-negative", was explicitly scoped out of this
task and is not included):

- **`true_positive`** (1 record) — the PD-1 ectodomain, chain B of the solved
  PD-1/PD-L1 co-crystal **4ZQK**, read straight off
  `targets/structures/4zqk_reference_complex.cif` (already vendored in this
  repo; chain A of the same file is PD-L1, the scoring target). PD-1 is
  PD-L1's natural receptor. 106 aa, single chain — scoreable by this
  pipeline exactly as a design would be.

- **`true_negative`** (5 records) — random permutations of the true
  positive's sequence (`random.Random(seed).shuffle`, seeds 1–5). Shuffling
  holds length and amino-acid composition exactly constant, so the
  comparison is not confounded by either; it destroys the ordering the
  folded interface depends on.

Every record carries its own `source` (where the sequence came from) and
`notes` (what's actually known about it). Regenerate with:

```sh
.venv/bin/python control/build_control_set.py
```

## Running it

```sh
modal run modal/app_positive_control.py::score_controls --config targets/pdl1.yaml
```

This folds each control sequence against the PD-L1 target with Boltz-2 and
scores it with `ipsae.py`, via the identical `score_batch` function a real
design is scored with. It writes `out/pdl1_demo/positive_control/records.jsonl`
and prints a report: each control's `ipsae_min`, whether it clears
`filters.ipsae_min` (0.0795 — refit on the EGFR ground-truth benchmark's train
half; the published 0.61 admitted 5 of 190 held-out designs, see
`egfr_groundtruth/CASCADE_AUDIT.md`), and a plain verdict on whether the known
binder separates from the shuffled negatives.

## Status: run, and it does not separate

**It has been run**, twice — once with the target folded on its own and once
against the target alignment the scoring stage now supplies by default — as
part of measuring what that alignment does (`docs/TOOL_FACTS.md` section 1).
Both runs went through `modal/app_positive_control.py::score_controls`, which
imports `score_batch` from `modal/app_score.py` unmodified.

| | true positive | negatives (mean) | negatives (max) | margin, TP − best negative |
|---|---|---|---|---|
| no target alignment | 0.030386 | 0.042314 | 0.096394 | **−0.066008** |
| with target alignment | 0.822960 | 0.594860 | 0.889083 | **−0.066123** |

**A shuffle outscores the real binder, in both conditions.** The alignment
lifts the known binder by +0.793 and the shuffles by a mean of +0.553, so the
margin is unchanged and still the wrong sign — which is the measurement
behind the statement that the alignment buys comparability with the
organisers rather than accuracy. Against the cascade's refitted
`filters.ipsae_min` of 0.0795 the alignment admits all six controls; without
it the real binder is rejected while two shuffles are admitted. Neither
setting discriminates here.

**How much weight this can bear.** One true positive and five negatives, on
one target, and a 0.066 margin sits well inside the ±0.202 noise floor of
re-folding the same sequence unseeded — so the margin's agreement to three
decimal places between the two conditions is coincidence rather than
precision, and this establishes a direction rather than a magnitude. The
control's own "binder" is a natural immunoglobulin domain that would itself
benefit from an alignment it is not given. The instrument that can settle
what this one cannot is `egfr_groundtruth/`, on 378 real laboratory outcomes,
and it finds the score does separate real binders from non-binders at AUROC
0.756 — a different claim from separating one natural domain from shuffles of
itself, and both are reported.

What is committed here is the dataset and the harness, verified to:

- load, validate, and shape correctly (`tests/test_positive_control.py`,
  no network, no GPU — part of `make test`);
- import `modal/app_score.py::score_batch` and construct a real request
  against it without modifying that file;
- be re-runnable with the one command above.

**Cost, measured:** $0.6129 for both control runs together, which is the
figure to quote rather than the "handful of H100-minutes" this file estimated
before they were executed.

## Reading the result

The verdict printed by `positive_control.render()` answers two questions
plainly, whatever the answer turns out to be:

1. Does the known PD-1 binder score above every shuffled negative? **No.**
2. Does it clear `filters.ipsae_min` — the threshold the real pipeline
   filters designs on — while the negatives do not? **No**, in either
   direction: with the alignment all six clear it, without it the real
   binder is the one that does not.

Nothing in this harness adjusts a threshold, a filter, or a score in
response to the outcome, and nothing was adjusted in response to this one.
The commitment that a non-separating control would be reported in those
words was made before the run; the table above is it.
