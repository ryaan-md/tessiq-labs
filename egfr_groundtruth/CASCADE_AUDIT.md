# Filter cascade audit against real laboratory outcomes

Every stage of `pipeline.selection.run_cascade` measured against the 378 EGFR round-2 designs with a known binding outcome (53 real binders, 14.0%), and the developability gates additionally measured against the expression outcome of all 400. No GPU: every score this reads already exists on main.

**Discipline.** Part 1 is descriptive -- nothing is fitted, so it uses the whole labelled pool. Part 2 fits thresholds on the 188-design train half of the benchmark's own stratified split and quotes every result from the 190-design held-out half, which no fitting step saw. The competition target is a different protein: a threshold fitted until these particular 53 molecules pass would not transfer, and quoting performance from the data it was fitted on would throw away the one strong claim this project owns.

## 1. Every stage, measured against binding

Each rule applied **alone** to all 378 labelled designs. Not in cascade order: in cascade order a rule's cost hides behind whatever ran before it. `ratio` is the binder removal rate divided by the non-binder removal rate -- **above 1 means the rule removes real binders faster than it removes non-binders**, which makes the shortlist worse than not filtering at all on that axis. `p` is the exact one-sided probability of removal being this concentrated among binders by chance.

| stage | rule | removes binders | share of binders | removes non-binders | share of non-binders | ratio | p | verdict |
|---|---|---|---|---|---|---|---|---|
| `spec_compliance` | length <= 250 and 20 standard residues | 0/53 | 0.0% | 0/325 | 0.0% | n/a | -- | INTEGRITY GUARD (not a predictor; drops 0 here) |
| `dedupe` | exact duplicate sequences removed | 0/53 | 0.0% | 0/325 | 0.0% | n/a | -- | INTEGRITY GUARD (not a predictor; drops 0 here) |
| `sequence_qc` | forbid_cysteine (reject any cysteine) | 40/53 | 75.5% | 176/325 | 54.2% | 1.39 | 0.002 | HARMFUL |
| `sequence_qc` | gravy < 0.4 | 0/53 | 0.0% | 11/325 | 3.4% | 0.00 | 1.000 | NEAR-INERT (touches <5% of both classes; must not be claimed as a working filter) |
| `sequence_qc` | instability_index < 40 | 37/53 | 69.8% | 148/325 | 45.5% | 1.53 | 0.001 | HARMFUL |
| `sequence_qc` | max_cysteines = 4 (hypothetical cap) | 31/53 | 58.5% | 82/325 | 25.2% | 2.32 | 0.000 | HARMFUL |
| `sequence_qc` | max_cysteines = 6 (hypothetical cap) | 1/53 | 1.9% | 9/325 | 2.8% | 0.68 | 0.784 | NEAR-INERT (touches <5% of both classes; must not be claimed as a working filter) |
| `sequence_qc` | max_hydrophobic_run <= 5 | 11/53 | 20.8% | 81/325 | 24.9% | 0.83 | 0.794 | HELPFUL |
| `sequence_qc` | require_even_cysteines (reject an unpaired thiol) | 0/53 | 0.0% | 47/325 | 14.5% | 0.00 | 1.000 | HELPFUL (removes only non-binders) |
| `self_consistency` | scrmsd < 2.0 A | 0/53 | -- | 0/325 | -- | n/a | -- | NOT MEASURABLE (field absent for every record) |
| `interface_confidence` | iptm > 0.50 | 9/53 | 17.0% | 148/325 | 45.5% | 0.37 | 1.000 | HELPFUL |
| `interface_confidence` | pae_interaction < 10.0 A | 0/53 | -- | 0/325 | -- | n/a | -- | NOT MEASURABLE (field absent for every record) |
| `ipsae_threshold` | ipsae_min > 0.61 | 48/53 | 90.6% | 313/325 | 96.3% | 0.94 | 0.979 | NEUTRAL (no discrimination) |

- **exact duplicate sequences removed** -- integrity guard, not a predictor: it drops nothing here because this dataset has no exact duplicates
- **forbid_cysteine (reject any cysteine)** -- the single largest harmful filter in the cascade, and the reason the original task was opened. Note it is the only rule here with a ratio above 1 that also looks defensible on expression (section 2) -- the trade is priced in section 6.
- **instability_index < 40** -- the second harmful filter, and the one with no defence left: section 2 shows it does not predict expression either, which is the only outcome it claims.
- **scrmsd < 2.0 A** -- cannot be audited here -- `score_candidates.py` recorded no `scrmsd` for this benchmark, so this dataset says nothing about it either way. Left at its published value for exactly that reason: an unmeasured gate is not the same as a gate shown to be useless, and this audit will not pretend otherwise.
- **ipsae_min > 0.61** -- reads NEUTRAL, and that is about the **cutoff**, not the score. `ipsae_min` separates binders from non-binders at AUROC 0.756 over the whole population. The 0.61 cutoff sits so far up the distribution that it removes 90.6% of binders and 96.3% of non-binders -- nearly everything, which is why the two rates are almost equal. This is a mis-calibrated threshold on a working score, and it is the one threshold section 3 refits.

`interface_confidence` above is fed **this pipeline's own Boltz-2 `iptm`**, which is the predictor its 0.50 default was calibrated against. The same two rules fed Adaptyv's published **AF2** numbers instead -- which is what this benchmark did when it was first built, and an apples-to-oranges comparison:

| stage | rule | removes binders | share of binders | removes non-binders | share of non-binders | ratio | p | verdict |
|---|---|---|---|---|---|---|---|---|
| `interface_confidence` | iptm > 0.50 | 6/53 | 11.3% | 98/325 | 30.2% | 0.38 | 0.999 | HELPFUL |
| `interface_confidence` | pae_interaction < 10.0 A | 29/53 | 54.7% | 244/325 | 75.1% | 0.73 | 0.999 | HELPFUL |

`pae_interaction` and `scrmsd` are marked NOT MEASURABLE for the same honest reason: `score_candidates.py` recorded `iptm` for all 400 designs but never recorded either of those two, and `run_cascade` lets a `None` through. On this benchmark both gates are therefore inert *because the inputs are missing*, which is not the same finding as a gate that fires and removes the wrong designs. Nothing here licenses either keeping or deleting them, so both keep their published values and this audit records that it could not test them. Settling them needs a scoring run that records the fields -- which is a GPU job, and is named here as the gap it is rather than filled with a guess.

## 2. The developability gates against what they actually claim

`forbid_cysteine`, `instability_index`, `gravy` and `max_hydrophobic_run` were not written to predict binding. They were written to predict **expression and manufacturability**. All 400 designs carry an expression outcome (22 never expressed), so each gate can be checked against its own stated purpose. Positives here are designs that **did** express, so `ratio` above 1 again means the gate removes the good ones faster.

| stage | rule | removes expressers | share of expressers | removes non-expressers | share of non-expressers | ratio | p | verdict |
|---|---|---|---|---|---|---|---|---|
| `sequence_qc` | forbid_cysteine (reject any cysteine) | 216/378 | 57.1% | 21/22 | 95.5% | 0.60 | 1.000 | HELPFUL |
| `sequence_qc` | require_even_cysteines (reject an unpaired thiol) | 47/378 | 12.4% | 3/22 | 13.6% | 0.91 | 0.710 | NEUTRAL (no discrimination) |
| `sequence_qc` | max_cysteines = 6 (hypothetical cap) | 10/378 | 2.6% | 1/22 | 4.5% | 0.58 | 0.882 | NEAR-INERT (touches <5% of both classes; must not be claimed as a working filter) |
| `sequence_qc` | max_cysteines = 4 (hypothetical cap) | 113/378 | 29.9% | 3/22 | 13.6% | 2.19 | 0.076 | harmful trend (not significant) |
| `sequence_qc` | max_hydrophobic_run <= 5 | 92/378 | 24.3% | 7/22 | 31.8% | 0.76 | 0.852 | HELPFUL |
| `sequence_qc` | instability_index < 40 | 185/378 | 48.9% | 12/22 | 54.5% | 0.90 | 0.767 | HELPFUL |
| `sequence_qc` | gravy < 0.4 | 11/378 | 2.9% | 0/22 | 0.0% | inf | 0.532 | NEAR-INERT (touches <5% of both classes; must not be claimed as a working filter) |

## 3. Threshold decisions, fitted on the train half only

A cutoff is only refitted when its feature separates binders on the train half: bootstrap AUROC 95% CI lower bound above 0.5. This is the refusal `tune.tune_ipsae_threshold` already applies to `ipsae_min`, applied to every threshold. With 26 train positives, fitting a cutoff to a feature that cannot separate is fitting noise, and it is the fastest way to produce a number that collapses on a new target.

| feature | train AUROC | 95% CI | separates? | default | fitted | decision |
|---|---|---|---|---|---|---|
| `ipsae_min` | 0.819 | [0.747, 0.883] | yes | 0.61 | 0.0795 | refit on train |
| `iptm` | 0.714 | [0.626, 0.796] | yes | 0.5 | 0.6680 | refit on train |
| `pae_interaction` | n/a | n/a | no | 10.0 | -- | keep default |
| `instability_index` | 0.395 | [0.288, 0.504] | no | 40.0 | -- | keep default (not fitted) |
| `gravy` | 0.465 | [0.365, 0.566] | no | 0.4 | -- | keep default (not fitted) |
| `max_hydrophobic_run` | 0.465 | [0.348, 0.576] | no | 5.0 | -- | keep default (not fitted) |

- **`ipsae_min`** -- train AUROC 0.819, 95% CI [0.747, 0.883] clears 0.5: the feature really separates, so a cutoff fitted on train is fitting signal.
- **`iptm`** -- train AUROC 0.714, 95% CI [0.626, 0.796] clears 0.5: the feature really separates, so a cutoff fitted on train is fitting signal.
  - **Not shipped.** fitted to 0.6680 on train and **not shipped**; the published 0.5 is kept. The reason is redundancy, decided on the train half alone. `iptm` and `ipsae_min` are two readings of the same Boltz-2 complex prediction, and on train they rank the designs nearly together (Spearman 0.786, above the 0.7 this audit treats as redundant). Of the 117 designs the fitted `iptm` cutoff removes on train, only 8 are ones the fitted `ipsae_min` cutoff had not already removed. So a second fitted cutoff on the same signal costs a further slice of the candidate pool to re-apply a confidence measure the cascade has already applied. One fitted cutoff per independent signal: `ipsae_min` gets it, because it separates better on train (AUROC 0.819 vs 0.714), and `iptm` stays the loose published sanity floor it was meant to be -- is there a predicted interface at all.
- **`pae_interaction`** -- not measurable on this benchmark: the field is absent for every record, so nothing can be fitted and nothing can be audited.
- **`instability_index`** -- train AUROC 0.395, 95% CI [0.288, 0.504] does not clear 0.5: chance cannot be ruled out, so a fitted cutoff would be noise. Default kept; whether the stage should exist at all is a separate question the audit answers.
- **`gravy`** -- train AUROC 0.465, 95% CI [0.365, 0.566] does not clear 0.5: chance cannot be ruled out, so a fitted cutoff would be noise. Default kept; whether the stage should exist at all is a separate question the audit answers.
- **`max_hydrophobic_run`** -- train AUROC 0.465, 95% CI [0.348, 0.576] does not clear 0.5: chance cannot be ruled out, so a fitted cutoff would be noise. Default kept; whether the stage should exist at all is a separate question the audit answers.

So one threshold is refitted and shipped (`ipsae_min`), one is refitted and deliberately left on the shelf (`iptm`), and the rest keep their published values. The changes that matter most are not fitted numbers at all -- they are the two rules the laboratory evidence contradicts, in section 2 above.

## 4. The number this was all about: binders on a 20-design shortlist, held out

`survivors` are the designs clearing every filter stage; `shortlist` is what the diversity-aware selection returns at the competition's 20-design cap; `expected` is what a random draw of the same size from the whole 190-design held-out pool would give.

| cascade | survivors | of which binders | shortlist | binders on it | expected | ratio | p | AUROC over survivors |
|---|---|---|---|---|---|---|---|---|
| BEFORE -- defaults as shipped, AF2-fed interface stage (as benchmarked) | 0 | 0 | 0 | 0 | 2.84 | n/a | n/a | n/a |
| BEFORE -- defaults as shipped, own-predictor interface stage | 0 | 0 | 0 | 0 | 2.84 | n/a | n/a | n/a |
| AFTER -- recommended cascade | 37 | 15 | 20 | 6 | 2.84 | 2.11x | 0.0441 | 0.482 |

**Before: 0 binders, because the cascade selected 0 designs. After: 6 binders on a full 20-design shortlist, 2.11x the 2.84 a blind draw gives (p=0.044).**

For reference and not as a result, the same recommended cascade on the TRAIN half it was fitted on: 7 binders of 20 selected (2.53x). The gap between that and the held-out row is the part of the gain that was fitting rather than signal, and it is why the held-out row is the one quoted.

### 4a. Where the remaining binders go: the selection step, not the filters

The retuned filters build a good pool. 37 designs clear every stage on held-out data and 15 of them are real binders -- a **40.5% binder rate against the 14.2% base rate**, which is the filters doing real work. Then the shortlist is drawn from that pool and most of it is lost:

| drawing 20 from the 37-design survivor pool | binders |
|---|---|
| blind draw of 20 from the survivor pool | 8.11 expected |
| strict top 20 by `ipsae_min`, no diversity cap | 8 |
| the pipeline's diversity-aware selection (what ships) | 6 |

Ranking by score inside the survivor pool buys nothing: 8 binders against the 8.11 a blind draw from the same pool would give. `ipsae_min`'s AUROC *within* the survivors is 0.482. That is not a contradiction of the 0.756 figure over the whole population -- it is what is left of a score after everything below its threshold has already been removed, which is the part of the ranking the threshold was already doing.

The diversity cap then costs 2 more binder(s) (8 -> 6). That one is a real trade rather than a defect: diversity is explicitly scored by the rubric, and concentrating a 20-design submission on one sequence family concentrates the risk too. It is priced here so the trade is visible.

**So the largest remaining loss is in the selection step, not in the filters.** Reported, not acted on: the selection algorithm is out of scope for this change, and changing it needs its own train/held-out discipline rather than a judgement made from the row above. The number worth carrying forward is that a 20-design shortlist drawn blind from this cascade's own survivors holds 8.1 binders, against the 6 the shipped selection returns and the 2.84 a blind draw from the unfiltered pool gives.

## 5. Did each change earn its place? Held-out sensitivity

One change reverted at a time, everything else at the recommendation. This is **disclosure, not selection**: every threshold was already chosen on train, and nothing below was used to pick a value. It is here so the cost of each decision is visible rather than bundled.

| cascade | survivors | of which binders | survivor binder rate |
|---|---|---|---|
| the recommendation, intact | 37 | 15 | 40.5% |
| `forbid_cysteine` back at True | 15 | 3 | 20.0% |
| `require_even_cysteines` off | 42 | 15 | 35.7% |
| `instability_index` back at 40.0 | 17 | 4 | 23.5% |
| `ipsae_min` back at 0.61 | 5 | 2 | 40.0% |
| `iptm` at the train-fitted 0.668 (not shipped) | 35 | 14 | 40.0% |
| `max_hydrophobic_run` deleted as well | 57 | 17 | 29.8% |
| `gravy` deleted as well | 37 | 15 | 40.5% |

`gravy` is the one row that is bit-identical with and without, which is the audit's own finding restated: it is inert on this data and the method must not claim it as a working filter.

## 6. The cysteine rule on its own, everything else held at the recommendation

The decision the audit was opened on. Held out, inside the recommended cascade, varying only the cysteine rule:

| cysteine rule | survivors | of which binders | shortlist | binders on it | expected | ratio | p | AUROC over survivors |
|---|---|---|---|---|---|---|---|---|
| forbid cysteine (previous default) | 15 | 3 | 15 | 3 | 2.13 | 1.41x | 0.3610 | 0.750 |
| cysteine permitted (no rule) | 42 | 15 | 20 | 5 | 2.84 | 1.76x | 0.1323 | 0.501 |
| even count only (recommended) | 37 | 15 | 20 | 6 | 2.84 | 2.11x | 0.0441 | 0.482 |
| even count + cap 6 | 37 | 15 | 20 | 6 | 2.84 | 2.11x | 0.0441 | 0.482 |
| even count + cap 4 | 21 | 6 | 20 | 5 | 2.84 | 1.76x | 0.1323 | 0.633 |

`forbid_cysteine` removes 40 of 53 real binders (75.5%) against 54.2% of non-binders. `require_even_cysteines` removes 0 of 53 real binders (0.0%) against 14.5% of non-binders -- **every real binder in this dataset has an even cysteine count**. The weaker rule is free and the blanket ban is not: that is the whole finding, and it is a statement about chemistry (paired disulfides are fine, a lone unpaired thiol is not) rather than a fitted number.

## 7. Recommendation, stage by stage

| stage / rule | was | now | call | why |
|---|---|---|---|---|
| `spec_compliance` | <=250 aa, standard alphabet | unchanged | **KEEP** | a deliverable contract, not a predictor. Drops 0 here because the dataset complies; it must stay so a non-compliant design can never reach a submission |
| `dedupe` | exact duplicates | unchanged | **KEEP** | integrity guard. Drops 0 here because this dataset carries no exact duplicates; both generators can rediscover one, and submitting it twice wastes a slot out of 20 |
| `forbid_cysteine` | True | **False** | **DELETE** | removes 75.5% of real binders vs 54.2% of non-binders (1.39x, p=0.002). Contradicted by the laboratory evidence, not by a fitted number |
| `require_even_cysteines` | True | True (unchanged) | **KEEP** | all 53 real binders have an even cysteine count: removes 0 binders and 14.5% of non-binders. This is the rule the cysteine concern actually calls for |
| `max_cysteines` | (did not exist) | None (no cap) | **DO NOT ADD** | evaluated: a cap at 6 removes no binder and 1 non-binder; a cap at 4 removes 58.5% of binders (2.32x). The knob exists and is off, so the choice is on record |
| `max_hydrophobic_run` | 5 | 5 (unchanged) | **KEEP** | removes binders at 0.83x the non-binder rate, and deleting it drops the held-out survivor binder rate from 40.5% to 29.8%. Not refitted: it does not separate on train, so a fitted cutoff would be noise |
| `instability_index` | 40.0 | **None (gate off)** | **DELETE** | removes 69.8% of binders vs 45.5% of non-binders (1.53x, p=0.001) AND shows no discrimination on expression, the only thing it claims (48.9% vs 54.5%) |
| `gravy` | 0.4 | 0.4 (unchanged) | **KEEP, DO NOT CLAIM** | near-inert: removes 11 of 400, no binders. Deleting it on that evidence would itself be fitting noise, but it must not be described as a working filter |
| `self_consistency` (`scrmsd`) | 2.0 | 2.0 (unchanged) | **KEEP, UNAUDITED** | absent from this benchmark's scored records, so this dataset cannot measure it at all. Unmeasured is not the same as useless; settling it needs a scoring run that records the field |
| `interface_confidence` / `iptm` | 0.50 | 0.50 (unchanged) | **KEEP, NOT THE FITTED VALUE** | fitted to 0.668 on train and not shipped: it is the same Boltz-2 signal `ipsae_min` already gates (Spearman 0.786 on train), so a second fitted cutoff on it spends pool to re-apply one predictor's confidence. Decided on train, not on held-out |
| `interface_confidence` / `pae_interaction` | 10.0 | 10.0, now reported as not applied | **FALSE CLAIM, FIXED** | **nothing in this repository writes `pae_interaction`** -- the only producer is run.py's SYNTHETIC demo generator -- and `run_cascade` passes a None through, so this half of the stage is inert on every real campaign while the funnel claimed `interface PAE < 10.0 A`. The rationale is now derived per run and says when a half is not applied. Recording the input needs the scoring stage, which is out of scope here |
| `plddt_binder` | 0.80 | 0.80, documented as not applied | **FALSE CLAIM, FIXED** | **`run_cascade` never reads it.** A threshold declared in `FilterSpec` that no stage applies states a check the pipeline does not perform. Left in place (the CSV column is real, and removing the field breaks callers) but now documented as dead; wiring it up or deleting it is a separate decision |
| `ipsae_threshold` (`ipsae_min`) | 0.61 | **0.0795** | **RELAX (refit on train)** | the score works (AUROC 0.756) but the cutoff was calibrated for a different score population: at 0.61 it admitted 5 of 190 held-out designs, too few to fill a 20-design shortlist at all |
| `diversity_select` | top 20, <=2 per cluster | unchanged | **REPORTED, NOT CHANGED** | now the largest loss in the pipeline (section 4a), but out of scope here and it needs its own train/held-out discipline |

What is given up, stated rather than buried. Permitting cysteine accepts a real manufacturing risk: among the cysteine-containing designs in this dataset 8.9% failed to express, against 0.6% of the cysteine-free ones. That is the price of reaching three quarters of the real binders, and `require_even_cysteines` keeps the part of the original rule that the evidence supports -- no lone unpaired thiol. Deleting `instability_index` gives up a developability screen that this dataset says was not screening for anything: against expression it removed 48.9% of the designs that expressed and 54.5% of those that did not.

## Bottom line

**Held-out enrichment at a 20-design shortlist: 0 binders before, 6 after.** The before number is 0 because the cascade as configured selected 0 designs at every cutoff tried; the after number is 6 of 20, 2.11x the 2.84 a blind draw from the same held-out pool gives, p=0.044.

Two of the cascade's rules were removing real binders faster than they removed non-binders -- `forbid_cysteine` (1.39x, p=0.002) and `instability_index` (1.53x, p=0.001). Neither was fixed by fitting it to this benchmark: the cysteine ban contradicts the laboratory evidence directly, and the instability index fails against expression, the only outcome it claims to predict. One threshold was refitted on train and shipped (`ipsae_min`, 0.61 -> 0.0795, a mis-calibration on a score that genuinely works). One was refitted and deliberately not shipped (`iptm`), because it gates the same Boltz-2 signal `ipsae_min` already gates -- a redundancy visible on the train half, so that call needed no sight of held-out data either.

**Two stages were claiming checks the pipeline does not perform**, which is the other thing the audit was asked to settle. Nothing in this repository writes `pae_interaction` -- the only producer is `run.py`'s SYNTHETIC demo generator -- and `run_cascade` passes a `None` straight through, so that half of `interface_confidence` is inert on every real campaign while the funnel table printed `interface PAE < 10.0 A` beside it. And `FilterSpec.plddt_binder` is a threshold no stage reads at all. Both are now reported as not applied rather than quietly asserted: the funnel builds that stage's rationale from the values the records actually carry. Recording the missing input is a scoring-stage change and is out of scope here; stating it plainly is not.

**Reported and not acted on.** The selection step (section 4a) is now the largest loss in the pipeline: it returns 6 binders from a survivor pool whose blind-draw expectation is 8.1. And `gravy`, `spec_compliance`, `dedupe` and `scrmsd` are each either inert on this data or unauditable from it; they keep their published values, and the method must not claim any of them as a filter shown to work.

