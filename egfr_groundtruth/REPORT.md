# EGFR round-2 ground-truth benchmark

**Sample size.** 400 competition designs (22 never expressed, so never assayed -- excluded from every statistic below, not scored as non-binders). Of the 378 with both a known outcome and a usable score, **53 bound EGFR (14.0%)**. **53 positives is not many** -- every figure below should be read with that in mind, and confidence intervals are reported, not just point estimates.

Source: [adaptyvbio/egfr_competition_2](https://github.com/adaptyvbio/egfr_competition_2) (Adaptyv Bio's EGFR design competition round 2). See `data/PROVENANCE.md` for exact field provenance, the pinned commit, and the dataset-construction decisions (what counts as a binder, why 2 rows were excluded as reference controls, license).

## 1. Headline score alone (`ipsae_min`)

Our own Boltz-2 refold + `ipsae.py`, scored on all 378 labeled designs (same held-out scoring path `modal/app_score.py::score_batch` runs for a real campaign -- see `score_candidates.py`'s module docstring for the one dependency fix that was needed to actually run it).

**AUROC: 0.756** (95% bootstrap CI [0.689, 0.819]). For comparison, the pre-registered 378-design benchmark referenced in this project's own handoff notes found raw ipSAE's AUC was 0.512 -- chance.

Enrichment in the top K (vs. a random draw of K from the labeled pool):

| k | observed | expected (random) | ratio | P(>= observed by chance) |
|---|---|---|---|---|
| 10 | 2 | 1.40 | 1.43x | 0.4206 |
| 20 | 5 | 2.80 | 1.78x | 0.1324 |
| 50 | 14 | 7.01 | 2.00x | 0.0040 |
| 100 | 31 | 14.02 | 2.21x | 0.0000 |
| 200 | 45 | 28.04 | 1.60x | 0.0000 |


## 2. Two-predictor consensus (`ipsae_consensus`)

**IDENTICAL to headline_ipsae_min in this benchmark: esmfold2_ipsae_min is unavailable for every record (the installed boltzgen has no ESMFold2 step), so ipsae_consensus = min(ipsae_min, None-treated-as-absent) = ipsae_min. This is not two predictors agreeing; it is one predictor measured twice. See the module docstring.**

Numbers reported for completeness, but they are not a second opinion: AUROC 0.756 (CI [0.689, 0.819]) -- identical to section 1 above within bootstrap noise, because it *is* section 1's score.

## 3. Sequence quality filters alone

`pipeline.qc.assess(...)` pass/fail, no held-out refold involved -- this piece needs no GPU score at all. A boolean gate has no internal ranking, so "top K" doesn't apply; instead, the binding rate among the 243 designs it lets through vs. the 135 it rejects:

| | n | bind rate |
|---|---|---|
| passes QC | 243 | 17.3% |
| fails QC | 135 | 8.1% |
| overall | 378 | 14.0% |

Treating the QC-passing set as one draw of size 243: observed 42 binders vs. 34.07 expected by chance (P(>= observed) = 0.0091).

**The finding that moved these numbers: 40 of 53 known binders (75.5%) contain at least one cysteine, and `forbid_cysteine=True` used to be the FilterSpec default.** That is a format effect, not a score effect -- disulfide-stabilized formats (nanobody, scFv) carry conserved cysteines that a de novo miniprotein usually doesn't -- and it meant one default rejected most real binders in this benchmark regardless of anything the held-out refold measured.

**`forbid_cysteine` now ships False**, and the table above is the result: under the previous defaults this gate passed 40 designs of 378 at a 5.0% binding rate -- *below* the 14.0% base rate, i.e. worse than not filtering. `require_even_cysteines` stays True, because all 53 real binders here have an even cysteine count: that rule costs nothing and still excludes the lone unpaired thiol the cysteine concern is actually about. The per-stage measurements behind every one of those calls, including two filters that were removing binders faster than non-binders, are in [CASCADE_AUDIT.md](CASCADE_AUDIT.md).

## 4. Full cascade (`pipeline.selection.run_cascade`, unmodified)

The realistic number: spec compliance -> dedupe -> sequence QC -> self-consistency (no-op here; no design-model backbone to compare against for sequences we didn't generate) -> interface confidence (Adaptyv's own AF2 `iptm`/`pae_interaction` -- see PROVENANCE.md for why those, not a second refold, feed this stage) -> `ipsae_min` threshold -> diversity-aware selection, at the competition's own 20-design cap plus two larger cutoffs for shape.

> **Read this section with one caveat, and prefer the held-out numbers in [CASCADE_AUDIT.md](CASCADE_AUDIT.md) section 4.** The cascade below runs at the current defaults, and one of those (`ipsae_min = 0.0795`) was fitted on the train half of *this* population. The figures are therefore partly in-sample, which inflates them.
>
> The clean estimate, from the 190 held-out designs no threshold was fitted on: **6 real binders on a 20-design shortlist, 2.11x a blind draw, p=0.044**, against 0 under the previous defaults (which selected 0 designs at all). The funnel shape below is still worth seeing; the enrichment number to quote is the held-out one.

### Final set size 20

| stage | in | out | dropped | rationale |
|---|---|---|---|---|
| generated | 378 | 378 | 0 | designs produced by both generators |
| spec_compliance | 378 | 378 | 0 | single chain, <=250 aa, 20 standard residues |
| dedupe | 378 | 378 | 0 | exact duplicate sequences removed |
| sequence_qc | 378 | 243 | 135 | cysteines, hydrophobic runs, instability, GRAVY, liabilities |
| self_consistency | 243 | 243 | 0 | refold backbone RMSD < 2.0 A |
| interface_confidence | 243 | 77 | 166 | ipTM > 0.5, interface PAE < 10.0 A |
| ipsae_threshold | 77 | 33 | 44 | refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md) |
| diversity_select | 33 | 20 | 13 | cluster at 60% identity, <=2 per cluster, top 20 |


**20 selected, 11 of them real binders** (expected by a random 20-design draw: 2.80; P(>= observed) = 0.0000).

### Final set size 50

| stage | in | out | dropped | rationale |
|---|---|---|---|---|
| generated | 378 | 378 | 0 | designs produced by both generators |
| spec_compliance | 378 | 378 | 0 | single chain, <=250 aa, 20 standard residues |
| dedupe | 378 | 378 | 0 | exact duplicate sequences removed |
| sequence_qc | 378 | 243 | 135 | cysteines, hydrophobic runs, instability, GRAVY, liabilities |
| self_consistency | 243 | 243 | 0 | refold backbone RMSD < 2.0 A |
| interface_confidence | 243 | 77 | 166 | ipTM > 0.5, interface PAE < 10.0 A |
| ipsae_threshold | 77 | 33 | 44 | refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md) |
| diversity_select | 33 | 33 | 0 | cluster at 60% identity, <=2 per cluster, top 50 |


**33 selected, 17 of them real binders** (expected by a random 33-design draw: 4.63; P(>= observed) = 0.0000).

### Final set size 100

| stage | in | out | dropped | rationale |
|---|---|---|---|---|
| generated | 378 | 378 | 0 | designs produced by both generators |
| spec_compliance | 378 | 378 | 0 | single chain, <=250 aa, 20 standard residues |
| dedupe | 378 | 378 | 0 | exact duplicate sequences removed |
| sequence_qc | 378 | 243 | 135 | cysteines, hydrophobic runs, instability, GRAVY, liabilities |
| self_consistency | 243 | 243 | 0 | refold backbone RMSD < 2.0 A |
| interface_confidence | 243 | 77 | 166 | ipTM > 0.5, interface PAE < 10.0 A |
| ipsae_threshold | 77 | 33 | 44 | refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md) |
| diversity_select | 33 | 33 | 0 | cluster at 60% identity, <=2 per cluster, top 100 |


**33 selected, 17 of them real binders** (expected by a random 33-design draw: 4.63; P(>= observed) = 0.0000).

## 5. What the previous defaults did, and the diagnostics that explained it

This section is the before picture. Run at the **previous** defaults -- `forbid_cysteine=True`, `instability_index=40.0`, `ipsae_min>0.61` -- the cascade selected nothing at every cutoff tried. That result is what prompted the per-stage audit in [CASCADE_AUDIT.md](CASCADE_AUDIT.md), and it is kept here rather than deleted, because "the cascade we shipped would have submitted zero designs" is the finding the current defaults exist to answer.

### 5a. The previous defaults, as they shipped

- top 20: sequence_qc 378 -> 40 -> **0 selected, 0 binders**
- top 50: sequence_qc 378 -> 40 -> **0 selected, 0 binders**
- top 100: sequence_qc 378 -> 40 -> **0 selected, 0 binders**

### 5b. Cysteine rules relaxed only (`forbid_cysteine=False`, `require_even_cysteines=False`)

The first diagnostic run when the zero above was being explained: it isolates the format effect from section 3. The answer it gave is the reason this task did not stop at the cysteine rule -- relaxing cysteine **alone** still selected nothing, because two further stages were independently emptying the cascade.

- top 20: sequence_qc 378 -> 136 -> **0 selected, 0 binders**
- top 50: sequence_qc 378 -> 136 -> **0 selected, 0 binders**
- top 100: sequence_qc 378 -> 136 -> **0 selected, 0 binders**

### 5c. Cysteine rules relaxed AND interface_confidence neutralized (`iptm > 0`, `pae_interaction < 999`)

Additionally removes the stage that mixes a threshold calibrated for this pipeline's own Boltz-2 `pae_interaction` with Adaptyv's AF2-computed `pae_interaction` instead (PROVENANCE.md). What's left is close to `ipsae_min` alone, filtered only by sequence QC and dedup -- i.e. close to section 1's ranking, gated by format.

- top 20: **4 selected, 0 binders (expected 0.56; P(>=obs)=1.0000)**
- top 50: **4 selected, 0 binders (expected 0.56; P(>=obs)=1.0000)**
- top 100: **4 selected, 0 binders (expected 0.56; P(>=obs)=1.0000)**

Reading 5a-5c together: the previous defaults' near-total attrition on this benchmark was explained by three stages compounding -- the cysteine/format rule, the `instability_index` gate, and an `ipsae_min` cutoff calibrated for a different score population -- not by the held-out score failing to separate binders. Section 1 already showed that separation exists. Each of those three had to be addressed for the cascade to select anything at all, which is why relaxing the cysteine rule on its own (5b) still returned zero.

**The `instability_index` pattern, which this benchmark first reported as observed and the audit then acted on.** Of the 17 designs clearing `ipsae_min > 0.61` at all, 5 were real binders, and with cysteine rules relaxed every one of those 5 still failed QC on `instability_index >= 40` -- while 4 non-binders in the same above-threshold group passed cleanly. Several of the 5 are scFv/fusion constructs with flexible linkers, which ProtParam's instability index is known to score harshly independent of real expression stability. That pattern was too small to act on by itself (n=5). What settled it was measuring the gate against the whole labelled set and against **expression**, the only outcome it claims to predict: it removed 69.8% of real binders vs 45.5% of non-binders, and 48.9% of designs that expressed vs 54.5% of those that did not -- no discrimination on its own purpose. The gate now ships off. See [CASCADE_AUDIT.md](CASCADE_AUDIT.md) sections 1 and 2.

## Tuning

AUROC 95% CI lower bound 0.689 clears 0.5; tuned on 188 train / 190 held-out designs, by Youden's J

Tuned threshold: `ipsae_min > 0.0795` (default: `> 0.0795`).

Performance on the held-out half only (never seen during tuning):

| | n | pass | pass & bind | precision P(bind\|pass) | recall P(pass\|bind) |
|---|---|---|---|---|---|
| tuned | 190 | 64 | 17 | 26.6% | 63.0% |
| default (0.61) | 190 | 64 | 17 | 26.6% | 63.0% |

## Cost

H100 rate used for these estimates: $0.001097/s (~$3.95/hr), per Modal's published rate card as of the third-party sources checked when this benchmark was built (modal.com/pricing was not independently refetched here).

- **Pilot** (10 designs, 2 concurrent containers): 392s wall time. Treating both containers as busy for roughly that whole span gives ~784 GPU-seconds, ~$0.86, i.e. roughly $0.086/design.
- **Full run** (400 designs, batch=25 -> 16 concurrent containers): 4533s (75.6 min) wall time, 0 scoring error(s). Upper-bound estimate (every container busy for the full wall time): ~$79.57. This is almost certainly an overestimate -- containers that received their chunk earlier or finished sooner were not billed for the full span -- but Modal's CLI does not expose per-container billed seconds directly, so the upper bound is what is reported here. See `modal app stats` for this run's app ID if a tighter number is needed.

## Bottom line

**The headline score shows real separation on this benchmark** (AUROC bootstrap CI clears chance), in contrast to the 0.512/chance result the published 378-design benchmark found for raw ipSAE -- the filter cascade's extra machinery (over a raw score) does appear to matter here. Whatever signal exists should still be read against the 53-positive sample size above before treating any single percentage as precise.

**The cascade as it previously shipped would have submitted zero designs against this target, at every cutoff tried (section 5a).** That was never a contradiction of the AUROC result above; it was three filter stages compounding, each of which the per-stage audit then measured on its own. Two of them were removing real binders *faster* than they removed non-binders -- `forbid_cysteine` (1.39x, p=0.002) and `instability_index` (1.53x, p=0.001) -- and the third, `ipsae_min > 0.61`, was a mis-calibrated cutoff on a score that works.

**The defaults have changed in response, and the gain is quoted from held-out data only:** 0 real binders on a 20-design shortlist before, 6 after, 2.11x a blind draw from the same pool (p=0.044). One threshold was refitted on the train half and shipped (`ipsae_min`); one was refitted and deliberately not shipped (`iptm`); the two changes that mattered most are not fitted numbers at all but rules the laboratory evidence contradicts. The full per-stage table, the keep/relax/delete call for every stage, and what is given up by each is in [CASCADE_AUDIT.md](CASCADE_AUDIT.md).

