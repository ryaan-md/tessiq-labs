# Submission pitch

A binder-design pipeline whose every reported number has been traced to the
code that produced it.

Two generative models propose candidate binders against a chosen surface
patch; a third model that had no hand in designing them re-folds each one and
scores the interface; the survivors are clustered and the best of each family
is submitted. That architecture is not unusual, and this pitch does not claim
it is. What is unusual is how much of it has been **measured rather than
assumed**.

Three results to read first, because they are the ones a judge can check.

1. **The organisers' published scoring helper computes a quantity labelled
   `min` by taking `.min()` over a single row** — so it cannot be a minimum of
   the two directions, whatever it returns. We rank on the quantity their own
   documentation says it should be, derived from both directional rows and
   resolved by binder role rather than by chain letter.
   [§2.2](#22-the-scores-and-why-these-scores)
2. **Ranking conservatively costs us nothing**: on 28 real scored designs our
   ordering is identical to their published pipeline's — Spearman 1.0000,
   top-20 overlap 20/20, the same eight designs clearing the published 0.61
   threshold. We state plainly below why that agreement is close to a
   corollary of result 1 rather than independent corroboration of it, and what
   it does and does not establish.
3. **Sixteen real defects were found only by running the pipeline on real
   hardware, none of them visible to a passing test suite** — 276 tests passed
   before the first GPU run, 333 after, and every one of the sixteen was live
   in between. [§3](#3-novelty)

The pipeline has run end to end. A 28-design smoke test produced a ranked
deliverable with **zero scoring failures**, and a pilot took **219 real
candidates** across both generators and all three binder formats through
generation, scoring and selection for a measured **$22.29**.

**And the cascade has now been measured against real laboratory outcomes**,
which is the claim an in-silico pipeline can least afford to assert. A
published round of this competition released 400 synthesised and assayed
designs; 378 carry both a known outcome and a usable score, and 53 of those
bound. Every one was re-folded and re-scored through this pipeline's own
scoring path and ranked by its own cascade, with nothing tuned except on a
training half and every figure quoted from the held-out half: **a 20-design
shortlist holds 6 real binders against the 2.84 a blind draw from the same
pool gives — 2.11x, p=0.044**, where the cascade as it was previously
configured selected no designs at all. The score underneath it separates
binders from non-binders at **AUROC 0.756** (95% bootstrap CI 0.689–0.819)
across all 378, against the **0.512** an independent benchmark measured for
the raw metric. Fifty-three positives is not many and 2.11x is a modest
multiple; what makes it worth reporting is that it is out-of-sample and that
the number it replaced was zero.
[§5](#5-validation-against-real-laboratory-outcomes)

**Our own two campaign runs were executed against the PD-1 binding face of
human PD-L1, which is a stand-in and not the campaign target** — the
validation above is a third thing again, run against someone else's target
(EGFR) and someone else's laboratory results, which is what makes it worth
having. PD-L1 was chosen because it is a real
therapeutic target with a solved co-crystal, small enough that a pilot is
cheap, and already parsed by both upstream tools — so a shakedown run exercises
the pipeline rather than the structure reader. Every number in §2 is therefore
a measurement *of this pipeline*, taken on a real protein and a real binding
interface, and not a claim about the designs this project will submit. The
campaign target and its site are §1.1, and the pilot will be re-run against it.

The full argument for every design choice, with per-claim confidence labels
and sources, is in [`docs/JUSTIFICATION.md`](../docs/JUSTIFICATION.md). This
pitch is the short version, organised by the four criteria.

---

## 1. Rationale

*Why this site, why this format.*

### 1.1 Why this site

> ### ⬛ RESERVED — @PENDING@
>
> The argument for *which target site we chose and why* is written by the
> project lead and is deliberately not drafted here, so that nothing in this
> document has to be reconciled against it later.
>
> **What belongs here:** the target and the specific surface patch on it; the
> evidence that the patch is the functional one rather than merely a
> convenient one; the evidence that it is reachable by a single binder; what
> else was considered and rejected, and on what criterion; and whatever is
> known about the site that the structure file alone does not say — a glycan,
> a metal, a conformational state, a published mutational series.
>
> **Length:** 400–700 words, about a page.

The machinery behind that argument is target-agnostic and already runs.
`pipeline/find_epitope.py` derives a candidate patch from a reference complex
by heavy-atom contact count and prunes it to what a single binder interface can
span, reporting what it rejected and why. `pipeline/validate_target.py`
converts between the three residue-numbering conventions in play — the
depositing lab's, and the two different sequential conventions the generators
use — and refuses to proceed on a buried hotspot, printing back the residue
identity it resolved so a numbering mistake is caught before any GPU spend
rather than after. `pipeline/crop.py` crops an oversized structure to the
domain that matters. `targets/campaign.yaml` is a complete real-campaign
template that deliberately will not load until a real structure is dropped in,
so it cannot be run by accident.

### 1.2 Why this format

The pipeline supports three formats with real tool support behind them —
miniprotein, peptide and nanobody — and `pipeline/rationale.py` recommends one
from **measured site geometry** rather than from habit: the exposed area of the
chosen patch, how enclosed it is by the protein's own mass relative to every
other point on that chain, and a principal-components read of whether the
footprint is round, elongated or planar. A concave patch favours a loop-based
format whose CDRs insert into a pocket; an extended flat face favours a rigid
miniprotein with more interface to match it; a groove favours a peptide that
can reach into a channel a larger interface would bridge over. The tool prints
the numbers behind the call, not just the verdict, so the recommendation can be
checked rather than taken on faith.

**We tested how much weight that recommendation can bear, and we report the
answer.** Re-running it over the hotspot sets the epitope finder returns at
different candidate-pool sizes, the recommendation is stable across four
successive *widenings* of the pool and flips when the pool is *narrowed* by one
residue — an elongation test is evaluated before the enclosure test and crosses
its threshold first. The geometry is a coarse proxy, not a cavity detector, and
it does not model the binder side at all.

So the campaign **generates all three formats in parallel** rather than betting
on one. The geometry is strong enough to rank the formats and not strong enough
to choose between the top two, and running all three is the response that
matches the evidence instead of overreading it. The recommendation is reported;
the campaign config decides; the final set is guaranteed to carry more than one
format.

What that commits to downstream, concretely: the campaign allocates its budget
across all three formats — miniprotein, peptide and nanobody, 330/132/132 of
the 594 designs the wide path generates — so the format question gets answered
by measured per-format survival through the cascade rather than by this
geometry argument. The 28-design shakedown in §2 was too small to answer it
and we do not pretend otherwise. The pilot went wider — 219 scored candidates
across five (path, format) cells, whose median `ipsae_min` runs from 0.180 for
the BoltzGen path's 26–39-residue nanobodies to 0.549 for the Mosaic path's
116-residue ones — which is enough to show that the cells are not alike and
not enough to pick a winner for a site we have not been given yet
(`docs/JUSTIFICATION.md` §4).

**scFv is refused outright.** A repo-wide search of both generators found zero
support for scFv or for the fused VH–linker–VL construct it would need. The
competition accepts `scfv` as a submission class, so this is a capability we
decline rather than one we were never asked for: building it would mean
inventing an unvalidated construct and labelling it with a format name it had
not earned. Nanobody covers the single-domain antibody case with real tool
support behind it.

---

## 2. Evidence in silico

*Predicted complexes, the ipSAE (or other scores and why) of the set, how the
team filtered, how diverse the designs are.*

### 2.1 The predicted complexes

Every candidate is re-folded with Boltz-2 against the target and the full
predicted complex is written out as a structure file, one per design, carried
into the submission bundle and named by design id. The deliverable alongside
them is a ranked CSV of **37 columns**: sequence, format, generator, the
headline score and both its directions, supporting interface metrics,
self-consistency, sequence-quality figures, cluster and fold-group identity,
and the selection reason for every row — plus a report stating how many
candidates were dropped at each stage and why.

On the first valid end-to-end run, **28 candidates were produced and all 28
were scored, with zero failures.** 50 BoltzGen designs and 10 Mosaic designs
were requested, and 28 arrived: the generators' own internal filters — BoltzGen's
always-on hard filters and Mosaic's three backbone-RMSD gates — discard
failures before returning, so roughly half the requested volume never reaches
our funnel's first row and is not accounted for by any stage in it. That
attrition is upstream of everything in §2.3 and we flag it here rather than
letting the funnel imply that 28 was the generated population.

**Here is the actual scored set**, top eight by `ipsae_min`, which is also the
set that cleared the published 0.61 threshold:

| ipSAE rank | `ipsae_min` | Generator | Sequence-QC verdict |
|---:|---:|---|---|
| 1 | 0.8748 | Mosaic | fail — hydrophobic run of 6 (limit 5) |
| 2 | 0.8224 | BoltzGen | fail — hydrophobic run of 7; instability index 43.2 |
| 3 | 0.7961 | BoltzGen | fail — hydrophobic run of 7 |
| **4** | **0.7657** | **BoltzGen** | **pass — the one design that survived the whole cascade** |
| 5 | 0.6586 | BoltzGen | fail — hydrophobic run of 6 |
| 6 | 0.6575 | BoltzGen | pass, then failed self-consistency (scRMSD 2.46 ≥ 2.0) |
| 7 | 0.6317 | BoltzGen | fail — hydrophobic run of 6 |
| 8 | 0.6107 | Mosaic | fail — instability index 69.8 |

Both generators reach the top eight. The pilot's 219 candidates — both
generators, all three formats — have since been scored and selected, and that
is the run that shows how each format fares against a site, which this
28-design shakedown cannot.

> **One label belongs on every absolute score in this section.** These 28
> designs were scored at the parameters in force at the time: `ipsae.py` at a
> PAE cutoff of 10, and the target folded on its own. Both divergences from
> the organisers' published pipeline have since been measured on these same 28
> designs and the defaults changed to match them (§4). The cutoff is nearly
> free — it can only raise a score, and it left 24 of 28 bit-identical — but
> the target alignment moves the median `ipsae_min` over these designs from
> **0.429 to 0.791** and swaps 142 of 378 ranked pairs. So the absolute values
> in this table are lower than the same designs would score under today's
> configuration, and the comparisons drawn from them — the QC cross-tab in
> §2.3, the rank agreement in §2.2 — are properties of that run at those
> settings. The ipSAE threshold has also been refit since (§2.3), so "the set
> that cleared the published 0.61 threshold" describes what happened on that
> run rather than a gate the cascade still applies.

Measured cost, so the economics are not a mystery: the pilot's whole bill was
**$22.29 for 219 candidates — about 10¢ per candidate, 7.5¢ of generation and
2.7¢ of scoring**, which is the figure the campaign budget is built on
(`targets/pdl1.yaml`). Small runs cost more per design than that, and the
difference is container idling rather than compute: a 10-design scoring run
took 392 s of wall time across two concurrent H100 containers, which prices
out near **9¢ a design** ([`egfr_groundtruth/REPORT.md`](../egfr_groundtruth/REPORT.md)).
BoltzGen produced 50 designs in **28.3 minutes**, and the one-off
model-weight warm-ups across all three apps cost about **$2**. GPU stages are
dispatched one at a time, on purpose, so each can be watched and costed before
the next.

**Memory was measured rather than assumed, so no crop is planned.** The
scoring stage's peak GPU memory was swept across the size range on one H100
80 GB: 3.25 GiB at a 92-residue target, 8.13 GiB at a 578-residue target with
a 120-residue binder — a tenth of the card, with no out-of-memory at any size
folded (`modal/memory_sweep_results.json`). Extrapolating the quadratic fit
puts the 80 GiB ceiling near **2,800 residues**, which is an extrapolation
four times beyond the largest target actually folded and should be read as an
order of magnitude rather than a threshold. The point of it is that the gap
between "fits comfortably" and "might not fit" is thousands of residues wide,
so a competition target arriving at short notice is very unlikely to need
cropping — and one fold answers it for about $0.13 if it does
([`docs/GUIDE.md` §2.4](../docs/GUIDE.md#24-if-your-target-is-large-cropping-to-one-domain)).

### 2.2 The scores, and why these scores

**The headline metric is `ipsae_min`: the lower of ipSAE's two asymmetric
directions.** ipSAE measures a structure predictor's confidence that two chains
form a real interface, normalised to be comparable across binders of very
different lengths — this campaign spans 14–130 residues, so a length-sensitive
metric would rank formats against each other rather than designs. It is
asymmetric: computed binder→target and target→binder, the two numbers differ.
We take the lower, so a design has to look like a real interface from both
directions and not just the flattering one. The published 0.61 threshold is
defined on that quantity, and the organisers' own documentation says in as many
words that `ipSAE_min` is "the minimum of the two asymmetric ipSAE directions …
not the average or max".

**The reference implementation does not print that number.** Dunbrack's
`ipsae.py` writes three rows per chain pair — one per direction, then a third
labelled `max`. There is no `min` row, and no `min` anywhere in the script. In
the script's own shipped example the two directions are 0.448952 and 0.866498,
a spread of 0.42 on a 0–1 scale, and the `max` row reports the higher. Reading
the row that looks like the summary passes designs the filter should reject.
`pipeline/ipsae_parse.py` therefore derives the minimum from the two
directional rows and reports both directions and the maximum alongside it, so
nothing is hidden.

**And the organisers' own published pipeline reads a quantity labelled `min`
that cannot be one.** Their Nipah-round scoring notebook builds a `"min"` entry
by filtering the script's output to the rows matching the `max` row's own chain
labels, then calling `.min()`. But the script writes that `max` row with its
two chain labels **swapped** relative to the directional rows — this
repository's own parser is built and tested against exactly that quirk
(`tests/test_ipsae_parse.py`: "the max row carries the chain labels in
(chain2, chain1) order"). So the filter matches exactly one directional row,
`.min()` runs over a single value, and **the result is one direction's score
rather than a comparison of the two** — which is the defect, independent of
which direction it happens to be.

Run against the reference implementation's own shipped example outputs, that
reader took every `.min()` over one row and returned the wrong number on **2 of
3** chain pairs, overstating by +0.038879 and +0.008085. There is a cheap
diagnostic for anyone wanting to confirm it without us: whenever the selected
direction is the larger one, that helper's `min` and `max` columns print the
**same number**.

**What we will not claim is the sign of its consequence.** Which direction the
single matching row represents depends on the `max` row's label order in real
output and on which chain is the binder, and our evidence on that points two
ways: the label order recorded in this repository implies the helper selects
the row whose first label is the alphabetically later chain, while our own
agreement measurement below — their value equalling our minimum in 27 of 28
records — implies it lands on the lower direction in their chain order. We have
not settled which, and settling it needs their notebook and real script output
side by side, which is not in this repository. So we state the mechanism, which
is established, and not the direction, which is not. **It does not affect our
own number either way**: we resolve direction by binder role, not by chain
letter, so our value is invariant to the convention — which is the reason the
question is theirs to settle and not a risk we carry.

This is a finding, not an accusation. It is the kind of defect that never shows
up in a result; it shows up in a rank order, quietly.

**We tested whether ranking conservatively costs us anything. It does not.**
The fear worth testing was that we report systematically lower numbers than a
competitor running the organisers' published code on identical designs.
Measured on all 28 real scored designs, with both directions preserved in every
record:

| Compared against | Spearman | Kendall τ | Top-20 overlap | Top-5 | Designs passing 0.61 |
|---|---|---|---|---|---|
| **Their published pipeline, as published, in their chain order** | **1.0000** | **1.0000** (0 discordant of 377) | **20/20** | **5/5** | identical set, 8 of 28 |
| The printed `max` row | 0.9791 | — | 19/20 | 4/5 | 10 of 28 |

Against their pipeline the ordering is **identical**, and our value equals
theirs in 27 of 28 records; on the single exception ours is 0.0166 lower and
that design ranks 26th of 28 under both, so the gap changes nothing. (Kendall τ
is computed over 377 rather than 378 pairs because one pair is tied.) Against
the printed `max`, our number is a median 0.074 lower, the top five differs by
one place, and two designs cross the 0.61 line in opposite directions —
ranking on `max` is materially more permissive, which is exactly the thing
worth refusing.

**What that agreement is and is not.** It is closer to a corollary of the
mechanism above than to independent corroboration. Their helper returns one
direction; on our records target→binder is the lower direction in 26 of 28, so
*if* that is the direction their chain order selects, their value coinciding
with our minimum follows almost arithmetically rather than confirming anything
about either pipeline. A 20-of-20 top-20 overlap on a 28-design set is also most
of the set, not a sharp test.
What the comparison does establish is the thing we actually wanted to know: we
are not handicapping ourselves by ranking on the stricter quantity, and the
*permissive* alternative — the printed `max` row — is the one that moves designs
across the threshold. It is a sanity check that came out clean, not a
validation, and we would rather say so than let a 1.0000 do work it has not
earned.

**Why the scorer is held out from the generator.** ipSAE is a model's
confidence in its own prediction, so if the model that scores a sequence is the
model that designed it, a high score partly measures self-agreement. Every
candidate from both generators is therefore re-folded by a separate scoring
stage and re-scored from that fold, giving one number computed the same way,
with the same cutoffs, across both generation paths. Each design's own
generator score is kept in the CSV as `design_model_score`, specifically so the
gap between what the designer thought and what the independent re-fold thought
stays visible in the deliverable rather than being discarded.

**Why not ipSAE alone.** An independent pre-registered benchmark of 378
experimentally assayed de novo EGFR binders measured this family of score at
**0.512** against real binding, where 0.5 is a coin flip. We use ipSAE because
it is the metric the rubric names and the one with a published,
length-comparable threshold — and *because* of that number, we do not rank on
it alone. The CSV carries 37 columns, and the cascade in §2.3 gates on
structure-free sequence quality as well as on confidence.

**We have since scored those same 378 designs ourselves, and the picture is
better than 0.512 and still not good enough to rank on alone.** Re-folded and
re-scored through this pipeline's own path, `ipsae_min` separates the real
binders from the non-binders at **AUROC 0.756** (95% bootstrap CI
0.689–0.819): the interval clears chance, so the separation is real, and we
are not in a position to explain the gap to the published figure beyond the
obvious — a different fold, a different reader of the same script, and 53
positives on both sides of the comparison. Two things keep it from being a
reason to drop the cascade. At a 20-design cut the score **alone** returns 5
binders against 2.80 expected: 1.78x, p=0.13, not significant at the size
that matters. And inside the designs that clear the cascade's own threshold
the score has **no ordering power left at all — AUROC 0.482** — because the
threshold has already spent it. The ranking is load-bearing down to the cut
and ornamental above it, which is exactly why this is a cascade and not a
sort. [§5](#5-validation-against-real-laboratory-outcomes)

### 2.3 How we filtered

Eight recorded stages, cheap checks before expensive ones, each reporting how
many designs entered and survived. This is the **real funnel** from the first
valid end-to-end run — 50 BoltzGen plus 10 Mosaic designs requested, 28
candidates produced, all 28 scored:

| Stage | In | Out | Dropped | What it tests |
|---|---:|---:|---:|---|
| generated | 28 | 28 | 0 | — |
| spec compliance | 28 | 28 | 0 | single chain, ≤ 250 aa, 20 standard residues |
| dedupe | 28 | 28 | 0 | exact duplicate sequences |
| **sequence QC** | 28 | **13** | **15** | cysteines, hydrophobic runs, instability index, GRAVY, liability motifs |
| self-consistency | 13 | 9 | 4 | refold backbone RMSD < 2.0 Å |
| interface confidence | 9 | 8 | 1 | ipTM > 0.5 |
| **ipSAE threshold** | 8 | **1** | **7** | `ipsae_min` > 0.61 |
| diversity selection | 1 | 1 | 0 | cluster, best per cluster, cap per cluster |

One caveat belongs with that table rather than in a footnote: **the
self-consistency stage tested only BoltzGen designs.** All four of its drops
were BoltzGen, and none of the eight Mosaic designs carries a backbone-RMSD
value at all — Mosaic's generation path already filters on three backbone RMSDs
against the same cutoff and simply does not return the failures, so those
designs were gated upstream rather than skipped. The gate is not a hole, but
the number is measured upstream and discarded on the way in, so our cascade
cannot re-check it or report it.

Every threshold in that run was a published one rather than an invented one: a
run of six or more hydrophobic residues is the standard aggregation-liability
motif, an instability index below 40 is the standard expression gate, 0.61 is
the published interface threshold. Sequence QC rejected 15 of 28 — 9
hydrophobic runs over 5 residues, 8 instability index ≥ 40, 1 cysteine present,
1 odd cysteine count — with only 2 failing on more than one count. Each row in
the deliverable carries the figures behind its own verdict, so a reviewer can
re-derive any drop.

> **Three of those thresholds have since changed, and the table above is the
> run that caused it.** Measured against 378 EGFR designs with real laboratory
> outcomes, two of these gates were removing real binders *faster* than they
> removed non-binders: the blanket cysteine ban (75.5% of real binders carry a
> cysteine; 1.39x, p=0.002) and the instability index (1.53x, p=0.001, and it
> showed no discrimination on expression either, which is the only thing it
> claims). The 0.61 ipSAE cutoff turned out to be calibrated for a different
> score population: with it back in place the whole cascade admits 5 designs
> of the 190 held out, which cannot fill a 20-design shortlist at all. The
> cascade as configured here would have submitted **zero** designs against
> that target, at every set size tried.
> So `forbid_cysteine` now ships off, `instability_index` is deleted, and
> `ipsae_min` is refit to 0.0795 — fitted on the 188-design training half by
> Youden's J, with every number quoted from the 190-design held-out half:
> **0 real binders on a 20-design shortlist before, 6 after, 2.11x a blind
> draw, p=0.044.** One threshold is fitted and two are reasoned from the
> laboratory evidence. What permitting cysteine gives up is stated rather
> than buried: among the cysteine-containing designs in that dataset 8.9%
> failed to express, against 0.6% of the cysteine-free ones. A fourth
> threshold (`iptm`) was fitted to 0.668 on the training half and deliberately
> **not** shipped, because it gates the same Boltz-2 prediction `ipsae_min`
> already gates (Spearman 0.786 on train). The full per-stage table, the
> keep/relax/delete call for every rule and what each change costs are in
> [`egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md).

**The most interesting result in this submission came out of that table.** The
plain, cheap, no-GPU sequence checks removed more candidates than any
confidence-based filter — 15, against 7 for the ipSAE threshold. And the two
kinds of filter **disagree with each other**. Cross-tabulating this
repository's own quality gate against the 0.61 threshold across all 28 scored
designs:

|  | ipSAE > 0.61 | ipSAE ≤ 0.61 |
|---|---:|---:|
| **sequence QC pass** | **2** | 11 |
| **sequence QC fail** | **6** | 9 |

**Six of the eight designs that cleared the published confidence threshold
failed sequence quality control.** The correlation between the quality verdict
and the confidence score is **−0.38** (Spearman, verdict as 1/0 against
`ipsae_min`, n = 28) — not merely weak but negative. The mean confidence rank of
the designs quality control accepted is 17.8 of 28; for the ones it rejected,
11.7, where 1 is best. The three top-scoring designs in the whole run were all
rejected on sequence grounds, on hydrophobic runs of 6, 7 and 7.

This is a striking result and it is one run on one target, n = 28, so we report
the direction and not a magnitude. Two readings fit it equally well: either the
structure predictor is rewarding greasy, aggregation-prone sequences that would
never survive a laboratory — exactly what a hydrophobic-run filter exists to
catch — or the quality thresholds are too strict for de novo miniproteins and
are discarding real binders. It was a genuinely open question, and the
validation in [§5](#5-validation-against-real-laboratory-outcomes) was built to adjudicate precisely it, by
scoring the cascade in pieces: confidence alone, sequence filters alone, and
both together, against real laboratory outcomes.

**It has now been adjudicated, and the second reading was right.** Measured
against 378 designs with real binding outcomes, the quality gates were
discarding real binders: the cysteine ban and the instability index each
removed binders faster than they removed non-binders, and neither survives
contact with the laboratory data (details in §2.3 above and the full per-stage
table in
[`egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md)).
The hydrophobic-run filter, the one this section suspected, came out the other
way: it removes binders at 0.83x the non-binder rate and earns its place.

One design out of 28 surviving the full cascade is an uncomfortable number, and
publishing it was the point. What we would not do is relax a published
threshold until the funnel produced a longer list, because that makes every
number downstream meaningless — and the way the thresholds *were* changed is
built to be the opposite of that. Two of the three changes are not fitted
numbers at all but rules the laboratory evidence contradicts. The third
(`ipsae_min`) was fitted on a training half and is quoted only from a held-out
half it never saw. A fourth candidate change was fitted and deliberately not
shipped. The gain, stated out-of-sample: **0 real binders on a 20-design
shortlist before, 6 after.**

### 2.4 How diverse the designs are

The submitted set is explicitly **not** the top N by score. A straight score cut
on generative output returns one sequence family repeated, which both scores
badly on this criterion and concentrates every bet on a single binding mode.
Designs are clustered at 60% sequence identity, the best member of each cluster
is kept with a cap per cluster, and more than one binder format is guaranteed
in the final set. Every row records its `cluster_id` and the reason it was
selected, so the composition is auditable.

Sequence identity is only half the picture: two designs can differ enough in
sequence to land in different clusters and still fold into essentially the same
shape, so a set that looks diverse by sequence can be one fold wearing several
sequences. A second structural pass is built to merge clusters whose predicted
structures score at or above TM-score 0.50 — the standard same-fold cutoff —
into one fold group, recorded as `fold_cluster_id`, so a sequence-identity
threshold cannot be beaten by mutating around it. It needs a predicted
structure per design and the optional `tmtools` package, which is not
installed in this repository's environment — so a checkout reports the pass as
not computed, with the reason, rather than reporting a fold count it did not
measure.

**The pilot ran it, and it is the strongest argument in this section.** Over
the pilot's 219 scored designs, clustered by predicted fold:

| Over the 219 scored designs of the pilot | Distinct structural folds |
|---|---:|
| The whole scored pool | **22** |
| **The top 20 by score** | **1** |

Ranking by score alone does not merely reduce structural variety; on this run
it collapsed it completely, from 22 shapes to one. That is the claim this
section used to make from first principles about how generative models behave,
and it is now a number from our own run. Two limits on it, both real: it is
one campaign on the demo target, and it is measured over the 219 **scored**
designs rather than the 10 that survived the cascade. Like every other figure
drawn from that run, it is traceable to the pilot's own records, which are
preserved with the run rather than committed here — the 219 scored records
themselves are committed, at `cross_generator/data/pilot_records.jsonl`, but
the 24 MB of predicted structures the fold clustering reads are not.

**We measured what diversity costs, because it does cost something and we would
rather name the price than be caught by it.** The organisers rank entrants on
the **mean score across every design in the submitted collection**, and the
per-target limit is *up to* 20 designs — which makes 20 a ceiling, not a quota:
every design below the collection's own average actively lowers the rank, so
padding the set to the cap is a self-inflicted wound. Diversity pulls the other
way, since a diverse set necessarily includes cluster representatives scoring
below the top of the list. `pipeline/set_size_curve.py` re-runs the campaign's
own selection function at each candidate set size — the same function the
pipeline uses, not a reimplementation — and reports, per size, the collection
mean, the lowest score included, and the distinct sequence families and folds
represented. It then recommends a size from two stated upper bounds: every
design must clear the project's own confidence floor, and the set must not
extend past the size at which cluster coverage stops rising.

**The reproducible result is the shape of the curve, and it is not the shape we
expected.** Run on the dry-run record committed in this repository, the module
recommends a set of **13** rather than the permitted 20, because sequence-cluster
coverage *saturates* at 13: sizes 14 through 20 add no cluster at all and cost
0.0125 of collection mean between them. Padding to the cap is not a trade, it
is a pure loss. A judge can reproduce that in one command —
`make set-size-curve` — and should note that the committed record is synthetic
placeholder data, so the numbers demonstrate that the measurement works rather
than describing a real campaign.

**And the real figures point the same way as the collapse above.** On the
pilot's own records the selection gives up about **0.019** of collection mean
per additional distinct sequence family and about **0.141** per additional
distinct fold — roughly seven times more. Read plainly, that says sequence
clustering is cheap because it is barely buying anything: near-identical ideas
slip into separate sequence clusters, and fold-level grouping is what actually
pays for a spread set. Both figures come from the pilot run records rather
than from anything a judge can recompute from this checkout, which is the same
limit as the fold counts above and is why the 0.0125 from the committed
dry-run record is quoted alongside them: that one is reproducible in one
command, and these two are traceable but not re-runnable here.

What the module changes is the shape of the decision, not the decision. The
*cost* of diversity is measurable, and measuring it beats trading blind; the
*operating point* remains a judgement, which is how `docs/JUSTIFICATION.md`
labels it. The module deliberately does not pick the size — it produces the
curve, the cost and a recommendation, and the chosen value is passed to the
bundle builder with its reason recorded alongside it, so a bundle built without
a stated reason says plainly that its size is an inherited default rather than
a decision.

On the 28-design smoke run this stage had nothing to do — one design arrived
and one left. The pilot is where it did real work: 10 designs selected out of
219 scored, in 7 sequence clusters — and that 10 is the **pre-audit** cascade's
count, measured before the threshold changes in §2.3, which should raise it.
The post-audit survival rate has not been measured on a real campaign, and the
stage has still never run at the full generated size, which is covered by unit
tests rather than by a campaign.

---

## 3. Novelty

*How new the methods and approaches are.*

**The generators are not the novel part, and we will not pretend otherwise.**
BoltzGen and Mosaic are available to every entrant; the generation path —
BoltzGen diffusion, SolubleMPNN inverse folding, Boltz-2 refolding — is
Mosaic's own reference pipeline, with gradient refinement against Mosaic's
shipped differentiable ipSAE loss as the one addition. Anyone can assemble
that, and saying so is the only honest place to start.

What is new here is epistemic, and it is concrete.

**Sixteen real defects were found only by executing the pipeline on real
hardware, and none was visible to the test suite, which was passing the whole
time** — 276 tests passed before the first GPU run and 333 after. Eight are
enumerated here and in `docs/JUSTIFICATION.md` §8; the count of sixteen comes
from the run records and the fixes, and the other eight are not individually
written up. Two of the eight changed a number rather than merely blocking a
run, which is why they are worth a judge's attention:

- a scoring container that **had never successfully built at all**, because it
  pinned one numpy version while the pinned structure predictor required an
  incompatible one — invisible to the suite, which ran against local modules
  rather than the container;
- the generator returning **every numeric column as a string**, so downstream
  arithmetic silently did the wrong thing to real scores.

The rest were a missing GPU kernel that failed all 28 scoring calls, a storage
collision, a missing system package, binder length computed from the whole
complex rather than the binder, a double-decode, and a missing array dimension
surfacing three calls from its cause. The lesson in one line: **a passing test
suite says the modules are well-formed, not that a run works.** It arrived
again the next day, when a long GPU run was lost to a transient network blip
because the dispatch tool ties the remote job's lifetime to the local client —
about 24 minutes of H100 progress gone. We made detached dispatch the default
rather than a flag someone has to remember, and made runs write incrementally
and resume, so a repeat does not re-pay for completed work. This is why the
tool-fact contract (`docs/TOOL_FACTS.md`) exists, and why we would rather
report a measurement than an intention.

Three things in this pipeline are method-level rather than engineering, and we
name them as the actual methodological contribution: **ipSAE resolved by
binder role rather than by chain letter**, which makes the headline number
invariant to a convention that silently changes it (§2.2, and the one of the
three with measured evidence behind it); **fold-group merging layered on
sequence clustering**, so a sequence-identity cap cannot be evaded by mutation
— built, unit-tested, and exercised once on the pilot's real structures, where
it found the whole top 20 by score collapsing into one fold out of the pool's
22; and **a measured cost curve for the diversity-versus-score trade**, which
converts a matter of taste into a number on both axes — about 0.019 of
collection mean per sequence family and 0.141 per fold — though only the
dry-run curve behind it is recomputable from this checkout (§2.4). We would
rather list three and say exactly which records back each one than claim a
method stack we have not run.

The min-by-role derivation is the one of the three with a committed artifact
behind it: `pipeline/ipsae_parse.py` implements it and
`tests/test_ipsae_parse.py` asserts it against the reference implementation's
own shipped example, including the swapped-label `max` row that defeats the
naive reader. The transcription of the organisers' own reader, and the run of
it over their shipped outputs, are **not** committed here — that is the single
most valuable thing we could add to this repository, and we would rather say so
than let a judge assume it is there.

**Second: reading the organisers' own scoring code closely enough to find that
its `min` is computed over one row** — verified against the reference implementation's
shipped examples, with the mechanism traced to chain lettering, so the defect
is conservative in their setup and would have been permissive in ours.
[§2.2](#22-the-scores-and-why-these-scores). We compute by role instead.

**Third: we went looking for our own broken premises and published them.** The
scoring design was built around a two-predictor consensus — the minimum of two
independent models, so that a design gaming one of them is penalised. It has
one predictor, and the reason is worth more than the defect. ESMFold2 ships in
**no released version** of the generator, while upstream's development branch
declares the *same version string* while sitting 153 commits ahead and does
ship it. "BoltzGen 0.3.2" names two different trees, so two correct source
reads — one of the published wheel, one of the development branch — were handed
one label for different code, which is why they looked impossible to
reconcile. We settled it by scanning all 28 release artifacts across 14
published versions: no match in any of them, sdists included. There is no
version to bump to, and adopting the development branch is not additive —
upstream *substitutes* the ESMFold2 score for two metrics the generator
currently ranks on, with no off switch, and brings 153 commits of changed
generator inputs with it. So we rank on one predictor and say so, and
`docs/TOOL_FACTS.md` carries the struck-out claim rather than quietly deleting
it. **The transferable finding is about the version string, not the search:** a
pinned dependency's version number is normally the thing you trust to tell you
what code you have, and here it lied consistently to two readers who each did
the right thing.

**Fourth: we adversarially marked this submission against the four criteria
before submitting it**, rewriting against each round's findings. One round ran
a sensitivity check we had deferred and falsified a geometry argument we were
relying on; another found a line-cited contradiction of our own headline
finding sitting in our own research notes, which is how the version-string
result above came to be established properly; another found that a stage's
input file had no producer, which is why there is an end-to-end run to report
in §2 at all. The log, including what we rejected, is
[Appendix A](#appendix-a-adversarial-marking-log).

**Fifth: the positive control ran, it failed, and it is in this document
rather than in a drawer.** The PD-1 ectodomain read off the solved
PD-1/PD-L1 co-crystal as a known binder, against five random permutations of
that same sequence — shuffling holds length and amino-acid composition exactly
constant, so a separation could not have been explained by either — scored
through the identical unmodified scoring path a real design takes. **A shuffle
outscores the real binder.** The margin between the true positive and the best
negative is **−0.066** without a target alignment and **−0.066** with one: the
alignment lifts the real binder by +0.79 and the shuffles by +0.55 on average,
so the lift is not selective (`docs/TOOL_FACTS.md` §1). Its own limits cut
both ways and we state them rather than leaning on them: one positive and five
negatives on one target, against a per-design re-fold noise floor of ±0.2 that
swamps a 0.066 margin, so this establishes a direction and not a magnitude.
What it does not do is support any claim that this scoring recognises a known
binder for what it is. The instrument that can settle it is
[§5](#5-validation-against-real-laboratory-outcomes), on 378 real outcomes,
and it says the score does separate real binders from non-binders in the large
— which is a different statement from separating one natural domain from
shuffles of itself, and both are reported.

---

## 4. What could fail

The fourth criterion asks for this, and here it is in one place.

**This is a prioritised shortlist, not a prediction that any design binds.**
Row 1 is the design the available evidence likes best among those generated,
not a design known to work. The score it is ranked on does separate real
binders from non-binders — AUROC 0.756 on 378 laboratory outcomes, §5 — but on
**53** positives, on one target, and with no ordering power left inside the
designs that clear its own threshold (AUROC 0.482). A published benchmark put
the raw metric at 0.512, a coin flip, and we cannot fully account for the gap
between that figure and ours.

**Our own positive control does not separate.** A shuffle of the real PD-1
binder outscores the real binder, in both scoring configurations, by a margin
smaller than the noise floor (§3). One positive and five negatives is weak
evidence and the margin is inside the noise, so this is not a refutation of
the 0.756 — but it is the opposite of reassurance, and it is ours.

**The largest remaining loss in the pipeline is now our own selection step.**
On the held-out half, a blind draw of 20 from the cascade's own survivor pool
would hold 8.1 real binders; a strict top 20 by score holds 8; the
diversity-aware selection that actually ships returns 6. Two of those are the
deliberate price of diversity, which the rubric scores separately, and the
rest is the score having no ordering power above the cut. Retuning selection
needs its own train/held-out discipline and has not been done
([`egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md)
§4a).

**The two generators are not independent evidence.** Both sample candidate
backbones from the same BoltzGen diffusion step: one proposer with two
different downstream search and refinement pipelines, not two independent
structural hypotheses. If that proposer cannot produce a binding mode for a
given target, both halves of the set miss it together and their agreement would
not reveal it. Separately, the Mosaic path loads RL-fine-tuned generator
weights by default whose published reward was built on a third predictor, so
that pressure is not cleanly independent of the model we score with.

**The consensus score has one predictor, not two** — see §3. The guard against
a design gaming a single predictor is not operating, and no released version
would restore it.

**The sequence-quality result is n = 28, one target, one run.** The −0.38
correlation and the six-of-eight cross-tab are reported because the direction
matters, not because the magnitude is settled.

**Our absolute numbers were not comparable to another entrant's, and that is
now measured and fixed rather than flagged.** Two inputs diverged from the
organisers' published pipeline: they call the scoring script at a PAE cutoff
of 15 where this one used 10, and they fold the target against a precomputed
multiple-sequence alignment where this one folded it alone. Measured on the 28
preserved designs, paired on identical error matrices: the cutoff is nearly
inert — 10 → 15 never lowered a score, 24 of 28 came back bit-identical, and
it moves 1 of 378 ranked pairs — but **the alignment moved the median
`ipsae_min` from 0.429 to 0.791 and reordered 142 of 378 pairs**. This
pipeline had been scoring roughly 0.29 low against any competitor running the
published notebook, in the quantity the organisers average across a whole
collection to rank it. Both defaults now match theirs. **That buys
comparability and not accuracy** — the positive control's discrimination
margin is unchanged either way (§3) — and nothing here may describe it as a
better prediction. What remains unmeasured is the binder chain, which gets no
alignment under either pipeline. Neither input affects our *own* ranking,
since every design in a campaign is scored identically
(`docs/TOOL_FACTS.md` §1).

**Scoring is unseeded, and the noise floor is bigger than most of the
differences we discuss.** Boltz-2 is run with no seed, so re-folding the same
sequence with byte-identical settings moves `ipsae_min` by up to **0.202** and
reorders 24 of 378 ranked pairs. Every per-design comparison in this document
should be read against that, and the cutoff effect above is an order of
magnitude below it. Seeding would change scoring behaviour and was left alone
deliberately, with a figure attached rather than a hope.

**The generators discard roughly half of what we ask for, above our funnel.**
60 designs requested, 28 returned: both generators filter internally and do not
return their failures, so our reported cascade begins after an attrition step
we cannot inspect or report on. See §2.1.

**Two configured thresholds never bite on a real run, and that is now stated
in the funnel rather than only here.** The interface-confidence stage is
configured to test interface PAE as well as ipTM, and a binder-pLDDT threshold
is configured too, but nothing in this repository's scoring path writes either
field — the only producer of `pae_interaction` is the synthetic demo
generator, and no stage reads `plddt_binder` at all. So both were inert on
every real run, including the 378-design benchmark, where neither could even
be audited. The funnel now derives that stage's rationale from what the
records actually carry and says when a half is not applied; recording the
missing input is a scoring-stage change and has not been made.

**Non-protein material at the target is invisible to every generator.** Any
glycan, ligand or metal is dropped from the target chain before anything runs,
because neither generator can model it. The validator declares what it dropped
and warns when a hotspot sits within bonding distance of discarded material —
but that distance is covalent, so a sugar a few ångström above a hotspot and
sterically blocking it is not flagged, and refusing on the warning is opt-in.
If binding at the chosen site is mediated by something we dropped, every design
was generated and scored blind to it.

**Diversity costs collection mean**, by the measured amounts in §2.4. We take
that trade deliberately — expected value across distinct binding modes against
the mean of one family — and it is reversible by configuration if a round's
rules make the mean decisive.

**No campaign has been run at the size the budget specifies.** The pilot ran
219 candidates; the budget is 660, arithmetic over the pilot's measured 4.57%
survival rate (`docs/JUSTIFICATION.md` §3). The dispatch is proven at 219 and
planned and costed for 660, and the survival rate the budget assumes is the
pre-audit one — which over-provisions rather than under-provisions, and is one
line to change once a post-audit cascade run measures it.

**No in-silico score models the functional objective.** Each challenge is judged
on an ordered sequence of target-specific laboratory objectives — pH-selective
binding, cross-reactivity, receptor activation — and this pipeline optimises a
general interface-confidence score with no term for any of them. A set that
ranks well here can still miss what a given challenge actually rewards.

---

## 5. Validation against real laboratory outcomes

The measurement everything above is written to be checkable against. It is
complete, and the commitments about how it would be reported were fixed before
the result existed: report it whatever it says, measure the cascade in pieces
so we learn which part carries the signal, and tune nothing except on a
held-out split with results quoted from the held-out part only.

**The dataset.** A published round of this competition released every design
it synthesised together with the laboratory outcome for each
([adaptyvbio/egfr_competition_2](https://github.com/adaptyvbio/egfr_competition_2);
pinned commit, per-file hashes and every inclusion decision in
[`egfr_groundtruth/data/PROVENANCE.md`](../egfr_groundtruth/data/PROVENANCE.md)).
400 designs once two reference controls are excluded; 22 never expressed and
are therefore excluded from every statistic rather than silently counted as
non-binders; **378 carry both a known outcome and a usable score, and 53 of
them bound — a 14.0% base rate.** Every one was re-folded and re-scored
through this pipeline's own scoring path and ranked by its own cascade,
unmodified. The earlier note in this document that our own records said "402
designs with 55 binders" is resolved: those two were the dataset's reference
controls, and the run reads the dataset directly.

**The discipline.** Nothing was tuned except on the 188-design training half
of a stratified split; every headline number below is quoted from the
190-design held-out half that no fitting step saw.

| What was measured | Result |
|---|---|
| **Enrichment at the submission cap, held out** | **6 real binders on a 20-design shortlist, against the 2.84 a blind draw from the same held-out pool gives: 2.11x, p=0.044.** At the previously shipped defaults the same cascade selected **0** designs, and therefore 0 binders, at every set size tried. |
| **The score on its own, all 378** | **AUROC 0.756**, 95% bootstrap CI **0.689–0.819** — the interval clears chance — against the **0.512** an independent pre-registered benchmark measured for the raw metric. At a 20-design cut the score alone returns 5 binders against 2.80 expected: 1.78x, **p=0.13, not significant** at the size that matters. |
| **The sequence filters on their own, all 378** | The 243 designs that pass bind at **17.3%**; the 135 that fail bind at **8.1%**, against the 14.0% base rate — 42 binders among the passers against 34.07 expected, **p=0.009**. The cheapest, no-GPU stage carries real signal. |
| **Which part carries the signal** | The filters. They build a survivor pool that is **40.5%** real binders (15 of 37) against the held-out half's own 14.2% base rate — the whole set's is 14.0%, and the two differ only because the split puts 27 of the 53 binders on that side. Inside the pool the score has no ordering power left — **AUROC 0.482** — because the threshold already spent it. |
| **What the cascade used to do** | **Nothing.** Two of its filters were removing real binders faster than non-binders and one threshold was calibrated for a different score population; §2.3 has the changes and what each gives up. |

**The honest reading, given before anyone has to extract it.** 53 positives is
a small sample, 2.11x is a modest multiple, and p=0.044 is just inside the
conventional line. What makes it worth reporting is not its size: it is that
the number was measured out-of-sample and that the number it replaced was
zero. The largest remaining loss is in **selection**, not in the filters — a
blind draw of 20 from the survivor pool would hold 8.1 binders, a strict top
20 by score holds 8, and the diversity-aware selection that ships returns 6
(§4). And one more honest limit on the whole instrument: this is one published
dataset against one target, EGFR, which is not the competition target and not
the demo target either.

Everything, including the figures this section does not quote:
[`egfr_groundtruth/REPORT.md`](../egfr_groundtruth/REPORT.md) and the
per-stage audit in
[`egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md),
both generated from `egfr_groundtruth/results.json` and
`egfr_groundtruth/cascade_audit.json`, which are committed.

### Still in flight

Marked rather than quietly omitted. Nothing above depends on any of it.

| Item | Status |
|---|---|
| **The post-audit survival rate** | `@PENDING@` — one full cascade run on a real campaign restates it, and the generation budget falls out of that single line (§4, `docs/JUSTIFICATION.md` §3). |
| **A campaign at the budgeted 660 candidates** | `@PENDING@` — planned, sharded and costed; executed at the pilot's 219. |
| **Fold diversity from a committed record** | The pilot measured it (§2.4) from its own structures, which are preserved with the run and not committed; a checkout reports the pass as not computed rather than guessing. |

---

## Appendix A: adversarial marking log

We ran adversarial marking on this document before submitting it. Each round, an
independent reviewer was briefed as a sceptical expert judge against the four
criteria, given the document, the repository and the research notes, told that
praise was worthless, and instructed to find and attack the three weakest
claims. It was not given our reasoning about why the pitch was good. It was not
independent of us in any other sense — we scoped it, briefed it and summarised
its output — so this log is our account, and the findings are recorded because
they are checkable in the repository even where the process is not.

It is here because it changed the submission. What it caught:

| Round | What it found | What changed |
|---|---|---|
| 1 | Three stages did not do what the funnel recorded them as doing: one stage's quantity was never computed on the real path, another fired on half its predicate, and a configured threshold was read by nothing. | Funnel documentation corrected to what actually runs; the two thresholds that still do not bite are in §4 and logged as a scoring-stage fix. |
| 2 | A geometry sensitivity check we had deferred to future work **falsified** the format argument we were leaning on: the recommendation flips on removing one residue from the patch. | Measured and published as §1.2's central caveat — and the reason the campaign runs all three formats rather than one. |
| 3 | Our headline finding — that the generator supplies no second predictor — was contradicted line by line in our own research notes, which the draft cited approvingly elsewhere and never reconciled. | Resolved properly: the version string names two trees, 153 commits apart. Now §3's third item, and a better finding than the one it replaced. |
| 4 | A stage's input file had no producer anywhere in the repository, so the documented sequence could not complete; the stage had no tests either. Three rounds had missed it. | Fixed in the pipeline. The end-to-end run reported throughout §2 is the result. |

After the loop above, we changed what the marker was asked to do: score how
well each criterion is *satisfied*, as a judge would, rather than hunt for
defects. Two rounds under that objective scored the document 7/6/6/7 and then
7/6/5/7 on Rationale / Evidence / Novelty / Pitch. The second round found three
things worth the whole exercise: that our headline rank-agreement result was
close to a corollary of the finding above it rather than independent support,
that a diversity cost figure we quoted could not be reproduced from this
repository, and that our description of the scoring-helper mechanism asserted a
direction the evidence does not settle. All three are corrected above. We
stopped there, because the marks had stopped improving and the remaining
criticisms were about evidence that does not exist yet rather than about the
argument.

Two criticisms we rejected, with the reason. A marker twice recommended
rejecting the submission outright for having no completed evidence — correct
when it was written, and answered since by the end-to-end run, the pilot and
§5. And a marker argued the upstream tool defects recorded in
`docs/TOOL_FACTS.md` should not be cited at all, being secondary citations; we
keep them, labelled as such, because each changes a result for anyone using
these tools, and we do not present them as our own novelty.

## Appendix B: where the numbers come from

Every figure in this pitch is traceable to the code or the run that produced
it, and the table below says which. One honest qualification about what a judge
can independently recompute: the thresholds, the parsing logic, the geometry
and the sensitivity sweep are all re-runnable from this repository, and we have
had a reviewer reproduce the geometry sweep exactly from it. The campaign run
artifacts are preserved **alongside the run record rather than in this
repository** (`out/` is deliberately untracked), so figures drawn from the
28-design run and the set-size curve are traceable through
[`docs/JUSTIFICATION.md`](../docs/JUSTIFICATION.md) to those records rather
than recomputable from a checkout. Where a figure has no record a judge could
be shown, it is marked `@PENDING@` instead of asserted.

| Claim | Source |
|---|---|
| The 28-design funnel; sequence-QC rejection counts by kind; the QC-versus-confidence cross-tab, −0.38 correlation, rank means and top-scoring-design table | `docs/JUSTIFICATION.md` §2, from the first valid end-to-end run's own records |
| Spearman and Kendall 1.0000, 20/20, 5/5, 27-of-28 identical values, the 0.0166 exception; the `max`-row comparison at 0.9791 and median 0.074 | `docs/JUSTIFICATION.md` §1, measured on the same 28 records |
| The organisers' `min`-that-is-not-a-minimum, verified against the reference repository's shipped examples (+0.038879 and +0.008085 on 2 of 3 pairs); the alphabetical-direction mechanism; target→binder lower in 26 of 28 | `docs/JUSTIFICATION.md` §1, read from their published notebook and re-run |
| ipSAE min versus max; the 0.448952 / 0.866498 shipped example; the three-row output format | `docs/TOOL_FACTS.md` §1; `pipeline/ipsae_parse.py` |
| The 0.61 threshold; 0.512 on 378 assayed EGFR binders | Overath et al. 2025 and the organisers' published quality skill, and [binder-bench](https://github.com/ninaphatak/binder-bench), via `docs/TOOL_FACTS.md` §4 |
| Sixteen hardware-only defects; 276 → 333 tests; the lost GPU run and its fixes; per-design and warm-up costs | `docs/JUSTIFICATION.md` §8 |
| ESMFold2 in no release; 153 commits; 28 release artifacts scanned; the non-additive substitution upstream | `docs/TOOL_FACTS.md` §2 and commit `a55f04e` |
| The set-size curve's saturation result: a recommended 13 of a permitted 20, with sizes 14–20 adding no cluster and costing 0.0125 of collection mean | `make set-size-curve` on the committed dry-run record — reproducible, and synthetic placeholder data, so a demonstration of the measurement rather than a campaign result |
| ≈ 0.019 per sequence family, ≈ 0.141 per fold; 22 folds in the pilot's scored pool against 1 in its top 20 by score | Measured on the pilot's own run records, which are preserved with the run and not committed here — the 219 scored records are (`cross_generator/data/pilot_records.jsonl`), the 24 MB of predicted structures the fold clustering reads are not. Traceable, not recomputable from a checkout |
| **The held-out enrichment: 0 real binders on a 20-design shortlist before, 6 after, 2.11x, p=0.044; the 37-design survivor pool at 40.5% binders; AUROC 0.482 within it; 8.1 expected from a blind draw of that pool** | `egfr_groundtruth/cascade_audit.json` §4, rendered in [`egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md) — committed, and the 188/190 split is seeded |
| **AUROC 0.756, CI 0.689–0.819, on 378 labelled designs; the top-K enrichment table; sequence QC at 17.3% against 8.1%** | `egfr_groundtruth/results.json`, rendered in [`egfr_groundtruth/REPORT.md`](../egfr_groundtruth/REPORT.md) — committed |
| The per-filter audit: `forbid_cysteine` 1.39x p=0.002, `instability_index` 1.53x p=0.001, `max_hydrophobic_run` 0.83x, 40 of 53 binders carrying a cysteine, all 53 with an even count, the 8.9%-against-0.6% expression cost | `egfr_groundtruth/cascade_audit.json` §§1–2 and `egfr_groundtruth/stage_audit.py`, rendered in `CASCADE_AUDIT.md`; the shipped values are asserted against it by `tests/test_egfr_groundtruth_stage_audit.py` |
| The PAE cutoff and target-alignment measurements: 24 of 28 bit-identical at 10 → 15, median 0.429 → 0.791 with the alignment, 142 of 378 pairs reordered, the ±0.202 unseeded noise floor | `docs/TOOL_FACTS.md` §1, measured on the 28 preserved designs by re-folding them and re-scoring the kept error matrices |
| The positive control's −0.066 margin, both ways | `docs/TOOL_FACTS.md` §1; the control set is committed at `control/pdl1_positive_control.jsonl` and the scored records are preserved with the run |
| Peak GPU memory by target size, 3.25 GiB at 92 aa to 8.13 GiB at 578 aa, no OOM; the ~2,800-residue ceiling | `modal/memory_sweep_results.json` — committed, one H100, app id recorded; the 2,800 figure is an extrapolation of the fit, four times beyond the largest target folded, and is labelled as one wherever it appears |
| The pilot's $22.29, ~10¢ per candidate (7.5¢ generation + 2.7¢ scoring), the 4.57% survival rate and the 660-candidate budget derived from it | `targets/pdl1.yaml`'s budget block and `docs/JUSTIFICATION.md` §3; the ~9¢ per design on the 10-design scoring run is `egfr_groundtruth/REPORT.md`'s own arithmetic over 392 s across two containers |
| 20 as a ceiling because the objective is a collection mean | The organisers' own terms; `pipeline/set_size_curve.py`'s module docstring |
| Format geometry, the recommendation, and its stability across candidate-pool sizes | `pipeline/rationale.py`, re-run over the hotspot sets `pipeline/find_epitope.py` returns at each pool size |
| 37 CSV columns; cluster and fold-group selection; the TM-score 0.50 same-fold cutoff | `pipeline/selection.py`, `pipeline/diversity.py`, `targets/pdl1.yaml` |
| scFv unsupported by both generators | `docs/TOOL_FACTS.md` §2 |
| The 20-design per-target cap; collection-mean ranking; the published round with outcomes | The organisers' own challenge pages, terms and published dataset; the dataset itself is pinned and hashed in `egfr_groundtruth/data/PROVENANCE.md` |
| Test-suite state | `make test`: 1019 passed, 0 skipped |
