# Presenter's primer — what our pipeline does, and how to answer anything

Read this before you present. It explains the framework in plain language — no
biology background assumed — so you can explain *why* each piece exists, not
just recite numbers. The last section is a Q&A for the follow-up questions a
judge will actually ask. Everything here is grounded in the code
(`pipeline/selection.py`) and the measured results (`egfr_groundtruth/`).

---

## 1. The one-paragraph version

We design **binders** — small proteins that stick to one exact spot on a target
protein. A computer proposes thousands of candidates; we score each one with a
*second* model that didn't design it; we run them through a **cascade of
filters**, each checking a real physical property; then we pick a **diverse**
final set rather than just the top scores. To prove any of this predicts real
binding, we found a public dataset of **EGFR** binders that a lab had actually
made and tested, ran our pipeline over them blind, and measured how well it
picked the real binders. It separated them at **AUROC 0.756** (chance is 0.5),
and our 20-design shortlist held **8 real binders vs 2.84 expected by chance —
2.81×, p=0.002** — on data we never tuned on.

---

## 2. The target (so you can say why *this* protein)

- **Hantaan virus** — a rodent-borne virus, deadly, no treatment.
- **Gc** — one of the proteins on its surface. Gc is the machine that **fuses**
  the virus into our cells. To fuse, it has to swing a **hinge** (domain I).
- We aim binders at a **conserved patch on that hinge**, on the virus *before*
  it enters (the "pre-fusion" shape, PDB **5LJY**). Jam the hinge → the virus
  can't fuse → can't infect.
- Why this patch: it's **exposed** (reachable), **not blocked** by the other
  viral protein (Gn), **not covered in sugars** (glycans), and **conserved**
  across hantaviruses (so hard to escape, possibly broad). We checked all seven
  chosen residues are actually exposed on the structure.
- Why **miniproteins**: the patch is a broad flat face; a small rigid protein
  matches a flat face better than a floppy peptide. (We also generate peptides
  and nanobodies for diversity.)

> If asked "why not the post-fusion shape?" — the post-fusion trimer (5LJZ)
> only forms *inside* the cell, after it's too late. We bind the form that's
> circulating outside.

---

## 3. The pipeline, end to end

Four moves: **generate → score → filter (cascade) → select (diverse).**

1. **Generate.** Two searches propose candidate sequences. They *share one
   diffusion backbone* (BoltzGen). One keeps what its own filter likes; the
   other (Mosaic) designs sequences by "inverse folding," keeps only ones that
   refold as designed, and *can* gradient-optimise an interface score.
2. **Score.** A separate model, **Boltz-2**, rebuilds each candidate bound to
   the target and computes a confidence score (**ipSAE**, §5). Boltz-2 wrote
   none of the sequences.
3. **Cascade.** A sequence of filters, each testing a real property (§4).
4. **Select.** From the survivors, pick a *diverse* set of ~20, not the top
   scores (§4b).

---

## 4. The selection pipeline — the part you'll be asked about

### 4a. The cascade (a plausibility gate)

Think of it as a series of checkpoints, cheap-to-expensive. Each removes
candidates that fail a specific, physically-motivated test. In order
(`pipeline/selection.py::run_cascade`):

| Stage | What it checks | The logic (why it exists) |
|---|---|---|
| **spec_compliance** | single chain, ≤250 residues, only the 20 standard amino acids | A deliverable binder must be a real, makeable protein |
| **dedupe** | remove exact duplicate sequences | Both generators can rediscover the same one; don't count it twice |
| **sequence_qc** | even cysteine count, no long hydrophobic run, GRAVY < 0.4, no liability motifs | "Developability": will this sequence express and behave, or aggregate / misfold? |
| **self_consistency** | refold backbone RMSD < 2 Å | Does the sequence actually fold into the shape we designed? If not, the design is a fiction |
| **interface_confidence** | ipTM > 0.5 (interface PAE < 10 when available) | Is the *interface* with the target confidently predicted, not just the whole blob? |
| **ipsae_threshold** | ipSAE_min > 0.0795 | The headline interface score must clear a floor (this cutoff was calibrated on the EGFR train half) |
| **submission_floor** | score > 0.15 *(only if the campaign sets it — ours does)* | A *second, pickier* gate: good enough to occupy one of the 20 submission slots (§4c) |
| **diversity_select** | cluster + cap, pick ~20 | Don't submit 20 copies of one idea (§4b) |

**The key idea to convey:** the cascade is a **plausibility gate**. It removes
the implausible. It is also the *only measured source of quality* in the
pipeline — on the real data it raises the fraction of designs that bind from
**14% to ~44%**. That's where the value is.

> Two filters were **turned off** after we checked them against real outcomes:
> `forbid_cysteine` (it removed 40 of the 53 real binders — many good binders
> legitimately use cysteines) and `instability_index` (it didn't predict the
> thing it claimed to). `require_even_cysteines` stays — all 53 real binders
> have an even cysteine count, so it costs nothing and still catches an unpaired
> thiol. This is the self-audit: we checked our *own* rules and corrected two.

### 4b. Diversity-aware selection (NOT top-N-by-score)

After the cascade, you have a survivor pool. The naive move is "submit the top
20 by score." **We don't**, because ranking purely by score **collapses onto
one sequence family** — 20 near-copies of one idea. That scores badly on
diversity (a marked criterion) and concentrates all your risk in one fold.

Instead (`pipeline/diversity.py::select_diverse`):
- **Cluster** sequences at 60% identity (similar sequences = one family).
- Take the **best of each cluster**, capped at 2 per cluster.
- Also group by **fold** (predicted structure, TM-score) so two different
  sequences that fold the same way don't both crowd in.
- Ensure a **mix of formats** (miniprotein / peptide / nanobody).
- Pick the top ~20 under those constraints.

The result: 20 designs spanning ~20 sequence families and 3 formats, nothing
above ~52% identical to anything else. **The shortlist is a diverse sample of
the plausible** — not a quality ranking.

### 4c. The quality floor (the subtle, important bit)

Here's the finding that makes us look rigorous: **inside the survivor pool, the
score can't tell binders from non-binders** (AUROC 0.482 ≈ chance). Why? Because
the cascade's ipSAE gate *already used up* the score's signal getting them
there — everyone who survived already passed that check, so among them it has
nothing left to discriminate on. (Analogy: ranking everyone who passed a test
by their "PASS" stamp.)

So the diversity cap, when it skips a high-scoring design to include a
different family, sometimes skips a *real binder* — it cost us 2 binders
(strict top-20 = 8, diverse selection = 6).

The **floor** (`submission_score_floor: 0.15`) fixes this *without* making the
ranking smarter: a design must score > 0.15 to occupy a submission slot, so the
diversity cap can't promote a *weak* cluster representative into a slot. It
recovers the 2 binders (6 → 8). It was chosen on the **train** half (0.15 was
the lowest of the tied-best values), and validated on the untouched test half.

> **The honest sentence to have ready:** "The filters do the quality work; the
> ranking inside the survivors is a tie-break; the floor protects that quality
> from the diversity trade."

---

## 5. The score (ipSAE) — what it is and the bug we found

- **ipSAE** is a confidence score for a predicted protein complex, derived from
  Boltz-2's predicted alignment error. Higher = more confident the interface is
  real.
- It comes in **two asymmetric directions**: binder→target and target→binder.
  We rank on the **minimum** of the two (the stricter, conservative reading).
- **The bug:** the organisers' published helper prints the **max** but labels it
  "min." On their own shipped example it's wrong on 2 of 3 chain pairs. We
  implemented their *stated intent* (the min) instead. Despite that, our ranking
  reproduces their published ordering exactly (Spearman 1.0000, top-20 20/20 on
  28 designs) — so we're not gaming a different metric.
- **One predictor, not two.** We *designed* a "consensus" of Boltz-2 + ESMFold2,
  but no released BoltzGen computes the ESMFold2 column, so it's empty on every
  real row and the consensus equals ipSAE_min. We disclose this; we never claim
  two independent models agree.
- **The main caveat (own it):** Boltz-2 didn't *write* the sequences, but both
  generators were already selected against Boltz-2-derived numbers. So the
  scorer is held out from **designing**, not from **selecting**. That's the
  honest limit on every ipSAE number.

---

## 6. How we validated — and why it's trustworthy

- **We found prior experimental data.** Adaptyv Bio's public **EGFR** binder
  dataset: **400 designs a lab actually synthesised and tested** with BLI
  (bio-layer interferometry) binding assays. **53 bound**, 378 have a usable
  label (22 never expressed, so excluded — *not* counted as non-binders).
  Public, pinned commit, reproducible (`egfr_groundtruth/data/PROVENANCE.md`).
  This is real laboratory ground truth, not simulation.
- **We scored them blind** — ran our scoring path over all of them without
  looking at the outcomes.
- **Train/test split.** We split the 378 into a **train half (188)** and a
  **test half (190)**, stratified so both have the same binder rate. We
  *calibrated* thresholds on train (the ipSAE cutoff, which filters to disable,
  the floor) and **report every headline number on the test half we never
  fitted on**. This is the discipline that makes the result meaningful — a
  threshold tuned until those exact 53 molecules pass wouldn't transfer.
- **It's a different target.** EGFR is not Hantaan. This validates the *method*,
  not the Hantaan designs. We say so (§9 of the script).

> **Say "test half" or "real lab outcomes," never "training data,"** for the
> reported result. We tuned on train; we *report* on test.

---

## 7. The numbers, in plain language

- **AUROC 0.756** [0.689–0.819]: pick one real binder and one non-binder at
  random; 75.6% of the time our score ranks the binder higher. 0.5 = coin flip,
  1.0 = perfect. The published *raw* ipSAE figure on this kind of data is
  **0.512 — chance**. The interval (0.689–0.819) clears 0.5 comfortably. This is
  over *all* designs; the floor doesn't change it.
- **Enrichment 2.81×, p=0.002:** of the 20 designs we'd submit, **8 are real
  binders**. Picking 20 at random from the pool would give **2.84** on average
  (14.2% binder rate). 8 / 2.84 = **2.81×**. The **p-value** is the chance of
  getting ≥8 binders by pure luck — **0.002 = 0.2%**, so it's very unlikely to be
  luck. (Exact hypergeometric test.) This is the **test half**, floor on.
- **Floor off** (the repo default): 6/20 = 2.11×, p=0.044. The floor takes it
  6 → 8.
- **Inside survivors, AUROC 0.482** — chance (§4c). Don't confuse this with the
  overall 0.756; they're different populations.

---

## 8. The four findings (what's actually novel)

1. **We validated against real lab outcomes** — uncommon; most entrants stop at
   predicted scores.
2. **We audited our own cascade** and found two filters removing real binders
   *faster* than non-binders; corrected them on train, proved it on test.
3. **We measured the selection step itself** — found the filters carry all the
   quality, the ranking inside survivors is chance, and the diversity cap costs
   binders; the floor recovers them.
4. **We found the organisers' helper bug** and still reproduce their ranking.

Plus a negative result we own: **a bigger candidate pool doesn't help** past
~1 survivor per slot — the ranking can't exploit extra survivors, so more
candidates buy *diversity*, not *binders*.

---

## 9. Q&A — the follow-ups a judge will ask

**"What does your selection pipeline actually do?"**
A cascade of physically-motivated filters (makeability, folding, interface
confidence, an ipSAE floor), then diversity-aware selection — cluster by
sequence and fold, take the best of each family, cap repeats, mix formats —
plus a quality floor so the diversity trade doesn't spend a slot on a weak
design. (§4.)

**"Isn't this just overfitting to the benchmark?"**
No — we calibrated on a train half and report on a test half we never fitted
on, stratified from the same split. The ipSAE cutoff, the disabled filters, and
the floor were all chosen on train. The headline 8/20 (2.81×, p=0.002) is the
untouched test half.

**"Why is the ranking chance inside the survivors?"**
The cascade's ipSAE gate already spent the score's signal — everyone who
survived passed it, so within survivors it can't discriminate (range
restriction). The score is real over the whole pool (0.756); the gate
concentrates binders into the survivors (that's the enrichment), but can't then
order them.

**"Does generating more candidates help?"**
Not for binder yield past ~1 survivor per slot — measured: the shortlist peaks
around a pool of 100–120 and *falls* by 190. The ranking can't exploit extra
survivors. A bigger pool is justified by *diversity* (more folds), not more
binders.

**"Why trust 0.756?"**
Real lab measurements, blind scoring, a confidence interval that clears chance,
and a held-out split. The honest limit: it's one dataset, one target (EGFR), so
it validates the method, not the Hantaan designs specifically.

**"Is your scorer independent?"**
Held out from *designing* (Boltz-2 wrote none of the sequences) but not from
*selecting* (the generators were already filtered on Boltz-2-derived numbers).
We state that caveat. And it's one predictor — the intended ESMFold2 second
opinion isn't computed by any released BoltzGen, so we don't claim two.

**"Why min, not max? Aren't you cherry-picking a metric?"**
The published threshold is defined on the min; the organisers' helper mislabels
max as min (wrong on 2/3 of their own examples). We implement their stated
intent and still reproduce their ranking exactly (Spearman 1.0000).

**"What's the floor and why 0.15?"**
A second gate on submission slots: score > 0.15 to occupy a slot. It stops the
diversity cap promoting a weak representative. 0.15 was the lowest tied-best
value chosen on train; on test it takes 6 → 8 binders. It doesn't improve the
ranking — it protects the filters' quality from the diversity trade.

**"Did you just tune until it worked?"**
We built the cascade on principled tests first (makeability, folding, interface
confidence). Then we checked it against real outcomes, calibrated thresholds on
a train half only, and report on the untouched test half. The self-audit
(correcting two backwards filters) is rigor, not knob-fiddling.

**"What could fail?"**
Three things we found ourselves: the two searches share one proposer (agreement
is consistency, not independent proof); the validation is one dataset, one
target; and the ranking can't order survivors (the filters carry the quality).
And the designs still need a real assay — a test tube, not a patient.

**"Why EGFR and not your actual target?"**
EGFR is the public dataset with real lab outcomes — it's how you *test* a
binder-prediction method. Hantaan has no such public outcomes yet. The method
transfers; the exact numbers are EGFR's. We're explicit about that.

---

## 10. What to own, and what never to claim

**Own (these are strengths):** one dataset/one target; shared proposer; ranking
is a tie-break inside survivors; the scorer isn't held out from selection; the
2.81× direction is reliable but its exact size has uncertainty; designs need a
real assay.

**Never claim:** "no other entrant did this"; "two independent predictors
agree"; "the ranking picks the best designs"; "validated on training data";
"this proves the Hantaan designs bind"; any superlative the data doesn't carry.