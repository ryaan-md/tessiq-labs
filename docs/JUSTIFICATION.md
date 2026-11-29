# Why this pipeline is built this way

This document defends the pipeline's design choices one at a time. For each
choice it states the decision, the measurement or the source behind it, and
how confident we are. It is written for a reader with no biology background:
short sentences, and every technical term defined where it first appears.

It exists because three of the four things this work is marked on reward the
quality of the argument rather than the size of a number:

| Criterion | What it asks for |
|---|---|
| **Rationale** | Why this site, why this format. |
| **Evidence in silico** | Predicted complexes, the scores of the set (or other scores, and why), how the team filtered, how diverse the designs are. |
| **Novelty** | How new the methods and approaches are. |
| **Pitch** | Clear, and honest about what could fail. |

Only "Evidence in silico" is satisfied by producing numbers, and even that one
asks *why those scores* and *how you filtered*. So the reasoning is itself the
deliverable, and it is written down here rather than left for a reviewer to
reconstruct.

One calibration point sets the tone for everything below. In an earlier round
of this competition, the entry that went on to win ranked somewhere between
**322nd and 623rd** on the organisers' own in-silico leaderboard before it was
picked for laboratory testing. (The winner reported this themselves; it is a
first-party claim, not an organiser statement — *medium confidence*.) A score
gets an entry considered. The argument is what distinguishes it.

**Nothing here is an accusation and nothing here is a boast.** Where we differ
from the organisers' own published code, we say so factually and show the
measurement. Where our evidence is thin, we say that too. A hedged true
statement is worth more than a confident one a judge can puncture.

---

## How to read the confidence labels

Every substantive claim below carries one of these:

- **Measured** — we ran it and these are the numbers. The artifacts exist.
- **Read from source** — we read the actual code or data of the tool in
  question, not its documentation. (Upstream documentation in this field is
  wrong often enough that `docs/TOOL_FACTS.md` exists to record where.)
- **Reasoned** — a conclusion we argue for from facts above, not something we
  measured directly.
- **Unverified** — recorded because it matters, but not established. Named as
  such so nobody builds on it by accident.

---

## Words you need

- **Binder** — a small protein we design to stick to a chosen spot on a
  larger target protein.
- **Hotspot** — a residue (one amino-acid position) on the target's surface
  that we want the binder to touch.
- **Structure predictor** — an AI model that guesses the 3D shape a protein
  sequence folds into. Boltz-2, ESMFold2, AlphaFold2, Protenix and OpenFold3
  are all structure predictors.
- **PAE** (predicted aligned error) — a structure predictor's own estimate, in
  Ångströms, of how wrong it might be about where one residue sits relative to
  another. Lower means more confident.
- **ipSAE** — a score built from PAE that measures confidence specifically
  about the *interface* between two chains (binder and target) rather than
  about the whole structure. Runs 0 to 1, higher is better. The published
  rule-of-thumb threshold for "this looks like a real interface" is **0.61**.
- **ipTM** — an older, broader interface-confidence number from the same
  family. Also 0 to 1.
- **Refold** — taking a designed sequence and asking a structure predictor
  that did not design it to predict the complex from scratch, then scoring
  that prediction.
- **scRMSD** (self-consistency RMSD) — how far, in Ångströms, the refolded
  backbone drifts from the shape the generator intended. Lower is better.
- **AUC** — one number summarising how well a score separates two groups. 0.5
  means the score is no better than a coin flip at telling them apart; 1.0
  means perfect separation.
- **Spearman correlation** — how well two rankings agree, from −1 (exactly
  reversed) through 0 (unrelated) to +1 (identical ordering).

---

## The choices, in one table

| # | Choice | Backed by | Confidence |
|---|---|---|---|
| 1 | Rank on `ipsae_min`, the stricter of two asymmetric directions | Organisers' own written definition; their published code reads a different quantity; identical ranking to their pipeline on 28 real designs (Spearman 1.0000) | Measured + read from source, **high** |
| 2 | A filter cascade in a fixed order, cheap checks first | The real funnel from the first end-to-end run; then every stage audited against 378 real laboratory outcomes, which changed three of the thresholds | Measured, **high**; the question of which filter is right is now answered rather than open (§9) |
| 3 | Cluster first, best per cluster — not the top N by score | How designs are actually chosen for laboratory testing (organisers' own terms and FAQ) | Read from primary sources, **high**; untested at scale |
| 4 | Two generation paths, honestly labelled as one proposer with two searches | Our own code; Mosaic's own reference pipeline; their agreement tested against score on the pilot's 219 designs and found to predict nothing | Read from source, **high**; the agreement result, measured, **high** |
| 5 | No third scoring model | Completed investigation; shared model ancestry; and now our own measurement that one scorer does separate real binders (§9) | Reasoned from measured inputs, **medium-high**; premise since changed twice, see §5 |
| 6 | No glycan-aware scoring | Completed investigation that traced the exact blocking mechanism and tested it | Read from source + measured, **high** |
| 7 | The headline score is close to a coin flip on real binders **in its raw published form** (AUC 0.512); recomputed from our own refold it separates the same population at AUROC 0.756, and has no ordering power inside its own survivors | Pre-registered independent benchmark, plus our own ground-truth run (§9) | Measured by others and by us, **high**; both figures reported, §7 and §9 |
| 8 | Sixteen defects found only by running on real hardware | The run records and the fixes | Measured, **high** |
| 9 | Report the ground-truth validation whatever it said, and tune only on a held-out split | 378 designs with real binding outcomes, scored and ranked by this pipeline: a 20-design shortlist holds 6 real binders against 2.84 expected, 2.11x, p=0.044, quoted from the half no threshold was fitted on | Measured, **high** for the arithmetic; the sample is 53 positives on one target |

Section 9 reports the ground-truth validation against laboratory-tested
designs. It was reserved and empty while the measurement ran; it has since
completed, and its result changed the filter defaults §2 describes.

---

## 1. Why we rank on the stricter of the two directions

### The decision

ipSAE is **asymmetric**: it can be computed in two directions, "align on the
binder and score the target" and "align on the target and score the binder",
and the two numbers differ. We rank on **`ipsae_min`, the lower of the two**.
A design has to look like a real interface from both directions, not just the
flattering one.

### Why that quantity and not the other

**It is the quantity the organisers' own documentation says it should be.**
Their published design-skills documentation states, in their words, that
`ipSAE_min` "is the minimum of the two asymmetric ipSAE directions
(binder→target and target→binder), not the average or max". The published
0.61 threshold is defined on that quantity, in the paper the organisers cite
for it. *Read from source, high confidence.*

**The standard scoring script does not print it.** The reference
implementation (`ipsae.py`, by the Dunbrack group) writes three rows per chain
pair: one for each direction, then a third labelled `max`. There is no `min`
row and no `min` anywhere in the script. In the script's own shipped example
the two directions are 0.448952 and 0.866498 — a spread of 0.42 on a 0-to-1
scale. Reading the `max` row where the `min` is meant passes designs the
filter should reject. This pipeline therefore derives the minimum from the two
directional rows (`pipeline/ipsae_parse.py`), and reports both directions and
the maximum alongside it, so nothing is hidden. *Read from source, high
confidence; recorded in `docs/TOOL_FACTS.md` §1.*

**The organisers' own published pipeline reads a quantity labelled `min` that
is not a minimum.** Their Nipah-round scoring notebook contains a helper that
builds a `"min"` entry by filtering the script's output to rows matching the
`max` row's own chain labels and then calling `.min()` on the result. The
script writes that `max` row with its two chain labels *swapped*, so exactly
one directional row matches, and `.min()` runs over a single row. The value
returned is always the direction whose first chain label comes first
alphabetically — never a comparison of the two. *Read from source, high
confidence, verified twice:*

- Their reader was transcribed and run over the reference repository's **own
  shipped example outputs**. Every `.min()` was taken over one row. It
  returned the wrong number on **2 of 3** chain pairs, overstating by
  +0.038879 and +0.008085.
- The same reader was run over a fixture built to the script's own output
  format, carrying this project's real numbers, in both chain conventions.

There is a cheap diagnostic signature for anyone who wants to check this
themselves: whenever the alphabetically-first direction is the larger one,
that helper's `min` and `max` columns print the **same number**.

**This is a finding, not an accusation, and the distinction matters.** The
defect is latent in their own setup and would be live in ours, for a reason
worth understanding. Which direction their helper returns depends on the
*chain letters*, not on which molecule is the binder. In their notebook the
target is chain A and the binder is chain B, so their helper happens to return
the target→binder direction — and on our 28 real scored designs, target→binder
is the lower of the two directions in 26 of 28 records, equal in one, and
higher in one. Their accident lands on the conservative side. This pipeline
labels the binder chain A, so the same code would return the *permissive*
direction for us. We do not use their reader; we compute the minimum by role,
not by letter, which makes our number invariant to the convention.

### What the choice costs us

The fear worth testing was that we handicap ourselves: that we report a
systematically lower number than a competitor running the organisers'
published code on an identical design. **Measured, on the 28 real scored
designs from the first end-to-end run, with both directions preserved in every
record:**

| Compared against | Spearman | Top-20 overlap | Top-5 | Designs passing 0.61 |
|---|---|---|---|---|
| Their published pipeline, as published, in their chain order | **1.0000** (and Kendall τ, a second rank-agreement measure, also 1.0000: 0 discordant pairs out of 377) | **20/20** | **5/5** | identical set, 8 of 28 |
| The printed `max` row | 0.9791 | 19/20 | 4/5 | 10 of 28 |

Against their pipeline as published, **the ordering is identical** and our
number equals theirs in 27 of 28 records. On the one exception ours is 0.0166
lower, and that design ranks 26th of 28 under both, so the gap changes
nothing. Against the printed `max`, our number is a median 0.074 lower, the
top five differs by one place, and two designs cross the 0.61 line in opposite
directions. Ranking on `max` is therefore materially more permissive — which
is the thing worth refusing.

**Confidence:** high for the code reading and the arithmetic. The sample is
one target, one run, 28 designs. The *mechanism* is exact and general; the
*magnitudes* are one sample.

### The two input differences, now measured rather than flagged

This section used to say that two inputs diverged from their published
pipeline and that neither had been measured. Both have been, on the same 28
real designs, by re-folding them and re-scoring the kept predicted-error
matrices — which is also why the matrices are kept now: re-scoring 28 designs
at a different cutoff costs $0.0009 on CPU where re-folding them costs about
$1.50 of H100 time. *Measured; the table and the mechanism are in
`docs/TOOL_FACTS.md` §1.*

- **PAE cutoff 10 against their 15 — nearly inert, and it can only raise a
  score.** Paired on identical matrices, 10 → 15 left 24 of 28 designs
  bit-identical, raised 4 and lowered none, moved the median by exactly
  0.000000, and reordered 1 of 378 ranked pairs. The four that moved all sit
  below ipSAE 0.09 — designs with no interface to speak of. The mechanism is
  in the script: the chain-pair ipSAE is a maximum over aligned residues, and
  for a residue that already sees every partner below PAE 10, widening to 15
  admits nothing. `dist_cutoff` is inert outright, 28 of 28 bit-identical.
  **The default is now 15, matching them.**
- **No target alignment against their precomputed one — this was the
  divergence that mattered.** With the alignment the median `ipsae_min` over
  those 28 designs goes **0.429 → 0.791** and **142 of 378** ranked pairs
  swap. This pipeline had been scoring roughly 0.29 low against any competitor
  running the published notebook, in the quantity the organisers average
  across a whole collection to rank an entrant. **The default now supplies a
  real alignment** (`targets/msa/pdl1_demo.a3m`, generated through the same
  ColabFold MMseqs2 route Boltz's own `--use_msa_server` takes), validated at
  load time against the target chain so an alignment of a different protein
  cannot be scored against silently.

**The alignment buys comparability, not accuracy, and the distinction is
measured rather than asserted.** Scored both ways, this repository's own
positive control — the real PD-1 ectodomain against five shuffles of it with
identical length and composition — moves together: the known binder rises
+0.793 and the shuffles rise by a mean of +0.553, so the margin between the
true positive and the best negative is **−0.066 without the alignment and
−0.066 with it**, and still the wrong sign in both. A shuffle outscores the
real binder either way. Nothing in this project may describe the alignment as
an improved prediction; it is adopted because the competition ranks on a
number that has to mean the same thing as theirs. *Measured, with its own
weakness stated in §7.*

**And one number to read all of the above against.** Boltz-2 is run
**unseeded** — `boltz predict` defaults to `--seed None` and this pipeline
passes no seed — so re-folding the same sequence with byte-identical settings
moves `ipsae_min` by up to **0.202** and reorders 24 of 378 ranked pairs. The
cutoff effect above is an order of magnitude below that floor; the alignment
effect is six times above it. Seeding would change scoring behaviour and was
deliberately left alone, but it is now documented with a figure instead of an
assumption. *Measured.*

Neither input affects *our own* ranking, because every design in a campaign is
scored the same way. Both affected whether our absolute numbers are comparable
to a competitor's, which is why they were named here rather than left out —
and why they were then measured.

**One consequence is not yet settled, and it is in §7's risk table.**
`filters.ipsae_min` was refitted (§9) on scores produced *before* this
change — at cutoff 10, with no alignment — so the shipped gate is calibrated
to a score population the current scorer no longer produces, which makes it
less selective than the benchmark measured. The fix is a re-measurement
rather than a guess, and it has not been made. *Reasoned from the two
measurements above; `docs/EXPLAINER.md` §3.7 states the mechanism.*


---

## 2. Why this filter cascade, in this order

### The decision

Designs pass through stages in a fixed order, and every stage records how many
candidates went in and how many came out, so the whole funnel is auditable
(`funnel.json` and `report.md` in each campaign's output):

```
generated              →  spec compliance  →  dedupe  →  sequence QC
                       →  self-consistency →  interface confidence
                       →  ipSAE threshold  →  diversity-aware selection
```

The order is **cheapest-in-information first**. Hard specification compliance
(one chain, ≤250 amino acids, 20 standard residues) costs nothing to check and
is non-negotiable, so it goes first. Sequence quality needs only the
amino-acid string, no GPU. Self-consistency and interface confidence need a
prediction, which costs GPU time. The published confidence threshold goes last
among the filters, because it is the one most worth examining in context, and
diversity-aware selection runs last of all because it is the only stage that
can trade score for spread.

Every threshold in that run was a published one, transcribed in
`docs/TOOL_FACTS.md` §4 from the organisers' own quality-control
documentation and the paper behind the 0.61 figure. None was tuned to make our
own output look better — and when one was eventually fitted, it was fitted on
a training half and quoted from a held-out half, which is the subject of §9.
*Read from source, high confidence.*

### What each stage actually removed

This is the real funnel from the first valid end-to-end run — 50 BoltzGen
designs plus 10 Mosaic designs requested, 28 candidates produced and all 28
scored with zero failures. *Measured.*

**Two labels belong on it, because the cascade and the scoring have both
changed since.** Three of its thresholds have been changed by the audit
against real laboratory outcomes below, so this table is the configuration
that caused that audit rather than the one that ships: `forbid_cysteine` is
now off, the `instability_index` gate is deleted, and `ipsae_min` is refit
from 0.61 to 0.0795 (§9). And these designs were scored at a PAE cutoff of 10
with the target folded on its own, where the shipped defaults now match the
organisers' 15 and a real target alignment (§1) — which on these same 28
designs moves the median `ipsae_min` from 0.429 to 0.791. So every absolute
score in this section is a record of that run at those settings, not a number
today's configuration would reproduce. The *shape* of what each stage removed
is the finding; the values are dated.

| Stage | In | Out | Dropped | What it tests |
|---|---|---|---|---|
| generated | 28 | 28 | 0 | — |
| spec compliance | 28 | 28 | 0 | single chain, ≤250 aa, 20 standard residues |
| dedupe | 28 | 28 | 0 | exact duplicate sequences |
| **sequence QC** | 28 | **13** | **15** | cysteines, hydrophobic runs, instability index, GRAVY, liability motifs |
| self-consistency | 13 | 9 | 4 | refold backbone RMSD < 2.0 Å |
| interface confidence | 9 | 8 | 1 | ipTM > 0.5 (see caveat below) |
| **ipSAE threshold** | 8 | **1** | **7** | `ipsae_min` > 0.61 |
| diversity selection | 1 | 1 | 0 | cluster, best per cluster, cap per cluster |

Four terms in that stage, defined once. A **hydrophobic run** is a stretch of
consecutive water-repelling residues; long runs make a protein clump together
instead of dissolving. The **instability index** is a published arithmetic
score, computed from which residue pairs appear in the sequence, that predicts
whether a protein survives in solution; below 40 is the conventional pass.
**GRAVY** is the sequence's average water-repulsion. A **liability motif** is
a short sequence pattern known to cause a chemical problem during manufacture
or storage — for example a site where a residue slowly chemically degrades.

The reasons sequence QC rejected 15 of 28, counted by kind: **9** hydrophobic
runs longer than 5 residues, **8** instability index at or above 40, **1**
cysteine present, **1** odd cysteine count. Only 2 of the 15 failed on more
than one count. Both main thresholds are the published ones: a run of 6 or
more hydrophobic residues is the standard aggregation-liability motif, and an
instability index below 40 is the standard expression gate. Cysteines were
excluded outright because an unpaired one forms unwanted bonds — a rule the
laboratory data has since contradicted, leaving only the part of it that the
evidence supports: an **even** cysteine count, which permits a properly paired
disulfide and still excludes the lone unpaired thiol the concern was actually
about (§9).

### The uncomfortable part, stated plainly

**The plain sequence-quality checks removed more candidates than any
confidence-based filter did** — 15, against 7 for the ipSAE threshold and 4
for self-consistency. On this run, the cheapest, least fashionable, no-GPU
stage was the heaviest.

**And the two kinds of filter disagreed strongly with each other.** We
measured this directly, by re-running this repository's own quality gate over
all 28 scored designs and cross-tabulating it against the 0.61 threshold:

|  | ipSAE > 0.61 | ipSAE ≤ 0.61 |
|---|---|---|
| **sequence QC pass** | **2** | 11 |
| **sequence QC fail** | **6** | 9 |

Six of the eight designs that cleared the published confidence threshold
**failed** sequence quality control. The correlation between the quality
verdict and the confidence score is **−0.38** (Spearman, quality verdict as
1/0 against `ipsae_min`, n=28) — not merely weak but *negative*. The mean
confidence rank of the designs quality control accepted is 17.8 out of 28;
for the ones it rejected, 11.7 (1 = best). On this sample, the designs that
looked best to the structure predictor looked worst to the developability
checks. *Measured.*

Concretely, the three top-scoring designs in the whole run were all rejected
on sequence grounds:

| ipSAE rank | `ipsae_min` | Generator | Sequence-QC verdict |
|---|---|---|---|
| 1 | 0.8748 | Mosaic | **fail** — hydrophobic run of 6 (limit 5) |
| 2 | 0.8224 | BoltzGen | **fail** — hydrophobic run of 7; instability index 43.2 |
| 3 | 0.7961 | BoltzGen | **fail** — hydrophobic run of 7 |
| 4 | 0.7657 | BoltzGen | pass — **the one design that survived the whole cascade** |
| 5 | 0.6586 | BoltzGen | fail — hydrophobic run of 6 |
| 6 | 0.6575 | BoltzGen | pass, then failed self-consistency (scRMSD 2.46 ≥ 2.0) |
| 7 | 0.6317 | BoltzGen | fail — hydrophobic run of 6 |
| 8 | 0.6107 | Mosaic | fail — instability index 69.8 |

### What we concluded from that, and how it was settled

At the time we did **not** conclude that the confidence score was wrong, or
that the quality filters were wrong — we could not, from one run on one
target. Two readings fitted the data equally well: either the structure
predictor was rewarding greasy, aggregation-prone sequences that would never
survive a laboratory (which is exactly what a hydrophobic-run filter exists to
catch), or the quality thresholds were too strict for de novo miniproteins and
were discarding real binders. *It was an open question, stated as open, and
§9 was built to adjudicate it.*

**It is now adjudicated, and the second reading was right about two of the
gates.** Measured against 378 designs with real binding outcomes, each rule
applied alone (§9, and the per-rule table in
[`../egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md)):

| Rule | Removes real binders | Removes non-binders | Ratio | Verdict |
|---|---|---|---|---|
| `forbid_cysteine` | 40 of 53 (75.5%) | 176 of 325 (54.2%) | **1.39x**, p=0.002 | removing binders faster — **off** |
| `instability_index < 40` | 37 of 53 (69.8%) | 148 of 325 (45.5%) | **1.53x**, p=0.001 | removing binders faster — **deleted** |
| `max_hydrophobic_run ≤ 5` | 11 of 53 (20.8%) | 81 of 325 (24.9%) | 0.83x | earns its place — **kept** |
| `require_even_cysteines` | 0 of 53 (0.0%) | 47 of 325 (14.5%) | 0.00x | removes only non-binders — **kept** |
| `gravy < 0.4` | 0 of 53 | 11 of 325 (3.4%) | 0.00x | near-inert: **kept, not claimed as a working filter** |
| `iptm > 0.50` | 9 of 53 (17.0%) | 148 of 325 (45.5%) | 0.37x | helpful — **kept at the published value** |
| `ipsae_min > 0.61` | 48 of 53 (90.6%) | 313 of 325 (96.3%) | 0.94x | no discrimination **at that cutoff** — refit to 0.0795 |

So the hydrophobic-run filter — the one this section suspected — is the one
that survived contact with the laboratory data, and the two gates nobody
suspected were the ones inverted. *Measured.* The `ipsae_min` row is about the
cutoff rather than the score: 0.61 sits so far up this score population's
distribution that it removes nearly everything, which is why the two rates are
almost equal, while the score itself separates at AUROC 0.756 (§9).

What we did **not** do, then or now, is loosen a threshold to make the output
list longer. One design out of 28 was an uncomfortable number to publish, and
publishing it was the point. Two of the three changes above are not fitted
numbers at all but rules the laboratory evidence contradicts; the third was
fitted on a training half and is quoted only from a held-out half; and a
fourth candidate change was fitted and deliberately not shipped (§9).

### Two honest caveats about the cascade as it ran

- **The interface-confidence stage tested only ipTM.** It is configured to
  test interface PAE as well, but nothing in this repository's scoring path
  ever populates that field or the binder-pLDDT field: both are absent from
  all 28 records, and from all 400 of the benchmark's records too, so their
  thresholds never bit and the benchmark could not even audit them.
  *Measured.* The campaign report used to claim the check anyway; the funnel
  now derives that stage's rationale from the values the records actually
  carry and says when half of it is not applied. The remaining fix — recording
  the input — belongs in the scoring stage, not in the threshold.
- **Self-consistency was tested only on BoltzGen designs.** All four drops
  were BoltzGen designs; none of the 8 Mosaic designs carries an scRMSD value
  at all. That is not a hole in the gate: Mosaic's generation path already
  filters on three backbone RMSDs against the same configured cutoff and
  simply does not return the failures, so those designs were gated upstream
  rather than skipped. But the number is measured upstream and dropped on the
  way in, so the cascade cannot re-check it or report it. *Read from source and
  measured.*

---

## 3. Why cluster first and keep the best per cluster, not the top N

### The decision

The final set is not the top N designs by score. Designs are grouped into
clusters of similar sequence (60% identity), the best member of each cluster
is taken first, and only then are remaining slots backfilled by score, subject
to a cap of 2 per cluster and 2 per **fold group**. A fold group catches the
case where two sequences differ enough to land in different clusters but fold
into the same shape: predicted structures scoring at or above a **TM-score**
of 0.5 are treated as one fold. (TM-score measures how well two 3D structures
superimpose, 0 to 1; 0.5 is the standard published cutoff for "same fold".) A
format quota — a guarantee that more than one binder shape survives — runs
last, because it is the only rule here that can force giving up score.
Every row records its `cluster_id`, `fold_cluster_id` and `selection_reason`,
so the selection is auditable rather than asserted. *Read from source
(`pipeline/diversity.py`), high confidence.*

### Why, in terms of how designs are actually chosen for a laboratory

This is not an aesthetic preference. It follows from how entries reach a
laboratory at all, which happens in **two separate steps** that are easy to
conflate:

**Step A — which designs get synthesised and tested.** For the open track,
every entrant's submissions for one target are **pooled together**, and
roughly **375 designs across all entrants combined** are selected to fill one
384-well test plate for that target. That selection is explicitly *not* a
ranking by a single in-silico score: the organisers' own FAQ says it is made
on predicted design quality, novelty, **and method novelty**. An entrant is
capped at **20 designs per target** on this track. *Read from the organisers'
own terms and challenge pages, high confidence.*

**Step B — the marks**, against the four criteria at the top of this document.

Three consequences follow, and they all point the same way:

1. **Twenty variants of one binding mode is a weaker submission than twenty
   spanning distinct modes.** The gate that decides whether anything reaches a
   laboratory explicitly rewards novelty and diversity, so a set that collapses
   onto one family is penalised exactly where it costs most.
2. **The top of the list matters far more than the length of the list.** With
   ~375 shared slots and a cap of 20, there is no guarantee that even one of an
   entrant's designs lands a well. A longer shortlist buys nothing.
3. **A single score is not destiny.** The earlier round's winning entry sat
   between 322nd and 623rd on the organisers' own leaderboard before being
   chosen (*medium confidence*, first-party claim). Putting every design in
   one binding mode is the one way to fail that a spread set cannot fail.

Generative models produce families of near-identical sequences, so a straight
top-N cut genuinely does return one idea many times. The cluster-first rule is
the cheapest defence against that, and the fold-group cap exists so the rule
cannot be beaten by mutating around the sequence threshold.

The submitted CSV re-runs **the same** selection at the competition's cap of 20
rather than taking a score-sorted prefix of the larger set, so the rows
actually submitted carry the same spread guarantee the full set does, instead
of inheriting whatever spread a prefix happens to have. *Read from source.*

### What this costs, stated plainly

Diversity costs score, and we should say so before anyone points it out. In
the Nipah round the organisers ranked *collections* by their **mean** ipSAE,
so one deliberately-included weaker member lowers the number they rank on.
This is a trade we make on purpose: expected value across distinct binding
modes, against the mean of one family. The **operating point** — how much
mean to give up — is a judgement, *reasoned*, and reversible by configuration
if a future round's rules make the mean decisive.

**What the trade costs is no longer a judgement, because the pilot measured
it.** Over its 219 scored designs the selection gives up about **0.019** of
collection mean per additional distinct sequence family and about **0.141**
per additional distinct **fold** — roughly seven times more. Read plainly,
that says sequence clustering is cheap because it is barely buying anything:
near-identical ideas slip into separate sequence clusters, and fold-level
grouping is what actually pays for a spread set.

**And the same finding from the other end, which is the stronger version of
this section's whole argument.** Clustering the pilot's 219 scored designs by
predicted fold:

| Over the pilot's 219 scored designs | Distinct structural folds |
|---|---:|
| the whole scored pool | **22** |
| **the top 20 by score** | **1** |

A score-ordered cut did not merely reduce structural variety on that run; it
collapsed it completely, from 22 shapes to one. That is this section's claim
stated as a measurement rather than as an argument about how generative
models behave. *Measured, with two limits: it is one campaign on the demo
target, and it is measured over the 219 **scored** designs rather than the 10
that survived the cascade.* All three figures come from the pilot's own run
records, which are preserved with the run rather than committed here — the
219 scored records are (`cross_generator/data/pilot_records.jsonl`), the
24 MB of predicted structures the fold clustering reads are not, so a
checkout cannot recompute them.

Scale no longer follows the same logic, because it stopped being a judgement.
The organisers' own suggested workflow talks about a few hundred candidates
and BoltzGen's library default is 10,000, but the number that actually sets
campaign size is the cascade's survival rate -- and the pilot measured it:
**219 candidates in, 10 out, 4.57%**. The budget is now arithmetic over that
measurement, `ceil(20 shortlist x 1.5 headroom / 0.046) = 653`, rounded up to
**660 candidates** so every path and format share is an exact integer. It
lands in the organisers' "few hundred" band because the measurement put it
there, not because the band was the argument.

The headroom factor is the one choice left in it, and it is not padding: the
survivor count is a binomial draw, so at the bare expectation of 435
candidates the standard deviation is 4.3 survivors and about half of all runs
would finish under the 20-design cap. 1.5 puts 20 roughly two standard
deviations below the expectation. *Measured (the rate) plus one reasoned
factor (the headroom); the arithmetic is in `pipeline/config.py` and the
inputs are four lines of the campaign YAML.*

What this buys operationally: a retuned cascade raises the survival rate, and
`budget.survival_rate` is the single line that has to change for the whole
budget to fall with it. `make validate` prints the rate a campaign's budget
assumed, so a run on a stale measurement is visible before the GPU bill.

### Where this is untested

On the run described in §2 this stage did nothing: one design arrived and one
left. The pilot is where it did real work — 10 designs selected from 219
scored, in 7 sequence clusters — and that 10 is the pre-audit cascade's
count, measured before the threshold changes in §9, which should raise it.
Its behaviour at the full generated size is still covered by unit tests
rather than by a campaign. *Honest limit.*

**The budget has not been executed at the size it specifies.** No campaign has
been run at 660 candidates. What has been run is the pilot: 219 candidates
across both generation paths, scored and selected, 10 through the full
cascade, $22.29 measured. The sharded, detached dispatch is therefore proven
at 219 but not at 660; what exists for 660 is a validated and costed plan — 10
shards of 55–66 designs, 10 at a time, none waiting, 12–37 minutes of
wall-clock and $7–22 of generation GPU depending on which of our own two
recorded throughput figures it is calibrated against (they differ by 3.5×).
So the budget is a defensible number, not a proven one, and the figure that
would settle it is the first real campaign's own survival rate. *Honest
limit.*

**And the rate it assumes is already behind the code.** The 0.046 above is the
pilot's, measured before the filter retune that moved the held-out shortlist
from zero real binders to six. That retune should push the survival rate up
and the budget down. The post-retune rate has not been measured, so the
configuration deliberately still carries the pre-retune one: it
over-provisions rather than under-provisions, and `make validate` prints which
rate any given run assumed. *Honest limit, with the correction being a
one-line edit.*

One mechanical caveat on the rate itself, since it is the number everything
rests on. 4.57% is survivors per **candidate**, and a candidate is a design
that BoltzGen's own ranked-set cut kept — read from source: the campaign's
`candidates.jsonl` is built from `ranked_index.json`. So the cascade's
survival rate is measured over a pool the generator had already ranked and
truncated, not over everything it generated. That cut used to default to
`n_final`, which sizes the *submitted* set rather than the candidate pool; it
is now the format's full design count, so the budget and the pool are the same
quantity and the next measurement of the rate will be over an untruncated
pool. *Read from source.*

---

## 4. Why these two generators, and the exposure we carry

### The decision, and the thing to say first

The pipeline runs two generation paths, **BoltzGen** and **Mosaic**. Here is
the part to state before anyone else notices it:

> **They share a proposer.** Mosaic's generation path *is* BoltzGen — our
> Mosaic app imports BoltzGen's own diffusion components and mirrors Mosaic's
> own reference pipeline, which builds its backbones with BoltzGen. When the
> two paths agree, that is **cross-method consistency under different
> selection pressures**, not independent corroboration.

*Read from source (our `modal/app_mosaic.py` and Mosaic's own reference
pipeline), high confidence.* Any claim that two independent models agreed
would be false, and a reviewer who reads the imports would find it in a
minute. We keep both paths anyway, for reasons below, but we describe them as
one proposer with two searches.

### What genuinely differs between the two paths

The proposer is shared; what happens after it is not. *Read from source.*

Two terms first. **Diffusion** is the generation method that starts from noise
and repeatedly denoises it into a plausible 3D backbone — the chain's
physical shape, without its amino-acid identities decided yet. **Inverse
folding** is the complementary step: given a backbone, choose an amino-acid
sequence likely to fold into it. SolubleMPNN is one such model, tuned towards
sequences that dissolve rather than aggregate.

| | BoltzGen path | Mosaic path |
|---|---|---|
| Backbone proposal | BoltzGen diffusion | BoltzGen diffusion (same components) |
| Sequence assignment | BoltzGen's own inverse folding | SolubleMPNN inverse folding, with cysteine strongly biased out |
| Selection pressure | its own filter: Boltz-2 interface confidence, two physical contact counts (hydrogen bonds, salt bridges) and buried surface area | best-of-5 refolds ranked by a Boltz-2 loss, then three backbone-RMSD filters |
| Extra search | none | **gradient refinement directly against a differentiable ipSAE** — the one genuinely different search in the pipeline |
| Weights | BoltzGen's released checkpoint | BoltzGen's **reinforcement-learning post-trained** checkpoint, by default |

The gradient-refinement step is the real methodological difference: instead of
proposing many candidates and filtering, it optimises a candidate against a
differentiable interface score — one whose gradient can be followed, so the
sequence is nudged towards a better score rather than drawn and tested. That
is a different kind of search, and it is the honest basis for calling the two
paths complementary. Precision matters here: the run measured in §2 used
Mosaic's plain generation mode, so the refinement path was configured but not
exercised in any measured result yet. *Read from source; the design ids in
that run name the generate path.*

### The exposures we carry, named

**1. The scorer is held out from *designing*, but not from *selecting*.**
Every candidate is re-folded and scored by Boltz-2, a model that did not write
the sequence. That part is true and worth having. But BoltzGen's internal
filter ranks its own output on Boltz-2-derived numbers, and Mosaic's ranking
and our gradient refinement use Boltz-2 explicitly. So candidates arrive
having already been selected to make Boltz-2 confident. "The scorer never
designed this sequence" is accurate. "The scorer has never seen anything like
this sequence" is not. *Read from source, high confidence.* This is the single
most important caveat on every ipSAE number this pipeline reports.

**2. The two-predictor consensus column currently has one input.** The design
was: rank on `ipsae_consensus = min(our ipSAE, BoltzGen's ESMFold2 ipSAE)`, so
that a design scoring well on only one predictor — the likely sign of a
sequence that games that predictor — is penalised. **The installed BoltzGen
(0.3.2) has no ESMFold2 at all.** A case-insensitive search for "esm" across
its entire source returns zero hits; there is no such step in its pipeline;
its folding checkpoint is Boltz-2. *Read from source, high confidence.* The
consequence, measured: `esmfold2_ipsae_min` is present in **0 of 28** records,
so `ipsae_consensus` reduced to plain `ipsae_min` in every single one, and
`ipsae_disagreement` is empty. The mechanism is correctly implemented; one of
its two inputs does not exist. This was discovered by running the software
after it had survived a documentation read, and `docs/TOOL_FACTS.md` now
records the old claim struck through rather than quietly deleted.

**3. Mosaic's default weights were shaped by a predictor outside our
scoring.** The post-trained checkpoint our Mosaic path loads by default was
produced by reinforcement-learning fine-tuning whose reward was built on
**Protenix**, a different structure predictor. So Mosaic-origin designs carry
optimisation pressure on a model we never score with — and Protenix shares the
same architectural ancestry as Boltz-2, so that pressure is not cleanly
independent of the predictor we *do* score with. *Read from source, high
confidence on the substance; the link from the published training write-up to
that exact checkpoint file is one inferential hop, not a literal sentence —
medium-high.* The decision on record is to keep those weights and document the
exposure here, because Protenix is not in our scoring at all, and switching to
the un-tuned checkpoint would trade real design quality for cleanliness
against a predictor we never consult.

**4. Generation is not bit-reproducible.** BoltzGen's command line has no seed
flag; only its filtering stage is seedable. Runs cannot be replayed exactly,
so we record design counts, sequences and hashes instead of expecting replay.
*Read from source.*

### Does their agreement predict a better design?

Everything above says what the two paths' agreement is *not*. It leaves open
whether the agreement is useful anyway, which is the form the question
normally takes in practice: a widely used heuristic says that a design two
methods both arrive at is the safer bet, so promote it. The pilot scored 219
candidates across both paths, so we measured it. **The answer is no**, and the
rest of this subsection is the measurement, because a negative result about a
heuristic this common is worth more than a hedge.

**What "convergent" means here.** Per design, convergence is its *cross-path
nearest-neighbour similarity*: the highest similarity between that design and
any design the other path produced. Per design, because that is how the
heuristic is applied — promote *this* candidate — and nearest neighbour rather
than set overlap for the same reason. Similarity is measured twice, with the
two measures `pipeline/diversity.py` already uses when selecting, not with
anything invented for this question: **sequence identity** (global BLOSUM62
alignment, normalised by the shorter sequence) and **structural TM-score**
between the two refolded binder chains. Where a cut-off is needed it is the
pipeline's own — 0.60 identity is what selection already calls one family, 0.5
TM-score is the conventional same-fold line — and the continuous correlation
is the primary statistic precisely because a threshold is a knob that can be
turned until a result appears.

**One thing has to be controlled for, and it is large.** The pool is five
(path, format) cells, and they are not alike: median `ipsae_min` runs from
0.180 (the BoltzGen path's 50 nanobody-format designs, 26–39 aa) to 0.549 (the
Mosaic path's 40 nanobodies, 116 aa). Cross-path similarity differs by cell
too. That is enough on its own to produce a pool-wide correlation that no cell
contains, so every statistic below is reported both pooled and *within* cell,
and the gap between them is most of the finding.

```
Cross-path convergence vs. ipsae_min:
Spearman rho, 95% CI, 219 scored pilot designs (one proposer, two searches)

  by sequence identity
                             -1.0                 0.0                +1.0
                               |-------------------|-------------------|
  pooled, all 219                                  |  [-#-]              +0.250
    boltzgen/nanobody (n=50)              [----#-----]                   -0.176
    boltzgen/peptide (n=50)                        |[-----#----]         +0.345
    mosaic/miniprotein (n=40)                 [------#-----]             +0.080
    mosaic/nanobody (n=40)                 [-----#------]                -0.080
    mosaic/peptide (n=39)               [-----#------]                   -0.239
  stratified, within cell                       [--#--]                  -0.004
                               |-------------------|-------------------|

  by structural tm score
                             -1.0                 0.0                +1.0
                               |-------------------|-------------------|
  pooled, all 219                                  |     [-#-]           +0.398
    boltzgen/nanobody (n=50)             [----#-----]                    -0.235
    boltzgen/peptide (n=50)                      [-----#----]            +0.187
    mosaic/miniprotein (n=40)               [------#-----]               -0.015
    mosaic/nanobody (n=40)                         |   [----#---]        +0.446
    mosaic/peptide (n=39)              [-----#-----]                     -0.321
  stratified, within cell                        [-#--]                  +0.014
                               |-------------------|-------------------|
```

Each row is one Spearman correlation between a design's cross-path similarity
and its `ipsae_min`, `#` the estimate and `[--]` a 95% bootstrap interval. The
top row of each panel is the whole pool; the five indented rows are the cells;
the bottom row is the pooled-within-cell estimate.

| | pooled, all 219 | within cell |
|---|---|---|
| by sequence identity | ρ = **+0.250** [+0.126, +0.367] | ρ = **−0.004** [−0.134, +0.135], p = 0.95 |
| by structural TM-score | ρ = **+0.398** [+0.288, +0.507] | ρ = **+0.014** [−0.120, +0.138], p = 0.84 |

The thresholded version says the same thing. At ≥ 0.60 identity, 106 of the
219 designs have a counterpart in the other path and 113 do not; their median
scores are 0.434 and 0.302, and a convergent design outscores a
non-convergent one 63% of the time (AUC 0.630 [0.556, 0.702]). Within cells
that separation is 0.534 [0.445, 0.624], p = 0.22 — over the 169 designs in
the four cells that contain both kinds, the fifth having no convergent design
at all. *Measured.*

**The pooled correlation is not even surprising.** Shuffle the scores *within*
each cell — which destroys any within-cell association and keeps the cells
exactly as they are — and a pooled ρ at least as large as +0.250 comes back
56% of the time (20 000 permutations). The pool-wide number is a description
of how the cells differ, not of anything a design's convergence tells us.

**Three checks that the null is not an artifact of our own choices**, all in
`cross_generator/results.json`:

- *The control.* Nearest neighbour **inside** a design's own path predicts
  score no better: within-cell ρ = −0.018 (sequence), −0.093 (structure). So
  this is not a crowding effect that cross-path matching happens to miss.
- *Other outcome scores.* Against `iptm` and `pdockq` instead of `ipsae_min`,
  within-cell ρ stays between −0.102 and −0.002. The null is not a property
  of the one quantity we rank on.
- *Stricter matching.* Requiring the counterpart to carry the same format
  label (179 designs; the Mosaic path's miniproteins have no BoltzGen
  counterpart) gives ρ = −0.065 and −0.045.

**Where the two definitions agree, and what that costs them.** They do not
contradict each other: all 106 sequence-convergent designs are also
structurally convergent, 72 more are structurally convergent without being
sequence-convergent, and 41 are neither. But the structural criterion barely
discriminates — at the conventional 0.5 TM line, 178 of 219 designs have a
same-fold counterpart in the other path and four of the five cells are
*entirely* convergent, which is about what one proposer under two selection
pressures should look like. Two of the ten cell-level correlations have
intervals excluding zero, in opposite directions (+0.446 for the Mosaic
nanobodies structurally, −0.321 for the Mosaic peptides); with ten unadjusted
tests over cells of about 40 designs that is what chance produces, and neither
survives switching the definition.

**What this licenses, and what it does not.**

1. **The shared proposer still governs.** This is a null result under
   cross-method consistency, which is the weaker test; it says nothing about
   what two genuinely independent proposers would do, and nothing here can be
   read as evidence that our two paths are independent. It does mean the
   heuristic cannot be used to *recover* the strength we do not have.
2. **The outcome is a confidence score, not a binder.** The score separates
   real binders from non-binders in the large (AUROC 0.756, §9) and has no
   ordering power inside the designs that clear its own threshold, so a null
   against the score is a null about the score. Convergence could still track
   something the score cannot see.
3. **One run, one target, 219 designs.** The interval rules out anything
   stronger than |ρ| ≈ 0.14 within a cell; it does not rule out a weak effect,
   and it is a single campaign on the demo target.
4. **The refinement search did not run.** Every record here is `mosaic` or
   `boltzgen` generation, so this measures agreement between two searches, not
   agreement involving the gradient-refined path.

**What we do with it.** Nothing in selection changes, which is the point: no
promotion rule for cross-path agreement goes in, and the diversity pass keeps
treating a near-duplicate from the other path as a duplicate to be capped
rather than as corroboration to be rewarded. *Measured;
`cross_generator/README.md` has the script, the per-design table and every
number, including those not quoted here.*

### Why keep both paths

Cost is low, diversity is explicitly marked, and the explore-then-exploit
story — generate widely with one search, refine a slice with a genuinely
different one — is worth having. What we do not claim is that their agreement
is evidence of correctness; measured on the pilot's 219 designs, it does not
even predict a better score (above). Diversity of *opinion* would have to come
from the scoring side, and today the scoring side has one opinion (§5).

---

## 5. Why no third scoring model

### The decision

A completed investigation asked whether to add a genuinely held-out third
structure predictor to the scoring step, and recommended **not** adding one
for the sake of a cleaner consensus number. That recommendation stands, with
one honest amendment below.

### The reasoning, with its sources

Three candidates were examined, all already wrapped inside Mosaic and
therefore cheap to reach: **Protenix**, **OpenFold3** and **AlphaFold2**.
*Read from source for each.*

- **Protenix is not clean** for Mosaic-origin designs: it was the reward model
  for the reinforcement-learning fine-tuning of the very weights our Mosaic
  path loads (§4, exposure 3). Scoring those designs with Protenix would
  partly measure the generator agreeing with its own training signal. It *is*
  clean for standalone-BoltzGen designs — an exhaustive search of BoltzGen's
  source for "protenix" returns zero hits.
- **OpenFold3 is the cleanest** candidate: no primary source we could read
  shows either generator training or selecting against it, its code and
  weights are permissively licensed, and its output format is the closest
  native fit to the scoring script. Its costs are a documented **32 GB** of
  video memory minimum and an unverified per-design latency (its weights
  repository is gated). *Medium-high confidence on cleanliness: absence of
  evidence across every source we could read is strong but is not proof.*
- **AlphaFold2 is clean**, modestly priced, but predicts 25 structures per
  target by default in the mode we would need unless explicitly capped — a
  silent 25× cost multiplier — and the scoring script's AlphaFold2 reader was
  written against ColabFold's output format, not DeepMind's own.

The decisive argument is not cost, though. It is that **a third score is
another member of the same family of measurement**: "does a structure-confidence
model feel sure about this interface". That family has been measured against
reality and found to be at chance (§7). If the family is chance-level, then
having two or three of its members agree measures **consistency, not
correctness**. Worse, the agreement is partly manufactured: Boltz-2, BoltzGen,
Protenix, OpenFold3 and AlphaFold2 all descend from the same
AlphaFold2/AlphaFold3 lineage of ideas — BoltzGen's own code started from a
third-party AlphaFold3 reimplementation. Models that share ancestry can share
blind spots. Three siblings agreeing confidently is weaker evidence than three
independent methods agreeing. *Reasoned from measured and source-read inputs,
medium-high.*

### The strongest argument against our own decision

Stated because a judge will think of it. The rubric rewards showing *how the
team filtered* and the rigour of the evidence, not an accuracy figure a
reviewer cannot independently check. A visible, honestly-reported third fold is
a legible signal of diligence in a way "we took the minimum of two scores" is
not, and the incremental GPU cost is small next to what generation already
spends. If the audience is a human reviewer reading a rubric rather than a
statistician auditing AUCs, the case for adding one is stronger than the
accuracy argument allows. We judged accuracy-honesty the better side of that
trade, and we are naming the other side rather than hiding it.

### The honest amendment

That decision was taken when the project believed it already had **two**
scorers. It has since been established that it has **one** (§4, exposure 2),
which reopened the question — and the test that was going to settle it was
stated in advance: if one scorer already enriches real binders, a second is
polish; if it does not, more of the same will not rescue it.

**It has been settled by the first half of that test.** One scorer does
enrich real binders: AUROC 0.756 over 378 laboratory-tested designs, and 6 of
20 on a held-out shortlist against 2.84 expected (§9). So a second scorer is
polish, and the decision not to add one stands on its own evidence rather
than on an argument about measurement families. What §9 also showed is where
a second scorer would **not** help: the ranking's remaining loss is inside
the survivor pool, where the score has no ordering power left at all (AUROC
0.482), and another member of the same measurement family is not obviously
the thing that fixes that. Two commitments stand either way:

- If a scorer is added, **aggregate by rank, not by raw value.** Different
  models produce different scales, so taking a raw minimum punishes the
  stingiest model rather than the weakest design. The requirement should be
  "ranks well under every scorer".
- The "minimum of two predictors" argument will not be presented as
  implemented until it has two predictors.

---

## 6. What we deliberately did not build, and why

### Glycan-aware scoring

A **glycan** is a branched sugar chain attached to a protein's surface, very
common on the cell-surface and viral proteins this kind of competition draws
targets from. A glycan sitting on or beside the chosen site changes the real
surface a binder would meet.

**The decision: do not build glycan-aware scoring now.** The reasoning, from a
completed investigation that read the relevant source end to end and ran one
isolated test:

- **The generators are not the blocker.** Both BoltzGen's and Boltz-2's input
  schemas already accept a sugar as a chemical entity with covalent bonds to
  the protein, and neither restricts that by protocol. The narrower
  restriction is *ours*: this pipeline's own spec whitelist allows only protein
  and file entities. Lifting it would be a local change. *Read from source,
  high confidence.*
- **The scoring step is the blocker, and the mechanism is exact.** Structures
  are passed between these tools as mmCIF files — a standard text format where
  each atom is one row of labelled fields. Boltz-2 writes every sugar atom as
  a *non-polymer* atom, and by mmCIF convention a non-polymer atom has no
  position in a protein chain, so that field is written as a null `.`. This was
  confirmed empirically, by driving the same structure-writing libraries
  Boltz-2 calls. The scoring script returns nothing for any atom whose chain
  position is `.`, at the very first parsing step, before any geometry runs. So
  the sugar never becomes a scoreable chain and no binder-to-sugar row is ever
  computed. The script even contains a clause that looks written to recognise a
  sugar ring — and it is unreachable for Boltz-2 output. *Read from source plus
  one measured test, high confidence.* The score is blind to the sugar, not
  wrong about it.
- **There is a cheaper correct answer than patching the scoring script.**
  Boltz-2 computes its own interface confidence over *every* chain pair,
  including non-polymer ones, and that number already sits unused in a file the
  scorer loads on every call. If a glycan ever sits on a chosen site, the right
  move is to switch the scoring stage to the richer input format so the sugar
  is present, and report that number for the binder-sugar pair as a
  **separate, clearly-labelled diagnostic**. It must never be blended into
  `ipsae_min`: it has a different definition, a different calibration, and no
  established relationship to the 0.61 threshold. Patching the scoring script
  instead would mean maintaining a hand-applied diff against a flat,
  thousand-line, actively-maintained third-party script with no seam to hook
  into. *Reasoned from source reading, high confidence on the mechanism.
  Whether that number is well calibrated for a sugar interface specifically is
  unverified, and is not claimed.*
- **"Just aim away from the sugar" is not a safe default.** Glycosylation
  sites sit on solvent-exposed loops almost by construction — a big branched
  sugar cannot be buried — which is exactly where a binder campaign aims. Some
  viral and cell-surface proteins position glycans *over* conserved sites
  deliberately, as a shield. Whether the glycan is clear of the intended site
  is a per-target empirical question. *Reasoned, medium-high.*

What already exists, so this is not a silent gap: the validator detects
glycosylation sequence motifs on the target, recognises common sugar residues
when a supplied structure contains them, reports everything it discarded from a
structure file, and warns when a chosen hotspot sits next to discarded
material; and every designed binder sequence is checked for its own
glycosylation liability. *Read from source.*

**The strongest argument against this decision:** if the evidence a reviewer
compares is a single ipSAE number per design, then shipping two classes of
design — ordinary ones with a real `ipsae_min` and glycan-adjacent ones with
only a differently-calibrated diagnostic — makes the comparison incoherent for
exactly the design nearest the hard part of the target. If that is
unacceptable, the honest options shrink to choosing sites that provably avoid
the glycan, or paying the real maintenance cost of patching the scoring script.

### Other things we chose not to build

- **scFv format.** A single-chain antibody fragment is an allowed submission
  format, but a repository-wide search of both upstream generators found zero
  support for it or for the linker construct it needs. Building one anyway
  would mean inventing an unvalidated construct, so the pipeline refuses the
  format outright rather than producing something that is not actually an scFv.
  Nanobody covers the single-chain-antibody case with real tool support.
  *Read from source.*
- **Fab format.** Supported upstream, unused here. The competition counts a Fab
  as one design, so the earlier reason for excluding it no longer holds; it is
  recorded as available work, not as a claim.
- **Structural clustering by Foldseek.** We use a TM-score pass over predicted
  structures instead, and report plainly when fold diversity could not be
  computed rather than guessing.
- **A third scoring model** — §5.

---

## 7. What could fail

### The headline risk, with the numbers

**In its raw published form the score this pipeline ranks on is close to a
coin flip on real binders; measured through our own path on the same designs
it is well above chance; and the honest position needs both numbers.** An
independent, pre-registered benchmark took 378 AI-designed binders against
EGFR that were actually synthesised and tested in a laboratory, and compared
their ipSAE scores against whether they really bound. **ipSAE's AUC was
0.512** — where 0.5 is what a coin flip gets and 1.0 is a perfect predictor.
*Measured by others, high confidence (`binder-bench`); it tested the raw
score, not a cascade.*

We then scored those same 378 designs through this pipeline's own Boltz-2
refold and `ipsae_min`. **It separates the real binders from the non-binders
at AUROC 0.756, 95% bootstrap CI 0.689–0.819** — an interval that clears
chance (§9). *Measured by us.* We have not reproduced the 0.512 ourselves and
do not dispute it: it tested the raw measure where ours is recomputed from
our own refold, it was read by our own parser, and 53 positives sit on both
sides of the comparison. So the risk stated here is smaller than it was when
this section was written, and it is not gone. Three things follow, and none
of them is "so the score is fine":


1. **A ranked list from this pipeline is a prioritisation, not a prediction.**
   Row 1 is the design the available evidence likes best among the ones
   generated. It is not a design known, or even strongly expected, to bind.
2. **A high score is not reassurance, and the full run confirmed it.** A
   known, laboratory-confirmed strong EGFR binder scored **0.642** on this
   pipeline's own scoring function — just above the then-current 0.61
   threshold — while our best smoke-test design scored **0.875**. *Measured on
   a 10-design pilot; the scoring function was run from a scoped copy, because
   the shared container was unbuildable at that moment (§8, defect 1).* The
   full 378-design run bears the pattern out rather than correcting it: of the
   53 designs that really bound, only **5** clear 0.61 at all, and so do 12 of
   the 325 that did not. A design outscoring a molecule that demonstrably
   works is a warning about predictor-pleasing sequences, not a success — and
   our own positive control makes the same point harder, in §7's own
   sub-section below: a shuffle of a real binder outscores the real binder.
   *Measured.*
3. **This is why the pipeline is a cascade and not a sort.** The same
   quality-control documentation that gives us the 0.61 threshold reports
   higher AUCs for other signals — roughly 0.64 for ipTM, 0.65 for interface
   PAE, 0.72 for a language-model sequence score, and 0.75+ for a composite.
   *Those figures are reported in the organisers' own documentation and are not
   independently reproduced here — medium confidence.* Filtering on several
   independent kinds of evidence is a hedge against the weakness of any one of
   them; it is not a cure.

**What we built in response, and what it returned.** Rather than argue about
the proxy, we built an independent validation against real laboratory
outcomes: score every design in a published dataset where the binding answer
is already known, then ask how many real binders our *whole* ranking puts in
its top 20 compared with picking 20 at random. Its design rules were fixed
before the result existed: report it whatever it says, measure the cascade in
pieces so we learn *which* part carries signal, and tune nothing except on a
held-out split with results quoted from the held-out part only. **It is
complete, and §9 is the result**: held out, a 20-design shortlist holds 6 real
binders against the 2.84 a blind draw gives — 2.11x, p=0.044 — where the
cascade as it was previously configured selected nothing at all. 53 positives
is a small sample and 2.11x is a modest multiple; it is the honest size of
the effect.

### The positive control ran, and it did not separate

A second, much cheaper calibration puts the target's own natural binding
partner — the real PD-1 ectodomain, read off the solved PD-1/PD-L1
co-crystal — and five shuffled versions of it through the unmodified scoring
path. Shuffling holds length and amino-acid composition exactly constant while
destroying the order a fold depends on, so a separation could not have been
explained by either, and nothing in the harness adjusts a threshold in
response to the answer. It answers one narrow question: does this scoring
distinguish a known real binder from an arbitrary sequence at all?

**It has been run, both with and without the target alignment, and the answer
is no.** *Measured; the table is in `docs/TOOL_FACTS.md` §1.*

| | true positive | negatives (mean) | negatives (max) | margin, TP − best negative |
|---|---|---|---|---|
| no target alignment | 0.030386 | 0.042314 | 0.096394 | **−0.066008** |
| with target alignment | 0.822960 | 0.594860 | 0.889083 | **−0.066123** |

A shuffle outscores the real binder in both conditions. The alignment lifts
everything together — the known binder by +0.793, the shuffles by a mean of
+0.553 — so the margin is unchanged and still the wrong sign, which is the
measurement behind §1's claim that the alignment buys comparability and not
accuracy. Against the cascade's refitted `ipsae_min` of 0.0795 the alignment
admits all six controls; without it the real binder is rejected and two
shuffles are admitted. Neither setting discriminates here.

**How much weight this can bear, in both directions.** It is one true positive
and five negatives on one target, and a 0.066 margin sits well inside the
±0.202 re-fold noise floor (§1), so the margin's agreement to three decimal
places between the two conditions is coincidence rather than precision. The
control's "binder" is also a natural immunoglobulin domain that would itself
benefit from an alignment it is not given. So this is not a refutation of the
AUROC 0.756 in §9, which is measured on 378 real outcomes and is the better
instrument. What it is: a floor check this pipeline does not pass, found and
published by us, and a standing reason to read every absolute ipSAE value in
this document as a prioritisation rather than a verdict. It is reported
because the cheapest check anyone would think to run is the one it is least
defensible to omit.


### The other named risks

| Risk | Status |
|---|---|
| Our absolute numbers were not comparable to a competitor's: we scored at a PAE cutoff of 10 where the organisers' published pipeline uses 15, and folded the target with no alignment where they supply one | **Measured and closed** (§1). The cutoff is immaterial (1 ranked pair in 378); the alignment moved median `ipsae_min` 0.429 → 0.791 and reordered 142 of 378. Both are now configuration, defaulting to theirs, and the alignment buys comparability rather than accuracy. |
| The refitted `ipsae_min` gate was fitted on scores from the *old* scoring configuration (cutoff 10, no alignment), which the scorer no longer produces | **Open**, and named in §1 and §9. It makes the gate less selective than the benchmark measured, and re-fitting it needs the benchmark re-scored. |
| Scoring is unseeded, so the same sequence re-folds to a different number: up to ±0.202, reordering 24 of 378 ranked pairs | **Measured** (§1). Every per-design comparison here should be read against that floor. |
| Our own positive control does not separate a real binder from shuffles of itself | **Measured** (§7). One positive, five negatives, one target, a margin inside the noise floor — and the wrong sign in both scoring configurations; the 378-design benchmark is the better instrument and points the other way. |
| The score has no ordering power inside the designs that clear its own threshold (AUROC 0.482), and our selection step is now the largest loss in the pipeline | **Measured** (§9). Reported, not acted on: retuning selection needs its own train/held-out discipline. |
| The validation is one published dataset on one target (EGFR), with 53 positives | **Known limit** (§9). The discipline is general; the magnitude is one sample. |
| Measured campaign evidence is two runs on one demo target — 28 designs and 219 | **Known limit.** The mechanisms are general; the magnitudes are two samples on a stand-in target. |
| Two configured filter criteria (interface PAE, binder pLDDT) are never populated, so they never bite | **Measured** (§2, §9). Inert on every real run and unauditable even on the 400-design benchmark; the funnel now says so per run, and recording the input is a scoring-stage fix. |
| `ipsae_consensus` has one input, so the min-of-two-predictors argument is not yet implemented in substance | **Measured** (§4). |
| Mosaic's default weights carry optimisation pressure on a predictor we never score with | **Read from source** (§4). Accepted deliberately. |
| The scorer is held out from design but not from selection | **Read from source** (§4). The most important caveat on every score here. |
| Generation is not bit-reproducible (no seed) | **Read from source.** We record counts and hashes instead. |
| The real target is not known in advance, so nothing may be tuned to one protein | **Design constraint**, which is why generality is the goal and the only configured target is a documented placeholder. |
| All five windows of the 2026 round closed between 7 October and 9 November 2026 | **Verified from the organisers' own pages.** This is a pipeline built to be ready, not a submission in flight. |
| "20 standard amino acids only" is inferred from the DNA-synthesis partner's capability, not stated by the organisers | **Unverified.** Safe to build to; not quoted as a rule. |
| Submitted sequences pass biosecurity screening before synthesis and can be rejected at that stage | **Verified from the organisers' own terms.** Outside our control. |

### What we will not do

- Tune a threshold on the same data we then quote a result from.
- Loosen a published filter to make the output list longer.
- Present cross-method consistency as independent corroboration.
- Report a score without saying what it is a score *of*.

---

## 8. What running it actually taught us

### The finding

**Sixteen real defects were found only by executing the pipeline on real
hardware. None of them was visible to the test suite, which was passing at the
time** — 276 tests passed before the first GPU run and 333 after. *Measured.*

A representative handful, all fixed:

1. **An image that had never been built.** The scoring container pinned one
   numpy version while the pinned structure predictor required an incompatible
   one, so dependency resolution failed and that image had never successfully
   built at all. No test could see this: tests ran against local modules, not
   the container.
2. **A missing GPU-kernel dependency that failed every scoring call.** The
   pinned predictor defaults to a fused mathematical kernel that needs a
   package it does not declare as a dependency. All 28 scoring calls failed
   with a missing-module error until the plain fallback path was selected
   explicitly.
3. **A storage-mount collision** between two of the apps.
4. **A missing system package** in one image.
5. **The generator returning every numeric column as a string**, so arithmetic
   downstream silently did the wrong thing.
6. **Binder length computed from the whole complex** rather than from the
   binder, in the Mosaic path.
7. **A decode step applied to already-decoded data.**
8. **A missing array dimension** that surfaced three function calls away from
   its cause.

The lesson, in one line: **a passing test suite says the modules are
well-formed, not that a run works.**

### The same lesson, again, the next day

A long GPU run was lost mid-flight to a transient local network blip, because
the dispatch tool ties the remote job's lifetime to the local client. Roughly
24 minutes of H100 progress and a completed-but-unreturned batch were
unrecoverable. The fixes were to dispatch detached and make that the default
rather than a flag someone has to remember, and to make the run write results
incrementally and support resuming, so a repeat does not re-pay for completed
work. *Measured, 2026-11-29.*

### Why this is a methods point, not just an anecdote

- **It is why the tool-fact contract exists.** `docs/TOOL_FACTS.md` records
  verified upstream behaviour read out of source, including the places where
  published documentation is wrong in ways that would corrupt results. It has
  been corrected twice *by running software*, including striking out one of our
  own claims — that the generator computed a second, independent ipSAE — rather
  than quietly deleting it. A reader can see the claim was tested and found
  false.
- **It is why the funnel, the validation report and the run records are
  artifacts**, not prose. Every number in this document can be recomputed from
  files the run wrote.
- **It is the honest counterweight to a methods-novelty claim.** The novel part
  of this work is not that it uses two generators and a refold by a model that
  wrote neither sequence; others do. It is that every quantity it reports has been traced to the code that
  produces it, that the places where upstream documentation disagrees with
  upstream code are written down, and that the places where *our own* earlier
  claims disagreed with reality are written down too.

### Measured cost, for completeness

- **The pilot's whole bill: $22.29 for 219 candidates — about 10¢ each, 7.5¢
  of generation and 2.7¢ of scoring.** That is the figure the generation
  budget in §3 is built on, and it is a campaign-scale measurement rather
  than an extrapolation from a handful of designs.
- Small runs cost more per design than that, and the difference is container
  idling rather than compute: the 10-design scoring run that this section
  used to quote took about 392 seconds of wall time across 2 concurrent H100
  containers, which prices out near **9¢ a design** at the published H100
  rate (`egfr_groundtruth/REPORT.md` does that arithmetic and states the rate
  it used). An earlier version of this line attached the pilot's 2–3¢ to that
  10-design run, which was the wrong run for the number.
- Generation: BoltzGen produced 50 designs in **28.3 minutes**.
- Model-weight warm-ups across all three apps: roughly **$2**, one-off.
- The 400-design benchmark scoring run took 4,533 s of wall time with 0
  errors, which at 16 concurrent containers is an **upper bound** of about
  $80 — an upper bound because it assumes every container was busy for the
  whole span, and Modal's CLI does not expose per-container billed seconds.
- Keeping each fold's predicted-error matrix changed what a question costs:
  re-scoring 28 designs at a different cutoff is **$0.0009** on CPU where
  re-folding them is about **$1.50** of H100 time (§1).

*Measured, with each figure attached to the run it came from.*

---

## 9. Validation against real laboratory outcomes

**Status: complete (2026-11-29).** The five questions below were written
down before the measurement ran, together with the rule that the answers
would be reported whatever they said. Each is answered in place, and the ones
whose answers are unflattering are answered first where they overlap. Every
number is quoted from `egfr_groundtruth/REPORT.md` (the measurement) and
`egfr_groundtruth/CASCADE_AUDIT.md` (the per-stage audit and the retune it
produced); the plain-English walkthrough, for a reader starting from nothing,
is `docs/EXPLAINER.md` §4.

### What the measurement is

A previous round of this competition published its full dataset: designs that
were actually synthesised and tested against EGFR, with the laboratory
outcome for each. We scored that entire set through this pipeline's own
scoring path — `modal/app_score.py::score_batch`, a Boltz-2 refold and
`ipsae.py`, the same path a real campaign runs — and ranked it with this
pipeline's own cascade, unmodified, then compared the ranking against the
known outcomes.

**The counts, settled by the run rather than by our notes.** The dataset
holds **400** designs once two reference controls are excluded. **22 never
expressed**, so they were never assayed, and they are excluded from every
statistic rather than counted as non-binders. That leaves **378 designs with
both a known outcome and a usable score, of which 53 bound — a 14.0% base
rate**, so a blind draw of 20 would be expected to hold about **2.8** real
binders. This document previously recorded two conflicting figures, "402
designs with 55 binders" from our own notes against "400 tested with 53
binders" from the organisers' README; the difference is the organisers' own
two known-binder plate controls — a clinically approved antibody fragment and
the target's natural ligand — which `build_dataset.py` excludes by name and
asserts on. *Pinned commit, per-file hashes and every inclusion decision:
`../egfr_groundtruth/data/PROVENANCE.md`.*

**The discipline, fixed in advance.** Nothing was tuned except on the
**188-design training half** of a stratified split, and every headline figure
below is quoted from the **190-design held-out half** that no fitting step
saw. 53 positives is not many; the whole value of this measurement is that it
is out-of-sample, and quoting an in-sample number would have thrown that
away.

### 1. Enrichment at the submission cap

**6 real binders on a 20-design shortlist, against the 2.84 a blind draw from
the same held-out pool gives: 2.11x, p = 0.044.** Before the filter audit in
§2 the same cascade selected **zero** designs at every set size tried, so the
honest form of the result is a change from nothing rather than a ratio on its
own. *Measured, held out.*

This is the number the project lives or dies by, because the entry cap is 20
per target and selection onto the plate is competitive — and it is a modest
one. p = 0.044 is just inside the conventional line, the multiple is a little
over two, and the sample is 53 binders on a target that is not ours. What
makes it worth reporting at that size is that it was measured on data no
threshold was fitted on, and that the alternative we would otherwise have
shipped produced an empty shortlist.

For completeness and not as the result: run over the **whole** labelled set,
the same cascade selects 20 designs of which 11 bound. That number is larger
and partly in-sample — the `ipsae_min` threshold was fitted on part of that
pool — which is exactly why the held-out figure is the one quoted everywhere
in this submission.

### 2. Which part of the cascade carries the signal

**The filters, not the ranking.** Three measurements, all on the 378:

| Measured alone | Result |
|---|---|
| The headline score `ipsae_min` | **AUROC 0.756**, 95% bootstrap CI **0.689–0.819** — the interval clears chance. At a 20-design cut, 5 binders against 2.80 expected: 1.78x, **p = 0.13, not significant** at the size that matters. |
| The sequence-quality filters | 243 designs pass and bind at **17.3%**; 135 fail and bind at **8.1%**, against the 14.0% base rate. 42 binders among the passers against 34.07 expected, **p = 0.009**. |
| The consensus column | Identical to the headline score, as predicted in §4: `esmfold2_ipsae_min` is absent from every record, so `ipsae_consensus` reduces to `ipsae_min` exactly. A difference here would have meant something was wrong. |

So the cheapest, no-GPU stage carries real signal, and the confidence score
separates in the large while being not significant at the top-20 cut on its
own. Put together they do better than either: that is the 2.11x above.

**And the part that does not flatter us.** Inside the 37-design survivor pool
the score's AUROC is **0.482** — no ordering power left at all, because the
threshold has already spent it. A blind draw of 20 from that survivor pool
would hold **8.1** real binders; a strict top 20 by score holds 8; the
diversity-aware selection that actually ships returns 6. Two of those binders
are the deliberate price of diversity, which the rubric scores separately and
§3 argues for on its own terms. The rest is the ranking adding nothing above
the cut. **The largest remaining loss in this pipeline is its selection
step**, it is reported here rather than fixed, and fixing it needs its own
train/held-out discipline rather than a judgement made from that row.

### 3. Do the sequence-quality filters discard real binders?

**Two of them did, and they are gone.** Measured rule by rule against
binding, each applied alone to all 378 (the full table, including the rules
that came out well, is in §2 and in
[`../egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md)):

- `forbid_cysteine` removed **40 of the 53 real binders (75.5%)** against
  54.2% of non-binders — 1.39x, p = 0.002. Disulfide-stabilised formats carry
  conserved cysteines; the blanket ban discarded three quarters of the
  molecules that demonstrably work before any score was consulted. **Off.**
- `instability_index < 40` removed **69.8% of real binders** against 45.5% of
  non-binders — 1.53x, p = 0.001 — and then failed its own defence: audited
  against **expression**, the only outcome it claims to predict, it removed
  48.9% of the designs that expressed and 54.5% of those that did not.
  **Deleted.**
- `max_hydrophobic_run ≤ 5`, the gate §2 suspected, removes binders at
  **0.83x** the non-binder rate and earns its place: deleting it drops the
  held-out survivor binder rate from 40.5% to 29.8%. **Kept.**
- `require_even_cysteines` removes **0 of 53** real binders and 14.5% of
  non-binders: every real binder in this dataset has an even cysteine count.
  It is the rule the cysteine concern actually calls for — a paired disulfide
  is fine, a lone unpaired thiol is not — and it is a statement about
  chemistry rather than a fitted number. **Kept.**

**What permitting cysteine gives up, stated rather than buried:** among the
cysteine-containing designs in this dataset 8.9% failed to express, against
0.6% of the cysteine-free ones. That is the price of reaching three quarters
of the real binders, and it is a price rather than a free lunch.

### 4. Where do known binders actually land?

Low, which is the uncomfortable answer §7 expected. Of the **53** designs
that really bound, only **5** clear the published 0.61 threshold — and so do
**12** of the 325 that did not. That cutoff is not discriminating on this
population at all: it removes 90.6% of binders and 96.3% of non-binders,
which is nearly everything. The 0.642 recorded in §7 for a known strong
binder, against our own best smoke-test design at 0.875, is consistent with
that picture rather than corrected by it: a design can outscore a molecule
that demonstrably works, and some do.

**This is a statement about the cutoff, not about the score.** The same
`ipsae_min` that cannot be usefully thresholded at 0.61 on this population
separates binders from non-binders at AUROC 0.756 over it. The cutoff was
calibrated for a different score population; the score works.

### 5. Was there anything to tune, and what was tuned

**One threshold, on the training half, with the result quoted from the
held-out half.** `ipsae_min` was refit from the published 0.61 to **0.0795**
by Youden's J on the 188 training designs, because its feature genuinely
separates there (train AUROC 0.819, 95% CI [0.747, 0.883], an interval
clearing 0.5). That refusal — only fit a cutoff whose feature separates on
train — is what kept three other thresholds at their published values:
`instability_index`, `gravy` and `max_hydrophobic_run` all have train AUROC
intervals spanning 0.5, so a cutoff fitted to any of them would be noise.

**One threshold was fitted and deliberately not shipped.** `iptm` fits to
0.668 on train, and the published 0.50 is kept, because `iptm` and
`ipsae_min` are two readings of the same Boltz-2 prediction — Spearman 0.786
on the training half — and of the 117 designs the fitted `iptm` cutoff
removes there, only 8 are ones the fitted `ipsae_min` cutoff had not already
removed. One fitted cutoff per independent signal. That call was made on the
training half alone, so the held-out result stays out-of-sample.

**Two stages could not be audited at all**, and the honest form of that is
not silence: `scrmsd` and `pae_interaction` are absent from every record in
this dataset, so it says nothing about them either way, and they keep their
published values. An unmeasured gate is not the same as a gate shown to be
useless, and this audit does not pretend otherwise.

### What this does not license

53 positives, one target, and — the limit that matters most — **these are
other teams' designs, not ours.** This measures the pipeline's *scoring and
filtering* applied to a pool someone else generated. Nothing in this project
has yet been measured against laboratory outcomes for designs it generated
itself. The fitted 0.0795 is the most target-specific value in the
configuration, and it was fitted on scores from the scoring configuration
this pipeline ran *before* §1's cutoff and alignment changes, which is an
open item in §7's risk table. What transfers is the mechanism — a blanket
cysteine ban removes a whole format class; a cutoff calibrated on one score
population does not move to another — not the magnitudes.

### What was reported, as promised

The commitment was to report the result whatever it said, and the parts worth
holding against us are in the submission in the same words as the parts that
help: the cascade we had shipped would have submitted **zero** designs; the
score has no ordering power inside its own survivors; our selection step
loses more binders than our filters do; and the whole thing rests on 53
positives on one target that is not the one we will be scored on. The
enrichment result is 2.11x at p = 0.044. It is real, it is held out, and it
is modest, and it is stated that way everywhere it appears.

*Everything, including the figures this section does not quote:
[`../egfr_groundtruth/REPORT.md`](../egfr_groundtruth/REPORT.md) and
[`../egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md),
generated from `egfr_groundtruth/results.json` and
`egfr_groundtruth/cascade_audit.json`, both committed.*


---

## Appendix: where every number here comes from

**Artifacts from the first real end-to-end run** (preserved alongside the run
record, outside this repository): the ranked CSV, `funnel.json`,
`validation.json`, `report.md`, `candidates.jsonl`, `scored/records.jsonl`
with both ipSAE directions per design, and 28 predicted structures. The funnel
in §2, the 2×2 table, the per-design table, the ipSAE distribution and the
absence of the second-predictor column are all computed from
`scored/records.jsonl`.

**How to reproduce the §2 disagreement measurement.** Read the 28 scored
records, run this repository's own quality gate over each sequence
(`pipeline/qc.py::assess` with the campaign's own `FilterSpec`), and
cross-tabulate the verdict against `ipsae_min > 0.61`. Replaying each cascade
stage in order over the same records reproduces the funnel exactly
(28 → 13 → 9 → 8 → 1), which is the integrity check that the funnel and the
records describe the same run.

**Where §4's convergence measurement comes from.** The pilot campaign's 219
scored records, committed at `cross_generator/data/pilot_records.jsonl` with
their hash and population table in `cross_generator/data/PROVENANCE.md`, plus
that campaign's 219 predicted structures (24 MB, preserved with the run record
and not committed — the TM-scores computed from them are committed, per
design, in `cross_generator/convergence_table.csv`). Every statistic,
including the ones §4 does not quote, is written by
`cross_generator/convergence.py` into `cross_generator/results.json`, seeded
and reproducible; the figure in §4 is that script's own output, and a test
fails if the two drift apart.

**Primary sources read for §1** (the organisers' own repositories): their
Nipah-round scoring pipeline, including the notebook and their vendored copy of
`ipsae.py`; the reference `ipsae.py` and its shipped example outputs; and their
published design-skills documentation, which is where the stated definition of
`ipSAE_min` and the 0.61 threshold come from.

**Where §9's validation comes from.** The dataset is
[`adaptyvbio/egfr_competition_2`](https://github.com/adaptyvbio/egfr_competition_2),
pinned to a commit and hashed file by file in
`egfr_groundtruth/data/PROVENANCE.md`, with every inclusion decision recorded
there — why 400 and not 402, why 22 non-expressers are excluded rather than
counted as non-binders, and that "binding" is the organisers' own column
rather than a cutoff chosen here. The scored records, the metrics and the
per-rule audit are committed as `egfr_groundtruth/results.json` and
`egfr_groundtruth/cascade_audit.json`, rendered into
`egfr_groundtruth/REPORT.md` and `egfr_groundtruth/CASCADE_AUDIT.md`; the
split is seeded, and a test asserts that the filter defaults this repository
ships are the ones the documented procedure produces from that data
(`tests/test_egfr_groundtruth_stage_audit.py`). One caveat belongs with it:
the benchmark's scoring module is a labelled copy of
`modal/app_score.py::score_batch` plus a `--no_kernels` flag, made when the
shared image could not build at all, so "the same path a real campaign runs"
is true modulo that duplicate — `egfr_groundtruth/README.md` says so in its
own words.

**Primary sources read for §3 and §7's risk table**: the competition's own
terms, challenge pages and FAQ.

**Completed investigations this document draws on**, each a separate written
report with its own sources: whether our scoring matches the organisers';
how entries are actually evaluated; whether to add a third structure
predictor; and whether to build glycan-aware scoring.

**In-repository sources**: `docs/TOOL_FACTS.md` (verified upstream behaviour,
read out of source, including corrections), `docs/GUIDE.md`, `README.md`,
`pipeline/config.py` (every threshold with its citation), `pipeline/qc.py`,
`pipeline/selection.py`, `pipeline/diversity.py`, `pipeline/ipsae_parse.py`,
`submission/build_bundle.py`, and `control/README.md`.
