# The pipeline from first principles

This document teaches the whole system from the ground up. It assumes no
biology, no machine learning, and no prior contact with this repository. Read
it once, top to bottom, and you should be able to answer a sceptical question
about any stage: what it does, why it is there, and where it is weak.

It is written to one test:

> After reading this once, could someone who has never seen this project
> answer a hostile question about any stage — including why we chose it and
> what its weaknesses are?

Everything else answers a narrower question.
[`GUIDE.md`](GUIDE.md) is how to run it. [`TARGET_DAY.md`](TARGET_DAY.md) is
the run sheet for submission day.
[`TOOL_FACTS.md`](TOOL_FACTS.md) is what the third-party tools actually do.
[`JUSTIFICATION.md`](JUSTIFICATION.md) defends each design choice to a judge
who already knows what the choices are. This document is the one that assumes
you do not.

**Contents**

| | |
|---|---|
| [0. How to read this](#0-how-to-read-this) | the confidence labels, and the one warning |
| [1. The problem](#1-the-problem) | proteins, binders, why it is hard, what success means, and the gap between a score and a result |
| [2. The competition's own shape](#2-the-competitions-own-shape) | what is submitted, how a design reaches a laboratory, the four criteria, and what they force on us |
| [3. The pipeline, stage by stage](#3-the-pipeline-stage-by-stage) | intake, specs, both generation paths, the refold and the score, every filter, the diversity selection, the outputs, the costs |
| [4. The numbers](#4-the-numbers-we-have-measured-and-what-they-do-not-license) | every measured figure, each with what it does **not** license |
| [5. The hard questions](#5-the-hard-questions) | eighteen sceptical questions, answered |
| [6. Glossary](#6-glossary) | every term, so one can be looked up without re-reading |
| [7. Where every number comes from](#7-where-every-number-here-comes-from) | claim → file, and which figures are not recomputable |

If you are preparing to be questioned and have time for only two sections,
read [1.6](#16-the-gap-everything-in-this-project-lives-in) and
[5](#5-the-hard-questions).

---

## 0. How to read this

**Every technical term is defined where it first appears**, and again in the
[glossary](#6-glossary) so you can look one up without re-reading.

**Every claim carries its confidence**, using the same vocabulary
`JUSTIFICATION.md` uses:

- **[measured]** — we ran it; the numbers are ours and the artifacts exist.
- **[measured by others]** — somebody else ran it; we cite them and have not
  reproduced it.
- **[read from source]** — we read the tool's actual code or data, not its
  documentation. (Upstream documentation in this field is wrong often enough
  that `TOOL_FACTS.md` exists to record where.)
- **[reasoned]** — argued from facts above, not measured directly.
- **[unverified]** — recorded because it matters, not established. Named so
  nobody builds on it by accident.

**Every number names the file it comes from**, so you can check it rather than
trust it. Section 7 collects those pointers in one table.

**This document is dated 2026-11-29.** Numbers in a live repository move. If
one here disagrees with the file it cites, the file is right and this document
is stale.

One honest warning before the teaching starts. This pipeline produces a
**ranked shortlist of candidate designs**, not predicted binders. The
difference is the single most important idea in this document, and section 1.6
is where it is made precise.

---

## 1. The problem

### 1.1 Proteins, in the amount you need

A **protein** is a chain of small chemical units called **amino acids**.
Twenty standard amino acids exist in this context, and each is written as one
letter, so a protein's identity can be written as a string of letters:
`MKTAYIAKQRQ...`. One position in that chain is a **residue** — one bead on
the string. "Residue 123" means the 123rd bead, by some counting convention
(section 3.1 is about how that counting goes wrong).

A protein chain does not stay a string. It folds into a specific three
dimensional shape, and the shape is what does the work. The **sequence**
determines the **structure**, and the structure determines the **function**.
That is the whole of the biology you need here.

A **structure file** is a table of where every atom sits in space, in a
standard text format (`.pdb` or `.cif`). It is the computational stand-in for
the real molecule.

### 1.2 What a binder is

Two proteins can stick to each other. The surface where they touch is an
**interface**; the act of sticking is **binding**; and how tightly they stick
is measured as a **dissociation constant**, written **KD** — a concentration,
where smaller means tighter.

A **binder** is a small protein designed to stick to a chosen spot on a
larger **target** protein. "Small" here means roughly 14 to 130 residues; the
target in these campaigns is typically a few hundred.

The chosen spot matters. A target's surface is large, and most of it is
uninteresting. The patch we aim at is described by a handful of **hotspot**
residues: specific positions on the target's surface we want the binder to
physically touch. Three to six, close together, is one patch that one small
binder could plausibly wrap around.

Why anyone wants this: a protein that binds a chosen site can block it,
label it, or deliver something to it. Most modern antibody drugs are binders
whose site was chosen for a biological reason.

### 1.3 What "designing a binder" means here

It means producing **text**. The deliverable is a sequence of letters, which a
synthesis company reverse-translates into DNA, puts into cells, and expresses
as real protein. Nothing physical is produced by this pipeline.

So the pipeline's job is narrow and specific: **propose sequences that are
likely to fold up against a chosen patch of a chosen protein, and rank
them.** Everything else — the structures, the scores, the filters — exists
only to decide which sequences are worth the money of making them.

### 1.4 Why this is hard

Five reasons, in the order they bite.

**1. The search space is absurd.** A 60-residue binder has 20⁶⁰ possible
sequences — about 10⁷⁸, within a couple of orders of magnitude of the number
of atoms in the observable universe.
No search samples a meaningful fraction of that. Generative models are used
precisely because exhaustive search is not an option. [reasoned]

**2. Binding needs complementarity, not just contact.** A binder has to match
the target's shape and its chemistry at the same time — bumps into hollows,
charges against opposite charges, oily patches against oily patches. Getting
one right and the other wrong gives a design that touches the target without
sticking to it.

**3. We cannot check our answers.** The only ground truth is a laboratory
assay, which costs money and weeks. During a design campaign there is no
feedback at all. Every number the pipeline produces is a prediction, and most
are predictions *about* predictions (section 1.6).

**4. A protein that binds beautifully is useless if it cannot be made.**
Designs that are too oily clump together instead of dissolving; designs with
unpaired reactive residues form the wrong bonds; some short sequence patterns
degrade chemically during manufacture or storage. These are **developability**
problems, and they kill a design before any binding question is asked. In this
project's own benchmark data, 22 of 400 synthesised designs never expressed in
usable quantity, so they could not be tested at all
(`egfr_groundtruth/data/PROVENANCE.md`). [measured by others]

**5. Success is rare.** In the published laboratory dataset this project
validates against, **53 of 378 tested designs actually bound the target —
14.0%** (`egfr_groundtruth/REPORT.md`, "Sample size"). That is the base rate
from a real
competition round, with real teams and real models. A design pipeline is
working with long odds, not fine margins. [measured by others]

### 1.5 What success would actually look like

Three different standards get confused, so they are separated here.

| Standard | What it means | Can this pipeline establish it? |
|---|---|---|
| **A real binder** | The molecule sticks to the target in a laboratory assay, at a useful KD | No. Only a laboratory can |
| **A good shortlist** | Among 20 submitted designs, more bind than a blind draw would give | This is the measurable goal, and section 4.2 is our only evidence on it |
| **A good argument** | The method is sound, the evidence is honest, the weaknesses are named | Three of the competition's four marked criteria are this (section 2.3) |

The honest version of the pipeline's objective: **raise the share of real
binders in a 20-design shortlist above the base rate**, and be able to show
why each design is on it.

### 1.6 The gap everything in this project lives in

This is the part worth slowing down for.

A **structure predictor** is an AI model that takes a sequence and guesses the
3D shape it folds into. Boltz-2, AlphaFold2, ESMFold2, Protenix and OpenFold3
are all structure predictors. They also report their own **confidence** in the
guess.

The score this pipeline ranks on is a *confidence* number from a structure
predictor: how sure the model is that a binder and target form an interface.
That is two steps removed from the thing we care about:

```
    what we want            does this molecule bind, in a test tube?
         ↑  (only a laboratory answers this)
    what we measure         is a structure predictor confident that these
                            two chains form an interface?
         ↑  (and that is a prediction about a prediction)
    what we feed it         a sequence a generative model invented
```

A high score means "a model is confident", not "this binds". The two are
related, but weakly, and section 4.1 gives the measured strength of that
relationship — including the published result that the raw score is close to a
coin flip.

Everything that looks like excessive hedging in this project comes from that
diagram. The pipeline is a **prioritisation** machine. Row 1 of its output is
the design the available evidence likes best among the ones generated. It is
not a design known, or even strongly expected, to bind.

---

## 2. The competition's own shape

The pipeline is built for a specific competition (run by Adaptyv Bio), and
several design choices only make sense once you know how it works. If the
rules were different, the right pipeline would be different.

### 2.1 What is submitted

Per team: one CSV of designs, **no stated cap on how many**, each row just a
name and a sequence, ranked best first — that is what the platform's own
submission file carries (`submission/build_bundle.py`, which writes
`competition_submission.csv` with `name`/`sequence` and nothing else). One
chain per design, up to 250 residues, the 20 standard residues. Around that,
an entrant submits the argument: predicted structures, the scores and why
those scores, how the set was filtered, how diverse it is, and a short note
on the tools used.
[read from source]

A **binder format** is the architectural shape of the designed protein. Three
are supported here, because both upstream generators genuinely support them:

| Format | What it is | Typical length here |
|---|---|---|
| **peptide** | a short, floppy chain | 14–28 residues |
| **miniprotein** | a small, compact, rigid fold | 55–85 residues |
| **nanobody** | the single-domain binding part of a camelid antibody | 115–130 residues |

A fourth, **scFv** (an antibody fragment made of two domains joined by a
linker), is refused outright: a repository-wide search of both upstream tools
found zero support for it or for the linker construct it needs, so building
one would mean inventing an unvalidated construct
(`docs/TOOL_FACTS.md` §2). [read from source]

### 2.2 How a submitted design reaches a laboratory

This happens in **two separate steps**, and conflating them leads to the wrong
pipeline.

**Step A — selection onto a test plate.** For the open track, every entrant's
designs for one target are **pooled together**, and roughly **375 designs
across all entrants combined** are chosen to fill one 384-well plate for that
target. That choice is explicitly *not* a ranking by one in-silico score: the
organisers' own FAQ says it is made on predicted design quality, novelty,
**and method novelty**. An entrant is capped at 20 designs per target
(`docs/JUSTIFICATION.md` §3). [read from source]

Submitted sequences also pass a biosecurity screen before synthesis and can be
rejected there. That is outside anyone's control here
(`docs/JUSTIFICATION.md` §7). [read from source]

**Step B — the marks.** Entries are judged against the four criteria below.

The consequences are large. With ~375 shared slots and a cap of 20, there is
**no guarantee that any one entrant's design gets a well at all**. And the gate
that decides it explicitly rewards novelty and diversity. So twenty variants of
one idea is a weaker submission than twenty spanning distinct ideas — which is
the whole reason the pipeline has a diversity stage (section 3.8).

### 2.3 The four criteria

| Criterion | What it asks for |
|---|---|
| **Rationale** | Why this site, why this format |
| **Evidence in silico** | Predicted complexes, the scores of the set and why those scores, how the team filtered, how diverse the designs are |
| **Novelty** | How new the methods and approaches are |
| **Pitch** | Clear, and honest about what could fail |

Only "Evidence in silico" is satisfied by producing numbers, and even that one
asks *why those scores* and *how you filtered*
(`docs/JUSTIFICATION.md`, opening table). **Three of four marks reward the
quality of the argument.** That is why this repository contains more prose than
code, and why "honest about what could fail" is a scored line item rather than
a virtue.

One calibration point, worth remembering when someone asks why we do not chase
the leaderboard: in an earlier round, the entry that went on to win ranked
somewhere between **322nd and 623rd** on the organisers' own in-silico
leaderboard before being picked for testing. The winner reported that
themselves, so it is a first-party claim, not an organiser statement
(`docs/JUSTIFICATION.md`, opening section). [unverified — medium confidence]
A score gets an entry considered. The argument distinguishes it.

### 2.4 What those rules force on the pipeline

1. **20 is a ceiling, not a quota.** Entrants are ranked on the **mean** score
   across the submitted collection, so every design below the collection's own
   average lowers the rank. A deliberately smaller set can outrank a padded one
   (`README.md`, "How many designs to submit"). [read from source]
2. **Diversity is worth paying score for**, because the gate in step A rewards
   it and because putting 20 designs on one binding mode is the one failure a
   spread set cannot suffer.
3. **A few hundred candidates is the right scale**, not tens of thousands.
   Section 4.7 gives the arithmetic.
4. **The target is not known in advance**, so nothing may be tuned to one
   protein. This is why the only configured target in the repository is a
   documented placeholder (`targets/pdl1.yaml`), and it is also the main limit
   on how far our benchmark results transfer (section 5, Q7).
5. **All five windows of the 2026 round closed between 7 October and 9 November
   2026** (`docs/JUSTIFICATION.md` §7, verified from the organisers' own
   pages). This is a pipeline built to be ready for the next one, not a
   submission in flight. Say that plainly if asked; it is not a weakness, and
   pretending otherwise is.

---

## 3. The pipeline, stage by stage

The whole thing, in one picture:

```
  target structure ──┐
  + hotspots         │
                     ▼
            ┌──────────────────┐   free, local, and a HARD GATE
            │ 1. validate      │   wrong numbering here ruins everything
            └────────┬─────────┘   downstream, silently
                     ▼
            ┌──────────────────┐
            │ 2. build specs   │   free, local
            └────────┬─────────┘
          ┌──────────┴──────────┐
          ▼                     ▼
  ┌───────────────┐     ┌───────────────┐   GPU, costs money
  │ 3a. BoltzGen  │     │ 3b. Mosaic    │   594 + 66 candidates
  │  the wide path│     │  the deep path│   (shared backbone proposer:
  └───────┬───────┘     └───────┬───────┘    see 3.5)
          └──────────┬──────────┘
                     ▼
            ┌──────────────────┐   GPU, costs money
            │ 4. refold+score  │   Boltz-2 refold, then ipSAE
            └────────┬─────────┘   one comparable number per candidate
                     ▼
    ┌─────────────────────────────────────┐   free, local
    │ 5. filter cascade                   │
    │   spec compliance → dedupe →        │
    │   sequence QC → self-consistency →  │
    │   interface confidence → ipSAE      │
    └────────────────┬────────────────────┘
                     ▼
            ┌──────────────────┐   free, local
            │ 6. diversity     │   cluster first, best of each
            │    selection     │
            └────────┬─────────┘
                     ▼
        ranked CSV + predicted structures + funnel report
```

Each stage below is described the same way: **what goes in, what comes out,
what it does, why it exists, what removing it would cost, and how we know it
works — or that we do not know.**

### 3.1 Stage 1 — target intake and validation

**In:** a structure file (or a 4-character database identifier to fetch one),
a chain, and either hotspot residue numbers or a known binding partner to
compute them from.
**Out:** a validated campaign configuration, plus `validation.json`, or a
refusal.

**What it does.** Four jobs.

*Finds the hotspots, if you do not have them.* Given a solved structure of the
target bound to a natural partner, it counts which of the target's residues
physically touch the partner's atoms and keeps the spatially coherent subset
(`pipeline/find_epitope.py`). On the demo target it reports every candidate
with its contact count, keeps five, and names the one it dropped and why — a
residue that met the contact threshold but would have widened the patch to
15.8 Å, past the 15 Å limit for one interface (`docs/GUIDE.md` §4).
[measured, on the demo target]

*Converts between three different residue-numbering conventions.* This is the
part that justifies the stage's existence, so it gets its own subsection
below.

*Checks each hotspot is reachable.* **Relative solvent-accessible surface
area (relSASA)** is how exposed a residue is, from 0 (fully buried) to 1
(fully exposed). Below 0.15 the validator refuses: a binder cannot touch
something buried inside the protein. This caught a real mistake on the first
unfamiliar target tried — the textbook "Ile44 patch" of ubiquitin, whose
central residue I44 reads 0.13 and is genuinely not exposed enough to aim at
(`docs/GUIDE.md` §5). [measured]

*Reports everything it discarded.* Real structure files contain water, ions,
sugars and bound drugs. Neither generator can model any of it, so it is
dropped — and reported, because a silent drop is its own way to end up aimed
at a surface that does not match the file you gave it. The validator warns
specifically when a chosen hotspot sits within bonding distance of discarded
material (`docs/GUIDE.md` §2.3). [read from source]

One subtlety inside that, because it is a good example of how this
repository's facts were established. Crystallographic water sits on the
protein surface and makes exposed residues read as buried. Measured directly:
on one 496-residue structure with 393 waters, **80 residues wrongly read as
buried** — re-measured live by `docs/evidence/water-exposure.py`, which runs
the project's own SASA code twice over the structure; an earlier write-up of
it said 81 (`docs/TOOL_FACTS.md` §5). So water and cryoprotectants are held out
of the exposure measurement, while metals, sugars and cofactors are left in —
those can genuinely cover a surface in the real molecule. [measured]

#### The numbering trap, which is the real reason this stage exists

A structure file numbers residues however the depositing laboratory chose.
That is **author numbering**: the numbers printed in the file and quoted in
papers. It can start anywhere and skip numbers.

The AI tools underneath this pipeline do not use it. They count residues
**sequentially** from the start of the chain — 1-based for BoltzGen, 0-based
for Mosaic. BoltzGen's own documentation says, in bold, *"Do not use the
author number"* (`docs/TOOL_FACTS.md` §2). [read from source]

So one physical residue has three correct numbers at once. On the demo target
(PD-L1, author-numbered 18–132) the residue every paper calls Y123 is
BoltzGen's 106 and Mosaic's 105 (`docs/GUIDE.md` §3).

**Why this is the most dangerous thing in the pipeline:** a run with the wrong
convention finishes successfully, produces designs, scores them well, and is
aimed at the wrong patch of surface. Nothing downstream catches it. There is
no error message, because nothing is broken.

So the campaign declares which convention its numbers are in, and the
validator prints back the **residue identity** it resolved:

```
  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          56       Y56         39       38      0.23
         123      Y123        106      105      0.40
```

If you wrote 123 expecting a tyrosine and `Y123` comes back, the numbering is
right. If `D123` comes back, it is not. That one-line eyeball check is the
cheapest defence in the whole project.

**Why the stage exists / cost of removing it.** It costs nothing (free, local,
seconds) and it is the only thing standing between a typo and a wasted GPU
campaign aimed at the wrong surface. `run.py` refuses to start any paid stage
if validation fails. Removing it would make every downstream number
unfalsifiable: you could not tell a good campaign from one aimed at the wrong
patch.

**How we know it works.** It has been run end to end on three real, unrelated
structures — PD-L1 from a co-crystal, ubiquitin fetched by identifier, and
serum albumin with a domain crop — and in each case the printed residue
identities and converted indices were checked against the deposited file
(`docs/GUIDE.md` §4, §5, §2.4). It produced a real `[FAIL]` on a buried
hotspot and a real warning on discarded material, rather than passing
everything. [measured]

### 3.2 Stage 2 — build generator specs

**In:** the validated campaign. **Out:** one spec file per binder format, with
hotspots already converted to the generator's own numbering, plus the exact
command to inspect the binding-site selection visually.

This stage is thin by design: it is translation, not decision. It matters only
because the conversion it performs is the one from the trap above, and because
BoltzGen's YAML grammar has traps of its own that are recorded rather than
rediscovered — for example, a `structure_groups` key written at the wrong
indentation level is **silently ignored** rather than rejected
(`docs/TOOL_FACTS.md` §2). [read from source]

### 3.3 Stage 3a — BoltzGen, the wide path

**In:** the spec files. **Out:** candidate binder sequences, each with the
generator's own metrics, plus intermediate structures.

**What it does.** Two steps, both worth naming.

**Diffusion** is a generation method that starts from noise and repeatedly
cleans it up into a plausible 3D **backbone** — the physical shape of the
chain, without amino-acid identities decided yet. **Inverse folding** is the
complementary step: given a backbone, choose a sequence likely to fold into
it. BoltzGen does both.

It then filters its own output before returning anything: Boltz-2 interface
confidence, two physical contact counts (hydrogen bonds and salt bridges),
and buried surface area, with hard filters that reject any `X` residue and any
backbone that drifts too far on refolding (`docs/TOOL_FACTS.md` §2).
[read from source]

**Why it exists.** It is the breadth. Each design is an independent one-shot
draw, cheap, and the work shards perfectly across GPUs — so going wide costs
dollars roughly linearly but wall-clock barely at all. It gets 9 of every 10
candidates: 594 of the campaign's 660 (`targets/pdl1.yaml`).

**Cost of removing it.** There would be no breadth. The deep path alone cannot
cover the space: one Mosaic refinement start is a gradient loop through a
structure predictor, an order of magnitude more GPU-seconds than one BoltzGen
draw (`targets/pdl1.yaml`). [read from source]

**How we know it works.** It has produced real designs on real hardware twice:
a first end-to-end run, where it generated 50 designs in 28.3 minutes — a
throughput figure, measured *before* its own internal filter, which returned
20 of them — and a 219-candidate pilot across both paths and all three formats
(`docs/JUSTIFICATION.md` §2, §3 and §8;
`cross_generator/data/PROVENANCE.md`). [measured]

**Two honest limits.** Generation is **not bit-reproducible**: BoltzGen's
command line has no seed flag and only its filtering stage is seedable, so
runs cannot be replayed exactly. We record design counts, sequences and hashes
instead (`docs/TOOL_FACTS.md` §2). [read from source] And the generators
discard some of what we ask for without returning the failures, so our funnel
begins after an attrition step we cannot inspect — on the first run, 60
designs were requested and 28 came back (`submission/PITCH.md` §4).
[measured]

### 3.4 Stage 3b — Mosaic, the deep path

**In:** the same validated target and hotspots. **Out:** candidate sequences,
by a different route.

**What it does, and what is genuinely different.** Mosaic's generation path
mirrors its own reference pipeline: BoltzGen diffusion proposes the backbone,
then **SolubleMPNN** — an inverse-folding model tuned towards sequences that
dissolve rather than clump, with cysteine strongly biased out — assigns the
sequence, then Boltz-2 refolds it five times and the best is kept by a loss,
then three backbone-RMSD filters run (`docs/TOOL_FACTS.md` §3).
[read from source]

On top of that, this pipeline adds the one genuinely different search in the
project: **gradient refinement against a differentiable ipSAE**. Mosaic
provides a version of the interface-confidence score whose gradient can be
followed, so a sequence can be *nudged* towards a better score rather than
drawn and tested. That is optimisation instead of rejection sampling
(`modal/app_mosaic.py`, `docs/TOOL_FACTS.md` §3). [read from source]

**Why it exists.** Depth. A few starts pushed hard, rather than many pushed
lightly. It gets 1 candidate in 10 — 66 of 660 — because its proposer is
shared with the wide path (so extra breadth here is correlated with breadth
there) and because each start is expensive (`targets/pdl1.yaml`).

**Cost of removing it.** The pipeline would lose its only non-sampling search,
and with it most of what is defensible under the Novelty criterion. It would
also lose SolubleMPNN's different sequence assignment, which is a real
difference in behaviour even though the backbone proposer is the same.

**How we know it works — and this one needs care.** The generation mode has
run and produced scored designs (8 of the first run's 28, and 119 of the
pilot's 219 across three formats, per `cross_generator/README.md` and the cell
counts in `docs/JUSTIFICATION.md` §4). **The gradient-refinement mode has not
produced any measured result yet.** Every record in both runs is plain
generation. So the project's most distinctive component is implemented,
unit-tested, and unexercised in any number quoted anywhere
(`docs/JUSTIFICATION.md` §4). [measured — and the limit is measured too]

**One more exposure, stated because a reviewer will find it.** By default this
path loads BoltzGen weights that were post-trained by reinforcement learning
whose reward was built on **Protenix**, a different structure predictor. So
Mosaic-origin designs carry optimisation pressure on a model we never score
with — and Protenix shares architectural ancestry with the model we do score
with, so that pressure is not cleanly independent either
(`docs/JUSTIFICATION.md` §4). The decision on record is to keep those weights
and document the exposure. [read from source; the link from the published
write-up to that exact checkpoint is one inferential hop — medium-high]

### 3.5 Why two paths, and what their agreement is not

**Say this before anyone else notices it: the two paths share a proposer.**
Mosaic's generation path *is* BoltzGen diffusion — our Mosaic app imports
BoltzGen's own diffusion components. When the two paths agree, that is
**cross-method consistency under different selection pressures**, not
independent corroboration (`docs/JUSTIFICATION.md` §4). [read from source]

What actually differs:

| | BoltzGen path | Mosaic path |
|---|---|---|
| Backbone proposal | BoltzGen diffusion | BoltzGen diffusion (same components) |
| Sequence assignment | BoltzGen's own inverse folding | SolubleMPNN, cysteine biased out |
| Selection pressure | its own filter: Boltz-2 confidence, hydrogen bonds, salt bridges, buried area | best-of-5 refolds by a Boltz-2 loss, then three RMSD filters |
| Extra search | none | gradient refinement on a differentiable ipSAE |
| Weights | released checkpoint | reinforcement-learning post-trained checkpoint |

**And we tested whether their agreement is useful anyway**, because that is
the form the question takes in practice: a widely used heuristic says a design
two methods both arrive at is the safer bet, so promote it. On the pilot's 219
scored designs, **it predicts nothing**. The measurement is section 4.5. The
pipeline therefore contains **no** promotion rule for cross-path agreement,
and the diversity stage still treats a near-duplicate from the other path as a
duplicate to be capped rather than as corroboration to be rewarded.
[measured]

**So why keep both?** Cost is low, diversity is explicitly marked, and the
explore-then-exploit story is real: generate widely with one search, refine a
slice with a genuinely different one. What we do not claim is that their
agreement is evidence of correctness.

### 3.6 Stage 4 — the refold, and the score every number rests on

**In:** every candidate sequence from both paths. **Out:** one predicted 3D
structure of the binder-target complex per candidate, and a row of scores,
including the headline number.

#### What a refold is, and why it is the honest move

**Refolding** means handing a designed sequence to a structure predictor that
did not design it, asking it to predict the complex from scratch, and scoring
that prediction. Every candidate here is refolded by **Boltz-2**
(`modal/app_score.py`).

Why bother: if the model that scores a sequence is the model that wrote it, a
high score partly measures the model agreeing with itself. A sequence that
happens to make one model confident is not the same as a sequence that binds.

#### What ipSAE is

Structure predictors report a quantity called **PAE** (predicted aligned
error): the model's own estimate, in Ångströms, of how wrong it might be about
where one residue sits relative to another. Lower means more confident.

**ipSAE** is a score built from PAE that asks about the **interface
specifically** — the binder-target contact — rather than about the whole
structure. It runs 0 to 1, higher is better, and it is designed to be
comparable across binders of very different lengths, which matters when a set
spans 14 to 130 residues. The published rule-of-thumb threshold for "this
looks like a real interface" is **0.61** (Overath et al. 2025; the
attribution and the definition are transcribed in `docs/TOOL_FACTS.md` §1,
the threshold table in §4). [read from source]

#### `ipsae_min`: the stricter of two directions, and why that was not free

ipSAE is **asymmetric**. It can be computed two ways — align on the binder and
score the target, or the reverse — and the two numbers differ, sometimes a
lot. In the reference script's own shipped example the two directions are
**0.448952 and 0.866498**, a spread of 0.42 on a 0-to-1 scale
(`docs/TOOL_FACTS.md` §1). [read from source]

This pipeline ranks on **`ipsae_min`, the lower of the two**. A design has to
look like a real interface from both directions, not just the flattering one.
That is also the quantity the organisers' own documentation defines the 0.61
threshold on, in their words: "the minimum of the two asymmetric ipSAE
directions, not the average or max". [read from source]

Three facts make this less obvious than it sounds, and they are worth knowing
because they are the strongest "we read the actual code" results in the
project:

1. **The standard scoring script never prints a minimum.** `ipsae.py` writes
   one row per direction and a third row labelled `max`. There is no `min`
   row and no `min` anywhere in the file. Reading the `max` row where the
   `min` is meant passes designs the filter should reject, so this pipeline
   derives the minimum from the two directional rows and reports both
   directions and the max alongside it (`pipeline/ipsae_parse.py`,
   `docs/TOOL_FACTS.md` §1). [read from source]
2. **The organisers' own published pipeline reads a quantity labelled `min`
   that cannot be one.** Their helper filters the script's output to rows
   matching the `max` row's chain labels and then calls `.min()` on the
   result — but the script writes that row with its chain labels swapped, so
   exactly one row matches and `.min()` runs over a single row. The value
   returned is always the direction whose first chain label comes first
   alphabetically. Run over the reference repository's own shipped example
   outputs, it returned the wrong number on **2 of 3** chain pairs,
   overstating by +0.038879 and +0.008085 (`docs/JUSTIFICATION.md` §1).
   [read from source, verified twice]

   This is a finding, not an accusation, and the distinction matters. In their
   setup the accident lands on the conservative side; in ours it would land on
   the permissive one, because we label the binder chain A. We compute the
   minimum **by role, not by chain letter**, which makes our number invariant
   to the convention.
3. **Choosing the stricter number costs us nothing in ranking.** On the 28
   real scored designs of the first end-to-end run, our ordering is identical
   to their published pipeline's: Spearman 1.0000, Kendall τ 1.0000 (0
   discordant pairs out of 377), top-20 overlap 20/20, the same 8 of 28
   designs clearing 0.61. Against the printed `max` row, our number is a
   median 0.074 lower and two designs cross the 0.61 line in opposite
   directions — so ranking on `max` really is materially more permissive
   (`docs/JUSTIFICATION.md` §1). [measured, n=28, one target]

#### What the score does *not* measure

- **It does not measure binding.** See section 1.6 and section 4.1.
- **It is not a held-out opinion in the strong sense.** Boltz-2 wrote none of
  these sequences — but BoltzGen's internal filter ranks its own output on
  Boltz-2-derived numbers, Mosaic ranks its refolds on a Boltz-2 loss, and the
  gradient refinement optimises a Boltz-2-derived score directly. So
  candidates arrive **already selected to make Boltz-2 confident**. "The
  scorer never designed this sequence" is accurate. "The scorer has never seen
  anything like this sequence" is not. This is the single most important
  caveat on every ipSAE number in the project
  (`docs/JUSTIFICATION.md` §4, `modal/app_score.py`). [read from source]
- **It rests on one predictor, not two.** The CSV has a column
  `ipsae_consensus`, designed as the minimum of our ipSAE and a second ipSAE
  from a different predictor (ESMFold2), so a design could not be carried by
  whichever predictor it had been tuned toward. **No released BoltzGen
  computes that second score.** All 28 release artifacts of all 14 published
  versions were downloaded and scanned byte-wise for the case-insensitive
  string `esm`: zero hits. So `esmfold2_ipsae_min` and `ipsae_disagreement`
  are empty on every real row and `ipsae_consensus` equals `ipsae_min`
  exactly. The columns are kept so the gap is visible in the data rather than
  only in prose (`docs/TOOL_FACTS.md` §2, `pipeline/selection.py`).
  [read from source]
- **It used to be computed differently from the organisers', and that has now
  been measured and fixed.** They score at a PAE cutoff of 15 and fold the
  target against a precomputed **multiple-sequence alignment** (an `.a3m` file
  of related sequences, which sharpens a structure prediction); this pipeline
  hard-coded a cutoff of 10 and folded everything single-sequence. Both
  divergences were measured on the same 28 real designs rather than argued
  about, and they are **not** the same size:

  | Change | Median Δ `ipsae_min` | Ranked pairs reordered |
  |---|---|---|
  | PAE cutoff 10 → 15 | +0.000000 (4 of 28 rose, none fell) | 1 of 378 |
  | `dist_cutoff` 10 → 15 | +0.000000 (28 of 28 identical) | 0 of 378 |
  | **Giving the target an alignment** | **+0.289843** (23 of 28 rose) | **142 of 378** |

  The cutoff barely matters and can never lower a score. **The alignment
  mattered a lot**: without it this pipeline was scoring roughly 0.29 low
  against any competitor using the organisers' published notebook, in exactly
  the quantity entrants are ranked on. Both are now configuration
  (`scoring.pae_cutoff`, `scoring.target_msa` in the campaign YAML), the
  defaults match the organisers, and the demo target's alignment is committed
  (`docs/TOOL_FACTS.md` §1, `targets/pdl1.yaml`). [measured]

  **And a higher number is not a better prediction.** The alignment was adopted
  for comparability, not accuracy, and section 4.9 is the measurement that
  forces that wording.

- **There is a noise floor, and it is bigger than most of the differences
  people want to discuss.** Boltz-2 takes no seed by default and this pipeline
  passes none, so re-folding the *same* sequences with byte-identical settings
  moves `ipsae_min` by up to **0.202** per design and reorders 24 of 378 ranked
  pairs (`docs/TOOL_FACTS.md` §6). [measured] Read every small score
  difference against that. It is also why the scoring stage now keeps each
  design's predicted-error matrix: re-scoring 28 designs at a different cutoff
  costs $0.0009 on CPU, where re-folding them costs about $1.50.

**Cost of removing this stage.** There would be no comparable number across
the two paths, and every ranking would be each generator scoring its own
homework. It is also the stage that produces the predicted complexes the
Evidence criterion explicitly asks for.

**How we know it works.** All 28 candidates of the first end-to-end run were
scored with zero failures, and the full EGFR benchmark scored 400 designs with
zero scoring errors in 75.6 minutes across 16 concurrent containers
(`docs/JUSTIFICATION.md` §2, `egfr_groundtruth/REPORT.md`, "Cost").
[measured]

### 3.7 Stage 5 — the filter cascade, filter by filter

**In:** every scored candidate. **Out:** the survivors, plus `funnel.json` and
a `report.md` recording how many went into each stage and how many came out.

The order is **cheapest-in-information first**: hard contract checks that cost
nothing, then checks that need only the sequence, then checks that need a
prediction, then the published confidence threshold, then diversity — which
runs last because it is the only stage that can trade score for spread
(`pipeline/selection.py`).

Every filter is listed below with what it tests, why it exists, and what the
laboratory evidence says about it. That evidence comes from
`egfr_groundtruth/CASCADE_AUDIT.md`, which applied **each rule alone** to 378
designs with known binding outcomes, and separately to 400 with known
expression outcomes. The key column there is `ratio`: the rate at which a rule
removes real binders divided by the rate at which it removes non-binders.
**Above 1 means the rule removes real binders faster than non-binders, which
makes the shortlist worse than not filtering at all.**

#### 1. Spec compliance

**Tests:** one chain, ≤250 residues, only the 20 standard amino acids.
**Why:** it is the deliverable's contract, not a predictor. A non-compliant
design cannot be submitted or synthesised.
**Evidence:** drops 0 of 378 on the benchmark, because that dataset complies.
It is an **integrity guard**, and the audit's verdict is KEEP for exactly that
reason — a filter that drops nothing today still has to be there the day
something non-compliant arrives. [measured]
**Cost of removing:** a design that cannot be made could reach a submission.

#### 2. Dedupe

**Tests:** exact duplicate sequences.
**Why:** both generators can rediscover the same sequence, and submitting it
twice wastes one of 20 slots.
**Evidence:** drops 0 on the benchmark (no exact duplicates there); dropped 6
of 85 on a synthetic demo run. Integrity guard again. [measured]

#### 3. Sequence QC — the no-GPU developability gate

This is several rules in one stage, and it is the stage the laboratory data
changed most, so each rule is listed separately. All of them run on the
amino-acid string alone — no GPU (`pipeline/qc.py`).

| Rule | What it tests | Status | Laboratory evidence (378 designs) |
|---|---|---|---|
| `require_even_cysteines` | rejects an odd number of cysteines | **on** | removes **0 of 53** real binders and 14.5% of non-binders — every real binder has an even count |
| `max_hydrophobic_run: 5` | longest run of consecutive water-repelling residues | **on** | removes binders at **0.83×** the non-binder rate; deleting it drops the held-out survivor binder rate from 40.5% to 29.8% |
| `gravy: 0.4` | average water-repulsion of the whole sequence | **on, but inert** | removes 11 of 378 designs and **no** binders. Near-inert on this data: kept because deleting it on this evidence would itself be fitting noise, but **it must not be described as a working filter** |
| liability motifs | short patterns known to degrade chemically or aggregate | reported | counted and reported per design; not a hard gate on its own |
| `forbid_cysteine` | rejected **any** cysteine | **deleted** | removed **75.5% of real binders** vs 54.2% of non-binders — ratio 1.39, p=0.002 |
| `instability_index: 40` | a published arithmetic score predicting whether a protein survives in solution | **deleted** | removed **69.8% of real binders** vs 45.5% of non-binders — ratio 1.53, p=0.001 — **and** showed no discrimination on expression, the only outcome it claims (48.9% of designs that expressed vs 54.5% of those that did not) |
| `max_cysteines` | a cap on cysteine count | **never added** | evaluated: a cap at 4 removes 58.5% of real binders (ratio 2.32). The knob exists and is off, so the choice is on record |

Four terms, defined once. A **hydrophobic run** is a stretch of consecutive
water-repelling residues; long runs make a protein clump instead of
dissolving. The **instability index** is a published score computed from which
residue pairs appear in a sequence, conventionally failing above 40. **GRAVY**
is the sequence's average water-repulsion. A **liability motif** is a short
pattern known to cause a chemical problem in manufacture or storage — for
example a site where a residue slowly degrades.

**Why the two deletions are not cheating.** This is the question to expect, and
the answer has two parts. First, neither change was made because it improved a
shortlist number: `forbid_cysteine` was deleted because 40 of the 53 designs
that **demonstrably bound the target in a laboratory** contain a cysteine, and
`instability_index` was deleted because it fails against expression, the only
outcome it claims to predict. Second, no threshold was fitted in either case —
a rule the evidence contradicts was switched off, which is a different act
from tuning a number until the output looks better. The gates that could not
be shown to separate anything **kept their published values** rather than
acquiring a fitted cutoff (`egfr_groundtruth/CASCADE_AUDIT.md` §3 for the
fitting discipline, §6 for the cysteine evidence, §2 for the expression
check). [measured]

**What the cysteine change costs, stated plainly.** Permitting cysteine
accepts a real manufacturing risk: among cysteine-containing designs in that
dataset 8.9% failed to express, against 0.6% of cysteine-free ones.
`require_even_cysteines` keeps the part of the original rule the evidence
supports — paired disulfides are fine, a lone unpaired reactive thiol is not
(`egfr_groundtruth/CASCADE_AUDIT.md` §7). [measured]

#### 4. Self-consistency

**Tests:** **scRMSD** — how far, in Ångströms, the refolded backbone drifts
from the shape the generator intended. Threshold: below 2.0 Å.
**Why:** a design whose refold does not reproduce its own intended shape is
not the molecule the generator thought it was designing.
**Evidence:** **we cannot audit it.** The benchmark's scoring run recorded no
scRMSD values, so that dataset says nothing about this gate either way. It
keeps its published value for exactly that reason: an unmeasured gate is not
the same as a gate shown to be useless, and the audit refuses to pretend
otherwise (`egfr_groundtruth/CASCADE_AUDIT.md` §1). [honest gap]
On the first end-to-end run it dropped 4 of 13 designs — all BoltzGen ones,
because Mosaic's own path already filters on backbone RMSD upstream and does
not return its failures (`docs/JUSTIFICATION.md` §2). [measured]

#### 5. Interface confidence

**Tests:** `iptm` (an older, broader interface-confidence number from the same
family as ipSAE) above 0.50, and interface PAE below 10 Å.
**Why:** a loose sanity floor — is there a predicted interface at all — before
the stricter ipSAE threshold.
**Evidence, in two parts.** The `iptm` half works: measured alone it removes
17.0% of real binders against 45.5% of non-binders, ratio 0.37 — one of the
most helpful rules in the cascade. [measured]

The interface-PAE half **does not run.** Nothing in this repository's scoring
path writes `pae_interaction` — the only producer is the synthetic demo
generator — and the cascade lets a missing value through, so on every real
campaign that half is inert. This was a stage **claiming a check the pipeline
does not perform**, and the fix was to derive the funnel's description from
the values the records actually carry, so it now says when a half was not
applied (`pipeline/selection.py`, `egfr_groundtruth/CASCADE_AUDIT.md` §7).
[measured]

A second dead knob is recorded the same way: `plddt_binder` is a threshold
declared in the configuration that **no stage reads at all**. It is kept
because the `plddt_binder` CSV column is real and reported, but nothing may
describe it as a filter the cascade applies. [read from source]

Those two are worth dwelling on, because they are the project's own worst
finding about itself: for a while the pipeline's own funnel table printed two
checks it was not making. They were found by auditing the code against the
data, not by a test.

#### 6. The ipSAE threshold

**Tests:** `ipsae_min` above a cutoff.
**Why:** it is the published ship/no-ship line on the headline score.
**And this is the one number in the pipeline that was fitted**, so it needs
the full story.

The published cutoff is **0.61**. Measured against the laboratory data, that
cutoff reads as useless — it removes 90.6% of real binders and 96.3% of
non-binders, which is nearly everything, so the two rates are almost equal.
**That is a statement about the cutoff, not about the score:** the same score
separates binders from non-binders at AUROC 0.756 over the same population
(section 4.1). It was a mis-calibrated threshold on a working score
(`egfr_groundtruth/CASCADE_AUDIT.md` §1). [measured]

So it was refitted, under stated discipline: fitted on the **188-design train
half** of a stratified split, by Youden's J, and every result quoted from the
**190-design held-out half** that no fitting step saw. The shipped value is
**0.0795** (`pipeline/config.py`, `egfr_groundtruth/CASCADE_AUDIT.md` §3).
[measured]

Two things that discipline also produced, and they are the better evidence
that it is real discipline rather than a word:

- A cutoff is only refitted **when its feature actually separates binders on
  the train half** (bootstrap AUROC 95% CI clearing 0.5). `instability_index`
  (train AUROC 0.395), `gravy` (0.465) and `max_hydrophobic_run` (0.465) all
  fail that test, so none of them acquired a fitted number.
- `iptm` **passes** that test (train AUROC 0.714) and was fitted to 0.668 —
  **and deliberately not shipped.** It and `ipsae_min` are two readings of the
  same Boltz-2 prediction (Spearman 0.786 on train), and of the 117 designs
  the fitted `iptm` cutoff removes there, only 8 are designs the fitted
  `ipsae_min` cutoff had not already removed. One fitted cutoff per
  independent signal (`egfr_groundtruth/CASCADE_AUDIT.md` §3). [measured]

**The honest caveat on the fitted number.** 0.0795 was fitted on EGFR data. The
competition's target is a different protein, and a threshold fitted on one
score population need not transfer. What transfers more safely is the finding
that **0.61 was in the wrong place for this scoring path** — on held-out data
it admitted 5 designs of 190, which cannot fill a 20-design shortlist at all.
[reasoned]

**A second caveat, and this one is live.** The threshold was fitted on scores
produced at a PAE cutoff of 10 with **no target alignment**
(`egfr_groundtruth/score_candidates.py:214`), because that was the scoring
path when the benchmark ran. The scoring path has since changed to match the
organisers: cutoff 15, with an alignment. The alignment was measured to raise
median `ipsae_min` from 0.429 to 0.791 on 28 designs (section 3.6), so a
campaign scored the new way produces systematically higher scores than the
population 0.0795 was fitted to — which makes that gate *less* selective than
the benchmark measured it to be. Nothing in the repository has yet re-measured
the threshold against the new scoring path, and this document is the first
place that interaction is written down. Treat the gate as calibrated to the
old scoring configuration until it is re-fitted. [reasoned, from two measured
inputs]

#### What the whole cascade did on the first real run

For orientation, the first valid end-to-end run, with the **old** defaults
(`docs/JUSTIFICATION.md` §2):

| Stage | In | Out | Dropped |
|---|---|---|---|
| generated | 28 | 28 | 0 |
| spec compliance | 28 | 28 | 0 |
| dedupe | 28 | 28 | 0 |
| **sequence QC** | 28 | **13** | **15** |
| self-consistency | 13 | 9 | 4 |
| interface confidence | 9 | 8 | 1 |
| **ipSAE threshold (0.61)** | 8 | **1** | **7** |
| diversity selection | 1 | 1 | 0 |

One design out of 28. That number was published rather than fixed by loosening
a threshold, and it is what prompted the laboratory audit that changed the
defaults. Two findings from it are worth carrying:

- **The cheapest, least fashionable stage was the heaviest.** Plain sequence
  checks removed 15 designs; the confidence threshold removed 7.
- **The two kinds of filter disagreed strongly.** Six of the eight designs
  that cleared the published confidence threshold **failed** sequence quality
  control, and the correlation between the quality verdict and the confidence
  score was **−0.38** (Spearman, n=28) — not merely weak but negative. The
  three top-scoring designs in the whole run were all rejected on sequence
  grounds. [measured]

At the time, two readings fitted that equally well: the predictor was
rewarding greasy, aggregation-prone sequences, or the quality thresholds were
too strict for designed miniproteins. The laboratory audit later said: **partly
the second** — two of those gates were inverted. That is what section 4.4 is.

### 3.8 Stage 6 — diversity-aware selection

**In:** the cascade's survivors. **Out:** the final ranked set, each row
carrying why it was selected.

**What it does** (`pipeline/diversity.py::select_diverse`), in three phases:

1. **`top_of_cluster`** — sequences are grouped into **clusters** at 60%
   identity (a cluster is a family of similar sequences), and the best member
   of each cluster is taken first, strongest cluster first.
2. **`backfill`** — remaining slots go to the next best by score, subject to a
   cap of 2 per sequence cluster and 2 per **fold group**.
3. **`format_quota`** — runs last, and is the only rule that can force giving
   up score: it guarantees more than one binder format survives.

A **fold group** catches the case where two sequences differ enough to land in
different clusters but fold into the same shape. **TM-score** measures how
well two 3D structures superimpose, 0 to 1, and 0.5 is the standard published
cutoff for "same fold" — so predicted structures at or above 0.5 are treated
as one fold. It composes with sequence clustering rather than replacing it: the
fold cap only bites during backfill, so it can prevent piling onto a fold
already represented, never remove the one guaranteed pick per sequence family
(`pipeline/diversity.py`). [read from source]

**Why it exists.** Generative models produce families of near-identical
sequences, so a straight top-N cut genuinely does return one idea many times —
and a straight cut is penalised exactly where it costs most, at the gate that
decides whether anything reaches a laboratory at all (section 2.2).

**Cost of removing it.** Measured, and the measurement is unusually direct:
on the pilot's 219 scored designs, the **top 20 by score held 1 structural
fold while the whole pool held 22** (section 4.6). Ranking by score alone did
not merely reduce structural variety on that run, it collapsed it.

**What it costs us, stated plainly.** Diversity costs score, and on held-out
benchmark data it costs real binders: a strict top-20 by score inside the
survivor pool holds 8 real binders, the diversity-aware selection holds 6
(section 4.3). Entrants are ranked on the **mean** score across the submitted
collection, so a deliberately included weaker member lowers that number too.
This is a trade made on purpose — expected value across distinct binding modes
against the mean of one family — and it is reversible by configuration if a
round's rules make the mean decisive. [measured; the trade itself is reasoned]

**Where it is weakest.** Three places, all named:

- On the first end-to-end run this stage **did nothing**: one design arrived,
  one left. Its behaviour at real scale is covered by unit tests, not by a
  completed campaign (`docs/JUSTIFICATION.md` §3). [honest limit]
- The **fold-level pass needs predicted structures and the optional `tmtools`
  package**, and when either is missing it reports "not computed" rather than
  guessing. Every committed run record says exactly that
  (`out/pdl1_demo/funnel.json`, `docs/GUIDE.md` §6). [measured]
- On held-out benchmark data, **the selection step is now the largest loss in
  the pipeline** — larger than any filter. A blind draw of 20 from the
  cascade's own survivor pool would hold 8.1 real binders; the shipped
  selection returns 6. That is reported rather than acted on, because changing
  a selection algorithm needs its own train/held-out discipline
  (`egfr_groundtruth/CASCADE_AUDIT.md` §4a). [measured]

### 3.9 What comes out

- **A ranked CSV** — the top 50 candidates, 37 columns, with every score and
  quality check recorded, plus `cluster_id`, `fold_cluster_id` and
  `selection_reason` so the composition is auditable. Every column is defined
  in plain English in `docs/GUIDE.md` §6.
- **A predicted 3D structure per design.**
- **`funnel.json` and `report.md`** — what each stage dropped and why, with the
  before/after diversity numbers.
- **A submission bundle** (`submission/build_bundle.py`) — one section per
  judged criterion, read back from the campaign's own output files, plus the
  thin `name`/`sequence` export the platform wants (50 designs by default,
  ranked best first; the organisers state no cap), a companion CSV carrying
  the richer metrics the upload may not, and the short note on tools used.
  Cutting the full set down to the submitted size re-runs **the same**
  diversity-aware selection rather than taking a score-sorted prefix, so the
  submitted rows carry the same spread guarantee the full set does.
  [read from source]
- **A mechanical check of the finished package against the competition's
  stated rules** (`submission/validate_submission.py`), which carries each
  rule's own wording and where that wording comes from, so a failure names the
  rule and the row rather than printing "invalid" — and distinguishes rules the
  organisers state from ones this project only infers. The run sheet for using
  all of it on the day is [`TARGET_DAY.md`](TARGET_DAY.md). [read from source]

### 3.10 What it costs and how long it takes

| Stage | Command | Cost |
|---|---|---|
| Fetch a target, write and validate a campaign | `.venv/bin/python run.py init …` | Free, local |
| Validate | `make validate` | Free, local |
| Build specs | `make specs` | Free, local |
| Placeholder run (no real designs) | `make demo` | Free, local |
| Tests | `make test` | Free, local |
| Generate (BoltzGen) | `make boltzgen` | **GPU, costs money** |
| Generate/refine (Mosaic) | `make mosaic` | **GPU, costs money** |
| Refold + score | `make score` | **GPU, costs money** |
| Filter, diversify, write the CSV | `make select` | Free, local |

The GPU stages refuse to start if validation fails, and are dispatched one at
a time on purpose so each can be watched and costed before the next
(`docs/GUIDE.md` §7).

Measured costs are in section 4.8.

---

## 4. The numbers we have measured, and what they do not license

Everything in this section traces to a committed file. Each entry says what
the number means and — just as importantly — what it does **not** let us
claim.

### 4.1 The headline: AUROC 0.756 on 378 laboratory-tested designs

**AUROC** (area under the receiver-operating-characteristic curve, also written
AUC) is one number summarising how well a score separates two groups: 0.5 is a
coin flip, 1.0 is perfect separation. Read it as "the chance that a randomly
chosen real binder scores above a randomly chosen non-binder".

A previous round of this competition published its full results: 400 designs
by other teams, actually synthesised and assayed against the real target EGFR,
with the outcome for each. This project scored all of them through **its own
scoring path** — Boltz-2 refold, then `ipsae.py` — and compared the scores
against the known outcomes.

> **`ipsae_min` separated real binders from non-binders at AUROC 0.756, 95%
> bootstrap confidence interval [0.689, 0.819], on the 378 designs with both
> an outcome and a usable score** (`egfr_groundtruth/REPORT.md` §1).
> [measured]

For contrast, the number everyone in this project quotes as the headline risk:
an independent, pre-registered benchmark of 378 assayed EGFR binders found raw
ipSAE's AUC for predicting binding was **0.512 — chance**
(`binder-bench`, cited in `docs/TOOL_FACTS.md` §4). [measured by others]

**What the pair of numbers means.** Two measurements on EGFR designs, of the
same size, pointing in different directions. What differs is **which score was
measured and how it was computed**: theirs was the raw published measure,
ours is `ipsae_min` recomputed from our own Boltz-2 refold of every sequence.
Our own interpretation is in `egfr_groundtruth/REPORT.md`: the extra machinery
over a raw score does appear to matter here.

**How the dataset was built, because a sceptic should ask.** 400 designs were
synthesised; 22 never expressed in testable quantity and are **excluded from
every statistic rather than scored as non-binders**; "binding" is the
organisers' own BLI verdict taken as-is, not a KD cutoff chosen here; and two
rows were excluded as the organisers' own known-binder plate controls (a
clinically approved antibody fragment and the target's natural ligand), which
is why 53 is the right count and 55 is not
(`egfr_groundtruth/data/PROVENANCE.md`). One more disclosure: the benchmark
ran a **scoped, clearly labelled copy** of the campaign's own scoring
function, deviating in two documented ways — the shared container's numpy pin
dropped, because with it the image could not be built at all, and one added
flag to avoid an undeclared GPU-kernel dependency. Not a reimplementation, and
the duplicate has a documented end date (`egfr_groundtruth/README.md`).
[read from source]

**What it does not license:**

- **It is not a claim about our designs.** The 378 designs are *other teams'*
  entries. This measures our **scoring and filtering**, applied to a fixed
  pool someone else generated. **Nothing in this project has ever been
  measured against laboratory outcomes for designs it generated itself.** That
  is the biggest single gap in the evidence, and it is not closable without a
  laboratory.
- **We have not reproduced the 0.512.** It is cited from an external
  repository, through project notes that are not committed here. Treat it as
  the honest external counterweight it is, not as a number we can defend line
  by line.
- **53 positives is not many.** Every figure in that report should be read
  with that in mind, which is why confidence intervals are reported throughout
  rather than point estimates.
- **One target.** EGFR is one protein, and a well-studied one. See section 5,
  Q7.
- **It was measured on a scoring configuration that is no longer the
  default.** The benchmark scored every design at a PAE cutoff of 10 with no
  target alignment (`egfr_groundtruth/score_candidates.py:214`); the scoring
  path now matches the organisers at cutoff 15 with an alignment. The cutoff
  part is immaterial — it reorders 1 ranked pair in 378 — but the alignment
  reordered 142 of 378 on the 28-design set it was measured on (section 3.6).
  Whether 0.756 holds under the new configuration has not been re-measured.
  The consequence for the fitted threshold is in section 3.7, and it is the
  more serious half. [reasoned, from two measured inputs]
- **A good AUROC is not a good shortlist.** Over the whole population the
  score ranks binders above non-binders about three-quarters of the time —
  that is what 0.756 means — but at the top 20 specifically, the score alone
  gave 5 real binders against 2.80 expected, which is **not statistically
  significant** (p=0.13, `egfr_groundtruth/REPORT.md` §1). The enrichment that
  is significant comes
  from the whole cascade, not the score alone — which is the next subsection,
  and the reason this is a cascade rather than a sort.

### 4.2 The number the project lives on: 0 → 6 real binders in a 20-design shortlist

The competition caps an entrant at 20 designs per target. So the question that
matters is not an AUROC over hundreds of designs; it is **how many real
binders are in the 20 you would actually submit.**

Run over the **190 held-out designs that no threshold was fitted on**:

| | Survivors | Of which real binders | Shortlist | Real binders on it | Expected by a blind draw |
|---|---|---|---|---|---|
| **Before** (defaults as shipped) | 0 | 0 | 0 | **0** | 2.84 |
| **After** (current defaults) | 37 | 15 | 20 | **6** | 2.84 |

**6 real binders on a full 20-design shortlist, 2.11× what a blind draw from
the same pool gives, p=0.044** (`egfr_groundtruth/CASCADE_AUDIT.md` §4).
[measured]

The "before" number is 0 because **the cascade as it previously shipped
selected no designs at all**, at every cutoff tried. Three stages were
compounding: the cysteine ban, the instability gate, and an `ipsae_min` cutoff
calibrated for a different score population. Relaxing the cysteine rule alone
still returned zero (`egfr_groundtruth/REPORT.md` §5).

**What it does not license:**

- **p=0.044 is a thin result**, on 27 real binders in the held-out half. It
  clears the conventional line and nothing more. Quote it as "better than
  chance, measured once, on one target", not as a demonstrated capability.
- **The in-sample version is inflated and must not be quoted.** The same
  cascade at the same defaults over the whole population selects 20 designs of
  which 11 bind — but one threshold was fitted on part of that population, so
  the number is partly in-sample. The report says so explicitly and directs
  readers to the held-out figure (`egfr_groundtruth/REPORT.md` §4). The train
  half, for reference, gives 7 of 20 — and the gap between 7 and 6 is the part
  of the gain that was fitting rather than signal.
- **The "before" cascade was never run in a real competition.** It is a
  counterfactual on this benchmark, not a submission that failed.
- **The benchmark cascade is not exactly the campaign cascade.** Two stages
  behaved differently there: self-consistency was a no-op (no generator
  backbone exists for designs we did not generate), and the interface stage
  was fed the organisers' own published AlphaFold2 numbers rather than our
  Boltz-2 ones, because those were already paid for
  (`egfr_groundtruth/data/PROVENANCE.md`,
  `egfr_groundtruth/REPORT.md` §4). Two more of the seven stages — spec
  compliance and dedupe — are integrity guards that dropped nothing on this
  dataset, so what the benchmark really exercised was sequence QC, the ipSAE
  threshold, the diversity selection, and an interface stage fed somebody
  else's predictor.

### 4.3 Which part of the pipeline carries the signal

Measured separately, which is the question §9 of `JUSTIFICATION.md` was
reserved to answer:

| Piece | Result |
|---|---|
| Score alone, whole population | AUROC 0.756 [0.689, 0.819] |
| Sequence QC alone | 17.3% binding rate among the 243 designs it passes, against 8.1% among the 135 it rejects, and 14.0% overall (p=0.0091) |
| The retuned filters together (held out) | 37 survivors, **40.5% of them real binders** against a 14.2% base rate |
| Ranking *inside* the survivor pool | AUROC **0.482** — no better than chance |
| The shortlist the pipeline returns | 6 real binders, against 8.11 for a blind draw from the survivor pool and 2.84 from the unfiltered pool |

Read those five rows together, because they tell one coherent story:

**The filters do the work, and the ranking inside the survivors does not.**
An AUROC of 0.482 inside the survivor pool is not a contradiction of 0.756
over the whole population — it is what is left of a score after everything
below its threshold has been removed. The threshold had already extracted the
ranking information. [measured]

That is an uncomfortable result for a pipeline whose output is a *ranked*
list, and it is stated here rather than buried: **on this benchmark, the order
of our top 20 carries no measured signal. Which 37 designs got into the pool
does.**

### 4.4 Two filters were inverted, and the audit found them

Measured alone against real binding outcomes
(`egfr_groundtruth/CASCADE_AUDIT.md` §1):

| Rule | Removes real binders | Removes non-binders | Ratio | p |
|---|---|---|---|---|
| `forbid_cysteine` | 75.5% (40 of 53) | 54.2% | **1.39** | 0.002 |
| `instability_index < 40` | 69.8% (37 of 53) | 45.5% | **1.53** | 0.001 |

Both were removing real binders faster than non-binders. Both are now off
(section 3.7).

**Why it happened is the interesting part.** The cysteine ban is a format
effect: disulfide-stabilised formats — nanobodies and scFvs — carry conserved
cysteines that a designed miniprotein usually does not. A rule written with
miniproteins in mind rejected three quarters of the molecules that
demonstrably worked. And several of the real binders it removed are
scFv/fusion constructs with flexible linkers, which the instability index is
known to score harshly regardless of real stability.

**What it does not license:**

- **It is not a claim that developability filtering is wrong.** One rule in
  that stage, `require_even_cysteines`, is the cleanest positive result in the
  whole audit: it removes 0 of 53 real binders and 14.5% of non-binders.
  Another, `max_hydrophobic_run`, earns its place — deleting it drops the
  held-out survivor binder rate from 40.5% to 29.8%.
- **It is not evidence that our generated designs have the same property.**
  The dataset is other teams' designs, in a format mix we do not share.
- **The expression trade is real and priced**, not waved away (section 3.7).

### 4.5 Two generation paths, and an agreement that predicts nothing

Everything in section 3.5 says what the two paths' agreement *is not*. This
measurement asks whether it is useful anyway.

**What "convergent" means here:** per design, the highest similarity between
that design and any design the other path produced. Per design, because that
is how the heuristic is applied — promote *this* candidate. Similarity is
measured two ways, with the two measures the pipeline already uses when
selecting: sequence identity, and structural TM-score between the refolded
binder chains (`cross_generator/convergence.py`).

**One thing had to be controlled for, and it is large.** The 219-design pool is
five (path, format) cells, and they are not alike: median `ipsae_min` runs
from 0.180 for one cell to 0.549 for another. That alone can produce a
pool-wide correlation no cell contains. So every statistic is reported both
pooled and within cell.

| | Pooled, all 219 | Within cell |
|---|---|---|
| by sequence identity | ρ = **+0.250** [+0.126, +0.367] | ρ = **−0.004** [−0.134, +0.135], p = 0.95 |
| by structural TM-score | ρ = **+0.398** [+0.288, +0.507] | ρ = **+0.014** [−0.120, +0.138], p = 0.84 |

(**Spearman's ρ** measures how well two rankings agree: −1 exactly reversed, 0
unrelated, +1 identical.)

**The answer is no.** Within designs that are actually comparable, a design's
similarity to the nearest thing the other path produced is unrelated to its
score. And the pooled number is not even surprising: shuffle the scores
*within* each cell — destroying any within-cell association while keeping the
cells as they are — and a pooled ρ at least as large as +0.250 comes back 56%
of the time over 20,000 permutations (`cross_generator/results.json`).
[measured]

Three checks that the null is not an artifact of our own choices, all
committed: nearest neighbour **inside** a design's own path predicts score no
better (ρ = −0.018 sequence, −0.093 structure); against other outcome scores
(`iptm`, `pdockq`) within-cell ρ stays between −0.102 and −0.002; and
requiring the counterpart to carry the same format label gives −0.065 and
−0.045.

**What it does not license:**

- **It says nothing about two genuinely independent proposers.** This is a null
  under cross-method consistency, which is the weaker test. It does mean the
  heuristic cannot be used to *recover* the independence we do not have.
- **The outcome variable is a confidence score, not a binder.** A null against
  the score is a null about the score. Convergence could still track something
  the score cannot see.
- **The refinement search did not run** (section 3.4), so this measures
  agreement between two searches, not agreement involving the gradient-refined
  path.
- **219 designs, one campaign, one target.** The interval rules out anything
  stronger than |ρ| ≈ 0.14 within a cell; it does not rule out a weak effect.

### 4.6 Ranking by score alone collapsed the structural variety: 22 folds → 1

On the pilot's 219 scored designs:

| Over the pilot's 219 scored designs | Distinct structural folds |
|---|---|
| The whole scored pool | **22** |
| The top 20 by score | **1** |

(A pilot measurement of 2026-11-28; the population it describes is named
below.) [measured]

This is the direct evidence for the claim section 3.8 rests on. A score
ranking did not merely reduce fold variety on this run, it removed it.

**What it does not license, and this one needs a careful caveat.** The figure
is measured over the **219 scored designs before the quality cascade**, not
over the 10 that survived it — so "top 20" there is a slice of the scored
pool, not a shortlist the pipeline would have submitted. And the computation
lives with the run record rather than in this repository: the campaign's 219
predicted structures are 24 MB and are not committed, the fold pass needs the
optional `tmtools` package, and every committed run record reports fold
diversity as "not computed" (`submission/PITCH.md` §2.4,
`out/pdl1_demo/funnel.json`). **So this number cannot be recomputed from committed
files.** Quote it as a measurement from the pilot, name its population, and do
not present it as reproducible from the repository alone.

A related figure that is sometimes quoted alongside it — roughly 0.019 of
collection mean given up per additional sequence family against roughly 0.141
per additional fold — carries the same limitation and is explicitly marked
pending in `submission/PITCH.md` §2.4. What a reader **can** reproduce in one
command is the shape of the trade on the committed synthetic record:
`make set-size-curve` finds sequence-cluster coverage saturating at 13
designs, so sizes 14–20 add no cluster and cost 0.0125 of collection mean
between them (`submission/PITCH.md` §2.4). That record is placeholder data, so
it demonstrates that the measurement works rather than describing a real
campaign. [measured, on synthetic data]

### 4.7 How big a campaign should be: 660 candidates, from one measurement

The only input that sets campaign size is the fraction of generated candidates
that survive the whole cascade. The pilot measured it: **219 candidates in, 10
out — 4.57%** (`targets/pdl1.yaml`). So the budget is arithmetic rather than a
round number someone liked:

```
required = ceil(shortlist × headroom / survival_rate)
         = ceil(20 × 1.5 / 0.046)          = 653 candidates
total                                      = 660
  ├── 594  BoltzGen — the wide path  (330 miniprotein / 132 peptide / 132 nanobody)
  └──  66  Mosaic   — the deep path
```

**Headroom is 1.5 rather than 1.0 because the survivor count is a binomial
draw, not a quotient.** At the bare expectation of 435 candidates the standard
deviation is 4.3 survivors, so about half of all runs would finish *under* the
20-design cap. 1.5 puts 20 roughly two standard deviations below the
expectation. [reasoned, from a measured rate]

This is also deliberately **not** BoltzGen's own 10,000–60,000 production
recommendation: that is tuned for a different objective than a 20-design
submission judged on quality and diversity, and the organisers' own guidance
says a few hundred. 660 lands in that band because the measurement put it
there (`docs/TOOL_FACTS.md` §2, `targets/pdl1.yaml`).

**What it does not license:**

- **No campaign has been run at 660.** The dispatch is proven at the pilot's
  219; what exists for 660 is a validated, costed plan — 10 shards, 10 at a
  time, nothing waiting (`docs/JUSTIFICATION.md` §3). [honest limit]
- **The rate it assumes is already behind the code.** 0.046 was measured
  *before* the filter retune that moved the held-out shortlist from 0 real
  binders to 6. The retune should raise the survival rate and lower the
  budget, but the new rate has not been measured, so the configuration
  deliberately still carries the old one — which over-provisions rather than
  under-provisions, and `make validate` prints which rate a run assumed.
- **It is a rate over a pool the generator had already ranked and
  truncated**, not over everything it generated (`docs/JUSTIFICATION.md` §3).

### 4.8 What it actually cost

| What | Measured |
|---|---|
| The 219-candidate pilot, end to end | **$22.29**, about **10¢ per candidate** (7.5¢ generation, 2.7¢ scoring) — `targets/pdl1.yaml` |
| Generation throughput | 50 BoltzGen designs in **28.3 minutes** — `docs/JUSTIFICATION.md` §8 |
| The 400-design EGFR benchmark scoring run | 75.6 minutes wall time, 16 concurrent containers, 0 errors, **upper bound $79.57** — `egfr_groundtruth/REPORT.md`, "Cost" |
| A 660-candidate campaign, projected | about **$67** at the pilot's per-candidate rate — `targets/pdl1.yaml` |
| Peak GPU memory, scoring | 8.13 GiB on the largest case folded (a 578-residue target plus a 120-residue binder) — 10% of one 80 GiB H100 — `docs/GUIDE.md` §2.4 |

Two caveats on cost. The EGFR figure is an **upper bound** that assumes every
container was busy for the full wall time, because the platform's CLI does not
expose per-container billed seconds. And per-design scoring cost varies with
batch size and with how it is accounted: 2.7¢ on the 219-design pilot against
roughly 8.6¢ when a 10-design run is costed as both containers busy throughout
(`egfr_groundtruth/REPORT.md`, "Cost"). Quote the run, not a universal rate.

One memory result worth keeping, because it closes off a whole class of worry:
across seven targets from 92 to 578 residues, scoring never used more than a
tenth of one H100, and extrapolating the fit puts the 80 GiB ceiling somewhere
near a **2,800-residue** target. So a competition target arriving at short
notice is very unlikely to need cropping, and `make score-memory` answers it
for two minutes of GPU time rather than a guess (`docs/GUIDE.md` §2.4).
[measured, with the extrapolation marked as an extrapolation]

### 4.9 The positive control: a shuffled sequence outscores a known binder

The cheapest possible sanity check on a scoring function: take a molecule that
really does bind the target, take versions of it with the letters shuffled —
which holds length and amino-acid composition exactly constant while
destroying the fold — and see whether the score can tell them apart.

The repository has that control committed for the demo target: the real PD-1
ectodomain (PD-L1's natural receptor, read out of the solved co-crystal)
against five shuffles of it (`control/README.md`). It has now been run through
the unmodified scoring path, both with and without the target alignment:

| | True positive | Negatives (mean) | Negatives (max) | Margin: TP − best negative |
|---|---|---|---|---|
| no alignment | 0.030386 | 0.042314 | 0.096394 | **−0.066008** |
| with alignment | 0.822960 | 0.594860 | 0.889083 | **−0.066123** |

**Read the last column.** It is negative in both conditions: **a shuffled
sequence scores higher than the real binder, either way.** The alignment
raises the known binder by +0.793 and the shuffles by +0.553 on average, so
everything moves up together and the discrimination margin does not change
(`docs/TOOL_FACTS.md` §1). [measured]

This is the single most deflating number in the project, and it belongs in the
open rather than in a footnote. Three things follow:

1. **It is the reason the alignment is described as buying comparability, not
   accuracy.** A change that raises every score by half a point and separates
   nothing is a change of units, not of insight.
2. **No threshold rescues it.** At the shipped 0.0795 the alignment admits all
   six controls; without it the real binder is rejected while two shuffles are
   admitted. At the published 0.61, three of five shuffles pass with the
   alignment and nothing passes without it. Neither setting discriminates on
   this control.
3. **It is not the whole story, and the direction of the whole story is
   better.** On 378 designs with real laboratory outcomes the same score
   separates real binders from non-binders at AUROC 0.756 (section 4.1). A
   control with one positive and five negatives, one target and one fold each,
   against a per-design noise floor of ±0.2, cannot overturn that — and the
   margin's agreement to four decimal places between the two conditions is
   coincidence, not precision.

**What it does not license:** it is one true positive. It does not establish
that the score is worthless, and `control/README.md` says plainly what it can
answer — whether this scoring distinguishes a known real binder from an
arbitrary sequence of the same composition — and what it cannot. The honest
summary is the one the repository itself reaches: this control did not detect
discrimination, the 378-design benchmark did, and the benchmark is the better
instrument.

### 4.10 Everything in section 4, in one paragraph you can say out loud

Our scoring path separates real binders from non-binders better than chance on
378 laboratory-tested designs (AUROC 0.756), where the raw published measure
was at chance (0.512). Our retuned filter cascade puts 6 real binders on a
20-design shortlist against the 2.84 a blind draw gives, on held-out data,
p=0.044 — up from 0 before an audit found two filters that were removing real
binders faster than non-binders. The filters are doing that work; the ranking
*inside* the surviving pool is at chance, and the diversity requirement costs
us 2 of the 8 binders a pure score cut would have kept. All of it is one
target, 53 positives, other teams' designs, and a score that measures a
model's confidence rather than binding. **None of it predicts that any
specific design we submit will bind.**

---

## 5. The hard questions

Written as question and answer, with the uncomfortable ones included. If you
are asked something not here, the honest answer is usually one of these three:
*it is one target and 53 positives*; *the scorer is held out from designing but
not from selecting*; or *we measured that and it did not work, and here is the
number*.

**Q1. Why trust a score that a published benchmark found to be at chance?**

We do not trust it; we measured it. The 0.512 figure tested the **raw score**.
This pipeline is not a raw score: it is a refold by a model that wrote none of
the sequences, scored with the stricter of two asymmetric directions, then a
cascade of independent checks. Measured on 378 designs with real laboratory
outcomes, our own scoring path reaches AUROC 0.756, confidence interval
[0.689, 0.819], which clears chance. And the thing we actually care about — how
many real binders land in a 20-design shortlist — is 6 against 2.84 expected,
on held-out data.

Then the limits, in the same breath: 53 positives, one target, other teams'
designs, and the score still measures a model's confidence rather than
binding. We never present a shortlist as a prediction.

**Q2. Isn't 0.756 just the result of tuning on the same data?**

No, and the discipline is auditable. AUROC 0.756 in section 4.1 is a property
of the **unmodified score** over the whole labelled population — nothing was
fitted to produce it. Exactly one threshold was fitted (`ipsae_min`), on the
188-design train half, and every enrichment number is quoted from the
190-design held-out half that no fitting step saw. For comparison, the train
half gives 7 binders of 20 where held-out gives 6: that gap is the part of the
gain that was fitting, and it is published rather than hidden. The in-sample
figure of 11 of 20 exists in the report with a warning not to quote it.

**Q3. p=0.044 and 53 positives. Isn't that one coin flip away from nothing?**

It is a thin result and we say so. Two things make it worth stating anyway.
The before/after comparison is not marginal — the previous configuration
selected **zero** designs at every cutoff tried, so the change is between "no
submission at all" and "a full shortlist at twice chance". And the two
decisions that mattered most are not fitted numbers: they are rules the
laboratory evidence directly contradicts, each with p≤0.002 measured on the
whole labelled pool rather than on a half.

What would settle it: the same measurement on a second published dataset
against a different target. That has not been done.

**Q4. You have two generators that share a component. Is that two methods or
one?**

One proposer with two searches, and we say that before anyone asks. Mosaic's
generation path *is* BoltzGen diffusion; what differs afterwards is the
sequence-assignment model, the selection pressure, the weights, and — in the
mode that has not run yet — a gradient search instead of rejection sampling.
Any claim that two independent models agreed would be false and a reviewer who
reads the imports would find it in a minute.

We also tested the thing people actually want from two generators, namely
"promote what both find". It predicts nothing: within-cell ρ = −0.004 by
sequence and +0.014 by structure on 219 designs, and the positive pooled
correlation is fully explained by the cells having different score
distributions. So no promotion rule went into selection.

**Q5. Your scorer is "held out". Is it?**

Held out from **designing**, not from **selecting**. Boltz-2 wrote none of
these sequences — that part is true and worth having. But BoltzGen's internal
filter ranks its own output on Boltz-2-derived numbers, Mosaic ranks its
refolds on a Boltz-2 loss, and our gradient refinement optimises a
Boltz-2-derived score directly. Candidates arrive already selected to make
Boltz-2 confident. This is the single biggest caveat on every number we report
and it is stated in the README, the guide, the justification and the scoring
module's own docstring.

**Q6. Then why not add a third, genuinely independent scorer?**

It was investigated and three candidates were examined (Protenix, OpenFold3,
AlphaFold2). The decisive argument is that a third score is **another member
of the same family of measurement** — "does a structure-confidence model feel
sure about this interface" — and that family has been measured against reality
and found weak. If the family is weak, two or three of its members agreeing
measures consistency, not correctness. Worse, the agreement is partly
manufactured: Boltz-2, BoltzGen, Protenix, OpenFold3 and AlphaFold2 all
descend from the same lineage of ideas, and models that share ancestry can
share blind spots (`docs/JUSTIFICATION.md` §5).

The honest amendment: that decision was taken when the project believed it
already had two scorers, and it has since been established that it has one. So
the question is genuinely open. Two commitments stand — if a scorer is added,
aggregate by **rank** rather than raw value, because different models have
different scales; and the "minimum of two predictors" argument will not be
presented as implemented until there are two predictors.

The strongest argument against our own position, stated because a judge will
think of it: the rubric rewards showing *how the team filtered*, and a
visible, honestly reported third fold is a legible signal of diligence in a
way "we took the minimum of two scores" is not.

**Q7. EGFR is one target. What can that possibly tell you about a target you
have not seen?**

Less than we would like, and the distinction worth drawing is between
**mechanisms** and **magnitudes**.

Mechanisms transfer. "A blanket cysteine ban removes disulfide-stabilised
formats" is a statement about chemistry and format, not about EGFR. "A
threshold calibrated on one score population does not transfer to another" is
a statement about calibration. "An instability index does not predict
expression" is a statement about that index. Those are the findings that
changed the pipeline.

Magnitudes do not transfer. AUROC 0.756, the 2.11× enrichment, 40.5% survivor
binder rate — all of those are EGFR numbers, on other teams' designs, in their
format mix. The fitted threshold 0.0795 is the most target-specific thing in
the configuration, and we flag it as such.

What we refuse to do is tune anything to one protein. The only configured
target in the repository is a documented placeholder, and the real campaign
template deliberately will not load until a real structure is dropped in.

**Q8. What if the real target behaves differently from anything you tested?**

Four specific ways it might, and what each would do:

- **A glycan** (a branched sugar chain attached to the protein's surface, very
  common on the cell-surface and viral proteins these competitions draw from)
  sitting on or beside the chosen patch changes the surface a binder would
  meet. Every generator here is **blind** to it: non-protein material is
  dropped before anything runs. The validator detects glycosylation motifs,
  reports what it discarded, and warns when a hotspot is within bonding
  distance of discarded material — but that distance is covalent, so a sugar
  hovering a few Ångström above a hotspot and sterically blocking it is not
  flagged (`docs/JUSTIFICATION.md` §6, `submission/PITCH.md` §4).
- **The scoring step cannot see a sugar even if we included one**, and the
  mechanism is exact: Boltz-2 writes every sugar atom as a non-polymer atom
  with a null chain position, and the scoring script returns nothing for such
  atoms at its first parsing step. There is a cheaper correct answer than
  patching that script — report Boltz-2's own interface confidence for the
  binder-sugar pair as a separate, clearly labelled diagnostic — and it must
  never be blended into `ipsae_min`, which has a different calibration
  (`docs/JUSTIFICATION.md` §6). [read from source plus one measured test]
- **A large or multi-domain target** costs scoring memory. Measured: nothing
  in the 92–578 residue range needs cropping, and the ceiling is thousands of
  residues away (section 4.8). If it is ever a real question,
  `make score-memory` answers it for two minutes of GPU time.
- **A functional objective our score has no term for.** Each challenge is
  judged on target-specific laboratory objectives — pH-selective binding,
  cross-reactivity, receptor activation. This pipeline optimises a general
  interface-confidence score with **no term for any of them**. A set that
  ranks well here can still miss what a given challenge actually rewards
  (`submission/PITCH.md` §4). That is a real gap, not a hedge.

**Q9. You deleted two filters after seeing laboratory data. Isn't that
cheating?**

The question to answer carefully, because "we changed our filters until the
numbers improved" would be exactly the wrong thing to have done.

Three defences. First, **neither change is a fitted number.** `forbid_cysteine`
was switched off because 40 of the 53 designs that demonstrably bound contain
a cysteine; `instability_index` was switched off because it shows no
discrimination on expression, the only outcome it claims to predict. Those are
rules contradicted by evidence, not knobs turned toward a target.

Second, **the thresholds that could not be shown to separate anything were
left alone.** `gravy`, `max_hydrophobic_run` and `instability_index` all fail
the train-half separation test, and none of them acquired a fitted cutoff.
`iptm` passes the test, was fitted, and was deliberately **not shipped**
because it duplicates a signal the cascade already applies.

Third, **the cost of each change is published** rather than netted out: the
cysteine decision accepts an 8.9%-versus-0.6% expression risk; `gravy` is kept
but explicitly must not be claimed as a working filter; the selection step is
named as the pipeline's largest remaining loss and left unchanged because
changing it would need its own held-out discipline.

**Q10. Your own measurement says the ranking inside the survivors is at chance
(AUROC 0.482). So what is the ranked list for?**

Honest answer: on that benchmark, the **order** of the final 20 is not
evidence of anything, and we should not pretend otherwise. What the score did
was decide which designs got into the pool at all — and that is where the
enrichment lives (40.5% binders among survivors against a 14.2% base rate).

Two reasons the ranked list still has a job. The submission asks for a set,
not an order, and the mean score across the set is what entrants are ranked
on, so the score still determines which designs are in. And the CSV's ordering
is how a human reads the evidence: every row carries its scores, its
quality flags, its cluster and its selection reason, so a reviewer can see
*why* a design is there. Nothing in the deliverable claims row 1 is more
likely to bind than row 6.

**Q11. Your diversity rule costs you real binders. Why keep it?**

Measured cost: a strict top-20 by score inside the held-out survivor pool
holds 8 real binders; our diversity-aware selection holds 6. We keep it for
two reasons that are about how designs actually reach a laboratory. The
selection onto the test plate explicitly rewards novelty and diversity, and
with ~375 shared slots across all entrants there is no guarantee any one
entrant's design gets tested at all — so a set concentrated on one binding
mode is penalised exactly where it costs most. And 20 variants of one idea is
one bet; 20 spanning distinct folds is twenty.

The trade is a judgement, not a measurement, and it is reversible by
configuration if a round's rules make the collection mean decisive. The
measured collapse in section 4.6 — top 20 by score holding 1 fold where the
pool held 22 — is why we think the judgement is the right way round.

**Q12. What stops a numbering mistake wasting the whole campaign?**

A hard gate that refuses to let any paid stage start, and which prints back
the **residue identity** it resolved for every hotspot so a human can eyeball
it (section 3.1). It is the only defence, because the failure is otherwise
completely silent: the run finishes, scores well, and is aimed at the wrong
patch. It has produced real refusals on real structures, including a buried
hotspot at the centre of a textbook binding patch.

**Q13. Why only a few hundred candidates when the tool's default is 10,000?**

Because the number is derived from the one measurement that sets it — the
cascade's survival rate — rather than from the tool's default or from a round
figure (section 4.7). The tool's default is tuned for a different objective:
a large design library, not a 20-design submission judged on quality and
diversity. And the organisers' own guidance says a few hundred. 660 is in that
band because the arithmetic put it there. It costs about $67; the pilot's
219 cost $22.29.

**Q14. Is any of this actually novel?**

Not the architecture. Two generators plus a refold by a model that wrote
neither sequence is not new, and the pitch does not claim it is. What is
unusual is how much of it has been measured rather than assumed: every
quantity reported has been traced to the code that produces it; the places
where upstream documentation disagrees with upstream code are written down;
and the places where **our own** earlier claims disagreed with reality are
written down too, struck through rather than deleted. The genuinely novel
component — gradient refinement directly against a differentiable interface
score — is implemented and has not yet produced a measured result, and we say
so.

**Q15. What did running it on real hardware teach you that tests did not?**

Sixteen real defects, none of them visible to a test suite that was passing at
the time (`docs/JUSTIFICATION.md` §8). A container image that had never
successfully built because of a dependency conflict. A missing GPU-kernel
dependency that failed every scoring call. The generator returning numeric
columns as strings, so arithmetic downstream silently did the wrong thing.
Binder length computed from the whole complex rather than the binder. The
lesson, in one line: **a passing test suite says the modules are well-formed,
not that a run works.** The suite is now at 1,007 passing tests and 12 skipped —
and that is still what it says.

**Q16. Can your score even tell a real binder from a shuffle of the same amino
acids?**

On the one control we have run: **no.** The real PD-1 ectodomain against five
shuffles of itself scores *below* the best shuffle, both with and without the
target alignment, by a margin of about −0.066 either way (section 4.9). We
report it because it is the cheapest check anyone could think to run, so
hiding it would be both dishonest and futile.

Three qualifications, none of which make it comfortable. It is one positive
and five negatives, one target, one fold each, against a per-design noise
floor of ±0.2 — so it establishes a direction, not a magnitude. Shuffled
sequences will not fold at all, so the control tests "folds versus does not
fold" rather than the ranking task the pipeline actually performs. And on the
instrument that can answer the question properly — 378 designs with real
laboratory outcomes — the same score does separate binders from non-binders,
at AUROC 0.756. If someone asks which to believe, the honest answer is the
378-design benchmark, and the honest addition is that a scoring function that
fails this control is not one to trust a single row of.

**Q17. What single result would make you abandon this approach?**

A second published laboratory dataset, against a different target, on which
the full cascade's held-out top-20 enrichment is at chance. That would say the
one positive result we have is an EGFR artifact. The commitment to report that
outcome was made before the first result existed, which is the only time such
a commitment is worth anything — and it is on record in
`docs/JUSTIFICATION.md` §7 and in the `egfr_groundtruth` report that was
written to the same rule.

**Q18. What is the one thing you would want a judge to remember?**

That every number in this project names the file it came from, and several of
those numbers are negative results about our own work: two filters we shipped
were inverted, two thresholds we configured never fired, the second predictor
we designed around does not exist, our two generators share a proposer, their
agreement predicts nothing, and the ranking inside our own shortlist is at
chance. A pipeline that found those things about itself is a pipeline whose
positive results are worth something.

---

## 6. Glossary

**amino acid** — one of the 20 standard chemical units a protein chain is
built from; written as one letter.

**AUROC / AUC** — one number for how well a score separates two groups. 0.5 is
a coin flip, 1.0 is perfect. Read as "the chance a random real binder scores
above a random non-binder".

**author numbering** — the residue numbers printed in a structure file and
quoted in papers, chosen by the depositing laboratory. Compare *sequential
numbering*.

**backbone** — the physical shape of a protein chain, before amino-acid
identities are decided.

**binder** — a small protein designed to stick to a chosen spot on a larger
target protein.

**BLI (Bio-Layer Interferometry)** — the laboratory assay behind this
project's ground-truth data: a kinetic binding measurement that yields a KD,
or no fit at all when nothing binds.

**Boltz-2** — the structure predictor used to refold and score every
candidate. It wrote none of the sequences, but both generators were already
selecting against its numbers.

**BoltzGen** — the generative model behind both generation paths.

**cluster** — a family of similar sequences. Here, sequences at or above 60%
identity are treated as one family.

**developability** — whether a design can actually be made: does it express,
dissolve, and survive storage.

**diffusion** — a generation method that starts from noise and repeatedly
cleans it into a plausible structure.

**ESMFold2** — a different structure predictor. The intended second scorer;
it exists in no released version of the generator we run, so the column
designed for it is empty on every real row.

**fold group** — a set of sequence clusters whose predicted structures
superimpose at TM-score ≥ 0.5, i.e. the same shape wearing different
sequences.

**GRAVY** — a sequence's average water-repulsion.

**held out** — not used in producing the thing being judged. Here, always ask
*held out from what*: our scorer is held out from designing, not from
selecting.

**hotspot** — a residue on the target's surface we want the binder to touch.

**hydrophobic run** — a stretch of consecutive water-repelling residues; long
runs are associated with clumping.

**instability index** — a published arithmetic score predicting whether a
protein survives in solution; conventionally failing above 40. Deleted from
this pipeline's gates on laboratory evidence.

**interface** — the surface where two proteins touch.

**inverse folding** — choosing an amino-acid sequence likely to fold into a
given backbone.

**ipSAE** — an interface-specific confidence score built from PAE, 0 to 1,
higher better. Published rule-of-thumb threshold for "looks like a real
interface": 0.61.

**ipsae_min** — the lower of the two asymmetric ipSAE directions, computed by
binder/target **role** rather than by chain letter. This pipeline's headline
score.

**ipTM** — an older, broader interface-confidence number from the same family.

**KD (dissociation constant)** — how tightly two molecules stick; a
concentration, smaller means tighter.

**liability motif** — a short sequence pattern known to cause a chemical
problem during manufacture or storage.

**miniprotein** — a small, compact, rigid designed protein, here 55–85
residues.

**Modal** — the service the GPU stages are dispatched to.

**Mosaic** — the deep generation path: BoltzGen backbones, SolubleMPNN
sequences, and optional gradient refinement against a differentiable ipSAE.

**MSA (multiple-sequence alignment)** — a file of related sequences that
sharpens a structure prediction. The organisers' pipeline supplies one for the
target; ours does not.

**nanobody** — the single-domain binding part of a camelid antibody, here
115–130 residues.

**PAE (predicted aligned error)** — a structure predictor's own estimate, in
Ångströms, of how wrong it might be about where one residue sits relative to
another. Lower is more confident.

**peptide** — a short, floppy binder, here 14–28 residues.

**positive control** — a sequence known to bind, run through the pipeline
unchanged to see where the score puts it. Here: the real PD-1 ectodomain
against five shuffles of itself (section 4.9).

**refold** — predicting a designed complex from scratch with a model that did
not design it, then scoring that prediction.

**relSASA (relative solvent-accessible surface area)** — how exposed a residue
is, 0 buried to 1 exposed. Below 0.15 the validator refuses to aim at it.

**residue** — one position in a protein chain; one amino acid.

**scFv** — an antibody fragment of two domains joined by a linker. Refused
here: neither upstream tool supports it.

**scRMSD (self-consistency RMSD)** — how far, in Ångströms, a refolded
backbone drifts from the shape the generator intended. Lower is better.

**sequential numbering** — residue position counted from the start of the
observed chain: 1-based for BoltzGen, 0-based for Mosaic.

**SolubleMPNN** — an inverse-folding model biased towards sequences that
dissolve rather than clump.

**Spearman's ρ** — how well two rankings agree: −1 reversed, 0 unrelated, +1
identical.

**structure predictor** — an AI model that guesses the 3D shape a sequence
folds into, and reports its own confidence.

**survival rate** — the fraction of generated candidates that clear the whole
filter cascade. Measured at 4.57% on the pilot; the one number that sets
campaign size.

**target** — the protein a binder is designed against.

**TM-score** — how well two 3D structures superimpose, 0 to 1. 0.5 is the
standard "same fold" cutoff.

---

## 7. Where every number here comes from

Three classes of figure in this document are **not recomputable from committed
files**, and anyone defending the work should know which. The first
end-to-end run's artifacts — the 28 → 1 funnel, the −0.38 disagreement, the
per-design table — are preserved with the run record rather than committed
(`docs/JUSTIFICATION.md`, Appendix). The pilot's cost and survival rate are
recorded in `targets/pdl1.yaml`'s own comments. And the fold-collapse figure
needs the pilot's uncommitted structures (section 4.6). The EGFR benchmark,
the convergence study and the GPU-memory sweep **are** recomputable: their
inputs, their code and their outputs are all committed.

| Claim | Source |
|---|---|
| 14.0% base rate; 53 binders of 378; 22 never expressed | `egfr_groundtruth/REPORT.md`, "Sample size"; `egfr_groundtruth/data/PROVENANCE.md` |
| AUROC 0.756 [0.689, 0.819]; top-K enrichment table | `egfr_groundtruth/REPORT.md` §1 |
| Raw ipSAE AUC 0.512 | external: `binder-bench`, cited via `docs/TOOL_FACTS.md` §4. Not reproduced here |
| Sequence QC alone: 17.3% vs 8.1%, p=0.0091 | `egfr_groundtruth/REPORT.md` §3 |
| Held-out 0 → 6 binders, 2.11×, p=0.044; 37 survivors, 15 binders | `egfr_groundtruth/CASCADE_AUDIT.md` §4 |
| Blind draw from survivor pool 8.11; strict top 20 = 8; AUROC over survivors 0.482 | `egfr_groundtruth/CASCADE_AUDIT.md` §4a |
| Per-rule ratios and p-values (cysteine 1.39/0.002, instability 1.53/0.001, iptm 0.37, even-cysteines 0.00, hydrophobic run 0.83) | `egfr_groundtruth/CASCADE_AUDIT.md` §1 |
| Expression audit (48.9% vs 54.5%; 8.9% vs 0.6%) | `egfr_groundtruth/CASCADE_AUDIT.md` §2, §7 |
| Threshold decisions; train AUROCs; `iptm` fitted-not-shipped; Spearman 0.786 | `egfr_groundtruth/CASCADE_AUDIT.md` §3 |
| Shipped filter values (`ipsae_min` 0.0795 etc.) | `pipeline/config.py`, `targets/pdl1.yaml` |
| Cascade stage order and funnel reporting | `pipeline/selection.py` |
| Selection phases, cluster/fold caps, TM-score 0.5 | `pipeline/diversity.py`, `pipeline/config.py` |
| First end-to-end run: 28 → 1 funnel, QC reason counts, −0.38 correlation, per-design table | `docs/JUSTIFICATION.md` §2 |
| Spearman 1.0000 / 20-20 overlap vs the organisers' pipeline; `.min()`-over-one-row finding | `docs/JUSTIFICATION.md` §1 |
| ipSAE asymmetry, 0.448952/0.866498 example, `ipsae.py` traps, 0.61 threshold | `docs/TOOL_FACTS.md` §1, §4 |
| PAE cutoff and target-alignment effects (+0.000000 / 1 pair; +0.289843 / 142 pairs) | `docs/TOOL_FACTS.md` §1; `targets/pdl1.yaml` `scoring:` |
| The ±0.202 re-fold noise floor, and no seed by default | `docs/TOOL_FACTS.md` §6 |
| Positive control: 0.030386 / 0.042314 and 0.822960 / 0.594860, margin −0.066 both ways | `docs/TOOL_FACTS.md` §1; `control/README.md` |
| The benchmark scored at cutoff 10 with no alignment | `egfr_groundtruth/score_candidates.py:214` |
| No ESMFold2 in any release (28 artifacts, 14 versions) | `docs/TOOL_FACTS.md` §2 |
| Convergence nulls, pooled vs within-cell ρ, permutation p=0.56, controls | `cross_generator/README.md`, `cross_generator/results.json`, `docs/JUSTIFICATION.md` §4 |
| 22 folds in the pool, 1 in the top 20 by score (219 designs) | Pilot measurement, 2026-11-28 (§3.8 above). Not recomputable from committed files |
| 0.019 / 0.141 per-cluster cost; 0.0125 over sizes 14–20 | `submission/PITCH.md` §2.4 (first two marked pending) |
| Budget arithmetic: 4.57% survival, 660 candidates, 594/66, headroom 1.5 | `targets/pdl1.yaml`, `pipeline/config.py`, `docs/JUSTIFICATION.md` §3 |
| Costs: $22.29 pilot, 28.3 min for 50 designs, $79.57 upper bound, ~$67 projection | `targets/pdl1.yaml`, `docs/JUSTIFICATION.md` §8, `egfr_groundtruth/REPORT.md` |
| GPU memory sweep and the ~2,800-residue extrapolation | `docs/GUIDE.md` §2.4 |
| Numbering trap, validation output, buried-hotspot refusals, discarded material | `docs/GUIDE.md` §3, §4, §5; `docs/TOOL_FACTS.md` §5 |
| Sixteen defects found by running on hardware | `docs/JUSTIFICATION.md` §8 |
| 1,007 tests passing, 12 skipped | `docs/GUIDE.md` §4; `make test`, re-run here 2026-11-29 |
| Competition shape: 20 cap, ~375 plate slots, closed windows | `docs/JUSTIFICATION.md` §3, §7 |
| The four judged criteria | `docs/JUSTIFICATION.md`, opening table; `submission/build_bundle.py` |
