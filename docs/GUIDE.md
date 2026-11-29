# Getting started (no biology background required)

This is the full walkthrough. Read it top to bottom the first time; after
that, use the headings to jump to whatever you need.

If you only read one thing, read [the numbering trap](#3-the-numbering-trap-read-this-before-you-run-anything),
because it is the way to lose a GPU bill to a run that quietly does the wrong
thing.

---

## 1. What this pipeline does

You give it a protein and a handful of residues on its surface you want a new
small protein ("binder") to stick to. You don't have to already have the
protein's structure sitting on your disk — it can be fetched straight from a
public database by its 4-character identifier. And you don't have to already
know the residues either — if you know a protein your target naturally binds
(a "partner"), the pipeline can work out the contact residues for you from a
solved structure of the two together. Not knowing which residues to aim at is
the single most common reason someone can't get started with a pipeline like
this one, so this matters more than it might look.

Two generation paths — called **BoltzGen** and **Mosaic** — each propose
hundreds of candidate binder sequences aimed at that spot. Every single
candidate is then re-checked by a separate AI model — one that did not write
the sequence — which predicts whether that candidate would actually fold up
against your protein and scores how confident it is. The candidates
are grouped into families of similar sequences so the final list isn't the
same idea repeated fifty times, and the single best design from each family
is written out.

The two paths are **not** two independent models. They share a backbone
proposer — Mosaic builds its backbones with BoltzGen — and differ in what
they do afterwards, so agreement between them is cross-method consistency
rather than independent corroboration. The re-folding model (Boltz-2) wrote
none of these sequences, but both paths already used it to pick their own
candidates, so it is held out from *designing* and not from *selection*.
And the ranking rests on that one predictor: the second score the
`ipsae_consensus` column was designed around exists in no released
BoltzGen, so it is empty on every real row (§6).
[`JUSTIFICATION.md`](JUSTIFICATION.md) §1 and §4 set out all three
exposures, the measurements behind them, and what genuinely differs between
the two paths.

What comes out the other end is one CSV spreadsheet: the top 50 candidate
binders, ranked, with every score and quality check recorded as a column, so
you — or anyone reviewing the submission — can see not just *what* was picked
but *why*.

Nothing here claims any of these 50 designs will actually bind your protein in
a lab. See [section 8](#8-the-honest-limit-this-ranks-it-does-not-predict) for
exactly what the ranking can and can't tell you, before you read too much
into row 1.

---

## 2. The two things you have to supply

### 2.1 A structure for your target protein

This is a 3D model of your protein — data that says where every atom in it
sits in space, normally stored as a `.pdb` or `.cif`/`.mmcif` file. You get
one of these one of two ways:

**Fetch it by database identifier (the easy way).** If your protein already
has a solved structure, it's almost certainly in the
[RCSB PDB](https://www.rcsb.org/), identified by a short 4-character code
(e.g. `4ZQK`). `run.py init --pdb <id> --chain <chain>` downloads it for you
— no file to find or place by hand:

```bash
.venv/bin/python run.py init targets/mine.yaml --pdb 4zqk --chain A --hotspots 56,113,122,123,124
```

This writes the fetched structure to `targets/structures/4zqk_A.cif`,
keeping **only** the chain you asked for (see the warning below for why).
Behind the scenes it goes through the EBI/PDBe mirror rather than
`files.rcsb.org` directly — same data, different server, because the RCSB
one is unreliable to reach from some environments this pipeline runs in.

**Place a file by hand (the fallback).** If your protein isn't in a public
database — an unpublished structure, or a structure you predicted yourself —
put a `.pdb` or `.cif` file anywhere under `targets/structures/` and point
`target.structure` at it in the campaign YAML (see
[§2.3 below](#23-when-your-structure-contains-more-than-the-target)).
An AlphaFold-predicted model (from the
[AlphaFold DB](https://alphafold.ebi.ac.uk/) or run yourself) works fine
here too — the pipeline doesn't care whether the structure is experimental
or predicted, it just reads atom coordinates.

Either way, the structure you end up validating against should contain
**your target protein only** — not your target bound to some other protein
it naturally partners with. If the file contains a complex, the tool
computes how exposed each residue is using *everything* in the file, so a
residue that your target's natural partner is already sitting on will read
as "buried" and get rejected, even though it would be a perfectly good
landing site for the *new* binder you're designing. `run.py init` handles
this for you automatically by extracting a single chain; if you place a file
by hand, strip the partner chain yourself before pointing `target.structure`
at it. (Worked example 2 runs into exactly this, and shows the fix.)

### 2.2 A list of hotspot residues

A **residue** is one amino acid — one "bead" in the protein chain. A
**hotspot residue** is one you've picked because you want the new binder to
physically touch it. There are two ways to get these, and the second one is
new:

**Give them directly**, if you already know them — from a paper, a
co-crystal structure, or your own data about where your protein binds its
natural partner — with `--hotspots` on `run.py init`, or by writing them into
the campaign YAML yourself.

**Compute them from a known binding partner.** If you don't already know
which residues to target, but you know a protein your target naturally
binds, give `run.py init` the chain of that partner in a solved complex
(`--partner-chain`) and it works the hotspots out for you: it counts which
of your target's residues physically touch the partner's atoms, in the
actual 3D structure, and keeps the spatially coherent subset of those —
no manual counting required. This is exactly how this repo's own demo target
was chosen — see `pipeline/find_epitope.py` and
[section 4](#4-worked-example-1-the-pd-l1-demo-end-to-end) for a real,
reproducible run of it.

A computed suggestion is still a **suggestion**, not a decision: `run.py
init` prints every candidate residue it considered, which ones it kept and
dropped and why, and the same `[PASS]`/`[FAIL]` validation check described
in the next section runs on the result automatically. Check the residues it
picked against what you expect before trusting them, the same way you'd
check a hotspot you typed in by hand.

Whichever way you got them, pick (or expect to end up with) 3–6 hotspots
that sit close together on the surface (within about 10–15 Å of each other).
That's "one patch a single small binder could plausibly wrap around," not
"several unrelated spots scattered across the whole protein" — the latter
can't be satisfied by one binder, and both the validator and the partner-chain
computation itself will warn you about or discard residues that break that
pattern.

You write hotspots as plain numbers in the campaign YAML file (not `"Y123"` —
just `123`). Which number you write for a given residue is exactly the
subject of the next section.

### 2.3 When your structure contains more than the target

A real structure file is rarely just the protein chain. Crystal structures
routinely carry water molecules, ions, sugars attached to the protein
(glycans), and sometimes a bound small molecule or drug — none of which
either generator model can read, because they only understand the 20 standard
amino acids. `make validate` (or `run.py init`, which runs the same check)
silently drops all of this before resolving your hotspots, and then tells
you, in a warning, exactly what it dropped and whether it was physically
close enough to your chosen chain to matter. This protects against a
specific failure: a run that finishes, passes validation, and scores well,
but is quietly aimed at a surface that doesn't match the file you thought you
gave it — because the real binding interaction depended on a glycan or a
metal ion the pipeline never saw. The validator goes one step further and
specifically warns when a *hotspot itself* is bonded to something that got
discarded, since that is the case where the gap between "what the file
describes" and "what the pipeline modeled" is most likely to bite. Worked
example 2 shows a real one of these warnings.

One of those extras is handled differently from the rest, on purpose. Part of
what `make validate` does is measure how **exposed** each hotspot is, and
refuse the campaign if one of them is buried inside the protein where no
binder could reach it. That measurement is taken over every atom in the file
— so crystallographic water, which is in the file because of how the crystal
was grown rather than because it is part of the biology, would sit on the
surface and make genuinely exposed residues look buried. On a 496-residue
structure with 393 waters (1PPI chain A) that was 80 residues wrongly reported
as buried — measured by running the project's own SASA code both ways, which
`docs/evidence/water-exposure.py` does and writes to
`docs/evidence/water-exposure.out`. So
water and cryoprotectants are held out of the exposure measurement (they are
still reported in the warning, just not allowed to shadow the protein), while
glycans, metals, cofactors and bound ligands are left in, because those can
genuinely cover a surface in the real molecule and a binder really would have
to deal with them.

### 2.4 If your target is large: cropping to one domain

Big multi-domain proteins cost GPU memory in the scoring stage, which folds
every candidate in complex with the whole target. The competition's suggested
workflow says that if you run out of memory, crop the target down to the
domain you are actually aiming at — and say so in your write-up.

The pipeline supports this, and it is **off by default**. Turn it on by adding
a `crop` block to your campaign file:

```yaml
target:
  structure: targets/structures/your_target.cif
  chain: A
  numbering: author
  crop:
    start: 405      # first residue to keep
    end: 496        # last residue to keep (inclusive)
```

Two things to know before you use it.

**Decide it with a measurement, not a guess.** Cropping throws away real
structure, and if the binding site turns out to sit against the part you
removed, the whole campaign is aimed at a surface that doesn't exist in
isolation. Before cropping, measure whether you actually need to:

```
make score-memory TARGET=targets/your_campaign.yaml
```

That reports Boltz-2's peak GPU memory for your exact target, and tells you
whether the full-length target fits. It folds one complex — about two minutes
and ~$0.13 of H100 — which is a cheap thing to know before a scoring run.

**It has already been measured across the size range.** `make
score-memory-sweep` folds the set in `modal/memory_sweep_sequences.json`
against the scoring stage's real invocation. Measured 2026-11-29 on one H100
80GB (app `ap-ZvY4VsddEwD1PNe4TtEUIb`, raw rows in
`modal/memory_sweep_results.json`):

| Target | Complex | Peak GPU memory | Of an 80 GiB H100 | Fold time |
|---|---|---|---|---|
| Amylase domain C crop (92 aa) | 162 tokens | 3.25 GiB | 4% | 58s |
| PD-L1 IgV, the demo target (115 aa) | 185 tokens | 3.37 GiB | 4% | 51s |
| Lysozyme (129 aa) | 199 tokens | 3.43 GiB | 4% | 52s |
| Triosephosphate isomerase (247 aa) | 317 tokens | 4.24 GiB | 5% | 51s |
| α-amylase, full chain (496 aa) | 566 tokens | 6.38 GiB | 8% | 61s |
| Serum albumin (578 aa) | 648 tokens | 7.46 GiB | 9% | 66s |
| Serum albumin + a 120 aa binder (578 aa) | 698 tokens | 8.13 GiB | 10% | 68s |

**Nothing in that range needs cropping.** The largest case peaked at 8.13 GiB
with **71.5 GiB of the GPU still free** — scoring uses a tenth of one H100 at
578 residues. So for a target of a few hundred residues, leave cropping off;
it costs real structure and buys headroom that is not needed.

Where the ceiling actually is was *not* measured, and the honest version of
that is worth stating. Peak memory over these seven points fits
`8.4e-6·tokens² + 1.8e-3·tokens + 2.76` GiB to within 0.08 GiB, which is the
shape you would expect from a pairwise representation that grows with the
square of the token count. Extrapolating that fit, 80 GiB is reached somewhere
near **2,900 tokens — roughly a 2,800-residue target**. Treat that as an order
of magnitude, not a threshold: it is an extrapolation four times beyond the
largest size actually folded, and Boltz's attention implementation need not
stay quadratic out there. The point of the number is that the gap between
"fits comfortably" and "might not fit" is thousands of residues wide, not
hundreds — so a competition target arriving at short notice is very unlikely
to need a crop, and if it is large enough to worry about, `make score-memory`
answers it for two minutes of GPU time instead of a guess.

**Your residue numbers do not change.** The crop keeps every residue's
original number, so you still write hotspots in the full-length protein's
numbering, the validation report still prints full-length residue labels, and
anything you show a judge is still expressible in the numbering of the real
protein. Only the indices handed to the generator models shift, and the
pipeline computes those itself. If a hotspot falls outside the window you
chose, validation refuses and tells you the crop excluded it rather than
leaving you to wonder about your numbering.

That was checked end to end on the largest case in the table above, and on
purpose on a protein whose numbering makes the check mean something: serum
albumin's deposited chain is numbered 5–582, so author numbers and sequence
positions never coincide. Cropping it to domain III (author 381–582, 202 of
578 residues) left every kept residue carrying its deposited number, with
hotspots still reading as K538/K541/E542 in the full-length scheme while the
generators received the within-crop indices 158/161/162 — and each of those
indices resolves back to the right residue and the right identity in the
uncropped file.

Whether a crop happened, and exactly which residues it covered, is recorded in
`out/<campaign>/validation.json` and printed by `make validate` as a `crop`
line — so the claim in your write-up can be read off the run instead of
remembered.

---

## 3. The numbering trap (read this before you run anything)

This is, by a wide margin, the most common way this kind of pipeline goes
wrong — and it goes wrong *silently*. The run finishes, it produces designs,
the designs score well, and they are all aimed at completely the wrong patch
of surface, because "residue 123" meant a different physical atom to you than
it did to the tool.

### Why there even are multiple numbering systems

A structure file prints residue numbers the way the depositing lab chose to
number them — this is **author numbering**, and it's what you see in PDB/CIF
files and in papers. It can start anywhere, skip numbers where part of the
chain wasn't resolved in the experiment, and generally does not start at 1.

The AI tools underneath this pipeline don't use that. They number residues
**sequentially** — 1, 2, 3, ... — counting only the residues actually present
in the file, starting from the first one. BoltzGen's own documentation says
this in bold: *"Do not use the author number."*

So the same physical residue can legitimately be called three different
numbers at once:

| Convention | What it is | Who uses it |
|---|---|---|
| **author** | the number printed in the structure file and in papers | you, PyMOL, the literature |
| **sequential (1-based)** | position counted from 1 across the residues actually present | BoltzGen |
| **sequential (0-based)** | the same count, but starting from 0 | Mosaic |

For this repo's demo target (PD-L1, author-numbered 18–132), the residue
everyone calls "Y123" in papers is BoltzGen's residue **106** and Mosaic's
residue **105**. Three correct numbers for the same atom.

### This applies no matter where your hotspot numbers came from

Section 2 described two ways to get hotspots: type them in yourself, or have
`run.py init --partner-chain` compute them from a binding partner. Computing
them doesn't make this trap go away — it just moves where you have to be
careful.

A computed suggestion is always reported, and written into the campaign
config, in **author** numbering, and `run.py init` sets `target.numbering:
author` for you automatically in that case, so there's nothing extra to
declare. But the moment you type a hotspot number in yourself — whether
that's a residue from a paper, something you counted by hand, or a number
you copied out of a computed suggestion and are now re-entering somewhere
else — you are back to declaring the convention it's in, and getting that
declaration wrong is exactly as silent as it has always been. "The numbers
came from a tool" is not the same guarantee as "the numbering convention is
declared correctly" unless that tool is the one writing the config.

### How `make validate` catches it

You declare, once, which convention *your* numbers are in — `author` or
`sequential` — in the campaign YAML (`target.numbering`). `make validate`
reads the actual structure file, works out the conversion from the real
coordinates (not a fixed offset, so it's correct even when the chain has
gaps), and — critically — **prints back the residue identity it resolved to**
your hotspot number, so you can eyeball it.

Here is what it looks like when the numbering is right, on the shipped PD-L1
demo (`targets/pdl1.yaml`, run with `make validate`):

```
[PASS] target validation: pdl1_demo

  structure      targets/structures/pdl1.pdb
  chain          A
  residues       115 observed, author numbering 18-132
  numbering      config declares 'author'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          56       Y56         39       38      0.23
         113      R113         96       95      0.26
         122      D122        105      104      0.16
         123      Y123        106      105      0.40
         124      K124        107      106      0.27
    max pairwise CA-CA: 10.9 A
  ...
  written: out/pdl1_demo/validation.json
```

The `residue` column is the thing to check. We wrote `123` expecting a
tyrosine (`Y123`) — and that's what comes back. If it had come back, say,
`D123`, that would mean "123" is not pointing at the residue we think it is.

Now here is what it looks like **when the convention is declared wrong** —
same hotspot numbers (56, 113, 122, 123, 124), but with `target.numbering`
set to `sequential` instead of `author`:

```
[FAIL] target validation: pdl1_demo

  structure      targets/structures/pdl1.pdb
  chain          A
  residues       115 observed, author numbering 18-132
  numbering      config declares 'sequential'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          56       D73         56       55      0.40
         113      V130        113      112      0.14  <-- BURIED
         122  UNRESOLVED          -        -         -
         123  UNRESOLVED          -        -         -
         124  UNRESOLVED          -        -         -
    max pairwise CA-CA: 27.5 A

  errors (4)
    x hotspot 122 is out of range for sequential numbering (chain has 115 residues, valid 1..115).
    x hotspot 123 is out of range for sequential numbering (chain has 115 residues, valid 1..115).
    x hotspot 124 is out of range for sequential numbering (chain has 115 residues, valid 1..115).
    x hotspot V130 is buried (relative SASA 0.14 < 0.15). A binder cannot contact it. Either this is the wrong numbering convention, or pick a different residue.

  Refusing to proceed. Fix the config and re-run.
```

Notice what happened: "56" resolved to an aspartate (`D73`) instead of the
tyrosine we meant (`Y56`) — wrong residue, no crash, nothing obviously broken
— and two of the five numbers happened to be out of range so the tool caught
*those* loudly. If all five numbers had happened to fall inside the valid
range, every single one would have silently resolved to the wrong atom and
the validator would have had nothing to complain about except maybe a stray
warning. **This is exactly why the eyeball check on the `residue` column
matters even when the tool doesn't print an error**: a number landing
in-range is not the same as landing on the residue you meant.

`make validate` is a **hard gate**: `run.py` refuses to let any GPU stage
start if validation fails, specifically because a bad run here is expensive
and finishes successfully while being completely wrong.

For extra confidence before a large/expensive run, there's also a visual
check: `boltzgen check <spec>.yaml --output DIR` writes out a structure file
colour-coded by where it thinks the binding site and design region are, which
you can open in PyMOL or [Mol*](https://molstar.org/) and look at directly.
`make specs` prints the exact command for your target.

---

## 4. Worked example 1: the PD-L1 demo, end to end

The repo ships a real, working demo target: human **PD-L1**, a protein
relevant to cancer immunotherapy. Its hotspots were not invented — they were
computed from a real co-crystal structure (PD-1 bound to PD-L1, PDB `4ZQK`)
by counting which PD-L1 residues physically touch PD-1. Every command below
is free, runs on your own machine, and needs no GPU and no Modal account
(the first one makes a network call to fetch a structure, which is the only
sense in which it isn't fully local).

```bash
make setup
```
Creates a local Python environment (`.venv/`) and installs the small set of
pure-Python dependencies this needs (numpy, biopython, pandas, pyyaml,
pytest, modal). No GPU, no money.

```bash
.venv/bin/python run.py init targets/pdl1_reproduced.yaml --pdb 4zqk --chain A --partner-chain B --n-designs 20
```
This is the easy path from section 2: one PDB identifier (`4ZQK`, the
PD-1/PD-L1 co-crystal), a target chain (`A`, PD-L1), and the chain of a known
partner (`B`, PD-1) — no hotspot numbers typed in anywhere. Real output:

```
hotspot suggestion: targets/raw/4zqk.cif target=A partner=B cutoff=5.0A (author numbering)

  candidates (ranked by heavy-atom contact count):
      Y123    99 contacts  min_dist  2.70 A  [kept]
      K124    48 contacts  min_dist  2.91 A  [kept]
      D122    44 contacts  min_dist  2.56 A  [kept]
       Y56    35 contacts  min_dist  3.55 A  [kept]
       Q66    32 contacts  min_dist  2.91 A  [dropped]
      R113    29 contacts  min_dist  2.65 A  [kept]

  kept (spatially coherent patch): Y123, K124, D122, Y56, R113
    max pairwise CA-CA: 11.0 A (limit 15 A)
  dropped (met the contact threshold but broke spatial coherence):
    Q66 (32 contacts) -- including it would widen the patch to 15.8 A (vs K124), over the 15 A single-interface limit
  resnums: 56,113,122,123,124

  This is a SUGGESTION, not a decision. Check these residue identities
  against what you expect before trusting them, then confirm the final
  list in a campaign config and run `run.py validate`.

[OK] wrote targets/pdl1_reproduced.yaml

[PASS] target validation: pdl1_reproduced

  structure      targets/structures/4zqk_A.cif
  chain          A
  residues       115 observed, author numbering 18-132
  numbering      config declares 'author'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          56       Y56         39       38      0.20
         113      R113         96       95      0.38
         122      D122        105      104      0.18
         123      Y123        106      105      0.48
         124      K124        107      106      0.27
    max pairwise CA-CA: 11.0 A

  emitted selectors
    BoltzGen YAML   binding: 39,96,105..107
    Mosaic          epitope_idx=[38, 95, 104, 105, 106]

  binder formats
    miniprotein  50-90 aa, n=20
    total designs requested: 20

  warnings (3)
    ! chain A also contains 10 non-amino-acid residue(s), discarded before validation and not seen by either generator: water (HOH) x9 (not within bonding distance of chain A); sodium ion (NA) x1 (not within bonding distance of chain A). If any of these mediate binding (a cofactor, a glycan, a metal) the designed binder will not account for them.
    ! hotspot Y56 is only marginally exposed (relative SASA 0.20).
    ! hotspot D122 is only marginally exposed (relative SASA 0.18).

  Check the 'residue' column above against what you expect
  (e.g. that 123 really is a tyrosine). That one-line eyeball
  is the cheapest defence against a wasted campaign.

  written: out/pdl1_reproduced/validation.json
```

That `resnums: 56,113,122,123,124` is the exact same hotspot set the shipped
`targets/pdl1.yaml` ships with — `run.py init` just reproduced, from the raw
co-crystal structure, the computation that was done by hand when this demo
target was first chosen. One real candidate (`Q66`, with 32 heavy-atom
contacts of its own) was dropped automatically, not for weak evidence but for
sitting too far from the rest of the patch for one binder to reach both; that
trade-off is logged, not hidden. The
sodium ion and nine water molecules in the warning are exactly the kind of
discarded material described in [section 2.3](#23-when-your-structure-contains-more-than-the-target)
— present in the raw PDB entry, correctly dropped because neither generator
can model them, and reported rather than silently vanishing. Since neither
is within bonding distance of chain A, they aren't a cause for concern here;
[worked example 2](#5-worked-example-2-a-target-you-already-have-hotspots-for)
shows a case where discarded material matters more.

The rest of this walkthrough continues with the demo's shipped config,
`targets/pdl1.yaml` (same target, same hotspots, already at the campaign's
derived budget of 594 generated designs instead of this example's 20), so the
funnel numbers below match what you'll see if you run the commands yourself.

```bash
make validate
```
This is the same campaign, run through the Makefile shortcut. Real output:

```
[PASS] target validation: pdl1_demo

  structure      targets/structures/pdl1.pdb
  chain          A
  residues       115 observed, author numbering 18-132
  numbering      config declares 'author'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          56       Y56         39       38      0.23
         113      R113         96       95      0.26
         122      D122        105      104      0.16
         123      Y123        106      105      0.40
         124      K124        107      106      0.27
    max pairwise CA-CA: 10.9 A

  emitted selectors
    BoltzGen YAML   binding: 39,96,105..107
    Mosaic          epitope_idx=[38, 95, 104, 105, 106]

  binder formats
    miniprotein  55-85 aa, n=330 (weight 5)
    peptide      14-28 aa, n=132 (weight 2)
    nanobody     115-130 aa, n=132 (weight 2)
    total designs requested: 594

  generation budget
    660 candidate(s) = ceil(20 shortlist x 1.5 headroom / 0.046 measured survival), rounded up from 653
    boltzgen     594
    mosaic       66
    expected survivors at 0.046: 30.4 (shortlist is 20)

  warnings (2)
    ! hotspot Y56 is only marginally exposed (relative SASA 0.23).
    ! hotspot D122 is only marginally exposed (relative SASA 0.16).

  Check the 'residue' column above against what you expect
  (e.g. that 123 really is a tyrosine). That one-line eyeball
  is the cheapest defence against a wasted campaign.

  written: out/pdl1_demo/validation.json
```

`targets/structures/pdl1.pdb`, unlike the raw `4zqk.cif` fetched above, is
PD-L1 alone with no heteroatoms in chain A, which is why this run has no
discarded-material warning — the slightly different relSASA numbers above
come from that same difference (no partner chain sitting nearby to make
anything read as more buried).

```bash
make specs
```
Turns the validated target + hotspots into the actual spec files the
generator models will read. Real output:

```
[OK] wrote 3 BoltzGen spec(s) to out/pdl1_demo/specs
  miniprotein  protein-anything       n=330    pdl1_demo_miniprotein.yaml
               binding: 39,96,105..107
  peptide      peptide-anything       n=132    pdl1_demo_peptide.yaml
               binding: 39,96,105..107
  nanobody     nanobody-anything      n=132    pdl1_demo_nanobody.yaml
               binding: 39,96,105..107

  Verify the binding selection visually before a large run:
    boltzgen check out/pdl1_demo/specs/miniprotein/pdl1_demo_miniprotein.yaml --output /tmp/bgcheck
  then open the CIF and colour by B-factor (100 = designed, 80 = binding site).
```

Three binder shapes (formats) get a spec each: a 55–85 residue
"miniprotein," a 14–28 residue "peptide," and a 115–130 residue "nanobody"
(a small antibody fragment). `binding: 39,96,105..107` is the same hotspots
from section 3, just already converted to BoltzGen's numbering — this is
what actually gets sent to the generator.

```bash
make demo
```
This is the one stage that doesn't touch the real AI models at all. It
fabricates random placeholder sequences and scores, in the *exact* shape the
real output takes, specifically so you (or anyone reviewing this pipeline)
can look at the final CSV's shape and the filtering logic before anyone
spends a cent on a GPU. Real output, truncated:

```
[OK] wrote 90 SYNTHETIC scored records to out/pdl1_demo/scored/records.jsonl
     now run:  ./run.py select targets/pdl1.yaml
     These are random sequences. They are not designs.

stage                      in      out   dropped   rationale
--------------------  -------  -------  --------   ----------------------------------------
generated                  90       90         0   designs produced by both generators
spec_compliance            90       90         0   single chain, <=250 aa, 20 standard residues
dedupe                     90       85         5   exact duplicate sequences removed
sequence_qc                85       52        33   even cysteine count, hydrophobic run <= 5, GRAVY < 0.4, liability motifs
self_consistency           52       41        11   refold backbone RMSD < 2.0 A
interface_confidence       41       31        10   ipTM > 0.5, interface PAE < 10.0 A
ipsae_threshold            31       31         0   refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md)
diversity_select           31       31         0   cluster at 60% identity, <=2 per cluster, top 50

  final set: 31 designs, 12 clusters, mean pairwise identity 0.199, formats {'peptide': 7, 'nanobody': 11, 'miniprotein': 13}

  [warn] only 31 designs survived, 50 requested. Either generate more, or loosen filters.ipsae_min (currently 0.0795).

  CSV:    out/pdl1_demo/pdl1_demo_top50.csv
  report: out/pdl1_demo/report.md
  funnel: out/pdl1_demo/funnel.json
```

Two things in that table are worth reading rather than skipping. The
`sequence_qc` line names the gates that are **on**, derived from the campaign's
own filter spec rather than written out as a fixed list — the blanket cysteine
ban and the instability-index gate are absent from it because the filter audit
against real laboratory outcomes turned them off
([`../egfr_groundtruth/CASCADE_AUDIT.md`](../egfr_groundtruth/CASCADE_AUDIT.md)).
And the `ipsae_threshold` line cites where its number came from: 0.0795 is
refit on that benchmark's training half, not the published 0.61, and the
rationale stops citing Overath 2025 the moment the value stops being theirs.

(`make demo` runs `.venv/bin/python run.py demo` then `.venv/bin/python run.py select` for you — that's why
you see both the generation message and the filter-cascade table in one go.
Every number above is from a real run of this exact repo; the campaign's
`seed: 0` makes the placeholder sequences reproducible, so running this
again on an unmodified `targets/pdl1.yaml` gives the same counts.)

The row counts reach 31, not 50, because `make demo`'s placeholder sequences
are random junk, not real designs, so a third of them correctly fail the
quality filters. With real BoltzGen/Mosaic output the mix is different — but
the shape of the table, the CSV, and `report.md` is identical to a real run.

```bash
make test
```
```
1019 passed in 18.22s
```
Runs the automated test suite. This doesn't exercise a GPU either — it's a
sanity check that the code itself is doing what it claims.

Nothing above cost anything or touched a GPU. The three stages that do are
`make boltzgen`, `make mosaic`, and `make score` — see
[section 7](#7-what-each-stage-costs).

---

## 5. Worked example 2: a target you already have hotspots for

Not every target needs the partner-chain computation from worked example 1
— if you already know your hotspots (from a paper, or your own data), give
them directly. As a real example, below is a completely different,
unrelated protein — human **ubiquitin** (PDB `1UBQ`) — targeted at its
well-known "Ile44 patch," a cluster of surface residues used elsewhere in
biology to bind ubiquitin:

```bash
.venv/bin/python run.py init targets/ubiquitin_test.yaml --pdb 1ubq --chain A --hotspots 42,47,48 --n-designs 20
```

One command fetches `1UBQ`, isolates chain A, and validates the hotspots you
already know — no partner chain, no counting contacts. Real output:

```
[OK] wrote targets/ubiquitin_test.yaml

[PASS] target validation: ubiquitin_test

  structure      targets/structures/1ubq_A.cif
  chain          A
  residues       76 observed, author numbering 1-76
  numbering      config declares 'author'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          42       R42         42       41      0.33
          47       G47         47       46      0.74
          48       K48         48       47      0.40
    max pairwise CA-CA: 11.8 A

  emitted selectors
    BoltzGen YAML   binding: 42,47..48
    Mosaic          epitope_idx=[41, 46, 47]

  binder formats
    miniprotein  50-90 aa, n=20
    total designs requested: 20

  warnings (1)
    ! chain A also contains 58 non-amino-acid residue(s), discarded before validation and not seen by either generator: water (HOH) x58 (bonded near: M1, E18, G35). If any of these mediate binding (a cofactor, a glycan, a metal) the designed binder will not account for them.

  Check the 'residue' column above against what you expect
  (e.g. that 123 really is a tyrosine). That one-line eyeball
  is the cheapest defence against a wasted campaign.

  written: out/ubiquitin_test/validation.json
```

That warning is the discarded-material check from
[section 2.3](#23-when-your-structure-contains-more-than-the-target) in
practice: 58 water molecules in the raw PDB entry, correctly dropped (neither
generator can model water), and reported rather than silently vanishing.
They're "bonded near" three residues, meaning close enough to be worth
knowing about — but none of them is a hotspot, so this stays a warning, not
a reason to doubt the result.

Worth knowing: an *earlier* attempt at this same example asked for the
textbook hotspot `Ile44` itself directly (the patch is usually called "the
Ile44 patch"):

```bash
.venv/bin/python run.py init targets/ubiquitin_ile44.yaml --pdb 1ubq --chain A --hotspots 42,44,47,48 --n-designs 20
```

and the validator correctly **refused**:

```
[FAIL] target validation: ubiquitin_ile44

  structure      targets/structures/1ubq_A.cif
  chain          A
  residues       76 observed, author numbering 1-76
  numbering      config declares 'author'

  hotspots
       given   residue   BoltzGen   Mosaic   relSASA
          42       R42         42       41      0.33
          44       I44         44       43      0.15  <-- BURIED
          47       G47         47       46      0.74
          48       K48         48       47      0.40
    max pairwise CA-CA: 11.8 A

  emitted selectors
    BoltzGen YAML   binding: 42,44,47..48
    Mosaic          epitope_idx=[41, 43, 46, 47]

  binder formats
    miniprotein  50-90 aa, n=20
    total designs requested: 20

  warnings (1)
    ! chain A also contains 58 non-amino-acid residue(s), discarded before validation and not seen by either generator: water (HOH) x58 (bonded near: M1, E18, G35). If any of these mediate binding (a cofactor, a glycan, a metal) the designed binder will not account for them.

  errors (1)
    x hotspot I44 is buried (relative SASA 0.15 < 0.15). A binder cannot contact it. Either this is the wrong numbering convention, or pick a different residue.

  Refusing to proceed. Fix the config and re-run.

  written: out/ubiquitin_ile44/validation.json
```

`relSASA` (relative solvent-accessible surface area) is how exposed a residue
is to the outside world, as a fraction from 0 (fully buried) to 1 (fully
exposed). Below 0.15, the tool considers a residue physically inaccessible —
no binder can reach something buried inside the protein. The literal center
of a well-known hydrophobic patch not meeting that is not a contradiction: a
"hydrophobic patch" is defined by chemistry, not necessarily by how exposed
every single residue in it is; the residues just next to it (`R42`, `G47`,
`K48`) are exposed and sit right at the edge of the same patch. This is a
real, true thing the validator caught on the first try — see
[section 3](#3-the-numbering-trap-read-this-before-you-run-anything) for why
a residue coming back buried is always worth investigating rather than
swapping in a different number until the check goes green.

Once validation passes, continue exactly as in worked example 1: `make
specs`, then the paid GPU stages, then `make select`.

### Fallback: bringing your own structure file

If your target isn't in a public database, there's no `run.py init` to run
— place the structure file under `targets/structures/` yourself and copy a
campaign YAML by hand instead. This is exactly the mechanism worked example
1's own demo campaign uses: `targets/pdl1.yaml` points at a committed,
hand-placed `targets/structures/pdl1.pdb` with its hotspots written directly
into the YAML, and `make validate` validates it the same way either path
above does. Copy that file and edit the same four fields:

```bash
cp targets/pdl1.yaml targets/yours.yaml
```

```yaml
target:
  structure: targets/structures/your_target.pdb   # 1. your structure file
  chain: A                                         # 2. which chain in it
  numbering: author                                # 3. author or sequential -- see section 3
hotspots: [42, 47, 48]                             # 4. your residue numbers
```

Everything else in the file (binder formats, filter thresholds, diversity
settings) can stay as the demo ships it until you have a reason to change
it, then run `make validate TARGET=targets/yours.yaml`.

---

## 6. What's in the CSV

`out/<campaign>/<campaign>_top50.csv` has 37 columns. Row 1 is your best
design; rows are sorted best-to-worst by the final selection. Here's every
column, grouped the way the code groups them (`pipeline/selection.py`).

### Identity — which design this is

| Column | Meaning |
|---|---|
| `rank` | Position in the final list, 1 = best. |
| `design_id` | A unique name for this design, so you can trace it back through intermediate files. |
| `sequence` | The amino acid sequence of the binder itself, letter per residue. |
| `length` | Number of residues in `sequence`. |
| `binder_format` | Shape of the binder: `miniprotein`, `peptide`, or `nanobody`. |
| `generator` | Which AI model proposed it: `boltzgen` or `mosaic` (or `mosaic_refined` if Mosaic's gradient-refinement step improved it further). |

### Headline score — the main number

| Column | Meaning |
|---|---|
| `ipsae_min` | **The headline score.** A confidence score (0–1, higher is better) for whether the binder and target actually form a predicted interface — specifically, the lower (more conservative) of the two directions the score can be computed in. Computed by a model (Boltz-2) that did **not** write this sequence, so it isn't simply telling the designer what it wants to hear — though both generators had already selected their candidates on Boltz-2-derived numbers before this, so it is held out from designing and not from selection ([`JUSTIFICATION.md`](JUSTIFICATION.md) §4). Scores above roughly 0.61 are the published rule-of-thumb threshold for "probably a real interface" — see [section 8](#8-the-honest-limit-this-ranks-it-does-not-predict) for what that threshold does and doesn't tell you. |
| `ipsae_consensus` | *Designed* to be the more conservative of `ipsae_min` and a second ipSAE score from a *different* structure-prediction model (`esmfold2_ipsae_min`), so a design would have to convince both rather than one. **No released BoltzGen produces that second score** — all 28 release artifacts of all 14 published versions were scanned for `esm`, zero hits — so this column equals `ipsae_min` exactly on every real row, and the ranking rests on one predictor. Treat it as `ipsae_min` and read [`TOOL_FACTS.md`](TOOL_FACTS.md) §2 and [`JUSTIFICATION.md`](JUSTIFICATION.md) §4 before quoting it as agreement. |
| `ipsae_source` | Which structure-prediction run this row's `ipsae_*` numbers came from (e.g. which refold job). `SYNTHETIC` in demo output, since `make demo` never calls a real predictor. |

### Directional detail + the intended second opinion — the evidence behind the headline

| Column | Meaning |
|---|---|
| `ipsae_binder_to_target` | ipSAE computed in one direction only: how confidently the model places the binder relative to the target. |
| `ipsae_target_to_binder` | The same score in the other direction. `ipsae_min` is whichever of these two is lower. |
| `ipsae_max` | The higher of the two directions — included because the underlying scoring tool (`ipsae.py`) actually reports this one by default, and it's easy to mistake for the headline number if you're reading its raw output directly. See [`TOOL_FACTS.md`](TOOL_FACTS.md). |
| `esmfold2_ipsae_min` | The intended "second opinion": an ipSAE score from a different structure predictor (ESMFold2) than the one behind `ipsae_min` — differently trained, but not independent of it, since BoltzGen, Boltz-2 and ESMFold2 share architectural ancestry. **Always empty in a real run.** The installed BoltzGen (0.3.2) has no ESMFold2 step at all — this was believed otherwise until the software was actually run, and the column is kept so the gap is visible instead of silent ([`TOOL_FACTS.md`](TOOL_FACTS.md) §2). |
| `ipsae_disagreement` | How far apart `ipsae_min` and `esmfold2_ipsae_min` are — a large gap would mean the two checks disagree and the row's rank is less trustworthy. Empty whenever the second score is, so empty in every real run so far. |

### Supporting metrics — other published confidence scores

These are additional, separately-published ways of scoring a predicted
protein-protein interface, computed by the same scoring run. None of them is
the primary metric here; they exist so the ranking isn't resting on one
number alone.

| Column | Meaning |
|---|---|
| `iptm` | "Interface predicted TM-score" — overall model confidence in how the two chains sit relative to each other, averaged across the whole interface. |
| `ptm` | Overall structural confidence for the whole predicted model (not interface-specific). |
| `plddt_binder` | Average per-residue confidence (0–100) in the binder's own predicted shape. |
| `pae_interaction` | Predicted error, in Ångströms, in how the binder and target are placed relative to each other — lower is better. |
| `pdockq`, `pdockq2` | Two other published docking-confidence scores, computed alongside ipSAE by the same scoring script. |
| `lis` | "Local Interaction Score" — another interface-confidence metric reported by the same scoring script. |

### Self-consistency — did the binder keep its own shape

| Column | Meaning |
|---|---|
| `scrmsd` | How much the binder's shape, as predicted *with* the target present, differs (in Ångströms) from the shape it was originally designed to have. Lower means the design is more self-consistent. |
| `scrmsd_binder_alone` | The same comparison, but folding the binder on its own, with no target present. |

### Design model's own opinion

| Column | Meaning |
|---|---|
| `design_model_score` | The confidence score the *generating* model itself reported for this design — kept visible specifically so you can see where the generator's own opinion and the refold scorer (`ipsae_min`) disagree. A design the generator loved but the refold scorer didn't is a warning sign, not a tie-breaker in the design's favour. |

### Diversity — why this design and not a near-duplicate

Two designs can look different at the sequence level and still fold into
essentially the same shape, so this pipeline checks diversity two ways: by
sequence (always) and by predicted fold (whenever a design has a predicted
structure to compare). See [the diversity section of the root
README](../README.md#diversity) for why both matter.

| Column | Meaning |
|---|---|
| `cluster_id` | Which family of similar **sequence** this design was grouped into. Designs sharing a `cluster_id` are similar to each other at the sequence level. |
| `fold_cluster_id` | Which group of similar predicted **structure** (fold) this design was merged into — two designs in different sequence clusters can still share a `fold_cluster_id` if their predicted shapes are too alike. `None`/blank whenever fold-level diversity wasn't computed for this campaign (no `tmtools` installed, or no design in the batch had a predicted structure — true of every campaign so far, including every demo run). |
| `selection_reason` | Why this specific row made the final 50: `top_of_cluster` (the best design in its sequence family), `backfill` (next-best by score once the sequence-cluster cap, and the fold-cluster cap when computed, were honoured), or `format_quota` (kept specifically to guarantee more than one binder format survives in the final list). |

### Sequence quality control

| Column | Meaning |
|---|---|
| `cysteine_count` | Number of cysteine residues. Cysteines form disulfide bonds; an odd count means one is unpaired, which is usually undesirable. |
| `gravy` | "Grand average of hydropathy" — how oily/water-repelling the sequence is on average. More negative = more water-soluble. |
| `instability_index` | A published rule-of-thumb score for whether a sequence is predicted to be unstable in a test tube; above 40 is conventionally "unstable." |
| `isoelectric_point` | The pH at which the protein carries no net electrical charge. |
| `molecular_weight` | The binder's mass, in Daltons. |
| `max_hydrophobic_run` | The longest stretch of consecutive oily residues — long runs are associated with the binder sticking to itself or aggregating. |
| `liability_count` | Number of sequence patterns flagged below, total. |
| `liabilities` | Which specific patterns were flagged (e.g. `deamidationx1` = one deamidation-prone motif found) — things like deamidation sites, glycosylation sequons, or charge patches that are known to sometimes cause problems in expression or manufacturing. |

### Provenance

| Column | Meaning |
|---|---|
| `structure_file` | Path to the actual predicted structure file for this design, so you can open it and look. |
| `notes` | Free-text notes; in demo output this says the row is a synthetic placeholder, not a real design. |

### How to read the top of the list

Row 1 isn't automatically "the answer" — it's the best-scoring design from
the single strongest cluster. Reading a handful of top rows together tells
you more: do they come from both generation paths, or just one? Are the top
few rows spread across clusters and formats, or all crammed into
`cluster_id: 0`? Does a high `ipsae_min` sit next to a sequence-quality flag
or a weak `scrmsd` — which is common, and the subject of
[`JUSTIFICATION.md`](JUSTIFICATION.md) §2?
`out/<campaign>/report.md` answers the diversity half of that directly —
see the "Diversity" table it prints.

---

## 7. What each stage costs

| Stage | Command | Cost |
|---|---|---|
| Set up | `make setup` | Free, local |
| Fetch a target + write/validate a campaign | `.venv/bin/python run.py init ...` | Free, local (downloads the structure, no GPU) |
| Validate target + hotspots | `make validate` | Free, local |
| Build generator specs | `make specs` | Free, local |
| Placeholder run (no real designs) | `make demo` | Free, local |
| Filter + diversify + write the CSV | `make select` | Free, local |
| Measure what each submitted-set size costs | `make set-size-curve` | Free, local (reads the scored records already on disk) |
| Run the test suite | `make test` | Free, local |
| Generate candidates with BoltzGen | `make boltzgen` | **Needs a GPU on Modal. Costs money.** |
| Generate/refine candidates with Mosaic | `make mosaic` | **Needs a GPU on Modal. Costs money.** |
| Re-fold every candidate and score it | `make score` | **Needs a GPU on Modal. Costs money.** |
| Peak GPU memory for this target (crop or not?) | `make score-memory` | **Needs a GPU on Modal.** One fold, ~2 min, ~$0.13 |
| The same across the target size range | `make score-memory-sweep` | **Needs a GPU on Modal.** Seven folds, ~8 min, ~$0.53 |

The free stages are everything you need to check your target, your hotspots,
and the shape of your eventual output before committing any spend. The three
GPU stages are dispatched one at a time on purpose, so each can be watched
and its cost checked before the next one runs; `run.py` refuses to start any
of them if `make validate` hasn't passed.

All three GPU stages have been run end to end on the demo target: first a
28-design shakedown, all 28 scored with no failures, then a 219-candidate
pilot taken all the way through selection. The pilot is where the cost
figures come from — **$22.29 for 219 candidates, about 10 cents each (7.5¢
generation, 2.7¢ scoring)**, and 28.3 minutes for 50 BoltzGen designs. Both
runs, and the sixteen defects they exposed that the test suite could not
see, are in [`JUSTIFICATION.md`](JUSTIFICATION.md) §8.

---

## 8. The honest limit: this ranks, it does not predict

The score this whole pipeline is built around, **ipSAE**, is a structure
prediction model's *confidence* that a binder and target form a stable
interface. It is not a measurement of whether that binder actually binds the
target in a test tube or a cell — it's a prediction about a prediction.

A pre-registered benchmark tested this directly: 378 AI-designed binders
against a real target (EGFR) were actually synthesized and tested in the lab,
and their ipSAE scores were compared against whether they really bound. The
result: the raw metric's accuracy at telling real binders from non-binders was
**0.512** — on a scale where 0.5 is exactly what you'd get from a coin flip
and 1.0 is a perfect predictor
([binder-bench](https://github.com/ninaphatak/binder-bench)).

This project has since scored those same 378 designs through its own path, and
gets a better number: **AUROC 0.756** (95% bootstrap CI 0.689–0.819), with the
whole cascade putting 6 real binders on a 20-design shortlist against 2.84
expected by chance — 2.11x, p=0.044, quoted from the half of the dataset no
threshold was fitted on. That is a real result and a modest one: 53 real
binders, one target, and no ordering power left inside the designs that clear
the cascade's own threshold. The run is in
[`../egfr_groundtruth/REPORT.md`](../egfr_groundtruth/REPORT.md).

Neither number is a reason to throw ipSAE out — it's the best available proxy
for this right now, it's what competitions like this one ask for, and this
pipeline deliberately scores every design with a model that didn't design it
specifically to make the number as honest as it can be (see
[`TOOL_FACTS.md`](TOOL_FACTS.md) and the "How designs are scored, and why"
section of the root [`README.md`](../README.md)).

What it does mean: **the CSV this pipeline produces is a prioritised list,
not a list of predicted binders.** Row 1 is the design the available evidence
likes best among the ones generated — not a design known, or even strongly
expected, to actually bind. The other columns (the self-consistency checks,
the supporting confidence scores, the sequence quality flags) exist precisely
so that the ranking isn't resting on this one number, but none of them turns
a prioritisation into a lab-confirmed result. Treat the output the way you'd
treat a shortlist, not a verdict.

Two further honest limits belong with this one, and both are measured rather
than asserted: the re-folding model wrote none of these sequences but is one
the generators already used to pick their candidates, so it is held out from
designing and not from selection; and on the first real run the
sequence-quality filters and this confidence score disagreed sharply about
which designs were best. [`JUSTIFICATION.md`](JUSTIFICATION.md)
gives the numbers, the sources, and what is being done to settle it.
