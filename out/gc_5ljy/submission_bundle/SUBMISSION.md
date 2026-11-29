# Submission bundle: gc_5ljy

Built from `out/gc_5ljy` on 2026-11-29 18:19 UTC. Every figure below is read from that campaign's own output files; where a figure was not produced by the run, that is stated rather than estimated.

Target: chain `A` of the configured target structure, 374 residues, hotspots D67, H69, A70, K147, I149, G195, E289.

This competition's rubric scores four things, and three of them reward the quality of the argument rather than the quality of the numbers. The sections below are named after exactly those four criteria, in that order -- **Rationale**, **Evidence in silico**, **Novelty**, **Pitch** -- plus one unscored section up front listing what each file in this bundle is for and which one to upload.

## Files in this bundle

This bundle carries three CSVs and a tools note. Only one of the three is the upload.

**1. `competition_submission.csv` -- THE FILE TO UPLOAD.** Exactly the two columns the requirement names and nothing else (`name`, `sequence`), ranked best design first, covering 20 of the 25 selected designs, chosen by re-running this campaign's own diversity-aware selection (`pipeline/diversity.py::select_diverse`) at 20 instead of the campaign's larger `n_final` -- **not** the top rows of `gc_5ljy_top50.csv` by score alone. Membership can differ from a plain prefix of that file: a lower-scoring design can appear here because it is the strongest member of a cluster or fold a plain score cut would have skipped, and a higher-scoring one can be left out because its cluster already has a representative in this smaller set. Row 1 is always this run's single best-scoring design (the same row 1 as `gc_5ljy_top50.csv`'s), since the top score always clears its own cluster/fold first -- but per the above, rows after it are not guaranteed to be a prefix of that file. `name` is `gc_5ljy_top50.csv`'s own `design_id` and `sequence` is its `sequence`: a column selection, not a new computation. No further column is included, deliberately -- a third column the requirement does not ask for could only ever be ignored by a tolerant parser or reject the file outright with a strict one.

**2. `submitted_designs_with_metrics.csv` (20 rows) -- the same designs, annotated.** Supporting material, never the upload. It carries, for exactly the designs being submitted, every metric the campaign recorded plus `molecule_class` (this design's `binder_format` mapped onto the competition's class vocabulary) and `submitted_rank` (its place in the upload file, which is not the same as the `rank` column's place in the full set whenever the set was re-selected at a smaller size). Join it to the upload on `name`.

On formats: the organisers accept any binder format -- miniprotein, peptide, nanobody (VHH), or scFv as one chain with its linker -- and that list is as published, not stated to be exhaustive. This pipeline generates the first three; it does not generate scFv, and `binder_format` in the files above therefore names only what it produced, never the set of what may be submitted.

**3. `gc_5ljy_top50.csv` (25 rows) -- the full ranked set,** unmodified, copied into this bundle as `designs.csv`. The organisers encourage extra metrics and a write-up alongside the minimal upload, because which designs get synthesized is decided on predicted design quality, novelty, and method novelty, not by re-sorting on any single column. Row 1 is the best design by the final selection, and rows are sorted best-to-worst. The headline column, and the only column the ranking rests on, is `ipsae_min`; `ipsae_consensus` is present but equals it, for the reason given under "Evidence in silico" -> "The scores, and why those scores" below.

**And `TOOLS.md`** -- the short note on the tools used, which the organisers ask for alongside the CSV: what generated the designs, what predicted their structures, what scored them, with versions.

No CSV restates the full column dictionary. For a column-by-column explanation of every field in `designs.csv`, see `docs/GUIDE.md`, section 6 ("What's in the CSV"), and section 8 ("The honest limit") in the source repository this campaign was run from.

### How many designs, and why that many

The submitted set holds up to **20** design(s); this bundle's `competition_submission.csv` carries 20 of the 25 in the full ranked set, ranked best design first. The organisers state no per-team design cap for this round, so this number is our own choice and not a limit we were given. The reason recorded for that size: Original 654-design run; best 20 by ipSAE with diversity (relaxed developability gates per Overath 2025)

**Unresolved: how many designs to submit may be a scored choice.** The previous round's published scoring repository ranked entrants by the **average** score across their whole submitted collection. Under that rule every design below a set's own mean lowers the rank, submitting more actively hurts, and the right size is small. The current round's requirements page says nothing about it either way, so we do not know whether it still applies. This bundle is ranked best design first, which protects us if the organisers take a top-N of the file -- and does nothing for us if they average the whole of it. The count is therefore a live decision, not a setting: it is `--competition-cap`, and `pipeline/set_size_curve.py` measures what each size costs in collection mean and buys in distinct clusters if the averaging rule turns out to hold.

### The format rules this upload was checked against

Before this bundle was written, the upload CSV was checked mechanically against every rule below -- both as rows in memory and as the file on disk, read back after writing. The build refuses to produce a bundle when any check fails, so a bundle existing at all means these passed.

| Rule | What it requires | Where the rule comes from | Verdict |
| --- | --- | --- | --- |
| `columns` | the CSV's columns are exactly ['name', 'sequence'], in that order | ORGANISERS | passed |
| `row_count` | the CSV carries at least one design and at most the submitted-set size this bundle declares | CHOICE | passed |
| `rank_order` | rows are in our own rank order, best design first | ORGANISERS | passed |
| `single_chain` | every design is one chain: one unbroken run of residue letters, with no chain separator, whitespace or padding | ORGANISERS | passed |
| `length` | every design is at most 250 residues (the organisers' ceiling) and at least 10 (ours: the organisers state no floor, and a shorter cell is a packaging accident rather than a binder) | ORGANISERS | passed |
| `residue_alphabet` | every residue is one of the 20 standard amino acids, uppercase | ORGANISERS | passed |
| `name_present` | every design has a name, with no leading or trailing whitespace | PACKAGE | passed |
| `name_unique` | no design name appears twice | PACKAGE | passed |
| `sequence_unique` | no sequence appears twice (a duplicate spends a row of the submitted set without adding a design) | PACKAGE | passed |
| `encoding` | the file is plain ASCII with no byte-order mark and no ragged or blank rows | PACKAGE | passed |
| `known_design` | every submitted row is a design the ranked set actually contains, carrying that design's own sequence | PACKAGE | passed |
| `best_overall_first` | row 1 is the full ranked set's own best design, as the bundle's SUBMISSION.md states it is | PACKAGE | passed |

`ORGANISERS` rules are stated on the organisers' pages for this round: two columns named `name` and `sequence`, one chain per design, up to 250 residues, the 20 standard residues, ranked best first. `CHOICE` marks the one rule that is not a rule at all -- how many designs to submit. The organisers state no per-team cap, so the row count is our decision; it is enforced as a ceiling only so that the file cannot disagree with the size this bundle says it submits. `PACKAGE` rules are this repo's own integrity checks on the package.

## 1. Rationale

**Why this site.** No reference complex was supplied to this computation, so contact-based evidence for why these particular residues were picked over others is not available here -- the hotspots are taken as given in the campaign config. Supply --reference-complex/--partner-chain to pipeline/rationale.py (or pass an EpitopeSuggestion to build_site_rationale) to compute contact evidence. The hotspots this argument covers: D67, H69, A70, K147, I149, G195, E289.

Physical bindability: nothing measured here rules it out -- hotspots span 14.8 A CA-CA, within the 15 A single-interface limit.

The surface reads as **flat** (mean same-chain CA count within 12 A of the hotspots (excluding +/-3 sequence neighbors) is 20.0: crowding percentile 50 out of this chain's own 374 residues; hotspot-footprint PCA eigenvalues (A^2): 24.2, 11.5, 1.1; elongation lambda1/lambda2 = 2.09; planarity lambda2/lambda3 = 10.84; crowding was inconclusive; planarity 10.84 >= 4.0 -> footprint lies close to one plane -> flat (tie-break)), total exposed area ~477 A^2 across the hotspots. Shape is a coarse geometric proxy computed only from this one chain (same-chain CA crowding percentile, plus PCA elongation/planarity of the hotspot footprint), not a cavity-detection algorithm such as fpocket or CASTp, and it does not model the binder side at all. Treat the label as a hint and check the numbers above, not as a verdict.

What was rejected and why: not evaluated here -- no reference complex was supplied to this computation, so there is no candidate pool to report rejections from.

**Why this format.** Recommended: the site reads as a comparatively flat/convex patch (geometry.shape_basis); a miniprotein's larger rigid interface has more surface to match an extended, open face than a peptide or a loop-based format.

Case against the formats not recommended -- **nanobody**: Not favored: CDR loops are shaped for curvature, not an extended flat interface.; **peptide**: Not favored: a peptide buries comparatively little area, which suits a groove more than an extended flat face.; **scfv**: Not recommended: unsupported by this pipeline's generators regardless of site geometry (see tooling_note)..

Practical differences between the formats, independent of this site's geometry -- **miniprotein**: General property, not measured for this target: a designed miniprotein is a single rigid fold that typically expresses well in bacteria and is comparatively stable, but its larger, flatter interface conforms less readily to a surface with real curvature than a loop-based format. **nanobody**: General property, not measured for this target: a nanobody is a validated antibody format with mature production pipelines, but it is a bigger, disulfide-bonded molecule to express and purify than a peptide or miniprotein, and CDR redesign on a fixed framework is more constrained than de novo backbone design. **peptide**: General property, not measured for this target: a short linear (or cyclic) peptide is usually made by chemical synthesis rather than expression, so manufacturability is rarely the bottleneck, but an unscaffolded peptide is often floppy and more sensitive to protease degradation than a folded protein. **scfv**: General property, not measured for this target: an scFv folds two chemically fused domains (VH-linker-VL) and is historically more prone to aggregation and linker-dependent misfolding than a single-domain format, on top of the tooling gap below.

Measured total exposed area of the hotspot set: 477 A^2 (sum of absolute SASA, derived from validate_target's relative SASA). For reference, a typical protein-protein interface buries roughly several hundred to ~1500 A^2 -- general domain knowledge, not something this pipeline measured for this target.

The configured formats ['miniprotein', 'nanobody', 'peptide'] already include every geometry-favored format ['miniprotein'].

**Additional notes from the rationale module.**

- *campaign*: gc_5ljy

## 2. Evidence in silico

### The predicted complexes

**25** of 25 selected designs' predicted structures are included under `complexes/`, one file per design, named `<design_id>.<ext>` so each can be matched to its row in `designs.csv` by `design_id` without guesswork.

These cover the whole ranked set, not only the 20 rows of the upload CSV: a structure here whose design is absent from `competition_submission.csv` is one the submitted set left out, kept because the evidence for a design does not stop being evidence when the submitted set does not reach it.

Each of those 25 files was parsed and one of its chains carries exactly the sequence `designs.csv` lists for that design -- so the structure filed under a design really is a complex of that design, not of another one.

### The scores, and why those scores

**Why a different model scores the design than the one that designed it,
and how far that argument actually goes.** Every selected design is
re-folded by Boltz-2 and ipSAE is recomputed on that refold, so no score in
this bundle is a generator's own opinion of its own output: a score produced
by the designing model partly measures that model agreeing with itself, not
whether a binder and target actually form an interface. The limit of the
argument is stated here rather than left to be discovered. Boltz-2 did not
*write* these sequences, but it is not a predictor they are naive to --
BoltzGen's own filter ranks its candidates on Boltz-2 confidence, and this
pipeline's Mosaic path ranks and gradient-refines against Boltz-2 as well,
so candidates arrive already selected to make Boltz-2 confident. "The scorer
never designed this sequence" is accurate. "The scorer has never seen
anything like this sequence" is not, and this bundle does not claim it.

**Why the headline number is the lower of the two directions, not the
higher one the scoring script prints by default.** The Dunbrack `ipsae.py`
reference implementation prints the `max` of the two asymmetric ipSAE
directions (binder->target, target->binder). The published 0.61
rule-of-thumb threshold for "probably a real interface" is defined on the
`min` of those two directions, not the `max`. This bundle's headline column,
`ipsae_min`, is derived from the two directional rows rather than read off
the row the tool prints first.

**One predictor does the ranking, and the measurement that it is not an
idiosyncratic one.** The ranking rests on `ipsae_min` alone. On the 28 real
scored designs from this project's first end-to-end run, ranking on
`ipsae_min` reproduced the ordering the organisers' own published scoring
pipeline produces, exactly: Spearman 1.0000, Kendall tau 1.0000 (0 discordant
pairs of 377), top-20 overlap 20/20, top-5 5/5, and the same 8 of 28 designs
above the 0.61 threshold. That is one target and one run, so the magnitudes
are a single sample; the ordering agreement is the claim being made.

**Why `ipsae_consensus` is in the CSV but equal to `ipsae_min`.** It was
designed as `min(ipsae_min, esmfold2_ipsae_min)` -- a second ipSAE from
ESMFold2, computed by BoltzGen, taken conservatively so that a design
scoring well on only one predictor could not be carried by it. **No released
BoltzGen computes that column.** All 28 release artifacts (wheel and sdist)
of all 14 published versions were scanned byte-wise for the case-insensitive
substring `esm`: zero hits (`docs/TOOL_FACTS.md`). `esmfold2_ipsae_min` and
`ipsae_disagreement` are therefore empty on every real row, and
`ipsae_consensus` equals `ipsae_min` exactly. The columns are kept so the
absence is visible in the data rather than only in prose. Had that second
score existed it would not have been independent corroboration either:
BoltzGen, Boltz-2 and ESMFold2 share architectural ancestry, so agreement
between them is a consistency check between related models.


In this run, `ipsae_min` across the 25 selected designs ranges 0.157-0.545; `ipsae_consensus` ranges 0.157-0.545 (read from `designs.csv`).

### How the set was filtered

| stage | in | out | dropped | rationale |
|---|---:|---:|---:|---|
| `generated` | 654 | 654 | 0 | designs produced by both generators |
| `spec_compliance` | 654 | 654 | 0 | single chain, <=250 aa, 20 standard residues |
| `dedupe` | 654 | 649 | 5 | exact duplicate sequences removed |
| `sequence_qc` | 649 | 613 | 36 | hydrophobic run <= 8, GRAVY < 0.5, liability motifs |
| `self_consistency` | 613 | 542 | 71 | refold backbone RMSD < 4.0 A |
| `interface_confidence` | 542 | 217 | 325 | ipTM > 0.5 (not applied, no value recorded: interface PAE < 10.0 A) |
| `ipsae_threshold` | 217 | 64 | 153 | refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md) |
| `submission_floor` | 64 | 25 | 39 | score required of a SUBMITTED design > 0.15 (separate from the cascade gate; chosen on the EGFR ground-truth train half, see egfr_groundtruth/SELECTION_POWER.md) |
| `diversity_select` | 25 | 25 | 0 | cluster at 60% identity, <=2 per cluster, top 50 |

- **`generated`** (654 → 654, 0 dropped): The starting pool: every candidate either generator produced, before any filtering.
- **`spec_compliance`** (654 → 654, 0 dropped): Rejects designs that violate the competition's hard format rules (more than one chain, too long, or a non-standard residue). These are disqualifying regardless of how well a design would otherwise score.
- **`dedupe`** (654 → 649, 5 dropped): Rejects exact duplicate sequences. Both generators can independently rediscover the same sequence, and counting a duplicate twice would inflate the apparent size of the set without adding an independent design.
- **`sequence_qc`** (649 → 613, 36 dropped): Rejects sequences with manufacturability red flags -- an unpaired cysteine, long hydrophobic runs, poor solubility, or known liability motifs such as deamidation or glycosylation sites. These are properties of the sequence alone and don't depend on a structure prediction. Which of them are actually applied is the stage's own recorded rationale in the funnel table above, not this sentence: two gates this stage used to run -- a blanket cysteine ban and a predicted-instability cutoff -- were measured against 378 real laboratory outcomes, found to be removing real binders faster than non-binders, and turned off.
- **`self_consistency`** (613 → 542, 71 dropped): Rejects designs whose predicted backbone, refolded with the target present, deviates too far from the shape they were designed to have. A binder that can't keep its own designed shape under refolding is less likely to fold as intended.
- **`interface_confidence`** (542 → 217, 325 dropped): Rejects designs where the structure predictor itself is not confident the two chains form a defined interface at all, independent of the headline ipSAE threshold applied next.
- **`ipsae_threshold`** (217 → 64, 153 dropped): Rejects designs below the refold confidence threshold for actually forming a binder-target interface -- the primary structural evidence gate in this pipeline.
- **`diversity_select`** (25 → 25, 0 dropped): Not a quality rejection: this stage caps how many designs from the same sequence family can appear in the final set and guarantees representation across binder formats, so the submitted set isn't one lucky hit repeated fifty times.

### How diverse the designs are

Sequence diversity is measured as pairwise sequence identity: a global BLOSUM62 alignment between every pair of selected sequences, normalized by the length of the shorter sequence, with sequences greedily grouped into clusters at a fixed identity threshold (`pipeline/diversity.py`).

- final set: **25** designs in **22** sequence clusters (largest cluster: 4 designs)
- mean pairwise identity: **0.172** (median 0.156, max 0.848)
- binder format spread: {'miniprotein': 19, 'peptide': 1, 'nanobody': 5}
- sequence length range: 14-85 aa

**Structural diversity (e.g. TM-score / fold-level clustering) was not computed for this campaign: tmtools is not installed (No module named 'tmtools'); install it (`pip install tmtools`) to enable structural diversity, or ignore this -- selection and reporting fall back to sequence identity alone..** The figures above describe sequence diversity only and may understate how diverse the designs are structurally; this is stated rather than filled in with a sequence-only figure standing in for it.

## 3. Novelty

The generative models used here -- BoltzGen and Mosaic -- are the same ones
available to any other team entering this competition; they are not
themselves a novel contribution of this project. What is genuinely unusual
here is the epistemic work: checking whether this project's own scoring and
selection can be trusted, rather than only reporting what it produced. Each
item below is assembled from whatever of that checking work actually exists
for this build; an item with nothing to show is reported as not done, not
assumed.

### Positive control

**Run.** 6 control sequence(s) scored (`positive_control/records.jsonl`), matched against the committed dataset (`5ljy_a5_positive_control.jsonl`).

- known binder(s) (n=1): ipsae_min range 0.0047-0.0047
- shuffled negatives (n=5): ipsae_min range 0.0046-0.6807
- **NOT separated**: at least one shuffled negative scored as high as, or higher than, a known binder. On this control, this pipeline's scoring does not cleanly tell a real binder from an arbitrary sequence of the same length and composition.
- against this campaign's own filter threshold (ipsae_min > 0.0795): 0/1 known binder(s) clear it, 3/5 shuffled negative(s) clear it.

### Ranking measured against published laboratory outcomes

**Done, on someone else's target and someone else's wet-lab results.** This pipeline's own held-out scoring path (`modal/app_score.py::score_batch`: Boltz-2 refold + `ipsae.py`) was run over a published design competition round whose designs were actually assayed, and its ranking compared against which ones bound. Dataset: 378 designs with both a known outcome and a usable score, of which 53 bound. Full method, provenance and caveats: `egfr_groundtruth/REPORT.md` in the source repository.

- **AUROC of the headline score (`ipsae_min`) alone: 0.756** (95% bootstrap CI [0.689, 0.819]) -- above chance, with the whole confidence interval above 0.5.
  How this sits with the 0.512 cited under "Pitch": that pre-registered benchmark and this one are both over 378 assayed designs from the same published EGFR round, so this is most likely the same population measured twice -- raw ipSAE there, this pipeline's own refold-and-rescore path here -- rather than two different datasets. The two have not been matched design by design, so that identity is an inference from the target and the count; the 0.512 is reported alongside rather than treated as superseded.
- in the top 20 by score: 5 binder(s) against 2.80 expected from a random draw of 20 (1.78x, P(>= observed by chance) = 0.1324) -- a direction, not a result: chance is not excluded.
- **held out — the figure to quote: 6 real binder(s) on a 20-design shortlist, against 2.84 expected from a blind draw of the same size (2.11x, p = 0.044)** -- significant on a conventional 0.05 line, and modestly so. Measured on the 190-design half of that dataset that no threshold was fitted on, of which 27 bound.
  Before the filter audit the same cascade selected 0 designs on that held-out half, and therefore 0 binders: the gain is a change from nothing, not an improvement on something. `egfr_groundtruth/CASCADE_AUDIT.md` has the per-rule measurements behind the changes.
  And the part of it that does not flatter the ranking: inside the 37-design survivor pool the score's AUROC is 0.482 -- the threshold has already spent its ordering power, so the cascade is doing the work above the cut and the ranking is not doing much below it.
- over the **whole** labelled set, the full filter cascade at the shortlist size of 20 this benchmark was run at selected 20 design(s), 11 of which bound -- a larger number than the held-out one above, and partly in-sample: the `ipsae_min` threshold it runs at was fitted on part of this pool. It is reported for shape; the held-out figure is the result.

What this does not establish: it is one target, one competition round and 53 positives, none of them this campaign's target, so it measures whether this scoring path ranks better than chance somewhere real -- not how it will rank on the target we are actually submitting.

### Do the two generation paths agreeing mean anything?

Both generation paths in this pipeline sample candidate backbones from the same diffusion step: BoltzGen's own generator uses it directly, and this pipeline's Mosaic generator path also starts from BoltzGen diffusion output before SolubleMPNN inverse-folding and Boltz-2 refinement (`docs/TOOL_FACTS.md`, "What Mosaic's BoltzGen pipeline actually does"). They are not two independently proposed structural hypotheses -- they are one stochastic proposer with two different downstream sequence-design-and-refinement pipelines layered on it.

That matters for what agreement between them is worth. If the two generators' selected designs look similar, that could mean both paths independently converged on a real binding solution, or it could mean both inherited the same bias from the shared backbone sampler. This bundle cannot tell those two apart from agreement alone -- a third, structurally independent proposer would be needed to.

What has been measured is the weaker question, on a 219-design pilot campaign: does a design that the other path also arrived at score better? It does not. Within comparable designs -- same generation path, same binder format -- the correlation between a design's similarity to the nearest thing the other path produced and its own `ipsae_min` is zero: Spearman rho -0.004 by sequence identity, +0.014 by structural TM-score, both with 95% intervals spanning zero. Pooled over the whole run the correlation looks positive (+0.25 and +0.40) and that is an artifact of the five (path, format) cells having very different score distributions. So no promotion rule for cross-path agreement is applied anywhere in this pipeline's selection (`cross_generator/` in the source repository has the script, the per-design table and every number).

Per-generator breakdown of this campaign's 25 selected designs, read from `designs.csv`:

| generator | n | score range (ipsae_consensus, else ipsae_min) |
|---|---:|---|
| `boltzgen` | 18 | 0.157-0.545 |
| `mosaic_refined` | 7 | 0.173-0.525 |

### Declared contamination

This campaign's target validation (`validation.json`) recorded no non-protein material discarded from the target chain -- there is nothing to disclose for this item on this run. (`pipeline/validate_target.py` always drops any non-amino-acid residue before validation, for every target; this run's target simply had none.)

## 4. Pitch

What would have to be true for this submission to be wrong, stated plainly rather than buried in a subordinate clause.

### What the score can and cannot do, and why this is a shortlist rather than a prediction

A pre-registered benchmark ([binder-bench](https://github.com/ninaphatak/binder-bench)) tested 378 experimentally
assayed de novo binders against a real target and compared their ipSAE
scores to whether they actually bound. ipSAE's accuracy at telling real
binders from non-binders was **0.512** -- on a scale where 0.5 is a coin
flip and 1.0 is a perfect predictor. That is the *raw* metric, measured by
someone else; this pipeline's own scoring of the same 378 designs separates
them better, and the figures are under "Novelty" above rather than repeated
here, because they are a measurement this bundle makes of itself.

Both numbers point the same way about what a ranking is. ipSAE is the best
available in-silico proxy, and it is what this competition's rubric asks
for, but this bundle is a **prioritised shortlist, not a prediction that any
design binds.** Row 1 of the CSV is the design the available evidence likes
best among the ones generated -- it is not a design known, or even strongly
expected, to actually bind the target in a lab. Two measured reasons to hold
that line rather than merely say it: the separation above is built on 53
real binders on one target that is not this one, and inside the designs that
clear this cascade's own threshold the score has no ordering power left at
all. Treat every ranking in this bundle as a shortlist to test, not a
verdict.

### The two generators are not independent evidence

BoltzGen's own generator and this pipeline's Mosaic generator path both sample candidate backbones from the same BoltzGen diffusion step (see Novelty, above); they differ downstream, not in their structural proposer. If that shared proposer has a systematic blind spot for this target -- a binding mode or fold family it simply cannot produce -- both halves of this set miss it together, and agreement between them would not have caught that.

### The ranking rests on one predictor, and both generators were already selected against it

Every design here is ranked on `ipsae_min`, computed from a Boltz-2 refold. Boltz-2 did not write any of these sequences, but neither generator is naive to it: BoltzGen's own filter ranks its candidates on its Boltz-2 confidence outputs (`design_to_target_iptm`, `design_ptm`, `neg_min_design_to_target_pae`, two PLIP contact counts and delta-SASA), and this pipeline's Mosaic path ranks its refolds on a Boltz-2 loss and can gradient-refine against a differentiable ipSAE. The intended guard against that -- taking the minimum against a second, differently-trained predictor's ipSAE (`esmfold2_ipsae_min`), so a design could not be carried by the one predictor it was tuned toward -- is **not in force**, because no released BoltzGen computes that column (see "The scores, and why those scores"). A design that scores well by exploiting Boltz-2 specifically is the failure mode this submission cannot currently rule out.

### Non-protein material at the target is invisible to every generator

`pipeline/validate_target.py` drops any non-amino-acid residue (a glycan, a bound ligand, a metal) from the target chain before anything else runs, for every campaign, by design -- neither BoltzGen nor Mosaic is ever shown it. For this campaign specifically, `validation.json` recorded none -- the target chain used here had no non-protein material to drop.
