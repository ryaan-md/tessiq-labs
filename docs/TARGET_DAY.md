# Target day: structure file → uploaded submission

This is the run sheet for the day the competition target is revealed. It
assumes you are tired, that something has already gone wrong, and that you
want the next command rather than an explanation. Every non-GPU command
here was run against the pilot's real 219-design output while this sheet was
written, and the "what good looks like" numbers are that run's, not invented
examples. The GPU steps (5, 6, 8) are the Makefile's own targets and are not
re-run by a dry run, for the obvious reason.

**If an agent is executing this rather than a person, treat every command
below as literal: no invented flags, no substituted commands.** Every free
command was re-verified by execution with its real output quoted, every
branch made explicit, and the pre-flight checks catch the two config traps
this sheet leaves to judgement. The rule → cause → fix table at the end of
this file is the reference for a `build_bundle.py` refusal.

**Read these three things first, then don't read anything else until step 1.**

1. The only file the platform wants is `competition_submission.csv`:
   **two** columns, `name,sequence`, best design first. The organisers state
   no per-team design cap this round, so there is no row limit to obey — the
   default sends 50. `molecule_class` is **not** one of the columns; it used
   to be, under the previous round's spec, and now lives in
   `submitted_designs_with_metrics.csv`. Everything else in the bundle,
   including the required short `TOOLS.md` note, is supporting material the
   organisers encourage.
2. `submission/build_bundle.py` refuses to write a package that breaks a
   rule, and names the rule and the row. If it printed `[OK]`, the package
   is format-clean. You do not need to eyeball the CSV.
3. How many to send is a **decision, not a setting**, and it is unresolved.
   The previous round's scoring repository ranked entrants on the **mean**
   score across their whole submitted set, which would mean a weak design
   added at the bottom lowers your rank; the current round's page says
   nothing either way. Every bundle states this risk in its own notes. Step 9
   is where you decide.

Timings below are the pilot's measured ones: 219 designs generated, scored
and selected for **$22.29** of GPU, with generation the long pole. Budget
hours, not minutes, for steps 5–6; everything else here is seconds.

---

## 0. Before the target drops (do this the day before)

```sh
make setup                      # creates .venv, installs deps
make test                       # 700+ unit tests, ~15 s, no GPU
make probe                      # checks the Modal GPU driver answers
```

**Check:** `make test` is green and `make probe` prints a GPU. If `probe`
fails, you have a Modal auth or quota problem, and that is a much better
problem to have the day before.

---

## 1. Put the target structure where the pipeline can see it

The organisers hand over a structure. Two cases:

**(a) You have a file.** Drop it in and copy the demo config as a template:

```sh
cp ~/Downloads/<handed-over>.pdb targets/structures/
cp targets/pdl1.yaml targets/<target>.yaml
```

(`target.structure` may also be an absolute path to a file anywhere on disk —
checked, it works — so if moving the file is the thing going wrong, point at
where it already is and move on.)

Then edit exactly these six fields in `targets/<target>.yaml` and nothing
else:

| field | what to put |
| --- | --- |
| `name` | the campaign name; everything lands in `out/<name>/` |
| `target.structure` | path to the file you just copied |
| `target.chain` | the chain id of the target itself, not its partner |
| `hotspots` | the residues to aim at, in the numbering below |
| `target.numbering` | `author` = the numbers printed in the file and in papers; `sequential` = 1-based count of observed residues |
| `scoring.target_msa` | **the copied value is PD-L1's alignment.** Regenerate it for your target — see below |

`numbering` is the one field that fails silently. Getting it wrong aims a
whole campaign at the wrong residues and nothing downstream will tell you.

`scoring.target_msa` is the one that fails *late*. Copying `pdl1.yaml` copies
`targets/msa/pdl1_demo.a3m`, an alignment of PD-L1; `make score` compares its
query record against the chain it read and aborts, but that is after you have
paid for generation. Regenerate it now (Modal, CPU-only, cents):

```sh
.venv/bin/modal run modal/app_score_tools.py::fetch_msa \
    --config targets/<target>.yaml
```

and set `scoring.target_msa` to the path it prints.
`pipeline/config.py::read_a3m_query` checks the alignment against the
structure before any of this, for free.

**(b) You have a PDB id, and a known binding partner.** Let the pipeline
compute the hotspots:

```sh
.venv/bin/python run.py init targets/<target>.yaml --pdb <ID> --chain A --partner-chain B
```

---

## 2. Validate the target — hard gate, seconds, free

```sh
make validate TARGET=targets/<target>.yaml
```

**Check, in this order:**

- the `residue` column. Does residue 123 really come back as a tyrosine?
  That one-line eyeball is the cheapest defence against a wasted campaign.
- `max pairwise CA-CA`. Over ~15 Å and your "hotspots" are two interfaces,
  not one, and no single binder will cover them.
- the warnings. "Only marginally exposed" is survivable (the pilot had two).
  A hotspot bonded to a discarded heteroatom — a glycan or a metal — is a
  real risk: the generators never see that material, so re-read the warning
  before spending money.

The GPU stages refuse to start if this fails. Do not work around that.

---

## 3. Write down why this site and this format — free, seconds

```sh
.venv/bin/python pipeline/rationale.py targets/<target>.yaml \
    --reference-complex targets/structures/<complex>.cif --partner-chain B
```

Writes `out/<name>/rationale.json`. **Do not skip this.** "Rationale: why
this site, why this format" is one of the four scored criteria, and if this
file is missing the finished bundle says, in those words, that the argument
was not generated. `--reference-complex` is optional; without it the
contact-count evidence is simply absent and the module says so.

**Check:** the section it prints names your hotspots with contact counts and
recommends a binder format. If the recommended format is not one you
configured in step 1, go back and reconsider `binders:` before generating.

---

## 4. Price the run before paying for it — free

```sh
make boltzgen-plan TARGET=targets/<target>.yaml   # builds specs, dispatches nothing
make mosaic-plan   TARGET=targets/<target>.yaml
make bench-dispatch                               # wall-clock + cost per design
```

**Check:** the plan lists one line per shard with `num_designs` and `budget`,
and says how many run at once and how many wait. Those design counts must
add up to the `n_designs` you set in step 1 — this is the last point at
which a typo there is free.

For the money: the pilot's 219 designs cost **$22.29** all in, about 10¢
each (7.5¢ generation, 2.7¢ scoring), measured. Multiply by your own design
count before dispatching.

---

## 5. Generate — GPU, the long pole

```sh
make boltzgen TARGET=targets/<target>.yaml      # prints a run id, detached
make mosaic   TARGET=targets/<target>.yaml FLAGS="--n-denovo 0"
```

`FLAGS="--n-denovo 0"` on the mosaic line is not optional, and the reason is
worth ten seconds. `modal/app_mosaic.py`'s CLI defaults `n_denovo` to 4, so a
bare `make mosaic` prints "deep path (this dispatch): 66 item(s)" from the
budget and then dispatches **4** — measured by dry run. `--n-denovo 0` is
what makes it fall back to the budget's deep-path share. (Checked the other
way too: `MODE=generate` dispatches 8 per format, and
`MODE=generate FLAGS="--num-samples 0"` dispatches 66 per format, which is
three times the budget.)

Both dispatch **detached**: closing your laptop no longer kills the GPUs.
Write the run ids down. If shards fail or you lose the terminal:

```sh
make boltzgen-resume  RUN=<run-id> TARGET=targets/<target>.yaml   # only missing shards
make boltzgen-collect RUN=<run-id> TARGET=targets/<target>.yaml   # fetch finished ones
make mosaic-resume    RUN=<run-id> TARGET=targets/<target>.yaml MODE=refine
```

**Check:** `out/<name>/candidates.jsonl` has roughly the number of lines you
asked for. A short file is a partially-finished run — resume it rather than
pressing on with a thin pool.

---

## 6. Score — GPU

```sh
make score TARGET=targets/<target>.yaml
```

**Check:** the two counts match.

```sh
wc -l out/<name>/candidates.jsonl out/<name>/scored/records.jsonl   # pilot: 219 and 219
```

This is the refold-and-rescore step the whole evidence argument rests on; a
design missing from here is invisible to selection.

---

## 7. Select — free, seconds

```sh
make select TARGET=targets/<target>.yaml
```

**Check the funnel table it prints.** The pilot's, for comparison:

```
generated              219 -> 219
spec_compliance        219 -> 219
dedupe                 219 -> 219
sequence_qc            219 ->  90     <- the big one, usually cysteines
self_consistency        90 ->  62
interface_confidence    62 ->  62
ipsae_threshold         62 ->  10     <- the quality gate
diversity_select        10 ->  10
```

If the final set is **0**, nothing cleared the thresholds; that is a filter
decision, not a packaging problem, and it belongs upstairs before you spend
the rest of the day on a bundle. If the final set is small (the pilot's 10,
well under the 50 the builder would submit), that is fine and expected — the
submitted-set size does not have to bind.

**Also check** that `out/<name>/funnel.json` contains a `diversity_spec`
key:

```sh
grep -c diversity_spec out/<name>/funnel.json      # want: 1
```

Without it, a bundle built at a cap **below** your selected count falls back
to plain truncation by score and loses the cluster/fold-spread guarantee.
(The pilot's original artifact predates that key — a re-run of `select` with
current code puts it back, and the funnel is otherwise identical.)

---

## 8. Optional, GPU: the positive control

```sh
.venv/bin/modal run modal/app_positive_control.py::score_controls \
    --config targets/<target>.yaml
```

Scores a known binder plus shuffled negatives through the identical path a
real design takes. It costs GPU minutes and buys a calibration statement in
the Novelty section. Skip it only if the clock is against you; the bundle
reports its absence honestly either way.

`.venv/bin/modal`, not a bare `modal`, and the same goes for every Modal
command you type by hand. Every entrypoint here imports `pipeline/config.py`
locally before dispatching, so it runs under the CLI's own interpreter; a
`modal` installed outside this venv has no pyyaml and dies with
`could not import pipeline/config.py (No module named 'yaml')` before
reaching a GPU. The `Makefile` now does this for you via `MODAL`.

---

## 9. Decide how many designs to submit — free, seconds

```sh
make set-size-curve SCORED=out/<name>/scored/records.jsonl \
                    CURVE_OUT=out/<name>/set_size_curve
cat out/<name>/set_size_curve/set_size_curve.md
```

The table gives, for each set size: collection mean, lowest included score,
whether every design clears the 0.61 interface floor, and how many sequence
clusters and folds you keep. It ends with a recommended size and the rule
that produced it, stated so you can argue with it. Take it or overrule it,
but **write the sentence down** — you pass it to step 10 as
`--set-size-reason`, and the bundle records it where a judge can read it.

Two traps:

- the curve sweeps the **scored pool**, not the selected set, so it can
  recommend a size larger than the cascade actually selected (the pilot's:
  recommends 20, selected 10). The selected count wins.
- if your selected set is already under the cap, there is no decision to
  make: every design goes, and the bundle says the cap did not bind.

---

## 10. Build the package

```sh
.venv/bin/python submission/build_bundle.py out/<name> \
    --competition-cap 50 \
    --set-size-reason "<the sentence from step 9>"
```

Writes `out/<name>/submission_bundle/` (override with `--out`). On success
it prints the upload file's path. **On failure it writes nothing at all** and
names the rule and the row — see the table at the end of this document.

One thing it prints that is a warning, not a refusal: `[WARN] ... shipped
structure(s) do NOT carry their own design's sequence`. The upload CSV is
unaffected (it carries `designs.csv`'s sequences), but a reviewer opening
one of those complexes would read off a different molecule. If the clock
allows, find out why before attaching the `complexes/` directory.

`--competition-cap` is how many designs to submit, ranked best first. It
defaults to 50; the previous round's per-target limit of 20 is still
reachable as `--competition-cap 20`. It is no longer a limit the organisers
set, so pass the number step 9 decided on — and read the averaging risk the
bundle records before picking a large one.

---

## 11. Check the package independently — free, seconds

```sh
.venv/bin/python submission/validate_submission.py out/<name>/submission_bundle
```

Step 10 already ran these checks. Run them again anyway, because this one
reads the file **as it is on disk right now** — which catches the thing that
actually happens: someone opened the CSV in a spreadsheet to "just look at
it" and saved it back with a byte-order mark.

**Check:** `[OK] ... every check passed`, and no `NOTE:` line saying the
ordering rules could not be checked.

Run it once more immediately before uploading, on the exact file you are
about to upload. It takes under a second.

---

## 12. What to upload, and what the rest is for

Inside the bundle:

| file | required? | what it is |
| --- | --- | --- |
| `competition_submission.csv` | **required — this is the upload** | `name,sequence` and nothing else, best first |
| `TOOLS.md` | **required alongside the CSV** | the short note on tools used: what generated, predicted and scored, with versions |
| `submitted_designs_with_metrics.csv` | supporting material | the submitted designs with every metric, `molecule_class` and `submitted_rank` |
| `SUBMISSION.md` | optional, encouraged | the methods write-up: one section per scored criterion, every figure read from the run's own output |
| `designs.csv` | optional, encouraged | the full ranked set with every metric, unmodified |
| `complexes/<design_id>.cif` | optional, encouraged | one predicted complex per design in `designs.csv` — so if the cap bound, this holds structures for designs that are **not** in the upload, including the ones it left out. The extension follows the source file, so `.pdb` inputs ship as `.pdb` |
| `manifest.json` | optional | machine-readable record of what was built, including every format rule checked and its verdict |

The optional material is where the argument lives: three of the four scored
criteria reward the argument rather than the numbers. Attach it, or link to
it if the platform prefers a link — a link to supporting material is
allowed.

The upload CSV is written with RFC 4180 `\r\n` line endings. If a platform
ever objects, convert it and re-check the converted file — note that a bare
file needs `--csv`, and `--designs-csv` as well, or the ordering rules go
unchecked:

```sh
B=out/<name>/submission_bundle
tr -d '\r' < $B/competition_submission.csv > $B/upload.csv
.venv/bin/python submission/validate_submission.py \
    --csv $B/upload.csv --designs-csv $B/designs.csv
```

(Checked: the converted file passes, with the ordering rules checked.)

---

## When it refuses: rule → cause → what to do

Every refusal names a rule id. Each rule is tagged with where it comes
from: `ORGANISERS` (stated on their pages for this round — two columns,
`name` and `sequence`; one chain per design; up to 250 residues; the 20
standard residues; ranked best first), `PACKAGE` (our own integrity check),
and one `CHOICE` entry — how many designs to submit. The organisers state
**no** per-team cap this round, so the row count is our decision rather than
a limit, and it is enforced only so the upload file cannot disagree with the
size the bundle says it submits.

| rule | usual cause | what to do |
| --- | --- | --- |
| `length` | a design under 10 residues. The filter cascade has **no** lower length bound (`spec_compliance` tests `0 < length <= 250`), so a short design reaches the CSV | drop the row from the campaign's CSV, or raise `length_min` and regenerate. Do not hand-edit the sequence |
| `single_chain` | a `:`-joined or space-padded sequence cell | the generator or a hand edit put two chains in one cell; fix the source row |
| `residue_alphabet` | `X`/`B`/`Z`, a lowercase letter, or a non-standard code | regenerate that design. If the organisers turn out to permit more, `--allow-nonstandard-residues` downgrades this to a recorded note |
| *(not a rule id)* `binder_format ... has no known competition molecule_class mapping` | the campaign's `binder_format` column carries something unmappable. A spec-named format (`<campaign>_peptide`) is normalized automatically and recorded; anything else is refused rather than guessed | the message names every offending row at once. Either the generator mislabelled them or the format genuinely isn't submittable — decide which, don't widen the mapping to make the error go away |
| `row_count` | more rows than the submitted-set size the bundle declares | raise or lower `--competition-cap` to the number you actually mean to send |
| `columns` | the upload file's header is not exactly `name,sequence` — most likely a bundle built before the current round's requirements landed, still carrying `molecule_class` | rebuild with step 10 |
| `rank_order` / `best_overall_first` | the upload's row order does not match `designs.csv`'s `rank` column | do not reorder either CSV by hand; rebuild with step 10 |
| `known_design` | a name or sequence in the upload that `designs.csv` does not carry | the two files have drifted apart; rebuild from the campaign rather than patching one of them |
| `encoding` | a byte-order mark, a non-ASCII byte, a blank or ragged row | you edited the CSV in a spreadsheet. Rebuild with step 10 and don't open it again |
| `name_unique` / `sequence_unique` | the same design twice | a duplicate spends a slot under the cap without adding a design; rebuild |

If a refusal does not match anything above, the message itself carries the
rule's wording, the row number and the design name. Fix the campaign, not
the CSV: the CSV is generated, and the next rebuild overwrites a hand-fix
without mentioning it.
