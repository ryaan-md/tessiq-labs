# Verified tool facts

Everything here was read out of the upstream source, not from documentation.
Several upstream docs are wrong in ways that would silently corrupt results;
those are called out explicitly. Treat this file as the contract the pipeline
is written against.

> **On method, added 2026-11-28.** Every claim in this file is meant to come
> from reading a tool's installed source or running its commands, not from
> its docs — see §1 for how often upstream docs are wrong. One claim didn't
> get that treatment: §2's statement that `esmfold2_ipsae_min` is BoltzGen's
> native default ranking metric was written from a plausible reading of
> BoltzGen's own docs and was never checked against the installed package.
> It survived a documentation read and failed only when the software was
> actually run. See the dated correction in §2 for what was wrong, how it
> was caught, and what's true instead.

> **⚠️ `boltzgen`'s version string does not identify a tree. Added
> 2026-11-29.** Upstream `main`'s `pyproject.toml` declares
> `version = "0.3.2"` while sitting **153 commits ahead of the `v0.3.2`
> release**. So "BoltzGen 0.3.2" means two different pieces of software
> depending on whether you read the PyPI wheel or the git tree, and the
> difference includes whether ESMFold2 exists at all.
>
> This is the root cause of the apparent contradiction in §2. The row above
> and the §2 output tree were read from `main`; the 2026-11-28 correction was
> read from the released wheel. **Both reads were accurate.** Neither was
> careless — they were given the same version number for different code.
>
> **When citing BoltzGen in this file, say which one you read: a release
> (`pip download boltzgen==X.Y.Z`) or a git ref (`main`, SHA).** A bare
> version number is not a citation.
>
> `modal/app_boltzgen.py` pins `boltzgen==0.3.2` from **PyPI**, so the
> released wheel is what actually runs. Where this file describes `main`-only
> behaviour, it is labelled.

Verified 2026-11-28 against:

| Tool | Source | Version / HEAD |
|---|---|---|
| BoltzGen | `github.com/HannesStark/boltzgen` | **unreleased `main`, HEAD `6472b44`** (see the version warning below) |
| Mosaic | `github.com/escalante-bio/mosaic` | HEAD `6349d9e` |
| ipSAE | `github.com/dunbracklab/IPSAE` | `ipsae.py` v4, HEAD `6174cf9` |
| Adaptyv skills | `github.com/adaptyvbio/protein-design-skills` | (reference only) |

Modal environment, probed directly: **H100 80GB, driver 620.70.06, compute
capability 9.0, CUDA 13 capable.**

(Corrected 2026-11-28: this used to add "BoltzGen's ESMFold2 step needs a
CUDA 13 driver, so this is satisfied." The **released** 0.3.2 this pipeline
pins has no ESMFold2 step — see the dated correction under "BoltzGen's own
confidence metrics" in §2. The CUDA 13 capability itself was probed directly
and stands; only the ESMFold2 justification for caring about it is removed.
Refined 2026-11-29: the CUDA 13 requirement is real, but it belongs to
unreleased `main`, which does have an `esmfold2_scoring` step and does
require a CUDA 13 driver for it — upstream `README.md:100`. It is not a
precondition for anything the pinned release runs.)

---

## 1. ipSAE — the important one

### `ipsae.py` does NOT emit `ipSAE_min`, and does NOT write CSV

Adaptyv's `skills/ipsae/SKILL.md` describes `_chains.csv` / `_residues.csv`
with an `ipSAE_min` column, a comma delimiter, `n_contacts` and
`interface_dist`, and a stdout `Summary:` block. **None of that exists.** The
real script writes three whitespace-aligned files and prints nothing on
success.

Invocation (raw `sys.argv`, no argparse, all four args mandatory):

```
python ipsae.py <pae_file> <structure_file> <pae_cutoff> <dist_cutoff>
```

Output files, written **next to the structure file**:

```
<stem>_<pae>_<dist>.txt         # chain-pair scores, 24 columns
<stem>_<pae>_<dist>_byres.txt   # per-residue
<stem>_<pae>_<dist>.pml         # PyMOL script
```

Cutoffs are parsed with `float()` (v4 `ipsae.py:58-59`), then `int()`-truncated
and zero-padded to two digits for the filename (`:60-63`), so `10 10` gives
`_10_10`. A fractional cutoff is therefore accepted and does change the score,
but leaves no trace in the filename -- which is why this repository rejects one.
Line 1 of the `.txt` is **blank** (the header f-string starts with `\n`).

Chain-pair header, verbatim:

```
Chn1 Chn2  PAE Dist  Type   ipSAE    ipSAE_d0chn ipSAE_d0dom  ipTM_af  ipTM_d0chn     pDockQ     pDockQ2    LIS       n0res  n0chn  n0dom   d0res   d0chn   d0dom  nres1   nres2   dist1   dist2  Model
```

Each unordered chain pair produces **three rows**: `asym` A->B, `asym` B->A,
then `max`, followed by a blank line.

### Deriving ipSAE_min

`ipSAE_min` is the metric the 0.61 threshold is defined on (Overath et al.
2025, and Adaptyv's protein-qc skill: *"the minimum of the two asymmetric
ipSAE directions, not the average or max"*). The script computes **`max`** and
there is no `min` anywhere in the file.

```
ipSAE_min = min(ipSAE on row [Type=asym, Chn1=binder, Chn2=target],
                ipSAE on row [Type=asym, Chn1=target, Chn2=binder])
```

In the repo's own shipped example the two directions are `0.448952` and
`0.866498` — a 0.42 spread. Reading the `max` row where `min` is meant passes
designs the filter should reject. **Parse the two `asym` rows.**

The headline column is the one literally named `ipSAE` (6th), which is
`ipsae_d0res`. `ipSAE_d0chn` and `ipSAE_d0dom` are different normalizations,
not the published score.

### The cutoffs, and the target MSA — measured, 2026-11-29

The competition organisers publish the pipeline they score submissions with
(`adaptyvbio/nipah_ipsae_pipeline`, `Boltz-IPSAE.ipynb`). It calls `ipsae.py`
at **15 15** and folds the target against a **precomputed a3m**; this
repository hard-coded **10 10** and folded both chains single-sequence. Since
the organisers rank entrants on this score, both divergences were measured
rather than argued about, on the same 28 real scored designs, by re-folding
them and re-scoring the kept error matrices.

| change | median Δ `ipsae_min` | mean Δ | direction | discordant ranked pairs | Kendall τ-b |
|---|---|---|---|---|---|
| `pae_cutoff` 10 → 15, no MSA | **+0.000000** | +0.004307 | 4/28 up, 0 down, 24 identical | 1 / 378 | 0.9934 |
| `pae_cutoff` 10 → 15, with MSA | **+0.000000** | +0.001734 | 1/28 up, 0 down, 27 identical | 0 / 378 | 1.0000 |
| `dist_cutoff` 10 → 15 (at pae 15) | **+0.000000** | +0.000000 | 28/28 identical | 0 / 378 | 1.0000 |
| re-fold, settings unchanged | −0.003245 | −0.025417 | 14 up, 14 down, 0 identical | 24 / 378 | 0.8730 |
| **target MSA**, cutoffs matched | **+0.289843** | +0.265334 | 23/28 up, 5 down | **142 / 378** | 0.2487 |

Read the table downward. **The PAE cutoff barely matters and never hurts.**
Raising it 10 → 15 cannot lower a score and left 24 of 28 designs
bit-identical; the four that moved all sit below ipSAE 0.09, i.e. designs with
no interface to speak of. The mechanism is in the script: the chain-pair ipSAE
is the *maximum over aligned residues* of that residue's mean `ptm`
(`ipsae.py` `np.argmax` over `ipsae_d0res_byres`), and for any residue that
already sees every partner residue at PAE < 10, widening to 15 admits nothing.
Only a weak interface has partners sitting in [10, 15), and adding them raises
`n0res` → `d0res` → every pair's `ptm` from a near-zero base.

**`dist_cutoff` really is inert**, now from data and not only from reading the
code: 28 of 28 bit-identical.

**Both cutoff effects are an order of magnitude below the noise floor.** Boltz
`predict` defaults to `--seed None` — *no seeding* — and this pipeline passes
no seed, so re-folding the same sequence with byte-identical settings moves
`ipsae_min` by up to 0.202 and already reorders 24 of 378 ranked pairs. The
cutoff reorders one.

**The target MSA is the divergence that mattered.** With the alignment the
median `ipsae_min` over the same 28 designs goes **0.429 → 0.791**, and 142 of
378 ranked pairs swap — six times the re-fold noise floor, in the quantity
the organisers average across a whole collection to rank it. Scoring without
the alignment was running roughly 0.29 low against any competitor using the
published notebook. Both the shift and
the reordering are far outside what re-folding alone explains, though the
*per-design* deltas are a mix of the alignment's effect and that same
sampling noise.

Commands, run from the repository root:

```
modal run modal/app_score_tools.py::fetch_msa --config targets/pdl1.yaml \
    --out targets/msa/pdl1_demo.a3m
modal run modal/app_score.py --config targets/pdl1.yaml            # fold + score
modal run modal/app_score_tools.py::rescore --config targets/pdl1.yaml \
    --pae-cutoff 10 --dist-cutoff 10                               # CPU, no re-fold
modal run modal/app_positive_control.py::score_controls \
    --config targets/pdl1.yaml --out <somewhere>/with_msa.jsonl    # the control, both ways
```

**But a higher number is not a better prediction, and here it is only the
higher number.** The repository's own PD-L1 positive control — the real PD-1
ectodomain against five shuffles of it, same length and composition — was
scored both ways:

| | true positive | negatives (mean) | negatives (max) | margin TP − best negative |
|---|---|---|---|---|
| no MSA | 0.030386 | 0.042314 | 0.096394 | **−0.066008** |
| with MSA | 0.822960 | 0.594860 | 0.889083 | **−0.066123** |

Everything rises together: the known binder by +0.793, the shuffled negatives
by a mean of +0.553. The discrimination margin is unchanged (−0.0660 against
−0.0661) and still the wrong sign — a shuffle outscores the real binder in
both conditions. Against the cascade's refitted `filters.ipsae_min` of 0.0795
(§4 and `pipeline/config.py`) the alignment admits all six controls, and
without it the real binder is rejected while two shuffles are admitted:
neither setting discriminates here. On this evidence the alignment buys **comparability with the
organisers, not accuracy.** Nothing in this repository may describe it as an
improved prediction.

Weak as evidence of its own: one true positive and five negatives, one target.
The control was already failing to separate before this change, so the MSA did
not cause that; it did not fix it either. Note also the asymmetry it leaves —
the target gets an alignment and the binder chain does not (matching the
organisers), and the control's "binder" is a natural Ig domain that would
itself benefit from one.

One caveat on the absolute numbers, not on the comparisons. These folds were
produced with the `cuequivariance` kernels installed; the repository ships
`--no_kernels` instead (§6), which is the same operation by a different
implementation and is itself unmeasured. Every row of the table above is a
paired comparison inside one path, so the shifts and the orderings stand
either way; what is not established is whether `ipsae_min` is bit-identical
between the two paths.

Cost basis, from `modal billing report --show-resources` attributed by app id
and `modal billing rates` (H100 $3.95/hour): a 28-design re-fold is
**$1.39–$1.59**; re-scoring the same 28 designs at a different cutoff from the
kept error matrices is **$0.0009**. That ratio is the whole reason
`modal/app_score.py` keeps the matrices instead of deleting them.

### Other traps in `ipsae.py`

- **`dist_cutoff` does not affect ipSAE at all.** Contacts use only
  `pae_matrix < pae_cutoff`. The distance cutoff touches only the `dist1`/
  `dist2` columns and the output filename. `10 10` and `10 15` give identical
  ipSAE — read off the code, and confirmed on 28 real designs (above).
- Distances are **CB–CB**, not CA–CA (the README says CA–CA; the code uses CB,
  falling back to CA for glycine).
- Format detection is **substring matching on the paths**, not content
  sniffing: `.pdb`+`.json` = AF2, `.cif`+`.json` = AF3, `.cif`/`.pdb`+`.npz` =
  Boltz. A directory named `.../pdb_out/` mis-triggers.
- Boltz sibling files are found by `str.replace` over the **whole path**:
  `pae_file_path.replace("pae","plddt")` and `.replace("pae","confidence")`.
  Any directory containing the substring `pae` gets mangled. Required layout:

  ```
  <stem>.cif
  pae_<stem>.npz          # array key: 'pae'
  plddt_<stem>.npz        # array key: 'plddt'
  confidence_<stem>.json  # key: 'pair_chains_iptm'
  ```

- A Boltz confidence JSON missing `pair_chains_iptm` raises `KeyError` — the
  guard above it is immediately overwritten by an unconditional read (a real
  upstream bug).
- **Chai is not supported.** No code path. A bare `pae.npy` fails twice: wrong
  extension for detection, and wrong container for `np.load(...)['pae']`.
- Zero interface contacts gives `ipSAE 0.0` but `asymres` points at the first
  residue of the whole model. Screen on `n0res`/`nres1`/`nres2` being 0, not on
  `d0res`.
- pLDDT is rescaled to 0–100 **only for Boltz** input. pDockQ/pDockQ2 are
  calibrated on 0–100, so AF2 JSON with 0–1 pLDDT silently collapses pDockQ.
- PDB parsing ignores insertion codes (column 27) and reads one-character
  chain IDs only. mmCIF takes chain from `auth_asym_id` but residue number
  from `label_seq_id`.
- Exits 0 and prints nothing even when ipTM is missing. Validate by parsing
  the `.txt`, never by exit code.

---

## 2. BoltzGen

### Numbering — the silent killer

From the README, emphasis theirs:

> All residue indices are one-based. For mmCIF file selections, the residue's
> `label_seq_id` matches the selection index when sequence numbering starts at
> 1 and is consecutive. **Do not use the author number `auth_seq_id`.**

So a hotspot written as `Y123` from a paper is **not** `123` to BoltzGen. For
our PD-L1 chain (author 18–132) it is `106`. `pipeline/validate_target.py`
does this conversion from observed coordinates and prints the residue identity
back for eyeballing.

`boltzgen check <spec>.yaml --output DIR` writes a CIF with
B-factor = `100*design_mask + 80*binding_type`, which lets the selection be
verified visually in PyMOL/Mol*.

### CLI

```
boltzgen run <spec.yaml ...> --output DIR --protocol <P> --num_designs N --budget K
```

Defaults that differ from Adaptyv's skill doc:

| Flag | Real default | Skill doc claims |
|---|---|---|
| `--num_designs` | **10000** | 10 |
| `--budget` | 30 | — |
| `--refolding_rmsd_threshold` | 2.5 (2 for peptide) | 2.0 |
| `--num_workers` | 1 | — |
| `--diffusion_batch_size` | None -> 1 if n<100 else 10 | — |

Flags use **underscores**; there is no `--input-yaml`.

**There is no `--seed` flag.** The diffusion step is not seedable from the
CLI; only `filtering random_state` is. Runs are therefore not bit-reproducible
— record design counts and hashes instead of expecting replay.

Protocols (6): `protein-anything`, `peptide-anything`,
`protein-small_molecule`, `nanobody-anything`, `antibody-anything`,
`protein-redesign`.

**`configure` itself requires a GPU** — it provisions the ESM runtime and
asserts `torch.cuda.is_available()`. You cannot warm it in a CPU-only build
step.

### Binder formats

| Format | Supported | Mechanism |
|---|---|---|
| Miniprotein | yes | `protein-anything`, `sequence: 55..85` |
| Peptide | yes | `peptide-anything`, `cyclic:`, disulfide via `bond` |
| Nanobody / VHH | yes | `nanobody-anything` + scaffold YAMLs in `example/nanobody_scaffolds/` (CDR redesign) |
| Fab (H+L) | yes | `antibody-anything` + 14 Fab scaffolds |
| **scFv** | **no** | zero hits repo-wide. Mosaic has none either. |

scFv is therefore *not* offered by either upstream tool. It would have to be
built as a `fuse:`d construct with no validated precedent, so this pipeline
does not claim it.

### YAML grammar (keys are whitelisted; unknown keys raise)

```yaml
entities:
  - protein:
      id: B
      sequence: 55..85            # int = fixed length; N..M = sampled range
      secondary_structure: HHHLLL # optional, H/E/L (or range form)
  - file:
      path: target.pdb            # resolved RELATIVE TO THE YAML FILE
      include:
        - chain: {id: A}
      binding_types:
        - chain:
            id: A
            binding: 39,96,105..107   # 1-indexed sequential, inclusive ranges
      structure_groups: "all"     # INSIDE the file entity -- see below
constraints:
  - total_len: {min: 10, max: 20}
```

**`structure_groups` belongs inside the `file:` entity, not at top level.**
`schema.py:1926` reads it as `file.get("structure_groups", None)`. Because the
key *is* on the global whitelist, a top-level `structure_groups` raises no
error — it is **silently ignored**. Confirmed against
`example/cyclotide/3ivq.yaml` and `example/binding_disordered_regions_of_proteins/*.yaml`,
which all indent it inside the file entity. The column-0 occurrences in
`example/fab_scaffolds/*.yaml` and `example/nanobody_scaffolds/*.yaml` are not
counter-examples: those files are *bare file-entity bodies* with no
`entities:` wrapper, so column 0 is already the file-entity level there.

Only `entities:` and `constraints:` are valid at top level.

Range grammar: `13`, `5..7` (inclusive), `..5`, `55..`, comma-separated,
`"all"`. Index `0` is an error.

### Outputs

No FASTA anywhere. Sequences live in CSV.

```
OUT/
├── intermediate_designs/<stem>_<NNN>.cif
├── intermediate_designs_inverse_folded/
│   ├── refold_cif/<id>.cif              # Boltz-2 refolded complex
│   ├── refold_design_cif/<id>.cif       # binder alone
│   ├── fold_out_npz/<id>.npz            # interaction_pae is a SCALAR, not a matrix
│   └── aggregate_metrics_analyze.csv    # main table, has designed_sequence
└── final_ranked_designs/
    ├── final_<budget>_designs/rank<K>_<id>.cif
    ├── all_designs_metrics.csv
    └── final_designs_metrics_<budget>.csv
```

> **Corrected 2026-11-28:** this tree used to also list
> `esmfold2_scores/<id>.npz` and `esmfold2_scores/<id>.cif` under
> `intermediate_designs_inverse_folded/`. Removed — no such directory, or
> anything named `esmfold2*`, exists anywhere in **released** BoltzGen
> 0.3.2's source. See the correction under "BoltzGen's own confidence
> metrics" below for how this was checked.
>
> **Refined 2026-11-29:** that removal is right for the pinned release and
> wrong as a statement about BoltzGen. Unreleased `main` writes exactly that
> directory, and writes four files per design, not two:
> `esmfold2_scores/<id>.{json,input.json,cif,npz}` — read from
> `task/esmfold2/score.py:42-53` and `contract.py:load_result`, which rejects
> a result whose `.cif` **and** `.npz` siblings are not both present. So the
> tree as originally written was a correct reading of `main`. Keep it out of
> the release tree above; do not conclude the paths were imagined.
>
> This matters because `modal/app_boltzgen.py` already harvests
> `esmfold2_scores/*.npz` and `*.cif` (lines 131, 535-545, 1010-1024). That
> code is dormant against the pinned release and **correct** against `main`.
> Do not delete it as dead.

Key CSV columns: `designed_sequence`, `designed_chain_sequence` (chains joined
by `:`), `num_design`, `design_ipsae_min`, `design_to_target_ipsae`,
`target_to_design_ipsae`, `design_iptm`, `design_ptm`, `complex_plddt`,
`bb_rmsd`, `filter_rmsd`, `plip_hbonds_refolded`, `plip_saltbridge_refolded`,
`delta_sasa_refolded`, `design_hydrophobicity`, `<AA>_fraction`,
`liability_*`, `final_rank`, `quality_score`. (Corrected 2026-11-28: dropped
`esmfold2_ipsae_min`, `esmfold2_design_to_target_ipsae`,
`esmfold2_target_to_design_ipsae`, `esmfold2_ptm` — none of these columns
exist; see below.)

Read with `boltzgen.data.parse.table.read_metrics_table`, not bare
`pd.read_csv` — `NA` is a valid amino-acid sequence and pandas turns it into
NaN.

### ~~BoltzGen already computes a held-out ipSAE~~ — not in any release; corrected 2026-11-28, scoped 2026-11-29

> **This whole subsection, as originally written below, is wrong about the
> software this pipeline runs.** Kept struck through rather than deleted, so a
> reader who remembers the old claim can see it was tested and found false,
> not quietly dropped.
>
> **Scoped 2026-11-29:** it was written from unreleased `main`, where an
> ESMFold2 scorer genuinely exists. It is false for every *release*. It is
> also, even on `main`, wrong in its specifics — see the "no version to bump
> to" note below for what `main` actually ranks on.

~~`esmfold2_ipsae_min` is min of both directions, PAE < 10 Å, per-residue d0,
best of 5 ESMFold2 samples. It is the **default ranking metric** for every
polymer protocol, and it is computed by ESMFold2 — a different model from the
BoltzGen diffusion generator and the Boltz-2 refolder. Boltz iPTM is
explicitly *diagnostic only* for these protocols.~~

~~Default polymer ranking weights (larger = down-weighted):
`{esmfold2_ipsae_min: 1, design_ptm: 1, plip_hbonds_refolded: 2,
plip_saltbridge_refolded: 2, delta_sasa_refolded: 2}`.~~

Always-on hard filters (unaffected by the above — independently confirmed):
reject any `X` in the sequence; `filter_rmsd < 2.5`; `filter_rmsd_design <
2.5`. With `filter_biased=true` (the default), each of ALA/GLY/GLU/LEU/VAL
fraction must be `< 0.3`. Dedupes on `designed_sequence`.

#### BoltzGen's own confidence metrics — correction, 2026-11-28: no ESMFold2 in any release, no ipSAE-based ranking

**How this was checked.** No GPU was available to actually run BoltzGen, so
this is a source-level check, not a runtime one: `pip download --no-deps
boltzgen==0.3.2` (the exact version `modal/app_boltzgen.py` pins) from PyPI,
unzipped the wheel, and read/grepped the 131 files of extracted source
directly, rather than its README or any example config.

**Findings:**

- Case-insensitive `grep -r "esm"` over the entire extracted package: **zero
  hits.** No module, string, or comment anywhere mentions ESMFold2, ESM-2, or
  ESMC.
- `boltzgen-0.3.2.dist-info/METADATA` lists 35 `Requires-Dist` entries; none
  is `esm`/`fair-esm` or anything ESM-named.
- The pipeline's step list, `boltzgen/cli/boltzgen.py:step_names`, is
  exactly `design, inverse_folding, design_folding, folding, affinity,
  analysis, filtering`. No ESMFold2 step exists, and the `folding` step's own
  checkpoint (`ARTIFACTS["folding"]`) is `boltz2_conf_final.ckpt` — Boltz-2,
  not ESMFold2.
- `design_ipsae_min`, `design_to_target_ipsae`, and `target_to_design_ipsae`
  *do* exist as real columns, but they come from `compute_ptms()` in
  `boltzgen/model/modules/confidence.py`, run on the same Boltz-2
  `pae_logits` the `folding` step already produces
  (`boltzgen/model/models/boltz.py`, `pred_dict["design_ipsae_min"] =
  out["design_ipsae_min"]`). That is BoltzGen's own folding model scoring its
  own output in the same forward pass — not a second, independent predictor.
  It is the opposite of "held-out."
- The ranking weights BoltzGen actually uses
  (`boltzgen/task/filter/filter.py`, `Filter.__init__`, the non-affinity
  default — this pipeline's protocols) are:
  `{design_to_target_iptm: 1, design_ptm: 1, neg_min_design_to_target_pae: 1,
  plip_hbonds_refolded: 2, plip_saltbridge_refolded: 2,
  delta_sasa_refolded: 2}`. No ipSAE-named metric is in that dict at all.
  `design_ipsae_min` appears only, conditionally, in optional
  summary-table/plot column lists (`"design_ipsae_min" if "design_ipsae_min"
  in self.df else "design_iptm"`) — it is never the ranking key.

**What BoltzGen 0.3.2 actually ranks on:** its own Boltz-2 confidence output
— `design_to_target_iptm`, `design_ptm`, and `neg_min_design_to_target_pae`
— plus two PLIP interaction counts and ΔSASA, all produced by the same
Boltz-2 model this pipeline already uses for refolding. By default it does
not rank on, and for most protocols does not even surface as a ranking
input, anything from an independent structure predictor.

**Consequence for this pipeline (flagged here, not fixed here — scoring
design is a different owner's decision):** `pipeline/selection.py`'s
`DesignRecord.ipsae_consensus` / `ipsae_disagreement`, and
`modal/app_score.py`'s module docstring, both reason about
`min(ipsae_min, esmfold2_ipsae_min)` on the premise that BoltzGen supplies an
independent `esmfold2_ipsae_min` input that Mosaic doesn't optimize against.
That input does not exist in BoltzGen 0.3.2. As implemented today, the
consensus therefore always has exactly one non-`None` input and reduces to
plain `ipsae_min` — the minimum-of-two-predictors argument is correctly
implemented, it just has only one predictor to take the minimum of. That is
not the same as the consensus mechanism being wrong; it's one of its two
inputs being absent.

#### There is no version to bump to — checked exhaustively 2026-11-29

The obvious cheap fix for the missing second predictor is "upgrade BoltzGen."
It was investigated and **it does not exist.** Recorded here so nobody spends
the day on it twice.

**Every release was checked, not just the pinned one.** All 28 release
artifacts — the wheel *and* the sdist for each of the 14 published versions —
were downloaded and every file's bytes scanned for the case-insensitive
substring `esm`. **Zero hits in all 28.** Not a module, string, comment or
dependency name. The sdists were checked specifically to rule out a packaging
exclusion dropping `task/esmfold2/` from the wheels; the 0.3.2 sdist's
`src/boltzgen/task/` is exactly `__init__.py, analyze/, filter/, predict/,
task.py, train/`.

- **0.3.2 (2026-05-01) is the newest release.** PyPI lists 14 versions,
  0.1.0 → 0.3.2; GitHub's latest tag is `v0.3.2`. The pin is already current.
- **ESMFold2 is `main`-only and post-dates every release.** First commit
  touching `src/boltzgen/task/esmfold2/` is `5c3930f05`, 2026-10-04 — five
  months after 0.3.2 shipped. `contents/src/boltzgen/task?ref=v0.3.2`,
  `?ref=v0.3.1` and `?ref=v0.3.0` all lack `esmfold2/`.

**Taking `main` instead is not a free win** (`compare/v0.3.2...main`: 153
commits, 104 files). Three independent reasons, the first decisive:

1. **ESMFold2 is not additive upstream — it replaces ranking terms, and has
   no off switch.** `task/filter/filter.py` on `main`: `use_esmfold2 = not
   use_affinity` (:219), then for every non-affinity protocol (:267-270)
   `del self.metrics["design_to_target_iptm"]`,
   `del self.metrics["neg_min_design_to_target_pae"]`,
   `self.metrics[esmfold2_score_key] = 1`. Upstream's `docs/esmfold2.md` says
   it outright: *"ESMFold2 replaces the interface iPTM and minimum-interface-PAE
   ranking terms, including the ranking tie-breaker."* It is also **mandatory**
   — `filter.py:415` raises `ValueError("Missing ESMFold2 scores; run
   esmfold2_scoring and analysis before filtering")`. You cannot have `main`'s
   ESMFold2 column without `main`'s ranking.
2. **The same commits move the generator's inputs.** Cyclic-polymer mask
   rewritten and MSA pairing fixed (`data/feature/featurizer.py`); ligand crop
   indices changed from `token_idx` values to row positions
   (`data/crop/multimer.py`); parse layer rewritten
   (`data/parse/schema.py`, +271/−151); a new `solublempnn` inverse-folding
   option; `liability_modality=antibody` added to the antibody/nanobody
   protocol defaults; `filter_bindingsite` semantics changed from "within 4 Å"
   to "`bindsite_under_8rmsd >= 0.0001`". (The `model/modules/diffusion.py`
   change is inside `compute_loss` — training only, no inference effect.)
3. **The install is a different shape.** `main` adds `uv` as a *runtime*
   dependency and provisions a second, isolated Python env from
   `resources/runtime/esmfold2.txt` pinning `esm==3.4.1.post1` and the **CUDA
   13** wheel stack, while BoltzGen's own env stays cu12. Upstream README:100
   — "~6 GB for Boltz, plus ~33 GB for ESMFold2 weights and runtime." Weights
   are revision-pinned (`biohub/ESMFold2` @ `8fc3ff47…`, `biohub/ESMC-6B` @
   `af1602ba…`) and `task/esmfold2/NOTICE.md` states "Model weights remain
   governed by their publishers' licenses" — worth a deliberate licence read
   before any submission depends on it.

**The score-only shortcut is also blocked.** Running just `main`'s
`esmfold2_scoring` over designs generated by 0.3.2 fails
`task/esmfold2/score.py:55`: *"Missing full-source context. Regenerate with
the original YAML/files…"*. `source_context` is new on `main`
(`data/source_context.py`, produced in `data/parse/schema.py:1427+`, carried
into the design NPZ by `task/predict/writer.py:510-516`) and 0.3.2 designs
cannot have it. The `source_context_dir` sidecar escape means
hand-constructing per-design full-source-context JSON against an unreleased
internal schema — where being subtly wrong yields subtly wrong ESMC context
rather than an error.

**Cost, if it ever is adopted** — upstream's measurements
(`docs/esmfold2-performance.md`, H200, 2026-10-05), not ours: ~28.6 s per
552/428-token complex on `auto`, 13.2–23.0 GiB peak, ~92 s one-time model
load. This project's ~300–450-token complexes imply **≈20–30 GPU-seconds per
design**, i.e. ~7 GPU-hours per 1,000 designs. The `fused` backend roughly
halves that but upstream warns it "can change structures and scores," so it
is not a free speedup for a scoring column.

**And it would buy rigour, not accuracy.** This whole predictor family scores
AUC 0.512 against 378 experimentally assayed binders, and BoltzGen, Boltz-2
and ESMFold2 share architectural ancestry — so their agreement is a
consistency check, **not independent corroboration**, and must not be written
up as one.

### Weights / environment

- `boltzgen download all --cache DIR` fetches ~6 GB (Boltz + moldir) — the 6
  `ARTIFACTS` entries (`design-diverse`, `design-adherence`, `inverse-fold`,
  `folding`, `affinity`, `moldir`). (Corrected 2026-11-28: this said "7
  entries"; counted directly off `boltzgen/cli/boltzgen.py`'s `ARTIFACTS`
  dict in the 0.3.2 source — it has 6.)
- **Corrected 2026-11-28, replacing the two bullets that used to be here:**
  those bullets said BoltzGen also needs a separate, not-downloaded-by-`all`
  ~33 GB ESMFold2 stack (27 GB `biohub/ESMFold2` + 6 GB `biohub/ESMC-6B`,
  plus ~6 GB of `uv` runtime), to be warmed into `HF_HOME`/`HF_HUB_CACHE` and
  `UV_CACHE_DIR` separately, budgeting ~45 GB of persistent cache overall.
  That stack does not exist **in the pinned release**: boltzgen 0.3.2 from
  PyPI has no reference to ESMFold2/ESMC anywhere in its source or
  dependencies (see the correction under "BoltzGen's own confidence metrics"
  above), and does not shell out to `uv` at all (`grep -rn '\buv\b'` over
  the installed package: zero hits). There is nothing beyond the ~6 GB above
  to fetch or warm, and no 45 GB budget to plan for.
- **Scoped 2026-11-29:** those deleted bullets were an accurate reading of
  unreleased `main`, which does add `uv` as a runtime dependency and does
  need ~33 GB of ESMFold2/ESMC weights plus ~6 GB of uv runtime. The
  `tessiq-boltzgen-uvcache` Modal volume exists for that path. Keep the
  budget out of the release plan; don't re-derive the numbers if `main` is
  ever adopted — see "There is no version to bump to" above.
- Recommended production scale: **10,000–60,000 designs.**

---

## 3. Mosaic

- **Python pinned to `==3.12.*`**, `required-environments = linux x86_64`,
  CUDA 12 (`jax[cuda12]`). It cannot run on macOS at all.
- Install: `uv sync --group jax-cuda --all-extras`. The `all` extra is
  required for BoltzGen, AlphaFold2, ESM-2 and expert featurization; without
  it you get a torch-free jfold-only install.
- No CLI, no console scripts. `src/mosaic/__init__.py` is empty; import by
  full module path (`from mosaic.models.boltz2 import Boltz2`).
- Examples are **marimo notebooks**, not importable scripts, and read data by
  relative path (`PDL1.pdb`, `stability.eqx`), so CWD must be the repo root.
- Cache: `MOSAIC_CACHE_DIR` (default `~/.cache/mosaic`).

### Differentiable ipSAE

`mosaic.losses.structure_prediction` provides `IPSAE_min()`,
`BinderTargetIPSAE(reduce=jnp.max)` and `TargetBinderIPSAE(reduce=jnp.max)`,
implementing Dunbrack 2025 with `pae_cutoff=10.0` hardcoded. These are
**differentiable**, so ipSAE can be optimized directly rather than only
filtered on.

Losses compose by operator overloading into a weighted sum; the scalar must be
on the **left** (`4 * BinderTargetContact()`) and must be a Python `int`/
`float`. Lower is better. Structure-prediction terms have signature
`(sequence, output, key)` and must be wrapped by
`model.build_loss(loss=..., features=...)` before an optimizer can call them.

> Adaptyv's mosaic skill documents `build_multisample_loss(...)`. **That does
> not exist.** The real API is `build_loss(*, loss, features, recycling_steps,
> num_samples=1, reduction=jnp.mean, sampler=None)`.

The pipeline's ranking loss, from `examples/boltzgen_pipeline.py`:

```python
ranking_loss = 1.0 * IPTMLoss() + 0.5 * TargetBinderIPSAE() + 0.5 * BinderTargetIPSAE()
```

### Hotspots in Mosaic

No first-class `hotspots=` argument on the differentiable path. Epitope
restriction is an index array, **0-based into the target token block**:

```python
BinderTargetContact(epitope_idx=[38, 95, 104, 105, 106], paratope_idx=None,
                    contact_distance=20.0)
```

The binder is always the **first chain, at token offset 0**.

### What Mosaic's BoltzGen pipeline actually does

It does **not** gradient-refine BoltzGen output. `BoltzGenOutput` has no
distogram/PAE/pLDDT, so no `sp.*` structure loss applies to it. The flow is:

1. BoltzGen diffusion generates all-atom backbones (`boltzgen_trunk`,
   `boltzgen_denoiser`, `boltzgen_sampler`, then `jfold.sampling.sample`)
2. SolubleMPNN inverse-folds the sequence (`inverse_fold`, Cys biased to -1e6)
3. Boltz-2 refolds the complex, best-of-5 by `ranking_loss`
4. Boltz-2 refolds the binder alone
5. Filter on three backbone RMSDs < 2.5 Å, then rank

Gradient refinement with `IPSAE_min()` is an addition this pipeline makes on
top, using Boltz-2's `build_loss`.

Optimizer: `simplex_APGM(loss_function=..., x=..., n_steps=..., stepsize=...)`,
with stepsize ≈ `0.1 * sqrt(binder_length)`, typically 100–150 steps plus a
20–30 step sharpening pass at higher `scale`.

Post-training RL'd BoltzGen weights:
`hf_hub_download("escalante-bio/boltzgen-posttraining", "boltzgen1_diverse_rl.eqx")`.

---

## 4. QC thresholds (Adaptyv protein-qc)

| Category | Metric | Standard | Stringent |
|---|---|---|---|
| Structural | pLDDT | > 0.85 | > 0.90 |
| | pTM | > 0.70 | > 0.80 |
| | scRMSD | < 2.0 Å | < 1.5 Å |
| Binding | **ipSAE_min** | **> 0.61** | **> 0.70** |
| | ipTM | > 0.50 | > 0.60 |
| | PAE_interaction | < 12 Å | < 10 Å |
| Expression | Instability index | < 40 | < 30 |
| | GRAVY | < 0.4 | < 0.2 |
| | ESM2 PLL (normalized) | > 0.0 | > 0.2 |

Sequence liability regexes:

```python
LIABILITIES = {
    "deamidation":     (r"N[GSNTH]",        "NG/NS high, NN/NT moderate"),
    "isomerization":   (r"D[GSTDH]",        "Asp isomerization"),
    "N-glycosylation": (r"N[^P][ST]",       "NxS/T sequon"),
    "polybasic":       (r"[KR]{3,}",        "proteolysis / charge patch"),
    "hydrophobic_run": (r"[AILMFWVY]{6,}",  "aggregation"),
}
# plus: odd cysteine count -> unpaired disulfide
```

Reported experimental AUCs for ranking real binders: ipTM ~0.64, PAE ~0.65,
ESM2 PLL ~0.72, composite ~0.75+.

**Counterpoint worth keeping in view:** an independent pre-registered benchmark
against 378 experimentally assayed de novo EGFR binders
(`github.com/ninaphatak/binder-bench`) found ipSAE's AUC for predicting actual
binding was **0.512 — chance**. ipSAE is the requested ranking metric and the
best available in-silico proxy, but it is a proxy, and a single-metric ranking
should not be presented as a confident prediction of binding.

**And the counterpoint to the counterpoint, measured here rather than cited:**
this repository re-folded and re-scored those same 378 designs through its own
path and measured **AUROC 0.756** (95% bootstrap CI 0.689–0.819) --
`egfr_groundtruth/`. The 0.512 is someone else's measurement of the raw
metric; the 0.756 is ours, of ours, on the same population. Both are reported,
neither supersedes the other on this evidence, and the table above is still a
table of **thresholds as published** rather than the ones this pipeline
applies: `forbid_cysteine` and the instability-index gate were measured
against those laboratory outcomes, found to remove real binders faster than
non-binders, and turned off, and `ipSAE_min` is refit from 0.61 to 0.0795 on a
training half. What ships is `pipeline/config.py`'s `FilterSpec`, with the
reason for every value beside it.

---

## 5. Biopython — what the writers and SASA actually do

Verified 2026-11-29 against **Biopython 1.88** (the version in `.venv`), by
reading the bytes the writer emits and the numbers `ShrakeRupley` returns —
not from the Biopython docs.

### `MMCIFIO` renumbers `label_seq_id` and preserves `auth_seq_id`

This is what makes cropping a target safe (`pipeline/crop.py`), so it was
checked directly. Writing PDB 1AO6 chain A — whose author numbering starts at
**5**, not 1 — through `fetch_structure.extract_chain` gives:

```
group  comp  label_seq_id  auth_seq_id
ATOM   SER              1            5      <- first polymer residue
HETATM HOH              .          605      <- heteroatoms get '.'
```

So, for any file this pipeline writes through `MMCIFIO`:

- `auth_seq_id` is the residue's own author number, **unchanged**. This is
  the mapping back to the full-length protein, and it survives both
  `extract_chain` and a crop.
- `label_seq_id` is **renumbered from 1**, consecutively, over the polymer
  residues actually written — and is `.` for heteroatoms.

That matters because BoltzGen selects on the stored polymer sequence position
and its README is explicit that `label_seq_id` matches the selection index
"when sequence numbering starts at 1 and is consecutive" (§2). A file written
here satisfies that **by construction**, so the 1-based index computed from
observed residue order in `validate_target.validate()` is the index BoltzGen
wants — for a cropped file exactly as for a full one. A crop therefore needs
no special case in `specgen.py`; it only needs recording.

Corollary worth knowing: `label_seq_id` in a file written here is *not*
comparable to `label_seq_id` in the original deposited file once anything has
been dropped. Only `auth_seq_id` is stable across the two.

### `ShrakeRupley` includes every atom in the entity, water included

`ShrakeRupley().compute(model, level="R")` computes over all atoms present in
the entity it is handed, with no notion of polymer membership — so
crystallographic water, cryoprotectants and ions all occlude the protein
surface, and the resulting relative SASA is lower than the real solvent
exposure of the biological molecule.

This is not a small effect, and it scales with how many waters were resolved
(i.e. with structure size and resolution). Measured by computing relative
SASA twice over the same file, once as deposited and once with solvent
detached:

| Structure | Chain | Residues | Waters | Residues reading `relSASA < 0.15` |
|---|---|---|---|---|
| 1AKI (lysozyme) | A | 129 | 78 | 63 → **48** |
| 1PPI (α-amylase) | A | 496 | 393 | 344 → **263** |
| 1TIM (TIM) | A | 247 | 0 | 105 → 105 (no change) |

That is **15** residues on 1AKI and **81** on 1PPI that read as buried only
because of water.

> **Re-measured later, and it moved by one.** `docs/evidence/water-exposure.py`
> runs the same two-pass computation through the project's own SASA code and
> gets 15 on 1AKI and **80** on 1PPI (347 → 267 rather than 344 → 263); it
> also holds cryoprotectants out alongside water, where the table above
> strips water alone. `docs/GUIDE.md` §2.3 and the explainer all
> quote the live figure, 80, because it is the one a reader can reproduce by
> running the script. Both runs are real; the table above is kept as the
> record of the first, and the one-residue difference is not worth resolving
> further than saying it exists. `relSASA < 0.15` is a hard error in
`validate_target.validate()` — it tells the user a binder cannot contact the
residue and suggests they have the numbering convention wrong, which is
false advice for a genuinely exposed residue with an ordered water on it.

Stripping **water alone** accounted for every false burial in both cases; the
bound Ca²⁺ and Cl⁻ in 1PPI contributed none. Hence
`validate_target.CRYSTALLOGRAPHIC_SOLVENT`, which holds water and the three
cryoprotectants out of the SASA computation and leaves metals, glycans,
cofactors and bound ligands in place — those can genuinely occlude a surface
in vivo, and a binder really would have to deal with them.

Why this was invisible until a second target was tried:
`targets/structures/pdl1.pdb`, the only target the repo had ever been
configured against, **contains no water at all**, so the demo campaign's
reported exposure is unaffected either way.

---

## 6. Boltz-2 — the scorer

Verified 2026-11-29 against `boltz==2.2.0` (PyPI metadata and tag `v2.2.0`
source), running on the Modal H100 image in `modal/app_score.py`.

### `cuequivariance_torch` is required but not declared

`boltz predict` runs its fused triangular-multiplication kernel unless
`--no_kernels` is passed, and that kernel imports `cuequivariance_torch`
**lazily, inside the forward pass**
(`src/boltz/model/layers/triangular_mult.py:22`). The package is not in
boltz's dependency metadata, so a clean `pip install boltz==2.2.0` does not
get it. The only guard is a compute-capability test —
`use_kernels` is forced off only when CUDA is absent or capability < 8.0
(`src/boltz/model/models/boltz2.py:360-366`) — and the H100 is 9.0, so on this
image the kernel is always on. Without the package every fold dies mid-forward
with `ModuleNotFoundError: No module named 'cuequivariance_torch'`, after the
weights have loaded and the GPU minutes have been spent.

There are two fixes, and they are **not equivalent**.

1. Pass `--no_kernels`, which is what this repository does. Boltz then runs
   the plain PyTorch implementation of the same operation.
2. Install `cuequivariance-torch`, `cuequivariance-ops-cu13` and
   `cuequivariance-ops-torch-cu13`. The CUDA suffix has to match the torch
   wheels boltz pulls in (CUDA 13 here); the organisers' own notebook
   installs the same three in their `cu12` form against a CUDA 12 torch, so
   this is the path they score with. Verified to work: 3 × 28 designs, 28/28
   each.

**A correction, 2026-11-29.** The comment on the `--no_kernels` flag used to
say the flag "costs nothing" because cuequivariance's fast path only supports
the SM100f family (B200/B300/Rubin) and not H100 (sm_90), so the kernel would
fall back to PyTorch on this hardware anyway. That SM100f limit is real, but it
belongs to **`triangle_attention`** — a different function. The one boltz
calls here, `triangle_multiplicative_update`, is a Triton kernel with no
SM100f restriction; its documented limitation is `hidden_dim` in multiples of
32 (NVIDIA/cuEquivariance, `cuequivariance_torch/primitives/triangle.py`). So
it does run on sm_90.

Treat `--no_kernels` as an **unmeasured numerical change** — the same
mathematics by a different implementation — rather than a free one. Measuring
it needs one 28-design fold each way, about $3. Everything in §1 is a paired
comparison *within* one path, so none of those conclusions depends on this;
what is not established is whether the absolute `ipsae_min` values agree
between the two paths, and therefore whether ours agree with the organisers'
on that axis.

### `boltz==2.2.0` requires `numpy<2.0`

PyPI metadata: `numpy>=1.26,<2.0`. Asking for `numpy>=2.0` alongside it does
not merely warn — pip reports `ResolutionImpossible`, the Modal image build
container exits 1, and no fold runs at all.

### No seed by default

`--seed` defaults to `None`, "no seeding"
(`src/boltz/main.py:918-922`). Predictions are therefore **not reproducible
between runs**. Measured on 28 designs re-folded with byte-identical settings:
`ipsae_min` moves by up to 0.202 per design, median −0.003, and 24 of 378
ranked pairs swap order (Kendall τ-b 0.873). See §1 — this is the noise floor
every other scoring question has to be read against.

### MSA slot in the FASTA input

`>CHAIN|protein|<msa>`: the third `|` field is a path to an `.a3m` or `.csv`
alignment, or the literal `empty` for single-sequence mode
(`src/boltz/data/parse/fasta.py:76-84`; the path is resolved and must exist,
`src/boltz/main.py:604-623`). `--use_msa_server` instead queries the ColabFold
MMseqs2 API through boltz's vendored client
(`src/boltz/data/msa/mmseqs2.py`), which numbers the submitted query `101`
(`:65`). The organisers' `nipah.a3m` has `>101` as its query record, which is
that client's fingerprint — their README says only "a precompute MSA" and
names no method.
