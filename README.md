# Tessiq Labs — protein binder design pipeline

[![CI](https://github.com/ryaan-md/tessiq-labs/actions/workflows/ci.yml/badge.svg)](https://github.com/ryaan-md/tessiq-labs/actions/workflows/ci.yml)

An end-to-end pipeline for designing protein **binders** — small proteins built to stick to a
chosen patch on a target protein — entered in the [Adaptyv Bio](https://www.adaptyvbio.com/)
binder-design competition. It takes a target structure and a handful of hotspot residues,
generates hundreds of candidate binders with two complementary design paths, re-folds and
scores every candidate with a model that did not design it, filters and diversifies the
survivors, and packages a ranked, auditable submission.

**Live explainer & results site:** <https://ryaan-md.github.io/tessiq-labs/> — interactive 3D
target viewer, the full funnel, the shortlist, and the validation evidence.

The current campaign targets the **Hantaan virus Gc fusion protein** (PDB [5LJY](https://www.rcsb.org/structure/5LJY),
chain A): a conserved hinge patch in domain I, chosen to jam the conformational change the
virus needs to enter a cell.

![Hantaan Gc trimer with the targeted patch highlighted](media/gc-target-patch.png)

*The pre-fusion Gc trimer (mint). Magenta marks the conserved hinge patch this campaign aims
at — seven hotspot residues spanning 14.8 Å, small enough for a single binder to cover.*

## Results at a glance

| | |
|---|---|
| Candidates generated (BoltzGen + Mosaic) | **700** |
| Candidates re-folded and scored (Boltz-2 + ipSAE) | **700 / 700, 0 failures** |
| Designs surviving the filter cascade | 64 |
| Selected after the submission floor + diversity pass | 25 |
| Submitted set (ranked, best first) | **20** |
| Top design ipSAE / ipTM | 0.545 / 0.891 |
| Measured cost per candidate (pilot) | **~$0.10** |

Validation against **real laboratory outcomes** (378 published, lab-tested EGFR designs from a
previous competition round, scored blind by this pipeline):

- ipSAE separates real binders from non-binders with **AUROC 0.756** (95% CI 0.689–0.819).
- On a held-out half no threshold was fitted on, a 20-design shortlist holds **6 real binders
  vs 2.84 expected by blind draw — 2.11×, p = 0.044**.
- The filter audit found and removed two gates that were deleting real binders *faster* than
  non-binders (a blanket cysteine ban and an instability-index cutoff).

Every number above traces to a committed file; see [`docs/EXPLAINER.md`](docs/EXPLAINER.md)
and [`egfr_groundtruth/REPORT.md`](egfr_groundtruth/REPORT.md).

## What the pipeline does

```
target + hotspots
   │  validate (hard gate, free): numbering, exposure, hotspot geometry
   ▼
 specs (free)
   ├── BoltzGen  — wide path: diffusion + inverse folding, many cheap independent designs
   └── Mosaic    — deep path: gradient refinement of sequences through Boltz-2
   ▼
 Boltz-2 refold + ipSAE score (GPU, Modal H100s) — the scorer wrote none of the designs
   ▼
 filter cascade: spec compliance → dedupe → sequence QC → self-consistency
                 → interface confidence → ipSAE threshold → submission floor
   ▼
 diversity selection: sequence clusters + fold groups + format quota (not top-N by score)
   ▼
 ranked CSV + predicted complexes + funnel report + validated submission bundle
```

Design choices worth knowing:

- **The score is the *min* of ipSAE's two asymmetric directions**, derived by binder role —
  the reference script only prints a `max` row, and the organisers' published helper turns
  out not to compute a minimum at all ([`docs/TOOL_FACTS.md`](docs/TOOL_FACTS.md)).
- **Filters are calibrated, not inherited.** Every default in `pipeline/config.py` is a
  measured decision from the lab-outcome audit; a unit test fails if a default is hand-nudged
  away from what the audit procedure produces.
- **Diversity is paid for explicitly.** Score-ranking the pilot pool collapsed 22 distinct
  folds into one; cluster-then-best selection keeps the spread, and
  `pipeline/set_size_curve.py` measures what each submitted-set size costs in mean score.
- **Nothing runs attached to a laptop.** GPU stages are sharded, detached and resumable on
  Modal; finished shards persist to volumes, so a dropped connection never re-buys GPU time.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything below is free and local.
Coding agents: [`AGENTS.md`](AGENTS.md) is the literal operating sequence and stop rules.

```bash
make setup                      # .venv + numpy, biopython, pandas, pyyaml, pytest, modal
make test                       # ~1,070 unit tests, no GPU, no network
make validate TARGET=targets/pdl1.yaml   # hard gate: do the hotspots resolve?
make demo    TARGET=targets/pdl1.yaml    # synthetic rows end-to-end (clearly marked)
make select  TARGET=targets/pdl1.yaml    # filter + diversify + deliverable CSV
```

GPU stages cost money and are dispatched explicitly, one at a time, against a
[Modal](https://modal.com) account:

```bash
make boltzgen-plan TARGET=input/gc_5ljy.yaml   # free: print the shard plan
make boltzgen      TARGET=input/gc_5ljy.yaml   # detached, sharded generation
make mosaic        TARGET=input/gc_5ljy.yaml   # detached refinement (MODE=refine|generate)
make score         TARGET=input/gc_5ljy.yaml   # Boltz-2 refold + ipSAE, detached
make score-resume  TARGET=input/gc_5ljy.yaml   # recover pending chunks after a disconnect
```

`input/gc_5ljy.yaml` is the committed Hantaan campaign (target structure, hotspots, budget,
filters, MSA). `targets/campaign.yaml` is a deliberately un-loadable template documenting the
intake procedure for a new target; `run.py init --pdb <id> --chain <c>` fetches a structure,
derives hotspots from a reference complex and writes a validated campaign in one command.

## Example output

The upload file is exactly two columns, ranked best first
([`out/gc_5ljy/submission_bundle/competition_submission.csv`](out/gc_5ljy/submission_bundle/competition_submission.csv)):

```csv
name,sequence
boltzgen_miniprotein_miniprotein-02of06_gc_5ljy_miniprotein_31,AVTLTVLSPTEVHATSSDPSTTAFEFTVTSSTTGTYTGMSPRGTSATFGVSPSATTVTVTALGYDPETGETTPVAAPATVTVS
mosaic_refine_miniprotein_refine-02of10_0001_refine_denovo,GGFGNPNGANPPNFTLGPEYGGKPANMTATGTRNANGKVTFTFTITGATCPPGEFHWMICVGVWDKDGTLTDRMWFFFFDEGLPP
```

The companion metrics CSV keeps all 37 measured columns. Top five selected designs:

| rank | design | format | length | ipSAE min | ipTM | scRMSD (Å) | generator |
|---|---|---|---|---|---|---|---|
| 1 | `…gc_5ljy_miniprotein_31` | miniprotein | 83 | 0.545 | 0.891 | 0.87 | BoltzGen |
| 2 | `…refine-02of10_0001_refine_denovo` | miniprotein | 85 | 0.525 | 0.855 | — | Mosaic |
| 3 | `…gc_5ljy_miniprotein_50` | miniprotein | 61 | 0.494 | 0.885 | 1.12 | BoltzGen |
| 4 | `…gc_5ljy_miniprotein_36` | miniprotein | 56 | 0.371 | 0.888 | 1.78 | BoltzGen |
| 5 | `…gc_5ljy_peptide_49` | peptide | 14 | 0.343 | 0.948 | 0.38 | BoltzGen |

Each selected design ships with its predicted complex (`.cif`, chain-verified against the
CSV sequence) in `out/gc_5ljy/submission_bundle/complexes/` — open them in ChimeraX, PyMOL or
the [live site's viewer](https://ryaan-md.github.io/tessiq-labs/).

![Reference neutralizing antibody bound to Gc](media/reference-complex.png)

*Context, not a design: the co-crystallized human scFv (green/tan) on Gc (blue) from 5LJY.
It binds a different epitope; this campaign's patch is the conserved hinge site above.*

## What could fail (read this before trusting a score)

- The headline score is a structure predictor's **confidence**, not a binding measurement.
  Nothing this pipeline generated has been lab-tested. The output is a prioritised shortlist.
- Both positive controls (a known binder vs composition-preserving shuffles) **fail to
  separate** on the two targets tested — reported verbatim in `control/`.
- Within the designs that survive the cascade, the score has no ordering power left
  (AUROC 0.482); the filters supply the quality, the ranking is a tie-break.
- The two generators share a backbone proposer, and the planned second scorer (ESMFold2)
  exists in no released BoltzGen version — so the "consensus" column is one predictor
  measured twice, and says so.
- Unseeded re-folds move scores by up to ±0.202; glycans are invisible to the score.

Full argument, with confidence labels and file citations:
[`docs/JUSTIFICATION.md`](docs/JUSTIFICATION.md), [`submission/PITCH.md`](submission/PITCH.md).

## Repository map

| Path | Contents |
|---|---|
| `run.py`, `Makefile` | stage orchestration; every stage reads/writes `out/<campaign>/` |
| `AGENTS.md` | operating guide for coding agents: literal commands, cost gates, stop rules |
| `pipeline/` | validation, specs, QC, scoring parse, cascade, diversity, rationale, set-size curve |
| `modal/` | the three GPU apps (BoltzGen, Mosaic, Boltz-2+ipSAE) + probes |
| `targets/`, `input/` | demo target, campaign template, and the committed Hantaan campaign |
| `tests/` | ~1,070 tests incl. the audit-pins-the-defaults guard |
| `egfr_groundtruth/` | the lab-outcome benchmark: dataset, per-filter audit, selection power |
| `cross_generator/`, `control/` | convergence null result; positive controls |
| `submission/` | bundle builder + mechanical validator + pitch |
| `out/gc_5ljy/` | campaign evidence: 700 scored records, funnel, report, submission bundle |
| `docs/` | EXPLAINER (first principles), JUSTIFICATION, GUIDE, TOOL_FACTS, TARGET_DAY, SELECTION_PRIMER |
| `index.html`, `css/`, `js/`, `data/` | the public explainer site (GitHub Pages) |

## License

Code: [MIT](LICENSE). The EGFR benchmark data in `egfr_groundtruth/data/` is from
`adaptyvbio/egfr_competition_2` under **ODbL** (attribution and per-file hashes in
`egfr_groundtruth/data/PROVENANCE.md` and `data/raw/`). PDB structures are public domain.
Upstream tools (BoltzGen, Mosaic, Boltz-2, ipSAE) are installed at their pinned versions and
remain under their own licenses; see [`submission/TOOLS.md`](out/gc_5ljy/submission_bundle/TOOLS.md).