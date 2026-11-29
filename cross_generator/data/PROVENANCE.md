# Data provenance

## `pilot_records.jsonl`

The 219 scored candidates of the PD-L1 pilot campaign — the first full-scale
run of this pipeline — exactly as the scoring stage wrote them
(`out/pdl1_demo/scored/records.jsonl`), copied byte for byte with no filtering
or editing:

```
sha256  feef94ffc8b92a9cc56aea0fde53c5c08f94f3229d216bb3622f6e1b4c56eb9c
rows    219
```

One JSON object per line, one line per design: `design_id`, `sequence`,
`generator`, `binder_format`, `structure_path`, and the scoring stage's
Boltz-2 refold metrics (`ipsae_min` and both directions it is the minimum of,
`iptm`, `pdockq`, `pdockq2`, `lis`, `design_model_score`). `ipsae_source` is
`boltz2+ipsae.py` on every row: these are real refold scores, not the
`SYNTHETIC` placeholder rows the repository's committed demo snapshot carries.

The campaign's own artifacts — `funnel.json`, `report.md`, the ranked CSV,
`candidates.jsonl` and the 219 predicted structures — are preserved alongside
the run record outside this repository, as every campaign's are (`out/` is not
committed). This snapshot is committed because `convergence.py`'s result is
otherwise not auditable from the repository alone.

Population, from the records themselves:

| generation path | `binder_format` | n | length | median `ipsae_min` |
|---|---|---|---|---|
| boltzgen | `pdl1_demo_nanobody` | 50 | 26–39 | 0.180 |
| boltzgen | `pdl1_demo_peptide` | 50 | 15–28 | 0.300 |
| mosaic | `miniprotein` | 40 | 60 | 0.547 |
| mosaic | `nanobody` | 40 | 116 | 0.549 |
| mosaic | `peptide` | 39 | 23 | 0.385 |

Two things to read off that table before reading any result: the two paths'
format labels do not denote the same object (a 33-aa BoltzGen "nanobody"
against a 116-aa Mosaic one), and median score differs by a factor of three
across cells. Both are why `convergence.py` stratifies.

Every `generator` value is `mosaic` or `boltzgen` — the Mosaic path ran in
plain generation mode in this campaign, so no row is `mosaic_refined` and the
gradient-refinement search is not exercised in any number reported here
(`docs/JUSTIFICATION.md` §4).

## The structures

`structure_path` on each row points at that design's refolded complex,
`out/pdl1_demo/structures/<design_id>.cif`. The 219 files total 24 MB and are
not committed; they are preserved with the run record. `convergence.py` reads
them only when `--structures-root` points at the preserved campaign
directory, and the TM-scores it computes from them are written into
`cross_generator/convergence_table.csv`, which **is** committed — so the
structural half of the result can be re-checked from the repository without
them.

```
219 files, sha256 of the concatenated directory listing + contents
c08e0e6f11a97657a4421f66fb12d5a4230863b8a168202b837aac505b635000
```
