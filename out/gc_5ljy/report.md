# Design campaign report: gc_5ljy

Binders against the conserved Gc surface patch of Hantaan virus (class II fusion protein; PDB 5LJY, pre-fusion monomer, chain A). The target site is the surface region mapped from Andes virus Gc (the "orange patch" centered on Andes E718 = Hantaan D67) by cross-species alignment. Of the 13 supplied residues, the 7 spatially coherent core (<=14.8 A CA-CA, within the single-interface limit) is targeted; the six scattered or redundant outliers (152, 173/174 at the post-fusion trimer interface, 216, the tentative 232, and 288) are excluded because no single binder can span the full 39 A. Three binder formats (miniprotein, peptide, nanobody) are generated for set diversity.

## Filter cascade

```
stage                      in      out   dropped   rationale
--------------------  -------  -------  --------   ----------------------------------------
generated                 654      654         0   designs produced by both generators
spec_compliance           654      654         0   single chain, <=250 aa, 20 standard residues
dedupe                    654      649         5   exact duplicate sequences removed
sequence_qc               649      613        36   hydrophobic run <= 8, GRAVY < 0.5, liability motifs
self_consistency          613      542        71   refold backbone RMSD < 4.0 A
interface_confidence      542      217       325   ipTM > 0.5 (not applied, no value recorded: interface PAE < 10.0 A)
ipsae_threshold           217       64       153   refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md)
submission_floor           64       25        39   score required of a SUBMITTED design > 0.15 (separate from the cascade gate; chosen on the EGFR ground-truth train half, see egfr_groundtruth/SELECTION_POWER.md)
diversity_select           25       25         0   cluster at 60% identity, <=2 per cluster, top 50
```

## Scoring

Headline metric is `ipsae_min`, the minimum of the two asymmetric ipSAE directions (binder->target, target->binder), computed on a Boltz-2 refold -- a prediction by a model that did not write the sequence. The Dunbrack reference implementation prints the `max` of those two directions; the published 0.61 threshold is defined on the `min`, so the min is derived from the two `asym` rows rather than read off the `max` row.

The ranking rests on that one predictor. `ipsae_consensus` was designed as the minimum of `ipsae_min` and a second ipSAE from ESMFold2 (`esmfold2_ipsae_min`), so that a design scoring well on only one predictor could not be carried by it -- but no released BoltzGen computes that column (all 28 release artifacts of all 14 published versions scanned for `esm`: zero hits; see docs/TOOL_FACTS.md). On every real row `esmfold2_ipsae_min` and `ipsae_disagreement` are empty and `ipsae_consensus` equals `ipsae_min`; the columns are kept so the absence shows in the data. Ranking on `ipsae_min` alone was checked rather than assumed: on the 28 real scored designs it reproduced the organisers' own published pipeline's ordering exactly (Spearman 1.0000, top-20 overlap 20/20; docs/JUSTIFICATION.md section 1).

What the refold does and does not establish: Boltz-2 did not write any of these sequences, but both generators were already selected against Boltz-2-derived numbers before they arrived here, so the scorer is held out from *designing* and not from *selecting*. That is the main caveat on every ipSAE number above.

## Diversity

|  | before selection | final set |
|---|---|---|
| sequences | 25 | 25 |
| clusters | 22 | 22 |
| largest cluster | 4 | 4 |
| mean pairwise identity | 0.172 | 0.172 |
| max pairwise identity | 0.848 | 0.848 |
| formats | {'nanobody': 5, 'miniprotein': 19, 'peptide': 1} | {'miniprotein': 19, 'peptide': 1, 'nanobody': 5} |
| length range | (14, 85) | (14, 85) |

### Structural diversity

Not computed: tmtools is not installed (No module named 'tmtools'); install it (`pip install tmtools`) to enable structural diversity, or ignore this -- selection and reporting fall back to sequence identity alone.. Selection and the sequence diversity above are unaffected -- this is a plain statement that fold-level diversity was not measured for this campaign, not a reported zero.

