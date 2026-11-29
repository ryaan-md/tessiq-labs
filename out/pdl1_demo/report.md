# Design campaign report: pdl1_demo

Placeholder campaign against the PD-1 binding face of human PD-L1. Demo data only; replace hotspots when the real target is confirmed.

## Filter cascade

```
stage                      in      out   dropped   rationale
--------------------  -------  -------  --------   ----------------------------------------
generated                   8        8         0   designs produced by both generators
spec_compliance             8        8         0   single chain, <=250 aa, 20 standard residues
dedupe                      8        8         0   exact duplicate sequences removed
sequence_qc                 8        4         4   even cysteine count, hydrophobic run <= 5, GRAVY < 0.4, liability motifs
self_consistency            4        4         0   refold backbone RMSD < 2.0 A
interface_confidence        4        2         2   ipTM > 0.5, interface PAE < 10.0 A
ipsae_threshold             2        2         0   refold ipSAE_min > 0.0795 (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md)
diversity_select            2        2         0   cluster at 60% identity, <=2 per cluster, top 50
```

## Scoring

Headline metric is `ipsae_min`, the minimum of the two asymmetric ipSAE directions (binder->target, target->binder), computed on a Boltz-2 refold -- a prediction by a model that did not write the sequence. The Dunbrack reference implementation prints the `max` of those two directions; the published 0.61 threshold is defined on the `min`, so the min is derived from the two `asym` rows rather than read off the `max` row.

The ranking rests on that one predictor. `ipsae_consensus` was designed as the minimum of `ipsae_min` and a second ipSAE from ESMFold2 (`esmfold2_ipsae_min`), so that a design scoring well on only one predictor could not be carried by it -- but no released BoltzGen computes that column (all 28 release artifacts of all 14 published versions scanned for `esm`: zero hits; see docs/TOOL_FACTS.md). On every real row `esmfold2_ipsae_min` and `ipsae_disagreement` are empty and `ipsae_consensus` equals `ipsae_min`; the columns are kept so the absence shows in the data. Ranking on `ipsae_min` alone was checked rather than assumed: on the 28 real scored designs it reproduced the organisers' own published pipeline's ordering exactly (Spearman 1.0000, top-20 overlap 20/20; docs/JUSTIFICATION.md section 1).

What the refold does and does not establish: Boltz-2 did not write any of these sequences, but both generators were already selected against Boltz-2-derived numbers before they arrived here, so the scorer is held out from *designing* and not from *selecting*. That is the main caveat on every ipSAE number above.

## Diversity

|  | before selection | final set |
|---|---|---|
| sequences | 2 | 2 |
| clusters | 2 | 2 |
| largest cluster | 1 | 1 |
| mean pairwise identity | 0.054 | 0.054 |
| max pairwise identity | 0.054 | 0.054 |
| formats | {'miniprotein': 1, 'nanobody': 1} | {'miniprotein': 1, 'nanobody': 1} |
| length range | (74, 125) | (74, 125) |

### Structural diversity

Not computed: tmtools is not installed (No module named 'tmtools'); install it (`pip install tmtools`) to enable structural diversity, or ignore this -- selection and reporting fall back to sequence identity alone.. Selection and the sequence diversity above are unaffected -- this is a plain statement that fold-level diversity was not measured for this campaign, not a reported zero.

