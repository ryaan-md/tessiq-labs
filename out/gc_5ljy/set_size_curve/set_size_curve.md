# Submitted-set size curve

The organisers rank entrants by the mean score across every design in the submitted collection, and the per-target limit is **up to** 20 designs. Because the objective is a mean, every design below the collection's own average lowers the rank -- while set diversity is separately one of the four marked criteria, and a diverse set necessarily includes weaker cluster representatives. This table is that trade, measured.

## Candidate pool

- source: `out/gc_5ljy/scored/records.jsonl`
- 654 of 654 records usable (score column `ipsae_min`)
- 654 of 654 designs have a predicted structure on disk
- clustering parameters: pipeline/config.py DiversitySpec defaults
- confidence floor: 0.0795 (pipeline/config.py FilterSpec.ipsae_min (refit on the EGFR ground-truth train half; see egfr_groundtruth/CASCADE_AUDIT.md))
- pool-wide: 397 sequence clusters, fold clusters not computed

## The curve

| set size | designs | collection mean | lowest included | all above 0.0795 | sequence clusters | fold clusters* | formats |
|---:|---:|---:|---:|:--:|---:|---:|---:|
| 5 | 5 | 0.4556 | 0.3432 | yes | 5 | n/a | 2 |
| 6 | 6 | 0.4371 | 0.3432 | yes | 6 | n/a | 2 |
| 7 | 7 | 0.4230 | 0.3385 | yes | 7 | n/a | 2 |
| 8 | 8 | 0.4088 | 0.3093 | yes | 8 | n/a | 2 |
| 9 | 9 | 0.3935 | 0.2715 | yes | 9 | n/a | 2 |
| 10 | 10 | 0.3811 | 0.2697 | yes | 10 | n/a | 2 |
| 11 | 11 | 0.3706 | 0.2648 | yes | 11 | n/a | 2 |
| 12 | 12 | 0.3610 | 0.2556 | yes | 12 | n/a | 3 |
| 13 | 13 | 0.3527 | 0.2539 | yes | 13 | n/a | 3 |
| 14 | 14 | 0.3451 | 0.2458 | yes | 14 | n/a | 3 |
| 15 | 15 | 0.3379 | 0.2366 | yes | 15 | n/a | 3 |
| 16 | 16 | 0.3308 | 0.2247 | yes | 16 | n/a | 3 |
| 17 | 17 | 0.3240 | 0.2160 | yes | 17 | n/a | 3 |
| 18 | 18 | 0.3179 | 0.2129 | yes | 18 | n/a | 3 |
| 19 | 19 | 0.3121 | 0.2077 | yes | 19 | n/a | 3 |
| 20 | 20 | 0.3065 | 0.2007 | yes | 20 | n/a | 3 |
| 21 | 21 | 0.3009 | 0.1895 | yes | 21 | n/a | 3 |
| 22 | 22 | 0.2955 | 0.1813 | yes | 22 | n/a | 3 |
| 23 | 23 | 0.2904 | 0.1789 | yes | 23 | n/a | 3 |
| 24 | 24 | 0.2857 | 0.1769 | yes | 24 | n/a | 3 |
| 25 | 25 | 0.2813 | 0.1764 | yes | 25 | n/a | 3 |
| 26 | 26 | 0.2772 | 0.1728 | yes | 26 | n/a | 3 |
| 27 | 27 | 0.2727 | 0.1574 | yes | 27 | n/a | 3 |
| 28 | 28 | 0.2682 | 0.1456 | yes | 28 | n/a | 3 |
| 29 | 29 | 0.2639 | 0.1449 | yes | 29 | n/a | 3 |
| 30 | 30 | 0.2598 | 0.1394 | yes | 30 | n/a | 3 |
| 31 | 31 | 0.2558 | 0.1377 | yes | 31 | n/a | 3 |
| 32 | 32 | 0.2521 | 0.1346 | yes | 32 | n/a | 3 |
| 33 | 33 | 0.2484 | 0.1304 | yes | 33 | n/a | 3 |
| 34 | 34 | 0.2448 | 0.1259 | yes | 34 | n/a | 3 |
| 35 | 35 | 0.2413 | 0.1245 | yes | 35 | n/a | 3 |
| 36 | 36 | 0.2380 | 0.1223 | yes | 36 | n/a | 3 |
| 37 | 37 | 0.2348 | 0.1199 | yes | 37 | n/a | 3 |
| 38 | 38 | 0.2318 | 0.1190 | yes | 38 | n/a | 3 |
| 39 | 39 | 0.2288 | 0.1153 | yes | 39 | n/a | 3 |
| 40 | 40 | 0.2259 | 0.1144 | yes | 40 | n/a | 3 |
| 41 | 41 | 0.2232 | 0.1143 | yes | 41 | n/a | 3 |
| 42 | 42 | 0.2206 | 0.1123 | yes | 42 | n/a | 3 |
| 43 | 43 | 0.2181 | 0.1122 | yes | 43 | n/a | 3 |
| 44 | 44 | 0.2154 | 0.0993 | yes | 44 | n/a | 3 |
| 45 | 45 | 0.2128 | 0.0988 | yes | 45 | n/a | 3 |
| 46 | 46 | 0.2103 | 0.0986 | yes | 46 | n/a | 3 |
| 47 | 47 | 0.2079 | 0.0983 | yes | 47 | n/a | 3 |
| 48 | 48 | 0.2056 | 0.0961 | yes | 48 | n/a | 3 |
| 49 | 49 | 0.2033 | 0.0958 | yes | 49 | n/a | 3 |
| 50 | 50 | 0.2011 | 0.0939 | yes | 50 | n/a | 3 |

\* fold clusters not computed: tmtools is not installed (No module named 'tmtools'); install it (`pip install tmtools`) to enable structural diversity, or ignore this -- selection and reporting fall back to sequence identity alone.

## The trade

Going from a set of 5 to a set of 50 gives up 0.2544 of collection mean and gains +45 sequence clusters: **0.0057 collection mean per additional distinct sequence cluster**.

Least squares over every point on the curve, rather than its two endpoints, puts the same figure at 0.0050 per cluster.

| step | delta collection mean | delta seq clusters | mean per added seq cluster |
|---|---:|---:|---:|
| 5 -> 6 | -0.0185 | +1 | 0.0185 |
| 6 -> 7 | -0.0141 | +1 | 0.0141 |
| 7 -> 8 | -0.0142 | +1 | 0.0142 |
| 8 -> 9 | -0.0152 | +1 | 0.0152 |
| 9 -> 10 | -0.0124 | +1 | 0.0124 |
| 10 -> 11 | -0.0106 | +1 | 0.0106 |
| 11 -> 12 | -0.0096 | +1 | 0.0096 |
| 12 -> 13 | -0.0082 | +1 | 0.0082 |
| 13 -> 14 | -0.0076 | +1 | 0.0076 |
| 14 -> 15 | -0.0072 | +1 | 0.0072 |
| 15 -> 16 | -0.0071 | +1 | 0.0071 |
| 16 -> 17 | -0.0068 | +1 | 0.0068 |
| 17 -> 18 | -0.0062 | +1 | 0.0062 |
| 18 -> 19 | -0.0058 | +1 | 0.0058 |
| 19 -> 20 | -0.0056 | +1 | 0.0056 |
| 20 -> 21 | -0.0056 | +1 | 0.0056 |
| 21 -> 22 | -0.0054 | +1 | 0.0054 |
| 22 -> 23 | -0.0051 | +1 | 0.0051 |
| 23 -> 24 | -0.0047 | +1 | 0.0047 |
| 24 -> 25 | -0.0044 | +1 | 0.0044 |
| 25 -> 26 | -0.0042 | +1 | 0.0042 |
| 26 -> 27 | -0.0044 | +1 | 0.0044 |
| 27 -> 28 | -0.0045 | +1 | 0.0045 |
| 28 -> 29 | -0.0042 | +1 | 0.0042 |
| 29 -> 30 | -0.0041 | +1 | 0.0041 |
| 30 -> 31 | -0.0039 | +1 | 0.0039 |
| 31 -> 32 | -0.0038 | +1 | 0.0038 |
| 32 -> 33 | -0.0037 | +1 | 0.0037 |
| 33 -> 34 | -0.0036 | +1 | 0.0036 |
| 34 -> 35 | -0.0034 | +1 | 0.0034 |
| 35 -> 36 | -0.0033 | +1 | 0.0033 |
| 36 -> 37 | -0.0032 | +1 | 0.0032 |
| 37 -> 38 | -0.0030 | +1 | 0.0030 |
| 38 -> 39 | -0.0030 | +1 | 0.0030 |
| 39 -> 40 | -0.0029 | +1 | 0.0029 |
| 40 -> 41 | -0.0027 | +1 | 0.0027 |
| 41 -> 42 | -0.0026 | +1 | 0.0026 |
| 42 -> 43 | -0.0025 | +1 | 0.0025 |
| 43 -> 44 | -0.0027 | +1 | 0.0027 |
| 44 -> 45 | -0.0026 | +1 | 0.0026 |
| 45 -> 46 | -0.0025 | +1 | 0.0025 |
| 46 -> 47 | -0.0024 | +1 | 0.0024 |
| 47 -> 48 | -0.0023 | +1 | 0.0023 |
| 48 -> 49 | -0.0022 | +1 | 0.0022 |
| 49 -> 50 | -0.0022 | +1 | 0.0022 |

## Recommendation (not a decision)

Recommended set size: **50** -- every design in a set of 50 clears the 0.0795 confidence floor (lowest included 0.0939), collection mean 0.2011; the floor is never breached, and cluster coverage is still rising at the largest size swept.

The rule, stated so it can be argued with: the largest swept set size that clears BOTH upper bounds. The first is the confidence floor: every design in the set must score above it, because a design below the floor is not merely below the collection's own average -- it is below the project's own evidence gate for 'probably a real interface', so submitting it lowers the mean the organisers rank on while adding a cluster representative nobody should believe in. The second is diversity saturation: past the size at which cluster coverage stops rising, an extra design adds no diversity credit at all and only costs mean. Whichever bound bites first is the recommendation.

The two ends of the range this sits between:

- **mean-optimal end**: a set of 5, collection mean 0.4556 -- the smallest size swept. (The mean is maximised by submitting one design; the sweep starts at 5 because a collection that small forfeits the diversity criterion outright.)
- **diversity-optimal end**: sequence-cluster coverage saturates at a set of 50, with fold coverage not computed -- past that, an extra design adds no cluster at all.

The operating point is a held decision above this module; pass the chosen value to submission/build_bundle.py --competition-cap with --set-size-reason.
