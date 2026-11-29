# Tools used

Short note, as asked for alongside the CSV. Each version below is the one this repository pins for that tool, not a figure recorded by the campaign: a campaign's output files do not carry tool versions. `manifest.json` lists the same tools machine-readably, naming the file each pin lives in so any claim here can be checked against the code that ran.

| Used to | Tool | Version |
| --- | --- | --- |
| generate | BoltzGen | `0.3.2` |
| generate | Mosaic (escalante-bio/mosaic) | `6349d9e` |
| predict structures | Boltz-2 | `2.2.0` |
| score | ipSAE (dunbracklab/IPSAE, ipsae.py) | `unpinned (see note)` |

- **BoltzGen** -- one-shot binder generation, the wide path.
- **Mosaic (escalante-bio/mosaic)** -- gradient refinement against the differentiable ipSAE term, the deep path; a git commit, not a release.
- **Boltz-2** -- co-folding of each design with the target.
- **ipSAE (dunbracklab/IPSAE, ipsae.py)** -- the ranking metric, run as the authors' own script against Boltz-2's output. Cloned at build time from the repository's default branch and NOT pinned to a commit: stated rather than implied, because it means a rebuild could score against a different revision.

The submitted designs' own `generator` column names `boltzgen`, `mosaic_refined`, recorded per design in `submitted_designs_with_metrics.csv`.

Everything above ran on Modal (`modal/`); the filter cascade, diversity selection and this bundle are this repository's own code.
