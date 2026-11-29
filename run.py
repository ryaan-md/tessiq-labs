#!/usr/bin/env python3
"""Campaign driver.

Every stage reads from and writes to out/<campaign>/, so stages can be run
one at a time, inspected, and resumed. Nothing is hidden in memory between
them.

    ./run.py validate  targets/pdl1.yaml      # always do this first
    ./run.py specs     targets/pdl1.yaml
    ./run.py boltzgen  targets/pdl1.yaml
    ./run.py mosaic    targets/pdl1.yaml
    ./run.py score     targets/pdl1.yaml
    ./run.py select    targets/pdl1.yaml
    ./run.py all       targets/pdl1.yaml

`validate` runs locally in seconds and is a hard gate: the GPU stages refuse
to start if it fails, because the most expensive failure mode in this pipeline
is a long successful run aimed at the wrong residues.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "pipeline"))

from config import (  # noqa: E402
    ConfigError,
    DiversitySpec,
    FilterSpec,
    FORMAT_LENGTH_DEFAULTS,
    ScoringSpec,
    TargetConfig,
    scoring_to_dict,
    load_config,
)
import fetch_structure as fs  # noqa: E402
import find_epitope as fe  # noqa: E402
import validate_target as vt  # noqa: E402


def campaign_dir(cfg: TargetConfig) -> Path:
    d = REPO / "out" / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_cfg(path: Path) -> TargetConfig:
    try:
        return load_config(path)
    except ConfigError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        raise SystemExit(2) from None


def _require_validation(cfg: TargetConfig) -> vt.ValidationReport:
    report = vt.validate(cfg)
    if not report.ok:
        print(vt.render(report, cfg), file=sys.stderr)
        print(
            "\n[ABORT] Target validation failed. Refusing to spend GPU time on "
            "a campaign aimed at residues that do not resolve.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return report


# --------------------------------------------------------------------------


def cmd_validate(cfg: TargetConfig, args: argparse.Namespace) -> int:
    report = vt.validate(
        cfg, strict_heteroatom_hotspots=getattr(args, "strict_heteroatom_hotspots", False)
    )
    print(vt.render(report, cfg))
    out = campaign_dir(cfg) / "validation.json"
    out.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"\n  written: {out}")
    return 0 if report.ok else 1


def cmd_specs(cfg: TargetConfig, args: argparse.Namespace) -> int:
    import specgen

    report = _require_validation(cfg)
    outdir = campaign_dir(cfg) / "specs"
    specs = specgen.write_specs(cfg, report, outdir)
    print(f"[OK] wrote {len(specs)} BoltzGen spec(s) to {outdir}")
    for s in specs:
        print(f"  {s.format:<12} {s.protocol:<22} n={s.n_designs:<6} {s.path.name}")
        print(f"               binding: {s.binding_selector}")
    print(
        "\n  Verify the binding selection visually before a large run:\n"
        f"    boltzgen check {specs[0].path} --output /tmp/bgcheck\n"
        "  then open the CIF and colour by B-factor (100 = designed, 80 = binding site)."
    )
    return 0


def cmd_boltzgen(cfg: TargetConfig, args: argparse.Namespace) -> int:
    report = _require_validation(cfg)
    print(
        "[info] dispatching BoltzGen to Modal. This is the long pole; "
        "watch progress at https://modal.com/apps/\n"
        f"       Run via:  make boltzgen TARGET={args.config}"
    )
    raise SystemExit(
        "BoltzGen runs through its own Modal entrypoint so that Modal owns "
        "streaming logs and retries. Dispatch it detached -- an attached "
        "client takes the GPUs down with it:\n"
        f"    make boltzgen TARGET={args.config}\n"
        f"    (which is: modal run --detach modal/app_boltzgen.py --config "
        f"{args.config})"
    )


def cmd_mosaic(cfg: TargetConfig, args: argparse.Namespace) -> int:
    _require_validation(cfg)
    raise SystemExit(
        "Mosaic runs through its own Modal entrypoint. Dispatch it detached "
        "-- an attached client takes the GPUs down with it:\n"
        f"    make mosaic TARGET={args.config}\n"
        f"    (which is: modal run --detach modal/app_mosaic.py --config "
        f"{args.config} --mode refine)"
    )


def cmd_score(cfg: TargetConfig, args: argparse.Namespace) -> int:
    raise SystemExit(
        "Scoring runs on Modal (it needs a GPU to refold every candidate with "
        "a predictor that did not write the sequence). --detach so a local "
        "network drop can't kill the remote GPU work (2026-11-28 incident); "
        "recover interrupted chunks with --resume instead of rescoring:\n"
        f"    modal run --detach modal/app_score.py --config {args.config}\n"
        f"    modal run --detach modal/app_score.py --config {args.config} --resume"
    )


def _records_path(cfg: TargetConfig) -> Path:
    return campaign_dir(cfg) / "scored" / "records.jsonl"


def load_records(cfg: TargetConfig) -> list:
    """Read scored designs written by the Modal scoring stage.

    One JSON object per line, matching DesignRecord's field names. A flat
    JSONL file rather than a pickle so the intermediate state is inspectable
    with grep and survives a code change.
    """
    from selection import DesignRecord

    path = _records_path(cfg)
    if not path.exists():
        raise SystemExit(
            f"no scored designs at {path}\n"
            f"Run the generation and scoring stages first, with TARGET and "
            f"--config pointing at this campaign's YAML:\n"
            f"    make boltzgen TARGET=targets/<campaign>.yaml\n"
            f"    modal run modal/app_score.py --config targets/<campaign>.yaml"
        )
    fields = set(DesignRecord.__dataclass_fields__)
    out = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{i}: malformed JSON: {e}") from None
        unknown = set(d) - fields
        if unknown:
            raise SystemExit(f"{path}:{i}: unknown field(s) {sorted(unknown)}")
        d.pop("qc", None)  # recomputed from the sequence during the cascade
        out.append(DesignRecord(**d))
    return out


def cmd_select(cfg: TargetConfig, args: argparse.Namespace) -> int:
    from selection import run_cascade, write_csv, write_json, write_report

    records = load_records(cfg)
    print(f"[info] loaded {len(records)} scored design(s)")

    result = run_cascade(records, cfg)

    out = campaign_dir(cfg)
    csv_path = write_csv(result, out / f"{cfg.name}_top{cfg.n_final}.csv")
    rep_path = write_report(result, cfg, out / "report.md")
    jsn_path = write_json(result, cfg, out / "funnel.json")

    print()
    print(result.funnel_table())
    print()
    if result.diversity:
        d = result.diversity
        print(
            f"  final set: {d.n_sequences} designs, {d.n_clusters} clusters, "
            f"mean pairwise identity {d.mean_pairwise_identity:.3f}, "
            f"formats {d.per_format_counts}"
        )
    if len(result.selected) < cfg.n_final:
        print(
            f"\n  [warn] only {len(result.selected)} designs survived, "
            f"{cfg.n_final} requested. Either generate more, or loosen "
            f"filters.ipsae_min (currently {cfg.filters.ipsae_min})."
        )
    print(f"\n  CSV:    {csv_path}")
    print(f"  report: {rep_path}")
    print(f"  funnel: {jsn_path}")
    return 0


def _repo_relative(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _render_campaign_yaml(
    *,
    name: str,
    structure: Path,
    chain: str,
    numbering: str,
    hotspots: list[int],
    avoid: list[int],
    binder_format: str,
    n_designs: int,
    n_final: int,
    provenance: list[str],
) -> str:
    length_min, length_max = FORMAT_LENGTH_DEFAULTS[binder_format]
    body = {
        "name": name,
        "description": f"Generated by `run.py init`. {provenance[0] if provenance else ''}".strip(),
        "seed": 0,
        "target": {
            "structure": _repo_relative(structure),
            "chain": chain,
            "numbering": numbering,
        },
        "hotspots": sorted(hotspots),
        "avoid": sorted(avoid),
        "binders": [
            {
                "format": binder_format,
                "length_min": length_min,
                "length_max": length_max,
                "n_designs": n_designs,
            }
        ],
        "filters": vars(FilterSpec()),
        "diversity": vars(DiversitySpec()),
        "scoring": scoring_to_dict(ScoringSpec()),
        "n_final": n_final,
    }
    header = [
        "# " + "-" * 75,
        "# Generated by `run.py init` -- review before trusting it.",
        "#",
    ]
    for line in provenance:
        for sub in line.splitlines():
            header.append(f"# {sub}")
    header += [
        "#",
        "# Hotspots and avoid above are a SUGGESTION, not a decision. Edit them",
        "# directly if you disagree, then re-run `make validate TARGET=...`.",
        "# binders.n_designs is a small placeholder. For a real campaign,",
        "# replace it with the derived `budget:` block targets/pdl1.yaml and",
        "# targets/campaign.yaml carry: it sets the candidate count from the",
        "# cascade's measured survival rate instead of a number by hand.",
        "# " + "-" * 75,
    ]
    return "\n".join(header) + "\n\n" + yaml.safe_dump(body, sort_keys=False)


def cmd_init(args: argparse.Namespace) -> int:
    """Fetch a target by PDB id, suggest hotspots from a binding partner (or
    take them directly), write a campaign YAML, and run the same validation
    gate `validate` does -- one command from an identifier to a checked
    campaign file.
    """
    name = args.name or args.output.stem

    try:
        raw_path = fs.fetch_structure(args.pdb)
    except fs.FetchError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    target_structure_path = REPO / "targets" / "structures" / f"{args.pdb.lower()}_{args.chain}.cif"
    try:
        fs.extract_chain(raw_path, args.chain, target_structure_path)
    except fs.FetchError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    try:
        avoid = [int(x) for x in args.avoid.split(",")] if args.avoid else []
    except ValueError:
        print(f"[FAIL] --avoid must be comma-separated integers, got {args.avoid!r}", file=sys.stderr)
        return 2

    numbering = args.numbering
    provenance: list[str] = [
        f"target structure: PDB {args.pdb.upper()} chain {args.chain} "
        f"(partner chain(s) stripped; see pipeline/fetch_structure.py)."
    ]

    if args.hotspots:
        try:
            hotspots = [int(x) for x in args.hotspots.split(",")]
        except ValueError:
            print(
                f"[FAIL] --hotspots must be comma-separated integers, got {args.hotspots!r}",
                file=sys.stderr,
            )
            return 2
        provenance.append(
            f"hotspots supplied directly ({numbering} numbering): {hotspots}."
        )
    elif args.partner_chain:
        if numbering != "author":
            print(
                "[warn] --numbering is ignored with --partner-chain: hotspots "
                "computed by find_epitope.py are always reported in author "
                "numbering.",
                file=sys.stderr,
            )
        numbering = "author"
        complex_id = args.complex_pdb or args.pdb
        if complex_id.lower() == args.pdb.lower():
            complex_path = raw_path
        else:
            try:
                complex_path = fs.fetch_structure(complex_id)
            except fs.FetchError as e:
                print(f"[FAIL] {e}", file=sys.stderr)
                return 2

        try:
            contacts = fe.compute_contacts(complex_path, args.chain, args.partner_chain, cutoff=args.cutoff)
        except fe.EpitopeError as e:
            print(f"[FAIL] {e}", file=sys.stderr)
            return 2
        if not contacts:
            print(
                f"[FAIL] no heavy-atom contacts between chain {args.chain} and "
                f"{args.partner_chain} in {complex_path} within {args.cutoff} A",
                file=sys.stderr,
            )
            return 2

        candidates, kept, dropped, spread = fe.suggest_patch(
            contacts, max_candidates=args.max_candidates
        )
        suggestion = fe.EpitopeSuggestion(
            source=str(complex_path),
            target_chain=args.chain,
            partner_chain=args.partner_chain,
            cutoff=args.cutoff,
            numbering="author",
            candidates=candidates,
            kept=kept,
            dropped=dropped,
            max_pairwise_ca=spread,
            max_spread_threshold=fe.MAX_HOTSPOT_SPREAD_A,
        )
        hotspots = suggestion.hotspots
        rendered = fe.render_suggestion(suggestion)
        print(rendered)
        print()
        provenance.append(rendered)
    else:
        print(
            "[FAIL] supply either --hotspots (if you already know them) or "
            "--partner-chain (to compute them from a reference complex)",
            file=sys.stderr,
        )
        return 2

    yaml_text = _render_campaign_yaml(
        name=name,
        structure=target_structure_path,
        chain=args.chain,
        numbering=numbering,
        hotspots=hotspots,
        avoid=avoid,
        binder_format=args.binder_format,
        n_designs=args.n_designs,
        n_final=args.n_final,
        provenance=provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml_text)
    print(f"[OK] wrote {args.output}")

    cfg = _load_cfg(args.output)
    report = vt.validate(cfg, strict_heteroatom_hotspots=args.strict_heteroatom_hotspots)
    print()
    print(vt.render(report, cfg))
    out = campaign_dir(cfg) / "validation.json"
    out.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"\n  written: {out}")
    return 0 if report.ok else 1


def cmd_demo(cfg: TargetConfig, args: argparse.Namespace) -> int:
    """Synthesize scored records so the output format can be inspected for free.

    This spends no GPU time and produces no real designs. It exists so the
    deliverable's shape can be reviewed, and the selection logic exercised,
    before committing to a paid run. Rows are clearly marked as synthetic.
    """
    import random

    from selection import DesignRecord

    rng = random.Random(cfg.seed)
    aa = "ACDEFGHIKLMNPQRSTVWY".replace("C", "")
    records = []
    # A handful of sequence families, so clustering has something to do.
    for b in cfg.binders:
        n_families = max(2, b.n_designs // 40)
        for fam in range(n_families):
            L = rng.randint(b.length_min, b.length_max)
            parent = "".join(rng.choice(aa) for _ in range(L))
            for k in range(max(1, b.n_designs // (n_families * 6))):
                seq = list(parent)
                for _ in range(rng.randint(0, max(1, L // 8))):
                    seq[rng.randrange(L)] = rng.choice(aa)
                ipsae = round(min(0.95, max(0.30, rng.gauss(0.63, 0.12))), 4)
                # One draw consumed and discarded where the fabricated
                # esmfold2_ipsae_min used to be computed. It keeps this
                # synthetic dataset byte-identical to the one the committed
                # site snapshot was built from, so
                # removing that column changes exactly the column and nothing
                # else. Drop this line (and regenerate data/) if the demo
                # dataset is ever intentionally reshuffled.
                rng.gauss(0, 0.07)
                records.append(
                    DesignRecord(
                        design_id=f"SYNTH_{b.format}_{fam:02d}_{k:03d}",
                        sequence="".join(seq),
                        binder_format=b.format,
                        generator=rng.choice(["boltzgen", "mosaic", "mosaic_refined"]),
                        ipsae_min=ipsae,
                        ipsae_binder_to_target=round(ipsae + abs(rng.gauss(0, 0.08)), 4),
                        ipsae_target_to_binder=ipsae,
                        ipsae_max=round(ipsae + abs(rng.gauss(0, 0.08)), 4),
                        ipsae_source="SYNTHETIC",
                        # Deliberately left None: no released BoltzGen
                        # computes esmfold2_ipsae_min (docs/TOOL_FACTS.md
                        # section 2), so a real run leaves this column and
                        # ipsae_disagreement empty. Synthesizing a value
                        # here made the demo CSV -- which is what the web
                        # snapshot is built from -- carry numbers that
                        # cannot exist, and rank on them.
                        esmfold2_ipsae_min=None,
                        iptm=round(min(0.98, max(0.1, rng.gauss(0.70, 0.12))), 4),
                        ptm=round(min(0.98, max(0.1, rng.gauss(0.78, 0.08))), 4),
                        plddt_binder=round(min(0.99, max(0.4, rng.gauss(0.86, 0.06))), 4),
                        pae_interaction=round(max(1.0, rng.gauss(7.5, 2.5)), 2),
                        pdockq=round(min(0.95, max(0.0, rng.gauss(0.55, 0.15))), 4),
                        pdockq2=round(min(0.95, max(0.0, rng.gauss(0.50, 0.15))), 4),
                        lis=round(min(0.95, max(0.0, rng.gauss(0.42, 0.12))), 4),
                        scrmsd=round(max(0.2, rng.gauss(1.5, 0.6)), 3),
                        notes="SYNTHETIC placeholder row - not a real design",
                    )
                )
    path = _records_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in records:
            d = {k: v for k, v in r.__dict__.items() if k != "qc"}
            fh.write(json.dumps(d) + "\n")
    print(f"[OK] wrote {len(records)} SYNTHETIC scored records to {path}")
    print(f"     now run:  ./run.py select {args.config}")
    print("     These are random sequences. They are not designs.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="stage", required=True)

    for stage_name in (
        "validate", "specs", "boltzgen", "mosaic", "score", "select", "demo", "all",
    ):
        p = sub.add_parser(stage_name)
        p.add_argument("config", type=Path)
        if stage_name == "validate":
            p.add_argument(
                "--strict-heteroatom-hotspots",
                action="store_true",
                help="refuse (instead of warn) when a hotspot is bonded to a "
                "discarded heteroatom (a glycan, a metal, ...); off by default",
            )

    init_p = sub.add_parser(
        "init",
        help="fetch a target by PDB id and/or compute hotspots from a "
        "binding partner, then write + validate a campaign config",
    )
    init_p.add_argument("output", type=Path, help="campaign YAML to write")
    init_p.add_argument("--name", help="campaign name (default: output file's stem)")
    init_p.add_argument("--pdb", required=True, help="PDB identifier for the target structure")
    init_p.add_argument("--chain", required=True, help="target chain id within --pdb")
    init_p.add_argument(
        "--partner-chain", help="binding partner chain id, to compute hotspots by contact"
    )
    init_p.add_argument(
        "--complex-pdb", help="PDB id of the reference complex, if different from --pdb"
    )
    init_p.add_argument("--hotspots", help="comma-separated residue numbers, if already known")
    init_p.add_argument("--avoid", help="comma-separated residue numbers to steer away from")
    init_p.add_argument(
        "--numbering", choices=["author", "sequential"], default="author",
        help="numbering convention for --hotspots/--avoid (ignored with --partner-chain)",
    )
    init_p.add_argument("--cutoff", type=float, default=fe.DEFAULT_CUTOFF_A)
    init_p.add_argument("--max-candidates", type=int, default=fe.DEFAULT_MAX_CANDIDATES)
    init_p.add_argument(
        "--binder-format", default="miniprotein", choices=sorted(FORMAT_LENGTH_DEFAULTS)
    )
    init_p.add_argument("--n-designs", type=int, default=20)
    init_p.add_argument("--n-final", type=int, default=50)
    init_p.add_argument(
        "--strict-heteroatom-hotspots",
        action="store_true",
        help="refuse (instead of warn) when a hotspot is bonded to a "
        "discarded heteroatom (a glycan, a metal, ...); off by default",
    )

    return ap


def main() -> int:
    args = _build_parser().parse_args()

    if args.stage == "init":
        return cmd_init(args)

    cfg = _load_cfg(args.config)

    table = {
        "validate": cmd_validate,
        "specs": cmd_specs,
        "boltzgen": cmd_boltzgen,
        "mosaic": cmd_mosaic,
        "score": cmd_score,
        "select": cmd_select,
        "demo": cmd_demo,
    }
    if args.stage == "all":
        for name in ("validate", "specs"):
            rc = table[name](cfg, args)
            if rc:
                return rc
        print(
            "\n[next] GPU stages are dispatched explicitly so you can watch and "
            "cost them one at a time. The two generators run detached and "
            "sharded across GPUs; each prints a run id you can resume from:\n"
            f"    make boltzgen TARGET={args.config}\n"
            f"    make mosaic   TARGET={args.config}\n"
            f"    modal run modal/app_score.py    --config {args.config}\n"
            f"    ./run.py select {args.config}"
        )
        return 0

    return table[args.stage](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
