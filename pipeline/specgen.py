#!/usr/bin/env python3
"""Emit BoltzGen design-spec YAML from a validated TargetConfig.

Two things about BoltzGen make this module more than a yaml.safe_dump call.

NUMBERING. `binding:` indices are 1-based positions in the stored polymer
sequence, NOT author numbers (docs/TOOL_FACTS.md section 2). The conversion is
done once, in validate_target.validate(), from observed coordinates. This
module consumes the already-converted selector string and never recomputes it.
Passing author numbers through would aim the campaign at the wrong surface and
nothing downstream would notice.

PATH RESOLUTION. BoltzGen resolves `path:` inside a YAML relative to that YAML
file's own directory, and the vendored nanobody scaffold YAMLs reference their
coordinate file by bare basename (`path: 7eow.cif`). So the spec cannot point
at targets/structures/ by repo-relative path. The layout written here puts
every file a spec needs in that spec's own directory, flat:

    <outdir>/
      miniprotein/
        <name>_miniprotein.yaml      path: pdl1.pdb
        pdl1.pdb
      peptide/
        <name>_peptide.yaml          path: pdl1.pdb
        pdl1.pdb
      nanobody/
        <name>_nanobody.yaml         path: pdl1.pdb + the 7 scaffold YAMLs
        pdl1.pdb
        7eow.yaml   7eow.cif
        7xl0.yaml   7xl0.cif
        8coh.yaml   8coh.cif
        8z8v.yaml   8z8v.cif
        gontivimab.yaml   gontivimab.cif
        isecarosmab.yaml  isecarosmab.cif
        sonelokimab.yaml  sonelokimab.cif

Flat-per-format is chosen over a `scaffolds/` subdirectory because it is
correct under both plausible readings of "relative to the YAML file": whether
BoltzGen resolves `7eow.cif` against the scaffold YAML or against the top-level
spec YAML, it is the same directory either way. A subdirectory would only work
under the first reading. One directory per format keeps the seven scaffold
YAMLs from being mistaken for specs by a glob.

Files are copied rather than symlinked because the spec directory gets shipped
to a Modal volume, and symlinks do not survive that transfer.

Manual run (this is the step to repeat after editing `hotspots:`):

    python pipeline/specgen.py targets/pdl1.yaml --outdir out/specs
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    REPO_ROOT,
    BinderSpec,
    ConfigError,
    TargetConfig,
    load_config,
)
from validate_target import ValidationReport, render, validate  # noqa: E402

SCAFFOLD_DIR = REPO_ROOT / "targets" / "scaffolds" / "nanobody"

# TOOL_FACTS section 2: 6 protocols exist and scFv is not among them.
PROTOCOL_BY_FORMAT: dict[str, str] = {
    "miniprotein": "protein-anything",
    "peptide": "peptide-anything",
    "nanobody": "nanobody-anything",
}

# TOOL_FACTS section 2: "keys are whitelisted; unknown keys raise". Asserting
# this before writing turns a BoltzGen crash ten minutes into a GPU booking
# into a local failure.
# Only these are read at top level. `structure_groups` is deliberately NOT
# here: BoltzGen reads it per file entity, and a top-level copy is silently
# ignored rather than rejected.
TOP_LEVEL_KEYS = frozenset({"entities", "constraints"})
PROTEIN_KEYS = frozenset({"id", "sequence", "secondary_structure", "cyclic"})
FILE_KEYS = frozenset({"path", "include", "binding_types", "structure_groups"})
ENTITY_KINDS = frozenset({"protein", "file"})
INCLUDE_CHAIN_KEYS = frozenset({"id"})
BINDING_CHAIN_KEYS = frozenset({"id", "binding"})
CONSTRAINT_KINDS = frozenset({"total_len"})
TOTAL_LEN_KEYS = frozenset({"min", "max"})

# Range grammar from TOOL_FACTS section 2: `13`, `5..7`, `..5`, `55..`,
# comma-separated, or the literal "all". Index 0 is an error.
_SELECTOR_TERM = re.compile(r"^(?:(\d+)|(\d*)\.\.(\d*))$")


class SpecError(ValueError):
    """Raised for a spec that BoltzGen would reject, or silently misread."""


@dataclass(frozen=True)
class SpecFile:
    path: Path
    format: str
    protocol: str
    n_designs: int
    binding_selector: str
    # BoltzGen's own `--budget`: how many of the `n_designs` it generates leave
    # the generator as candidates. None means "not stated here", and the
    # dispatcher falls back to the campaign's n_final.
    #
    # A campaign with a `budget:` block sets this to n_designs -- every design
    # generated is a candidate. That matters because `n_final` is the size of
    # the SUBMITTED set, not of the candidate pool: defaulting the ranked cut
    # to it silently truncates each format to 20-50 candidates however many
    # designs were paid for, so raising the generation budget would not raise
    # the number of candidates the cascade ever sees. The cross-format cut
    # belongs to pipeline/selection.py, on the full pool.
    keep: int | None = None


def boltzgen_protocol(fmt: str) -> str:
    """Map a BinderSpec.format onto a BoltzGen --protocol value."""
    protocol = PROTOCOL_BY_FORMAT.get(fmt)
    if protocol is not None:
        return protocol
    if fmt == "scfv":
        raise SpecError(
            "binder format 'scfv' cannot be generated: neither BoltzGen nor "
            "Mosaic supports scFv (docs/TOOL_FACTS.md section 2 -- zero hits "
            "repo-wide in either tool; BoltzGen's 6 protocols are "
            "protein-anything, peptide-anything, protein-small_molecule, "
            "nanobody-anything, antibody-anything, protein-redesign). It would "
            "have to be a fuse:d VH-linker-VL construct with no validated "
            "precedent, so this pipeline does not claim it. Use 'nanobody' for "
            "a single-domain antibody, or drop the format from the config."
        )
    raise SpecError(
        f"binder format {fmt!r} has no BoltzGen protocol; expected one of "
        f"{sorted(PROTOCOL_BY_FORMAT)}"
    )


def _check_selector(selector: str, *, field: str) -> None:
    """Reject anything BoltzGen's range grammar would not accept."""
    if not isinstance(selector, str) or not selector.strip():
        raise SpecError(f"{field}: selector must be a non-empty string, got {selector!r}")
    if selector == "all":
        return
    for term in selector.split(","):
        term = term.strip()
        m = _SELECTOR_TERM.match(term)
        if m is None:
            raise SpecError(
                f"{field}: {term!r} is not valid BoltzGen range syntax "
                f"(in {selector!r}). Expected forms: 13, 5..7, ..5, 55.., or 'all'."
            )
        single, lo, hi = m.groups()
        for value in (single, lo, hi):
            if value and int(value) == 0:
                raise SpecError(
                    f"{field}: index 0 in {term!r} is an error -- BoltzGen "
                    f"selections are one-based (TOOL_FACTS section 2)."
                )
        if lo and hi and int(lo) > int(hi):
            raise SpecError(
                f"{field}: inverted range {term!r} ({lo} > {hi}) in {selector!r}"
            )


def _assert_whitelisted(spec: dict[str, Any]) -> None:
    def bad(path: str, key: Any, allowed: frozenset[str]) -> SpecError:
        return SpecError(
            f"spec key {path}{'.' if path else ''}{key!r} is not in the "
            f"BoltzGen whitelist (TOOL_FACTS section 2); allowed here: "
            f"{sorted(allowed)}. BoltzGen raises on unknown keys."
        )

    extra = set(spec) - TOP_LEVEL_KEYS
    if extra:
        raise bad("", sorted(extra)[0], TOP_LEVEL_KEYS)

    for i, entity in enumerate(spec.get("entities", [])):
        at = f"entities[{i}]"
        if not isinstance(entity, dict) or len(entity) != 1:
            raise SpecError(f"{at} must be a single-key mapping, got {entity!r}")
        kind, body = next(iter(entity.items()))
        if kind not in ENTITY_KINDS:
            raise bad(at, kind, ENTITY_KINDS)
        allowed = PROTEIN_KEYS if kind == "protein" else FILE_KEYS
        extra = set(body) - allowed
        if extra:
            raise bad(f"{at}.{kind}", sorted(extra)[0], allowed)

        for j, inc in enumerate(body.get("include", [])):
            at_inc = f"{at}.{kind}.include[{j}]"
            if set(inc) != {"chain"}:
                raise bad(at_inc, sorted(set(inc) - {"chain"})[0], frozenset({"chain"}))
            extra = set(inc["chain"]) - INCLUDE_CHAIN_KEYS
            if extra:
                raise bad(f"{at_inc}.chain", sorted(extra)[0], INCLUDE_CHAIN_KEYS)

        for j, bt in enumerate(body.get("binding_types", [])):
            at_bt = f"{at}.{kind}.binding_types[{j}]"
            if set(bt) != {"chain"}:
                raise bad(at_bt, sorted(set(bt) - {"chain"})[0], frozenset({"chain"}))
            extra = set(bt["chain"]) - BINDING_CHAIN_KEYS
            if extra:
                raise bad(f"{at_bt}.chain", sorted(extra)[0], BINDING_CHAIN_KEYS)

    for i, constraint in enumerate(spec.get("constraints", [])):
        at = f"constraints[{i}]"
        if not isinstance(constraint, dict) or len(constraint) != 1:
            raise SpecError(f"{at} must be a single-key mapping, got {constraint!r}")
        kind, body = next(iter(constraint.items()))
        if kind not in CONSTRAINT_KINDS:
            raise bad(at, kind, CONSTRAINT_KINDS)
        extra = set(body) - TOTAL_LEN_KEYS
        if extra:
            raise bad(f"{at}.{kind}", sorted(extra)[0], TOTAL_LEN_KEYS)


def scaffold_specs() -> list[Path]:
    """The vendored nanobody CDR-redesign scaffolds, in a stable order."""
    paths = sorted(SCAFFOLD_DIR.glob("*.yaml"))
    if not paths:
        raise SpecError(
            f"no nanobody scaffold YAMLs under {SCAFFOLD_DIR}. The "
            f"nanobody-anything protocol redesigns CDRs on an existing VHH "
            f"framework, so it cannot run without them."
        )
    for p in paths:
        body = yaml.safe_load(p.read_text())
        ref = body.get("path")
        if not isinstance(ref, str):
            raise SpecError(f"{p}: scaffold YAML has no scalar 'path:' key")
        if Path(ref).name != ref:
            raise SpecError(
                f"{p}: expected 'path: {Path(ref).name}' as a bare basename, "
                f"got {ref!r}. BoltzGen resolves it relative to this YAML, so "
                f"a directory component would break the copied layout."
            )
        if not (p.parent / ref).exists():
            raise SpecError(f"{p}: references {ref!r} which does not exist next to it")
    return paths


def _designed_entity_id(cfg: TargetConfig) -> str:
    """First chain letter not already taken by the target."""
    taken = {cfg.chain.upper()}
    for letter in "BCDEFGHIJKLMNOPQRSTUVWXYZA":
        if letter not in taken:
            return letter
    raise SpecError(f"no free chain id beside target chain {cfg.chain!r}")


def _target_entity(
    cfg: TargetConfig, binding_selector: str, structure_name: str
) -> dict[str, Any]:
    return {
        "file": {
            "path": structure_name,
            "include": [{"chain": {"id": cfg.chain}}],
            "binding_types": [{"chain": {"id": cfg.chain, "binding": binding_selector}}],
            # Must live INSIDE the file entity. schema.py:1926 reads it as
            # file.get("structure_groups"), and because the key is on the
            # global whitelist a top-level copy raises no error -- it is
            # silently ignored. "all" makes the whole included target visible
            # to the denoiser, matching example/cyclotide/3ivq.yaml.
            "structure_groups": "all",
        }
    }


def build_spec(
    cfg: TargetConfig,
    binder: BinderSpec,
    binding_selector: str,
    structure_name: str,
) -> dict[str, Any]:
    """Build one BoltzGen spec as a plain dict ready for yaml.safe_dump.

    `binding_selector` must be the 1-indexed BoltzGen selector already produced
    by validate_target.validate(); it is emitted verbatim.
    `structure_name` is a bare basename resolved relative to the written YAML.
    """
    boltzgen_protocol(binder.format)  # rejects scfv before anything is emitted
    _check_selector(binding_selector, field="binding")
    if Path(structure_name).name != structure_name:
        raise SpecError(
            f"structure_name must be a bare basename, got {structure_name!r}. "
            f"BoltzGen resolves it relative to the YAML file, so the structure "
            f"has to sit in the same directory as the spec."
        )

    target = _target_entity(cfg, binding_selector, structure_name)

    if binder.format == "nanobody":
        if binder.secondary_structure is not None:
            raise SpecError(
                "nanobody: secondary_structure cannot be applied. "
                "nanobody-anything redesigns CDR loops on a fixed VHH "
                "framework, so there is no designed 'protein' entity to carry "
                "it. Drop secondary_structure from the nanobody binder."
            )
        scaffolds = scaffold_specs()
        # The scaffold entity carries no binding_types: the hotspots live on the
        # target, and each scaffold YAML already declares its own design mask.
        # No top-level structure_groups either -- the scaffolds declare their
        # own visibility groups and an override would fight them.
        nanobody_spec: dict[str, Any] = {
            "entities": [target, {"file": {"path": [p.name for p in scaffolds]}}],
        }
        _assert_whitelisted(nanobody_spec)
        return nanobody_spec

    designed: dict[str, Any] = {
        "id": _designed_entity_id(cfg),
        "sequence": f"{binder.length_min}..{binder.length_max}",
    }
    if binder.secondary_structure is not None:
        designed["secondary_structure"] = binder.secondary_structure
    if binder.format == "peptide":
        # BinderSpec has no `cyclic` field today; read it optionally so that
        # adding one later is enough, and default to linear rather than
        # guessing a macrocycle the user did not ask for.
        if bool(getattr(binder, "cyclic", False)):
            designed["cyclic"] = True

    # structure_groups lives on the target file entity, not here.
    spec: dict[str, Any] = {"entities": [{"protein": designed}, target]}
    _assert_whitelisted(spec)
    return spec


def _resolved_paths(spec: dict[str, Any], spec_dir: Path) -> list[Path]:
    """Every coordinate/spec file the YAML implies, resolved as BoltzGen would."""
    out: list[Path] = []
    for entity in spec.get("entities", []):
        body = next(iter(entity.values()))
        ref = body.get("path")
        if ref is None:
            continue
        for name in [ref] if isinstance(ref, str) else ref:
            resolved = spec_dir / name
            out.append(resolved)
            # A referenced scaffold YAML has its own bare-basename path, which
            # resolves against the scaffold YAML's directory -- the same
            # directory, by the flat layout above.
            if resolved.suffix in (".yaml", ".yml") and resolved.exists():
                nested = yaml.safe_load(resolved.read_text()).get("path")
                if isinstance(nested, str):
                    out.append(resolved.parent / nested)
    return out


def write_specs(
    cfg: TargetConfig, validation: ValidationReport, outdir: Path
) -> list[SpecFile]:
    """Write one spec per binder format, with its inputs copied alongside."""
    if not validation.ok:
        raise SpecError(
            "refusing to write specs: target validation failed with "
            f"{len(validation.errors)} error(s). First: {validation.errors[0]} "
            "Run pipeline/validate_target.py and fix the config."
        )
    selector = validation.boltzgen_binding
    if not selector:
        raise SpecError(
            "validation produced an empty 'binding' selector, so no hotspot "
            "resolved against the structure. Nothing to constrain the binder to."
        )
    _check_selector(selector, field="binding")

    # Author numbering sneaking through is the failure this pipeline exists to
    # prevent; an index past the end of the chain is its loudest symptom.
    for term in selector.split(","):
        for value in re.findall(r"\d+", term):
            if int(value) > validation.n_residues:
                raise SpecError(
                    f"binding index {value} exceeds the {validation.n_residues} "
                    f"observed residues in chain {cfg.chain}. The selector "
                    f"{selector!r} looks like author numbering, not the "
                    f"1-based sequential numbering BoltzGen wants. Do not "
                    f"hand-write this -- take it from "
                    f"validate_target.validate().boltzgen_binding."
                )

    # The generators must be given the same file validation measured, which is
    # the cropped derivative when the campaign declares a crop. Taking this
    # from the report rather than from cfg.structure is what stops a crop
    # being declared, validated, and then silently not applied to the specs.
    # `structure_used` is empty only for a report built by hand without going
    # through validate(); fall back to the config's own structure then.
    structure = (
        Path(validation.structure_used) if validation.structure_used else cfg.structure
    )
    if not structure.exists():
        raise ConfigError(f"target structure not found: {structure}")

    outdir = Path(outdir)
    written: list[SpecFile] = []
    for binder in cfg.binders:
        if binder.n_designs == 0:
            continue
        protocol = boltzgen_protocol(binder.format)
        spec_dir = outdir / binder.format
        spec_dir.mkdir(parents=True, exist_ok=True)

        structure_name = structure.name
        shutil.copyfile(structure, spec_dir / structure_name)
        if binder.format == "nanobody":
            for scaffold in scaffold_specs():
                shutil.copyfile(scaffold, spec_dir / scaffold.name)
                cif = yaml.safe_load(scaffold.read_text())["path"]
                shutil.copyfile(scaffold.parent / cif, spec_dir / cif)

        spec = build_spec(cfg, binder, selector, structure_name)
        _assert_whitelisted(spec)
        spec_path = spec_dir / f"{cfg.name}_{binder.format}.yaml"
        spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))

        missing = [p for p in _resolved_paths(spec, spec_dir) if not p.exists()]
        if missing:
            raise SpecError(
                f"{spec_path}: paths referenced by the spec do not resolve "
                f"relative to the YAML's own directory: "
                f"{[str(p) for p in missing]}. BoltzGen would fail to load it."
            )

        written.append(
            SpecFile(
                path=spec_path,
                format=binder.format,
                protocol=protocol,
                n_designs=binder.n_designs,
                binding_selector=selector,
                keep=binder.n_designs if cfg.budget is not None else None,
            )
        )

    if not written:
        raise SpecError("every binder format has n_designs: 0; no specs to write")
    return written


def render_specs(specs: list[SpecFile]) -> str:
    L = [f"[OK] wrote {len(specs)} BoltzGen spec(s)", ""]
    for s in specs:
        L.append(f"  {s.format:<12} {s.path}")
        keep = "" if s.keep is None else f", keep {s.keep}"
        L.append(f"  {'':<12} protocol {s.protocol}, n_designs {s.n_designs}{keep}")
        L.append(f"  {'':<12} binding: {s.binding_selector}")
        L.append("")
    L.append("  run each with (flags use underscores; there is no --seed):")
    for s in specs:
        budget = "" if s.keep is None else f" --budget {s.keep}"
        L.append(
            f"    boltzgen run {s.path.name} --output OUT/{s.format} "
            f"--protocol {s.protocol} --num_designs {s.n_designs}{budget}"
        )
    L.append("")
    L.append("  Paths inside each spec are bare basenames resolved relative to")
    L.append("  the spec file, so run from the spec's own directory or ship the")
    L.append("  whole directory together.")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate BoltzGen design specs.")
    ap.add_argument("config", type=Path)
    ap.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "out" / "specs",
        help="directory to write per-format spec directories into",
    )
    ap.add_argument(
        "--show-validation",
        action="store_true",
        help="print the full target validation report first",
    )
    args = ap.parse_args()

    try:
        cfg = load_config(args.config)
        report = validate(cfg)
    except ConfigError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    if args.show_validation or not report.ok:
        print(render(report, cfg))
        print()
    if not report.ok:
        return 1

    try:
        specs = write_specs(cfg, report, args.outdir)
    except (SpecError, ConfigError) as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    print(render_specs(specs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
