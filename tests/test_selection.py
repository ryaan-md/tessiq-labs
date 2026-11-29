"""Tests for pipeline/selection.py's `write_json` output.

Focused on the `diversity_spec` field: `submission/build_bundle.py` reads it
back out of `funnel.json` to rerun diversity-aware selection at the
competition cap (see tests/test_submission_builder.py), so this pins that
`write_json` actually records the campaign's own `DiversitySpec`, verbatim,
rather than the competition-cap builder having to guess or hard-code it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import BinderSpec, DiversitySpec, FilterSpec, TargetConfig  # noqa: E402
from selection import DesignRecord, run_cascade, write_json  # noqa: E402


def _lenient_filters() -> FilterSpec:
    return FilterSpec(
        ipsae_min=0.0,
        iptm=-1.0,
        pae_interaction=1e9,
        scrmsd=1e9,
        require_even_cysteines=False,
        forbid_cysteine=False,
        max_hydrophobic_run=999,
        instability_index=999.0,
        gravy=999.0,
    )


def _cfg(**diversity_overrides) -> TargetConfig:
    return TargetConfig(
        name="fixture",
        structure=Path("unused.pdb"),
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[BinderSpec(format="peptide", length_min=10, length_max=40, n_designs=10)],
        filters=_lenient_filters(),
        diversity=DiversitySpec(**diversity_overrides),
        n_final=10,
    )


def _record(design_id: str, sequence: str) -> DesignRecord:
    return DesignRecord(
        design_id=design_id,
        sequence=sequence,
        binder_format="peptide",
        generator="boltzgen",
        ipsae_min=0.8,
        ipsae_binder_to_target=0.82,
        ipsae_target_to_binder=0.8,
        ipsae_max=0.83,
        ipsae_source="boltz2+ipsae.py",
        esmfold2_ipsae_min=0.78,
        iptm=0.7,
        pae_interaction=5.0,
        scrmsd=1.0,
    )


def test_write_json_records_the_campaign_diversity_spec(tmp_path: Path) -> None:
    cfg = _cfg(cluster_identity=0.55, max_per_cluster=3, min_formats=1)
    records = [_record("d0", "ADEFGHIKLMNPQRST")]

    result = run_cascade(records, cfg)
    path = write_json(result, cfg, tmp_path / "funnel.json")

    payload = json.loads(path.read_text())
    assert payload["diversity_spec"] == {
        "cluster_identity": 0.55,
        "max_per_cluster": 3,
        "min_formats": 1,
        "structural_identity": DiversitySpec().structural_identity,
        "max_per_fold_cluster": DiversitySpec().max_per_fold_cluster,
    }


def test_write_json_diversity_spec_round_trips_through_diversityspec(tmp_path: Path) -> None:
    """What's written must be exactly what `DiversitySpec(**...)` reconstructs."""
    cfg = _cfg(cluster_identity=0.7, max_per_cluster=1, min_formats=0)
    records = [_record("d0", "ADEFGHIKLMNPQRST")]

    result = run_cascade(records, cfg)
    path = write_json(result, cfg, tmp_path / "funnel.json")

    payload = json.loads(path.read_text())
    reconstructed = DiversitySpec(**payload["diversity_spec"])
    assert reconstructed == cfg.diversity
