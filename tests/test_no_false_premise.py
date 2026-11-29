"""Guard against two false claims reappearing in anything this repo ships.

Both were asserted, in generated output, for most of this project's life:

  1. that each design is scored by a predictor *held out* from it, in the
     strong sense of a predictor the candidate is naive to. It is not:
     Boltz-2 did not write any sequence, but BoltzGen's own filter ranks on
     Boltz-2 confidence and the Mosaic path ranks and refines against
     Boltz-2, so candidates arrive pre-selected to make Boltz-2 confident
     (`docs/JUSTIFICATION.md` section 4);
  2. that the ranking combines *two independent predictors* --
     `min(ipsae_min, esmfold2_ipsae_min)`. No released BoltzGen computes
     `esmfold2_ipsae_min` (`docs/TOOL_FACTS.md` section 2: all 28 release
     artifacts of all 14 published versions scanned for `esm`, zero hits),
     so that column is empty on every real row and `ipsae_consensus` equals
     `ipsae_min`.

A judge reads generated output, not source comments, so the assertions here
run over the artifacts the pipeline actually writes -- `SUBMISSION.md`, the
campaign report, the deliverable CSV -- plus the committed web snapshot,
which once shipped fabricated values in a column that cannot exist.

Wording is deliberately not pinned: the forbidden list matches the *claim*,
in the phrasings it has actually taken, so a rewrite that re-asserts it in
new words still fails.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "submission"))
sys.path.insert(0, str(REPO_ROOT))

from config import BinderSpec, DiversitySpec, FilterSpec, TargetConfig  # noqa: E402
from selection import (  # noqa: E402
    DesignRecord,
    run_cascade,
    write_csv,
    write_json,
    write_report,
)

import build_bundle as bb  # noqa: E402

# Each entry: (regex, what it would be asserting). Case-insensitive.
FORBIDDEN: list[tuple[str, str]] = [
    (r"two\s+independent\s+predictors", "that two independent predictors are combined"),
    (r"\btwo\s+predictors\b", "that the ranking has two predictors"),
    (r"minimum\s+of\s+two\s+independent", "that the minimum is over two independent scores"),
    (r"independent\s+(?:esmfold2|second\s+)?predictor", "an independent second predictor"),
    (r"independent\s+ESMFold2", "an independent ESMFold2 score"),
    (r"separately[-\s]computed\s+ESMFold2", "a separately computed ESMFold2 score"),
    (r"BoltzGen'?s?\s+own,?\s+(?:independent|separately)", "that BoltzGen supplies it"),
    (r"held[-\s]out\s+predictor", "a predictor held out from the candidate"),
    (r"held[-\s]out\s+(?:ipSAE|model|scorer|fold|scoring|refold)", "a held-out scorer"),
    # Only the asserting form: this repo says "not independent corroboration"
    # about its own generators, which is the true statement.
    (
        r"(?:is|are|as|provides?|means|gives?)\s+independent\s+corroboration",
        "that agreement is independent corroboration",
    ),
    (r"had\s+no\s+part\s+in", "a predictor with no part in the design at all"),
]

_PEPTIDE_A = "ADEFGHIKLMNPQRST"
_PEPTIDE_B = "WYVTSRQPNMLKIHGFED"
_NANOBODY = "ADEFGHIKLMNPQRSTVWYADEFGHIKLM"


def assert_no_false_premise(text: str, where: str) -> None:
    offences = []
    for pattern, claim in FORBIDDEN:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            start = max(0, m.start() - 90)
            offences.append(
                f"  {where}: asserts {claim}\n"
                f"    matched {m.group(0)!r} in: ...{text[start:m.end() + 90]}..."
            )
    assert not offences, (
        f"{where} re-asserts a claim this repository has verified to be false.\n"
        "See tests/test_no_false_premise.py's module docstring for what is "
        "true and where it is recorded.\n" + "\n".join(offences)
    )


def _records() -> list[DesignRecord]:
    specs = [
        ("cand_a0", _PEPTIDE_A, "peptide", "boltzgen", 0.90),
        ("cand_a1", "G" + _PEPTIDE_A[1:], "peptide", "mosaic", 0.85),
        ("cand_b0", _PEPTIDE_B, "peptide", "boltzgen", 0.75),
        ("cand_n0", _NANOBODY, "nanobody", "mosaic_refined", 0.95),
    ]
    return [
        DesignRecord(
            design_id=design_id,
            sequence=seq,
            binder_format=fmt,
            generator=gen,
            ipsae_min=ipsae,
            ipsae_binder_to_target=round(ipsae + 0.02, 4),
            ipsae_target_to_binder=ipsae,
            ipsae_max=round(ipsae + 0.03, 4),
            ipsae_source="boltz2+ipsae.py",
            # As on every real run: absent, not fabricated.
            esmfold2_ipsae_min=None,
            iptm=0.7,
            pae_interaction=5.0,
            scrmsd=1.0,
        )
        for design_id, seq, fmt, gen, ipsae in specs
    ]


def _cfg(tmp_path: Path) -> TargetConfig:
    return TargetConfig(
        name="guard_campaign",
        structure=tmp_path / "unused.pdb",
        chain="A",
        numbering="author",
        hotspots=[1],
        binders=[BinderSpec(format="peptide", length_min=10, length_max=40, n_designs=10)],
        filters=FilterSpec(
            ipsae_min=0.0,
            iptm=-1.0,
            pae_interaction=1e9,
            scrmsd=1e9,
            require_even_cysteines=False,
            forbid_cysteine=False,
            max_hydrophobic_run=999,
            instability_index=999.0,
            gravy=999.0,
        ),
        diversity=DiversitySpec(cluster_identity=0.6, max_per_cluster=2, min_formats=1),
        n_final=4,
        description="fixture campaign for the false-premise guard",
    )


def _campaign_dir(tmp_path: Path) -> Path:
    cfg = _cfg(tmp_path)
    result = run_cascade(_records(), cfg)
    campaign = tmp_path / "guard_campaign"
    campaign.mkdir()
    write_csv(result, campaign / "guard_campaign_top4.csv")
    write_json(result, cfg, campaign / "funnel.json")
    write_report(result, cfg, campaign / "report.md")
    (campaign / "validation.json").write_text(
        json.dumps({"chain": "A", "n_residues": 115, "hotspots": [], "warnings": []})
    )
    return campaign


# --- the two artifacts a reviewer actually reads ---------------------------


def test_submission_bundle_does_not_assert_the_false_premise(tmp_path: Path) -> None:
    campaign = _campaign_dir(tmp_path)
    bb.build_bundle(campaign, tmp_path / "bundle")

    doc = (tmp_path / "bundle" / "SUBMISSION.md").read_text()
    assert_no_false_premise(doc, "the generated SUBMISSION.md")


def test_campaign_report_does_not_assert_the_false_premise(tmp_path: Path) -> None:
    report = (_campaign_dir(tmp_path) / "report.md").read_text()
    assert_no_false_premise(report, "the generated campaign report")


def test_both_artifacts_state_what_is_true_instead_of_going_silent(tmp_path: Path) -> None:
    """Replacing the claim with nothing would also pass the check above."""
    campaign = _campaign_dir(tmp_path)
    bb.build_bundle(campaign, tmp_path / "bundle")
    doc = (tmp_path / "bundle" / "SUBMISSION.md").read_text()
    report = (campaign / "report.md").read_text()

    for where, text in (("SUBMISSION.md", doc), ("the campaign report", report)):
        lowered = text.lower()
        assert "no released boltzgen" in lowered, (
            f"{where} should say the second predictor exists in no release"
        )
        assert "spearman 1.0000" in lowered, (
            f"{where} should carry the measurement that replaced the claim"
        )
        assert "ipsae_min" in text


# --- the data: an absent score must stay absent ---------------------------


def test_deliverable_csv_leaves_the_absent_score_empty(tmp_path: Path) -> None:
    campaign = _campaign_dir(tmp_path)
    with (campaign / "guard_campaign_top4.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert rows
    for row in rows:
        assert row["esmfold2_ipsae_min"] == "", row
        assert row["ipsae_disagreement"] == "", row
        assert row["ipsae_consensus"] == row["ipsae_min"], row


def test_committed_web_snapshot_carries_no_impossible_score() -> None:
    """The snapshot the demo page ships once ranked on fabricated values."""
    snapshot = REPO_ROOT / "data" / "campaign.csv"
    with snapshot.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert rows, snapshot
    for row in rows:
        assert (row.get("esmfold2_ipsae_min") or "").strip() == "", (
            f"{snapshot} carries an esmfold2_ipsae_min value for "
            f"{row.get('design_id')}; no released BoltzGen can produce one. "
            "Regenerate with `make demo` + scripts/refresh-data.sh."
        )
        assert (row.get("ipsae_disagreement") or "").strip() == "", row
        assert row["ipsae_consensus"] == row["ipsae_min"], row


def test_demo_synthesizer_does_not_invent_the_absent_score(tmp_path: Path) -> None:
    """`make demo` writes the records the web snapshot is built from."""
    import run

    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    args = SimpleNamespace(config=Path("targets/unused.yaml"))
    original = run.campaign_dir
    run.campaign_dir = lambda _cfg: out  # type: ignore[assignment]
    try:
        rc = run.cmd_demo(cfg, args)
    finally:
        run.campaign_dir = original  # type: ignore[assignment]

    assert rc == 0
    lines = (out / "scored" / "records.jsonl").read_text().splitlines()
    assert lines
    for line in lines:
        rec = json.loads(line)
        assert rec["esmfold2_ipsae_min"] is None, rec["design_id"]
