"""Tests for modal/probe_score_memory.py's verdict logic.

The probe exists to answer one question -- above what target size must the
target be cropped -- and the dangerous failure mode is not a wrong number,
it is a confident number that was never measured. A `boltz predict` that
dies early (a missing kernel package, a bad flag) still leaves a sampled
"peak" on the row, so the table fills in, every value looks plausibly small,
and a sweep in which nothing folded at all is indistinguishable at a glance
from a sweep in which everything fitted comfortably. That is exactly what
happened on this probe's first run: seven cases, seven tidy rows, and the
cheerful conclusion that cropping was not required.

So the tests here are mostly about `summarize` refusing to answer.

Everything runs on macOS with no GPU, no Modal account and no network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "modal" / "probe_score_memory.py"
SWEEP_JSON = REPO_ROOT / "modal" / "memory_sweep_sequences.json"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("tessiq_probe_score_memory", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load()


def _row(label: str, target_length: int, peak_gib: float, **over: object) -> dict:
    peak_mib = int(peak_gib * 1024)
    row = {
        "label": label,
        "target_length": target_length,
        "binder_length": 70,
        "n_tokens": target_length + 70,
        "peak_gpu_mib": peak_mib,
        "peak_gpu_gib": round(peak_gib, 2),
        "gpu_total_mib": 81559,
        "gpu_total_gib": 79.65,
        "fraction_of_gpu": round(peak_mib / 81559, 4),
        "baseline_mib": 4,
        "wall_seconds": 60.0,
        "returncode": 0,
        "ok": True,
        "oom": False,
    }
    row.update(over)
    return row


# --- the refusal ----------------------------------------------------------


def test_non_oom_failure_blocks_the_verdict() -> None:
    """A case that died for a non-memory reason measured nothing."""
    results = [
        _row("small", 92, 3.25),
        _row(
            "big",
            578,
            4.43,
            returncode=1,
            ok=False,
            stderr_tail="ModuleNotFoundError: No module named 'cuequivariance_torch'",
        ),
    ]
    lines, clean = probe.summarize(results)
    body = "\n".join(lines)

    assert clean is False
    assert "[FAILED]" in body
    # The specific trap: it must not read as "plenty of headroom".
    assert "cropping is NOT required" not in body
    # And it must say which case failed, and why, or the next person repeats
    # the same half-hour of confusion this cost.
    assert "big" in body
    assert "cuequivariance_torch" in body


def test_the_first_runs_all_rc1_sweep_is_not_reported_as_success() -> None:
    """Regression on the real incident: 7 cases, all rc=1, no OOM."""
    results = [
        _row(f"case{i}", size, 3.0, returncode=1, ok=False, stderr_tail="boom")
        for i, size in enumerate((92, 115, 129, 247, 496, 578, 578))
    ]
    lines, clean = probe.summarize(results)
    body = "\n".join(lines)

    assert clean is False
    assert "7 of 7" in body
    assert "cropping is NOT required" not in body
    assert "largest target that completed" not in body


# --- the verdicts it may give ---------------------------------------------


def test_clean_sweep_without_oom_says_do_not_crop_and_gives_headroom() -> None:
    results = [_row("small", 92, 3.25), _row("big", 578, 5.6)]
    lines, clean = probe.summarize(results)
    body = "\n".join(lines)

    assert clean is True
    assert "cropping is NOT required" in body
    # Headroom is the number the decision actually rests on, so it must be
    # stated rather than left to be worked out from a percentage.
    assert "GiB spare" in body
    assert "578 aa" in body


def test_oom_reports_the_smallest_size_that_failed() -> None:
    results = [
        _row("ok1", 92, 3.25),
        _row("ok2", 247, 4.0),
        _row("oom1", 496, 79.0, returncode=1, ok=False, oom=True),
        _row("oom2", 578, 79.2, returncode=1, ok=False, oom=True),
    ]
    lines, clean = probe.summarize(results)
    body = "\n".join(lines)

    # An OOM is a successful measurement of the ceiling, not a broken case.
    assert clean is True
    assert "OOM from 496 aa upward" in body
    assert "cropping is NOT required" not in body
    # The largest size that actually fitted is what a crop target is chosen
    # against.
    assert "247 aa" in body


# --- the committed sweep set ---------------------------------------------


def test_sweep_sequences_are_loadable_and_span_the_size_range() -> None:
    payload = json.loads(SWEEP_JSON.read_text())
    cases = {k: v for k, v in payload.items() if not k.startswith("_")}

    assert sorted(len(s) for s in cases.values()) == [92, 115, 129, 247, 496, 578]
    assert all(s.isalpha() and s.isupper() for s in cases.values())
    # Provenance is not optional: a number is only reproducible if the next
    # person can tell what was folded.
    assert "_provenance" in payload
    assert set(payload["_provenance"]["sources"]) == set(cases)


def test_provenance_keys_are_not_mistaken_for_sequences() -> None:
    """`_`-prefixed keys are notes; folding one would be nonsense."""
    payload = json.loads(SWEEP_JSON.read_text())
    assert any(k.startswith("_") for k in payload)
    cases = [k for k in payload if not k.startswith("_")]
    assert len(cases) == 6
