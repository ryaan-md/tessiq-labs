"""Shared writer for `out/<campaign>/candidates.jsonl`.

This is the contract `modal/app_score.py` reads and both generators write.
Neither BoltzGen nor Mosaic wrote this file before; without it the three
Modal apps never actually chained together even though each one, in
isolation, ran fine against its own inputs.

Every candidate dict is validated against `selection.DesignRecord`'s field
names at write time, because `run.py::load_records` rejects unknown fields --
a field-name drift here must fail now, at the cheap end of the pipeline,
rather than after a paid GPU run has already produced `records.jsonl`.

Appends are safe when BoltzGen and Mosaic run concurrently or in either
order: the read-dedupe-write sequence happens under an exclusive advisory
lock on the file, and rows are deduplicated on `design_id` so the scorer
always sees the union of whatever has been written so far.
"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from selection import DesignRecord

_FIELDS = set(DesignRecord.__dataclass_fields__)


class CandidateError(ValueError):
    """Raised when a candidate dict does not fit `DesignRecord`."""


def validate_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Check one candidate dict against `DesignRecord`'s field names.

    Returns a plain dict copy on success. Raising here, rather than letting
    the bad field reach `candidates.jsonl`, is the whole point: a typo in a
    generator's wiring must fail before any GPU time is spent scoring it.
    """
    if not isinstance(candidate, Mapping):
        raise CandidateError(f"candidate must be a mapping, got {type(candidate).__name__}")
    unknown = set(candidate) - _FIELDS
    if unknown:
        raise CandidateError(
            f"unknown DesignRecord field(s) {sorted(unknown)}; valid fields "
            f"are {sorted(_FIELDS)}"
        )
    design_id = candidate.get("design_id")
    if not isinstance(design_id, str) or not design_id.strip():
        raise CandidateError(f"candidate needs a non-empty string design_id, got {design_id!r}")
    sequence = candidate.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        raise CandidateError(
            f"candidate {design_id!r} needs a non-empty string sequence, got {sequence!r}"
        )
    return dict(candidate)


def _existing_design_ids(fh) -> set[str]:
    fh.seek(0)
    ids: set[str] = set()
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["design_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return ids


def append_candidates(path: str | Path, candidates: Iterable[Mapping[str, Any]]) -> int:
    """Append `candidates` to `path`, deduplicated on `design_id`.

    Validates every candidate before taking the lock, so a malformed record
    never partially corrupts the file. Returns the number of rows actually
    written (duplicates, within this call or already on disk, are skipped).
    """
    rows = [validate_candidate(c) for c in candidates]
    if not rows:
        return 0

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)

    with path.open("r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            existing = _existing_design_ids(fh)
            seen = set(existing)
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                did = row["design_id"]
                if did in seen:
                    continue
                seen.add(did)
                new_rows.append(row)
            if new_rows:
                fh.seek(0, 2)
                for row in new_rows:
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
            return len(new_rows)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
