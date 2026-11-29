"""Score the PD-L1 positive-control set through the pipeline's existing
scoring path and report where the controls land.

This module makes no network calls and uses no GPU itself: it only shapes
control records into the design-shaped dicts modal/app_score.py::score_batch
already accepts, and summarizes whatever score_batch hands back. The actual
fold-and-score step lives in modal/app_positive_control.py, which imports and
calls score_batch from modal/app_score.py unmodified -- the same image, same
Boltz-2 version, same ipsae.py invocation a real design goes through.

Reading the result
-------------------
Separation is the question this control exists to answer: does the known
PD-1 binder score above the shuffled negatives, and above filters.ipsae_min
-- the threshold the real pipeline filters designs on? See summarize() /
render(). Nothing here adjusts a score, a filter, or a threshold in response
to the answer: a failed separation is a real result to report, not a bug to
fix in this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTROL_SET = REPO_ROOT / "control" / "pdl1_positive_control.jsonl"

_CATEGORIES = ("true_positive", "true_negative")


class ControlSetError(ValueError):
    """Raised for a control-set file that cannot be trusted as parsed."""


@dataclass(frozen=True)
class ControlRecord:
    control_id: str
    category: str  # "true_positive" | "true_negative"
    sequence: str
    length: int
    scoreable: bool
    source: str
    notes: str


def load_control_set(path: Path | str = DEFAULT_CONTROL_SET) -> list[ControlRecord]:
    """Read the committed control dataset, one JSON object per line.

    Every record is required to carry non-empty provenance (`source`) --
    a control this module cannot explain where it came from is a bug in the
    dataset, not something to score silently.
    """
    path = Path(path)
    if not path.exists():
        raise ControlSetError(f"control set not found: {path}")

    records: list[ControlRecord] = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ControlSetError(f"{path}:{i}: malformed JSON: {e}") from None

        missing = {
            "control_id",
            "category",
            "sequence",
            "length",
            "scoreable",
            "source",
            "notes",
        } - set(d)
        if missing:
            raise ControlSetError(f"{path}:{i}: missing field(s) {sorted(missing)}")

        rec = ControlRecord(
            control_id=d["control_id"],
            category=d["category"],
            sequence=d["sequence"],
            length=d["length"],
            scoreable=d["scoreable"],
            source=d["source"],
            notes=d["notes"],
        )
        if rec.category not in _CATEGORIES:
            raise ControlSetError(
                f"{path}:{i}: control_id {rec.control_id!r} has category "
                f"{rec.category!r}; expected one of {_CATEGORIES}"
            )
        if not rec.source.strip():
            raise ControlSetError(
                f"{path}:{i}: control_id {rec.control_id!r} has no provenance "
                "('source' is empty)"
            )
        if rec.length != len(rec.sequence):
            raise ControlSetError(
                f"{path}:{i}: control_id {rec.control_id!r} declares length "
                f"{rec.length} but its sequence is {len(rec.sequence)} aa"
            )
        records.append(rec)

    if not records:
        raise ControlSetError(f"{path} has no control records")
    return records


def to_candidates(records: list[ControlRecord]) -> list[dict[str, Any]]:
    """Shape control records into what score_batch expects.

    Only `scoreable` records go through the one-chain scoring path. A
    record marked not scoreable (e.g. a multi-chain control) is left out
    here rather than silently coerced into a single chain.
    """
    return [
        {
            "design_id": r.control_id,
            "sequence": r.sequence,
            "binder_format": "control",
            "generator": r.category,
        }
        for r in records
        if r.scoreable
    ]


@dataclass(frozen=True)
class ControlScore:
    control_id: str
    category: str
    ipsae_min: float | None
    score_error: str | None


@dataclass(frozen=True)
class ControlSummary:
    threshold: float
    positives: list[ControlScore]
    negatives: list[ControlScore]

    @property
    def positive_scores(self) -> list[float]:
        return [p.ipsae_min for p in self.positives if p.ipsae_min is not None]

    @property
    def negative_scores(self) -> list[float]:
        return [n.ipsae_min for n in self.negatives if n.ipsae_min is not None]

    @property
    def separated(self) -> bool | None:
        """True iff every scored positive beats every scored negative.

        None when either side has no usable score at all, because then the
        question this control exists to answer cannot be answered -- that is
        a different, worse outcome than "not separated" and is reported as
        such rather than defaulting either way.
        """
        if not self.positive_scores or not self.negative_scores:
            return None
        return min(self.positive_scores) > max(self.negative_scores)

    @property
    def positives_above_threshold(self) -> list[str]:
        return [
            p.control_id
            for p in self.positives
            if p.ipsae_min is not None and p.ipsae_min >= self.threshold
        ]

    @property
    def negatives_above_threshold(self) -> list[str]:
        return [
            n.control_id
            for n in self.negatives
            if n.ipsae_min is not None and n.ipsae_min >= self.threshold
        ]


def summarize(
    scored: list[dict[str, Any]],
    records: list[ControlRecord],
    threshold: float,
) -> ControlSummary:
    """Pair scored rows back to their control category and compute separation.

    `scored` is whatever score_batch returned: a list of dicts keyed by
    `design_id`, each either carrying `ipsae_min` or a `score_error`. A row
    whose `design_id` is not in `records` is ignored rather than guessed at.
    A `score_error` becomes `ipsae_min=None` here -- it is not dropped, and
    `separated` already treats a missing score honestly.
    """
    by_id = {r.control_id: r for r in records}
    positives: list[ControlScore] = []
    negatives: list[ControlScore] = []
    for row in scored:
        rec = by_id.get(row.get("design_id"))
        if rec is None:
            continue
        cs = ControlScore(
            control_id=rec.control_id,
            category=rec.category,
            ipsae_min=row.get("ipsae_min"),
            score_error=row.get("score_error"),
        )
        (positives if rec.category == "true_positive" else negatives).append(cs)
    return ControlSummary(threshold=threshold, positives=positives, negatives=negatives)


def render(summary: ControlSummary) -> str:
    L: list[str] = []
    L.append("PD-L1 positive control -- refold scoring results")
    L.append("")
    L.append(f"  filter threshold (filters.ipsae_min): {summary.threshold}")
    L.append("")

    def _rows(label: str, items: list[ControlScore]) -> None:
        L.append(f"  {label} ({len(items)})")
        for c in items:
            if c.ipsae_min is not None:
                mark = "PASS" if c.ipsae_min >= summary.threshold else "below threshold"
                L.append(f"    {c.control_id:<28} ipsae_min={c.ipsae_min:.4f}  {mark}")
            else:
                L.append(f"    {c.control_id:<28} SCORE FAILED: {c.score_error}")
        L.append("")

    _rows("true positives", summary.positives)
    _rows("true negatives", summary.negatives)

    if summary.positive_scores:
        L.append(
            f"  positive ipsae_min: min={min(summary.positive_scores):.4f} "
            f"max={max(summary.positive_scores):.4f}"
        )
    if summary.negative_scores:
        mean_neg = sum(summary.negative_scores) / len(summary.negative_scores)
        L.append(
            f"  negative ipsae_min: min={min(summary.negative_scores):.4f} "
            f"max={max(summary.negative_scores):.4f} mean={mean_neg:.4f}"
        )
    L.append("")

    if summary.separated is None:
        L.append(
            "  VERDICT: cannot be determined -- a usable ipsae_min is "
            "missing from the positive set, the negative set, or both."
        )
    elif summary.separated:
        L.append(
            "  VERDICT: separated -- every scored known binder scored above "
            "every scored shuffled negative."
        )
    else:
        L.append(
            "  VERDICT: NOT separated -- at least one shuffled negative "
            "scored as high as, or higher than, a known binder. On this "
            "control set the scoring path does not cleanly distinguish a "
            "real PD-L1 binder from an arbitrary sequence of the same "
            "length and composition."
        )
    L.append(
        "  known binder(s) clearing the filter threshold: "
        f"{summary.positives_above_threshold or '(none)'}"
    )
    L.append(
        "  shuffled negative(s) clearing the filter threshold: "
        f"{summary.negatives_above_threshold or '(none)'}"
    )
    return "\n".join(L)
