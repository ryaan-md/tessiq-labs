"""Parse Dunbrack `ipsae.py` chain-pair output and derive ipSAE_min.

`ipsae.py` never writes the number the 0.61 threshold is actually defined on.
For every unordered chain pair it writes three whitespace-aligned rows --
`asym` A->B, `asym` B->A, then `max` -- and the `max` row is the one that looks
like the summary. Reading it passes designs the filter should reject: the
IPSAE repo's own shipped example has directions 0.448952 and 0.866498, a 0.42
spread, and its `max` row says 0.866498.

So this module only ever takes the headline score from the two `asym` rows, and
`IpsaeScores.ipsae_max` is carried alongside purely so the gap can be reported.

It also stages Boltz output into the one directory layout `ipsae.py` can
actually find siblings in, because that discovery is a `str.replace("pae", ...)`
over the whole path and silently mangles anything else.

Nothing here imports torch/jax/boltzgen, so it is importable and testable on
macOS.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Column order of the chain-pair .txt, read off the verbatim header in
# docs/TOOL_FACTS.md section 1. Parsing is positional because the file is
# whitespace-aligned, not delimited -- a csv reader sees one field per line.
COLUMNS = (
    "Chn1", "Chn2", "PAE", "Dist", "Type", "ipSAE", "ipSAE_d0chn",
    "ipSAE_d0dom", "ipTM_af", "ipTM_d0chn", "pDockQ", "pDockQ2", "LIS",
    "n0res", "n0chn", "n0dom", "d0res", "d0chn", "d0dom", "nres1", "nres2",
    "dist1", "dist2", "Model",
)
N_COLUMNS = len(COLUMNS)
_MODEL_COL = N_COLUMNS - 1

# ipsae.py prints nothing and exits 0 when ipTM is unavailable, so these
# columns can legitimately arrive as a non-numeric placeholder. The ipSAE and
# d0 columns are never allowed to be soft -- a placeholder there means the row
# was mis-parsed.
_MISSING = {"nan", "none", "null", "n/a", "na", "-", "--", ""}


class IpsaeParseError(ValueError):
    """Raised for an ipsae.py .txt that cannot be trusted as parsed."""


class IpsaeStagingError(ValueError):
    """Raised when inputs cannot be laid out the way ipsae.py requires."""


class IpsaeRunError(RuntimeError):
    """Raised when an ipsae.py invocation produced no usable output."""


@dataclass(frozen=True)
class IpsaeScores:
    """Scores for one ordered (binder, target) chain pair.

    `nres1`/`dist1` describe `binder_chain` and `nres2`/`dist2` describe
    `target_chain`: every direction-dependent column is taken from the
    `asym` row whose Chn1 is the binder, so the orientation of this record is
    exactly the orientation that was asked for. `ipsae_min` is the only field
    that deliberately ignores that orientation, because the published metric is
    symmetric by construction.
    """

    model: str
    binder_chain: str
    target_chain: str
    ipsae_min: float
    ipsae_max: float
    ipsae_binder_to_target: float
    ipsae_target_to_binder: float
    ipsae_d0chn: float
    ipsae_d0dom: float
    iptm_af: float
    iptm_d0chn: float
    pdockq: float
    pdockq2: float
    lis: float
    n0res: int
    n0chn: int
    n0dom: int
    d0res: float
    d0chn: float
    d0dom: float
    nres1: int
    nres2: int
    dist1: int
    dist2: int
    pae_cutoff: float
    dist_cutoff: float
    has_interface: bool

    @property
    def direction_spread(self) -> float:
        """How far apart the two asymmetric directions are.

        A large spread is the signal that reading `max` instead of `min` would
        have changed the verdict, so it is worth surfacing in reports.
        """
        return abs(self.ipsae_binder_to_target - self.ipsae_target_to_binder)


@dataclass(frozen=True)
class _Row:
    """One parsed line of the chain-pair .txt, before orientation is resolved."""

    chn1: str
    chn2: str
    pae_cutoff: float
    dist_cutoff: float
    type: str
    values: dict[str, Any]
    model: str
    lineno: int

    @property
    def key(self) -> tuple[str, str]:
        return (self.chn1, self.chn2)


def _strict_float(raw: str, column: str, lineno: int) -> float:
    try:
        return float(raw)
    except ValueError as exc:
        raise IpsaeParseError(
            f"line {lineno}: column {column!r} is {raw!r}, which is not a "
            f"number. Either the columns are offset or this is not an "
            f"ipsae.py chain-pair file."
        ) from exc


def _soft_float(raw: str, column: str, lineno: int) -> float:
    if raw.strip().lower() in _MISSING:
        return float("nan")
    return _strict_float(raw, column, lineno)


def _strict_int(raw: str, column: str, lineno: int) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise IpsaeParseError(
            f"line {lineno}: column {column!r} is {raw!r}, which is not an "
            f"integer count. Either the columns are offset or this is not an "
            f"ipsae.py chain-pair file."
        ) from exc


def _parse_row(line: str, lineno: int) -> _Row:
    fields = line.split()
    if len(fields) < N_COLUMNS:
        raise IpsaeParseError(
            f"line {lineno}: expected at least {N_COLUMNS} whitespace-separated "
            f"fields ({', '.join(COLUMNS)}), got {len(fields)}: {line.strip()!r}"
        )
    # The Model column is a file stem and is last, so anything beyond the
    # fixed columns belongs to it rather than indicating a malformed row.
    model = " ".join(fields[_MODEL_COL:])

    row_type = fields[4]
    if row_type not in ("asym", "max"):
        raise IpsaeParseError(
            f"line {lineno}: Type column is {row_type!r}, expected 'asym' or "
            f"'max'. ipsae.py writes exactly two asym rows and one max row per "
            f"chain pair."
        )

    values = {
        "ipsae": _strict_float(fields[5], "ipSAE", lineno),
        "ipsae_d0chn": _strict_float(fields[6], "ipSAE_d0chn", lineno),
        "ipsae_d0dom": _strict_float(fields[7], "ipSAE_d0dom", lineno),
        "iptm_af": _soft_float(fields[8], "ipTM_af", lineno),
        "iptm_d0chn": _soft_float(fields[9], "ipTM_d0chn", lineno),
        "pdockq": _soft_float(fields[10], "pDockQ", lineno),
        "pdockq2": _soft_float(fields[11], "pDockQ2", lineno),
        "lis": _soft_float(fields[12], "LIS", lineno),
        "n0res": _strict_int(fields[13], "n0res", lineno),
        "n0chn": _strict_int(fields[14], "n0chn", lineno),
        "n0dom": _strict_int(fields[15], "n0dom", lineno),
        "d0res": _strict_float(fields[16], "d0res", lineno),
        "d0chn": _strict_float(fields[17], "d0chn", lineno),
        "d0dom": _strict_float(fields[18], "d0dom", lineno),
        "nres1": _strict_int(fields[19], "nres1", lineno),
        "nres2": _strict_int(fields[20], "nres2", lineno),
        "dist1": _strict_int(fields[21], "dist1", lineno),
        "dist2": _strict_int(fields[22], "dist2", lineno),
    }
    return _Row(
        chn1=fields[0],
        chn2=fields[1],
        pae_cutoff=_strict_float(fields[2], "PAE", lineno),
        dist_cutoff=_strict_float(fields[3], "Dist", lineno),
        type=row_type,
        values=values,
        model=model,
        lineno=lineno,
    )


def _read_rows(path: Path) -> list[_Row]:
    if not path.exists():
        raise IpsaeParseError(f"ipsae output not found: {path}")
    text = path.read_text()
    rows: list[_Row] = []
    saw_header = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        # Line 1 is blank (the header f-string opens with a newline) and a
        # blank line follows every chain-pair group; both are pure separators.
        if not line.strip():
            continue
        if line.split()[:2] == ["Chn1", "Chn2"]:
            saw_header = True
            continue
        rows.append(_parse_row(line, lineno))
    if not saw_header:
        raise IpsaeParseError(
            f"{path} has no 'Chn1 Chn2 ...' header line. This does not look "
            f"like an ipsae.py chain-pair file (the _byres.txt and .pml "
            f"siblings are different formats)."
        )
    if not rows:
        raise IpsaeParseError(
            f"{path} has a header but no score rows. ipsae.py exits 0 and "
            f"prints nothing on partial failure, so an empty table is the "
            f"usual symptom of a run that found no chains to compare."
        )
    return rows


def _unordered(pair: tuple[str, str]) -> tuple[str, str]:
    return tuple(sorted(pair))  # type: ignore[return-value]


def _group(rows: list[_Row]) -> dict[tuple[str, str], list[_Row]]:
    groups: dict[tuple[str, str], list[_Row]] = {}
    for row in rows:
        groups.setdefault(_unordered(row.key), []).append(row)
    return groups


def _scores_from_group(
    group: list[_Row], binder_chain: str, target_chain: str, path: Path
) -> IpsaeScores:
    asym = [r for r in group if r.type == "asym"]
    maxes = [r for r in group if r.type == "max"]
    pair = _unordered((binder_chain, target_chain))

    if len(asym) != 2 or len(maxes) != 1:
        raise IpsaeParseError(
            f"{path}: chain pair {pair[0]}/{pair[1]} has {len(asym)} asym row(s) "
            f"and {len(maxes)} max row(s); ipsae.py writes exactly 2 and 1. "
            f"A repeated pair usually means several models were concatenated "
            f"into one file, which this parser does not support."
        )

    by_direction = {r.key: r for r in asym}
    forward = by_direction.get((binder_chain, target_chain))
    reverse = by_direction.get((target_chain, binder_chain))
    if forward is None or reverse is None:
        raise IpsaeParseError(
            f"{path}: chain pair {pair[0]}/{pair[1]} is missing an asymmetric "
            f"direction. Present asym rows: "
            f"{sorted(f'{a}->{b}' for a, b in by_direction)}"
        )

    # The max row's own Chn1/Chn2 are printed in the order (chain2, chain1) by
    # ipsae.py, so its labels are deliberately never used to decide which
    # direction is which -- only the asym rows are.
    max_row = maxes[0]
    if _unordered(max_row.key) != pair:
        raise IpsaeParseError(
            f"{path}: max row on line {max_row.lineno} is labelled "
            f"{max_row.chn1}/{max_row.chn2} but sits in the "
            f"{pair[0]}/{pair[1]} group."
        )

    f_ipsae = forward.values["ipsae"]
    r_ipsae = reverse.values["ipsae"]
    file_max = max_row.values["ipsae"]
    if abs(file_max - max(f_ipsae, r_ipsae)) > 1e-4:
        raise IpsaeParseError(
            f"{path}: max row ipSAE {file_max} does not equal the larger asym "
            f"direction (max({f_ipsae}, {r_ipsae})). The columns are almost "
            f"certainly being read at the wrong offset."
        )

    models = {r.model for r in group}
    if len(models) != 1:
        raise IpsaeParseError(
            f"{path}: chain pair {pair[0]}/{pair[1]} spans several Model values "
            f"{sorted(models)}; expected one model per file."
        )

    cutoffs = {(r.pae_cutoff, r.dist_cutoff) for r in group}
    if len(cutoffs) != 1:
        raise IpsaeParseError(
            f"{path}: chain pair {pair[0]}/{pair[1]} mixes PAE/Dist cutoffs "
            f"{sorted(cutoffs)}; expected one pair of cutoffs per file."
        )

    # d0res is computed from a residue count that falls back to the first
    # residue of the whole model when the interface is empty, so it stays
    # plausible-looking at zero contacts. Only the counts are honest, and both
    # directions must have contacts for the min to mean anything.
    has_interface = all(
        r.values["n0res"] > 0 and r.values["nres1"] > 0 and r.values["nres2"] > 0
        for r in asym
    )

    v = forward.values
    return IpsaeScores(
        model=forward.model,
        binder_chain=binder_chain,
        target_chain=target_chain,
        ipsae_min=min(f_ipsae, r_ipsae),
        ipsae_max=file_max,
        ipsae_binder_to_target=f_ipsae,
        ipsae_target_to_binder=r_ipsae,
        ipsae_d0chn=v["ipsae_d0chn"],
        ipsae_d0dom=v["ipsae_d0dom"],
        iptm_af=v["iptm_af"],
        iptm_d0chn=v["iptm_d0chn"],
        pdockq=v["pdockq"],
        pdockq2=v["pdockq2"],
        lis=v["lis"],
        n0res=v["n0res"],
        n0chn=v["n0chn"],
        n0dom=v["n0dom"],
        d0res=v["d0res"],
        d0chn=v["d0chn"],
        d0dom=v["d0dom"],
        nres1=v["nres1"],
        nres2=v["nres2"],
        dist1=v["dist1"],
        dist2=v["dist2"],
        pae_cutoff=forward.pae_cutoff,
        dist_cutoff=forward.dist_cutoff,
        has_interface=has_interface,
    )


def parse_all_pairs(path: Path) -> dict[tuple[str, str], IpsaeScores]:
    """Parse every chain pair, keyed by BOTH orientations.

    `(A, B)` and `(B, A)` are both present and share `ipsae_min`; they differ in
    which chain is treated as the binder, so the direction-dependent columns
    follow the key. Callers that only want one record per physical interface
    should filter on the key order they care about.
    """
    path = Path(path)
    groups = _group(_read_rows(path))
    out: dict[tuple[str, str], IpsaeScores] = {}
    for (a, b) in groups:
        out[(a, b)] = _scores_from_group(groups[(a, b)], a, b, path)
        if a != b:
            out[(b, a)] = _scores_from_group(groups[(a, b)], b, a, path)
    return out


def parse_ipsae_txt(path: Path, binder_chain: str, target_chain: str) -> IpsaeScores:
    """Parse one ordered chain pair out of an ipsae.py chain-pair .txt."""
    path = Path(path)
    scores = parse_all_pairs(path)
    key = (binder_chain, target_chain)
    if key not in scores:
        present = sorted(f"{a}/{b}" for a, b in scores)
        raise IpsaeParseError(
            f"{path}: no scores for binder chain {binder_chain!r} vs target "
            f"chain {target_chain!r}. Chain pairs present: "
            f"{', '.join(present) if present else '(none)'}. Chain labels come "
            f"from auth_asym_id in the structure, so check the staged .cif."
        )
    return scores[key]


# Substrings that ipsae.py reacts to anywhere in a path. Both of its path
# tests are plain, dot-less substring checks, so neither a leading dot nor a
# path-component boundary is required to trigger them:
#
#   * sibling discovery is `pae_path.replace("pae", "plddt")` over the WHOLE
#     path, so a second 'pae' anywhere is rewritten too;
#   * format selection substring-matches the paths rather than sniffing
#     content, and docs/TOOL_FACTS.md calls out a directory named
#     `.../pdb_out/` -- no dot -- as enough to mis-trigger it.
#
# So these must be matched WITHOUT a leading dot, and against the stem as well
# as the directory: the stem is substituted into `pae_<stem>.npz`, so a stem
# like 'myjson1' puts 'json' into the pae path and flips the reader to AF3.
_FORBIDDEN_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    (
        "pae",
        "ipsae.py finds its sibling files with path.replace('pae', 'plddt') "
        "over the whole path, so that occurrence would be rewritten too and "
        "the lookup would point at a file that does not exist",
    ),
    (
        "pdb",
        "ipsae.py picks its input format by substring-matching the paths, so "
        "this makes it read the prediction as AlphaFold2 instead of Boltz",
    ),
    (
        "json",
        "ipsae.py picks its input format by substring-matching the paths, so "
        "this makes it read the prediction as AlphaFold2/3 instead of Boltz",
    ),
)


def _reject_mangling_substrings(label: str, text: str) -> None:
    """Reject any string ipsae.py's path heuristics would react to.

    Applied to both the stem and the output directory, because both end up
    inside the four paths ipsae.py is handed.
    """
    # Case-sensitive on purpose: ipsae.py's own tests are, so 'PAE' or a
    # '/Users/.../PDB/' in a path is harmless and rejecting it would be a
    # false alarm.
    for substring, reason in _FORBIDDEN_SUBSTRINGS:
        if substring in text:
            raise IpsaeStagingError(
                f"{label} contains the substring {substring!r}: {text!r}. "
                f"{reason}. Stage into a directory and stem containing none of "
                f"{[s for s, _ in _FORBIDDEN_SUBSTRINGS]} (matched without a "
                f"leading dot)."
            )


def _as_array(
    source: Path | np.ndarray, key: str, label: str
) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return np.asarray(source)
    path = Path(source)
    if not path.exists():
        raise IpsaeStagingError(f"{label} not found: {path}")
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):  # a bare .npy
        return loaded
    if key not in loaded:
        raise IpsaeStagingError(
            f"{label} {path} has no {key!r} array; keys present: "
            f"{sorted(loaded.files)}. ipsae.py reads np.load(...)[{key!r}]."
        )
    return np.asarray(loaded[key])


def stage_boltz_for_ipsae(
    structure: Path | str,
    pae: Path | str | np.ndarray,
    plddt: Path | str | np.ndarray,
    confidence_json: Path | str | Mapping[str, Any],
    stem: str,
    outdir: Path | str,
) -> Path:
    """Lay Boltz output out so ipsae.py's sibling discovery resolves.

    Writes exactly `<stem>.cif`, `pae_<stem>.npz`, `plddt_<stem>.npz` and
    `confidence_<stem>.json` into `outdir` and returns the staged structure
    path. Arrays may be given as in-memory arrays or as .npz/.npy paths.
    """
    outdir = Path(outdir).resolve()
    structure = Path(structure)

    if not stem:
        raise IpsaeStagingError("stem must be a non-empty string")
    if stem != Path(stem).name or any(c.isspace() for c in stem):
        raise IpsaeStagingError(
            f"stem {stem!r} must be a bare filename component with no path "
            f"separators or whitespace; it is substituted into four filenames."
        )
    _reject_mangling_substrings("stem", stem)
    _reject_mangling_substrings("output directory", str(outdir))

    if not structure.exists():
        raise IpsaeStagingError(f"structure not found: {structure}")
    if structure.suffix.lower() not in (".cif", ".mmcif"):
        raise IpsaeStagingError(
            f"structure {structure} must be mmCIF; the Boltz code path in "
            f"ipsae.py is selected by a '.cif' substring in the path."
        )

    pae_arr = _as_array(pae, "pae", "pae array")
    plddt_arr = _as_array(plddt, "plddt", "plddt array")

    if pae_arr.ndim != 2 or pae_arr.shape[0] != pae_arr.shape[1]:
        raise IpsaeStagingError(
            f"pae array must be a square token x token matrix, got shape "
            f"{pae_arr.shape}. BoltzGen's fold_out_npz interaction_pae is a "
            f"SCALAR, not a matrix -- use the esmfold2_scores PAE instead."
        )
    if plddt_arr.ndim != 1:
        raise IpsaeStagingError(
            f"plddt array must be one value per token, got shape {plddt_arr.shape}"
        )
    if plddt_arr.shape[0] != pae_arr.shape[0]:
        raise IpsaeStagingError(
            f"plddt has {plddt_arr.shape[0]} tokens but pae is "
            f"{pae_arr.shape[0]}x{pae_arr.shape[1]}; they must describe the "
            f"same model."
        )
    finite = plddt_arr[np.isfinite(plddt_arr)]
    if finite.size and float(finite.max()) > 1.0:
        raise IpsaeStagingError(
            f"plddt max is {float(finite.max()):.3f}, but ipsae.py rescales "
            f"pLDDT by 100 for Boltz input and pDockQ is calibrated on 0-100. "
            f"Pass Boltz pLDDT on its native 0-1 scale (divide by 100)."
        )

    if isinstance(confidence_json, Mapping):
        confidence: dict[str, Any] = dict(confidence_json)
    else:
        conf_path = Path(confidence_json)
        if not conf_path.exists():
            raise IpsaeStagingError(f"confidence json not found: {conf_path}")
        confidence = json.loads(conf_path.read_text())
    if not isinstance(confidence, dict) or "pair_chains_iptm" not in confidence:
        keys = sorted(confidence) if isinstance(confidence, dict) else []
        raise IpsaeStagingError(
            f"confidence json has no 'pair_chains_iptm' key; keys present: "
            f"{keys}. ipsae.py's guard for this is overwritten by an "
            f"unconditional read one line later, so it dies with a bare "
            f"KeyError instead of a message."
        )

    outdir.mkdir(parents=True, exist_ok=True)
    staged_structure = outdir / f"{stem}.cif"
    if structure.resolve() != staged_structure:
        shutil.copyfile(structure, staged_structure)
    np.savez(outdir / f"pae_{stem}.npz", pae=pae_arr)
    np.savez(outdir / f"plddt_{stem}.npz", plddt=plddt_arr)
    (outdir / f"confidence_{stem}.json").write_text(json.dumps(confidence, indent=2))
    return staged_structure


# Everything stage_boltz_for_ipsae needs, in one file, so a prediction can be
# re-scored at a different cutoff without re-folding on a GPU. The confidence
# JSON travels as a 0-d unicode array rather than a pickled object so the
# bundle can be loaded with allow_pickle=False.
PREDICTION_BUNDLE_KEYS = ("pae", "plddt", "confidence_json")


def write_prediction_bundle(
    pae: np.ndarray,
    plddt: np.ndarray,
    confidence_json: Mapping[str, Any],
) -> bytes:
    """Pack one prediction's error matrix, pLDDT and confidence into an .npz.

    The ipSAE of a prediction is a function of these three things and the two
    cutoffs. Boltz regenerates them only by re-folding on a GPU, so throwing
    them away (as this pipeline used to) makes every later question about a
    cutoff cost a re-fold. Keeping them makes it cost a CPU second.
    """
    pae = np.asarray(pae)
    plddt = np.asarray(plddt)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        pae=pae,
        plddt=plddt,
        confidence_json=np.array(json.dumps(dict(confidence_json))),
    )
    return buf.getvalue()


def read_prediction_bundle(
    source: Path | str | bytes,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Unpack a bundle written by `write_prediction_bundle`."""
    handle: Any = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    if isinstance(handle, Path) and not handle.exists():
        raise IpsaeStagingError(f"prediction bundle not found: {handle}")
    with np.load(handle, allow_pickle=False) as z:
        missing = [k for k in PREDICTION_BUNDLE_KEYS if k not in z]
        if missing:
            raise IpsaeStagingError(
                f"prediction bundle {source if not isinstance(source, bytes) else '<bytes>'} "
                f"is missing {missing}; keys present: {sorted(z.files)}"
            )
        pae = np.asarray(z["pae"])
        plddt = np.asarray(z["plddt"])
        confidence = json.loads(str(z["confidence_json"]))
    if not isinstance(confidence, dict):
        raise IpsaeStagingError(
            f"prediction bundle confidence_json decoded to "
            f"{type(confidence).__name__}, expected an object"
        )
    return pae, plddt, confidence


def expected_ipsae_txt(
    structure: Path | str, pae_cutoff: float = 10.0, dist_cutoff: float = 10.0
) -> Path:
    """Where ipsae.py will write the chain-pair table for this invocation.

    Output lands next to the STRUCTURE, not the pae file. ipsae.py parses the
    cutoffs with float(), then truncates them with int() and zero-pads to two
    digits for this filename (v4 `ipsae.py:58-63`).
    """
    structure = Path(structure)
    return structure.parent / (
        f"{structure.stem}_{_cutoff_token(pae_cutoff, 'pae_cutoff')}"
        f"_{_cutoff_token(dist_cutoff, 'dist_cutoff')}.txt"
    )


def _cutoff_token(value: float, label: str) -> str:
    if float(value) != int(value):
        raise IpsaeStagingError(
            f"{label}={value} is not an integer. ipsae.py parses its cutoffs "
            f"with float() -- so a fractional cutoff really does change the "
            f"score -- but truncates them with int() when it bakes them into "
            f"the output filename, zero-padded to two digits. So 15.5 would "
            f"score differently from 15 while writing the same _15_ filename, "
            f"and the two runs would be indistinguishable afterwards. Pass a "
            f"whole number."
        )
    ivalue = int(value)
    if not 0 <= ivalue <= 99:
        raise IpsaeStagingError(
            f"{label}={value} does not fit the two-digit field ipsae.py uses "
            f"in the output filename (00-99)."
        )
    return f"{ivalue:02d}"


def run_ipsae(
    ipsae_py: Path | str,
    pae_npz: Path | str,
    structure: Path | str,
    pae_cutoff: float = 10.0,
    dist_cutoff: float = 10.0,
    python: str | None = None,
) -> Path:
    """Run ipsae.py and return the chain-pair .txt, verified by parsing it.

    ipsae.py takes four positional arguments off raw `sys.argv`, exits 0 and
    prints nothing even when it produced nothing useful, so the exit code is
    worthless as a success signal. Note that `dist_cutoff` does not affect
    ipSAE at all -- it only touches the dist1/dist2 columns and the filename.
    """
    ipsae_py = Path(ipsae_py)
    pae_npz = Path(pae_npz)
    structure = Path(structure)

    if not ipsae_py.exists():
        raise IpsaeRunError(f"ipsae.py not found: {ipsae_py}")
    if not pae_npz.exists():
        raise IpsaeRunError(f"pae npz not found: {pae_npz}")
    if not structure.exists():
        raise IpsaeRunError(f"structure not found: {structure}")

    pae_token = _cutoff_token(pae_cutoff, "pae_cutoff")
    dist_token = _cutoff_token(dist_cutoff, "dist_cutoff")
    expected = expected_ipsae_txt(structure, pae_cutoff, dist_cutoff)

    # ipsae.py exits 0 and prints nothing on failure, so the ONLY success
    # signal available is that the output file appeared. That signal is a lie
    # if the file was already there: the three output names are a pure function
    # of the structure stem and the two cutoffs, so an earlier run -- or an
    # earlier *failed* run over a different pae matrix -- leaves a file this
    # invocation would happily parse and report as its own result. ipsae.py
    # overwrites all three on success, so clearing them first costs nothing and
    # turns a silent failure back into a loud one.
    for stale in (
        expected,
        expected.with_name(f"{expected.stem}_byres.txt"),
        expected.with_suffix(".pml"),
    ):
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise IpsaeRunError(
                f"cannot remove the stale ipsae.py output {stale}: {exc}. "
                f"ipsae.py signals failure only by not writing its output, so "
                f"a leftover file here cannot be told apart from a fresh one."
            ) from exc

    cmd = [
        python or sys.executable,
        str(ipsae_py),
        str(pae_npz),
        str(structure),
        # Passed as ints, not because ipsae.py requires it -- it parses both
        # with float() (v4 `ipsae.py:58-59`), so "10.0" is accepted -- but
        # because it then int()-truncates them into its output filename
        # (`:60-63`). An integer string is therefore the only form whose
        # filename is unambiguous, which is what expected_ipsae_txt has to
        # predict exactly. _cutoff_token has already rejected fractions.
        str(int(pae_cutoff)),
        str(int(dist_cutoff)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    if not expected.exists():
        raise IpsaeRunError(
            f"ipsae.py did not write {expected.name} (exit {proc.returncode}, "
            f"which it returns even on failure).\n"
            f"  command: {' '.join(cmd)}\n"
            f"  expected: {expected}\n"
            f"  present next to the structure: "
            f"{sorted(p.name for p in structure.parent.iterdir())}\n"
            f"  stdout: {proc.stdout.strip() or '(empty)'}\n"
            f"  stderr: {proc.stderr.strip() or '(empty)'}"
        )

    try:
        parse_all_pairs(expected)
    except IpsaeParseError as exc:
        raise IpsaeRunError(
            f"ipsae.py wrote {expected} but it does not parse: {exc}\n"
            f"  command: {' '.join(cmd)} (cutoffs {pae_token}/{dist_token})\n"
            f"  stderr: {proc.stderr.strip() or '(empty)'}"
        ) from exc
    return expected
