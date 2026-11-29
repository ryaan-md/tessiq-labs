"""Fetch a target/reference structure by PDB identifier.

Network access lives here and only here -- nothing else in the pipeline
touches the network, and tests must not either (fixtures under targets/ or
tests/ instead). `files.rcsb.org` times out from this environment (see
targets/structures/4zqk_reference_complex.cif's provenance in README.md), so
everything here goes through the EBI/PDBe mirror instead.

A fetched file is untrusted until it has been parsed as a structure: a
truncated download or an HTML error page must never reach the cache, and
must never reach `targets/structures/` as something downstream trusts.

    fetch_structure("4zqk")                       -> targets/raw/4zqk.cif
    extract_chain(path, "A", out_path)             -> single-chain copy

`extract_chain` exists because a campaign's `target.structure` must be the
target in isolation. `validate_target.py` computes solvent accessibility on
the whole structure in the file, on purpose (so burial by a permanent
oligomer partner is caught) -- but that means a *known binding partner*,
if left in the file, physically occupies the interface and makes exactly the
hotspots we want (because they are its real footprint) read as buried or
drop out of SASA entirely. A reference complex is for finding contacts, not
for being the campaign target.
"""

from __future__ import annotations

import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser, Select

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_CACHE_DIR = REPO_ROOT / "targets" / "raw"

PDBE_URL_TEMPLATE = "https://www.ebi.ac.uk/pdbe/entry-files/download/{id}.cif"
FETCH_TIMEOUT_S = 30.0

_ID_RE = re.compile(r"^[0-9a-zA-Z]{4}$")  # PDB accession code shape


class FetchError(Exception):
    """Raised for anything that stops a usable structure file being produced."""


def _normalize_id(pdb_id: str) -> str:
    pdb_id = pdb_id.strip().lower()
    if not _ID_RE.match(pdb_id):
        raise FetchError(
            f"{pdb_id!r} does not look like a PDB identifier (expected 4 "
            f"alphanumeric characters, e.g. '4zqk')"
        )
    return pdb_id


def _load_structure(path: Path):
    suffix = path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in (".cif", ".mmcif") else PDBParser(QUIET=True)
    return parser.get_structure("fetched", str(path))


def validate_structure_file(path: Path):
    """Parse path and raise FetchError with a clear message if it is not a
    usable structure. This is the untrusted-input gate: every byte that
    reaches here came from the network (or could have), so nothing past
    this point may assume the file is well-formed.
    """
    try:
        structure = _load_structure(path)
    except Exception as e:
        raise FetchError(f"{path} does not parse as a structure: {e}") from None
    model = next(iter(structure), None)
    if model is None:
        raise FetchError(f"{path} parsed but contains no models")
    if next(iter(model), None) is None:
        raise FetchError(f"{path} parsed but contains no chains")
    return structure


def _download(url: str, dest: Path, timeout: float = FETCH_TIMEOUT_S) -> None:
    """Download url to dest. The only function in the pipeline that touches
    the network; tests monkeypatch this instead of hitting it for real.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            dest.write_bytes(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(f"could not fetch {url}: {e}") from None


def fetch_structure(pdb_id: str, cache_dir: Path | None = None, force: bool = False) -> Path:
    """Fetch `pdb_id` from the PDBe mirror, cache it, and return the local path.

    Returns a path to a file already confirmed to parse as a structure.
    A cached file is re-validated but never re-downloaded unless `force` is
    set, so a cache directory populated by something else is not blindly
    trusted either.
    """
    pdb_id = _normalize_id(pdb_id)
    cache_dir = Path(cache_dir) if cache_dir is not None else RAW_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{pdb_id}.cif"

    if dest.exists() and not force:
        validate_structure_file(dest)
        return dest

    url = PDBE_URL_TEMPLATE.format(id=pdb_id)
    # Suffix must stay ".cif": _load_structure picks a parser by file
    # extension, and a ".tmp" file would be mis-parsed as PDB before it is
    # even validated.
    fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=f".{pdb_id}.", suffix=".cif")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        _download(url, tmp_path)
        validate_structure_file(tmp_path)  # before it ever becomes <id>.cif
    except FetchError:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(dest)  # atomic on the same filesystem
    return dest


class _OnlyChain(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain) -> bool:
        return chain.id == self.chain_id


def extract_chain(structure_path: Path, chain_id: str, out_path: Path) -> Path:
    """Write a copy of `structure_path` containing only `chain_id`.

    Used to turn a co-crystal complex into the isolated structure a
    campaign's `target.structure` needs -- see the module docstring for why
    leaving the partner chain in would corrupt the burial check.
    """
    structure = _load_structure(Path(structure_path))
    model = next(iter(structure))
    available = [c.id for c in model]
    if chain_id not in available:
        raise FetchError(
            f"chain {chain_id!r} not in {structure_path}; available chains: {available}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    io_ = MMCIFIO()
    io_.set_structure(structure)
    io_.save(str(out_path), _OnlyChain(chain_id))
    validate_structure_file(out_path)
    return out_path
