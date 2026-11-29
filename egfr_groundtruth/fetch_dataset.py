#!/usr/bin/env python3
"""Fetch the Adaptyv EGFR round-2 competition results from GitHub.

Network access lives here and only here in this benchmark module, mirroring
pipeline/fetch_structure.py's own convention: tests must not exercise this
file, and nothing else in egfr_groundtruth/ touches the network.

Source: https://github.com/adaptyvbio/egfr_competition_2 -- 1,131 designs
submitted across all competitors, 400 synthesised and assayed by Adaptyv
Bio, the rest never made. Pinned to one commit so re-fetching is
reproducible even if the upstream repo changes or disappears; `--sha` can
override the pin to pull a newer snapshot deliberately. Data is licensed
ODbL (see the fetched LICENSE.md); code in that repo is Apache-2.0. ODbL
requires attribution -- see egfr_groundtruth/data/PROVENANCE.md.

Every downloaded file is validated before it is trusted: a truncated
download or an HTML error page (GitHub's 404/rate-limit response is HTML,
not CSV) must never reach data/raw/ as something build_dataset.py trusts.

    egfr_groundtruth/fetch_dataset.py [--out-dir egfr_groundtruth/data/raw]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

GITHUB_REPO = "adaptyvbio/egfr_competition_2"
# HEAD of the repo as of 2026-11-28, the day this benchmark was built.
PINNED_SHA = "7076113f1a68873ff9ebdbef5a7369b90f4d920f"
RAW_URL_TEMPLATE = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
FETCH_TIMEOUT_S = 30.0

# path (relative to repo root) -> expected CSV header columns, for files we
# parse as CSV. None means "fetch and store, but don't check a header"
# (the two plain-text docs).
FILES: dict[str, list[str] | None] = {
    "results/result_summary.csv": [
        "username", "name", "kd", "binding_strength", "binding", "expression",
        "sequence", "dna", "pae_interaction", "esm_pll", "iptm", "plddt",
        "similarity_check", "design_models",
    ],
    "results/replicate_summary.csv": [
        "name", "replicate", "kd", "kon", "koff", "binding_strength",
        "binding", "expression",
    ],
    # Used only to independently recover and cross-validate the fixed EGFR
    # target sequence (see build_dataset.py::recover_target_sequence) -- every
    # one of the 400 synthesised designs' AF2 full_sequence is its own binder
    # sequence followed by this one shared suffix. Not committed (large,
    # mostly unrelated DE-STRESS columns); re-fetch to re-verify.
    "results/destress_binder_with_egfr.csv": [
        "design_name", "file_name", "full_sequence",
    ],
    "README.md": None,
    "LICENSE.md": None,
}


class FetchError(Exception):
    """Raised for anything that stops a usable file being produced."""


def _download(url: str, timeout: float = FETCH_TIMEOUT_S) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(f"could not fetch {url}: {e}") from None


def _validate_csv(data: bytes, path: str, expected_header: list[str]) -> None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise FetchError(f"{path}: not valid UTF-8 text: {e}") from None
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise FetchError(f"{path}: empty file, no header row") from None
    missing = [c for c in expected_header if c not in header]
    if missing:
        raise FetchError(
            f"{path}: missing expected column(s) {missing}; got header {header}. "
            f"Upstream likely changed shape -- do not build the dataset on this."
        )
    n_rows = sum(1 for _ in reader)
    if n_rows == 0:
        raise FetchError(f"{path}: header only, no data rows")


def fetch_file(
    path: str,
    expected_header: list[str] | None,
    out_dir: Path,
    sha: str = PINNED_SHA,
    force: bool = False,
) -> Path:
    """Fetch one file at `path` (relative to the repo root) and validate it.

    Caches to `out_dir / Path(path).name`; re-validates a cached file but
    does not re-download it unless `force` is set.
    """
    dest = out_dir / Path(path).name
    if dest.exists() and not force:
        data = dest.read_bytes()
        if expected_header is not None:
            _validate_csv(data, path, expected_header)
        return dest

    url = RAW_URL_TEMPLATE.format(repo=GITHUB_REPO, sha=sha, path=path)
    data = _download(url)
    if expected_header is not None:
        _validate_csv(data, path, expected_header)
    elif not data.strip():
        raise FetchError(f"{path}: downloaded file is empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{dest.name}.")
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    import os

    os.close(fd)
    tmp_path.replace(dest)  # atomic on the same filesystem
    return dest


def fetch_all(out_dir: Path, sha: str = PINNED_SHA, force: bool = False) -> dict:
    """Fetch every file in FILES and write/return a provenance manifest."""
    fetched: dict[str, dict] = {}
    for path, expected_header in FILES.items():
        local = fetch_file(path, expected_header, out_dir, sha=sha, force=force)
        data = local.read_bytes()
        fetched[path] = {
            "url": RAW_URL_TEMPLATE.format(repo=GITHUB_REPO, sha=sha, path=path),
            "local_path": str(local.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(data).hexdigest(),
            "n_bytes": len(data),
        }
    manifest = {
        "repo": GITHUB_REPO,
        "repo_url": f"https://github.com/{GITHUB_REPO}",
        "commit": sha,
        "license": "data: ODbL (https://opendatacommons.org/licenses/odbl/); code: Apache-2.0",
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": fetched,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "egfr_groundtruth" / "data" / "raw"
    )
    ap.add_argument("--sha", default=PINNED_SHA, help="commit to fetch (default: pinned)")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()

    try:
        manifest = fetch_all(args.out_dir, sha=args.sha, force=args.force)
    except FetchError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    for path, info in manifest["files"].items():
        print(f"[OK] {path} -> {info['local_path']} ({info['n_bytes']} bytes)")
    print(f"[OK] manifest: {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
