"""Tests for pipeline/fetch_structure.py.

No network access: `fetch_structure._download` (the one function that
touches the network) is monkeypatched everywhere here. Valid-content cases
reuse the real, committed `targets/structures/4zqk_reference_complex.cif`
fixture; invalid-content cases write deliberately broken bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import fetch_structure as fs  # noqa: E402

REAL_CIF = REPO_ROOT / "targets" / "structures" / "4zqk_reference_complex.cif"
REAL_CIF_BYTES = REAL_CIF.read_bytes()


def _writes(content: bytes):
    def _fake_download(url, dest, timeout=fs.FETCH_TIMEOUT_S):
        Path(dest).write_bytes(content)

    return _fake_download


def _raises(message="simulated network failure"):
    def _fake_download(url, dest, timeout=fs.FETCH_TIMEOUT_S):
        raise fs.FetchError(message)

    return _fake_download


# --------------------------------------------------------------------------
# identifier validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_id", ["", "abc", "abcde", "4zq!", "4 zq", "4zqk.cif"])
def test_bad_identifier_rejected(bad_id, tmp_path):
    with pytest.raises(fs.FetchError):
        fs.fetch_structure(bad_id, cache_dir=tmp_path)


def test_identifier_is_case_and_whitespace_insensitive(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "_download", _writes(REAL_CIF_BYTES))
    path = fs.fetch_structure(" 4ZQK ", cache_dir=tmp_path)
    assert path == tmp_path / "4zqk.cif"


# --------------------------------------------------------------------------
# fetch + cache
# --------------------------------------------------------------------------


def test_fetch_downloads_and_caches(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(fs, "_download", lambda *a, **k: (calls.append(1), _writes(REAL_CIF_BYTES)(*a, **k)))
    path = fs.fetch_structure("4zqk", cache_dir=tmp_path)
    assert path.exists()
    assert path == tmp_path / "4zqk.cif"
    assert len(calls) == 1
    fs.validate_structure_file(path)  # does not raise


def test_cache_hit_never_calls_download(tmp_path, monkeypatch):
    dest = tmp_path / "4zqk.cif"
    dest.write_bytes(REAL_CIF_BYTES)

    def _must_not_be_called(*a, **k):
        raise AssertionError("fetch_structure re-downloaded a valid cached file")

    monkeypatch.setattr(fs, "_download", _must_not_be_called)
    path = fs.fetch_structure("4zqk", cache_dir=tmp_path)
    assert path == dest


def test_force_redownloads_even_when_cached(tmp_path, monkeypatch):
    dest = tmp_path / "4zqk.cif"
    dest.write_bytes(REAL_CIF_BYTES)
    calls = []
    monkeypatch.setattr(fs, "_download", lambda *a, **k: (calls.append(1), _writes(REAL_CIF_BYTES)(*a, **k)))
    fs.fetch_structure("4zqk", cache_dir=tmp_path, force=True)
    assert len(calls) == 1


# --------------------------------------------------------------------------
# failure paths: untrusted input must never reach the cache
# --------------------------------------------------------------------------


def test_corrupt_download_is_rejected_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "_download", _writes(b"<html>404 Not Found</html>"))
    with pytest.raises(fs.FetchError):
        fs.fetch_structure("4zqk", cache_dir=tmp_path)
    assert not (tmp_path / "4zqk.cif").exists()
    assert list(tmp_path.glob(".*")) == []  # no half-written leftovers


def test_empty_download_is_rejected_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "_download", _writes(b""))
    with pytest.raises(fs.FetchError):
        fs.fetch_structure("4zqk", cache_dir=tmp_path)
    assert not (tmp_path / "4zqk.cif").exists()


def test_network_error_is_a_clear_fetch_error(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "_download", _raises("could not fetch: timed out"))
    with pytest.raises(fs.FetchError, match="timed out"):
        fs.fetch_structure("4zqk", cache_dir=tmp_path)
    assert not (tmp_path / "4zqk.cif").exists()


def test_corrupted_cache_entry_is_caught_on_reuse(tmp_path):
    """A cache dir is not blindly trusted either: a tampered/corrupt entry
    must fail loudly on the next fetch, not silently pass through.
    """
    dest = tmp_path / "4zqk.cif"
    dest.write_bytes(b"not a structure")
    with pytest.raises(fs.FetchError):
        fs.fetch_structure("4zqk", cache_dir=tmp_path)


# --------------------------------------------------------------------------
# validate_structure_file
# --------------------------------------------------------------------------


def test_validate_structure_file_accepts_real_fixture():
    fs.validate_structure_file(REAL_CIF)


def test_validate_structure_file_rejects_garbage(tmp_path):
    bad = tmp_path / "garbage.cif"
    bad.write_text("this is not a structure file")
    with pytest.raises(fs.FetchError):
        fs.validate_structure_file(bad)


def test_validate_structure_file_rejects_empty(tmp_path):
    bad = tmp_path / "empty.cif"
    bad.write_bytes(b"")
    with pytest.raises(fs.FetchError):
        fs.validate_structure_file(bad)


# --------------------------------------------------------------------------
# extract_chain
# --------------------------------------------------------------------------


def test_extract_chain_keeps_only_requested_chain(tmp_path):
    out = tmp_path / "4zqk_A.cif"
    result = fs.extract_chain(REAL_CIF, "A", out)
    assert result == out
    structure = fs.validate_structure_file(out)
    model = next(iter(structure))
    assert [c.id for c in model] == ["A"]


def test_extract_chain_preserves_residue_count(tmp_path):
    from Bio.PDB import MMCIFParser

    full = MMCIFParser(QUIET=True).get_structure("full", str(REAL_CIF))
    full_model = next(iter(full))
    expected = sum(1 for _ in full_model["A"])

    out = tmp_path / "4zqk_A.cif"
    fs.extract_chain(REAL_CIF, "A", out)
    extracted = MMCIFParser(QUIET=True).get_structure("extracted", str(out))
    extracted_model = next(iter(extracted))
    assert sum(1 for _ in extracted_model["A"]) == expected


def test_extract_chain_removes_the_partner_chain_atoms(tmp_path):
    """This is the whole point: the partner must not leak into the file
    SASA/burial checks run on (see module docstring).
    """
    from Bio.PDB import MMCIFParser

    out = tmp_path / "4zqk_A.cif"
    fs.extract_chain(REAL_CIF, "A", out)
    structure = MMCIFParser(QUIET=True).get_structure("x", str(out))
    model = next(iter(structure))
    assert "B" not in [c.id for c in model]


def test_extract_chain_unknown_chain_raises(tmp_path):
    with pytest.raises(fs.FetchError, match="Z"):
        fs.extract_chain(REAL_CIF, "Z", tmp_path / "out.cif")
