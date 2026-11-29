"""Tests for pipeline/resilient_call.py.

Regression coverage for the 2026-11-28 incident: a local network drop took
three concurrent `modal run` clients down at once, and without `--detach`
Modal killed the remote containers too. `--detach` alone only protects the
remote side; these tests cover the other half -- that a local crash between
dispatching and receiving the result does not lose a finished GPU call.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from resilient_call import pending_calls, resume_call, spawn_and_wait  # noqa: E402


class _FakeCall:
    def __init__(self, object_id: str, result):
        self.object_id = object_id
        self._result = result

    def get(self, timeout=None, *, index=0):
        return self._result


class _FakeFn:
    """Stands in for a modal.Function without needing a hydrated app."""

    def __init__(self, result, call_id: str = "fc-fake-123"):
        self._result = result
        self._call_id = call_id
        self.spawn_calls: list[dict] = []

    def spawn(self, **kwargs):
        self.spawn_calls.append(kwargs)
        return _FakeCall(self._call_id, self._result)


def test_spawn_and_wait_returns_the_result_and_cleans_up(tmp_path: Path) -> None:
    fn = _FakeFn(result={"ok": True})
    call_id_path = tmp_path / "pending" / "miniprotein.call_id"

    result = spawn_and_wait(fn, call_id_path, spec_yaml="x", budget=5)

    assert result == {"ok": True}
    assert fn.spawn_calls == [{"spec_yaml": "x", "budget": 5}]
    assert not call_id_path.exists()  # cleaned up on success


def test_spawn_and_wait_writes_the_call_id_before_blocking(tmp_path: Path, monkeypatch) -> None:
    """The file must exist *before* get() is called, since that's the whole
    point: if the process dies while get() is blocking, the id must already
    be on disk for resume_call to find."""
    call_id_path = tmp_path / "x.call_id"
    seen_during_get = {}

    class _CallCheckingDuringGet(_FakeCall):
        def get(self, timeout=None, *, index=0):
            seen_during_get["exists"] = call_id_path.exists()
            seen_during_get["content"] = call_id_path.read_text()
            return self._result

    class _Fn(_FakeFn):
        def spawn(self, **kwargs):
            return _CallCheckingDuringGet("fc-999", self._result)

    spawn_and_wait(_Fn(result="done"), call_id_path)
    assert seen_during_get["exists"] is True
    assert seen_during_get["content"] == "fc-999"


def test_resume_call_raises_when_nothing_pending(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        resume_call(tmp_path / "missing.call_id")


def test_resume_call_raises_on_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.call_id"
    path.write_text("")
    with pytest.raises(FileNotFoundError, match="empty"):
        resume_call(path)


def test_resume_call_fetches_and_cleans_up(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "saved.call_id"
    path.write_text("fc-abc-123\n")

    seen_ids = []

    class _FakeFunctionCall:
        @classmethod
        def from_id(cls, function_call_id):
            seen_ids.append(function_call_id)
            return _FakeCall(function_call_id, result="recovered")

    import resilient_call

    monkeypatch.setattr(resilient_call.modal, "FunctionCall", _FakeFunctionCall)

    result = resume_call(path)

    assert result == "recovered"
    assert seen_ids == ["fc-abc-123"]
    assert not path.exists()


def test_pending_calls_lists_saved_ids_sorted(tmp_path: Path) -> None:
    (tmp_path / "nanobody.call_id").write_text("a")
    (tmp_path / "miniprotein.call_id").write_text("b")
    (tmp_path / "not_a_call_id.txt").write_text("c")

    found = pending_calls(tmp_path)
    assert [p.name for p in found] == ["miniprotein.call_id", "nanobody.call_id"]


def test_pending_calls_empty_when_dir_missing(tmp_path: Path) -> None:
    assert pending_calls(tmp_path / "nope") == []
