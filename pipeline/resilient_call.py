"""Make a GPU dispatch survive a local network interruption.

Incident this closes: on 2026-11-28 a transient local DNS/network failure
dropped three concurrent `modal run` client connections at once. Without
`--detach`, Modal's client told the remote containers to stop too, losing
real in-progress GPU work (about ten minutes of miniprotein folding,
fourteen of nanobody, and one BoltzGen/Mosaic batch that had already
finished on the GPU but never made it back to the local process to be
persisted). `--detach` stops the *remote container* from being killed on
disconnect, but the *local* orchestration code (the one that writes
artifacts and appends `candidates.jsonl`) still runs on the local machine
and is lost just the same if that process dies while waiting -- a run that
survives on Modal's side but whose result nothing ever collects is not
actually an improvement.

The fix: spawn the remote call instead of blocking on it directly, write
its Modal-assigned call id to disk *before* waiting, then wait. If the wait
is interrupted, the call id file is still there, and `resume_call` can
later reconnect and fetch the same result -- the already-finished GPU work
is not re-paid for, nor silently lost.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal


def spawn_and_wait(fn: modal.Function, call_id_path: str | Path, /, **kwargs: Any) -> Any:
    """Spawn `fn(**kwargs)` remotely, persist its call id, then block for the result.

    On success the call id file is removed. If this process dies before
    returning -- the exact failure mode of the 2026-11-28 incident -- the
    file is left in place, and a later `resume_call(call_id_path)` recovers
    the result without rerunning the GPU work.
    """
    path = Path(call_id_path)
    call = fn.spawn(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(call.object_id)
    print(f"  dispatched (call id {call.object_id}, saved to {path})")
    result = call.get()
    path.unlink(missing_ok=True)
    return result


def resume_call(call_id_path: str | Path) -> Any:
    """Recover a call a local crash left pending after `spawn_and_wait`.

    Blocks until the remote call finishes (it may already have), then
    returns its result exactly as the original `spawn_and_wait` would have.
    Raises `FileNotFoundError` if there is nothing recorded at that path.
    """
    path = Path(call_id_path)
    if not path.exists():
        raise FileNotFoundError(f"no pending call recorded at {path}; nothing to resume")
    call_id = path.read_text().strip()
    if not call_id:
        raise FileNotFoundError(f"{path} is empty; nothing to resume")
    call = modal.FunctionCall.from_id(call_id)
    result = call.get()
    path.unlink(missing_ok=True)
    return result


def pending_calls(root: str | Path) -> list[Path]:
    """List saved call-id files under `root` (one per dispatch still owed a result)."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(root.glob("*.call_id"))
