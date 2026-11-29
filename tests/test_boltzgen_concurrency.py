"""Tests for the BoltzGen dispatch layer: sharding, concurrency, detachment.

Everything here runs on macOS with no GPU, no Modal account and no network.
The remote call is injected, so the scheduler -- the part that decides a
campaign's wall-clock -- is exercised directly rather than inferred from a
GPU run that costs money to repeat.

The invariants worth naming, because they are what make this a throughput
change rather than a change to the science:

  * every format's shards sum back to its num_designs and its budget
  * the only difference between a shard's argv and the unsharded argv is
    those two numbers
  * a shard that finishes is kept, whatever happens to the client
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "modal" / "app_boltzgen.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("tessiq_app_boltzgen_conc", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bg = _load()

# A three-format workload with the proportions the campaign uses, written out
# here so the pure shard-planning functions below are tested against fixed
# numbers independent of what the campaign currently budgets.
PILOT = [
    ("miniprotein", "protein-anything", 300, 50),
    ("peptide", "peptide-anything", 120, 50),
    ("nanobody", "nanobody-anything", 120, 50),
]

# --- the campaign's own scale, read rather than written out ----------------
#
# The real campaign's generation budget is DERIVED from a measured survival
# rate (`budget:` in the campaign YAML, arithmetic in pipeline/config.py), so
# it moves whenever that measurement does -- a retuned filter cascade raises
# the survival rate and the budget falls. The dispatch tests below are about
# the mechanism, not about today's number, so they take the expected shape
# from the config and assert the invariants that hold at any scale.
CAMPAIGN_CONFIG = "targets/pdl1.yaml"

# Several tests below are about what happens to ONE shard out of several --
# resume, a single failure, `--only-shards`. Those need a plan with more than
# one shard per format, and whether the shipped `DESIGNS_PER_SHARD` produces
# one depends on today's budget: at the post-audit survival rate the campaign
# is 45 wide-path designs, every format fits in a single container, and the
# default plan is one shard per format. So those tests pin the shard size
# instead of the shard count -- `--designs-per-shard` is the knob that exists
# for exactly this -- which gives 5/2/2 shards over the campaign's own
# 25/10/10 designs and keeps the test about the mechanism rather than about
# the number. Tests that do not care how many shards there are keep the
# shipped default.
MULTI_SHARD_DESIGNS_PER_SHARD = 5


def _campaign() -> Any:
    path = str(REPO_ROOT / "pipeline")
    if path not in sys.path:
        sys.path.insert(0, path)
    import config as campaign_config

    return campaign_config.load_config(REPO_ROOT / CAMPAIGN_CONFIG)


def _campaign_shape(
    designs_per_shard: int = bg.DESIGNS_PER_SHARD,
) -> tuple[dict[str, int], dict[str, int]]:
    """(designs per format, shards per format) as `dispatch` will plan them."""
    cfg = _campaign()
    names = [b.format for b in cfg.binders]
    sizes = [b.n_designs for b in cfg.binders]
    # Mirrors _designs_and_budget: a campaign with a budget block keeps every
    # design it generates, one without it falls back to n_final.
    budgets = [
        n if cfg.budget is not None else min(n, cfg.n_final) for n in sizes
    ]
    counts = bg.allocate_shards(
        sizes, budgets=budgets, designs_per_shard=designs_per_shard
    )
    return dict(zip(names, sizes)), dict(zip(names, counts))


def _campaign_shard_ids(
    designs_per_shard: int = bg.DESIGNS_PER_SHARD,
) -> list[str]:
    _, counts = _campaign_shape(designs_per_shard)
    return [
        f"{name}-{i:02d}of{n:02d}"
        for name, n in counts.items()
        for i in range(n)
    ]


def _campaign_n_shards(designs_per_shard: int = bg.DESIGNS_PER_SHARD) -> int:
    return sum(_campaign_shape(designs_per_shard)[1].values())


# --- splitting ------------------------------------------------------------


def test_split_designs_sums_back_to_the_total() -> None:
    for total in (1, 7, 120, 300, 541):
        for parts in (1, 2, 3, 7, 10):
            if parts > total:
                continue
            parts_out = bg.split_designs(total, parts)
            assert sum(parts_out) == total, (total, parts)
            assert len(parts_out) == parts
            assert min(parts_out) >= 1
            # as even as integer division allows
            assert max(parts_out) - min(parts_out) <= 1


def test_split_designs_refuses_an_empty_shard() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="generates nothing"):
        bg.split_designs(3, 4)


def test_split_designs_rejects_zero_parts() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="parts must be"):
        bg.split_designs(10, 0)


def test_split_budget_sums_to_the_unsharded_budget() -> None:
    shards = bg.split_designs(300, 6)
    share = bg.split_budget(50, shards)
    assert sum(share) == 50
    assert all(1 <= k <= n for k, n in zip(share, shards))


def test_split_budget_is_proportional_to_shard_size() -> None:
    share = bg.split_budget(30, [60, 30, 10])
    assert sum(share) == 30
    # bigger shard keeps the bigger share of the ranked set
    assert share[0] > share[1] > share[2]


def test_split_budget_never_emits_zero_because_boltzgen_rejects_it() -> None:
    share = bg.split_budget(4, [100, 1, 1, 1])
    assert sum(share) == 4
    assert min(share) >= 1


def test_split_budget_refuses_more_shards_than_budget() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="smaller than the shard count"):
        bg.split_budget(2, [10, 10, 10])


def test_split_budget_refuses_a_budget_over_the_designs() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="exceeds"):
        bg.split_budget(50, [10, 10])


# --- allocation -----------------------------------------------------------


def test_allocation_minimises_the_largest_shard_not_the_shard_count() -> None:
    """The run ends when the slowest container ends, so balance the sizes."""
    counts = bg.allocate_shards([300, 120, 120], max_shards=10, designs_per_shard=60)
    assert counts == [5, 2, 2]
    largest = max(
        max(bg.split_designs(n, c)) for n, c in zip([300, 120, 120], counts)
    )
    # an even 4/3/3 split would leave a 75-design shard as the long pole
    assert largest == 60


def test_allocation_never_exceeds_the_gpu_limit() -> None:
    counts = bg.allocate_shards([10_000, 10_000], max_shards=10, designs_per_shard=1)
    assert sum(counts) == 10


def test_allocation_gives_every_format_at_least_one_shard() -> None:
    counts = bg.allocate_shards([100] * 12, max_shards=10, designs_per_shard=50)
    assert counts == [1] * 12  # the dispatch window, not the plan, holds the limit


def test_allocation_respects_the_target_shard_size() -> None:
    # 100 designs at 60 per shard wants 2, not 10
    counts = bg.allocate_shards([100], max_shards=10, designs_per_shard=60)
    assert counts == [2]


def test_allocation_is_capped_by_the_budget_so_no_shard_gets_budget_zero() -> None:
    counts = bg.allocate_shards(
        [300], max_shards=10, designs_per_shard=1, budgets=[3]
    )
    assert counts == [3]


def test_allocation_rejects_an_empty_format() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="0 designs"):
        bg.allocate_shards([100, 0], max_shards=4, designs_per_shard=50)


# --- the plan -------------------------------------------------------------


def test_plan_preserves_every_format_total() -> None:
    """The workload is identical; only its placement changes."""
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    for name, _, n, k in PILOT:
        mine = [p for p in plans if p.name == name]
        assert sum(p.num_designs for p in mine) == n, name
        assert sum(p.budget for p in mine) == k, name
        assert {p.n_shards for p in mine} == {len(mine)}
        assert [p.index for p in mine] == list(range(len(mine)))


def test_plan_fits_the_gpu_limit() -> None:
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    # 9, not 10: the GPU limit is a ceiling, and a tenth container would buy
    # about a minute of a twelve-minute run for a whole extra container start.
    assert len(plans) == 9
    assert len(plans) <= 10
    assert len({p.shard_id for p in plans}) == len(plans)


def test_shard_ids_are_stable_sortable_and_path_safe() -> None:
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    for p in plans:
        bg.safe_store_id(p.shard_id, field="shard_id")
    mini = [p.shard_id for p in plans if p.name == "miniprotein"]
    assert mini == sorted(mini)
    assert mini[0] == "miniprotein-00of05"


def test_one_shard_per_format_reproduces_the_sequential_plan() -> None:
    plans = bg.plan_shards(PILOT, shards_per_format=1)
    assert [(p.name, p.num_designs, p.budget) for p in plans] == [
        (name, n, k) for name, _, n, k in PILOT
    ]


def test_plan_rejects_two_bundles_with_the_same_name() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="share the name"):
        bg.plan_shards(
            [("x", "protein-anything", 10, 5), ("x", "peptide-anything", 10, 5)]
        )


def test_plan_rejects_an_unknown_protocol_before_dispatch() -> None:
    with pytest.raises(bg.BoltzGenInvocationError, match="unknown BoltzGen protocol"):
        bg.plan_shards([("x", "protein-whatever", 10, 5)])


def test_render_plan_says_what_will_wait() -> None:
    plans = bg.plan_shards(PILOT, shards_per_format=4)
    text = bg.render_plan(plans, max_concurrency=10)
    assert "12 shard(s)" in text
    assert "2 shard(s) will wait" in text


# --- argv equivalence: the shards run the same thing ----------------------


def test_shard_argv_differs_from_the_unsharded_argv_only_in_the_two_counts() -> None:
    """Requirement: this changes throughput, not what is generated."""
    name, protocol, n, k = PILOT[0]
    whole = bg.build_run_argv(
        spec_paths=["/in/spec.yaml"],
        output_dir="/out",
        protocol=protocol,
        num_designs=n,
        budget=k,
        extra_args=["--num_samples", "5"],
    )
    plans = [p for p in bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
             if p.name == name]

    def scrub(argv: list[str]) -> list[str]:
        out = list(argv)
        for flag in ("--num_designs", "--budget"):
            i = out.index(flag)
            out[i + 1] = "<count>"
        return out

    total_designs = 0
    total_budget = 0
    for p in plans:
        argv = bg.build_run_argv(
            spec_paths=["/in/spec.yaml"],
            output_dir="/out",
            protocol=p.protocol,
            num_designs=p.num_designs,
            budget=p.budget,
            extra_args=["--num_samples", "5"],
        )
        assert scrub(argv) == scrub(whole)
        total_designs += p.num_designs
        total_budget += p.budget
    assert total_designs == n
    assert total_budget == k


# --- detachment -----------------------------------------------------------


def test_detach_is_read_off_the_modal_run_command_line() -> None:
    assert bg.detached_from_argv(
        ["modal", "run", "--detach", "modal/app_boltzgen.py", "--config", "t.yaml"]
    )
    assert bg.detached_from_argv(["modal", "run", "-d", "modal/app_boltzgen.py"])
    assert not bg.detached_from_argv(
        ["modal", "run", "modal/app_boltzgen.py", "--config", "t.yaml"]
    )


def test_a_campaign_flag_after_the_app_file_is_not_a_promise_of_detachment() -> None:
    assert not bg.detached_from_argv(
        ["modal", "run", "modal/app_boltzgen.py", "--extra-args", "--detach"]
    )


def test_detach_is_detected_through_an_entrypoint_suffix() -> None:
    assert not bg.detached_from_argv(["modal", "run", "modal/app_boltzgen.py::main"])
    assert bg.detached_from_argv(["modal", "run", "-d", "modal/app_boltzgen.py::main"])


def test_attached_dispatch_is_refused_and_says_why() -> None:
    with pytest.raises(SystemExit, match="attached"):
        bg.require_detached(False, ["modal", "run", "modal/app_boltzgen.py"])


def test_attached_dispatch_can_be_asked_for_explicitly() -> None:
    assert bg.require_detached(True, ["modal", "run", "modal/app_boltzgen.py"]) is False
    assert bg.require_detached(False, ["modal", "run", "-d", "x.py"]) is True


def test_run_ids_are_unique_and_sortable() -> None:
    ids = {bg.new_run_id() for _ in range(50)}
    assert len(ids) > 1
    for run_id in ids:
        bg.safe_store_id(run_id, field="run_id")


# --- the scheduler --------------------------------------------------------


class FakeCall:
    """A FunctionCall stand-in: ready after `polls` polls, then a result."""

    def __init__(self, shard_id: str, result: Any, polls: int = 1, error: BaseException | None = None):
        self.object_id = f"fc-{shard_id}"
        self._result = result
        self._polls = polls
        self._error = error
        self.gets = 0

    def get(self, timeout: float | None = None, **_: Any) -> Any:
        self.gets += 1
        if self.gets < self._polls:
            raise TimeoutError("not finished yet")
        if self._error is not None:
            raise self._error
        return self._result


def _result(plan: Any, **extra: Any) -> dict[str, Any]:
    return {
        "n_metrics_rows": plan.num_designs,
        "n_ranked": plan.budget,
        "elapsed_s": 60.0,
        "function_s": 90.0,
        "metrics_csv": b"design_id,designed_sequence\nd1,NA\n",
        "sequences": {},
        "ranked_designs": [],
        **extra,
    }


def _scheduler_kwargs(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "echo": lambda _: None,
        "sleep": lambda _: None,
        "poll_interval_s": 0.0,
        "heartbeat_s": 1e9,
    }
    base.update(over)
    return base


def test_scheduler_runs_every_shard_and_persists_each_one() -> None:
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    persisted: list[str] = []
    states = bg.run_shards(
        plans,
        spawn=lambda p: FakeCall(p.shard_id, _result(p)),
        persist=lambda p, r: persisted.append(p.shard_id),
        max_concurrency=10,
        **_scheduler_kwargs(),
    )
    assert [s.status for s in states] == ["done"] * len(plans)
    assert sorted(persisted) == sorted(p.shard_id for p in plans)
    assert all(s.call_id.startswith("fc-") for s in states)


def test_scheduler_never_exceeds_the_concurrency_limit() -> None:
    plans = bg.plan_shards(PILOT, shards_per_format=5)  # 15 shards, limit 10
    inflight = 0
    peak = 0

    class Slow(FakeCall):
        def get(self, timeout: float | None = None, **_: Any) -> Any:
            nonlocal inflight
            try:
                return super().get(timeout)
            finally:
                pass

    def spawn(plan: Any) -> Any:
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        return Slow(plan.shard_id, _result(plan), polls=3)

    def persist(plan: Any, result: Any) -> None:
        nonlocal inflight
        inflight -= 1

    states = bg.run_shards(
        plans,
        spawn=spawn,
        persist=persist,
        max_concurrency=10,
        **_scheduler_kwargs(),
    )
    assert len(states) == 15
    assert all(s.status == "done" for s in states)
    assert peak <= 10, f"{peak} shards were in flight at once"


def test_a_pending_shard_is_polled_not_failed() -> None:
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]
    call = FakeCall(plan.shard_id, _result(plan), polls=4)
    states = bg.run_shards(
        [plan],
        spawn=lambda p: call,
        persist=lambda p, r: None,
        **_scheduler_kwargs(),
    )
    assert call.gets == 4
    assert states[0].status == "done"


def test_one_failed_shard_does_not_take_the_others_down() -> None:
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    doomed = plans[3].shard_id

    def spawn(plan: Any) -> Any:
        error = RuntimeError("boltzgen run exited 1") if plan.shard_id == doomed else None
        return FakeCall(plan.shard_id, _result(plan), error=error)

    persisted: list[str] = []
    states = bg.run_shards(
        plans,
        spawn=spawn,
        persist=lambda p, r: persisted.append(p.shard_id),
        max_concurrency=10,
        **_scheduler_kwargs(),
    )
    by_id = {s.shard_id: s for s in states}
    assert by_id[doomed].status == "failed"
    assert "boltzgen run exited 1" in by_id[doomed].error
    assert doomed not in persisted
    assert len(persisted) == len(plans) - 1
    assert all(s.status == "done" for s in states if s.shard_id != doomed)


def test_a_spawn_that_fails_is_one_shard_not_the_run() -> None:
    plans = bg.plan_shards(PILOT, shards_per_format=1)

    def spawn(plan: Any) -> Any:
        if plan.name == "peptide":
            raise RuntimeError("no capacity")
        return FakeCall(plan.shard_id, _result(plan))

    states = bg.run_shards(
        plans, spawn=spawn, persist=lambda p, r: None, **_scheduler_kwargs()
    )
    statuses = {s.plan.name: s.status for s in states}
    assert statuses == {"miniprotein": "done", "peptide": "failed", "nanobody": "done"}
    assert "spawn:" in next(s.error for s in states if s.status == "failed")


def test_an_expired_result_points_at_the_run_volume() -> None:
    """The designs may still exist even when the return value is gone."""
    import modal

    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]
    states = bg.run_shards(
        [plan],
        spawn=lambda p: FakeCall(
            p.shard_id, None, error=modal.exception.OutputExpiredError("gone")
        ),
        persist=lambda p, r: None,
        **_scheduler_kwargs(),
    )
    assert states[0].status == "failed"
    assert bg.RUNS_VOLUME_NAME in states[0].error
    assert "collect" in states[0].error


def test_modal_timeout_is_not_the_builtin_timeout() -> None:
    """Canary. The scheduler's poll loop depends on this distinction.

    If a modal release ever makes `modal.exception.TimeoutError` subclass the
    builtin, 'still running' and 'the shard exceeded its 24h timeout' become
    indistinguishable and a dead shard would be polled forever.
    """
    import modal

    assert not issubclass(modal.exception.TimeoutError, TimeoutError)
    assert issubclass(modal.exception.OutputExpiredError, modal.exception.TimeoutError)
    assert issubclass(modal.exception.FunctionTimeoutError, modal.exception.TimeoutError)
    assert bg.PENDING_ERRORS == (TimeoutError,)


def test_a_shard_that_times_out_remotely_is_a_failure_not_a_pending_poll() -> None:
    import modal

    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]
    states = bg.run_shards(
        [plan],
        spawn=lambda p: FakeCall(
            p.shard_id, None, error=modal.exception.FunctionTimeoutError("24h")
        ),
        persist=lambda p, r: None,
        **_scheduler_kwargs(),
    )
    assert states[0].status == "failed"


def test_a_shard_that_cannot_be_written_locally_is_reported_as_failed() -> None:
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]

    def persist(p: Any, r: Any) -> None:
        raise OSError("disk full")

    states = bg.run_shards(
        [plan],
        spawn=lambda p: FakeCall(p.shard_id, _result(p)),
        persist=persist,
        **_scheduler_kwargs(),
    )
    assert states[0].status == "failed"
    assert "persist: OSError" in states[0].error


def test_the_scheduler_says_something_while_it_waits() -> None:
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]
    lines: list[str] = []
    clock = iter([0.0, 0.0, 0.0, 0.0] + [100.0 * i for i in range(1, 50)])
    bg.run_shards(
        [plan],
        spawn=lambda p: FakeCall(p.shard_id, _result(p), polls=4),
        persist=lambda p, r: None,
        **_scheduler_kwargs(echo=lines.append, heartbeat_s=60.0, now=lambda: next(clock)),
    )
    assert any(line.startswith("...") and "running" in line for line in lines)


def test_summary_reports_wall_clock_and_cost_per_design() -> None:
    plans = bg.plan_shards(PILOT, max_shards=10, designs_per_shard=60)
    states = bg.run_shards(
        plans,
        spawn=lambda p: FakeCall(p.shard_id, _result(p)),
        persist=lambda p, r: None,
        max_concurrency=10,
        **_scheduler_kwargs(),
    )
    text = bg.render_summary(states, wall_clock_s=600.0)
    assert "wall clock      10.0 min" in text
    assert "GPU-hours" in text
    assert "gpu per design" in text
    # 9 shards x 90 function-seconds over 540 designs
    assert "1.5 GPU-seconds" in text


def test_summary_names_the_failed_shards() -> None:
    plans = bg.plan_shards(PILOT, shards_per_format=1)
    states = [bg.ShardState(plan=p) for p in plans]
    states[1].status = "failed"
    states[1].error = "boom"
    text = bg.render_summary(states, wall_clock_s=1.0)
    assert "1 shard(s) failed" in text
    assert "peptide-00of01: boom" in text


# --- the run store --------------------------------------------------------


def test_store_ids_cannot_escape_the_run_directory() -> None:
    for bad in ("../etc", "/abs", "a/b", "", ".hidden", "x" * 200):
        with pytest.raises(bg.BoltzGenInvocationError):
            bg.safe_store_id(bad, field="run_id")
    assert bg.safe_store_id("20261129T010203Z-1a2b", field="run_id")


def test_persist_shard_writes_everything_then_the_done_marker(tmp_path: Path) -> None:
    result = {
        "metrics_csv": b"design_id,designed_sequence\nd1,NA\n",
        "sequences": {"d1": {"designed_sequence": "NA"}},
        "ranked_designs": [{"rank": 1, "design_id": "d1", "filename": "rank1_d1.cif", "cif": b"data_d1\n"}],
        "esmfold2_scores": {"d1": b"npz"},
        "n_metrics_rows": 1,
        "n_ranked": 1,
        "elapsed_s": 12.0,
    }
    committed: list[int] = []
    dest = bg.persist_shard(
        result, "run-1", "peptide-00of02", root=str(tmp_path), commit=lambda: committed.append(1)
    )
    shard = tmp_path / "run-1" / "peptide-00of02"
    assert Path(dest) == shard
    assert (shard / "all_designs_metrics.csv").read_bytes() == result["metrics_csv"]
    assert (shard / "ranked" / "rank1_d1.cif").read_bytes() == b"data_d1\n"
    assert (shard / "esmfold2_scores" / "d1.npz").read_bytes() == b"npz"
    marker = json.loads((shard / bg.SHARD_DONE_MARKER).read_text())
    assert marker["shard_id"] == "peptide-00of02"
    assert marker["n_ranked"] == 1
    # the commit happens after the marker, so a half-written shard is never
    # visible as complete
    assert committed == [1]


class FakeEntry:
    def __init__(self, path: str) -> None:
        self.path = path
        self.type = "FILE"


class FakeVolume:
    """Enough of modal.Volume to test collect without a network."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def listdir(self, path: str, recursive: bool = False) -> list[FakeEntry]:
        hits = [FakeEntry(p) for p in sorted(self.files) if p == path or p.startswith(path.rstrip("/") + "/")]
        if not hits:
            raise FileNotFoundError(path)
        return hits

    def read_file(self, path: str):
        yield self.files[path]


def test_completed_shards_counts_only_shards_with_a_done_marker() -> None:
    vol = FakeVolume(
        {
            "run-1/peptide-00of02/DONE": b"{}",
            "run-1/peptide-00of02/all_designs_metrics.csv": b"x",
            # half-written: artifacts but no marker
            "run-1/peptide-01of02/all_designs_metrics.csv": b"x",
        }
    )
    assert bg.completed_shards("run-1", volume=vol, echo=lambda _: None) == {
        "peptide-00of02"
    }


def test_completed_shards_is_empty_for_an_unknown_run() -> None:
    vol = FakeVolume({})
    assert bg.completed_shards("run-404", volume=vol, echo=lambda _: None) == set()


def test_download_shard_rebuilds_the_layout_and_skips_the_marker(tmp_path: Path) -> None:
    vol = FakeVolume(
        {
            "run-1/peptide-00of02/DONE": b"{}",
            "run-1/peptide-00of02/all_designs_metrics.csv": b"header\n",
            "run-1/peptide-00of02/ranked/rank1_d1.cif": b"data_d1\n",
        }
    )
    n = bg.download_shard(
        "run-1", "peptide-00of02", tmp_path / "shard", volume=vol, echo=lambda _: None
    )
    assert n == 2
    assert (tmp_path / "shard" / "all_designs_metrics.csv").read_bytes() == b"header\n"
    assert (tmp_path / "shard" / "ranked" / "rank1_d1.cif").read_bytes() == b"data_d1\n"
    assert not (tmp_path / "shard" / bg.SHARD_DONE_MARKER).exists()


# --- merging --------------------------------------------------------------


def _shard_dir(root: Path, shard_id: str, ids: list[str], ranked: list[int]) -> Path:
    d = root / shard_id
    (d / "ranked").mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"{i},NA,{n}" for n, i in enumerate(ids))
    (d / "all_designs_metrics.csv").write_text(
        f"design_id,designed_sequence,num_design\n{rows}\n"
    )
    (d / "sequences.json").write_text(
        json.dumps({i: {"designed_sequence": "NA", "id_column": "design_id"} for i in ids})
    )
    for rank, idx in enumerate(ranked, start=1):
        (d / "ranked" / f"rank{rank}_{ids[idx]}.cif").write_text(f"data_{ids[idx]}\n")
    return d


def test_merge_keeps_every_row_and_tags_it_with_its_shard(tmp_path: Path) -> None:
    dirs = {
        "peptide-00of02": _shard_dir(tmp_path, "peptide-00of02", ["design_0001", "design_0002"], [0]),
        "peptide-01of02": _shard_dir(tmp_path, "peptide-01of02", ["design_0001", "design_0002"], [1]),
    }
    text = bg.merge_metrics_csv(dirs)
    lines = text.strip().splitlines()
    assert lines[0] == "shard_id,design_id,designed_sequence,num_design"
    assert len(lines) == 1 + 4
    assert lines[1].startswith("peptide-00of02,design_0001")
    # NA survives: the merge never interprets a value
    assert all(",NA," in line for line in lines[1:])


def test_merge_unions_content_dependent_columns_across_shards(tmp_path: Path) -> None:
    """Regression: BoltzGen's auxiliary columns are content-dependent (a
    liability_* family or designfolding-* refold metrics appear only in shards
    whose designs carry them), so shards of the same protocol legitimately have
    different headers. The merge must UNION the columns and fill missing cells
    empty, not drop the whole format. The old strict-equality guard discarded
    462 of 594 designs on the first real sharded run."""
    a = _shard_dir(tmp_path, "a-00of02", ["d1"], [])
    b = _shard_dir(tmp_path, "a-01of02", ["d1"], [])
    # shard b carries an extra auxiliary column shard a lacks
    (b / "all_designs_metrics.csv").write_text(
        "design_id,designed_sequence,num_design,liability_MetOx_count\nd1,NA,0,2\n"
    )
    text = bg.merge_metrics_csv({"a-00of02": a, "a-01of02": b})
    lines = text.strip().splitlines()
    assert lines[0] == "shard_id,design_id,designed_sequence,num_design,liability_MetOx_count"
    assert len(lines) == 1 + 2
    # shard a's row has the extra column filled empty; shard b's keeps its value
    assert lines[1] == "a-00of02,d1,NA,0,"
    assert lines[2] == "a-01of02,d1,NA,0,2"


def test_merge_namespaces_colliding_design_ids(tmp_path: Path) -> None:
    """Every shard numbers its designs from 1, so the ids collide."""
    dirs = {
        "peptide-00of02": _shard_dir(tmp_path, "peptide-00of02", ["design_0001"], [0]),
        "peptide-01of02": _shard_dir(tmp_path, "peptide-01of02", ["design_0001"], [0]),
    }
    merged = bg.merge_sequences(dirs)
    assert sorted(merged) == ["peptide-00of02/design_0001", "peptide-01of02/design_0001"]
    assert merged["peptide-00of02/design_0001"]["shard_id"] == "peptide-00of02"
    assert merged["peptide-00of02/design_0001"]["design_id"] == "design_0001"


def test_ranked_cif_filenames_are_never_rewritten(tmp_path: Path) -> None:
    dirs = {
        "peptide-00of02": _shard_dir(tmp_path, "peptide-00of02", ["design_0001", "design_0002"], [0, 1]),
    }
    index = bg.merge_ranked_index(dirs)
    assert [e["rank"] for e in index] == [1, 2]
    assert all(Path(e["path"]).name.startswith("rank") for e in index)
    assert index[0]["merged_id"] == "peptide-00of02/design_0001"


def test_merged_view_totals_match_the_sum_over_shards(tmp_path: Path) -> None:
    dirs = {
        "peptide-00of02": _shard_dir(tmp_path, "peptide-00of02", ["design_0001", "design_0002"], [0]),
        "peptide-01of02": _shard_dir(tmp_path, "peptide-01of02", ["design_0001", "design_0002"], [1]),
    }
    summary = bg.write_merged_view(tmp_path / "peptide", dirs)
    assert summary["n_metrics_rows"] == 4
    assert summary["n_sequences"] == 4
    assert summary["n_ranked"] == 2
    merged = json.loads((tmp_path / "peptide" / "sequences.json").read_text())
    assert len(merged) == 4
    # the shards' own files are untouched
    assert (dirs["peptide-00of02"] / "all_designs_metrics.csv").read_text().startswith(
        "design_id,"
    )


# --- dispatch, end to end with the remote call injected -------------------
#
# These drive the real local entrypoint against the real campaign YAML and
# the real specgen, with only `run_design.spawn` replaced. That is the seam
# the GPU sits behind, so everything above it -- validation, specgen,
# planning, the dispatch window, persistence, the merge, the manifest -- is
# the code that actually ships.


class FakeGenerator:
    """A stand-in for `boltzgen run` that records exactly what it was asked.

    Designs are keyed on (shard_id, index within the shard), which is how a
    real shard behaves: BoltzGen numbers its designs from 1 inside each run
    and its diffusion step is not seedable, so two runs of the same spec
    produce different designs whether or not they were sharded.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def spawn(self, **kwargs: Any) -> FakeCall:
        self.calls.append(kwargs)
        n = int(kwargs["num_designs"])
        k = int(kwargs["budget"])
        shard_id = kwargs["shard_id"] or "unsharded"
        argv = bg.build_run_argv(
            spec_paths=["/in/spec.yaml"],
            output_dir="/out",
            protocol=kwargs["protocol"],
            num_designs=n,
            budget=k,
            extra_args=kwargs.get("extra_args") or [],
        )
        ids = [f"design_{i:04d}" for i in range(1, n + 1)]
        rows = "\n".join(
            f"{i},{shard_id}-seq-{j},{j}" for j, i in enumerate(ids, start=1)
        )
        result: dict[str, Any] = {
            "metrics_csv": (
                f"design_id,designed_sequence,num_design\n{rows}\n".encode()
            ),
            "metrics_rows": [{"design_id": i} for i in ids],
            "sequences": {
                i: {
                    "id_column": "design_id",
                    "designed_sequence": f"{shard_id}-seq-{j}",
                }
                for j, i in enumerate(ids, start=1)
            },
            "ranked_designs": [
                {
                    "rank": r,
                    "design_id": ids[r - 1],
                    "filename": f"rank{r}_{ids[r - 1]}.cif",
                    "relpath": f"final_ranked_designs/final_x_designs/rank{r}_{ids[r - 1]}.cif",
                    "cif": f"data_{shard_id}_{r}\n".encode(),
                }
                for r in range(1, k + 1)
            ],
            "esmfold2_scores": {ids[0]: b"npz"},
            "esmfold2_cif": {},
            "refold_cif": {},
            "n_metrics_rows": n,
            "n_ranked": k,
            "artifact_bytes": 1234,
            "argv": argv,
            "protocol": kwargs["protocol"],
            "num_designs": n,
            "budget": k,
            "elapsed_s": 10.0 * n,
            "function_s": 10.0 * n + 120.0,
            "gpu": bg.GPU,
            "run_id": kwargs.get("run_id", ""),
            "shard_id": shard_id,
        }
        return FakeCall(shard_id, result)


def _dispatch(monkeypatch: Any, tmp_path: Path, **kwargs: Any) -> FakeGenerator:
    fake = FakeGenerator()
    monkeypatch.setattr(bg.run_design, "spawn", fake.spawn)
    monkeypatch.setattr(bg.run_design, "remote", lambda **kw: pytest.fail("remote() blocks the client"))
    monkeypatch.setattr(bg, "runs_volume", FakeVolume({}))
    bg.dispatch(
        config="targets/pdl1.yaml",
        out=str(tmp_path),
        allow_attached=True,
        **kwargs,
    )
    return fake


def test_dispatch_runs_every_format_at_once_and_shards_each(monkeypatch, tmp_path, capsys) -> None:
    fake = _dispatch(monkeypatch, tmp_path)
    capsys.readouterr()
    designs, shards = _campaign_shape()
    shard_ids = [c["shard_id"] for c in fake.calls]
    assert len(shard_ids) == sum(shards.values())
    assert len(set(shard_ids)) == len(shard_ids)
    # all three formats, and the big one is split the most
    per_format: dict[str, int] = {}
    for sid in shard_ids:
        per_format[sid.rsplit("-", 1)[0]] = per_format.get(sid.rsplit("-", 1)[0], 0) + 1
    assert per_format == shards
    biggest = max(designs, key=lambda name: designs[name])
    assert per_format[biggest] == max(per_format.values())


def test_dispatch_preserves_the_campaign_totals(monkeypatch, tmp_path, capsys) -> None:
    """Sharding moves no designs: each format's shards sum back to its count."""
    designs, _ = _campaign_shape()
    fake = _dispatch(monkeypatch, tmp_path)
    capsys.readouterr()
    totals: dict[str, int] = {}
    budgets: dict[str, int] = {}
    for call in fake.calls:
        name = call["shard_id"].rsplit("-", 1)[0]
        totals[name] = totals.get(name, 0) + call["num_designs"]
        budgets[name] = budgets.get(name, 0) + call["budget"]
    assert totals == designs
    # The campaign derives its scale from a measured survival rate, so every
    # design it pays to generate is kept as a candidate -- the ranked-set cut
    # is NOT narrowed to n_final, which sizes the submitted set, not the pool.
    assert budgets == designs


def test_dispatch_writes_each_shard_and_the_merged_view(monkeypatch, tmp_path, capsys) -> None:
    _dispatch(monkeypatch, tmp_path)
    capsys.readouterr()
    run_dirs = list((tmp_path / "pdl1_demo" / "boltzgen").iterdir())
    assert len(run_dirs) == 1
    designs, shard_counts = _campaign_shape()
    manifest = json.loads((run_dirs[0] / "manifest.json").read_text())
    assert len(manifest["shards"]) == sum(shard_counts.values())
    assert {s["status"] for s in manifest["shards"]} == {"done"}
    assert manifest["max_concurrency"] == bg.MAX_CONCURRENT_GPUS
    assert manifest["runs_volume"] == bg.RUNS_VOLUME_NAME

    shards = sorted(p.name for p in (run_dirs[0] / "shards").iterdir())
    assert len(shards) == sum(shard_counts.values())
    # each shard directory is exactly what a single unsharded run used to write
    one = run_dirs[0] / "shards" / f"peptide-00of{shard_counts['peptide']:02d}"
    assert (one / "all_designs_metrics.csv").exists()
    assert (one / "sequences.json").exists()
    assert (one / "run.json").exists()
    assert (one / "ranked").is_dir()

    merged = json.loads((tmp_path / "pdl1_demo" / "peptide" / "sequences.json").read_text())
    assert len(merged) == designs["peptide"]
    assert all("/" in key for key in merged)


def test_dispatch_refuses_to_start_attached(monkeypatch, tmp_path) -> None:
    fake = FakeGenerator()
    monkeypatch.setattr(bg.run_design, "spawn", fake.spawn)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "modal/app_boltzgen.py"])
    with pytest.raises(SystemExit, match="attached"):
        bg.dispatch(config="targets/pdl1.yaml", out=str(tmp_path))
    assert fake.calls == []


def test_a_dry_run_needs_no_detachment_and_dispatches_nothing(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeGenerator()
    monkeypatch.setattr(bg.run_design, "spawn", fake.spawn)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "modal/app_boltzgen.py"])
    bg.dispatch(config="targets/pdl1.yaml", out=str(tmp_path), dry_run=True)
    text = capsys.readouterr().out
    assert fake.calls == []
    assert "nothing dispatched" in text
    assert (
        f"{_campaign_n_shards()} shard(s) across 3 format(s), "
        f"{bg.MAX_CONCURRENT_GPUS} at a time" in text
    )


def _fake_download(
    collected: list[str], *, stats: dict[str, Any] | None = None
) -> Any:
    """Stand in for a volume fetch by writing what a finished shard looks like."""

    def download(run_id: str, shard_id: str, dest: Path, **kw: Any) -> int:
        collected.append(shard_id)
        dest = Path(dest)
        (dest / "ranked").mkdir(parents=True, exist_ok=True)
        (dest / "all_designs_metrics.csv").write_text(
            "design_id,designed_sequence,num_design\nd1,NA,1\n"
        )
        (dest / "sequences.json").write_text('{"d1": {"designed_sequence": "NA"}}')
        (dest / bg.SHARD_RECORD_FILENAME).write_text(
            json.dumps(
                stats
                if stats is not None
                else {
                    "elapsed_s": 600.0,
                    "function_s": 720.0,
                    "n_metrics_rows": 60,
                    "n_ranked": 10,
                }
            )
        )
        return 3

    return download


def test_dispatch_resumes_only_the_shards_that_did_not_finish(monkeypatch, tmp_path, capsys) -> None:
    dps = MULTI_SHARD_DESIGNS_PER_SHARD
    _, shard_counts = _campaign_shape(dps)
    n_mini = shard_counts["miniprotein"]
    first_mini = f"miniprotein-00of{n_mini:02d}"
    second_mini = f"miniprotein-01of{n_mini:02d}"
    done = {first_mini, f"peptide-00of{shard_counts['peptide']:02d}"}
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: set(done))
    collected: list[str] = []
    monkeypatch.setattr(bg, "download_shard", _fake_download(collected))
    fake = _dispatch(
        monkeypatch, tmp_path, run_id="20261129T000000Z-abcd",
        designs_per_shard=dps,
    )
    capsys.readouterr()
    spawned = {c["shard_id"] for c in fake.calls}
    assert spawned & done == set()
    assert len(spawned) == _campaign_n_shards(dps) - len(done)
    assert sorted(collected) == sorted(done)

    manifest = json.loads(
        (tmp_path / "pdl1_demo" / "boltzgen" / "20261129T000000Z-abcd" / "manifest.json").read_text()
    )
    statuses = {s["shard_id"]: s["status"] for s in manifest["shards"]}
    assert statuses[first_mini] == "reused"
    assert statuses[second_mini] == "done"
    # the manifest keeps the plan's order, not the order shards landed in
    assert [s["shard_id"] for s in manifest["shards"]] == sorted(
        [s["shard_id"] for s in manifest["shards"]],
        key=lambda s: ({"miniprotein": 0, "peptide": 1, "nanobody": 2}[s.rsplit("-", 1)[0]], s),
    )


def test_a_failed_shard_fails_the_run_but_keeps_the_rest(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeGenerator()
    real_spawn = fake.spawn

    dps = MULTI_SHARD_DESIGNS_PER_SHARD
    _, shard_counts = _campaign_shape(dps)
    doomed = f"nanobody-01of{shard_counts['nanobody']:02d}"

    def spawn(**kwargs: Any) -> Any:
        call = real_spawn(**kwargs)
        if kwargs["shard_id"] == doomed:
            return FakeCall(kwargs["shard_id"], None, error=RuntimeError("exit 1"))
        return call

    monkeypatch.setattr(bg.run_design, "spawn", spawn)
    monkeypatch.setattr(bg, "runs_volume", FakeVolume({}))
    with pytest.raises(SystemExit) as excinfo:
        bg.dispatch(
            config="targets/pdl1.yaml",
            out=str(tmp_path),
            allow_attached=True,
            designs_per_shard=dps,
        )
    message = str(excinfo.value)
    out = capsys.readouterr().out
    assert f"1/{_campaign_n_shards(dps)} shard(s) failed" in message
    assert f"--only-shards {doomed}" in message
    assert "--run-id" in message
    # everything else was still written
    assert doomed in out
    run_dir = next((tmp_path / "pdl1_demo" / "boltzgen").iterdir())
    assert len(list((run_dir / "shards").iterdir())) == _campaign_n_shards(dps) - 1
    # and the formats that completed are merged
    assert (tmp_path / "pdl1_demo" / "miniprotein" / "sequences.json").exists()
    designs, shard_counts = _campaign_shape(dps)
    merged = json.loads((tmp_path / "pdl1_demo" / "nanobody" / "sequences.json").read_text())
    # the surviving shards of the format, not all of it
    assert len(merged) == designs["nanobody"] - bg.split_designs(
        designs["nanobody"], shard_counts["nanobody"]
    )[1]


def test_only_shards_rejects_an_id_this_plan_does_not_have(monkeypatch, tmp_path) -> None:
    fake = FakeGenerator()
    monkeypatch.setattr(bg.run_design, "spawn", fake.spawn)
    with pytest.raises(SystemExit, match="does not contain"):
        bg.dispatch(
            config="targets/pdl1.yaml",
            out=str(tmp_path),
            allow_attached=True,
            only_shards="peptide-07of09",
        )
    assert fake.calls == []


def test_collect_only_fetches_from_the_volume_without_dispatching(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeGenerator()
    monkeypatch.setattr(bg.run_design, "spawn", fake.spawn)
    vol = FakeVolume(
        {
            "run-7/peptide-00of01/DONE": b"{}",
            "run-7/peptide-00of01/all_designs_metrics.csv": b"design_id,designed_sequence\nd1,NA\n",
            "run-7/peptide-00of01/sequences.json": b'{"d1": {"designed_sequence": "NA"}}',
        }
    )
    monkeypatch.setattr(bg, "runs_volume", vol)
    bg.dispatch(
        config="targets/pdl1.yaml",
        out=str(tmp_path),
        run_id="run-7",
        collect_only=True,
    )
    out = capsys.readouterr().out
    assert fake.calls == []
    assert "1 completed shard(s)" in out
    assert (
        tmp_path / "pdl1_demo" / "boltzgen" / "run-7" / "shards" / "peptide-00of01"
        / "all_designs_metrics.csv"
    ).exists()
    merged = json.loads((tmp_path / "pdl1_demo" / "peptide" / "sequences.json").read_text())
    assert list(merged) == ["peptide-00of01/d1"]


def test_collect_only_needs_a_run_id(monkeypatch, tmp_path) -> None:
    with pytest.raises(SystemExit, match="--run-id is required"):
        bg.dispatch(config="targets/pdl1.yaml", out=str(tmp_path), collect_only=True)


# --- before/after: the sharded run does the same work as the sequential one


def _merged_shape(root: Path, campaign: str = "pdl1_demo") -> dict[str, Any]:
    """Everything about a run's output that sharding must not change."""
    import csv
    import io

    shape: dict[str, Any] = {}
    for name in ("miniprotein", "peptide", "nanobody"):
        d = root / campaign / name
        rows = list(csv.reader(io.StringIO((d / "all_designs_metrics.csv").read_text())))
        sequences = json.loads((d / "sequences.json").read_text())
        ranked = json.loads((d / "ranked_index.json").read_text())
        shape[name] = {
            "columns": rows[0],
            "n_rows": len(rows) - 1,
            "n_sequences": len(sequences),
            "n_ranked": len(ranked),
            "unique_sequences": len({v["designed_sequence"] for v in sequences.values()}),
        }
    return shape


def test_sharded_dispatch_generates_the_same_workload_as_the_sequential_one(
    monkeypatch, tmp_path, capsys
) -> None:
    """The before/after comparison, on the shape of the output.

    What is compared: the columns, the number of designs, the number of
    ranked designs and the uniqueness of every design, per format, plus the
    full `boltzgen run` argv of every container.

    What is deliberately NOT compared: the design sequences themselves.
    BoltzGen's diffusion step takes no seed (TOOL_FACTS section 2 -- there is
    no --seed flag and this module refuses one), so two *sequential* runs of
    the same spec do not agree either. Equality there would be a property of
    the test's stand-in generator, not of the pipeline.
    """
    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    before = _dispatch(monkeypatch, before_dir, shards=1)
    after = _dispatch(monkeypatch, after_dir)
    capsys.readouterr()

    designs, _ = _campaign_shape()
    assert len(before.calls) == 3
    assert len(after.calls) == _campaign_n_shards()

    before_shape = _merged_shape(before_dir)
    after_shape = _merged_shape(after_dir)
    assert before_shape == after_shape
    assert before_shape["miniprotein"]["n_rows"] == designs["miniprotein"]
    # every design generated is a candidate: the campaign's budget block sets
    # the ranked-set cut to the design count rather than to n_final
    assert before_shape["miniprotein"]["n_ranked"] == designs["miniprotein"]
    assert before_shape["miniprotein"]["unique_sequences"] == designs["miniprotein"]

    # and every container ran the same command, bar the two counts it owns
    def scrub(argv: list[str]) -> tuple[str, ...]:
        out = list(argv)
        for flag in ("--num_designs", "--budget"):
            out[out.index(flag) + 1] = "<count>"
        return tuple(out)

    def argvs(fake: FakeGenerator) -> dict[str, set[tuple[str, ...]]]:
        per_format: dict[str, set[tuple[str, ...]]] = {}
        for call in fake.calls:
            name = call["shard_id"].rsplit("-", 1)[0]
            argv = bg.build_run_argv(
                spec_paths=["/in/spec.yaml"],
                output_dir="/out",
                protocol=call["protocol"],
                num_designs=call["num_designs"],
                budget=call["budget"],
                extra_args=call.get("extra_args") or [],
            )
            per_format.setdefault(name, set()).add(scrub(argv))
        return per_format

    before_argv = argvs(before)
    after_argv = argvs(after)
    assert set(before_argv) == set(after_argv)
    for name in before_argv:
        assert len(after_argv[name]) == 1, f"{name} shards disagree on argv"
        assert before_argv[name] == after_argv[name], name


def test_the_sequential_plan_is_still_available_for_comparison(monkeypatch, tmp_path, capsys) -> None:
    """--shards 1 is the 'before' arm, and it must stay one call per format."""
    fake = _dispatch(monkeypatch, tmp_path, shards=1)
    capsys.readouterr()
    designs, _ = _campaign_shape()
    assert [c["num_designs"] for c in fake.calls] == list(designs.values())
    assert [c["shard_id"] for c in fake.calls] == [
        "miniprotein-00of01",
        "peptide-00of01",
        "nanobody-00of01",
    ]


def test_the_design_function_caps_its_container_count() -> None:
    """The platform-side half of the limit.

    `max_containers` is captured in modal's lazy function definition rather
    than exposed on the local object, so it is asserted on the source -- the
    same way this module's `retries=0` is. Without it, a second dispatch
    started by hand could put more GPUs in flight than the workspace has.
    """
    source = MODULE_PATH.read_text()
    assert source.count("max_containers=MAX_CONCURRENT_GPUS") == 1
    assert bg.MAX_CONCURRENT_GPUS == 10
    head = source.split("def run_design(", 1)[0]
    assert "max_containers=MAX_CONCURRENT_GPUS" in head.rsplit("@app.function(", 1)[-1]


def test_dispatch_no_longer_blocks_on_remote() -> None:
    """`.remote()` ties the format's whole run to this client; `.spawn()` does not."""
    source = MODULE_PATH.read_text()
    tail = source.split("def dispatch(", 1)[1]
    assert "run_design.spawn(" in tail
    assert "run_design.remote(" not in tail


# --- the measurement itself -----------------------------------------------


def _bench() -> Any:
    path = REPO_ROOT / "tests" / "bench_dispatch.py"
    spec = importlib.util.spec_from_file_location("tessiq_bench_dispatch", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_cost_model_reproduces_the_pilot_it_is_calibrated_from() -> None:
    """A model that does not reproduce the observation is not a measurement."""
    bench = _bench()
    model = bench.Model(container_start_s=120.0, per_design_s=(20 * 60 - 120) / 120)
    assert model.duration(120) == pytest.approx(20 * 60)


def test_the_bench_measures_the_same_workload_in_every_arm(tmp_path, capsys) -> None:
    bench = _bench()
    assert bench.main(["--config", "targets/pdl1.yaml", "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    payload = json.loads((tmp_path / "bench.json").read_text())
    arms = {a["name"]: a for a in payload["arms"]}
    cfg = _campaign()
    assert {a["designs"] for a in payload["arms"]} == {cfg.total_designs}

    # the before arm is one container per format, run one at a time
    assert arms["sequential"]["n_shards"] == 3
    assert arms["sequential"]["max_concurrency"] == 1
    # running the formats at once helps
    assert arms["concurrent"]["wall_clock_s"] < arms["sequential"]["wall_clock_s"]
    # same GPU work either way; the extra container starts are the cost
    assert arms["concurrent"]["gpu_s"] == arms["sequential"]["gpu_s"]
    # splitting a format never costs wall-clock, and whether it BUYS any
    # depends on the campaign's size: at the post-audit survival rate the
    # wide path is 45 designs, every format fits inside one shipped-size
    # shard, and the sharded arm is the concurrent arm. The strict win is
    # asserted below on a plan that actually splits.
    assert arms["sharded"]["wall_clock_s"] <= arms["concurrent"]["wall_clock_s"]
    assert arms["sharded"]["gpu_s"] >= arms["sequential"]["gpu_s"]
    assert (tmp_path / "bench.md").read_text().startswith("| arm |")


def test_splitting_a_format_across_containers_is_the_larger_win(tmp_path, capsys) -> None:
    """The claim the `sharded` arm exists to make, on a plan that splits.

    `--designs-per-shard` is pinned rather than left at the shipped default
    for the same reason the dispatch tests pin it: whether the default splits
    anything depends on today's budget, and this is a measurement of the
    scheduler, not of the budget.
    """
    bench = _bench()
    assert (
        bench.main(
            [
                "--config",
                "targets/pdl1.yaml",
                "--designs-per-shard",
                str(MULTI_SHARD_DESIGNS_PER_SHARD),
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    payload = json.loads((tmp_path / "bench.json").read_text())
    arms = {a["name"]: a for a in payload["arms"]}
    assert arms["sharded"]["n_shards"] > arms["concurrent"]["n_shards"]
    # splitting helps much more than merely running the formats at once
    assert arms["sharded"]["wall_clock_s"] < arms["concurrent"]["wall_clock_s"]
    # and the extra container starts are the whole of what it costs
    assert arms["sharded"]["gpu_s"] > arms["sequential"]["gpu_s"]


def test_dispatch_prints_how_to_watch_resume_and_collect(monkeypatch, tmp_path, capsys) -> None:
    """A run that survives the client has to be followable from elsewhere."""
    monkeypatch.setattr(type(bg.app), "app_id", property(lambda self: "ap-123"))
    _dispatch(monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "modal app logs ap-123" in out
    assert "https://modal.com/id/ap-123" in out
    assert "--collect-only" in out
    assert "resume   modal run --detach" in out


# --- regressions found in review ------------------------------------------


def test_resuming_one_shard_keeps_the_whole_merged_view(monkeypatch, tmp_path, capsys) -> None:
    """The recovery the failure message recommends must not truncate the output.

    `--run-id <id> --only-shards <failed>` re-runs one shard. The other eight
    finished and are on the volume, so the merged per-format view has to keep
    describing the whole campaign, not just the shard that was re-run.
    """
    dps = MULTI_SHARD_DESIGNS_PER_SHARD
    all_shards = set(_campaign_shard_ids(dps))
    _, shard_counts = _campaign_shape(dps)
    rerun = f"nanobody-01of{shard_counts['nanobody']:02d}"
    done = all_shards - {rerun}
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: set(done))
    collected: list[str] = []
    monkeypatch.setattr(bg, "download_shard", _fake_download(collected))

    fake = _dispatch(
        monkeypatch,
        tmp_path,
        run_id="20261129T000000Z-abcd",
        only_shards=rerun,
        designs_per_shard=dps,
    )
    out = capsys.readouterr().out
    assert [c["shard_id"] for c in fake.calls] == [rerun]
    assert sorted(collected) == sorted(done)

    # the merged view covers both nanobody shards, not only the re-run one
    merged = json.loads((tmp_path / "pdl1_demo" / "nanobody" / "sequences.json").read_text())
    assert {key.split("/")[0] for key in merged} == {
        s for s in all_shards if s.startswith("nanobody-")
    }
    # and the formats that were not touched at all are still whole
    mini = json.loads((tmp_path / "pdl1_demo" / "miniprotein" / "sequences.json").read_text())
    assert len({key.split("/")[0] for key in mini}) == shard_counts["miniprotein"]
    assert "the rest of run" in out.lower()

    manifest = json.loads(
        (tmp_path / "pdl1_demo" / "boltzgen" / "20261129T000000Z-abcd" / "manifest.json").read_text()
    )
    statuses = {s["shard_id"]: s["status"] for s in manifest["shards"]}
    assert statuses[rerun] == "done"
    assert set(statuses) == all_shards
    assert all(statuses[s] == "reused" for s in done)


def test_only_shards_without_a_run_id_says_the_view_will_be_partial(
    monkeypatch, tmp_path, capsys
) -> None:
    _, shard_counts = _campaign_shape()
    one = f"peptide-00of{shard_counts['peptide']:02d}"
    untouched = f"miniprotein-00of{shard_counts['miniprotein']:02d}"
    fake = _dispatch(monkeypatch, tmp_path, only_shards=one)
    out = capsys.readouterr().out
    assert [c["shard_id"] for c in fake.calls] == [one]
    assert "only the selected shard(s)" in out
    # the shards nobody ran are reported as never having run
    assert "never run" in out
    manifest = json.loads(
        next((tmp_path / "pdl1_demo" / "boltzgen").iterdir()).joinpath("manifest.json").read_text()
    )
    statuses = {s["shard_id"]: s["status"] for s in manifest["shards"]}
    assert statuses[one] == "done"
    assert statuses[untouched] == "skipped"
    # a shard that never ran is not a failure, so the run does not fail
    assert sum(1 for v in statuses.values() if v == "failed") == 0


def test_a_shard_named_on_only_shards_is_re_run_even_if_the_volume_has_it(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: {"peptide-00of02"})
    monkeypatch.setattr(bg, "download_shard", _fake_download([]))
    fake = _dispatch(
        monkeypatch,
        tmp_path,
        run_id="20261129T000000Z-abcd",
        only_shards="peptide-00of02",
        designs_per_shard=MULTI_SHARD_DESIGNS_PER_SHARD,
    )
    capsys.readouterr()
    assert [c["shard_id"] for c in fake.calls] == ["peptide-00of02"]


def test_a_resumed_run_costs_its_reused_shards(monkeypatch, tmp_path, capsys) -> None:
    """Reused shards reporting zero seconds made a resume look cheaper."""
    _, shard_counts = _campaign_shape()
    done = {
        f"miniprotein-00of{shard_counts['miniprotein']:02d}",
        f"peptide-00of{shard_counts['peptide']:02d}",
    }
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: set(done))
    monkeypatch.setattr(bg, "download_shard", _fake_download([]))
    _dispatch(monkeypatch, tmp_path, run_id="20261129T000000Z-abcd")
    out = capsys.readouterr().out
    manifest = json.loads(
        (tmp_path / "pdl1_demo" / "boltzgen" / "20261129T000000Z-abcd" / "manifest.json").read_text()
    )
    reused = [s for s in manifest["shards"] if s["status"] == "reused"]
    assert len(reused) == 2
    for shard in reused:
        assert shard["function_s"] == 720.0
        assert shard["n_metrics_rows"] == 60
        assert shard["n_ranked"] == 10
        assert shard["stats_known"] is True
    assert manifest["gpu_seconds"] > 0
    # the summary table shows the reused shard's real counts, not zeros
    designs, _ = _campaign_shape()
    planned = bg.split_designs(designs["peptide"], shard_counts["peptide"])[0]
    peptide_shard = f"peptide-00of{shard_counts['peptide']:02d}"
    row = next(line for line in out.splitlines() if line.startswith(peptide_shard + " "))
    assert "reused" in row
    assert row.split() == [peptide_shard, "reused", str(planned), "60", "10", "10.0"]
    # every design is counted, and the GPU time of all nine shards with it
    assert f"({sum(designs.values())} designs generated)" in out


def test_a_reused_shard_with_no_record_keeps_its_designs_and_says_so(
    monkeypatch, tmp_path, capsys
) -> None:
    """Losing the cost record must not lose the designs."""
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: {"peptide-00of02"})

    def download(run_id: str, shard_id: str, dest: Path, **kw: Any) -> int:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "all_designs_metrics.csv").write_text(
            "design_id,designed_sequence,num_design\nd1,NA,1\n"
        )
        (dest / "sequences.json").write_text('{"d1": {"designed_sequence": "NA"}}')
        return 2  # no run.json

    monkeypatch.setattr(bg, "download_shard", download)
    _dispatch(
        monkeypatch, tmp_path, run_id="20261129T000000Z-abcd",
        designs_per_shard=MULTI_SHARD_DESIGNS_PER_SHARD,
    )
    out = capsys.readouterr().out
    manifest = json.loads(
        (tmp_path / "pdl1_demo" / "boltzgen" / "20261129T000000Z-abcd" / "manifest.json").read_text()
    )
    statuses = {s["shard_id"]: s for s in manifest["shards"]}
    assert statuses["peptide-00of02"]["status"] == "reused"
    assert statuses["peptide-00of02"]["stats_known"] is False
    assert "gpu time is a lower bound" in out
    # the designs are merged either way
    merged = json.loads((tmp_path / "pdl1_demo" / "peptide" / "sequences.json").read_text())
    assert "peptide-00of02/d1" in merged


def test_the_manifest_written_as_a_shard_lands_calls_that_shard_done(tmp_path) -> None:
    """A client that dies after the last persist must not leave it 'running'."""
    plans = bg.plan_shards(PILOT, shards_per_format=1)
    seen: list[dict[str, str]] = []

    def persist(plan: Any, result: Any) -> None:
        seen.append({s.shard_id: s.status for s in states})

    states: list[bg.ShardState] = []
    bg.run_shards(
        plans,
        spawn=lambda p: FakeCall(p.shard_id, _result(p)),
        persist=persist,
        states_out=states,
        **_scheduler_kwargs(),
    )
    # the first callback already sees its own shard as done
    assert seen[0]["miniprotein-00of01"] == "done"
    assert seen[-1]["nanobody-00of01"] == "done"


def test_a_transient_poll_failure_is_retried_not_treated_as_a_dead_shard() -> None:
    """A network blip on this side says nothing about the GPU."""
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]

    class Flaky(FakeCall):
        def get(self, timeout: float | None = None, **_: Any) -> Any:
            self.gets += 1
            if self.gets <= 3:
                raise ConnectionError("connection reset by peer")
            return self._result

    call = Flaky(plan.shard_id, _result(plan))
    lines: list[str] = []
    states = bg.run_shards(
        [plan],
        spawn=lambda p: call,
        persist=lambda p, r: None,
        **_scheduler_kwargs(echo=lines.append),
    )
    assert states[0].status == "done"
    assert sum("retrying" in line for line in lines) == 3


def test_a_connection_that_never_returns_eventually_fails_the_shard() -> None:
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]

    class Dead(FakeCall):
        def get(self, timeout: float | None = None, **_: Any) -> Any:
            self.gets += 1
            raise ConnectionError("host unreachable")

    states = bg.run_shards(
        [plan],
        spawn=lambda p: Dead(plan.shard_id, None),
        persist=lambda p, r: None,
        **_scheduler_kwargs(),
    )
    assert states[0].status == "failed"
    assert "times in a row" in states[0].error
    # and it points out that a resume will not re-pay for a shard that finished
    assert "twice" in states[0].error


def test_the_allocator_docstring_matches_what_it_returns() -> None:
    """The worked example in the docstring is the one most likely to be trusted."""
    doc = bg.allocate_shards.__doc__ or ""
    assert "5/2/2" in doc
    assert bg.allocate_shards([300, 120, 120], max_shards=10, designs_per_shard=60) == [5, 2, 2]


# --- regressions found verifying the fixes --------------------------------


def test_re_running_a_shard_replaces_its_artifacts_instead_of_overlaying(tmp_path) -> None:
    """Two attempts in one shard directory must not both end up indexed.

    Each attempt numbers its designs from 1 and the diffusion step is not
    seedable, so attempt 2's rank1 is a different design from attempt 1's.
    Leaving both behind gave the merged ranked index two rank-1 entries for
    one shard while the metrics CSV described only the second attempt.
    """
    dest = tmp_path / "peptide-00of01"

    def attempt(design_id: str) -> dict[str, Any]:
        return {
            "metrics_csv": f"design_id,designed_sequence\n{design_id},NA\n".encode(),
            "sequences": {design_id: {"designed_sequence": "NA"}},
            "ranked_designs": [
                {
                    "rank": 1,
                    "design_id": design_id,
                    "filename": f"rank1_{design_id}.cif",
                    "cif": f"data_{design_id}\n".encode(),
                }
            ],
            "esmfold2_scores": {design_id: b"npz"},
            "n_metrics_rows": 1,
            "n_ranked": 1,
        }

    bg._persist(attempt("design_0007"), dest)
    bg._persist(attempt("design_0003"), dest)

    index = bg.merge_ranked_index({"peptide-00of01": dest})
    assert [e["design_id"] for e in index] == ["design_0003"]
    assert len([e for e in index if e["rank"] == 1]) == 1
    assert sorted(p.name for p in (dest / "ranked").iterdir()) == ["rank1_design_0003.cif"]
    # and no orphan score files for designs the metrics table no longer has
    assert sorted(p.stem for p in (dest / "esmfold2_scores").iterdir()) == ["design_0003"]
    assert "design_0003" in (dest / "all_designs_metrics.csv").read_text()
    assert "design_0007" not in (dest / "all_designs_metrics.csv").read_text()


def test_re_running_a_shard_clears_the_done_marker_first(tmp_path) -> None:
    """A re-run that dies mid-write must not look complete from the old marker."""
    result = {
        "metrics_csv": b"design_id,designed_sequence\nd1,NA\n",
        "sequences": {},
        "ranked_designs": [],
        "n_metrics_rows": 1,
        "n_ranked": 0,
    }
    bg.persist_shard(result, "run-1", "peptide-00of01", root=str(tmp_path), commit=lambda: None)
    marker = tmp_path / "run-1" / "peptide-00of01" / bg.SHARD_DONE_MARKER
    assert marker.exists()
    bg._persist(result, tmp_path / "run-1" / "peptide-00of01")
    assert not marker.exists()


def test_re_running_a_named_shard_keeps_the_merged_index_honest(
    monkeypatch, tmp_path, capsys
) -> None:
    """The end-to-end form of the same bug, on the recommended recovery."""
    monkeypatch.setattr(bg, "completed_shards", lambda run_id, **kw: {"peptide-00of02"})
    monkeypatch.setattr(bg, "download_shard", _fake_download([]))
    _dispatch(
        monkeypatch,
        tmp_path,
        run_id="20261129T000000Z-abcd",
        only_shards="peptide-00of02",
        designs_per_shard=MULTI_SHARD_DESIGNS_PER_SHARD,
    )
    capsys.readouterr()
    index = json.loads((tmp_path / "pdl1_demo" / "peptide" / "ranked_index.json").read_text())
    ranks = [(e["shard_id"], e["rank"]) for e in index]
    assert len(ranks) == len(set(ranks)), f"duplicate ranks after a re-run: {ranks}"


def test_a_remote_oserror_fails_the_shard_at_once(tmp_path) -> None:
    """A remote failure is not a local network blip.

    `FunctionCall.get()` re-raises the remote exception, so a remote OSError --
    `boltzgen` missing from the image, a full disk writing the output tree --
    must not be retried for five minutes and then reported as a shard that
    "may still be running".
    """
    plan = bg.plan_shards([PILOT[1]], shards_per_format=1)[0]
    call = FakeCall(
        plan.shard_id,
        None,
        error=FileNotFoundError(2, "No such file or directory", "boltzgen"),
    )
    states = bg.run_shards(
        [plan],
        spawn=lambda p: call,
        persist=lambda p, r: None,
        **_scheduler_kwargs(),
    )
    assert states[0].status == "failed"
    assert call.gets == 1, "a remote failure was retried"
    assert "may still be running" not in states[0].error
    assert "FileNotFoundError" in states[0].error


def test_only_transport_errors_are_treated_as_transient() -> None:
    """OSError is deliberately not in the tuple; see the comment on it."""
    assert OSError not in bg.TRANSIENT_POLL_ERRORS
    assert ConnectionError in bg.TRANSIENT_POLL_ERRORS
    assert not any(issubclass(FileNotFoundError, e) for e in bg.TRANSIENT_POLL_ERRORS)
    # "still running" must be matched before anything else: the builtin
    # TimeoutError is itself an OSError subclass.
    assert issubclass(TimeoutError, OSError)
    source = MODULE_PATH.read_text()
    loop = source.split("for shard_id, call in list(inflight.items()):", 1)[1]
    assert loop.index("except PENDING_ERRORS") < loop.index("except TRANSIENT_POLL_ERRORS")
