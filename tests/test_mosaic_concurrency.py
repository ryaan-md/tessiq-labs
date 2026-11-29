"""Tests for the Mosaic dispatch layer: sharding, key streams, detachment.

The load-bearing claim of this change is that splitting a stage across
containers does not change the designs it produces. For Mosaic that is
provable rather than merely plausible -- both stages are seeded -- so the key
schedules are tested directly: a shard must derive exactly the keys the
single-container run would have used for its positions.

Everything here runs on macOS with no GPU: `jax.random.split` is injected, so
the schedules are exercised without jax, which cannot be installed here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "modal" / "app_mosaic.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("tessiq_app_mosaic_conc", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mo = _load()
CONFIG = str(REPO_ROOT / "targets" / "pdl1.yaml")


def fake_split(key: Any, n: int = 2) -> list[str]:
    """A stand-in for jax.random.split: deterministic and order-sensitive.

    Real `jax.random.split(key, n)` depends on both the key and n, which is
    exactly the property that makes a naive shard produce different designs.
    This reproduces that dependence so the tests can detect it.
    """
    return [f"{key}|{n}:{i}" for i in range(n)]


# --- splitting ------------------------------------------------------------


def test_index_shards_cover_every_item_exactly_once() -> None:
    for n_items in (1, 4, 8, 17, 120):
        for n_shards in (1, 2, 3, 5):
            if n_shards > n_items:
                continue
            blocks = mo.index_shards(n_items, n_shards)
            flat = [i for block in blocks for i in block]
            assert sorted(flat) == list(range(n_items)), (n_items, n_shards)
            assert len(flat) == len(set(flat))
            sizes = [len(b) for b in blocks]
            assert max(sizes) - min(sizes) <= 1


def test_index_shards_refuse_an_empty_shard() -> None:
    with pytest.raises(mo.MosaicInputError, match="designs nothing"):
        mo.index_shards(2, 3)


def test_plan_respects_the_target_shard_size_and_the_gpu_limit() -> None:
    plan = mo.plan_mosaic_shards("generate", 16, items_per_shard=8, max_shards=10)
    assert [s.shard_id for s in plan] == ["generate-00of02", "generate-01of02"]
    assert [s.n_items for s in plan] == [8, 8]

    wide = mo.plan_mosaic_shards("refine", 100, items_per_shard=1, max_shards=10)
    assert len(wide) == 10


def test_plan_of_one_shard_reproduces_the_single_container_run() -> None:
    plan = mo.plan_mosaic_shards("refine", 8, items_per_shard=4, shards=1)
    assert len(plan) == 1
    assert plan[0].item_indices == tuple(range(8))


def test_plan_rejects_an_unknown_mode() -> None:
    with pytest.raises(mo.MosaicInputError, match="unknown mode"):
        mo.plan_mosaic_shards("polish", 4, items_per_shard=2)


# --- generate: identical samples, whatever the shard layout ---------------


def test_a_sharded_generate_samples_exactly_what_the_whole_run_would() -> None:
    whole = mo.generate_schedule(16, "k", fake_split)
    assert [i for i, _ in whole] == list(range(16))

    plan = mo.plan_mosaic_shards("generate", 16, items_per_shard=8)
    sharded: list[tuple[int, Any]] = []
    for shard in plan:
        sharded.extend(
            mo.generate_schedule(16, "k", fake_split, shard.item_indices)
        )
    assert sharded == whole


def test_a_shard_that_split_the_key_its_own_way_would_differ() -> None:
    """Why `num_samples_total` exists, stated as a test."""
    whole = mo.generate_schedule(16, "k", fake_split)
    naive = mo.generate_schedule(8, "k", fake_split)  # a shard's own 8 samples
    assert [key for _, key in naive] != [key for _, key in whole[:8]]


def test_generate_schedule_rejects_an_index_outside_the_run() -> None:
    with pytest.raises(mo.MosaicInputError, match="outside the run"):
        mo.generate_schedule(8, "k", fake_split, [7, 8])


def test_generate_schedule_rejects_an_empty_run() -> None:
    with pytest.raises(mo.MosaicInputError, match="num_samples must be"):
        mo.generate_schedule(0, "k", fake_split)


# --- refine: identical starts, because the key chain is replayed ----------


def _starts(groups: dict[int, list[str]]) -> dict[int, list[tuple[str, Any]]]:
    return {
        length: [("refine:seed", f"x0-{length}-{i}") for i in range(n)]
        for length, n in groups.items()
    }


def test_a_sharded_refine_refines_exactly_what_the_whole_run_would() -> None:
    starts = _starts({75: 3, 85: 2})
    whole = mo.refine_schedule(starts, "k0", fake_split)
    assert [r.index for r in whole] == [0, 1, 2, 3, 4]
    assert [r.length for r in whole] == [75, 75, 75, 85, 85]

    plan = mo.plan_mosaic_shards("refine", 5, items_per_shard=2)
    assert [s.item_indices for s in plan] == [(0, 1), (2, 3), (4,)]

    sharded: list[Any] = []
    for shard in plan:
        sharded.extend(mo.refine_schedule(starts, "k0", fake_split, shard.item_indices))
    assert sharded == whole


def test_a_skipped_start_still_consumes_its_keys() -> None:
    """The chain is why: start 4's keys depend on starts 0..3 having run."""
    starts = _starts({75: 3, 85: 2})
    whole = mo.refine_schedule(starts, "k0", fake_split)
    last_shard = mo.refine_schedule(starts, "k0", fake_split, [4])
    assert len(last_shard) == 1
    assert last_shard[0].opt_key == whole[4].opt_key
    assert last_shard[0].sharpen_key == whole[4].sharpen_key
    assert last_shard[0].score_key == whole[4].score_key
    # and the feature key of the group it belongs to
    assert last_shard[0].feature_key == whole[4].feature_key
    # which is not the first group's
    assert whole[0].feature_key != whole[4].feature_key


def test_every_start_in_a_group_shares_that_groups_feature_key() -> None:
    starts = _starts({75: 3})
    whole = mo.refine_schedule(starts, "k0", fake_split)
    assert len({r.feature_key for r in whole}) == 1


def test_refine_schedule_rejects_a_start_that_does_not_exist() -> None:
    starts = _starts({75: 2})
    with pytest.raises(mo.MosaicInputError, match="do not exist"):
        mo.refine_schedule(starts, "k0", fake_split, [0, 5])


# --- wiring ---------------------------------------------------------------


def test_both_design_functions_cap_their_container_count() -> None:
    """The platform-side half of the limit.

    `max_containers` is captured in modal's lazy function definition rather
    than exposed on the local object, so it is asserted on the source -- the
    same way the module's `retries=0` is. Without it, a second dispatch by
    hand could put more GPUs in flight than the workspace has.
    """
    source = MODULE_PATH.read_text()
    assert source.count("max_containers=MAX_CONCURRENT_GPUS") == 2
    assert mo.MAX_CONCURRENT_GPUS == 10
    for stage in ("def generate(", "def refine("):
        head = source.split(stage, 1)[0]
        assert "max_containers=MAX_CONCURRENT_GPUS" in head.rsplit("@app.function(", 1)[-1], stage


def test_pending_poll_is_the_builtin_timeout_not_modals() -> None:
    import modal

    assert mo.PENDING_ERRORS == (TimeoutError,)
    assert not issubclass(modal.exception.TimeoutError, TimeoutError)


def test_detach_is_read_off_the_modal_run_command_line() -> None:
    assert mo.detached_from_argv(["modal", "run", "--detach", "modal/app_mosaic.py"])
    assert not mo.detached_from_argv(["modal", "run", "modal/app_mosaic.py"])
    with pytest.raises(SystemExit, match="attached"):
        mo.require_detached(False, ["modal", "run", "modal/app_mosaic.py"])


# --- the run store --------------------------------------------------------


def _design(seq: str = "AAAA", **metrics: float) -> Any:
    return mo.DesignResult(
        sequence=seq,
        origin="refine:seed",
        metrics=metrics or {"objective": 1.5},
        structure_text="ATOM\n",
        structure_format="pdb",
    )


def test_a_shards_designs_round_trip_through_the_run_store() -> None:
    designs = [_design("AAAA", objective=1.0), _design("CCCC", objective=2.0)]
    back = mo.results_from_json(mo.results_to_json(designs))
    assert back == designs


def test_persist_shard_results_renames_into_place(tmp_path: Path) -> None:
    committed: list[int] = []
    path = Path(
        mo.persist_shard_results(
            [_design()], "run-1", "refine-00of02", root=tmp_path, commit=lambda: committed.append(1)
        )
    )
    assert path == tmp_path / mo.RUNS_SUBDIR / "run-1" / "refine-00of02.json"
    assert path.exists()
    assert not list(path.parent.glob("*.part"))
    assert committed == [1]
    assert len(mo.results_from_json(path.read_text())) == 1


def test_store_ids_cannot_escape_the_run_directory() -> None:
    for bad in ("../x", "a/b", "", "/abs"):
        with pytest.raises(mo.MosaicInputError):
            mo.safe_store_id(bad, field="run_id")


class FakeEntry:
    def __init__(self, path: str) -> None:
        self.path = path
        self.type = "FILE"


class FakeVolume:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def listdir(self, path: str, recursive: bool = False) -> list[FakeEntry]:
        hits = [
            FakeEntry(p)
            for p in sorted(self.files)
            if p == path or p.startswith(path.rstrip("/") + "/")
        ]
        if not hits:
            raise FileNotFoundError(path)
        return hits

    def read_file(self, path: str):
        yield self.files[path]

    def commit(self) -> None:
        pass


def test_completed_records_ignore_a_half_written_shard() -> None:
    vol = FakeVolume(
        {
            "runs/run-1/refine-00of02.json": b"[]",
            "runs/run-1/refine-01of02.json.part": b"[",
        }
    )
    records = mo.completed_shard_records("run-1", vol=vol, echo=lambda _: None)
    assert list(records) == ["refine-00of02"]


def test_completed_records_are_empty_for_an_unknown_run() -> None:
    assert mo.completed_shard_records("run-404", vol=FakeVolume({}), echo=lambda _: None) == {}


# --- the dispatch window --------------------------------------------------


class FakeCall:
    def __init__(self, shard_id: str, results: Any, polls: int = 1, error: BaseException | None = None):
        self.object_id = f"fc-{shard_id}"
        self._results = results
        self._polls = polls
        self._error = error
        self.gets = 0

    def get(self, timeout: float | None = None, **_: Any) -> Any:
        self.gets += 1
        if self.gets < self._polls:
            raise TimeoutError("not finished yet")
        if self._error is not None:
            raise self._error
        return self._results


def test_the_window_is_never_wider_than_the_gpu_limit() -> None:
    plan = mo.plan_mosaic_shards("refine", 24, items_per_shard=1, max_shards=24)
    assert len(plan) == 24
    inflight = 0
    peak = 0

    def spawn(shard: Any) -> Any:
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        return FakeCall(shard.shard_id, [_design()], polls=2)

    def persist(shard: Any, results: Any) -> None:
        nonlocal inflight
        inflight -= 1

    states = mo.run_mosaic_shards(
        plan,
        spawn=spawn,
        persist=persist,
        max_concurrency=10,
        echo=lambda _: None,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert all(s.status == "done" for s in states)
    assert peak <= 10


def test_one_failed_shard_does_not_take_the_others_down() -> None:
    plan = mo.plan_mosaic_shards("refine", 6, items_per_shard=2)

    def spawn(shard: Any) -> Any:
        error = RuntimeError("XLA OOM") if shard.index == 1 else None
        return FakeCall(shard.shard_id, [_design()], error=error)

    persisted: list[str] = []
    states = mo.run_mosaic_shards(
        plan,
        spawn=spawn,
        persist=lambda s, r: persisted.append(s.shard_id),
        echo=lambda _: None,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert [s.status for s in states] == ["done", "failed", "done"]
    assert "XLA OOM" in states[1].error
    assert persisted == ["refine-00of03", "refine-02of03"]


def test_an_expired_result_points_at_the_run_store() -> None:
    import modal

    plan = mo.plan_mosaic_shards("refine", 2, items_per_shard=2)
    states = mo.run_mosaic_shards(
        plan,
        spawn=lambda s: FakeCall(s.shard_id, None, error=modal.exception.OutputExpiredError("gone")),
        persist=lambda s, r: None,
        echo=lambda _: None,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert states[0].status == "failed"
    assert mo.VOLUME_NAME in states[0].error
    assert "--collect-only" in states[0].error


# --- the driver, end to end with the remote call injected -----------------


class FakeStage:
    """Records every spawn and returns one design per item."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def spawn(self, **kwargs: Any) -> FakeCall:
        self.calls.append(kwargs)
        indices = kwargs.get("sample_indices") or kwargs.get("start_indices") or [0]
        shard_id = kwargs["shard_id"]
        designs = [
            _design(f"SEQ{i:03d}", **{
                "objective": float(i),
                ("sample_index" if "sample_indices" in kwargs else "start_index"): float(i),
            })
            for i in indices
        ]
        return FakeCall(shard_id, designs)


def _run(monkeypatch: Any, tmp_path: Path, **kwargs: Any) -> FakeStage:
    fake = FakeStage()
    mode = kwargs.get("mode", "refine")
    monkeypatch.setattr(getattr(mo, "generate" if mode == "generate" else "refine"), "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", FakeVolume({}))
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        allow_attached=True,
        **kwargs,
    )
    return fake


def test_generate_is_split_across_containers(monkeypatch, tmp_path, capsys) -> None:
    fake = _run(monkeypatch, tmp_path, mode="generate", num_samples=16)
    capsys.readouterr()
    assert len(fake.calls) == 2
    assert [c["shard_id"] for c in fake.calls] == ["generate-00of02", "generate-01of02"]
    # every sample runs exactly once, and each shard is told the run's total
    seen = [i for c in fake.calls for i in c["sample_indices"]]
    assert sorted(seen) == list(range(16))
    assert {c["num_samples_total"] for c in fake.calls} == {16}
    assert [c["num_samples"] for c in fake.calls] == [8, 8]


def test_refine_is_split_across_containers_and_every_shard_gets_every_seed(
    monkeypatch, tmp_path, capsys
) -> None:
    fake = _run(monkeypatch, tmp_path, mode="refine", n_denovo=8)
    capsys.readouterr()
    assert len(fake.calls) == 2
    seen = [i for c in fake.calls for i in c["start_indices"]]
    assert sorted(seen) == list(range(8))
    # n_denovo is the whole run's, not the shard's: the chain is replayed
    assert {c["n_denovo"] for c in fake.calls} == {8}


def test_the_driver_writes_each_shard_and_the_merged_table(monkeypatch, tmp_path, capsys) -> None:
    _run(monkeypatch, tmp_path, mode="generate", num_samples=16)
    capsys.readouterr()
    stage = tmp_path / "pdl1_demo" / "generate"
    shards = sorted(p.name for p in (stage / "shards").iterdir())
    assert shards == ["generate-00of02", "generate-01of02"]
    assert (stage / "shards" / "generate-00of02" / "metrics.json").exists()
    merged = json.loads((stage / "metrics.json").read_text())
    assert len(merged) == 16
    assert [row["sample_index"] for row in merged] == [float(i) for i in range(16)]
    assert {row["shard_id"] for row in merged} == set(shards)

    manifest = json.loads((stage / "manifest.json").read_text())
    assert manifest["mode"] == "generate"
    assert manifest["n_items"] == 16
    assert [s["status"] for s in manifest["shards"]] == ["done", "done"]


def test_one_shard_reproduces_the_single_container_dispatch(monkeypatch, tmp_path, capsys) -> None:
    fake = _run(monkeypatch, tmp_path, mode="generate", num_samples=16, shards=1)
    capsys.readouterr()
    assert len(fake.calls) == 1
    assert fake.calls[0]["sample_indices"] == list(range(16))
    assert fake.calls[0]["num_samples"] == 16


def test_the_driver_refuses_to_start_attached(monkeypatch, tmp_path) -> None:
    fake = FakeStage()
    monkeypatch.setattr(mo.refine, "spawn", fake.spawn)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "modal/app_mosaic.py"])
    with pytest.raises(SystemExit, match="attached"):
        mo.dispatch(config=CONFIG, out=str(tmp_path), n_denovo=4)
    assert fake.calls == []


def test_a_failed_shard_fails_the_run_and_keeps_the_rest(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeStage()

    def spawn(**kwargs: Any) -> Any:
        call = fake.spawn(**kwargs)
        if kwargs["shard_id"] == "refine-01of02":
            return FakeCall(kwargs["shard_id"], None, error=RuntimeError("XLA OOM"))
        return call

    monkeypatch.setattr(mo.refine, "spawn", spawn)
    monkeypatch.setattr(mo, "volume", FakeVolume({}))
    with pytest.raises(SystemExit) as excinfo:
        mo.dispatch(config=CONFIG, out=str(tmp_path), n_denovo=8, allow_attached=True)
    message = str(excinfo.value)
    capsys.readouterr()
    assert "refine-01of02: RuntimeError: XLA OOM" in message
    assert "--run-id" in message
    stage = tmp_path / "pdl1_demo" / "refine"
    assert sorted(p.name for p in (stage / "shards").iterdir()) == ["refine-00of02"]
    assert len(json.loads((stage / "metrics.json").read_text())) == 4


def test_resume_skips_the_shards_already_in_the_run_store(monkeypatch, tmp_path, capsys) -> None:
    kept = mo.results_to_json([_design("KEPT", start_index=0.0)]).encode()
    vol = FakeVolume({"runs/run-9/refine-00of02.json": kept})
    fake = FakeStage()
    monkeypatch.setattr(mo.refine, "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", vol)
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        n_denovo=8,
        run_id="run-9",
        allow_attached=True,
    )
    capsys.readouterr()
    assert [c["shard_id"] for c in fake.calls] == ["refine-01of02"]
    manifest = json.loads((tmp_path / "pdl1_demo" / "refine" / "manifest.json").read_text())
    assert [s["status"] for s in manifest["shards"]] == ["reused", "done"]
    merged = json.loads((tmp_path / "pdl1_demo" / "refine" / "metrics.json").read_text())
    assert any(row["sequence"] == "KEPT" for row in merged)


def test_collect_only_fetches_without_dispatching(monkeypatch, tmp_path, capsys) -> None:
    kept = mo.results_to_json([_design("KEPT")]).encode()
    vol = FakeVolume({"runs/run-9/refine-00of01.json": kept})
    fake = FakeStage()
    monkeypatch.setattr(mo.refine, "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", vol)
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        run_id="run-9",
        collect_only=True,
    )
    out = capsys.readouterr().out
    assert fake.calls == []
    assert "1 finished shard(s)" in out
    merged = json.loads((tmp_path / "pdl1_demo" / "refine" / "metrics.json").read_text())
    assert [row["sequence"] for row in merged] == ["KEPT"]


def test_collect_only_needs_a_run_id(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(mo, "volume", FakeVolume({}))
    with pytest.raises(SystemExit, match="needs --run-id"):
        mo.dispatch(config=CONFIG, out=str(tmp_path), collect_only=True)


def test_an_unknown_mode_is_refused_before_anything_is_dispatched(monkeypatch, tmp_path) -> None:
    fake = FakeStage()
    monkeypatch.setattr(mo.refine, "spawn", fake.spawn)
    with pytest.raises(SystemExit, match="unknown mode"):
        mo.dispatch(config=CONFIG, out=str(tmp_path), mode="polish", allow_attached=True)
    assert fake.calls == []


# --- regressions found in review ------------------------------------------


def test_resuming_one_shard_keeps_the_whole_merged_table(monkeypatch, tmp_path, capsys) -> None:
    """Re-running one shard of a run must not truncate the stage's table."""
    kept = mo.results_to_json(
        [_design("KEPT0", sample_index=0.0), _design("KEPT1", sample_index=1.0)]
    ).encode()
    vol = FakeVolume({"runs/run-9/generate-00of02.json": kept})
    fake = FakeStage()
    monkeypatch.setattr(mo.generate, "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", vol)
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        mode="generate",
        num_samples=16,
        run_id="run-9",
        only_shards="generate-01of02",
        allow_attached=True,
    )
    out = capsys.readouterr().out
    assert [c["shard_id"] for c in fake.calls] == ["generate-01of02"]
    merged = json.loads((tmp_path / "pdl1_demo" / "generate" / "metrics.json").read_text())
    assert {row["shard_id"] for row in merged} == {"generate-00of02", "generate-01of02"}
    assert any(row["sequence"] == "KEPT0" for row in merged)
    assert "the rest of run" in out.lower()


def test_only_shards_without_a_run_id_says_the_table_will_be_partial(
    monkeypatch, tmp_path, capsys
) -> None:
    fake = FakeStage()
    monkeypatch.setattr(mo.generate, "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", FakeVolume({}))
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        mode="generate",
        num_samples=16,
        only_shards="generate-01of02",
        allow_attached=True,
    )
    out = capsys.readouterr().out
    assert [c["shard_id"] for c in fake.calls] == ["generate-01of02"]
    assert "only the selected shard(s)" in out
    assert "never run" in out
    manifest = json.loads((tmp_path / "pdl1_demo" / "generate" / "manifest.json").read_text())
    statuses = {s["shard_id"]: s["status"] for s in manifest["shards"]}
    assert statuses == {"generate-00of02": "skipped", "generate-01of02": "done"}


def test_a_named_shard_is_re_run_even_if_the_run_store_has_it(monkeypatch, tmp_path, capsys) -> None:
    kept = mo.results_to_json([_design("OLD", sample_index=0.0)]).encode()
    vol = FakeVolume({"runs/run-9/generate-00of02.json": kept})
    fake = FakeStage()
    monkeypatch.setattr(mo.generate, "spawn", fake.spawn)
    monkeypatch.setattr(mo, "volume", vol)
    mo.dispatch(
        config=CONFIG,
        out=str(tmp_path),
        mode="generate",
        num_samples=16,
        run_id="run-9",
        only_shards="generate-00of02",
        allow_attached=True,
    )
    capsys.readouterr()
    assert [c["shard_id"] for c in fake.calls] == ["generate-00of02"]


def test_a_dry_run_plans_without_detaching_or_dispatching(monkeypatch, tmp_path, capsys) -> None:
    """The free escape hatch: no detachment needed because nothing is spent."""
    fake = FakeStage()
    monkeypatch.setattr(mo.generate, "spawn", fake.spawn)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "modal/app_mosaic.py"])
    warmed: list[int] = []
    monkeypatch.setattr(mo.warm_weights, "remote", lambda *a, **k: warmed.append(1))
    mo.dispatch(
        config=CONFIG, out=str(tmp_path), mode="generate", num_samples=16, dry_run=True
    )
    out = capsys.readouterr().out
    assert fake.calls == []
    assert warmed == []
    assert "nothing dispatched" in out
    assert "generate-00of02" in out


def test_warm_does_not_bill_a_gpu_before_the_detachment_refusal(monkeypatch, tmp_path) -> None:
    """--warm costs money, so it must come after the refusal, not before."""
    fake = FakeStage()
    monkeypatch.setattr(mo.refine, "spawn", fake.spawn)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "modal/app_mosaic.py"])
    warmed: list[int] = []
    monkeypatch.setattr(mo.warm_weights, "remote", lambda *a, **k: warmed.append(1))
    with pytest.raises(SystemExit, match="attached"):
        mo.dispatch(config=CONFIG, out=str(tmp_path), n_denovo=4, warm=True)
    assert warmed == []
    assert fake.calls == []


def test_the_documented_commands_are_detached() -> None:
    """Both docstrings used to show commands that now always exit [FAIL]."""
    source = MODULE_PATH.read_text()
    module_doc = source.split('"""', 2)[1]
    dispatch_doc = mo.dispatch.__doc__ or ""
    for doc in (module_doc, dispatch_doc):
        for line in doc.splitlines():
            stripped = line.strip()
            if stripped.startswith("modal run") and "app_mosaic.py" in stripped:
                assert "--detach" in stripped or "--dry-run" in line, stripped


def test_a_transient_poll_failure_is_retried_not_treated_as_a_dead_shard() -> None:
    plan = mo.plan_mosaic_shards("refine", 2, items_per_shard=2)

    class Flaky(FakeCall):
        def get(self, timeout: float | None = None, **_: Any) -> Any:
            self.gets += 1
            if self.gets <= 2:
                raise ConnectionError("connection reset by peer")
            return self._results

    call = Flaky(plan[0].shard_id, [_design()])
    lines: list[str] = []
    states = mo.run_mosaic_shards(
        plan,
        spawn=lambda s: call,
        persist=lambda s, r: None,
        echo=lines.append,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert states[0].status == "done"
    assert sum("retrying" in line for line in lines) == 2


def test_the_manifest_written_as_a_shard_lands_calls_that_shard_done(tmp_path) -> None:
    plan = mo.plan_mosaic_shards("refine", 4, items_per_shard=2)
    seen: list[dict[str, str]] = []
    states: list[Any] = []

    mo.run_mosaic_shards(
        plan,
        spawn=lambda s: FakeCall(s.shard_id, [_design()]),
        persist=lambda s, r: seen.append({st.shard_id: st.status for st in states}),
        states_out=states,
        echo=lambda _: None,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert seen[0]["refine-00of02"] == "done"


# --- regressions found verifying the fixes --------------------------------


def test_re_running_a_shard_replaces_its_structures(tmp_path) -> None:
    """A second attempt that keeps fewer designs must not leave orphans.

    metrics.json is rewritten wholesale, so a structure file from the earlier
    attempt would sit in the shard directory with nothing referring to it: a
    design that looks shipped and is in no table.
    """
    first = [_design("AAAA"), _design("CCCC"), _design("DDDD")]
    mo._write_results(first, tmp_path / "refine-00of01")
    assert len(list((tmp_path / "refine-00of01").glob("*.pdb"))) == 3

    mo._write_results([_design("EEEE")], tmp_path / "refine-00of01")
    structures = sorted(p.name for p in (tmp_path / "refine-00of01").glob("*.pdb"))
    assert len(structures) == 1
    rows = json.loads((tmp_path / "refine-00of01" / "metrics.json").read_text())
    assert [row["sequence"] for row in rows] == ["EEEE"]
    # every structure named in the table exists, and nothing else does
    assert structures == [Path(rows[0]["structure"]).name]


def test_a_remote_oserror_fails_the_shard_at_once() -> None:
    plan = mo.plan_mosaic_shards("refine", 2, items_per_shard=2)
    call = FakeCall(
        plan[0].shard_id, None, error=FileNotFoundError(2, "No such file", "mosaic")
    )
    states = mo.run_mosaic_shards(
        plan,
        spawn=lambda s: call,
        persist=lambda s, r: None,
        echo=lambda _: None,
        sleep=lambda _: None,
        poll_interval_s=0.0,
    )
    assert states[0].status == "failed"
    assert call.gets == 1, "a remote failure was retried"
    assert "may still be running" not in states[0].error


def test_only_transport_errors_are_treated_as_transient() -> None:
    assert OSError not in mo.TRANSIENT_POLL_ERRORS
    assert ConnectionError in mo.TRANSIENT_POLL_ERRORS
    source = MODULE_PATH.read_text()
    loop = source.split("for shard_id, call in list(inflight.items()):", 1)[1]
    assert loop.index("except PENDING_ERRORS") < loop.index("except TRANSIENT_POLL_ERRORS")
