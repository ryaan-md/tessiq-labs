#!/usr/bin/env python3
"""Measure the generator dispatch layer: wall-clock and cost, before and after.

    make bench-dispatch
    .venv/bin/python tests/bench_dispatch.py --config targets/pdl1.yaml

What this measures, exactly
--------------------------
The real scheduler. `modal/app_boltzgen.py::run_shards` is driven end to end
for each arm -- the same function a campaign runs -- with two things replaced:

  * the GPU call, by a stand-in whose duration comes from the cost model below
  * the clock, by a virtual one, so an eighty-minute campaign is measured in
    milliseconds and the result is exact instead of noisy

So the wall-clock numbers are a measurement of the queueing, the dispatch
window and the shard plan, on identical workloads. They are NOT a measurement
of BoltzGen: how long a container takes comes from the model, not from an
H100. Confirming the model against a real run costs money and needs
`make boltzgen`; the numbers printed here are the part that can be measured
for free, and they are the part this change is responsible for.

The arms, which are the before and after
----------------------------------------
    sequential   one container per format, one format at a time.
                 This is what the dispatch layer did before this change:
                 `for b in bundles: run_design.remote(...)`, which blocks.
    concurrent   one container per format, all formats at once.
    sharded      formats at once AND each format split across containers --
                 the plan that ships, which is why the two are reported
                 separately: the second step is the larger win.

The cost model
--------------
One container costs `container_start_s + per_design_s * designs`. It is
calibrated so that the `sequential` arm reproduces the pilot observation this
work started from -- roughly twenty minutes for one 120-design format -- and
the calibration is on the command line (`--pilot-designs`,
`--pilot-minutes`, `--container-start-s`) so it can be re-stated rather than
believed.

`--container-start-s` is the one number that is assumed rather than observed:
it stands for the image pull, the weight-volume mount (~6 GB of Boltz
artifacts on the pinned release) and the model load. The wall-clock result is insensitive to it; the cost-per-design result
is directly proportional to the *extra* starts that sharding adds, which is
why that figure is reported rather than claimed to be unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# modal.com/pricing, read 2026-11-29: Nvidia H100 SXM5 at $0.001097/second.
# Modal bills per second of container lifetime, start-up included, which is
# why the model charges for container_start_s too.
USD_PER_GPU_HOUR = 3.95


def _load_app() -> Any:
    path = REPO_ROOT / "modal" / "app_boltzgen.py"
    spec = importlib.util.spec_from_file_location("tessiq_app_boltzgen_bench", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bg = _load_app()


@dataclass
class Model:
    """What one container costs, in seconds of its own life."""

    container_start_s: float
    per_design_s: float

    def duration(self, designs: int) -> float:
        return self.container_start_s + self.per_design_s * designs


class Clock:
    """A virtual clock. `sleep` is the only thing that moves time."""

    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))


class ModelledCall:
    """A FunctionCall stand-in that finishes when the virtual clock says so."""

    def __init__(self, shard_id: str, clock: Clock, duration: float) -> None:
        self.object_id = f"bench-{shard_id}"
        self._clock = clock
        self._duration = duration
        self._finish_at = clock.now() + duration

    def get(self, timeout: float | None = None, **_: Any) -> dict[str, Any]:
        if self._clock.now() < self._finish_at:
            raise TimeoutError("not finished yet")
        return {
            "elapsed_s": self._duration,
            "function_s": self._duration,
            "n_metrics_rows": 0,
            "n_ranked": 0,
        }


@dataclass
class Arm:
    name: str
    note: str
    n_shards: int
    max_concurrency: int
    designs: int
    wall_clock_s: float
    gpu_s: float
    largest_shard_designs: int
    shard_sizes: list[int] = field(default_factory=list)

    @property
    def gpu_s_per_design(self) -> float:
        return self.gpu_s / self.designs

    def usd(self, rate: float) -> float:
        return self.gpu_s * rate / 3600.0


def measure(
    name: str,
    note: str,
    plans: list[Any],
    *,
    max_concurrency: int,
    model: Model,
    poll_interval_s: float,
) -> Arm:
    clock = Clock()

    def spawn(plan: Any) -> ModelledCall:
        return ModelledCall(plan.shard_id, clock, model.duration(plan.num_designs))

    states = bg.run_shards(
        plans,
        spawn=spawn,
        persist=lambda plan, result: None,
        max_concurrency=max_concurrency,
        poll_interval_s=poll_interval_s,
        heartbeat_s=float("inf"),
        echo=lambda line: None,
        sleep=clock.sleep,
        now=clock.now,
    )
    failed = [s for s in states if s.status != "done"]
    if failed:
        raise SystemExit(f"[FAIL] bench arm {name} did not complete: {failed}")
    return Arm(
        name=name,
        note=note,
        n_shards=len(plans),
        max_concurrency=max_concurrency,
        designs=sum(p.num_designs for p in plans),
        wall_clock_s=clock.now(),
        gpu_s=sum(s.function_s for s in states),
        largest_shard_designs=max(p.num_designs for p in plans),
        shard_sizes=[p.num_designs for p in plans],
    )


def campaign_requests(config: str) -> tuple[str, list[tuple[str, str, int, int]]]:
    """The real workload, read out of the campaign YAML.

    Both arms are measured on this, which is the point: a before number and
    an after number on different work would say nothing.
    """
    sys.path.insert(0, str(REPO_ROOT / "pipeline"))
    from config import load_config  # noqa: PLC0415

    path = Path(config)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = load_config(path)
    requests: list[tuple[str, str, int, int]] = []
    for spec in cfg.binders:
        n = int(spec.n_designs)
        requests.append(
            (
                spec.format,
                bg.protocol_for_format(spec.format),
                n,
                min(n, int(cfg.n_final)),
            )
        )
    return cfg.name, requests


def render(arms: list[Arm], *, model: Model, rate: float, campaign: str) -> str:
    base = arms[0]
    lines = [
        f"Dispatch measurement: {campaign}",
        f"  workload          {base.designs} designs across "
        f"{len(base.shard_sizes)} format(s), identical in every arm",
        f"  cost model        {model.container_start_s:.0f}s container start "
        f"+ {model.per_design_s:.2f}s/design",
        f"  H100 rate         ${rate:.2f}/GPU-hour (modal.com/pricing)",
        "",
        f"{'arm':<12} {'shards':>6} {'at once':>7} {'wall clock':>12} "
        f"{'speed-up':>9} {'GPU-hours':>10} {'GPU-s/design':>13} {'USD':>8}",
    ]
    for arm in arms:
        lines.append(
            f"{arm.name:<12} {arm.n_shards:>6} {arm.max_concurrency:>7} "
            f"{arm.wall_clock_s / 60:>9.1f} min "
            f"{base.wall_clock_s / arm.wall_clock_s:>8.2f}x "
            f"{arm.gpu_s / 3600:>10.2f} {arm.gpu_s_per_design:>13.2f} "
            f"{arm.usd(rate):>8.2f}"
        )
    lines.append("")
    for arm in arms:
        lines.append(f"  {arm.name:<12} {arm.note}")
        lines.append(f"               shard sizes {arm.shard_sizes}")
    final = arms[-1]
    lines += [
        "",
        f"before -> after: {base.wall_clock_s / 60:.1f} min -> "
        f"{final.wall_clock_s / 60:.1f} min "
        f"({base.wall_clock_s / final.wall_clock_s:.2f}x faster), "
        f"cost per design {base.gpu_s_per_design:.2f} -> "
        f"{final.gpu_s_per_design:.2f} GPU-seconds "
        f"(${base.usd(rate) / base.designs:.4f} -> "
        f"${final.usd(rate) / final.designs:.4f} per design)",
        "",
        "The same total GPU work is done in every arm; sharding adds "
        f"{final.n_shards - base.n_shards} extra container start(s), which is "
        "the whole of the cost difference.",
    ]
    return "\n".join(lines)


def markdown(arms: list[Arm], *, rate: float) -> str:
    base = arms[0]
    out = [
        "| arm | shards | at once | wall clock | speed-up | GPU-hours | GPU-s/design | USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        out.append(
            f"| {arm.name} | {arm.n_shards} | {arm.max_concurrency} | "
            f"{arm.wall_clock_s / 60:.1f} min | "
            f"{base.wall_clock_s / arm.wall_clock_s:.2f}x | "
            f"{arm.gpu_s / 3600:.2f} | {arm.gpu_s_per_design:.2f} | "
            f"${arm.usd(rate):.2f} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="targets/pdl1.yaml")
    parser.add_argument(
        "--pilot-designs",
        type=int,
        default=120,
        help="designs in the pilot observation used to calibrate the model",
    )
    parser.add_argument(
        "--pilot-minutes",
        type=float,
        default=20.0,
        help="wall-clock minutes that pilot run took for one format",
    )
    parser.add_argument(
        "--container-start-s",
        type=float,
        default=120.0,
        help="assumed container start: image pull, weight mount, model load",
    )
    parser.add_argument("--max-concurrency", type=int, default=bg.MAX_CONCURRENT_GPUS)
    parser.add_argument("--designs-per-shard", type=int, default=bg.DESIGNS_PER_SHARD)
    parser.add_argument(
        "--poll-interval-s",
        type=float,
        default=bg.POLL_INTERVAL_S,
        help="the dispatcher's poll interval, which sets the measurement's resolution",
    )
    parser.add_argument("--usd-per-gpu-hour", type=float, default=USD_PER_GPU_HOUR)
    parser.add_argument(
        "--out",
        default="",
        help="directory to write bench.json and bench.md into (optional)",
    )
    args = parser.parse_args(argv)

    pilot_s = args.pilot_minutes * 60.0
    if pilot_s <= args.container_start_s:
        raise SystemExit(
            f"[FAIL] the pilot run ({pilot_s:.0f}s) cannot be shorter than the "
            f"container start ({args.container_start_s:.0f}s)"
        )
    model = Model(
        container_start_s=args.container_start_s,
        per_design_s=(pilot_s - args.container_start_s) / args.pilot_designs,
    )

    campaign, requests = campaign_requests(args.config)
    sequential_plan = bg.plan_shards(requests, shards_per_format=1)
    sharded_plan = bg.plan_shards(
        requests,
        max_shards=args.max_concurrency,
        designs_per_shard=args.designs_per_shard,
    )

    arms = [
        measure(
            "sequential",
            "one container per format, one at a time -- the dispatch layer before this change",
            sequential_plan,
            max_concurrency=1,
            model=model,
            poll_interval_s=args.poll_interval_s,
        ),
        measure(
            "concurrent",
            "one container per format, all formats at once",
            sequential_plan,
            max_concurrency=args.max_concurrency,
            model=model,
            poll_interval_s=args.poll_interval_s,
        ),
        measure(
            "sharded",
            "formats at once and each format split across containers -- what ships",
            sharded_plan,
            max_concurrency=args.max_concurrency,
            model=model,
            poll_interval_s=args.poll_interval_s,
        ),
    ]

    # The arms are only comparable if they are the same workload.
    designs = {arm.designs for arm in arms}
    if len(designs) != 1:
        raise SystemExit(f"[FAIL] arms measured different workloads: {designs}")

    print(render(arms, model=model, rate=args.usd_per_gpu_hour, campaign=campaign))

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "campaign": campaign,
            "config": args.config,
            "model": {
                "container_start_s": model.container_start_s,
                "per_design_s": model.per_design_s,
                "calibrated_from": {
                    "pilot_designs": args.pilot_designs,
                    "pilot_minutes": args.pilot_minutes,
                },
            },
            "usd_per_gpu_hour": args.usd_per_gpu_hour,
            "poll_interval_s": args.poll_interval_s,
            "arms": [
                {
                    "name": arm.name,
                    "note": arm.note,
                    "n_shards": arm.n_shards,
                    "max_concurrency": arm.max_concurrency,
                    "designs": arm.designs,
                    "wall_clock_s": arm.wall_clock_s,
                    "wall_clock_min": arm.wall_clock_s / 60.0,
                    "gpu_s": arm.gpu_s,
                    "gpu_hours": arm.gpu_s / 3600.0,
                    "gpu_s_per_design": arm.gpu_s_per_design,
                    "usd": arm.usd(args.usd_per_gpu_hour),
                    "usd_per_design": arm.usd(args.usd_per_gpu_hour) / arm.designs,
                    "largest_shard_designs": arm.largest_shard_designs,
                    "shard_sizes": arm.shard_sizes,
                }
                for arm in arms
            ],
        }
        (out_dir / "bench.json").write_text(json.dumps(payload, indent=2))
        (out_dir / "bench.md").write_text(
            markdown(arms, rate=args.usd_per_gpu_hour) + "\n"
        )
        print(f"\nwrote {out_dir / 'bench.json'} and {out_dir / 'bench.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
