"""The generation budget: derived from a measurement, not chosen.

What these tests are for. A campaign's candidate count used to be three
absolute `n_designs` numbers written by hand, and the number that should set
them -- the fraction of generated candidates that survive the whole filter
cascade -- lived nowhere. The pilot measured it (10 survivors out of 219), so
the count is now arithmetic over that rate, and the rate is a single line in
the campaign YAML.

So the things worth pinning are:

  * the arithmetic, including that every share is an exact integer rather than
    something a float rounding rule produced
  * that editing the survival rate alone moves the whole budget, because that
    is the operation this exists for -- a retuned cascade raises the rate and
    the budget must fall without anyone re-deriving it
  * that the two ways of stating scale cannot both be in force at once
  * that the budget is not silently truncated downstream: BoltzGen's own
    ranked-set cut used to default to `n_final`, which sizes the SUBMITTED set,
    so raising the generation budget would not have raised the number of
    candidates the cascade ever saw
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from config import (  # noqa: E402
    BudgetSpec,
    ConfigError,
    apportion,
    load_config,
)
import specgen  # noqa: E402
import validate_target as vt  # noqa: E402


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bg = _load_module("tessiq_app_boltzgen_budget", REPO_ROOT / "modal" / "app_boltzgen.py")
mo = _load_module("tessiq_app_mosaic_budget", REPO_ROOT / "modal" / "app_mosaic.py")

PDL1 = REPO_ROOT / "targets" / "pdl1.yaml"
CAMPAIGN = REPO_ROOT / "targets" / "campaign.yaml"


# --- the apportionment ------------------------------------------------------


def test_apportionment_sums_to_the_total_whatever_the_weights() -> None:
    """A split that loses or invents a design would mis-state the budget."""
    for total in (0, 1, 7, 20, 653, 660, 1000):
        for weights in ([9, 1], [5, 2, 2], [1, 1, 1], [7], [3, 0, 1]):
            shares = apportion(total, weights)
            assert sum(shares) == total, (total, weights, shares)
            assert len(shares) == len(weights)
            assert all(s >= 0 for s in shares)


def test_apportionment_gives_a_zero_weight_nothing() -> None:
    assert apportion(100, [1, 0, 1]) == [50, 0, 50]


def test_apportionment_breaks_ties_by_position_not_by_float_luck() -> None:
    """Re-ordering formats must not move a design between them silently."""
    assert apportion(10, [1, 1, 1]) == [4, 3, 3]
    assert apportion(100, [1, 1, 1]) == [34, 33, 33]


def test_apportionment_refuses_an_empty_or_zero_basis() -> None:
    with pytest.raises(ConfigError, match="empty weight list"):
        apportion(10, [])
    with pytest.raises(ConfigError, match="all zero"):
        apportion(10, [0, 0])
    with pytest.raises(ConfigError, match=">= 0"):
        apportion(10, [1, -1])


# --- the arithmetic ---------------------------------------------------------


def test_the_budget_is_the_pilots_arithmetic() -> None:
    """ceil(20 x 1.5 / 0.046) = 653, rounded up to 660 for exact shares."""
    b = BudgetSpec(survival_rate=0.046)
    assert b.required == 653
    assert b.total == 660
    assert b.shares == {"boltzgen": 594, "mosaic": 66}
    assert sum(b.shares.values()) == b.total
    assert b.expected_survivors == pytest.approx(30.36)


def test_the_total_is_rounded_up_so_every_share_is_an_exact_integer() -> None:
    """The reason `total` is not just `required`: no rounding rule to recover.

    Each path share is `total * weight / sum(weights)`, so rounding the total
    up to a multiple of the weight sum makes every share land exactly. If it
    did not, a reader checking the budget by hand would get a different number
    from the one the pipeline uses.
    """
    for rate in (0.046, 0.0457, 0.02, 0.09, 0.15, 0.5, 1.0):
        b = BudgetSpec(survival_rate=rate)
        step = sum(b.paths.values())
        assert b.total % step == 0
        assert b.total >= b.required
        assert b.total - b.required < step
        # exact, not apportioned-with-a-remainder
        for name, weight in b.paths.items():
            assert b.share(name) * step == b.total * weight


def test_a_better_survival_rate_shrinks_the_budget() -> None:
    """The operation this block exists for: one edit when the retune lands."""
    before = BudgetSpec(survival_rate=0.046)
    after = BudgetSpec(survival_rate=0.092)
    assert after.total < before.total
    # twice the survival rate, half the candidates (to the rounding step)
    assert after.total == pytest.approx(before.total / 2, abs=sum(after.paths.values()))
    assert after.expected_survivors >= after.shortlist


def test_the_budget_always_expects_more_survivors_than_the_shortlist() -> None:
    """Headroom is the point; a budget that expects exactly 20 misses half the time."""
    for rate in (0.01, 0.046, 0.1, 0.33, 0.8):
        b = BudgetSpec(survival_rate=rate)
        assert b.expected_survivors >= b.shortlist * b.headroom - 1e-9


def test_the_budget_states_its_own_arithmetic() -> None:
    text = BudgetSpec(survival_rate=0.046).explain()
    assert "660" in text and "0.046" in text and "653" in text
    assert "boltzgen 594" in text and "mosaic 66" in text


def test_the_budget_refuses_inputs_that_would_make_it_meaningless() -> None:
    with pytest.raises(ConfigError, match="survival_rate"):
        BudgetSpec(survival_rate=0.0)
    with pytest.raises(ConfigError, match="survival_rate"):
        BudgetSpec(survival_rate=4.6)  # a percentage, not a fraction
    with pytest.raises(ConfigError, match="headroom"):
        BudgetSpec(survival_rate=0.046, headroom=0.5)
    with pytest.raises(ConfigError, match="shortlist"):
        BudgetSpec(survival_rate=0.046, shortlist=0)
    with pytest.raises(ConfigError, match="unknown generation path"):
        BudgetSpec(survival_rate=0.046, paths={"rosetta": 1})
    with pytest.raises(ConfigError, match="all zero"):
        BudgetSpec(survival_rate=0.046, paths={"boltzgen": 0})
    with pytest.raises(ConfigError, match="plain integer"):
        BudgetSpec(survival_rate=0.046, paths={"boltzgen": 0.9, "mosaic": 0.1})


# --- the campaigns ---------------------------------------------------------


@pytest.mark.parametrize("path", [PDL1, CAMPAIGN])
def test_both_campaigns_derive_the_same_documented_budget(path: Path) -> None:
    """The numbers written in the YAML comments are the numbers in force.

    campaign.yaml does not load (its target.structure is a REPLACE
    placeholder, on purpose), so its budget is read from the raw YAML.
    """
    raw = yaml.safe_load(path.read_text())
    budget = BudgetSpec(
        survival_rate=raw["budget"]["survival_rate"],
        shortlist=raw["budget"]["shortlist"],
        headroom=raw["budget"]["headroom"],
        paths=raw["budget"]["paths"],
    )
    assert budget.total == 50
    assert budget.shares == {"boltzgen": 45, "mosaic": 5}
    weights = [b["weight"] for b in raw["binders"]]
    assert weights == [5, 2, 2]
    assert apportion(budget.share("boltzgen"), weights) == [25, 10, 10]


def test_the_demo_campaign_resolves_its_per_format_counts() -> None:
    cfg = load_config(PDL1)
    assert cfg.budget is not None
    assert [(b.format, b.weight, b.n_designs) for b in cfg.binders] == [
        ("miniprotein", 5, 25),
        ("peptide", 2, 10),
        ("nanobody", 2, 10),
    ]
    assert cfg.total_designs == cfg.budget.share("boltzgen")


def test_the_validation_gate_prints_the_rate_the_budget_assumed() -> None:
    """A budget derived from a stale rate is the one thing the gate can catch."""
    cfg = load_config(PDL1)
    text = vt.render(vt.validate(cfg), cfg)
    assert "generation budget" in text
    assert "0.635 measured survival" in text
    assert "50 candidate(s)" in text
    assert "expected survivors" in text


# --- the loader's refusals --------------------------------------------------


def _write(tmp_path: Path, **overrides: Any) -> Path:
    raw = yaml.safe_load(PDL1.read_text())
    raw["target"]["structure"] = str(REPO_ROOT / raw["target"]["structure"])
    for key, value in overrides.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    out = tmp_path / "campaign.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw))
    return out


def test_a_budget_and_an_absolute_count_cannot_both_be_in_force(tmp_path: Path) -> None:
    """Two sources of truth disagree the moment either one moves."""
    binders = yaml.safe_load(PDL1.read_text())["binders"]
    binders[0]["n_designs"] = 300
    cfg = _write(tmp_path, binders=binders)
    with pytest.raises(ConfigError, match="second source of truth"):
        load_config(cfg)


def test_a_weight_without_a_budget_has_no_total_to_share(tmp_path: Path) -> None:
    cfg = _write(tmp_path, budget=None)
    with pytest.raises(ConfigError, match="no 'budget:' block"):
        load_config(cfg)


def test_every_binder_needs_a_weight_under_a_budget(tmp_path: Path) -> None:
    binders = yaml.safe_load(PDL1.read_text())["binders"]
    del binders[1]["weight"]
    cfg = _write(tmp_path, binders=binders)
    with pytest.raises(ConfigError, match="has no 'weight'"):
        load_config(cfg)


def test_a_budget_without_a_measured_rate_is_refused(tmp_path: Path) -> None:
    """There is no default rate: a guessed one is what this replaces."""
    cfg = _write(tmp_path, budget={"shortlist": 20, "headroom": 1.5})
    with pytest.raises(ConfigError, match="needs 'survival_rate'"):
        load_config(cfg)


def test_an_unknown_budget_key_is_refused_rather_than_ignored(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path, budget={"survival_rate": 0.046, "candidates": 450}
    )
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(cfg)


def test_a_fractional_weight_is_refused(tmp_path: Path) -> None:
    binders = yaml.safe_load(PDL1.read_text())["binders"]
    binders[0]["weight"] = 0.55
    cfg = _write(tmp_path, binders=binders)
    with pytest.raises(ConfigError, match="plain integer"):
        load_config(cfg)


def test_a_campaign_with_absolute_counts_still_loads(tmp_path: Path) -> None:
    """The budget block is opt-in; `run.py init` still writes n_designs."""
    binders = [
        {"format": "miniprotein", "length_min": 55, "length_max": 85, "n_designs": 40}
    ]
    cfg = load_config(_write(tmp_path, budget=None, binders=binders))
    assert cfg.budget is None
    assert cfg.total_designs == 40
    assert cfg.binders[0].weight is None


def test_the_config_round_trips_through_yaml(tmp_path: Path) -> None:
    """to_yaml must emit the weights it was given, not the counts it derived.

    Emitting both would produce a file load_config refuses.
    """
    cfg = load_config(PDL1)
    out = tmp_path / "round_trip.yaml"
    out.write_text(cfg.to_yaml())
    again = load_config(out)
    assert again.budget == cfg.budget
    assert [b.n_designs for b in again.binders] == [b.n_designs for b in cfg.binders]
    assert [b.weight for b in again.binders] == [5, 2, 2]


# --- the budget is not truncated downstream --------------------------------


def test_specgen_keeps_every_design_the_budget_paid_for(tmp_path: Path) -> None:
    """BoltzGen's ranked-set cut is the design count, not n_final.

    n_final sizes the SUBMITTED set. Using it as the generator's `--budget`
    capped each format at n_final candidates however many designs were
    generated, so raising the generation budget would not have raised the
    number of candidates the cascade ever saw.
    """
    cfg = load_config(PDL1)
    specs = specgen.write_specs(cfg, vt.validate(cfg), tmp_path)
    by_format = {s.format: s for s in specs}
    for binder in cfg.binders:
        assert by_format[binder.format].keep == binder.n_designs


def test_specgen_keeps_every_design_even_when_n_final_would_cut(tmp_path: Path) -> None:
    """The trap itself, on a campaign where n_final is the smaller number.

    Whether the live budget triggers it depends on the measured survival
    rate: at 0.046 every format was larger than n_final, at 0.635 every
    format is smaller, and the regression is about the rule, not about which
    side of it today's numbers fall on. So the cut is asserted here against
    an n_final deliberately set below every format's design count.
    """
    cfg_path = _write(tmp_path / "cfg", n_final=3)
    cfg = load_config(cfg_path)
    assert cfg.n_final < min(b.n_designs for b in cfg.binders)  # the trap
    specs = specgen.write_specs(cfg, vt.validate(cfg), tmp_path / "specs")
    by_format = {s.format: s for s in specs}
    for binder in cfg.binders:
        assert by_format[binder.format].keep == binder.n_designs


def test_specgen_states_no_cut_for_a_campaign_without_a_budget(tmp_path: Path) -> None:
    """Without a budget block the dispatcher's n_final fallback still applies."""
    binders = [
        {"format": "peptide", "length_min": 14, "length_max": 28, "n_designs": 10}
    ]
    cfg = load_config(_write(tmp_path / "cfg", budget=None, binders=binders))
    specs = specgen.write_specs(cfg, vt.validate(cfg), tmp_path / "specs")
    assert specs[0].keep is None


def test_the_dispatch_bundle_carries_the_ranked_set_cut(tmp_path: Path) -> None:
    cfg = load_config(PDL1)
    specs = specgen.write_specs(cfg, vt.validate(cfg), tmp_path)
    for spec in specs:
        bundle = bg.bundle_from_spec_file(spec)
        assert bundle.num_designs == spec.n_designs
        assert bundle.budget == spec.n_designs
        n, k = bg._designs_and_budget(bundle, cfg, 0, 0)
        assert (n, k) == (spec.n_designs, spec.n_designs)


def test_without_a_stated_cut_the_dispatcher_still_falls_back_to_n_final() -> None:
    """The old behaviour, kept for campaigns that write absolute counts."""

    class _Cfg:
        n_final = 50

    bundle = bg.SpecBundle(
        protocol="protein-anything", spec_yaml="x: 1\n", num_designs=300
    )
    assert bg._designs_and_budget(bundle, _Cfg(), 0, 0) == (300, 50)


def test_the_shards_of_a_format_sum_back_to_its_whole_budget() -> None:
    """Sharding must not lose candidates the budget paid for."""
    cfg = load_config(PDL1)
    requests = [
        (b.format, specgen.boltzgen_protocol(b.format), b.n_designs, b.n_designs)
        for b in cfg.binders
    ]
    plans = bg.plan_shards(requests)
    for binder in cfg.binders:
        mine = [p for p in plans if p.name == binder.format]
        assert sum(p.num_designs for p in mine) == binder.n_designs
        assert sum(p.budget for p in mine) == binder.n_designs
    assert sum(p.num_designs for p in plans) == cfg.budget.share("boltzgen")


# --- the deep path reads the same budget -----------------------------------


def test_the_deep_path_takes_its_item_count_from_the_same_block() -> None:
    """Mosaic's size is the budget's mosaic share, not a hardcoded 4 or 8."""
    cfg = load_config(PDL1)
    assert cfg.budget.share("mosaic") == 5
    # and it is the smaller share on purpose -- wide path 9, deep path 1
    assert cfg.budget.share("boltzgen") == 9 * cfg.budget.share("mosaic")


def test_the_deep_path_refines_only_its_share_of_the_wide_paths_output(
    monkeypatch, tmp_path, capsys
) -> None:
    """A seed file holds every candidate the wide path kept.

    Refining all of them would make the deep path as wide as the wide one at
    many times the cost per candidate, which is the opposite of the split.
    """
    seeds = tmp_path / "best.fasta"
    seeds.write_text("".join(f">d{i}\nAAAAAAAAAAGG\n" for i in range(200)))

    spawned: list[dict[str, Any]] = []

    def fake_spawn(**kwargs: Any) -> Any:
        spawned.append(kwargs)
        raise AssertionError("dry run must not spawn")

    monkeypatch.setattr(mo.refine, "spawn", fake_spawn)
    mo.dispatch(
        config=str(PDL1),
        mode="refine",
        seed_fasta=str(seeds),
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    text = capsys.readouterr().out
    assert spawned == []
    assert "refining the first 5 of 200 seed sequence(s)" in text
    assert "5 item(s)" in text


def test_the_deep_path_falls_back_when_a_campaign_has_no_budget(
    monkeypatch, tmp_path, capsys
) -> None:
    cfg_path = _write(
        tmp_path,
        budget=None,
        binders=[
            {"format": "miniprotein", "length_min": 55, "length_max": 85, "n_designs": 40}
        ],
    )
    mo.dispatch(
        config=str(cfg_path),
        mode="refine",
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    text = capsys.readouterr().out
    assert f"{mo.FALLBACK_N_DENOVO} item(s)" in text


def test_an_explicit_flag_still_overrides_the_budget(
    monkeypatch, tmp_path, capsys
) -> None:
    mo.dispatch(
        config=str(PDL1),
        mode="refine",
        n_denovo=3,
        out=str(tmp_path / "out"),
        dry_run=True,
    )
    assert "3 item(s)" in capsys.readouterr().out


def test_the_cli_entrypoint_honors_the_budget_not_a_stale_default(
    capsys,
) -> None:
    """Regression: main() used to default n_denovo=4 / num_samples=8, which
    shadowed the budget in dispatch()'s `n_denovo or deep_share` fallback, so
    the Makefile's target dispatched 4 starts rather than the budgeted share.
    The dispatch-level tests above missed it because they call dispatch()
    directly (whose own default is 0); this exercises the CLI path the
    Makefile uses.

    The expected count is read from the campaign rather than written here, so
    that retuning the survival rate moves this test with the budget instead of
    failing it."""
    deep_share = load_config(PDL1).budget.share("mosaic")
    assert deep_share not in (4, 8), (
        "this test cannot tell the budget from the stale defaults it guards "
        f"against while the budgeted share is {deep_share}"
    )

    mo.main(config=str(PDL1), mode="refine", dry_run=True)
    text = capsys.readouterr().out
    assert f"{deep_share} item(s)" in text
    assert "4 item(s)" not in text
