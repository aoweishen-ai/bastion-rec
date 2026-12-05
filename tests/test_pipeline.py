import copy

import torch

from bastion.evaluation.evaluate import allocations, evaluate_policy, prefix_retention
from bastion.evaluation.systems import (PriceCalibrator, RouterPolicy, baseline_policies,
                                        bastion_policies)
from bastion.training.grpo import reference_kl, rollout_trajectory, sample_rollouts
from bastion.training.pipeline import load_system


def test_stage_order_fits_verifiers_before_the_ladder(smoke_system):
    system, _, _ = smoke_system
    order = system.log["stage_order"]
    assert order.index("verifiers") < order.index("ladder") < order.index("router")


def test_checkpoint_round_trip_reproduces_rankings(smoke_system):
    system, dataset, directory = smoke_system
    loaded = load_system(directory, dataset)
    rows = dataset.test_requests()[:15]
    for engine_a, engine_b, policy in [
        (system.engine, loaded.engine, RouterPolicy("BASTION", system.menu, system.dual.value)),
        (system.sft_engine(), loaded.sft_engine(), baseline_policies(system.config.search)["TIGER-TV"]),
    ]:
        a = evaluate_policy(engine_a, policy, rows, seed=3, warmup=0)
        b = evaluate_policy(engine_b, policy, rows, seed=3, warmup=0)
        assert [r["rank"] for r in a.records] == [r["rank"] for r in b.records]
        assert allocations(a) == allocations(b)


def test_grpo_ratio_is_one_on_policy(smoke_system):
    system, dataset, _ = smoke_system
    engine = system.engine
    generator = torch.Generator().manual_seed(0)
    history, target = dataset.train_examples()[5]
    rollouts = sample_rollouts(engine, system.router, system.menu, history, target,
                               system.config.grpo, system.dual.value, 10, generator)
    # grpo_step recomputes the log-probabilities with dropout off, so before any update the
    # importance ratio must be exactly one.
    engine.generator.eval()
    prepared = engine.prepare(history)
    assert rollouts.rollouts
    for rollout in rollouts.rollouts:
        log_probs = engine.decoder.sequence_log_probs(prepared.context, rollout.identifiers)
        assert torch.allclose(log_probs, rollout.old_log_probs, atol=1e-5)


def test_rollout_trajectory_excludes_deterministic_entries(smoke_system):
    system, dataset, _ = smoke_system
    engine = system.engine
    spec = system.menu.spec(system.menu.index_of("a12"), engine.search)
    spec.stochastic = True
    prepared = engine.prepare(dataset.test_requests()[0][1])
    result = engine.decode(prepared, spec, torch.Generator().manual_seed(0))
    trajectory = set(rollout_trajectory(result))
    deterministic = {e.identifier for e in result.pool if e.source in {"vote", "backfill"}}
    sampled = {e.identifier for e in result.pool if e.source == "beam"} | \
        set(result.sample_identifiers)
    assert trajectory == sampled
    assert len(result.sample_identifiers) == spec.samples - 1
    assert trajectory or not deterministic


def test_reference_kl_has_finite_gradients(smoke_system):
    system, dataset, _ = smoke_system
    engine = system.engine
    reference = copy.deepcopy(system.generator)
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    prepared = engine.prepare(dataset.test_requests()[0][1])
    identifiers = [e.identifier for e in engine.decode(
        prepared, system.menu.spec(0, engine.search)).pool][:5]
    with torch.enable_grad():
        prepared = engine.prepare(dataset.test_requests()[0][1])
        kl = reference_kl(engine, reference, prepared.context, identifiers)
        system.generator.zero_grad()
        kl.backward()
    assert torch.isfinite(kl.detach()) and float(kl.detach()) >= -1e-6
    assert all(torch.isfinite(p.grad).all() for p in system.generator.parameters()
               if p.grad is not None)
    system.generator.zero_grad()


def test_price_calibration_is_monotone(smoke_system):
    system, dataset, _ = smoke_system
    calibrator = PriceCalibrator(system.engine, [(h, t) for _, h, t in dataset.valid_requests()[:40]])
    costs = [calibrator.mean_cost(price) for price in (0.0, 0.1, 0.5, 2.0, 10.0)]
    assert all(a >= b - 1e-12 for a, b in zip(costs, costs[1:]))
    low, high = system.menu.feasible_interval()
    target = 0.5 * (calibrator.mean_cost(0.0) * calibrator.max_cost + low)
    price = calibrator.price_for(target)
    assert calibrator.mean_cost(price) * calibrator.max_cost <= target + 1e-6


def test_all_policies_return_valid_lists(smoke_system):
    system, dataset, _ = smoke_system
    rows = dataset.test_requests()[:6]
    policies = dict(baseline_policies(system.config.search))
    policies.update(bastion_policies(system.menu, system.dual.value,
                                     mixture_shares=[1 / len(system.menu)] * len(system.menu)))
    for name, policy in policies.items():
        engine = system.sft_engine() if policy.engine_key == "sft" else system.engine
        result = evaluate_policy(engine, policy, rows, warmup=0)
        assert len(result.records) == len(rows), name
    for config in range(len(system.menu)):
        out = system.engine.run(rows[0][1], system.menu.spec(config, system.engine.search))
        assert len(out.items) == system.config.search.list_length
        assert len(set(out.items)) == len(out.items)


def test_prefix_retention_uses_level_beams(smoke_system):
    system, dataset, _ = smoke_system
    result = prefix_retention(system.engine, dataset.test_requests()[:10], beam=10,
                              use_verifier=True, reference_width=20)
    values = [result[f"retention@level{l}"] for l in range(1, system.engine.num_levels + 1)]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert all(a >= b - 1e-12 for a, b in zip(values, values[1:]))


def test_serving_uses_the_stored_configuration(smoke_system):
    import argparse

    from bastion.cli import _serving_config

    system, _, directory = smoke_system
    args = argparse.Namespace(seed=7, device="cpu", menu=None,
                              set=["search.voting_mode=off"], preset="paper", config=None)
    config = _serving_config(args, directory)
    assert config.search.pool_floor == system.config.search.pool_floor     # smoke value, not 20
    assert config.backbone.model_dim == system.config.backbone.model_dim
    assert config.search.voting_mode == "off"


def test_grpo_step_turns_dropout_off(smoke_system):
    from bastion.training.grpo import grpo_step

    system, dataset, _ = smoke_system
    engine = system.engine
    state = copy.deepcopy(system.generator.state_dict())
    router_state = copy.deepcopy(system.router.state_dict())
    generator = torch.Generator().manual_seed(3)
    batch = [sample_rollouts(engine, system.router, system.menu, history, target,
                             system.config.grpo, system.dual.value, 10, generator)
             for history, target in dataset.train_examples()[:3]]
    optimizer = torch.optim.SGD(list(system.generator.parameters()) +
                                list(system.router.parameters()), lr=0.0)
    engine.generator.train()                         # as if a previous step left dropout on
    stats = grpo_step(engine, system.router, system.sft_generator, system.menu, batch,
                      system.config.grpo, system.dual.value, optimizer)
    assert stats["ratio_dev"] < 1e-5
    system.generator.load_state_dict(state)
    system.router.load_state_dict(router_state)
    system.generator.eval()
    system.router.eval()
