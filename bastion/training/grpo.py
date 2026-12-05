"""Budget-constrained GRPO (Section 4.6)."""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from ..config import GRPOConfig
from ..evaluation.metrics import ndcg_at_k
from ..inference.engine import BastionEngine
from ..inference.menu import ComputeMenu, DecodeSpec


class DualVariable:
    """Projected dual ascent on the cost price (Eq. 26), in normalized cost units."""

    def __init__(self, initial: float, step_size: float, target: float):
        self.value = float(initial)
        self.step_size = float(step_size)
        self.target = float(target)
        self.history: List[Tuple[float, float]] = []

    def update(self, achieved: float) -> float:
        self.value = max(0.0, self.value + self.step_size * (achieved - self.target))
        self.history.append((float(achieved), self.value))
        return self.value


@dataclass
class Rollout:
    config_index: int
    identifiers: List[Tuple[int, ...]]
    old_log_probs: torch.Tensor
    credit: torch.Tensor
    reward: float
    normalized_cost: float
    utility: float = 0.0


@dataclass
class RequestRollouts:
    history: List[int]
    target: int
    rollouts: List[Rollout] = field(default_factory=list)


def stochastic_spec(menu: ComputeMenu, index: int, search_config) -> DecodeSpec:
    spec = menu.spec(index, search_config)
    spec.stochastic = True
    return spec


def rollout_trajectory(result) -> List[Tuple[int, ...]]:
    """The sampled identifier sequences S_g of a rollout.

    These are the complete identifiers produced by the stochastic beam (the beam pool) and the
    S-1 ancestral samples used for voting. Identifiers that only enter the pool deterministically
    (voted projections and trie backfill) are not samples from the policy, so their likelihood
    does not enter the importance ratio.
    """
    sampled = [entry.identifier for entry in result.pool if entry.source == "beam"]
    sampled.extend(tuple(identifier) for identifier in result.sample_identifiers)
    return list(dict.fromkeys(sampled))


def credit_weights(identifiers: Sequence[Tuple[int, ...]], returned: Sequence[int], trie,
                   device: str) -> torch.Tensor:
    """List-level credit assignment (Eq. 24)."""
    ranking = {int(item): position for position, item in enumerate(returned, start=1)}
    weights = []
    for identifier in identifiers:
        position = ranking.get(trie.item_of(identifier))
        weights.append(0.0 if position is None else 1.0 / math.log2(1.0 + position))
    credit = torch.tensor(weights, dtype=torch.float32, device=device)
    total = float(credit.sum().item())
    if total > 0:
        return credit / total
    return torch.full_like(credit, 1.0 / max(1, len(weights)))


@torch.no_grad()
def sample_rollouts(engine: BastionEngine, router, menu: ComputeMenu,
                    history: Sequence[int], target: int, config: GRPOConfig,
                    price: float, cutoff: int, generator: torch.Generator) -> RequestRollouts:
    engine.generator.eval()
    prepared = engine.prepare(history)
    normalized_costs = torch.tensor(menu.normalized_costs, dtype=torch.float32,
                                    device=engine.device)
    distribution = router.allocation_distribution(prepared.features, normalized_costs,
                                                  price, config.router_temperature)[0]
    out = RequestRollouts(history=list(history), target=int(target))
    for _ in range(config.group_size):
        index = int(torch.multinomial(distribution, 1, generator=generator).item())
        spec = stochastic_spec(menu, index, engine.search)
        result = engine.decode(prepared, spec, generator=generator)
        identifiers = rollout_trajectory(result)
        if not identifiers:
            continue
        credit = credit_weights(identifiers, result.items, engine.trie, engine.device)
        old_log_probs = engine.decoder.sequence_log_probs(prepared.context, identifiers)
        utility = ndcg_at_k(result.items, target, cutoff)
        normalized_cost = menu.normalized_cost(index)
        out.rollouts.append(Rollout(
            config_index=index, identifiers=identifiers,
            old_log_probs=old_log_probs.detach(), credit=credit,
            reward=utility - price * normalized_cost,
            normalized_cost=normalized_cost, utility=utility,
        ))
    return out


def group_advantages(rollouts: Sequence[Rollout], epsilon: float) -> torch.Tensor:
    rewards = torch.tensor([item.reward for item in rollouts], dtype=torch.float32)
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + epsilon)


def reference_kl(engine: BastionEngine, reference, context,
                 identifiers: Sequence[Tuple[int, ...]]) -> torch.Tensor:
    """KL(pi_theta || pi_ref) of the next-codeword distributions along the given identifiers."""
    current = engine.decoder.masked_distributions(context, identifiers)
    previous_generator = engine.decoder.generator
    engine.decoder.generator = reference
    try:
        with torch.no_grad():
            frozen = engine.decoder.masked_distributions(context, identifiers)
    finally:
        engine.decoder.generator = previous_generator
    total = torch.zeros((), device=engine.device)
    for level in range(engine.num_levels):
        valid = torch.isfinite(current[level])
        # Fill infeasible codewords before any arithmetic: computing on -inf and discarding the
        # result with torch.where would still send NaN gradients through the masked branch.
        log_current = current[level].masked_fill(~valid, 0.0)
        log_frozen = frozen[level].masked_fill(~valid, 0.0)
        probs = log_current.exp() * valid
        total = total + ((log_current - log_frozen) * probs).sum() / max(1, len(identifiers))
    return total / engine.num_levels


def grpo_step(engine: BastionEngine, router, reference, menu: ComputeMenu,
              batch: Sequence[RequestRollouts], config: GRPOConfig, price: float,
              optimizer: torch.optim.Optimizer) -> dict:
    # Dropout stays off: the importance ratio compares the policy with itself one update
    # earlier, and dropout noise would move it away from 1 even with no update at all.
    engine.generator.eval()
    normalized_costs = torch.tensor(menu.normalized_costs, dtype=torch.float32,
                                    device=engine.device)
    objective = torch.zeros((), device=engine.device)
    kl_total = torch.zeros((), device=engine.device)
    counted = 0
    costs: List[float] = []
    ratios: List[torch.Tensor] = []
    for request in batch:
        if not request.rollouts:
            continue
        prepared = engine.prepare(request.history)
        features = prepared.features.detach() if config.detach_router_features \
            else prepared.features
        advantages = group_advantages(request.rollouts, config.advantage_epsilon)
        actions = torch.tensor([item.config_index for item in request.rollouts],
                               dtype=torch.long, device=engine.device)
        log_rho = router.allocation_log_prob(
            features.expand(len(request.rollouts), -1), normalized_costs,
            price, config.router_temperature, actions)
        group_term = torch.zeros((), device=engine.device)
        for index, rollout in enumerate(request.rollouts):
            advantage = advantages[index].to(engine.device)
            log_probs = engine.decoder.sequence_log_probs(prepared.context, rollout.identifiers)
            ratio = torch.exp(log_probs - rollout.old_log_probs)
            ratios.append(ratio.detach().flatten())
            clipped = torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range)
            surrogate = torch.minimum(ratio * advantage, clipped * advantage)
            sequence_term = surrogate.mean(dim=1)
            group_term = group_term + (rollout.credit * sequence_term).sum()
            group_term = group_term + advantage * log_rho[index]
            if config.kl_weight > 0:
                kl_total = kl_total + reference_kl(engine, reference, prepared.context,
                                                   rollout.identifiers)
            costs.append(rollout.normalized_cost)
        objective = objective + group_term / len(request.rollouts)
        counted += 1
    if counted == 0:
        return {"loss": 0.0, "objective": 0.0, "kl": 0.0, "mean_cost": 0.0, "ratio_dev": 0.0}
    objective = objective / counted
    kl_total = kl_total / max(1, len(costs))
    loss = -objective + config.kl_weight * kl_total
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [parameter for group in optimizer.param_groups for parameter in group["params"]], 1.0)
    optimizer.step()
    all_ratios = torch.cat(ratios) if ratios else torch.ones(1)
    return {
        "loss": float(loss.item()),
        "objective": float(objective.item()),
        "kl": float(kl_total.item()),
        "mean_cost": sum(costs) / max(1, len(costs)),
        "ratio_dev": float((all_ratios - 1.0).abs().max().item()),
    }


@torch.no_grad()
def achieved_cost(engine: BastionEngine, router, menu: ComputeMenu,
                  requests: Sequence[Tuple[Sequence[int], int]], price: float) -> float:
    if not requests:
        return 0.0
    total = 0.0
    for history, _ in requests:
        prepared = engine.prepare(history)
        index = engine.route(prepared, price)
        total += menu.normalized_cost(index)
    return total / len(requests)


def run_grpo_phase(engine: BastionEngine, router, menu: ComputeMenu,
                   train_requests: Sequence[Tuple[Sequence[int], int]],
                   holdout_requests: Sequence[Tuple[Sequence[int], int]],
                   config: GRPOConfig, dual: DualVariable, steps: int, device: str,
                   seed: int = 0, cutoff: int = 10, log_every: int = 0,
                   reference: Optional[torch.nn.Module] = None) -> DualVariable:
    if steps <= 0:
        return dual
    if reference is None:
        reference = copy.deepcopy(engine.generator).to(device)
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    reference.eval()

    optimizer = torch.optim.AdamW(
        list(engine.generator.parameters()) + list(router.parameters()),
        lr=config.learning_rate)
    rng = random.Random(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    pool = list(train_requests)
    holdout = list(holdout_requests)
    if config.dual_holdout_size and len(holdout) > config.dual_holdout_size:
        holdout = random.Random(seed + 7).sample(holdout, config.dual_holdout_size)
    for step in range(steps):
        batch_requests = [pool[rng.randrange(len(pool))]
                          for _ in range(min(config.batch_requests, len(pool)))]
        router.eval()
        rollouts = [sample_rollouts(engine, router, menu, history, target, config,
                                    dual.value, cutoff, generator)
                    for history, target in batch_requests]
        router.train()
        stats = grpo_step(engine, router, reference, menu, rollouts, config,
                          dual.value, optimizer)
        if (step + 1) % config.dual_interval == 0:
            router.eval()
            achieved = achieved_cost(engine, router, menu, holdout, dual.value)
            dual.update(achieved)
        if log_every and step % log_every == 0:
            print(f"[grpo] step {step} loss {stats['loss']:.4f} lambda {dual.value:.4f} "
                  f"mean cost {stats['mean_cost']:.3f}")
    engine.generator.eval()
    router.eval()
    return dual
